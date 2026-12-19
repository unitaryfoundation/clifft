#pragma once

#include "clifft/util/numeric.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace clifft::sampling {

class ExecutablePlan;
class PreparedBatchNoise;

// Largest lane capacity considered by automatic packed selection.
inline constexpr uint32_t kDefaultMaxAutoBatchShots = 2048;

// Smaller batches limit work carried by rejected lanes in narrow plans.
inline constexpr uint32_t kDefaultMaxPostselectedBatchShots = 256;

// Hard lane-capacity ceiling for explicit packed requests.
inline constexpr uint32_t kMaxExplicitBatchShots = 2048;

// Target coefficient-state bytes retained by one automatic packed worker.
inline constexpr size_t kDefaultBatchStateBudget = 768 * 1024;

// Maximum complete retained footprint of one automatic packed worker.
inline constexpr size_t kDefaultBatchWorkerBudget = 8 * 1024 * 1024;

// Maximum complete retained footprint across all automatic packed workers.
inline constexpr size_t kDefaultBatchTotalWorkerBudget = 64 * 1024 * 1024;

// Maximum dense coefficient state retained by one explicit packed worker.
inline constexpr size_t kMaxExplicitBatchStateBudget = 64 * 1024 * 1024;

// Minimum request size and lane capacity for automatic packed execution.
inline constexpr uint32_t kDefaultMinAutoBatchShots = 64;

// Largest active width admitted to automatic ordinary packed execution.
inline constexpr uint32_t kMaxAutoBatchWidth = 8;

// Selects retained per-shot rows or survivor-only aggregate output.
enum class BatchOutputMode : uint8_t {
    Rows,
    AggregateSurvivors,
};

// Selects how faults are sampled and applied to classical expressions.
enum class BatchNoiseMode : uint8_t {
    Dense,       // Propagate sampled faults through intermediate bit columns.
    Sparse,      // Update expressions directly with the same random draws as Dense.
    SiteSparse,  // Sample faults site by site and update expression columns.
    SiteRows,    // Sample as SiteSparse, collect effects per shot, then transpose.
};

// Selects the source of noise and the corresponding retained readout storage.
enum class BatchSamplingMode : uint8_t {
    Ordinary,
    FixedFaults,
    ExternalInputs,
};

namespace batch_detail {

// Automatic packed execution must fit both the per-worker and total budgets.
[[nodiscard]] constexpr uint32_t automatic_worker_limit(uint64_t worker_bytes) noexcept {
    assert(worker_bytes > 0);
    return worker_bytes > kDefaultBatchWorkerBudget
               ? 0
               : static_cast<uint32_t>(kDefaultBatchTotalWorkerBudget / worker_bytes);
}

// Approximate coefficient visits performed for one lane. Row output can add
// work, such as expectation-value probes, beyond the common execution path.
struct BatchLaneWork {
    uint64_t common = 0;
    uint64_t row_output = 0;

    [[nodiscard]] uint64_t for_output_mode(BatchOutputMode output_mode) const noexcept {
        if (output_mode == BatchOutputMode::AggregateSurvivors) {
            return common;
        }
        return common > std::numeric_limits<uint64_t>::max() - row_output
                   ? std::numeric_limits<uint64_t>::max()
                   : common + row_output;
    }
};

// Runtime values used to decide whether moving live lanes now costs less than
// carrying dead physical lanes through the remaining packed work.
struct BatchCompactionPolicyInput {
    BatchLaneWork remaining_lane_work;
    uint64_t state_size = 0;
    uint64_t bit_columns = 0;
    uint64_t row_output_entries = 0;
    size_t word_capacity = 0;
    uint32_t peak_active_width = 0;
    uint32_t active_lanes = 0;
    uint32_t live_lanes = 0;
};

[[nodiscard]] inline bool should_compact_batch_lanes(const BatchCompactionPolicyInput& input,
                                                     BatchOutputMode output_mode) noexcept {
    assert(input.live_lanes <= input.active_lanes &&
           "packed live lanes must fit the active physical span");
    const uint64_t old_words = (static_cast<uint64_t>(input.active_lanes) + 63) / 64;
    assert(old_words <= input.word_capacity &&
           "packed active lanes must fit the retained word capacity");
    if (input.live_lanes == 0 || input.live_lanes == input.active_lanes) {
        return false;
    }
    // Classical packed actions already carry rejected lanes as masked bits. With
    // no coefficient state, reclaiming those lanes cannot reduce the fixed-width
    // sidecar operations enough to justify moving every retained column.
    if (input.peak_active_width == 0) {
        return false;
    }
    const uint64_t remaining_lane_work = input.remaining_lane_work.for_output_mode(output_mode);
    if (remaining_lane_work == 0) {
        return false;
    }
    const uint64_t dead_lanes = input.active_lanes - input.live_lanes;
    // Packed-column compaction performs several dependent bit operations per
    // retained bit, so a coefficient-sized unit materially understates it.
    constexpr uint64_t kPackedBitCompactionWeight = 16;
    const uint64_t bit_compaction_units = saturating_add_u64(
        input.live_lanes,
        saturating_add_u64(old_words, saturating_multiply_u64(input.word_capacity, 2)));
    const uint64_t sidecar_cost =
        saturating_multiply_u64(saturating_multiply_u64(input.bit_columns, bit_compaction_units),
                                kPackedBitCompactionWeight);
    const uint64_t state_cost =
        saturating_multiply_u64(saturating_multiply_u64(input.state_size, input.live_lanes), 2);
    const uint64_t row_output_entries =
        output_mode == BatchOutputMode::Rows ? input.row_output_entries : 0;
    const uint64_t lane_cost = saturating_add_u64(
        input.active_lanes, saturating_multiply_u64(input.live_lanes, row_output_entries + 3));
    const uint64_t compact_cost =
        saturating_add_u64(sidecar_cost, saturating_add_u64(state_cost, lane_cost));
    return remaining_lane_work > compact_cost / dead_lanes;
}

}  // namespace batch_detail

#if defined(__EMSCRIPTEN__)
// WebAssembly retains the scalar executor to minimize its binary footprint.
inline constexpr bool kPackedBatchExecutionAvailable = false;
#else
// Native builds include packed execution and its interleaved kernels.
inline constexpr bool kPackedBatchExecutionAvailable = true;
#endif

struct BatchExecutionPolicy {
    // Number of shot lanes in a full packed batch.
    uint32_t lane_capacity = 1;

    // Maximum simultaneous workers allowed by work and memory budgets.
    uint32_t worker_count = 1;

    // Shared candidates can carry the same lane capacity as ordinary packed candidates.
    bool sharing = false;

    // Noise preparation of a packed or shared batch; unset for scalar execution.
    std::optional<BatchNoiseMode> noise_mode = std::nullopt;

    // Whether a shared batch groups its shots upfront by a sharing key.
    bool group_by_noise = false;

    friend bool operator==(const BatchExecutionPolicy&, const BatchExecutionPolicy&) = default;
};

namespace batch_detail {

// Retained column and lane storage selected for one packed executor.
struct BatchWorkerStorageLayout {
    uint32_t peak_active_width = 0;
    uint32_t initial_active_width = 0;
    uint32_t lane_capacity = 0;
    size_t word_capacity = 0;
    size_t shot_index_entries = 0;
    size_t symbol_columns = 0;
    size_t noise_carrier_columns = 0;
    size_t expression_register_columns = 0;
    size_t record_columns = 0;
    size_t detector_columns = 0;
    size_t observable_columns = 0;
    size_t forced_readout_columns = 0;
    uint64_t exp_value_entries = 0;
    size_t live_word_entries = 0;
    size_t scratch_word_entries = 0;
    size_t compaction_source_entries = 0;
    size_t lane_byte_entries = 0;
    size_t signed_sine_entries = 0;
    size_t probability_zero_entries = 0;
    size_t probability_one_entries = 0;
    size_t lane_value_entries = 0;
    size_t table_entry_entries = 0;
};

// Wasm omits packed storage implementations; reject accidental callers at
// compile time instead of depending on linker dead-code removal.
#if !defined(__EMSCRIPTEN__)
[[nodiscard]] BatchWorkerStorageLayout batch_worker_storage_layout(
    const ExecutablePlan& plan, uint32_t lane_capacity, BatchOutputMode output_mode,
    BatchSamplingMode sampling_mode, const PreparedBatchNoise* noise = nullptr);

// Includes one BatchExternalInputs buffer when using external input mode.
[[nodiscard]] uint64_t batch_worker_storage_bytes(const ExecutablePlan& plan,
                                                  uint32_t lane_capacity,
                                                  BatchOutputMode output_mode,
                                                  BatchSamplingMode sampling_mode,
                                                  const PreparedBatchNoise* noise = nullptr);

// The same footprint without the interleaved coefficient state.
[[nodiscard]] uint64_t batch_worker_classical_bytes(const ExecutablePlan& plan,
                                                    uint32_t lane_capacity,
                                                    BatchOutputMode output_mode,
                                                    BatchSamplingMode sampling_mode,
                                                    const PreparedBatchNoise* noise = nullptr);
#endif

}  // namespace batch_detail

// Cheap automatic admission before allocating noise metadata for packed workers.
// Storage budgets are checked only after this structural admission succeeds.
[[nodiscard]] bool automatic_batch_eligible(const ExecutablePlan& plan, uint32_t shots,
                                            uint32_t intra_shot_workers,
                                            BatchOutputMode output_mode) noexcept;

// Selects noise preparation for ordinary packed sampling.
// Sparse draws once per fault, while the site modes draw at least once per
// site in every batch, so Sparse is selected while a full batch expects no
// more faults than the plan has sites. Above that SiteSparse is faster but
// changes seeded rows, so a requested batch size keeps Dense.
[[nodiscard]] BatchNoiseMode select_batch_noise_mode(
    const ExecutablePlan& plan, uint32_t shots,
    std::optional<uint32_t> requested_batch_size) noexcept;

// Resolve lane boundaries from plan costs and the worker budget, then cap
// workers by aggregate retained memory. Callers include wrapper-owned scratch
// that is not part of BatchExecutor in additional_worker_bytes, excluding the
// BatchExternalInputs buffer already counted in external input mode. Bit columns
// form one page-rounded allocation that scales with each candidate capacity.
// Supplied noise preparation determines carrier and symbol storage in the memory
// budget.
[[nodiscard]] BatchExecutionPolicy resolve_batch_execution_policy(
    const ExecutablePlan& plan, uint32_t shots, uint32_t shot_workers, uint32_t intra_shot_workers,
    BatchOutputMode output_mode, std::optional<uint32_t> requested_batch_size,
    BatchSamplingMode sampling_mode = BatchSamplingMode::Ordinary,
    uint64_t additional_worker_bytes = 0, uint64_t additional_worker_bit_columns = 0,
    const PreparedBatchNoise* noise = nullptr);

}  // namespace clifft::sampling
