#include "clifft/sampling/batch/tuning.h"

#include "clifft/sampling/batch/bits.h"
#include "clifft/sampling/executable_plan.h"
#include "clifft/util/numeric.h"

#if !defined(__EMSCRIPTEN__)
#include "clifft/sampling/batch/classical.h"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace clifft::sampling::batch_detail {

void validate_tuning_budget(std::optional<double> tuning_budget_seconds) {
    if (tuning_budget_seconds && !is_finite_non_negative(*tuning_budget_seconds)) {
        throw std::invalid_argument("tuning_budget_seconds must be finite and non-negative");
    }
}

void validate_batch_tuning_options(std::optional<uint32_t> batch_size,
                                   std::optional<double> tuning_budget_seconds) {
    if (tuning_budget_seconds && batch_size) {
        throw std::invalid_argument("batch tuning requires automatic batch_size selection");
    }
    validate_tuning_budget(tuning_budget_seconds);
}

uint64_t output_row_bytes(const ExecutablePlan& plan, SamplingOutputs outputs) {
    uint64_t bytes = outputs.measurements() ? outputs.stride(plan.num_visible_records()) : 0;
    if (outputs.syndromes()) {
        bytes += outputs.stride(plan.num_detectors());
        bytes += outputs.stride(plan.num_observables());
    }
    if (outputs.expectations()) {
        bytes += uint64_t{plan.num_exp_vals()} * sizeof(double);
    }
    return bytes;
}

std::vector<BatchTuningCandidate> batch_tuning_candidates(
    const ExecutablePlan& plan, uint32_t shots, uint32_t shot_workers, uint32_t intra_shot_workers,
    SamplingOutputs outputs, BatchSamplingMode sampling_mode, uint64_t additional_worker_bytes,
    BatchExecutionPolicy baseline, uint64_t additional_worker_bit_columns,
    uint64_t additional_output_row_bytes, const PreparedBatchNoise* noise) {
    std::vector<BatchTuningCandidate> candidates;
    if (shots == 0) {
        return candidates;
    }
    const uint64_t row_bytes =
        saturating_add_u64(output_row_bytes(plan, outputs), additional_output_row_bytes);
    const uint32_t max_probe_shots = max_batch_probe_shots(shots, row_bytes);
    const auto append = [&](BatchExecutionPolicy policy) {
        const uint64_t minimum = std::min<uint64_t>(
            shots, static_cast<uint64_t>(policy.lane_capacity) * policy.worker_count);
        if (minimum > max_probe_shots ||
            std::ranges::any_of(candidates, [&](const auto& candidate) {
                return candidate.policy.lane_capacity == policy.lane_capacity &&
                       candidate.policy.worker_count == policy.worker_count;
            })) {
            return;
        }
        candidates.push_back({policy, static_cast<uint32_t>(minimum), max_probe_shots});
    };
    append(baseline);
#if defined(__EMSCRIPTEN__)
    (void)shot_workers;
    (void)intra_shot_workers;
    (void)sampling_mode;
    (void)additional_worker_bytes;
    (void)additional_worker_bit_columns;
    (void)noise;
#else
    // The packed executor cannot run a runtime Clifford frame.
    if (candidates.empty() || intra_shot_workers > 1 || plan.uses_runtime_frame()) {
        return candidates;
    }
    const auto output_mode =
        outputs.rows() ? BatchOutputMode::Rows : BatchOutputMode::AggregateSurvivors;
    for (const uint32_t size : std::array<uint32_t, 7>{1, 64, 128, 256, 512, 1024, 2048}) {
        const uint32_t capacity = std::min(size, shots);
        const uint32_t workers = static_cast<uint32_t>(std::min<uint64_t>(
            shot_workers, (static_cast<uint64_t>(shots) + capacity - 1) / capacity));
        if (capacity > 1) {
            const uint64_t bytes = saturating_add_u64(
                batch_worker_storage_bytes(plan, capacity, output_mode, sampling_mode, noise),
                saturating_add_u64(
                    additional_worker_bytes,
                    packed_bit_columns_storage_bytes(additional_worker_bit_columns, capacity)));
            if (bytes > kDefaultBatchWorkerBudget ||
                saturating_multiply_u64(bytes, workers) > kDefaultBatchTotalWorkerBudget) {
                continue;
            }
        }
        append({.lane_capacity = capacity,
                .worker_count = workers,
                .noise_mode = capacity > 1
                                  ? std::optional(noise ? noise->mode() : BatchNoiseMode::Dense)
                                  : std::nullopt});
    }
#endif
    return candidates;
}

}  // namespace clifft::sampling::batch_detail
