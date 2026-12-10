#include "clifft/sampling/executor.h"

#include "clifft/sampling/branch_choice.h"
#include "clifft/sampling/measurement_branch.h"
#include "clifft/util/fault_sampling.h"
#include "clifft/util/intra_shot_parallel.h"
#include "clifft/util/noise_sampling.h"
#include "clifft/util/numeric.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace clifft::sampling {

namespace {

constexpr double kLogHalf = -std::numbers::ln2;

uint32_t resolve_intra_shot_workers(const ExecutablePlan& plan, uint32_t requested_workers,
                                    uint32_t min_active_width) {
    if (requested_workers == 0 ||
        requested_workers > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("sampling executor intra-shot worker count is invalid");
    }
    return should_parallelize_intra_shot(plan.peak_active_width(), requested_workers,
                                         min_active_width)
               ? requested_workers
               : 1;
}

}  // namespace

Executor::Executor(const ExecutablePlan& plan, uint64_t seed, uint32_t intra_shot_workers,
                   uint32_t intra_shot_min_active_width, BatchOutputMode output_mode)
    : root_plan_(&plan),
      plan_(&plan),
      output_mode_(output_mode),
      state_(plan.initial_capacity_width(), plan.initial_active_width_,
             resolve_intra_shot_workers(plan, intra_shot_workers, intra_shot_min_active_width),
             intra_shot_min_active_width),
      symbols_(plan.num_symbols_, 0),
      expression_registers_(plan.expression_register_constants_),
      records_(static_cast<size_t>(plan.num_visible_records_) + plan.num_hidden_records_, 0),
      detectors_(plan.num_detectors_, 0),
      observables_(plan.num_observables_, 0),
      exp_vals_(output_mode == BatchOutputMode::Rows ? plan.num_exp_vals_ : 0, 0.0),
      forced_record_mask_(records_.size(), 0),
      forced_record_values_(records_.size(), 0),
      rng_(seed),
      backend_(plan.backend_),
      intra_shot_workers_(
          resolve_intra_shot_workers(plan, intra_shot_workers, intra_shot_min_active_width)),
      intra_shot_min_active_width_(intra_shot_min_active_width) {
    previous_presampled_ones_.reserve(plan.presampled_symbols_.size());
    if (plan.frame_width_ != 0) {
        frame_.emplace(plan.frame_width_);
    }
}

template <typename Attempt>
ReplayResult Executor::run_with_activation(Attempt&& attempt) {
    assert(frame_.has_value() && "only frame plans have an activation boundary");
    // A shot that outgrows its storage stops before the promotion changes the
    // frame or coefficients. Repeating it from the same RNG position gives the
    // result it would have had with enough storage from the start, and the
    // abandoned attempt leaves no trace in the dust-clamp count.
    const Xoshiro256PlusPlus start = rng_;
    const uint64_t dust_clamps = dust_clamps_;
    for (;;) {
        if (frame_->changed) {
            frame_->frame.reset();
            frame_->changed = false;
        }
        frame_->running = true;
        const ReplayResult result = attempt();
        frame_->running = false;
        if (!frame_->needs_storage) {
            return result;
        }
        frame_->needs_storage = false;
        const uint32_t required = state_.active_width() + 1;
        if (required >= kDenseActiveWidthLimit) {
            throw std::overflow_error("sampling executor active width would reach " +
                                      std::to_string(required) + ", but the dense-state limit is " +
                                      std::to_string(kDenseActiveWidthLimit));
        }
        state_.ensure_capacity(required);
        rng_ = start;
        dust_clamps_ = dust_clamps;
    }
}

void Executor::run_shot() noexcept {
    plan_ = root_plan_;
    assert(plan_->num_unbound_presampled_symbols_ == 0 &&
           "automatic execution requires every presampled symbol to have a distribution");
    reset_shot();
    if (!plan_->noise_action_deadlines_.empty()) {
        advance_lazy_noise(0);
    } else {
        sample_presampled_noise(0, plan_->initial_noise_end_);
    }
    (void)execute_actions_for_backend<ShotMode::SampleNoise>({});
}

void Executor::run_frame_shot() {
    (void)run_with_activation([&]() noexcept {
        run_shot();
        return ReplayResult{};
    });
}

void Executor::run_shot(std::span<const uint8_t> presampled_values) noexcept {
    plan_ = root_plan_;
    reset_shot();
    assign_presampled_values(presampled_values);
    (void)execute_actions_for_backend<ShotMode::UsePresampledNoise>({});
}

void Executor::run_shot(std::span<const uint8_t> presampled_values,
                        std::span<const ReadoutNoiseInput> readout_inputs) noexcept {
    plan_ = root_plan_;
    assert(!plan_->has_instruments_ && "external inputs require a fixed plan");
    assert(readout_inputs.size() == plan_->num_readout_noise_sites_);
    reset_shot();
    assign_presampled_values(presampled_values);
    readout_inputs_ = readout_inputs;
    (void)execute_actions_for_backend<ShotMode::UseExternalInputs>({});
    readout_inputs_ = {};
}

void Executor::run_frame_shot(std::span<const uint8_t> presampled_values,
                              std::span<const ReadoutNoiseInput> readout_inputs) {
    (void)run_with_activation([&]() noexcept {
        run_shot(presampled_values, readout_inputs);
        return ReplayResult{};
    });
}

void Executor::run_shot(KFaultSampler& fault_sampler) noexcept {
    plan_ = root_plan_;
    assert(fault_sampler.num_sites() ==
               plan_->noise_sites_.size() + plan_->num_readout_noise_sites_ &&
           "conditioned sampler must cover every quantum and readout fault site");
    reset_shot();
    forced_fault_sites_ = fault_sampler.sample([&]() noexcept { return rng_.next_double(); });
    forced_fault_cursor_ = 0;
    assign_forced_quantum_faults();
    (void)execute_actions_for_backend<ShotMode::FixedFaultCount>({});
    forced_fault_sites_ = {};
    forced_fault_cursor_ = 0;
}

void Executor::run_frame_shot(KFaultSampler& fault_sampler) {
    // A fault draw depends only on the RNG stream, so a repeated shot selects
    // the same sites.
    (void)run_with_activation([&]() noexcept {
        run_shot(fault_sampler);
        return ReplayResult{};
    });
}

void Executor::resume(const ExecutablePlan& continuation,
                      std::optional<ForcedTraceOut> forced_trace_out) {
    if (!pending_trap_.has_value()) {
        throw std::invalid_argument("sampling executor resume requires a pending instrument trap");
    }
    if (continuation.backend_ != backend_) {
        throw std::invalid_argument(
            "sampling continuation uses a different executor backend than the root plan");
    }
    const uint32_t site = index(pending_trap_->site);
    if (site >= continuation.instrument_resume_offsets_.size() ||
        site >= plan_->instrument_resume_offsets_.size()) {
        throw std::invalid_argument("sampling continuation omits the trapped instrument site");
    }
    const uint32_t offset = continuation.instrument_resume_offsets_[site];
    if (offset >= continuation.actions_.size()) {
        throw std::invalid_argument(
            "sampling continuation has no resume boundary for the trapped site");
    }
    const auto* boundary =
        std::get_if<ExecutablePlan::ExecuteBoundary>(&continuation.actions_[offset]);
    const uint32_t old_offset = plan_->instrument_resume_offsets_[site];
    const auto* old_boundary =
        old_offset < plan_->actions_.size()
            ? std::get_if<ExecutablePlan::ExecuteBoundary>(&plan_->actions_[old_offset])
            : nullptr;
    if (boundary == nullptr || old_boundary == nullptr || boundary->site != site ||
        boundary->active_width != state_.active_width()) {
        throw std::invalid_argument(
            "sampling continuation boundary is incompatible with the live active state");
    }
    if (boundary->symbol_prefix_size != old_boundary->symbol_prefix_size) {
        throw std::invalid_argument(
            "sampling continuation changes symbol identities before the trapped site");
    }
    if (continuation.num_qubits_ != plan_->num_qubits_ ||
        continuation.num_visible_records_ != plan_->num_visible_records_ ||
        continuation.num_detectors_ != plan_->num_detectors_ ||
        continuation.num_observables_ != plan_->num_observables_ ||
        continuation.num_exp_vals_ != plan_->num_exp_vals_) {
        throw std::invalid_argument(
            "sampling continuation changes externally visible plan dimensions");
    }
    if (continuation.num_unbound_presampled_symbols_ != 0) {
        throw std::invalid_argument(
            "sampling continuation requires distributions for every presampled symbol");
    }
    if (continuation.frame_width_ != 0) {
        throw std::invalid_argument(
            "sampling continuation does not support runtime Clifford frames");
    }

    state_.ensure_capacity(continuation.peak_active_width_);
    symbols_.resize(std::max(symbols_.size(), static_cast<size_t>(continuation.num_symbols_)), 0);
    std::fill(symbols_.begin() + boundary->symbol_prefix_size, symbols_.end(), uint8_t{0});
    expression_registers_.resize(
        std::max(expression_registers_.size(), continuation.expression_register_constants_.size()),
        0);
    initialize_expression_registers(continuation, boundary->symbol_prefix_size);
    const size_t record_count =
        static_cast<size_t>(continuation.num_visible_records_) + continuation.num_hidden_records_;
    records_.resize(std::max(records_.size(), record_count), 0);
    forced_record_mask_.resize(records_.size(), 0);
    forced_record_values_.resize(records_.size(), 0);
    previous_presampled_ones_.reserve(continuation.presampled_symbols_.size());

    if (forced_trace_out.has_value()) {
        if (forced_trace_out->source > 1 || index(forced_trace_out->record) >= record_count) {
            throw std::invalid_argument("sampling continuation forced record is out of range");
        }
        const uint32_t record = index(forced_trace_out->record);
        forced_record_mask_[record] = 1;
        forced_record_values_[record] = forced_trace_out->source;
    }

    plan_ = &continuation;
    pending_trap_.reset();
    (void)execute_actions_for_backend<ShotMode::SampleNoise>({}, offset);
    if (forced_trace_out.has_value() && forced_record_mask_[index(forced_trace_out->record)] != 0) {
        throw std::logic_error("sampling continuation did not consume its forced trace-out record");
    }
}

void Executor::return_to_root_plan() noexcept {
    assert(!pending_trap_.has_value() &&
           "a trapped shot must resume before releasing its continuation plan");
    plan_ = root_plan_;
}

ReplayResult Executor::replay_shot(std::span<const uint8_t> forced_records,
                                   std::span<const uint8_t> presampled_values) noexcept {
    plan_ = root_plan_;
    assert(forced_records.size() ==
               static_cast<size_t>(plan_->num_visible_records_) + plan_->num_hidden_records_ &&
           "one forced value is required for every plan record");
    assert(std::ranges::all_of(forced_records, [](uint8_t value) { return value <= 1; }) &&
           "forced records must be Boolean");
    reset_shot();
    assign_presampled_values(presampled_values);
    return execute_actions_for_backend<ShotMode::ReplayRecords>(forced_records);
}

ReplayResult Executor::replay_frame_shot(std::span<const uint8_t> forced_records,
                                         std::span<const uint8_t> presampled_values) {
    return run_with_activation(
        [&]() noexcept { return replay_shot(forced_records, presampled_values); });
}

void Executor::reset_shot() noexcept {
    state_.reset_parallel(intra_shot_workers_, intra_shot_min_active_width_);
    // A continuation assigns symbols under its own numbering, so after a
    // resumed shot a stale true value can sit at an index the root plan never
    // overwrites before the next resume replays the prefix. Clear every
    // symbol rather than only the tracked nonfiring noise symbols.
    std::ranges::fill(symbols_, uint8_t{0});
    previous_presampled_ones_.clear();
    next_noise_site_ = kNoNoiseSite;
    next_noise_action_ = std::numeric_limits<uint32_t>::max();
    initialize_expression_registers(*plan_, 0);
    std::ranges::fill(forced_record_mask_, uint8_t{0});
    discarded_ = false;
    pending_trap_.reset();
}

void Executor::initialize_expression_registers(const ExecutablePlan& plan,
                                               uint32_t symbol_prefix_size) noexcept {
    assert(expression_registers_.size() >= plan.expression_register_constants_.size() &&
           "expression register storage must cover the active plan");
    assert(symbol_prefix_size <= plan.num_symbols_ &&
           "expression reconstruction prefix must belong to the active plan");
    std::ranges::copy(plan.expression_register_constants_, expression_registers_.begin());
    for (uint32_t symbol = 0; symbol < symbol_prefix_size; ++symbol) {
        if (symbols_[symbol] != 0) {
            propagate_true_symbol(plan, symbol);
        }
    }
}

void Executor::propagate_true_symbol(const ExecutablePlan& plan, uint32_t symbol) noexcept {
    for (uint32_t register_id : plan.expression_dependencies_.dependent_registers(symbol)) {
        assert(register_id < expression_registers_.size() &&
               "expression dependency must refer to a preallocated register");
        expression_registers_[register_id] ^= uint8_t{1};
    }
}

void Executor::assign_symbol(uint32_t symbol, bool value) noexcept {
    // Expression registers begin at their constant values and receive each
    // symbol's contribution exactly once when that symbol is assigned true.
    // False is the unpropagated baseline, so assigning false updates symbols_
    // without modifying registers. symbols_ remains authoritative because resume
    // reconstructs continuation registers by replaying the live true prefix.
    assert(symbol < symbols_.size() && "assigned symbol must belong to the active plan");
    symbols_[symbol] = static_cast<uint8_t>(value);
    if (value) {
        propagate_true_symbol(*plan_, symbol);
    }
}

void Executor::assign_presampled_values(std::span<const uint8_t> presampled_values) noexcept {
    assert(presampled_values.size() == plan_->presampled_symbols_.size() &&
           "one value is required for every presampled symbol");
    for (size_t i = 0; i < presampled_values.size(); ++i) {
        assert(presampled_values[i] <= 1 && "presampled symbols must be Boolean");
        const uint32_t symbol = plan_->presampled_symbols_[i];
        assign_symbol(symbol, presampled_values[i] != 0);
        if (presampled_values[i] != 0) {
            previous_presampled_ones_.push_back(symbol);
        }
    }
}

void Executor::sample_presampled_noise(uint32_t begin, uint32_t end) noexcept {
    assert(begin <= end && end <= plan_->noise_sites_.size() &&
           "noise segment must stay inside prepared sites");
    uint32_t first_candidate = begin;
    while (first_candidate < end) {
        const double current_hazard =
            first_candidate == 0 ? 0.0 : plan_->noise_hazards_[first_candidate - 1];
        if (current_hazard >= plan_->noise_hazards_[end - 1]) {
            return;
        }
        const uint32_t site_index =
            sample_next_noise_site(plan_->noise_hazards_, first_candidate, rng_.next_double());
        if (site_index == kNoNoiseSite || site_index >= end) {
            return;
        }
        activate_noise_site(site_index);
        first_candidate = site_index + 1;
    }
}

void Executor::advance_lazy_noise(uint32_t begin) noexcept {
    const uint32_t end = static_cast<uint32_t>(plan_->noise_sites_.size());
    const double hazard = begin == 0 ? 0.0 : plan_->noise_hazards_[begin - 1];
    next_noise_site_ =
        begin >= end || hazard >= plan_->noise_hazards_.back()
            ? kNoNoiseSite
            : sample_next_noise_site(plan_->noise_hazards_, begin, rng_.next_double());
    next_noise_action_ = next_noise_site_ == kNoNoiseSite
                             ? std::numeric_limits<uint32_t>::max()
                             : plan_->noise_action_deadlines_[next_noise_site_];
}

void Executor::sample_lazy_noise(uint32_t action) noexcept {
    while (next_noise_site_ != kNoNoiseSite && next_noise_action_ <= action) {
        activate_noise_site(next_noise_site_);
        advance_lazy_noise(next_noise_site_ + 1);
    }
}

void Executor::activate_noise_site(uint32_t site_index) noexcept {
    assert(site_index < plan_->noise_sites_.size() && "noise site must be prepared");
    const ExecutablePlan::PreparedNoiseSite& site = plan_->noise_sites_[site_index];
    assert(site.outcome_count > 0 &&
           "a firing noise site must contain positive-probability outcomes");
    const uint32_t outcome_end = site.outcome_begin + site.outcome_count;
    assert(outcome_end <= plan_->noise_outcomes_.size() &&
           plan_->noise_outcomes_[outcome_end - 1].cumulative_probability > 0.0 &&
           "a firing noise site must contain positive-probability outcomes");
    uint32_t outcome_index = site.outcome_begin;
    if (site.outcome_count > 1) {
        const double execution_probability =
            plan_->noise_outcomes_[outcome_end - 1].cumulative_probability;
        const double channel_draw = rng_.next_double() * execution_probability;
        while (channel_draw >= plan_->noise_outcomes_[outcome_index].cumulative_probability) {
            ++outcome_index;
            assert(outcome_index < site.outcome_begin + site.outcome_count &&
                   "channel draw must select one prepared outcome");
        }
    }
    const uint32_t symbol = plan_->noise_outcomes_[outcome_index].symbol;
    assert(symbol < symbols_.size() && symbols_[symbol] == 0 &&
           "a noise site may define only one fresh symbol per shot");
    assign_symbol(symbol, true);
    previous_presampled_ones_.push_back(symbol);
}

void Executor::assign_forced_quantum_faults() noexcept {
    const uint32_t num_quantum_sites = static_cast<uint32_t>(plan_->noise_sites_.size());
    while (forced_fault_cursor_ < forced_fault_sites_.size() &&
           forced_fault_sites_[forced_fault_cursor_] < num_quantum_sites) {
        activate_noise_site(forced_fault_sites_[forced_fault_cursor_]);
        ++forced_fault_cursor_;
    }
}

template <ExecutorBackend Backend, Executor::IntraShotMode IntraShot>
void Executor::execute_action(const ExecutablePlan::ExecuteRotation& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    const bool sign = evaluate(action.sign);
    apply_direct_rotation<Backend, IntraShot == IntraShotMode::OpenMP>(
        state_, action.rotation, action.kernel, sign, intra_shot_workers_,
        intra_shot_min_active_width_);
}

template <Executor::IntraShotMode IntraShot>
void Executor::execute_action(const ExecutablePlan::ExecuteFusedRotation& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    assert(action.rotation_index < plan_->fused_rotations_.size() &&
           "fused rotation action must reference prepared execution");
    if constexpr (IntraShot == IntraShotMode::OpenMP) {
        plan_->fused_rotations_[action.rotation_index].apply_parallel(state_, intra_shot_workers_,
                                                                      intra_shot_min_active_width_);
    } else {
        plan_->fused_rotations_[action.rotation_index].apply(state_);
    }
}

template <Executor::IntraShotMode IntraShot>
void Executor::execute_action(const ExecutablePlan::ExecuteDynamicFusedRotation& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    assert(action.rotation_index < plan_->dynamic_fused_rotations_.size() &&
           "dynamic fused rotation action must reference prepared execution");
    const auto& rotation = plan_->dynamic_fused_rotations_[action.rotation_index];
    uint32_t variant = 0;
    for (size_t i = 0; i < rotation.sign_basis.size(); ++i) {
        variant |= static_cast<uint32_t>(evaluate(rotation.sign_basis[i])) << i;
    }
    assert(variant < rotation.variants.size() &&
           "dynamic fused sign value must select a prepared variant");
    if constexpr (IntraShot == IntraShotMode::OpenMP) {
        rotation.variants[variant].apply_parallel(state_, intra_shot_workers_,
                                                  intra_shot_min_active_width_);
    } else {
        rotation.variants[variant].apply(state_);
    }
}

template <Executor::IntraShotMode IntraShot>
void Executor::execute_action(const ExecutablePlan::ExecutePromotion& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    if constexpr (IntraShot == IntraShotMode::OpenMP) {
        apply_promotion_parallel(state_, action.promotion, evaluate(action.sign),
                                 intra_shot_workers_, intra_shot_min_active_width_);
    } else {
        apply_promotion(state_, action.promotion, evaluate(action.sign));
    }
}

template <ExecutorBackend Backend, Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteActiveMeasurement& action,
                              std::span<const uint8_t> forced_records,
                              ReplayResult& result) noexcept {
    const auto probabilities =
        active_measurement_probabilities<Backend>(state_, action.measurement, action.kernel);
    const bool correction = evaluate(action.correction);
    bool branch = false;
    if constexpr (Mode == ShotMode::ReplayRecords) {
        branch = (forced_records[action.record] != 0) ^ correction;
        const std::optional<double> log_increment = force_active_branch(probabilities, branch);
        if (!log_increment.has_value()) {
            result.reachable = false;
            return;
        }
        result.log_probability += *log_increment;
    } else {
        if (forced_record_mask_[action.record] != 0) {
            branch = (forced_record_values_[action.record] != 0) ^ correction;
            [[maybe_unused]] const std::optional<double> forced =
                force_active_branch(probabilities, branch);
            assert(forced.has_value() &&
                   "forced continuation measurement branch must be reachable");
            forced_record_mask_[action.record] = 0;
        } else {
            branch = sample_active_branch(probabilities);
        }
    }
    assign_symbol(action.branch, branch);
    const double branch_probability = probabilities.for_branch(branch);
    collapse_active_measurement<Backend>(state_, action.measurement, action.kernel, branch,
                                         branch_probability);
    records_[action.record] = static_cast<uint8_t>(branch ^ correction);
}

template <Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteDormantMeasurement& action,
                              std::span<const uint8_t> forced_records,
                              ReplayResult& result) noexcept {
    const bool correction = evaluate(action.correction);
    bool branch = false;
    if constexpr (Mode == ShotMode::ReplayRecords) {
        branch = (forced_records[action.record] != 0) ^ correction;
        result.log_probability += kLogHalf;
    } else {
        if (forced_record_mask_[action.record] != 0) {
            branch = (forced_record_values_[action.record] != 0) ^ correction;
            forced_record_mask_[action.record] = 0;
        } else {
            branch = sample_dormant_branch();
        }
    }
    assign_symbol(action.branch, branch);
    records_[action.record] = static_cast<uint8_t>(branch ^ correction);
}

template <Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteClassicalRecord& action,
                              std::span<const uint8_t> forced_records,
                              ReplayResult& result) noexcept {
    records_[action.record] = static_cast<uint8_t>(evaluate(action.outcome));
    if constexpr (Mode == ShotMode::ReplayRecords) {
        if (records_[action.record] != forced_records[action.record]) {
            result.reachable = false;
        }
    } else if (forced_record_mask_[action.record] != 0) {
        assert(records_[action.record] == forced_record_values_[action.record] &&
               "forced continuation classical record must match its deterministic value");
        forced_record_mask_[action.record] = 0;
    }
}

void Executor::execute_action(const ExecutablePlan::ExecuteSymbolDefinition& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    assign_symbol(action.symbol, evaluate(action.value));
}

template <Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteControlTable& action,
                              std::span<const uint8_t> forced_records,
                              ReplayResult& result) noexcept {
    uint32_t entry_index = 0;
    for (uint32_t i = 0; i < action.num_inputs; ++i) {
        entry_index =
            (entry_index << 1) |
            static_cast<uint32_t>(evaluate(plan_->control_table_inputs_[action.input_begin + i]));
    }
    const uint32_t entry = plan_->control_table_entries_[action.entry_begin + entry_index];
    for (uint32_t j = 0; j < action.num_outputs; ++j) {
        const bool bit = ((entry >> (action.num_outputs - 1 - j)) & 1U) != 0;
        const uint32_t symbol = plan_->control_table_outputs_[action.output_begin + j];
        assign_symbol(symbol, bit);
        if (action.write_records) {
            const uint32_t record = plan_->control_table_records_[action.output_begin + j];
            records_[record] = static_cast<uint8_t>(bit);
            if constexpr (Mode == ShotMode::ReplayRecords) {
                if (records_[record] != forced_records[record]) {
                    result.reachable = false;
                }
            } else if (forced_record_mask_[record] != 0) {
                assert(records_[record] == forced_record_values_[record] &&
                       "forced continuation table record must match its deterministic value");
                forced_record_mask_[record] = 0;
            }
        }
    }
}

template <Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteReadoutNoise& action,
                              std::span<const uint8_t>, ReplayResult& result) noexcept {
    if constexpr (Mode == ShotMode::ReplayRecords) {
        result.reachable = false;
    } else {
        const bool source = evaluate(action.source);
        bool flip = false;
        if constexpr (Mode == ShotMode::UseExternalInputs) {
            const ReadoutNoiseInput& input = readout_inputs_[action.site];
            flip = source ? input.flip_one : input.flip_zero;
        } else if constexpr (Mode == ShotMode::FixedFaultCount) {
            const uint32_t fault_site =
                static_cast<uint32_t>(plan_->noise_sites_.size()) + action.site;
            assert((forced_fault_cursor_ >= forced_fault_sites_.size() ||
                    forced_fault_sites_[forced_fault_cursor_] >= fault_site) &&
                   "conditioned readout sites must be consumed in circuit order");
            if (forced_fault_cursor_ < forced_fault_sites_.size() &&
                forced_fault_sites_[forced_fault_cursor_] == fault_site) {
                flip = true;
                ++forced_fault_cursor_;
            }
        } else {
            const double probability = source ? action.prob_one_to_zero : action.prob_zero_to_one;
            flip = detail::choose_branch(
                       detail::BranchChoice::Readout, std::array{1 - probability, probability},
                       [&](const auto&) noexcept {
                           return unsigned(probability >= 1.0 ||
                                           (probability > 0.0 && rng_.next_double() < probability));
                       }) != 0;
        }
        assign_symbol(action.flip, flip);
        // The prepared source preserves the corrected outcome even when record
        // output is omitted and measurements share one scratch slot.
        records_[action.record] = static_cast<uint8_t>(source ^ flip);
    }
}

void Executor::execute_action(const ExecutablePlan::ExecuteDetector& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    const bool outcome = evaluate_record_parity(action.outcome);
    detectors_[action.detector] = static_cast<uint8_t>(outcome);
    discarded_ |= action.postselected && outcome;
}

void Executor::execute_action(const ExecutablePlan::ExecuteObservable& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    observables_[action.observable] = static_cast<uint8_t>(evaluate_observable(action.outcome));
}

void Executor::execute_action(const ExecutablePlan::ExecuteExpectation& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    if (output_mode_ == BatchOutputMode::AggregateSurvivors) {
        return;
    }
    assert(action.exp_val < exp_vals_.size() && "expectation slot must be preallocated");
    if (!action.active.has_value()) {
        // Outputs are overwritten instead of cleared at each shot. This store
        // also prevents stale values when a continuation changes the planner's
        // classification of the same probe from active to exact zero.
        exp_vals_[action.exp_val] = 0.0;
        return;
    }
    const bool sign = evaluate(action.active->sign);
    // A prepared identity can carry a live frame's width bound even on a narrower shot.
    if (action.active->projection.is_identity()) {
        exp_vals_[action.exp_val] = sign ? -1.0 : 1.0;
        return;
    }
    const double value = expectation_value(state_, action.active->projection);
    exp_vals_[action.exp_val] = sign ? -value : value;
}

void Executor::trap_instrument(uint32_t site, uint8_t source, bool destination_pending) noexcept {
    pending_trap_ = InstrumentTrap{InstrumentSiteId{site}, source, destination_pending};
}

void Executor::finish_instrument_fire(uint32_t site, uint32_t destination_flip, uint8_t source,
                                      const InstrumentDistribution& distribution) noexcept {
    assert(distribution.p_fire[source] > 0.0 &&
           "a fired instrument source must have positive mass");
    const auto& p = distribution.p_computational_dest[source];
    const unsigned destination = detail::choose_branch(
        detail::BranchChoice::DestinationPartition,
        std::array{p[0], p[1], distribution.p_fire[source] - p[0] - p[1]},
        [&](const auto& masses) noexcept {
            const double draw = rng_.next_double() * distribution.p_fire[source];
            return draw < masses[0] ? 0U : draw < masses[0] + masses[1] ? 1U : 2U;
        });
    if (destination == 2) {
        trap_instrument(site, source, false);
    } else if (destination != source) {
        assign_symbol(destination_flip, true);
    }
}

void Executor::execute_instrument(
    const ExecutablePlan::ExecuteClassicalInstrument& action) noexcept {
    assert(action.site < plan_->instrument_distributions_.size() &&
           "instrument action must reference a prepared distribution");
    const InstrumentDistribution& distribution = plan_->instrument_distributions_[action.site];
    assign_symbol(action.destination_flip, false);
    const uint8_t source = static_cast<uint8_t>(evaluate(action.sign));
    const double fire_probability = distribution.p_fire[source];
    const unsigned selected = detail::choose_branch(
        detail::BranchChoice::Source,
        std::array{source == 0 ? fire_probability : 0.0, source == 1 ? fire_probability : 0.0,
                   1 - fire_probability},
        [&](const auto&) noexcept {
            return rng_.next_double() < fire_probability ? static_cast<unsigned>(source) : 2U;
        });
    if (selected < 2) {
        finish_instrument_fire(action.site, action.destination_flip, source, distribution);
    }
}

void Executor::execute_instrument(
    const ExecutablePlan::ExecuteDormantInstrumentTrap& action) noexcept {
    assert(action.site < plan_->instrument_distributions_.size() &&
           "instrument action must reference a prepared distribution");
    const InstrumentDistribution& distribution = plan_->instrument_distributions_[action.site];
    const double mass = distribution.p_fire[0] + distribution.p_fire[1];
    const unsigned source =
        detail::choose_branch(detail::BranchChoice::Source,
                              std::array{distribution.p_fire[0], distribution.p_fire[1], 2 - mass},
                              [&](const auto& masses) noexcept {
                                  if (rng_.next_double() * 2.0 >= mass)
                                      return 2U;
                                  return rng_.next_double() * mass < masses[0] ? 0U : 1U;
                              });
    if (source < 2)
        trap_instrument(action.site, static_cast<uint8_t>(source), true);
}

template <ExecutorBackend Backend, typename Action>
void Executor::execute_quantum_instrument(const Action& action) noexcept {
    constexpr bool kActivatesCoordinate =
        std::is_same_v<Action, ExecutablePlan::ExecuteMeasuredInstrumentActivation>;
    constexpr bool kActivatesNewX =
        std::is_same_v<Action, ExecutablePlan::ExecuteNewXInstrumentActivation>;
    static_assert(std::is_same_v<Action, ExecutablePlan::ExecuteActiveInstrument> ||
                  kActivatesCoordinate || kActivatesNewX);

    assert(action.site < plan_->instrument_distributions_.size() &&
           "instrument action must reference a prepared distribution");
    const InstrumentDistribution& distribution = plan_->instrument_distributions_[action.site];
    assign_symbol(action.destination_flip, false);
    if constexpr (kActivatesCoordinate) {
        activate_zero_coordinate(state_);
    }
    const bool sign = evaluate(action.sign);
    const MeasurementProbabilities eigen_populations = [&]() noexcept {
        if constexpr (kActivatesNewX) {
            // Under the State normalization invariant, the clean |0> coordinate has
            // exact half populations in the X eigenbasis. Using those semantic values
            // retains any residual floating-point norm drift instead of reducing and
            // renormalizing it inside this activation.
            return MeasurementProbabilities{0.5, 0.5};
        } else {
            return measurement_probabilities(state_, action.measurement);
        }
    }();
    const double total = eigen_populations.total();
    const double epsilon = kMeasurementDustEpsilon * total;
    const double physical_zero = eigen_populations.for_branch(sign);
    const double physical_one = eigen_populations.for_branch(!sign);
    const double fire_zero =
        physical_zero <= epsilon ? 0.0 : distribution.p_fire[0] * physical_zero;
    const double fire_one = physical_one <= epsilon ? 0.0 : distribution.p_fire[1] * physical_one;
    const unsigned selected = detail::choose_branch(
        detail::BranchChoice::Source, std::array{fire_zero, fire_one, total - fire_zero - fire_one},
        [&](const auto& masses) noexcept {
            const double draw = rng_.next_double() * total;
            return draw < masses[0] ? 0U : draw < masses[0] + masses[1] ? 1U : 2U;
        });
    const std::optional<uint8_t> fired_source =
        selected < 2 ? std::optional<uint8_t>(static_cast<uint8_t>(selected)) : std::nullopt;

    if (!fired_source.has_value()) {
        const double factor_zero = std::sqrt(1.0 - distribution.p_fire[static_cast<uint8_t>(sign)]);
        const double factor_one = std::sqrt(1.0 - distribution.p_fire[static_cast<uint8_t>(!sign)]);
        const double no_fire_probability = factor_zero * factor_zero * eigen_populations.zero +
                                           factor_one * factor_one * eigen_populations.one;
        assert(no_fire_probability > 0.0 &&
               "a selected no-fire branch must have positive probability");
        if constexpr (kActivatesNewX) {
            if (action.kernel == NewXInstrumentKernel::Scalar) {
                apply_new_x_instrument_no_fire(state_, factor_zero, factor_one,
                                               no_fire_probability);
            } else if constexpr (Backend == ExecutorBackend::Avx2 ||
                                 Backend == ExecutorBackend::Avx512) {
                apply_new_x_instrument_no_fire_avx2(state_, factor_zero, factor_one,
                                                    no_fire_probability);
            } else {
                assert(false && "scalar executor requires scalar new-X instrument actions");
                apply_new_x_instrument_no_fire(state_, factor_zero, factor_one,
                                               no_fire_probability);
            }
        } else {
            apply_instrument_no_fire(state_, action.measurement.pauli, factor_zero, factor_one,
                                     no_fire_probability);
        }
        return;
    }

    const bool eigen_branch = (*fired_source != 0) ^ sign;
    if constexpr (kActivatesNewX) {
        collapse_new_x_instrument_source(state_, eigen_branch,
                                         eigen_populations.for_branch(eigen_branch));
    } else {
        collapse_instrument_source(state_, action.measurement.pauli, eigen_branch,
                                   eigen_populations.for_branch(eigen_branch));
    }
    finish_instrument_fire(action.site, action.destination_flip, *fired_source, distribution);
}

template <ExecutorBackend Backend>
void Executor::execute_instrument(const ExecutablePlan::ExecuteActiveInstrument& action) noexcept {
    execute_quantum_instrument<Backend>(action);
}

template <ExecutorBackend Backend>
void Executor::execute_instrument(
    const ExecutablePlan::ExecuteMeasuredInstrumentActivation& action) noexcept {
    execute_quantum_instrument<Backend>(action);
}

template <ExecutorBackend Backend>
void Executor::execute_instrument(
    const ExecutablePlan::ExecuteNewXInstrumentActivation& action) noexcept {
    execute_quantum_instrument<Backend>(action);
}

template <ExecutorBackend Backend, Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteInstrument& action,
                              std::span<const uint8_t>, ReplayResult& result) noexcept {
    if constexpr (Mode == ShotMode::ReplayRecords) {
        result.reachable = false;
    } else {
        std::visit(
            [&](const auto& instrument) noexcept {
                using T = std::decay_t<decltype(instrument)>;
                if constexpr (std::is_same_v<T, ExecutablePlan::ExecuteClassicalInstrument> ||
                              std::is_same_v<T, ExecutablePlan::ExecuteDormantInstrumentTrap>) {
                    execute_instrument(instrument);
                } else {
                    execute_instrument<Backend>(instrument);
                }
            },
            action.form);
    }
}

template <Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteBoundary& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    if constexpr (Mode == ShotMode::SampleNoise) {
        sample_presampled_noise(action.noise_begin, action.noise_end);
    }
}

PauliStringView Executor::map_frame_pauli(uint32_t pauli) noexcept {
    assert(frame_.has_value() && frame_->running &&
           "frame actions run through run_frame_shot or replay_frame_shot");
    frame_->changed = true;
    frame_->frame.map(plan_->frame_pauli_x(pauli), plan_->frame_pauli_z(pauli), frame_->mapped);
    return frame_->mapped.view();
}

void Executor::execute_action(const ExecutablePlan::ExecuteFrameClifford& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    if (!evaluate(action.condition)) {
        return;
    }
    const CliffordRotation rotation = action.sign && evaluate(*action.sign)
                                          ? invert_clifford_rotation(action.rotation)
                                          : action.rotation;
    if (action.fixed_by_frame) {
        assert(frame_.has_value() && frame_->running &&
               "frame actions run through run_frame_shot or replay_frame_shot");
        frame_->changed = true;
        if (action.x_only) {
            frame_->frame.rotate_fixed_x_clifford(plan_->frame_pauli_x(action.pauli), rotation);
        } else {
            frame_->frame.rotate_fixed_clifford(plan_->frame_pauli(action.pauli), rotation);
        }
    } else {
        frame_->frame.rotate_clifford(map_frame_pauli(action.pauli), rotation);
    }
}

void Executor::execute_action(const ExecutablePlan::ExecuteFrameRelease& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    assert(frame_.has_value() && frame_->running &&
           "frame actions run through run_frame_shot or replay_frame_shot");
    frame_->changed = true;
    frame_->frame.release(plan_->frame_pauli_x(action.pauli), plan_->frame_pauli_z(action.pauli),
                          action.pivot, action.width, state_.active_width());
}

void Executor::execute_action(const ExecutablePlan::ExecuteFrameRetirement&,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    assert(frame_.has_value() && frame_->running &&
           "frame actions run through run_frame_shot or replay_frame_shot");
    // Each stabilizer the plan relied on came from a measurement that left
    // its coordinate dormant, so no coefficients remain.
    assert(state_.active_width() == 0 && "a retired frame has no active coordinates");
    if (frame_->changed) {
        frame_->frame.reset();
        frame_->changed = false;
    }
}

void Executor::execute_action(const ExecutablePlan::ExecuteFrameExpectation& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    if (output_mode_ == BatchOutputMode::AggregateSurvivors) {
        return;
    }
    assert(action.exp_val < exp_vals_.size() && "expectation slot must be preallocated");
    assert(frame_.has_value() && frame_->running &&
           "frame actions run through run_frame_shot or replay_frame_shot");
    frame_->frame.map(plan_->frame_pauli_x(action.pauli), plan_->frame_pauli_z(action.pauli),
                      frame_->mapped);
    const PauliStringView axis = frame_->mapped.view();
    const uint32_t width = state_.active_width();
    if (OnlineFrame::dormant_x(axis, width).has_value()) {
        exp_vals_[action.exp_val] = 0.0;
        return;
    }
    const ActivePauli active = OnlineFrame::active(axis, width);
    const bool sign = evaluate(action.sign) ^ axis.sign();
    if (active.is_identity()) {
        exp_vals_[action.exp_val] = sign ? -1.0 : 1.0;
        return;
    }
    const double value = expectation_value(state_, prepare_pauli_unchecked(active, width));
    exp_vals_[action.exp_val] = sign ? -value : value;
}

void Executor::execute_action(const ExecutablePlan::ExecuteFrameRotation& action,
                              std::span<const uint8_t>, ReplayResult&) noexcept {
    if (action.condition && !evaluate(*action.condition)) {
        return;
    }
    const PauliStringView axis = map_frame_pauli(action.pauli);
    const bool sign = evaluate(action.sign) ^ axis.sign();
    const uint32_t width = state_.active_width();
    if (const auto dormant = OnlineFrame::dormant_x(axis, width)) {
        if (width == state_.max_active_width()) {
            // Activation boundary. Stopping like a discarded shot keeps the
            // dispatch loop free of another test.
            frame_->needs_storage = true;
            discarded_ = true;
            return;
        }
        frame_->frame.promote(axis, *dormant, width);
        apply_promotion(state_, action.rotation, sign);
        return;
    }
    const ActivePauli active = OnlineFrame::active(axis, width);
    if (!active.is_identity()) {
        apply_rotation(
            state_,
            {prepare_pauli_unchecked(active, width), action.rotation.cosine, action.rotation.sine},
            sign);
    }
}

template <Executor::ShotMode Mode>
void Executor::execute_action(const ExecutablePlan::ExecuteFrameMeasurement& action,
                              std::span<const uint8_t> forced_records,
                              ReplayResult& result) noexcept {
    assert(forced_record_mask_[action.record] == 0 &&
           "frame plans have no continuation that forces a record");
    const PauliStringView axis = map_frame_pauli(action.pauli);
    // The frame maps the plan's unsigned Pauli to a signed one. Branches below
    // refer to the unsigned mapped Pauli; the symbol and record refer to the
    // plan's.
    const bool frame_sign = axis.sign();
    const bool correction = evaluate(action.correction);
    [[maybe_unused]] bool forced_branch = false;
    if constexpr (Mode == ShotMode::ReplayRecords) {
        forced_branch = (forced_records[action.record] != 0) ^ correction ^ frame_sign;
    }
    const uint32_t width = state_.active_width();
    bool branch = false;
    if (const auto dormant = OnlineFrame::dormant_x(axis, width)) {
        if constexpr (Mode == ShotMode::ReplayRecords) {
            branch = forced_branch;
            result.log_probability += kLogHalf;
        } else {
            branch = sample_dormant_branch();
        }
        frame_->frame.measure_dormant(axis, *dormant, branch);
    } else if (const ActivePauli active = OnlineFrame::active(axis, width); active.is_identity()) {
        // Only dormant Z factors remain, so the unsigned Pauli has eigenvalue +1.
        if constexpr (Mode == ShotMode::ReplayRecords) {
            if (forced_branch) {
                result.reachable = false;
                return;
            }
        }
    } else {
        const uint32_t pivot = OnlineFrame::measurement_pivot(active);
        const PreparedMeasurement measurement = prepare_measurement_unchecked(active, width, pivot);
        const MeasurementProbabilities probabilities =
            measurement_probabilities(state_, measurement);
        if constexpr (Mode == ShotMode::ReplayRecords) {
            branch = forced_branch;
            const std::optional<double> log_increment = force_active_branch(probabilities, branch);
            if (!log_increment.has_value()) {
                result.reachable = false;
                return;
            }
            result.log_probability += *log_increment;
        } else {
            branch = sample_active_branch(probabilities);
        }
        collapse_measurement(state_, measurement, branch, probabilities.for_branch(branch));
        frame_->frame.finish_active_measurement(active, pivot, width, branch);
    }
    const bool eigenvalue = branch ^ frame_sign;
    assign_symbol(action.branch, eigenvalue);
    records_[action.record] = static_cast<uint8_t>(eigenvalue ^ correction);
}

template <ExecutorBackend Backend, Executor::ShotMode Mode, Executor::IntraShotMode IntraShot>
ReplayResult Executor::execute_actions(std::span<const uint8_t> forced_records,
                                       uint32_t begin) noexcept {
    ReplayResult result;
    assert(begin <= plan_->actions_.size() && "execution offset must be inside the action stream");
    size_t action_index = begin;
    while (action_index < plan_->actions_.size()) {
        // Reuse the dispatch loop bound so eager execution needs no
        // per-action test and sparse noise only interrupts at firing sites.
        size_t end = plan_->actions_.size();
        if constexpr (Mode == ShotMode::SampleNoise) {
            sample_lazy_noise(static_cast<uint32_t>(action_index));
            end = std::min(end, static_cast<size_t>(next_noise_action_));
        }
        for (; action_index < end; ++action_index) {
            const ExecutablePlan::Action& action = plan_->actions_[action_index];
            std::visit(
                [&](const auto& typed) noexcept {
                    using T = std::decay_t<decltype(typed)>;
                    if constexpr (std::is_same_v<T, ExecutablePlan::ExecuteBoundary> ||
                                  std::is_same_v<T, ExecutablePlan::ExecuteReadoutNoise> ||
                                  std::is_same_v<T, ExecutablePlan::ExecuteDormantMeasurement> ||
                                  std::is_same_v<T, ExecutablePlan::ExecuteFrameMeasurement> ||
                                  std::is_same_v<T, ExecutablePlan::ExecuteClassicalRecord> ||
                                  std::is_same_v<T, ExecutablePlan::ExecuteControlTable>) {
                        execute_action<Mode>(typed, forced_records, result);
                    } else if constexpr (std::is_same_v<T, ExecutablePlan::ExecuteRotation>) {
                        execute_action<Backend, IntraShot>(typed, forced_records, result);
                    } else if constexpr (std::is_same_v<T, ExecutablePlan::ExecuteFusedRotation> ||
                                         std::is_same_v<
                                             T, ExecutablePlan::ExecuteDynamicFusedRotation> ||
                                         std::is_same_v<T, ExecutablePlan::ExecutePromotion>) {
                        execute_action<IntraShot>(typed, forced_records, result);
                    } else if constexpr (std::is_same_v<T,
                                                        ExecutablePlan::ExecuteActiveMeasurement> ||
                                         std::is_same_v<T, ExecutablePlan::ExecuteInstrument>) {
                        execute_action<Backend, Mode>(typed, forced_records, result);
                    } else {
                        execute_action(typed, forced_records, result);
                    }
                },
                action);
            if constexpr (Mode == ShotMode::ReplayRecords) {
                if (!result.reachable) {
                    return result;
                }
            }
            if (discarded_) {
                return result;
            }
            if (pending_trap_.has_value()) {
                return result;
            }
        }
    }
    if constexpr (Mode == ShotMode::SampleNoise) {
        // Preserve the complete symbol assignment for callers inspecting a
        // finished shot, including sites with no consuming action.
        sample_lazy_noise(static_cast<uint32_t>(plan_->actions_.size()));
    }
    return result;
}

template <Executor::ShotMode Mode>
ReplayResult Executor::execute_actions_for_backend(std::span<const uint8_t> forced_records,
                                                   uint32_t begin) noexcept {
    if (intra_shot_workers_ > 1) {
        switch (backend_) {
            case ExecutorBackend::Scalar:
                return execute_actions<ExecutorBackend::Scalar, Mode, IntraShotMode::OpenMP>(
                    forced_records, begin);
            case ExecutorBackend::Neon:
#if defined(CLIFFT_ENABLE_APPLE_NEON)
                return execute_actions<ExecutorBackend::Neon, Mode, IntraShotMode::OpenMP>(
                    forced_records, begin);
#else
                break;
#endif
            case ExecutorBackend::Avx2:
#if defined(CLIFFT_ENABLE_X86_RUNTIME_DISPATCH)
                return execute_actions<ExecutorBackend::Avx2, Mode, IntraShotMode::OpenMP>(
                    forced_records, begin);
#else
                break;
#endif
            case ExecutorBackend::Avx512:
#if defined(CLIFFT_ENABLE_X86_RUNTIME_DISPATCH)
                return execute_actions<ExecutorBackend::Avx512, Mode, IntraShotMode::OpenMP>(
                    forced_records, begin);
#else
                break;
#endif
        }
        assert(false && "unhandled sampling executor backend");
        return {};
    }
    switch (backend_) {
        case ExecutorBackend::Scalar:
            return execute_actions<ExecutorBackend::Scalar, Mode, IntraShotMode::Serial>(
                forced_records, begin);
        case ExecutorBackend::Neon:
#if defined(CLIFFT_ENABLE_APPLE_NEON)
            return execute_actions<ExecutorBackend::Neon, Mode, IntraShotMode::Serial>(
                forced_records, begin);
#else
            break;
#endif
        case ExecutorBackend::Avx2:
#if defined(CLIFFT_ENABLE_X86_RUNTIME_DISPATCH)
            return execute_actions<ExecutorBackend::Avx2, Mode, IntraShotMode::Serial>(
                forced_records, begin);
#else
            break;
#endif
        case ExecutorBackend::Avx512:
#if defined(CLIFFT_ENABLE_X86_RUNTIME_DISPATCH)
            return execute_actions<ExecutorBackend::Avx512, Mode, IntraShotMode::Serial>(
                forced_records, begin);
#else
            break;
#endif
    }
    assert(false && "unhandled sampling executor backend");
    return {};
}

bool Executor::evaluate(ExecutablePlan::PreparedExpression expression) const noexcept {
    assert(expression.register_id < plan_->expression_register_constants_.size() &&
           expression.register_id < expression_registers_.size() &&
           "prepared affine expression must refer to the active register file");
    return expression_registers_[expression.register_id] != 0;
}

bool Executor::evaluate_observable(
    const ExecutablePlan::PreparedObservableValue& value) const noexcept {
    if (const auto* expression = std::get_if<ExecutablePlan::PreparedExpression>(&value)) {
        return evaluate(*expression);
    }
    return evaluate_record_parity(std::get<ExecutablePlan::PreparedRecordParity>(value));
}

bool Executor::evaluate_record_parity(ExecutablePlan::PreparedRecordParity parity) const noexcept {
    const size_t end = static_cast<size_t>(parity.begin) + parity.count;
    assert(end <= plan_->record_parity_terms_.size() &&
           "prepared record parity must stay in its term tape");
    bool outcome = parity.constant;
    for (size_t term = parity.begin; term < end; ++term) {
        outcome ^= records_[plan_->record_parity_terms_[term]] != 0;
    }
    return outcome;
}

bool Executor::sample_active_branch(MeasurementProbabilities probabilities) noexcept {
    const MeasurementBranchClassification classification =
        classify_measurement_branch(probabilities);
    switch (classification.kind) {
        case MeasurementBranchKind::Random:
            return detail::choose_branch(
                       detail::BranchChoice::Measurement,
                       std::array{probabilities.zero, probabilities.one},
                       [&](const auto& masses) noexcept {
                           return static_cast<unsigned>(
                               rng_.next_double() * probabilities.total() >= masses[0]);
                       }) != 0;
        case MeasurementBranchKind::DeterministicZero:
            dust_clamps_ += static_cast<uint64_t>(classification.clamped_dust);
            return false;
        case MeasurementBranchKind::DeterministicOne:
            dust_clamps_ += static_cast<uint64_t>(classification.clamped_dust);
            return true;
    }
    assert(false && "unhandled measurement branch classification");
    return false;
}

std::optional<double> Executor::force_active_branch(MeasurementProbabilities probabilities,
                                                    bool branch) noexcept {
    const MeasurementBranchClassification classification =
        classify_measurement_branch(probabilities);
    dust_clamps_ += static_cast<uint64_t>(classification.clamped_dust);
    switch (classification.kind) {
        case MeasurementBranchKind::Random:
            return std::log(probabilities.for_branch(branch) / probabilities.total());
        case MeasurementBranchKind::DeterministicZero:
            return branch ? std::nullopt : std::optional<double>{0.0};
        case MeasurementBranchKind::DeterministicOne:
            return branch ? std::optional<double>{0.0} : std::nullopt;
    }
    assert(false && "unhandled measurement branch classification");
    return std::nullopt;
}

bool Executor::sample_dormant_branch() noexcept {
    return detail::choose_branch(detail::BranchChoice::Measurement, std::array{0.5, 0.5},
                                 [&](const auto& masses) noexcept {
                                     return static_cast<unsigned>(rng_.next_double() >= masses[0]);
                                 }) != 0;
}

}  // namespace clifft::sampling
