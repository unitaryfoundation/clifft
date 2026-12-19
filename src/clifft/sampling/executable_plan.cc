#include "clifft/sampling/executable_plan.h"

#include "clifft/sampling/executable_plan_builder.h"
#include "clifft/sampling/state.h"
#include "clifft/util/numeric.h"

#include <algorithm>
#include <cassert>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace clifft::sampling {

bool ExecutablePlan::is_run_turn(const Action& action) noexcept {
    const auto* clifford = std::get_if<ExecuteFrameClifford>(&action);
    return clifford != nullptr && clifford->fixed_by_frame &&
           (clifford->rotation == CliffordRotation::SQRT ||
            clifford->rotation == CliffordRotation::SQRT_DAG);
}

void ExecutablePlan::prepare_joint_measurements() {
    if (!uses_runtime_frame() || initial_active_width_ != 0 || peak_active_width_ > 1) {
        return;
    }
    // The only quantum work before the run can be preparing one active qubit.
    // After the run the state is disposable, but all readouts must commute.
    size_t start = 0;
    size_t turns = 0;
    size_t measurements = 0;
    const PreparedPromotion* promotion = nullptr;
    bool retired = false;
    for (size_t i = 0; i < actions_.size(); ++i) {
        const auto& action = actions_[i];
        if (const auto* prepare = std::get_if<ExecutePromotion>(&action)) {
            if (promotion || turns != 0)
                return;
            promotion = &prepare->promotion;
        } else if (const auto* turn = std::get_if<ExecuteFrameClifford>(&action)) {
            if (turns == 0)
                start = i;
            if (!turn->x_only || i != start + turns || !is_run_turn(action))
                return;
            ++turns;
        } else if (std::holds_alternative<ExecuteFrameMeasurement>(action)) {
            if (turns == 0 || retired)
                return;
            ++measurements;
        } else if (std::holds_alternative<ExecuteFrameRetirement>(action)) {
            if (measurements == 0)
                return;
            retired = true;
        } else if (!std::holds_alternative<ExecuteClassicalRecord>(action) &&
                   !std::holds_alternative<ExecuteSymbolDefinition>(action) &&
                   !std::holds_alternative<ExecuteDormantMeasurement>(action) &&
                   !std::holds_alternative<ExecuteDetector>(action) &&
                   !std::holds_alternative<ExecuteObservable>(action)) {
            return;
        }
    }
    // Shared execution collects runs of at least two turns. Bound both the
    // commutation work and the mask storage, including padding for short masks.
    constexpr uint64_t kMaxWordPairs = 16 * 1024 * 1024;
    const size_t words = (measurements + 63) / 64;
    if (turns < 2 || measurements == 0 ||
        turns + measurements > kMaxWordPairs / measurements / frame_words() ||
        turns > kMaxWordPairs / 64 / words) {
        return;
    }

    const bool active = promotion != nullptr;
    auto joint = std::make_shared<JointMeasurements>();
    joint->measurements.reserve(measurements);
    joint->initial.resize(words);
    std::map<uint32_t, uint32_t> pivots;
    for (const auto& action : actions_) {
        const auto* m = std::get_if<ExecuteFrameMeasurement>(&action);
        if (!m) {
            continue;
        }
        const auto axis = frame_pauli(m->pauli);
        for (const auto& previous : joint->measurements) {
            if (!axis.commutes(previous.view())) {
                return;
            }
        }

        // A product of commuting measurements has the XOR of their outcomes.
        // Eliminate repeated dormant X pivots here. Conjugation by any fired
        // turns preserves the product, including its sign.
        const auto j = static_cast<uint32_t>(joint->measurements.size());
        const size_t before = joint->products.size();
        PauliString row(axis);
        for (;;) {
            const uint32_t k = lowest_bit_at_or_above(row.x(), active);
            if (k >= frame_width_) {
                break;
            }
            const auto pivot = pivots.find(k);
            if (pivot == pivots.end()) {
                break;
            }
            row.right_multiply(joint->measurements[pivot->second].view());
            joint->products.emplace_back(j, pivot->second);
        }

        // Keep the original if a turn would start affecting this measurement.
        // A wide pivot could otherwise spread each fault to many more rows.
        if (joint->products.size() != before) {
            for (size_t t = 0; t < turns; ++t) {
                const auto& turn = std::get<ExecuteFrameClifford>(actions_[start + t]);
                const auto turn_axis = frame_pauli(turn.pauli);
                if (!turn_axis.commutes(row.view()) && turn_axis.commutes(axis)) {
                    row = PauliString(axis);
                    joint->products.resize(before);
                    break;
                }
            }
        }
        const uint32_t k = lowest_bit_at_or_above(row.x(), active);
        if (k < frame_width_) {
            pivots.try_emplace(k, j);
        }
        if (!row.x().is_zero() || (active && row.z().bit_get(0)) || row.sign()) {
            joint->initial[j / 64] |= uint64_t{1} << (j % 64);
        }
        joint->measurements.push_back(std::move(row));
    }

    // The turns commute, so firing one cannot change which rows another affects.
    joint->affected.resize(words * turns);
    for (size_t t = 0; t < turns; ++t) {
        const auto& turn = std::get<ExecuteFrameClifford>(actions_[start + t]);
        const auto axis = frame_pauli(turn.pauli);
        for (size_t j = 0; j < measurements; ++j) {
            if (!axis.commutes(joint->measurements[j].view())) {
                joint->affected[t * words + j / 64] |= uint64_t{1} << (j % 64);
            }
        }
    }
    if (promotion) {
        // The two possible preparations differ by Z. Compute the probabilities
        // once and let each shot exchange the X and Y outcome labels as needed.
        State state(1);
        apply_promotion(state, *promotion, false);
        auto& probabilities = joint->active_probabilities.emplace();
        for (unsigned i = 1; i <= probabilities.size(); ++i) {
            const ActivePauli axis{i & 1U, i >> 1};
            probabilities[i - 1] =
                measurement_probabilities(state, prepare_measurement_unchecked(axis, 1, 0));
        }
    }
    joint_measurements_ = std::move(joint);
}

uint32_t ExecutablePlan::num_postselected_detectors() const noexcept {
    uint32_t count = 0;
    for (const auto& action : actions_) {
        if (const auto* detector = std::get_if<ExecuteDetector>(&action)) {
            count += detector->postselected;
        }
    }
    return count;
}

bool ExecutablePlan::has_reusable_unitary_prefix() const noexcept {
    uint32_t width = initial_active_width_;
    bool measured = false;
    uint64_t prefix_work = 0;
    uint64_t suffix_work = 0;
    const auto add_work = [&](uint64_t work) noexcept {
        uint64_t& target = measured ? suffix_work : prefix_work;
        target = saturating_add_u64(target, work);
    };
    for (const auto& action : actions_) {
        const bool rejected = std::visit(
            [&](const auto& typed) noexcept {
                using T = std::decay_t<decltype(typed)>;
                if constexpr (std::is_same_v<T, ExecuteActiveMeasurement>) {
                    measured = true;
                    --width;
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteDormantMeasurement>) {
                    measured = true;
                    // Conservatively reject dormant branches that feed later expressions so
                    // classical feedback cannot double groups without shrinking active width.
                    return !expression_dependencies_.dependent_registers(typed.branch).empty();
                } else if constexpr (std::is_same_v<T, ExecutePromotion>) {
                    if (measured) {
                        return true;
                    }
                    add_work(saturating_multiply_u64(uint64_t{1} << width, 4));
                    ++width;
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteRotation>) {
                    add_work(saturating_multiply_u64(uint64_t{1} << width, 4));
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteFusedRotation>) {
                    const auto& rot = fused_rotations_[typed.rotation_index].rotation();
                    add_work(saturating_multiply_u64(uint64_t{1} << rot.active_width,
                                                     uint64_t{2} << rot.orbit_rank));
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteDynamicFusedRotation>) {
                    const auto& rot =
                        dynamic_fused_rotations_[typed.rotation_index].variants.front().rotation();
                    add_work(saturating_multiply_u64(uint64_t{1} << rot.active_width,
                                                     uint64_t{2} << rot.orbit_rank));
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteControlTable>) {
                    for (uint32_t j = 0; j < typed.num_outputs; ++j) {
                        const uint32_t sym = control_table_outputs_[typed.output_begin + j];
                        if (!expression_dependencies_.dependent_registers(sym).empty()) {
                            return true;
                        }
                    }
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteClassicalRecord> ||
                                     std::is_same_v<T, ExecuteSymbolDefinition> ||
                                     std::is_same_v<T, ExecuteReadoutNoise> ||
                                     std::is_same_v<T, ExecuteDetector> ||
                                     std::is_same_v<T, ExecuteObservable> ||
                                     std::is_same_v<T, ExecuteExpectation> ||
                                     std::is_same_v<T, ExecuteInstrument> ||
                                     std::is_same_v<T, ExecuteBoundary>) {
                    return false;
                } else if constexpr (std::is_same_v<T, ExecuteFrameClifford> ||
                                     std::is_same_v<T, ExecuteFrameRotation> ||
                                     std::is_same_v<T, ExecuteFrameMeasurement> ||
                                     std::is_same_v<T, ExecuteFrameExpectation> ||
                                     std::is_same_v<T, ExecuteFrameRetirement> ||
                                     std::is_same_v<T, ExecuteFrameRelease>) {
                    // A frame action is not part of a unitary prefix.
                    return true;
                } else {
                    static_assert(!sizeof(T*), "Unhandled ExecutablePlan action alternative");
                }
            },
            action);
        if (rejected) {
            return false;
        }
    }
    return prefix_work != 0 && suffix_work <= prefix_work;
}

PreparedFusedRotationExecution::PreparedFusedRotationExecution(PreparedFusedRotation rotation,
                                                               ExecutorBackend backend)
    : rotation_(std::move(rotation)) {
    switch (backend) {
        case ExecutorBackend::Scalar:
            break;
        case ExecutorBackend::Neon:
#if defined(CLIFFT_ENABLE_APPLE_NEON)
            sidecar_ = prepare_fused_rotation_neon_sidecar(rotation_);
#endif
            break;
        case ExecutorBackend::Avx2:
#if defined(CLIFFT_ENABLE_X86_RUNTIME_DISPATCH)
            sidecar_ = prepare_fused_rotation_avx2_sidecar(rotation_);
#endif
            break;
        case ExecutorBackend::Avx512:
#if defined(CLIFFT_ENABLE_X86_RUNTIME_DISPATCH)
            sidecar_ = prepare_fused_rotation_avx512_sidecar(rotation_);
#endif
            break;
    }
    assert((sidecar_.storage == nullptr) == (sidecar_.kernel == nullptr) &&
           "fused sidecar storage and serial kernel must be set together");
    assert((sidecar_.kernel == nullptr) == (sidecar_.parallel_kernel == nullptr) &&
           "fused sidecar serial and parallel kernels must be set together");
}

ExecutablePlan::ExecutablePlan(const SamplingPlan& plan)
    : num_qubits_(plan.num_qubits),
      initial_active_width_(plan.initial_active_width),
      peak_active_width_(plan.peak_active_width),
      num_visible_records_(plan.num_visible_records),
      num_hidden_records_(plan.num_hidden_records),
      num_detectors_(plan.num_detectors),
      num_observables_(plan.num_observables),
      num_exp_vals_(plan.num_exp_vals),
      final_tableau_(plan.final_tableau),
      instrument_distributions_(plan.instrument_distributions),
      frame_width_(plan.frame_width) {
    // Widths are exact outside a live frame and upper bounds inside one.
    frame_entry_peak_width_ = initial_active_width_;
    bool frame_live = false;
    for (const PlannedAction& planned : plan.actions) {
        if (std::visit([](const auto& typed) { return FrameAction<decltype(typed)>; },
                       planned.action)) {
            frame_live = true;
        } else if (std::holds_alternative<RetireFrame>(planned.action)) {
            frame_live = false;
        }
        if (!frame_live) {
            frame_entry_peak_width_ = std::max(frame_entry_peak_width_, planned.active_after);
        }
    }
    // Keep construction-only lowering state out of the immutable executable.
    ExecutablePlanBuilder::build(*this, plan);
}

ExecutablePlan ExecutablePlan::compact_outputs(SamplingOutputs outputs, bool early_postselection,
                                               bool survivor_counts) const {
    return ExecutablePlanBuilder::compact_outputs(*this, outputs, early_postselection,
                                                  survivor_counts);
}

std::vector<AffineBool> ExecutablePlan::affine_registers() const {
    std::vector<AffineBool> expressions;
    expressions.reserve(num_expression_registers());
    for (uint8_t constant : expression_register_constants_) {
        expressions.emplace_back(constant != 0);
    }
    for (uint32_t symbol = 0; symbol < num_symbols_; ++symbol) {
        for (uint32_t reg : expression_dependencies_.dependent_registers(symbol)) {
            expressions[reg] ^= AffineBool::symbol(SymbolId{symbol});
        }
    }
    return expressions;
}

std::vector<uint8_t> ExecutablePlan::rotation_sign_registers(bool frame_signs) const {
    std::vector<uint8_t> required(num_expression_registers());
    // Joint readout uses the promotion sign as a per-shot outcome flip.
    // No quantum state needs to be grouped by that sign.
    if (joint_measurements_ && !frame_signs)
        return required;
    // One reverse pass tracks whether a frame rotation follows in the same
    // live frame and closes required registers across ordered symbol
    // definitions.
    bool frame_rotation_follows = false;
    for (auto it = actions_.rbegin(); it != actions_.rend(); ++it) {
        std::visit(
            [&](const auto& typed) {
                using T = std::decay_t<decltype(typed)>;
                if constexpr (std::is_same_v<T, ExecuteRotation> ||
                              std::is_same_v<T, ExecutePromotion>) {
                    required[typed.sign.register_id] = 1;
                } else if constexpr (std::is_same_v<T, ExecuteFrameRotation>) {
                    frame_rotation_follows = true;
                    required[typed.sign.register_id] |= frame_signs;
                    if (typed.condition) {
                        required[typed.condition->register_id] |= frame_signs;
                    }
                } else if constexpr (std::is_same_v<T, ExecuteFrameRetirement>) {
                    frame_rotation_follows = false;
                } else if constexpr (std::is_same_v<T, ExecuteFrameClifford>) {
                    if (typed.rotation == CliffordRotation::SQRT ||
                        typed.rotation == CliffordRotation::SQRT_DAG) {
                        required[typed.condition.register_id] |= frame_signs;
                        if (typed.sign && frame_rotation_follows) {
                            required[typed.sign->register_id] |= frame_signs;
                        }
                    } else if (typed.rotation == CliffordRotation::PAULI &&
                               frame_rotation_follows) {
                        required[typed.condition.register_id] |= frame_signs;
                    }
                } else if constexpr (std::is_same_v<T, ExecuteDynamicFusedRotation>) {
                    for (const auto& sign :
                         dynamic_fused_rotations_[typed.rotation_index].sign_basis) {
                        required[sign.register_id] = 1;
                    }
                } else if constexpr (std::is_same_v<T, ExecuteSymbolDefinition>) {
                    for (auto reg : expression_dependencies_.dependent_registers(typed.symbol)) {
                        if (required[reg]) {
                            required[typed.value.register_id] = 1;
                            break;
                        }
                    }
                }
            },
            *it);
    }
    return required;
}

ExecutablePlan::TrajectoryDivergence ExecutablePlan::measure_trajectory_divergence() const {
    const auto sign_registers = rotation_sign_registers(/*frame_signs=*/true);
    const auto feeds_sign = [&](uint32_t symbol) {
        return std::ranges::any_of(expression_dependencies_.dependent_registers(symbol),
                                   [&](uint32_t reg) { return sign_registers[reg] != 0; });
    };
    TrajectoryDivergence divergence;
    for (const PreparedNoiseSite& site : noise_sites_) {
        double previous = 0.0;
        for (uint32_t k = 0; k < site.outcome_count; ++k) {
            const PreparedNoiseOutcome& outcome = noise_outcomes_[site.outcome_begin + k];
            if (feeds_sign(outcome.symbol)) {
                divergence.expected_sign_faults += outcome.cumulative_probability - previous;
            }
            previous = outcome.cumulative_probability;
        }
    }
    // Active measurements at or after this index precede no coefficient work.
    size_t coefficient_work_end = actions_.size();
    while (coefficient_work_end != 0 &&
           !std::visit(
               [](const auto& typed) {
                   using T = std::decay_t<decltype(typed)>;
                   return std::is_same_v<T, ExecuteRotation> ||
                          std::is_same_v<T, ExecuteFusedRotation> ||
                          std::is_same_v<T, ExecuteDynamicFusedRotation> ||
                          std::is_same_v<T, ExecutePromotion>;
               },
               actions_[coefficient_work_end - 1])) {
        --coefficient_work_end;
    }
    uint32_t frame_branches = 0;
    for (size_t index = 0; index < actions_.size(); ++index) {
        const auto& action = actions_[index];
        if (const auto* dormant = std::get_if<ExecuteDormantMeasurement>(&action)) {
            divergence.sign_dormant_measurements += feeds_sign(dormant->branch) ? 1 : 0;
        } else if (const auto* readout = std::get_if<ExecuteReadoutNoise>(&action)) {
            // The flip rate depends on the recorded bit, so take the larger one.
            if (feeds_sign(readout->flip)) {
                divergence.expected_sign_faults +=
                    std::max(readout->prob_zero_to_one, readout->prob_one_to_zero);
            }
        } else if (std::holds_alternative<ExecuteActiveMeasurement>(action) &&
                   index < coefficient_work_end) {
            ++divergence.mid_circuit_active_measurements;
        } else if (const auto* frame = std::get_if<ExecuteFrameMeasurement>(&action)) {
            if (feeds_sign(frame->branch)) {
                ++divergence.mid_circuit_active_measurements;
                ++frame_branches;
            }
        } else if (std::holds_alternative<ExecuteFrameRotation>(action)) {
            divergence.frame_branches_before_rotation =
                std::max(divergence.frame_branches_before_rotation, frame_branches);
        } else if (std::holds_alternative<ExecuteFrameRetirement>(action)) {
            frame_branches = 0;
        } else if (const auto* table = std::get_if<ExecuteControlTable>(&action)) {
            uint32_t splits = 0;
            for (uint32_t j = 0; j < table->num_outputs; ++j) {
                const uint32_t sym = control_table_outputs_[table->output_begin + j];
                splits += feeds_sign(sym) ? 1U : 0U;
            }
            divergence.mid_circuit_active_measurements +=
                std::min<uint32_t>(splits, table->num_inputs);
        }
    }
    return divergence;
}

namespace {
// Each random measurement can double the number of trajectories. Sharing
// stays competitive through 12 spread across a full batch's evolution, but
// can lose when they all precede the coefficient work. The plan cannot tell
// which active measurements have deterministic outcomes.
constexpr uint32_t kMaxBranchingMeasurements = 12;

uint32_t coefficient_working_set_lanes(uint32_t width) noexcept {
    constexpr size_t kCoefficientWorkingSet = 4 * 1024 * 1024;
    const auto slots = kCoefficientWorkingSet / State::slot_bytes_unchecked(width);
    return static_cast<uint32_t>(std::max<size_t>(2, slots));
}
}  // namespace

bool ExecutablePlan::has_bounded_trajectory_divergence(uint32_t lanes) const noexcept {
    // With many rare independent faults, about a third of shots have no
    // sign faults at this limit. Static plans then roughly break even with
    // AVX-512 packed batches.
    constexpr double kMaxExpectedSignFaults = 1.0;
    const auto& divergence = trajectory_divergence_;
    const auto branches = divergence.branching_measurements();
    if (divergence.expected_sign_faults > kMaxExpectedSignFaults ||
        branches > kMaxBranchingMeasurements) {
        return false;
    }
    if (uses_runtime_frame()) {
        // Even narrow states can share tableau work. For wide states, look
        // for at least two shots per trajectory if every measurement branches.
        constexpr uint32_t kMinLanesPerTrajectory = 2;
        return lanes <= coefficient_working_set_lanes(peak_active_width_) ||
               (lanes >> branches) >= kMinLanesPerTrajectory;
    }
    // Static plans share only coefficient work. Dormant sign measurements
    // split a batch into equally likely trajectories, with sharing breaking
    // even at 4 to 8 lanes per trajectory.
    constexpr uint32_t kMinWidth = 3;
    constexpr uint32_t kMinLanesPerDormantBranch = 16;
    return peak_active_width_ >= kMinWidth &&
           (lanes >> divergence.sign_dormant_measurements) >= kMinLanesPerDormantBranch;
}

uint32_t ExecutablePlan::frame_batch_capacity(uint32_t capacity) const noexcept {
    constexpr double kMaxExpectedSignFaults = 3.0;
    const auto& divergence = trajectory_divergence_;
    if (!uses_runtime_frame() || joint_measurements_ ||
        (divergence.expected_sign_faults <= kMaxExpectedSignFaults &&
         divergence.branching_measurements() <= kMaxBranchingMeasurements)) {
        return capacity;
    }
    // Divergent shots can each carry a tableau. If one frame also accumulates
    // branching measurements before further rotations, its wide coefficients
    // can dominate the batch's working set.
    constexpr uint32_t kDivergentFrameLanes = 256;
    capacity = std::min(capacity, kDivergentFrameLanes);
    if (divergence.frame_branches_before_rotation > kMaxBranchingMeasurements) {
        capacity = std::min(capacity, coefficient_working_set_lanes(peak_active_width_));
    }
    return capacity;
}

void ExecutablePlan::ExpressionDependencies::validate(uint32_t num_symbols,
                                                      size_t num_registers) const noexcept {
#ifndef NDEBUG
    assert(offsets_.size() == static_cast<size_t>(num_symbols) + 1 &&
           "expression dependency offsets have the wrong size");
    assert(!offsets_.empty() && offsets_.front() == 0 && offsets_.back() == targets_.size() &&
           "expression dependency ranges are inconsistent");
    for (size_t i = 1; i < offsets_.size(); ++i) {
        assert(offsets_[i] >= offsets_[i - 1] && "expression dependency offsets are not ordered");
    }
    for (uint32_t target : targets_) {
        assert(target < num_registers && "expression dependency target is out of range");
    }
#else
    static_cast<void>(num_symbols);
    static_cast<void>(num_registers);
#endif
}

size_t ExecutablePlan::num_new_x_instrument_activations() const {
    return static_cast<size_t>(
        std::count_if(actions_.begin(), actions_.end(), [](const Action& action) {
            const auto* instrument = std::get_if<ExecuteInstrument>(&action);
            return instrument != nullptr &&
                   std::holds_alternative<ExecuteNewXInstrumentActivation>(instrument->form);
        }));
}

double ExecutablePlan::expected_noise_faults() const noexcept {
    double faults = 0.0;
    for (const PreparedNoiseSite& site : noise_sites_) {
        faults += site.conditioned_probability;
    }
    return faults;
}

std::vector<double> ExecutablePlan::noise_site_probabilities() const {
    std::vector<double> probabilities;
    probabilities.reserve(noise_sites_.size() + num_readout_noise_sites_);
    for (const PreparedNoiseSite& site : noise_sites_) {
        probabilities.push_back(site.conditioned_probability);
    }
    for (const Action& action : actions_) {
        const auto* readout = std::get_if<ExecuteReadoutNoise>(&action);
        if (readout == nullptr) {
            continue;
        }
        if (readout->prob_zero_to_one != readout->prob_one_to_zero) {
            throw std::invalid_argument(
                "k-fault conditioning does not support asymmetric readout noise; "
                "measurement record index " +
                std::to_string(readout->record) + " has probabilities (" +
                std::to_string(readout->prob_zero_to_one) + ", " +
                std::to_string(readout->prob_one_to_zero) + ")");
        }
        probabilities.push_back(readout->prob_zero_to_one);
    }
    return probabilities;
}

}  // namespace clifft::sampling
