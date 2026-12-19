#pragma once

#include "clifft/sampling/batch/policy.h"
#include "clifft/sampling/batch/presampled_program.h"
#include "clifft/sampling/kernel_dispatch.h"
#include "clifft/sampling/kernels.h"
#include "clifft/sampling/outputs.h"
#include "clifft/sampling/plan.h"
#include "clifft/tableau/pauli_string.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace clifft::sampling {

class Executor;
class BatchExecutor;
class ExecutablePlanBuilder;

// Owns one portable fused descriptor and the optional sidecar prepared by the
// plan's executor backend. The sidecar carries its matching entry point, so hot
// execution needs neither an ISA check nor an architecture-specific type.
class PreparedFusedRotationExecution {
  public:
    PreparedFusedRotationExecution(PreparedFusedRotation rotation, ExecutorBackend backend);

    void apply(State& state) const noexcept {
        if (sidecar_.storage != nullptr && sidecar_.kernel != nullptr) {
            sidecar_.kernel(state, rotation_, sidecar_.storage.get());
        } else {
            apply_fused_rotation(state, rotation_);
        }
    }

    void apply_parallel(State& state, uint32_t workers, uint32_t min_active_width) const noexcept {
        if (sidecar_.storage != nullptr && sidecar_.parallel_kernel != nullptr) {
            sidecar_.parallel_kernel(state, rotation_, sidecar_.storage.get(), workers,
                                     min_active_width);
        } else {
            apply_fused_rotation_parallel(state, rotation_, workers, min_active_width);
        }
    }

    [[nodiscard]] const PreparedFusedRotation& rotation() const noexcept { return rotation_; }

  private:
    PreparedFusedRotation rotation_;
    FusedRotationSidecar sidecar_;
};

// Owns the CPU lowering of one validated SamplingPlan. Direct-Pauli kernel
// descriptors and affine-expression register dependencies are prepared once
// here so a shot only reads fixed storage.
class ExecutablePlan {
  public:
    // Half-open SamplingPlan action range lowered into one executable action.
    struct PlanActionRange {
        uint32_t begin = 0;
        uint32_t end = 0;

        friend bool operator==(const PlanActionRange&, const PlanActionRange&) = default;
    };

    explicit ExecutablePlan(const SamplingPlan& plan);

    // Builds a plan for the requested outputs with expanded record snapshots. The
    // plan has no presampled program; dense PreparedBatchNoise builds one.
    [[nodiscard]] ExecutablePlan compact_outputs(SamplingOutputs outputs = false,
                                                 bool early_postselection = true,
                                                 bool survivor_counts = true) const;

    // Static bounds on how the shots of one batch separate into distinct
    // coefficient trajectories. Shots follow one trajectory until a rotation
    // sign differs between them or an active measurement gives them different
    // outcomes, so each field counts one source of such differences. On a
    // runtime Clifford frame, the condition of a conditional quarter turn and
    // the sign or condition of a frame rotation count as signs: shots that
    // differ in one stop sharing a tableau or a coefficient state. When a
    // frame rotation follows in the same live frame, row-sign-only updates
    // (a quarter turn's axis sign and a Pauli turn's condition) count as well
    // because that rotation reads those row signs.
    struct TrajectoryDivergence {
        // Expected presampled noise faults and readout flips per shot that can
        // flip the sign of a later rotation or promotion.
        double expected_sign_faults = 0.0;
        // Dormant measurements whose uniformly random outcome can flip such a
        // sign. Each one doubles the number of trajectories.
        uint32_t sign_dormant_measurements = 0;
        // Active measurements followed by a rotation or promotion, and frame
        // measurements whose outcome can flip a sign. Each one doubles the
        // number of trajectories when its outcome is random, which the plan
        // does not determine. Later active measurements split no coefficient
        // work.
        uint32_t mid_circuit_active_measurements = 0;
        // Sign-controlling frame measurements preceding a rotation in the
        // same live frame, maximized over its rotations.
        uint32_t frame_branches_before_rotation = 0;

        [[nodiscard]] uint64_t branching_measurements() const noexcept {
            return uint64_t{sign_dormant_measurements} + mid_circuit_active_measurements;
        }
    };

    [[nodiscard]] uint32_t num_qubits() const { return num_qubits_; }
    [[nodiscard]] uint32_t peak_active_width() const { return peak_active_width_; }
    [[nodiscard]] uint32_t initial_active_width() const { return initial_active_width_; }
    // True when the plan carries a runtime Clifford frame. Such plans run on
    // the scalar Executor or the SharingExecutor.
    [[nodiscard]] bool uses_runtime_frame() const { return frame_width_ != 0; }
    // Batched sampling can draw commuting measurements without a frame tableau.
    [[nodiscard]] bool has_joint_frame_measurements() const noexcept {
        return joint_measurements_ != nullptr;
    }
    // Coefficient capacity an executor allocates up front. For a frame plan
    // this is the peak width outside its live frames; peak_active_width is
    // then an upper bound that few shots may reach.
    [[nodiscard]] uint32_t initial_capacity_width() const {
        return uses_runtime_frame() ? frame_entry_peak_width_ : peak_active_width_;
    }
    // Caps shared batch size for the working set of divergent frame trajectories.
    [[nodiscard]] uint32_t frame_batch_capacity(uint32_t capacity) const noexcept;
    [[nodiscard]] uint32_t num_visible_records() const { return num_visible_records_; }
    [[nodiscard]] uint32_t num_hidden_records() const { return num_hidden_records_; }
    [[nodiscard]] uint32_t num_detectors() const { return num_detectors_; }
    [[nodiscard]] uint32_t num_observables() const { return num_observables_; }
    [[nodiscard]] uint32_t num_exp_vals() const { return num_exp_vals_; }
    [[nodiscard]] bool has_postselection() const { return has_postselection_; }
    [[nodiscard]] uint32_t num_postselected_detectors() const noexcept;
    // Whether unitary evolution precedes measurement apart from minor squeezed teardowns.
    [[nodiscard]] bool has_reusable_unitary_prefix() const noexcept;
    // Early checks can skip coefficient work in the requested output mode.
    [[nodiscard]] bool has_early_postselection(BatchOutputMode output_mode) const noexcept {
        return postselection_remaining_lane_work_.for_output_mode(output_mode) != 0;
    }
    [[nodiscard]] bool has_readout_noise() const { return has_readout_noise_; }
    [[nodiscard]] bool has_instruments() const { return has_instruments_; }
    [[nodiscard]] bool supports_final_state_queries() const { return final_tableau_.has_value(); }
    // Exact final-state queries need the coordinate-to-physical map, but
    // ordinary execution must not depend on or mutate it.
    [[nodiscard]] const Tableau* final_state_tableau() const noexcept {
        return final_tableau_ ? &*final_tableau_ : nullptr;
    }
    [[nodiscard]] uint32_t num_instrument_sites() const {
        return static_cast<uint32_t>(instrument_distributions_.size());
    }
    [[nodiscard]] uint32_t num_symbols() const { return num_symbols_; }
    [[nodiscard]] uint32_t num_presampled_symbols() const {
        return static_cast<uint32_t>(presampled_symbols_.size());
    }
    [[nodiscard]] size_t num_expression_registers() const noexcept {
        return expression_register_constants_.size();
    }
    [[nodiscard]] bool output_parities_read_records() const noexcept {
        return !record_parity_terms_.empty();
    }
    [[nodiscard]] uint32_t num_readout_noise_sites() const noexcept {
        return num_readout_noise_sites_;
    }
    [[nodiscard]] bool has_control_tables() const noexcept {
        return !control_table_entries_.empty();
    }
    // Stochastic noise sites sampled before execution; readout noise is separate.
    [[nodiscard]] size_t num_noise_sites() const noexcept { return noise_sites_.size(); }
    // Expected number of those sites that fire in one shot.
    [[nodiscard]] double expected_noise_faults() const noexcept;
    [[nodiscard]] const TrajectoryDivergence& trajectory_divergence() const noexcept {
        return trajectory_divergence_;
    }
    // Whether a batch of `lanes` shots is likely to share enough frame or
    // coefficient work to justify shared execution.
    [[nodiscard]] bool has_bounded_trajectory_divergence(uint32_t lanes) const noexcept;
    [[nodiscard]] uint32_t num_batch_noise_carriers() const noexcept {
        return batch_presampled_program_.has_value() ? batch_presampled_program_->num_carriers()
                                                     : 0;
    }
    [[nodiscard]] size_t num_actions() const { return actions_.size(); }
    [[nodiscard]] uint64_t estimated_batch_lane_work(BatchOutputMode output_mode) const noexcept {
        return estimated_batch_lane_work_.for_output_mode(output_mode);
    }
    [[nodiscard]] size_t num_new_x_instrument_activations() const;
    [[nodiscard]] uint32_t num_unbound_presampled_symbols() const noexcept {
        return num_unbound_presampled_symbols_;
    }
    [[nodiscard]] std::vector<double> noise_site_probabilities() const;
    // Deterministic target-specific inspection for diagnostics and tooling.
    [[nodiscard]] std::string inspect() const;
    [[nodiscard]] std::string inspect_action(size_t action) const;
    // Present when the source SamplingPlan retained debug provenance. The
    // half-open range names every semantic action contributing to this action.
    [[nodiscard]] std::optional<PlanActionRange> action_plan_range(size_t action) const;

  private:
    friend class Executor;
    friend class BatchExecutor;
    friend class BatchClassicalState;
    friend class PreparedBatchNoise;
    friend class EarlyPostselection;
    friend class SharingExecutor;
    friend class SharingKey;
    friend class BatchPresampledProgram;
    friend class ExecutablePlanBuilder;

    [[nodiscard]] std::vector<AffineBool> affine_registers() const;
    // Flags the expression registers that determine a later rotation or
    // promotion sign, including the registers of symbol definitions those
    // signs depend on. Joint measurements handle promotion signs per shot,
    // so no registers are flagged for grouping once joint readout is prepared.
    // With frame_signs, the conditions of conditional quarter
    // turns and the signs and conditions of frame rotations count as well, plus
    // quarter-turn axis signs and Pauli-turn conditions when a frame rotation
    // follows in the same live frame.
    [[nodiscard]] std::vector<uint8_t> rotation_sign_registers(bool frame_signs = false) const;
    [[nodiscard]] TrajectoryDivergence measure_trajectory_divergence() const;

    [[nodiscard]] uint32_t frame_words() const noexcept { return (frame_width_ + 63) / 64; }
    [[nodiscard]] MaskView frame_pauli_x(uint32_t pauli) const noexcept {
        return MaskView{std::span<const uint64_t>(frame_paulis_)
                            .subspan(size_t{2} * pauli * frame_words(), frame_words())};
    }
    [[nodiscard]] MaskView frame_pauli_z(uint32_t pauli) const noexcept {
        return MaskView{std::span<const uint64_t>(frame_paulis_)
                            .subspan((size_t{2} * pauli + 1) * frame_words(), frame_words())};
    }
    // The stored unsigned Hermitian Pauli on frame coordinates.
    [[nodiscard]] PauliStringView frame_pauli(uint32_t pauli) const noexcept {
        const MaskView x = frame_pauli_x(pauli);
        const MaskView z = frame_pauli_z(pauli);
        unsigned y_count = 0;
        for (uint32_t w = 0; w < x.num_words(); ++w) {
            y_count += static_cast<unsigned>(std::popcount(x.words[w] & z.words[w]));
        }
        return PauliStringView(x, z, static_cast<uint8_t>(y_count & 3U), frame_width_);
    }

    // Actions retain only this index so repeated affine expressions stay in
    // shared plan storage.
    struct PreparedExpression {
        uint32_t register_id = 0;
    };

    // Reverse index used to update affine registers when a symbol becomes true.
    // Construction transposes expression terms into one contiguous range per symbol.
    class ExpressionDependencies {
      public:
        [[nodiscard]] std::span<const uint32_t> dependent_registers(
            uint32_t symbol) const noexcept {
            assert(static_cast<size_t>(symbol) + 1 < offsets_.size() &&
                   "assigned symbol must have an expression dependency range");
            const uint32_t begin = offsets_[symbol];
            const uint32_t end = offsets_[symbol + 1];
            return std::span<const uint32_t>(targets_).subspan(begin, end - begin);
        }

      private:
        friend class ExecutablePlanBuilder;

        [[nodiscard]] static ExpressionDependencies build(
            uint32_t num_symbols, std::span<const uint32_t> expression_terms,
            std::span<const uint32_t> expression_term_begins);
        void validate(uint32_t num_symbols, size_t num_registers) const noexcept;

        std::vector<uint32_t> offsets_;
        std::vector<uint32_t> targets_;
    };

    // CPU action descriptors. They contain only fixed operands and indices;
    // lowering has already selected topology and any applicable kernel shape.
    struct ExecuteRotation {
        // Geometry and trigonometric weights shared by every implementation.
        PreparedRotation rotation;
        // Register containing the branch-dependent Pauli sign for this shot.
        PreparedExpression sign;
        // Backend-selected traversal stored in the descriptor's tail padding.
        DirectRotationKernel kernel = DirectRotationKernel::Scalar;
    };

    static_assert(sizeof(ExecuteRotation) == 72,
                  "direct rotation dispatch must not expand its action descriptor");

    struct ExecuteFusedRotation {
        uint32_t rotation_index = 0;
    };

    struct ExecuteDynamicFusedRotation {
        uint32_t rotation_index = 0;
    };

    struct PreparedDynamicFusedRotationExecution {
        std::vector<PreparedExpression> sign_basis;
        std::vector<PreparedFusedRotationExecution> variants;
    };

    struct ExecutePromotion {
        PreparedPromotion promotion;
        PreparedExpression sign;
    };

    struct ExecuteActiveMeasurement {
        PreparedMeasurement measurement;
        // The physical record is the raw measurement branch XOR this
        // correction. The correction contains the known sign flips from
        // earlier stochastic events, so replay can recover the raw branch
        // needed to produce a requested record.
        PreparedExpression correction;
        uint32_t branch = 0;
        uint32_t record = 0;
        ActiveMeasurementKernel kernel = ActiveMeasurementKernel::Scalar;
    };

    static_assert(sizeof(ExecuteActiveMeasurement) == 88,
                  "active measurement dispatch must not expand its action descriptor");

    // Measurement records and derived symbols.
    struct ExecuteDormantMeasurement {
        PreparedExpression correction;
        uint32_t branch = 0;
        uint32_t record = 0;
    };

    struct ExecuteClassicalRecord {
        PreparedExpression outcome;
        uint32_t record = 0;
    };

    // Actions on the runtime Clifford frame. Each names its Pauli by an index
    // into frame_paulis_; the executor maps that Pauli through the frame and
    // then chooses the frame update or coefficient kernel for the shot.
    struct ExecuteFrameClifford {
        PreparedExpression condition;
        // Present when a quarter turn's axis sign varies per shot.
        std::optional<PreparedExpression> sign;
        uint32_t pauli = 0;
        CliffordRotation rotation = CliffordRotation::IDENTITY;
        // True when every earlier frame action is a conditional Clifford that
        // commutes with this one. The frame then maps this Pauli to itself, so
        // the rotation applies to it directly and touches only its support.
        bool fixed_by_frame = false;
        // True when, in addition, neither this Pauli nor an earlier one has a
        // Z factor. The image of each Z_q is then Z_q times X factors, and the
        // rotation only adds X words to the rows it changes.
        bool x_only = false;
    };

    struct ExecuteFrameRotation {
        PreparedPromotion rotation;
        PreparedExpression sign;
        std::optional<PreparedExpression> condition;
        uint32_t pauli = 0;
    };

    struct ExecuteFrameMeasurement {
        PreparedExpression correction;
        uint32_t branch = 0;
        uint32_t record = 0;
        uint32_t pauli = 0;
    };

    struct ExecuteFrameExpectation {
        PreparedExpression sign;
        uint32_t pauli = 0;
        uint32_t exp_val = 0;
    };

    // Returns the shot's frame to the identity. The plan has already accounted
    // for the frame's state, which has no active coordinates left.
    struct ExecuteFrameRetirement {};

    // Drops one coordinate of the shot's frame. The frame first follows the
    // plan's change of frame coordinates, which made the stabilizer `pauli`
    // of the frame's state Z on coordinate width - 1 and moved the coordinate
    // that was there to `pivot`.
    struct ExecuteFrameRelease {
        uint32_t pauli = 0;
        uint32_t pivot = 0;
        uint32_t width = 0;
    };

    struct ExecuteSymbolDefinition {
        PreparedExpression value;
        uint32_t symbol = 0;
    };

    // Evaluates `num_inputs` expressions at `input_begin`, indexes the
    // 2^num_inputs table entries at `entry_begin`, and assigns the low
    // `num_outputs` bits (most significant bit first) to symbols and--when
    // `write_records` is true--record slots at `output_begin`.
    // `compact_outputs` clears `write_records` when measurements are omitted.
    struct ExecuteControlTable {
        uint32_t entry_begin = 0;
        uint32_t input_begin = 0;
        uint32_t output_begin = 0;
        uint8_t num_inputs = 0;
        uint8_t num_outputs = 0;
        bool write_records = true;
    };

    // Stochastic readout and derived circuit outputs.
    struct ExecuteReadoutNoise {
        PreparedExpression source;
        uint32_t flip = 0;
        uint32_t record = 0;
        uint32_t site = 0;
        double prob_zero_to_one = 0.0;
        double prob_one_to_zero = 0.0;
        double batch_symmetric_inverse_hazard = 0.0;
    };

    struct PreparedRecordParity {
        uint32_t begin = 0;
        uint32_t count = 0;
        bool constant = false;
    };

    using PreparedObservableValue = std::variant<PreparedExpression, PreparedRecordParity>;

    struct ExecuteDetector {
        PreparedRecordParity outcome;
        uint32_t detector = 0;
        bool postselected = false;
        // Planner-precomputed coefficient work remaining after this detector,
        // measured in approximate per-lane coefficient visits for each output mode.
        batch_detail::BatchLaneWork remaining_batch_lane_work;
    };

    struct ExecuteObservable {
        PreparedObservableValue outcome;
        uint32_t observable = 0;
    };

    // Exact expectation-value probe of the current state.
    struct PreparedExpectation {
        PreparedPauli projection;
        PreparedExpression sign;
    };

    struct ExecuteExpectation {
        std::optional<PreparedExpectation> active;
        uint32_t exp_val = 0;
    };

    // Each instrument mode has a separate action type so sampling does not
    // check the mode on every shot.
    struct ExecuteClassicalInstrument {
        PreparedExpression sign;
        uint32_t site = 0;
        uint32_t destination_flip = 0;
    };

    struct ExecuteDormantInstrumentTrap {
        uint32_t site = 0;
    };

    struct ExecuteActiveInstrument {
        PreparedMeasurement measurement;
        PreparedExpression sign;
        uint32_t site = 0;
        uint32_t destination_flip = 0;
    };

    // These forms intentionally store the same prepared operands but remain
    // distinct so dispatch encodes whether a clean coordinate must be added.
    // The current planner selects new-X activation, while validated plans and
    // future planners may still require the generic measured-source fallback.
    struct ExecuteMeasuredInstrumentActivation {
        PreparedMeasurement measurement;
        PreparedExpression sign;
        uint32_t site = 0;
        uint32_t destination_flip = 0;
    };

    struct ExecuteNewXInstrumentActivation {
        PreparedExpression sign;
        uint32_t site = 0;
        uint32_t destination_flip = 0;
        // Lowering identifies the exact new-coordinate X shape so execution
        // need not rediscover instrument topology inside the hot loop.
        NewXInstrumentKernel kernel = NewXInstrumentKernel::Scalar;
    };

    static_assert(sizeof(ExecuteActiveInstrument) == 88,
                  "active instrument specialization must remain compact");
    static_assert(sizeof(ExecuteMeasuredInstrumentActivation) == 88,
                  "instrument activation specialization must remain compact");

    // Keep the concrete forms behind one outer alternative so instrument-free
    // dispatch retains its existing visit table. The trivial dormant form must
    // remain first because GCC queries the nested variant's default alternative
    // before the enclosing ExecutablePlan is complete.
    using InstrumentAction =
        std::variant<ExecuteDormantInstrumentTrap, ExecuteClassicalInstrument,
                     ExecuteActiveInstrument, ExecuteMeasuredInstrumentActivation,
                     ExecuteNewXInstrumentActivation>;

    struct ExecuteInstrument {
        InstrumentAction form;
    };

    static_assert(sizeof(ExecuteInstrument) <= 96,
                  "instrument specialization must preserve the compact descriptor");

    struct ExecuteBoundary {
        uint32_t site = 0;
        uint32_t active_width = 0;
        uint32_t noise_begin = 0;
        uint32_t noise_end = 0;
        uint32_t symbol_prefix_size = 0;
    };

    // Prepared input distributions used before dispatch and at continuation
    // boundaries.
    struct PreparedNoiseOutcome {
        uint32_t symbol = 0;
        double cumulative_probability = 0.0;
    };

    struct PreparedNoiseSite {
        uint32_t outcome_begin = 0;
        uint32_t outcome_count = 0;
        // Exact HIR total exposed to fixed-k conditioning. Ordinary execution
        // retains the final cumulative outcome as its channel-draw bound.
        double conditioned_probability = 0.0;
    };

    using Action =
        std::variant<ExecuteRotation, ExecuteFusedRotation, ExecuteDynamicFusedRotation,
                     ExecutePromotion, ExecuteActiveMeasurement, ExecuteDormantMeasurement,
                     ExecuteClassicalRecord, ExecuteSymbolDefinition, ExecuteControlTable,
                     ExecuteReadoutNoise, ExecuteDetector, ExecuteObservable, ExecuteExpectation,
                     ExecuteInstrument, ExecuteBoundary, ExecuteFrameClifford, ExecuteFrameRotation,
                     ExecuteFrameMeasurement, ExecuteFrameExpectation, ExecuteFrameRetirement,
                     ExecuteFrameRelease>;

    // A conditional quarter turn the frame fixes. Consecutive ones commute,
    // so a run of them regroups the shots once.
    [[nodiscard]] static bool is_run_turn(const Action& action) noexcept;

    // Immutable plan metadata and externally visible dimensions.
    uint32_t num_qubits_ = 0;
    uint32_t initial_active_width_ = 0;
    uint32_t peak_active_width_ = 0;
    uint32_t num_visible_records_ = 0;
    uint32_t num_hidden_records_ = 0;
    uint32_t num_detectors_ = 0;
    uint32_t num_observables_ = 0;
    uint32_t num_exp_vals_ = 0;
    uint32_t num_symbols_ = 0;
    bool has_postselection_ = false;
    bool has_readout_noise_ = false;
    bool has_instruments_ = false;
    ExecutorBackend backend_ = ExecutorBackend::Scalar;
    uint32_t num_readout_noise_sites_ = 0;
    uint32_t initial_noise_end_ = 0;
    batch_detail::BatchLaneWork estimated_batch_lane_work_;
    // The earliest selected detector has the largest remaining coefficient work.
    batch_detail::BatchLaneWork postselection_remaining_lane_work_;
    TrajectoryDivergence trajectory_divergence_;
    std::optional<Tableau> final_tableau_;

    // Affine registers. Constants are indexed by
    // PreparedExpression::register_id.
    std::vector<uint8_t> expression_register_constants_;
    ExpressionDependencies expression_dependencies_;

    // Presampled inputs and their circuit-site distributions. Symbol lists use
    // ascending plan-local ids so execution can index them without a map.
    std::vector<uint32_t> presampled_symbols_;
    uint32_t num_unbound_presampled_symbols_ = 0;
    std::vector<PreparedNoiseOutcome> noise_outcomes_;
    std::vector<PreparedNoiseSite> noise_sites_;
    std::vector<double> noise_hazards_;
    // A site must fire before its first consuming action. Monotone deadlines
    // let scalar sampling retain one upcoming event in circuit-site order.
    std::vector<uint32_t> noise_action_deadlines_;
    std::optional<double> uniform_noise_inverse_hazard_;
    std::optional<BatchPresampledProgram> batch_presampled_program_;

    // Packed-only output parities.
    std::vector<uint32_t> record_parity_terms_;

    // Flattened classical lookup tables and per-call operand ranges.
    std::vector<uint32_t> control_table_entries_;
    std::vector<PreparedExpression> control_table_inputs_;
    std::vector<uint32_t> control_table_outputs_;
    std::vector<uint32_t> control_table_records_;

    // Instrument inputs and continuation offsets share the same site index.
    std::vector<InstrumentDistribution> instrument_distributions_;
    std::vector<uint32_t> instrument_resume_offsets_;

    // Hot action stream and its indexed prepared payloads. The source map is
    // an optional debug sidecar rather than parallel production storage.
    std::vector<PreparedFusedRotationExecution> fused_rotations_;
    std::vector<PreparedDynamicFusedRotationExecution> dynamic_fused_rotations_;
    std::vector<Action> actions_;
    std::vector<PlanActionRange> action_plan_ranges_;

    // A run of commuting X quarter turns followed by commuting measurements.
    // Index by turn and measurement order, which output compaction and early
    // detector checks preserve. Scalar execution still uses the original actions.
    struct JointMeasurements {
        // Probabilities on the one promoted qubit for X, Z and Y (x + 2*z = 1, 2, 3).
        std::optional<std::array<MeasurementProbabilities, 3>> active_probabilities;
        // Signed rows after eliminating shared dormant X pivots.
        std::vector<PauliString> measurements;
        // Each (destination, source) multiplies the source into the destination.
        std::vector<std::pair<uint32_t, uint32_t>> products;
        // One bit per measurement. Each turn changes the Paulis in its mask.
        std::vector<uint64_t> affected;
        // Measurements that need work even when no turn fires.
        std::vector<uint64_t> initial;
    };
    void prepare_joint_measurements();
    std::shared_ptr<const JointMeasurements> joint_measurements_;

    // Runtime Clifford frame. Frame Paulis are each stored as their X words
    // followed by their Z words.
    uint32_t frame_width_ = 0;
    uint32_t frame_entry_peak_width_ = 0;
    std::vector<uint64_t> frame_paulis_;
};

}  // namespace clifft::sampling
