#pragma once

// Heisenberg IR (HIR) Data Structures
//
// The HIR is the output of the Front-End and input to the optimizer and Back-End.
// It represents non-Clifford gates and measurements as abstract Pauli-string operations
// with explicit masks and weights. Clifford gates are absorbed into the tableau and do not
// appear in the HIR.
//
// Pauli masks live in HirModule-owned arenas and are referenced from each
// HeisenbergOp by an opaque PauliMaskHandle. The arenas store each mask as
// its nonzero words, so module size follows the masks' support rather than
// the register width. Variable-sized payloads (noise channels,
// detector/observable target lists) live in side-tables on HirModule.

#include "clifft/tableau/tableau.h"
#include "clifft/util/config.h"
#include "clifft/util/mask_view.h"
#include "clifft/util/numeric.h"
#include "clifft/util/pauli_arena.h"
#include "clifft/util/pauli_mask.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace clifft {

// =============================================================================
// Strong Typedefs for Index Types
// =============================================================================

/// Index into the measurement record (absolute position)
enum class MeasRecordIdx : uint32_t {};

/// Pre-increment for MeasRecordIdx (for iteration)
inline MeasRecordIdx& operator++(MeasRecordIdx& idx) {
    idx = MeasRecordIdx{static_cast<uint32_t>(idx) + 1};
    return idx;
}

/// Index of the measurement record that controls a CONDITIONAL_PAULI,
/// CONDITIONAL_CLIFFORD, or CONDITIONAL_ROTATION
enum class ControllingMeasIdx : uint32_t {};

/// Index into HirModule::noise_sites side-table
enum class NoiseSiteIdx : uint32_t {};

/// Index into HirModule::detector_targets side-table
enum class DetectorIdx : uint32_t {};

/// Index into HirModule::observable_targets side-table
enum class ObservableIdx : uint32_t {};

/// Index into the expectation value record (absolute position)
enum class ExpValIdx : uint32_t {};

// Directly constructed or synthesized sites may have no single source node.
inline constexpr uint32_t kUnknownSourceNode = ~uint32_t{0};

// =============================================================================
// Noise Channel Structures
// =============================================================================
//
// A NoiseSite is a mutually exclusive Pauli-noise distribution. Its total
// probability is retained separately from the channel probabilities so
// fixed-k conditioning does not have to reconstruct a source gate parameter
// through rounded channel sums. Channel signs are unused (E and -E act
// identically as stochastic Pauli errors).

struct NoiseChannel {
    PauliMaskHandle mask;
    double prob;

    [[nodiscard]] bool operator==(const NoiseChannel&) const = default;
};

struct NoiseSite {
    double total_probability = 0.0;
    std::vector<NoiseChannel> channels;
    // Original node in the traced circuit; independent of later HIR ordering.
    uint32_t source_node = kUnknownSourceNode;

    [[nodiscard]] bool operator==(const NoiseSite&) const = default;
};

// Mutually exclusive outcomes of a classical draw. The remaining
// probability is the identity, which flips no records.
struct ClassicalNoiseSite {
    double total_probability = 0;
    std::vector<double> probabilities;
};

// A record can XOR earlier records and outcomes of classical noise sites.
// Outcomes are numbered consecutively across sites, excluding the implicit
// identity. Each parity lists its outcomes in strictly increasing order.
// One outcome can appear in several parities.
struct ParityTargets {
    std::vector<uint32_t> records;
    std::vector<uint32_t> noise_outcomes;
};

/// Readout noise entry: classical bit-flip on a measurement result. The
/// flip probability conditions on the recorded bit's value, so asymmetric
/// readout confusion (0->1 vs 1->0 at different rates) is expressible;
/// symmetric noise sets both probabilities equal.
struct ReadoutNoiseEntry {
    uint32_t meas_idx;        // Absolute measurement index to potentially flip
    double prob_zero_to_one;  // Flip probability when the recorded bit is 0
    double prob_one_to_zero;  // Flip probability when the recorded bit is 1
    // Original traced circuit node. Declared last so positional initializers
    // that predate it keep their meaning.
    uint32_t source_node = kUnknownSourceNode;

    [[nodiscard]] bool is_symmetric() const { return prob_zero_to_one == prob_one_to_zero; }
    [[nodiscard]] bool operator==(const ReadoutNoiseEntry&) const = default;
};

/// Index into HirModule::readout_noise side-table
enum class ReadoutNoiseIdx : uint32_t {};

/// Index into HirModule::instrument_sites side-table. The index doubles as
/// the site's stable id: instruments are optimization barriers, so no pass
/// reorders or renumbers them, and continuation metadata is keyed by this
/// index.
enum class InstrumentSiteIdx : uint32_t {};

/// Sentinel handle value indicating that an op carries no Pauli mask.
inline constexpr PauliMaskHandle kNoMask = static_cast<PauliMaskHandle>(~uint32_t{0});

// =============================================================================
// Instrument Sites
// =============================================================================
//
// A five-level transition matrix T[to][from] is compressed before it reaches
// the HIR because only the computational source levels remain quantum. For
// each source s in {G, E}, InstrumentProbabilities stores
//
//   p_fire[s]                  = sum_to T[to][s]
//   p_computational_dest[s][d] = T[d][s], d in {G, E}
//
// and therefore
//
//   p_noncomputational_dest[s]
//       = p_fire[s]
//         - p_computational_dest[s][G]
//         - p_computational_dest[s][E].
//
// The last quantity aggregates destinations LeakG, LeakE, and Lost. A fire
// into that remainder traps to the trajectory driver, which consults the
// original matrix to choose the specific noncomputational destination.
// Columns whose source is already noncomputational are handled classically
// by the driver and never enter this HIR representation. The no-fire
// probability is 1 - p_fire[s]; a diagonal matrix entry is still a fire
// that lands back on its source, not the no-fire branch.
//
// The probabilities are scalar weights, not quantum operators. An
// INSTRUMENT op's own Pauli mask is the source observable Z_q rewound through
// the trace tableau; its +/- eigenspaces supply the G/E source projectors.
// InstrumentSite::destination_flip_mask is the separately rewound X_q,
// applied when an in-line computational destination differs from the
// collapsed source. Source/destination index 0 is G = |0>, 1 is E = |1>.

struct InstrumentProbabilities {
    // Total fire probability for each computational source.
    double p_fire[2] = {0.0, 0.0};

    // Unconditional fire probability from source s to computational
    // destination d. Dividing by p_fire[s] gives the destination
    // probability conditioned on a fire from s.
    double p_computational_dest[2][2] = {{0.0, 0.0}, {0.0, 0.0}};

    [[nodiscard]] bool operator==(const InstrumentProbabilities&) const = default;

    [[nodiscard]] double p_noncomputational_dest(uint8_t source) const {
        assert(source < 2 && "instrument source must be G or E");
        const double remainder =
            p_fire[source] - p_computational_dest[source][0] - p_computational_dest[source][1];
        // Model validation permits derived column sums to drift within its
        // probability tolerance. Do not expose a tiny negative trap weight.
        return std::max(0.0, remainder);
    }
};

// One state-dependent jump site on one qubit. The probability payload is
// the quantum-source compression above; qubit and destination_flip_mask
// supply the site-specific carrier operation.

struct InstrumentSite {
    uint32_t qubit = 0;  // Physical qubit, for suffix rewrites + diagnostics

    // The rewound X observable of the qubit at the site (same tableau
    // conjugation as the op's Z-projector mask): the destination flip a
    // computational fire applies when its destination differs from its
    // source. Handle into HirModule::pauli_masks. Passes that conjugate
    // the op's mask must conjugate this slot identically.
    PauliMaskHandle destination_flip_mask = kNoMask;

    InstrumentProbabilities probabilities;
};

/// Classical lookup table defined by CONTROL_TABLE[name](e_0, ..., e_{2^n - 1}).
struct ControlTable {
    std::string name;
    uint8_t num_inputs = 0;
    std::vector<uint32_t> entries;

    [[nodiscard]] bool operator==(const ControlTable&) const = default;
};

/// One MCONTROL[name](m) lookup site writing m consecutive records.
struct ControlTableCall {
    uint32_t table_idx = 0;
    uint32_t first_meas_record = 0;
    uint8_t num_outputs = 0;
    uint32_t invert_mask = 0;
    std::vector<uint32_t> input_records;

    [[nodiscard]] bool operator==(const ControlTableCall&) const = default;
};

// Operation types in the HIR
enum class OpType : uint8_t {
    T_GATE,             // T or T_dag gate (pi/8 phase) - FLAG_IS_DAGGER distinguishes
    MEASURE,            // Destructive measurement (Z, X, or multi-Pauli)
    CONDITIONAL_PAULI,  // Classical feedback: apply Pauli if measurement was 1
    NOISE,              // Stochastic Pauli channel (references NoiseSite side-table)
    READOUT_NOISE,      // Classical bit-flip on measurement result
    PHASE_ROTATION,     // Continuous Z-rotation by angle alpha (half-turns)
    DETECTOR,           // Parity check over measurement records
    OBSERVABLE,         // Logical observable accumulator
    EXP_VAL,            // Non-destructive expectation value probe
    INSTRUMENT,         // State-dependent jump site (references InstrumentSite side-table)
    // Classical feedback: apply the quarter turn exp(-i pi/4 P) about the
    // signed Pauli P if measurement was 1. Unlike a Clifford gate it cannot
    // enter the static tableau. Commuting operations can cross it as long
    // as the controlling record is available.
    CONDITIONAL_CLIFFORD,
    RECORD_PARITY,  // Writes a parity of earlier records and classical noise outcomes
    RECORD_TABLE,   // Looks up an integer entry in a classical table and writes m record bits
    CONDITIONAL_ROTATION,  // Classical feedback: apply exp(-i alpha pi/2 P) when control matches
    NUM_OP_TYPES           // Sentinel: must remain last for binding completeness checks
};

// A single operation in the Heisenberg IR.
//
// Layout: 16 bytes, aligned to 8 (4 ops per 64-byte L1 cache line).
//   offset 0: PauliMaskHandle mask_handle_  (4 bytes; kNoMask for non-mask ops)
//   offset 4: OpType type_                  (1 byte)
//   offset 5: uint8_t flags_                (1 byte)
//   offset 6: padding                       (2 bytes)
//   offset 8: union payload                 (8 bytes; double-aligned)
//
// For mask-carrying ops, mask_handle_ indexes into HirModule::pauli_masks.
// The (X, Z, sign) triple is stored in the arena slot. The Pauli string is
// encoded in the computational basis: X_i set means bit i of x; Z_i set
// means bit i of z; both set means Y_i.
//
// Construct via HirModule::append_* builders. For mask-carrying ops, the
// builders copy the given (X, Z, sign) mask into a new arena slot.
struct HeisenbergOp {
    static constexpr uint8_t FLAG_IS_DAGGER = 1 << 0;
    static constexpr uint8_t FLAG_INVERTED = 1 << 1;
    static constexpr uint8_t FLAG_HIDDEN = 1 << 2;

    [[nodiscard]] OpType op_type() const { return type_; }
    [[nodiscard]] PauliMaskHandle mask_handle() const { return mask_handle_; }
    [[nodiscard]] bool has_mask() const { return mask_handle_ != kNoMask; }
    [[nodiscard]] uint8_t flags() const { return flags_; }

    [[nodiscard]] bool is_dagger() const { return (flags_ & FLAG_IS_DAGGER) != 0; }
    void set_dagger(bool v) {
        if (v)
            flags_ |= FLAG_IS_DAGGER;
        else
            flags_ &= ~FLAG_IS_DAGGER;
    }

    [[nodiscard]] bool is_hidden() const { return (flags_ & FLAG_HIDDEN) != 0; }
    void set_hidden(bool v) {
        if (v)
            flags_ |= FLAG_HIDDEN;
        else
            flags_ &= ~FLAG_HIDDEN;
    }

    /// Whether a RECORD_PARITY or CONDITIONAL_ROTATION complements its target parity or control.
    [[nodiscard]] bool is_inverted() const { return (flags_ & FLAG_INVERTED) != 0; }

    /// The record a MEASURE or a RECORD_PARITY writes.
    [[nodiscard]] MeasRecordIdx meas_record_idx() const {
        assert((type_ == OpType::MEASURE || type_ == OpType::RECORD_PARITY) &&
               "meas_record_idx called on an op that writes no record");
        return static_cast<MeasRecordIdx>(type_ == OpType::MEASURE ? measure_.meas_record_idx
                                                                   : parity_.meas_record_idx);
    }

    [[nodiscard]] ControllingMeasIdx controlling_meas() const {
        assert((type_ == OpType::CONDITIONAL_PAULI || type_ == OpType::CONDITIONAL_CLIFFORD ||
                type_ == OpType::CONDITIONAL_ROTATION) &&
               "controlling_meas called on non-CONDITIONAL op");
        return static_cast<ControllingMeasIdx>(type_ == OpType::CONDITIONAL_ROTATION
                                                   ? conditional_rotation_.controlling_meas
                                                   : conditional_.controlling_meas);
    }

    [[nodiscard]] uint32_t conditional_rotation_angle_idx() const {
        assert(type_ == OpType::CONDITIONAL_ROTATION &&
               "conditional_rotation_angle_idx called on non-CONDITIONAL_ROTATION op");
        return conditional_rotation_.angle_idx;
    }

    [[nodiscard]] uint32_t parity_target_list_idx() const {
        assert(type_ == OpType::RECORD_PARITY &&
               "parity_target_list_idx called on non-RECORD_PARITY op");
        return parity_.target_list_idx;
    }

    [[nodiscard]] uint32_t table_first_meas_record() const {
        assert(type_ == OpType::RECORD_TABLE &&
               "table_first_meas_record called on non-RECORD_TABLE op");
        return table_.first_meas_record;
    }

    [[nodiscard]] uint8_t table_num_outputs() const {
        assert(type_ == OpType::RECORD_TABLE && "table_num_outputs called on non-RECORD_TABLE op");
        return aux_;
    }

    [[nodiscard]] uint32_t table_call_idx() const {
        assert(type_ == OpType::RECORD_TABLE && "table_call_idx called on non-RECORD_TABLE op");
        return table_.call_idx;
    }

    [[nodiscard]] NoiseSiteIdx noise_site_idx() const {
        assert(type_ == OpType::NOISE && "noise_site_idx called on non-NOISE op");
        return static_cast<NoiseSiteIdx>(noise_.site_idx);
    }

    [[nodiscard]] ReadoutNoiseIdx readout_noise_idx() const {
        assert(type_ == OpType::READOUT_NOISE &&
               "readout_noise_idx called on non-READOUT_NOISE op");
        return static_cast<ReadoutNoiseIdx>(readout_.entry_idx);
    }

    [[nodiscard]] DetectorIdx detector_idx() const {
        assert(type_ == OpType::DETECTOR && "detector_idx called on non-DETECTOR op");
        return static_cast<DetectorIdx>(detector_.target_list_idx);
    }

    [[nodiscard]] ObservableIdx observable_idx() const {
        assert(type_ == OpType::OBSERVABLE && "observable_idx called on non-OBSERVABLE op");
        return static_cast<ObservableIdx>(observable_.obs_idx);
    }

    [[nodiscard]] uint32_t observable_target_list_idx() const {
        assert(type_ == OpType::OBSERVABLE &&
               "observable_target_list_idx called on non-OBSERVABLE op");
        return observable_.target_list_idx;
    }

    [[nodiscard]] ExpValIdx exp_val_idx() const {
        assert(type_ == OpType::EXP_VAL && "exp_val_idx called on non-EXP_VAL op");
        return static_cast<ExpValIdx>(exp_val_.exp_val_idx);
    }

    [[nodiscard]] InstrumentSiteIdx instrument_site_idx() const {
        assert(type_ == OpType::INSTRUMENT && "instrument_site_idx called on non-INSTRUMENT op");
        return static_cast<InstrumentSiteIdx>(instrument_.site_idx);
    }

    [[nodiscard]] double alpha() const {
        assert(type_ == OpType::PHASE_ROTATION && "alpha called on non-PHASE_ROTATION op");
        return phase_.alpha;
    }

    [[nodiscard]] bool is_rotation() const {
        return type_ == OpType::T_GATE || type_ == OpType::PHASE_ROTATION;
    }

    [[nodiscard]] double half_turns() const {
        return type_ == OpType::T_GATE ? (is_dagger() ? -0.25 : 0.25) : alpha();
    }

    // Static factories. Each takes the mask handle (or kNoMask for ops with
    // no Pauli) plus the per-op payload, and produces a fully-initialized
    // HeisenbergOp. Use HirModule::append_* to store the mask and build the
    // op together; these factories do not validate that the handle belongs
    // to any specific arena.
    static HeisenbergOp make_tgate(PauliMaskHandle handle, bool dagger) {
        HeisenbergOp op(OpType::T_GATE, handle);
        op.set_dagger(dagger);
        return op;
    }
    static HeisenbergOp make_measure(PauliMaskHandle handle, MeasRecordIdx meas_idx) {
        HeisenbergOp op(OpType::MEASURE, handle);
        op.measure_.meas_record_idx = static_cast<uint32_t>(meas_idx);
        return op;
    }
    static HeisenbergOp make_conditional(PauliMaskHandle handle,
                                         ControllingMeasIdx controlling_meas) {
        HeisenbergOp op(OpType::CONDITIONAL_PAULI, handle);
        op.conditional_.controlling_meas = static_cast<uint32_t>(controlling_meas);
        return op;
    }
    static HeisenbergOp make_conditional_clifford(PauliMaskHandle handle,
                                                  ControllingMeasIdx controlling_meas) {
        HeisenbergOp op(OpType::CONDITIONAL_CLIFFORD, handle);
        op.conditional_.controlling_meas = static_cast<uint32_t>(controlling_meas);
        return op;
    }
    static HeisenbergOp make_conditional_rotation(PauliMaskHandle handle,
                                                  ControllingMeasIdx controlling_meas,
                                                  uint32_t angle_idx, bool inverted) {
        HeisenbergOp op(OpType::CONDITIONAL_ROTATION, handle);
        op.conditional_rotation_.controlling_meas = static_cast<uint32_t>(controlling_meas);
        op.conditional_rotation_.angle_idx = angle_idx;
        if (inverted) {
            op.flags_ |= FLAG_INVERTED;
        }
        return op;
    }
    static HeisenbergOp make_record_parity(MeasRecordIdx meas_idx, uint32_t target_list_idx,
                                           bool inverted) {
        HeisenbergOp op(OpType::RECORD_PARITY, kNoMask);
        op.parity_.meas_record_idx = static_cast<uint32_t>(meas_idx);
        op.parity_.target_list_idx = target_list_idx;
        if (inverted) {
            op.flags_ |= FLAG_INVERTED;
        }
        return op;
    }
    static HeisenbergOp make_record_table(MeasRecordIdx first_meas_idx, uint8_t num_outputs,
                                          uint32_t call_idx) {
        assert(num_outputs >= 1 && num_outputs <= kMaxControlTableOutputs &&
               "RECORD_TABLE output count must lie in [1, 32]");
        HeisenbergOp op(OpType::RECORD_TABLE, kNoMask);
        op.aux_ = num_outputs;
        op.table_.first_meas_record = static_cast<uint32_t>(first_meas_idx);
        op.table_.call_idx = call_idx;
        return op;
    }
    static HeisenbergOp make_noise(NoiseSiteIdx site_idx) {
        HeisenbergOp op(OpType::NOISE, kNoMask);
        op.noise_.site_idx = static_cast<uint32_t>(site_idx);
        return op;
    }
    static HeisenbergOp make_readout_noise(ReadoutNoiseIdx entry_idx) {
        HeisenbergOp op(OpType::READOUT_NOISE, kNoMask);
        op.readout_.entry_idx = static_cast<uint32_t>(entry_idx);
        return op;
    }
    static HeisenbergOp make_detector(DetectorIdx target_list_idx) {
        HeisenbergOp op(OpType::DETECTOR, kNoMask);
        op.detector_.target_list_idx = static_cast<uint32_t>(target_list_idx);
        return op;
    }
    static HeisenbergOp make_observable(ObservableIdx obs_idx, uint32_t target_list_idx) {
        HeisenbergOp op(OpType::OBSERVABLE, kNoMask);
        op.observable_.obs_idx = static_cast<uint32_t>(obs_idx);
        op.observable_.target_list_idx = target_list_idx;
        return op;
    }
    static HeisenbergOp make_exp_val(PauliMaskHandle handle, ExpValIdx idx) {
        HeisenbergOp op(OpType::EXP_VAL, handle);
        op.exp_val_.exp_val_idx = static_cast<uint32_t>(idx);
        return op;
    }
    static HeisenbergOp make_phase_rotation(PauliMaskHandle handle, double alpha) {
        alpha = canonicalize_rotation_angle(alpha);
        if (std::abs(alpha) == 0.25) {
            return make_tgate(handle, alpha < 0);
        }
        HeisenbergOp op(OpType::PHASE_ROTATION, handle);
        op.phase_.alpha = alpha;
        return op;
    }
    static HeisenbergOp make_instrument(PauliMaskHandle handle, InstrumentSiteIdx site_idx) {
        HeisenbergOp op(OpType::INSTRUMENT, handle);
        op.instrument_.site_idx = static_cast<uint32_t>(site_idx);
        return op;
    }

    /// Reuse this slot for a synthesized T gate, preserving its mask handle.
    /// The caller sets the sign in the mask arena.
    void reset_to_tgate(bool dagger) {
        type_ = OpType::T_GATE;
        flags_ = 0;
        aux_ = 0;
        set_dagger(dagger);
        measure_ = {0};
    }

  private:
    HeisenbergOp(OpType t, PauliMaskHandle h)
        : mask_handle_(h), type_(t), flags_(0), aux_(0), pad_(0) {
        measure_ = {0};
    }

    PauliMaskHandle mask_handle_;  // 4 bytes (kNoMask for ops with no Pauli)

    OpType type_;                   // 1 byte
    uint8_t flags_;                 // 1 byte
    uint8_t aux_;                   // 1 byte (RECORD_TABLE output count)
    [[maybe_unused]] uint8_t pad_;  // Keeps the payload aligned without implicit padding.

    // Per-OpType payload variants. Named to keep clang's
    // -Wgnu-anonymous-struct-in-union extension warning quiet.
    struct MeasurePayload {
        uint32_t meas_record_idx;
    };
    struct ConditionalPayload {
        uint32_t controlling_meas;
    };
    struct NoisePayload {
        uint32_t site_idx;
    };
    struct ReadoutPayload {
        uint32_t entry_idx;
    };
    struct DetectorPayload {
        uint32_t target_list_idx;
    };
    struct ObservablePayload {
        uint32_t obs_idx;
        uint32_t target_list_idx;
    };
    struct PhasePayload {
        double alpha;
    };
    struct ExpValPayload {
        uint32_t exp_val_idx;
    };
    struct InstrumentPayload {
        uint32_t site_idx;
    };
    struct ParityPayload {
        uint32_t meas_record_idx;
        uint32_t target_list_idx;
    };
    struct TablePayload {
        uint32_t first_meas_record;
        uint32_t call_idx;
    };
    struct ConditionalRotationPayload {
        uint32_t controlling_meas;
        uint32_t angle_idx;
    };

    union {
        MeasurePayload measure_;
        ConditionalPayload conditional_;
        NoisePayload noise_;
        ReadoutPayload readout_;
        DetectorPayload detector_;
        ObservablePayload observable_;
        PhasePayload phase_;
        ExpValPayload exp_val_;
        InstrumentPayload instrument_;
        ParityPayload parity_;
        TablePayload table_;
        ConditionalRotationPayload conditional_rotation_;
    };
};

static_assert(sizeof(HeisenbergOp) == 16, "HeisenbergOp must be exactly 16 bytes");

struct HirModule;

/// Optional detector postselection, reference-parity metadata, and cumulative
/// specialization assumptions carried across HIR optimization and lowering.
struct PostselectionMetadata {
    std::vector<uint8_t> mask;
    std::vector<uint8_t> expected_detectors;
    std::vector<uint8_t> expected_observables;

    // Pre-specialization snapshot retained when an optimization pass rewrites
    // ops under postselection so compute_reference_syndrome() can still
    // evaluate the un-postselected noiseless trajectory.
    std::shared_ptr<const HirModule> pre_postselection_hir;

    // Cumulative detector postselection assumptions across all specialization
    // passes that have rewritten this module.
    std::vector<uint8_t> assumed_mask;
    std::vector<uint8_t> assumed_expected_detectors;

    void clear() {
        mask.clear();
        expected_detectors.clear();
        expected_observables.clear();
        pre_postselection_hir.reset();
        assumed_mask.clear();
        assumed_expected_detectors.clear();
    }

    void validate_assumptions(uint32_t num_detectors) const {
        for (uint32_t d = 0; d < num_detectors; ++d) {
            const bool assumed = d < assumed_mask.size() && assumed_mask[d] != 0;
            const bool current = d < mask.size() && mask[d] != 0;
            if (assumed && (current || d < expected_detectors.size())) {
                const bool assumed_expected =
                    d < assumed_expected_detectors.size() && assumed_expected_detectors[d] != 0;
                const bool current_expected =
                    d < expected_detectors.size() && expected_detectors[d] != 0;
                if (assumed_expected != current_expected) {
                    throw std::invalid_argument(
                        "expected_detectors conflicts with postselected HIR");
                }
            }
        }
    }

    void record_specialization(HirModule&& before);
};

/// HIR module: parsed, traced output of the Front-End. Owns Pauli mask
/// arenas, op vector, side-tables, and circuit metadata. Construct with the
/// register width; default construction yields zero-width arenas.
struct HirModule {
    HirModule() = default;

    explicit HirModule(uint32_t n_qubits) : pauli_masks(n_qubits), noise_channel_masks(n_qubits) {
        num_qubits = n_qubits;
    }

    PauliMaskArena pauli_masks;
    PauliMaskArena noise_channel_masks;

    std::vector<HeisenbergOp> ops;
    std::vector<NoiseSite> noise_sites;
    std::vector<ReadoutNoiseEntry> readout_noise;
    std::vector<InstrumentSite> instrument_sites;
    std::vector<std::vector<uint32_t>> detector_targets;
    std::vector<std::vector<uint32_t>> observable_targets;
    std::vector<ParityTargets> parity_targets;
    std::vector<ClassicalNoiseSite> classical_noise_sites;
    std::vector<ControlTable> control_tables;
    std::vector<ControlTableCall> table_calls;
    std::vector<double> conditional_rotation_angles;

    uint32_t num_qubits = 0;
    uint32_t num_measurements = 0;
    uint32_t num_hidden_measurements = 0;
    uint32_t num_detectors = 0;
    uint32_t num_observables = 0;
    uint32_t num_exp_vals = 0;

    // Under damping="neglect", dormant-random instrument sites skip the
    // expansion and apply no no-fire back-action. The noncomputational
    // policy is module-wide, so trace() records it once rather than on every
    // InstrumentSite.
    bool neglect_instrument_damping = false;

    /// Parallel to ops: source_map[i] lists the source line(s) that
    /// produced ops[i]. Empty inner vector means an optimizer pass
    /// invalidated the map for that op.
    std::vector<std::vector<uint32_t>> source_map;

    // Number of NOISE ops originally preceding each operation.
    // Empty means use the current operation order. Otherwise, entries must
    // stay aligned with ops through reordering and deletion. Removing all
    // noise clears this mapping; NOISE ops retain their relative order.
    std::vector<uint32_t> logical_noise_prefix;

    PostselectionMetadata postselection;

    std::optional<Tableau> final_tableau;

    // Hidden measurement slot trace() assigned to the requested node's
    // reset (set when InstrumentTraceOptions::forced_traceout_node names a
    // valid single-target reset; nullopt when no slot was requested).
    std::optional<size_t> forced_traceout_slot;

    /// True when the evolution is a fixed unitary: no measurements, noise,
    /// readout noise, or measurement-conditioned gates. Deterministic
    /// modules have a well-defined final state ray; stochastic ones are only
    /// defined per shot.
    [[nodiscard]] bool is_deterministic() const {
        if (!classical_noise_sites.empty()) {
            return false;
        }
        for (const auto& op : ops) {
            const OpType type = op.op_type();
            if (type == OpType::MEASURE || type == OpType::NOISE || type == OpType::READOUT_NOISE ||
                type == OpType::CONDITIONAL_PAULI || type == OpType::CONDITIONAL_CLIFFORD ||
                type == OpType::CONDITIONAL_ROTATION || type == OpType::INSTRUMENT) {
                return false;
            }
        }
        return true;
    }

    /// True when a conditioned gate other than a Pauli remains, which only a
    /// plan with a runtime Clifford frame can apply.
    [[nodiscard]] bool has_conditioned_gate() const {
        return std::ranges::any_of(ops, [](const HeisenbergOp& op) {
            return op.op_type() == OpType::CONDITIONAL_CLIFFORD ||
                   op.op_type() == OpType::CONDITIONAL_ROTATION;
        });
    }

    /// Whether noise positions are recorded. A partial mapping is invalid.
    [[nodiscard]] bool has_logical_noise_prefix() const {
        if (logical_noise_prefix.empty()) {
            return false;
        }
        if (logical_noise_prefix.size() != ops.size()) {
            throw std::invalid_argument(
                "HIR logical noise prefix size does not match the operation count");
        }
        return true;
    }

    /// True if the mapping is redundant with the current operation order.
    /// Malformed mappings do not match and must not be discarded.
    [[nodiscard]] bool logical_noise_prefix_matches_schedule() const {
        if (logical_noise_prefix.empty()) {
            return true;
        }
        if (logical_noise_prefix.size() != ops.size()) {
            return false;
        }
        uint32_t noise_count = 0;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (logical_noise_prefix[i] != noise_count) {
                return false;
            }
            if (ops[i].op_type() == OpType::NOISE) {
                ++noise_count;
            }
        }
        return true;
    }

    /// Record current noise positions before operations can cross noise.
    /// Preserve an existing mapping, since its positions may already differ.
    void materialize_logical_noise_prefix() {
        if (has_logical_noise_prefix()) {
            return;
        }
        logical_noise_prefix.reserve(ops.size());
        uint32_t schedule_count = 0;
        for (const HeisenbergOp& op : ops) {
            logical_noise_prefix.push_back(schedule_count);
            if (op.op_type() == OpType::NOISE) {
                ++schedule_count;
            }
        }
    }

    // --- Mask accessors ---

    [[nodiscard]] SparseMaskView destab_mask(const HeisenbergOp& op) const {
        return mask_view(op).x();
    }
    [[nodiscard]] SparseMaskView stab_mask(const HeisenbergOp& op) const {
        return mask_view(op).z();
    }
    [[nodiscard]] bool sign(const HeisenbergOp& op) const { return mask_view(op).sign(); }
    [[nodiscard]] PauliMaskView mask_view(const HeisenbergOp& op) const {
        assert(op.has_mask());
        return pauli_masks.at(op.mask_handle());
    }
    [[nodiscard]] double conditional_rotation_angle(const HeisenbergOp& op) const {
        return conditional_rotation_angles.at(op.conditional_rotation_angle_idx());
    }

    // --- Builders for mask-carrying ops ---
    //
    // Each builder copies the mask into pauli_masks and appends the op that
    // references it. Example:
    //
    //     hir.append_tgate(/*dagger=*/false, PauliMask(rewound.x(), rewound.z(), rewound.sign()));

    HeisenbergOp& append_tgate(bool dagger, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_tgate(pauli_masks.append(mask), dagger));
        return ops.back();
    }
    HeisenbergOp& append_measure(MeasRecordIdx idx, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_measure(pauli_masks.append(mask), idx));
        return ops.back();
    }
    HeisenbergOp& append_conditional(ControllingMeasIdx idx, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_conditional(pauli_masks.append(mask), idx));
        return ops.back();
    }
    HeisenbergOp& append_conditional_clifford(ControllingMeasIdx idx, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_conditional_clifford(pauli_masks.append(mask), idx));
        return ops.back();
    }
    HeisenbergOp& append_conditional_rotation(ControllingMeasIdx idx, bool inverted, double alpha,
                                              PauliMaskView mask) {
        if (conditional_rotation_angles.size() >= std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("Conditional rotation table exceeds uint32 index range");
        }
        const auto angle_idx = static_cast<uint32_t>(conditional_rotation_angles.size());
        conditional_rotation_angles.push_back(canonicalize_rotation_angle(alpha));
        ops.push_back(HeisenbergOp::make_conditional_rotation(pauli_masks.append(mask), idx,
                                                              angle_idx, inverted));
        return ops.back();
    }
    HeisenbergOp& append_phase_rotation(double alpha, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_phase_rotation(pauli_masks.append(mask), alpha));
        return ops.back();
    }
    HeisenbergOp& append_exp_val(ExpValIdx idx, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_exp_val(pauli_masks.append(mask), idx));
        return ops.back();
    }
    HeisenbergOp& append_instrument(InstrumentSiteIdx idx, PauliMaskView mask) {
        ops.push_back(HeisenbergOp::make_instrument(pauli_masks.append(mask), idx));
        return ops.back();
    }

    // --- Builders for ops that don't carry a Pauli mask ---

    HeisenbergOp& append_noise(NoiseSiteIdx idx) {
        ops.push_back(HeisenbergOp::make_noise(idx));
        return ops.back();
    }
    HeisenbergOp& append_readout_noise(ReadoutNoiseIdx idx) {
        ops.push_back(HeisenbergOp::make_readout_noise(idx));
        return ops.back();
    }
    HeisenbergOp& append_detector(DetectorIdx idx) {
        ops.push_back(HeisenbergOp::make_detector(idx));
        return ops.back();
    }
    HeisenbergOp& append_observable(ObservableIdx obs_idx, uint32_t target_list_idx) {
        ops.push_back(HeisenbergOp::make_observable(obs_idx, target_list_idx));
        return ops.back();
    }
    HeisenbergOp& append_record_parity(MeasRecordIdx meas_idx, uint32_t target_list_idx,
                                       bool inverted) {
        ops.push_back(HeisenbergOp::make_record_parity(meas_idx, target_list_idx, inverted));
        return ops.back();
    }
    HeisenbergOp& append_record_table(MeasRecordIdx first_meas_idx, uint8_t num_outputs,
                                      uint32_t call_idx) {
        ops.push_back(HeisenbergOp::make_record_table(first_meas_idx, num_outputs, call_idx));
        return ops.back();
    }

    // --- In-place mutation of existing op slots ---

    /// Replace an op's mask. Invalidates views of that op's mask only.
    void set_mask(const HeisenbergOp& op, PauliMaskView mask) {
        assert(op.has_mask());
        pauli_masks.assign(op.mask_handle(), mask);
    }

    void set_mask(const HeisenbergOp& op, const PauliString& axis) {
        assert(op.has_mask());
        pauli_masks.assign(op.mask_handle(), axis.x(), axis.z(), axis.sign());
    }

    void set_sign(const HeisenbergOp& op, bool s) {
        assert(op.has_mask());
        pauli_masks.set_sign(op.mask_handle(), s);
    }

    /// Convert an existing mask-carrying op to a T_GATE while preserving
    /// its mask handle. Resets the arena slot's sign to false to match
    /// the peephole pass's normalization convention.
    void demote_to_tgate(HeisenbergOp& op, bool dagger) {
        set_sign(op, false);
        op.reset_to_tgate(dagger);
    }

    /// Store a fused or simplified rotation about the unsigned axis.
    void rewrite_rotation(HeisenbergOp& op, double alpha) {
        set_sign(op, false);
        op = HeisenbergOp::make_phase_rotation(op.mask_handle(), alpha);
    }

    [[nodiscard]] size_t num_ops() const { return ops.size(); }

    [[nodiscard]] size_t num_t_gates() const {
        size_t count = 0;
        for (const auto& op : ops) {
            if (op.op_type() == OpType::T_GATE)
                ++count;
        }
        return count;
    }
};

inline void PostselectionMetadata::record_specialization(HirModule&& before) {
    const uint32_t num_detectors = before.num_detectors;
    if (assumed_mask.size() < num_detectors) {
        assumed_mask.resize(num_detectors, 0);
    }
    if (assumed_expected_detectors.size() < num_detectors) {
        assumed_expected_detectors.resize(num_detectors, 0);
    }
    const auto merge_assumptions = [&](const std::vector<uint8_t>& active_mask,
                                       const std::vector<uint8_t>& expected) {
        for (uint32_t d = 0; d < num_detectors; ++d) {
            if (d >= active_mask.size() || active_mask[d] == 0) {
                continue;
            }
            const uint8_t expected_bit = (d < expected.size() && expected[d] != 0) ? 1 : 0;
            if (assumed_mask[d] != 0 && assumed_expected_detectors[d] != expected_bit) {
                throw std::invalid_argument("expected_detectors conflicts with postselected HIR");
            }
            assumed_mask[d] = 1;
            assumed_expected_detectors[d] = expected_bit;
        }
    };
    merge_assumptions(before.postselection.assumed_mask,
                      before.postselection.assumed_expected_detectors);
    merge_assumptions(before.postselection.mask, before.postselection.expected_detectors);
    if (!pre_postselection_hir) {
        pre_postselection_hir = before.postselection.pre_postselection_hir
                                    ? std::move(before.postselection.pre_postselection_hir)
                                    : std::make_shared<const HirModule>(std::move(before));
    }
}

}  // namespace clifft
