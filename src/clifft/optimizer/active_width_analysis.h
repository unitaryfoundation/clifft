#pragma once

// Structural active-width analysis for the Heisenberg IR.
//
// Tracking the unsigned dormant stabilizers and the number of dormant frame
// coordinates lets a scheduler score orders without building a sampling plan.

#include "clifft/frontend/hir.h"
#include "clifft/tableau/pauli_string.h"
#include "clifft/util/mask_view.h"

#include <cstdint>
#include <span>
#include <vector>

namespace clifft {

// Tracks the dormant stabilizer subspace S as a reduced GF(2) basis,
// initially the span of Z on every qubit. Rotations can remove a generator;
// measurements can add or replace one. Signs do not affect active width.
//
// Each row combines X bits followed by Z bits, with each half padded to
// words_per_row_ * 64 bits. Padding bits must remain zero. The independent
// rows span S; each pivot is its row's lowest set bit and is zero in every
// other row. Column bitsets transpose the active rows by qubit so sparse
// Pauli queries inspect only the columns in their support, and pivot_owner_
// maps each combined bit directly to its owning row.
class DormantSubspace {
  public:
    // Reusable mutation log for speculative search steps without cloning S.
    class UndoLog {
      public:
        void clear() {
            entries_.clear();
            words_.clear();
        }
        [[nodiscard]] bool empty() const { return entries_.empty(); }

      private:
        friend class DormantSubspace;

        enum class Kind : uint8_t { Intersect, Insert, FrameGrow, FrameShrink };

        struct Entry {
            Kind kind = Kind::Intersect;
            uint32_t row = 0;
            uint32_t saved_pivot = 0;
            uint32_t saved_begin = 0;
            uint32_t saved_end = 0;
            uint32_t active_row_words = 0;
            size_t word_offset = 0;
        };

        std::vector<Entry> entries_;
        std::vector<uint64_t> words_;
    };

    // A copy of S that stores each generator as its nonzero words, so it costs
    // memory in proportion to the generators' support. A search that keeps
    // many alternative subspaces holds snapshots and restores one at a time
    // into a single working DormantSubspace.
    class Snapshot {
      private:
        friend class DormantSubspace;

        std::vector<uint32_t> pivots_;
        // Row i owns words_[row_ends_[i - 1], row_ends_[i]).
        std::vector<size_t> row_ends_;
        std::vector<PauliWord> words_;
        uint32_t frame_ = 0;
    };

    explicit DormantSubspace(uint32_t num_qubits);

    DormantSubspace(const DormantSubspace&) = default;
    DormantSubspace& operator=(const DormantSubspace&) = default;
    DormantSubspace(DormantSubspace&&) = default;
    DormantSubspace& operator=(DormantSubspace&&) = default;

    // Coordinates outside S are active, except those a conditioned gate has
    // moved to the runtime Clifford frame and no rotation has activated yet.
    [[nodiscard]] uint32_t active_width() const { return num_qubits_ - dimension_ - frame_; }
    [[nodiscard]] uint32_t frame_coordinates() const { return frame_; }

    // Pauli arguments are unsigned bodies; signs do not affect S. The sparse
    // overloads cost time in proportion to the body's support.

    // True when `p` commutes with every current generator of S.
    [[nodiscard]] bool commutes_with_all(const PauliString& p) const {
        return commutes_with_all(body_of(p));
    }
    // A remembered row is only a hint: basis updates can replace or remove it.
    [[nodiscard]] bool commutes_with_all(PauliMaskView body,
                                         uint32_t* anticommuting_row = nullptr) const;

    // Fingerprint of the rows anticommuting with body. Compare only in the
    // same basis. Different values prove different commutation patterns.
    [[nodiscard]] uint64_t commutation_fingerprint(PauliMaskView body) const;

    // True when the unsigned Pauli body belongs to S. For a Pauli commuting
    // with S, this distinguishes a stabilizer from an active operation.
    [[nodiscard]] bool contains(const PauliString& p) const { return contains(body_of(p)); }
    [[nodiscard]] bool contains(PauliMaskView body) const;

    // If axis anticommutes with S, restrict S to generators commuting with
    // axis and return true: dimension drops by one and active width grows by one.
    // Otherwise leave S unchanged and return false.
    bool apply_rotation(const PauliString& axis) { return apply_rotation(body_of(axis)); }
    bool apply_rotation(PauliMaskView axis, UndoLog* undo = nullptr);

    // A conditioned gate about `axis`. Where it anticommutes with S, the
    // stabilizers it disturbs hold in some shots only: S is restricted as by a
    // rotation, but the coordinate enters the runtime Clifford frame and the
    // active width stays. Returns whether S changed.
    bool apply_conditioned(PauliMaskView axis, UndoLog* undo = nullptr);

    // A rotation that commutes with S without belonging to it may anticommute
    // with a stabilizer that holds in some shots, and then activates one frame
    // coordinate in those shots. Counts one frame coordinate as active, so the
    // active width bounds the width of every shot. Returns whether a frame
    // coordinate was left to count.
    bool activate_frame_coordinate(UndoLog* undo = nullptr);

    enum class MeasurementEffect : uint8_t { DormantRandom, Classical, Active };

    // A body anticommuting with S replaces a generator (DormantRandom,
    // width unchanged). A body in S is Classical and leaves S unchanged.
    // A commuting body outside S adds a generator (Active): it fixes a frame
    // coordinate while one remains, and otherwise the width drops by one.
    MeasurementEffect apply_measurement(const PauliString& body) {
        return apply_measurement(body_of(body));
    }
    MeasurementEffect apply_measurement(PauliMaskView body, UndoLog* undo = nullptr);

    // Reverses all mutations recorded in `undo` in LIFO order and clears `undo`.
    void rollback(UndoLog& undo);

    [[nodiscard]] Snapshot snapshot() const;
    // Replaces S with a snapshot taken from a subspace on the same register.
    // The basis rows return in their original order with their original pivots.
    void restore(const Snapshot& snapshot);

    // Returns unsigned generators. Bases need not match element-for-element;
    // compare subspaces by checking mutual containment of their generators.
    [[nodiscard]] std::vector<PauliString> generators() const;

    // Verifies internal row/column/pivot invariants (intended for tests).
    void verify_invariants() const;

  private:
    static constexpr uint32_t kNoOwner = ~uint32_t{0};

    [[nodiscard]] static PauliMask body_of(const PauliString& p) {
        return PauliMask(p.x(), p.z(), false);
    }

    [[nodiscard]] MaskView row_x(uint32_t index) const {
        return MaskView{std::span<const uint64_t>(
            rows_x_.data() + static_cast<size_t>(index) * words_per_row_, words_per_row_)};
    }
    [[nodiscard]] MaskView row_z(uint32_t index) const {
        return MaskView{std::span<const uint64_t>(
            rows_z_.data() + static_cast<size_t>(index) * words_per_row_, words_per_row_)};
    }

    // Scratch mask of generators anticommuting with body.
    std::span<uint64_t> anticommuting_rows(PauliMaskView body) const;

    void toggle_row_in_cols(uint32_t row_idx, const uint64_t* vx, const uint64_t* vz,
                            uint32_t begin_w, uint32_t end_w);

    void xor_rows(const uint64_t* vx, const uint64_t* vz, uint32_t v_begin, uint32_t v_end,
                  std::span<const uint64_t> target_rows);

    void write_row(uint32_t slot, uint32_t pivot, uint32_t begin_w, uint32_t end_w,
                   const uint64_t* src_x, const uint64_t* src_z);
    void clear_row(uint32_t slot);
    void move_row(uint32_t from, uint32_t to);
    void erase_row(uint32_t k);

    // Reduces `body` modulo S into scratch_[scratch_begin_ .. scratch_end_).
    // An empty range means membership in S; otherwise insert_reduced consumes it.
    void reduce_into_scratch(PauliMaskView body) const;

    // Restricts S to the subspace commuting with `body`. Returns whether a
    // generator was removed; otherwise leaves S unchanged.
    bool intersect(PauliMaskView body, UndoLog* undo);

    // Inserts the nonzero reduced vector currently in scratch, clearing its new
    // pivot from existing rows to preserve the reduced basis.
    void insert_reduced(UndoLog* undo);

    void change_frame(bool grow, UndoLog* undo);

    uint32_t num_qubits_;
    uint32_t words_per_row_;
    uint32_t dimension_;
    // Coordinates outside S that belong to the runtime Clifford frame.
    uint32_t frame_ = 0;
    std::vector<uint64_t> rows_x_;
    std::vector<uint64_t> rows_z_;
    std::vector<uint64_t> col_x_;
    std::vector<uint64_t> col_z_;
    std::vector<uint32_t> row_begin_;
    std::vector<uint32_t> row_end_;
    std::vector<uint32_t> pivot_;
    std::vector<uint32_t> pivot_owner_;

    std::vector<uint64_t> row_mask_scratch_;
    mutable std::vector<uint64_t> anti_scratch_;
    mutable std::vector<uint64_t> scratch_x_;
    mutable std::vector<uint64_t> scratch_z_;
    mutable uint32_t scratch_begin_ = 0;
    mutable uint32_t scratch_end_ = 0;
};

// Structural effects corresponding to the sampling planner's actions.
// None covers operations that leave the active state untouched.
enum class WidthEffect : uint8_t {
    None,
    RotationStabilizer,     // p in S: the planner emits no action.
    RotationNeutral,        // p commutes with S but p not in S: RotateActivePauli.
    RotationPromote,        // p anticommutes with S: PromoteDormantRotation.
    MeasureClassical,       // p in S: RecordClassical.
    MeasureDormantRandom,   // p anticommutes with S: MeasureDormantRandom.
    MeasureActive,          // p commutes with S but p not in S: MeasureActivePauli.
    InstrumentClassical,    // p in S: InstrumentMode::Classical.
    InstrumentActive,       // p commutes with S but p not in S: InstrumentMode::Active.
    InstrumentActivate,     // p anticommutes with S, damping applies: InstrumentMode::Activate.
    InstrumentDormantTrap,  // p anticommutes with S, damping neglected:
                            // InstrumentMode::DormantTrap.
    // A conditioned gate whose p anticommutes with S: ApplyConditionalClifford.
    // The coordinate enters the runtime Clifford frame at no active width. A
    // later RotationNeutral may activate it, and counts as if it did.
    ConditionalClifford,
};

struct WidthTransition {
    uint32_t before = 0;
    uint32_t after = 0;
    WidthEffect effect = WidthEffect::None;

    // Even a RotationNeutral can activate a dormant frame coordinate.
    [[nodiscard]] bool expands() const { return after > before; }
};

struct ActiveWidthTrace {
    uint32_t initial_width = 0;
    uint32_t peak_width = 0;
    uint32_t final_width = 0;
    std::vector<WidthTransition> transitions;
};

// Apply one operation immediately. Complete traces and summaries can defer
// conditioned Clifford updates while their axes commute with subsequent ops.
[[nodiscard]] WidthTransition classify_and_apply(const HirModule& hir, const HeisenbergOp& op,
                                                 DormantSubspace& subspace,
                                                 DormantSubspace::UndoLog* undo = nullptr);

namespace detail {

inline bool instrument_damping_neglected(const HirModule& hir, const HeisenbergOp& op) {
    const InstrumentSite& site =
        hir.instrument_sites.at(static_cast<uint32_t>(op.instrument_site_idx()));
    return hir.neglect_instrument_damping ||
           site.probabilities.p_fire[0] == site.probabilities.p_fire[1];
}

// Classify expansion without changing the subspace. The row is a rechecked hint.
inline bool is_expanding(const HirModule& hir, const HeisenbergOp& op,
                         const DormantSubspace& subspace, uint32_t& anticommuting_row) {
    switch (op.op_type()) {
        case OpType::T_GATE:
        case OpType::PHASE_ROTATION:
        case OpType::CONDITIONAL_ROTATION: {
            const PauliMaskView axis = hir.mask_view(op);
            // With a dormant frame coordinate, only stabilizer rotations
            // are guaranteed to leave the width unchanged.
            if (subspace.frame_coordinates() != 0) {
                return !subspace.contains(axis);
            }
            return !subspace.commutes_with_all(axis, &anticommuting_row);
        }
        case OpType::INSTRUMENT: {
            if (subspace.commutes_with_all(hir.mask_view(op), &anticommuting_row)) {
                return false;  // Classical or Active: non-expanding.
            }
            return !instrument_damping_neglected(hir, op);
        }
        default:
            return false;
    }
}

// Requires a non-expanding verdict for this op and the current subspace.
// With a dormant frame coordinate the probe already established membership.
inline WidthTransition apply_non_expanding(const HirModule& hir, const HeisenbergOp& op,
                                           DormantSubspace& subspace,
                                           DormantSubspace::UndoLog* undo = nullptr) {
    if (op.is_rotation() || op.op_type() == OpType::CONDITIONAL_ROTATION) {
        const uint32_t width = subspace.active_width();
        const bool stabilizer =
            subspace.frame_coordinates() != 0 || subspace.contains(hir.mask_view(op));
        return {width, width,
                stabilizer ? WidthEffect::RotationStabilizer : WidthEffect::RotationNeutral};
    }
    return classify_and_apply(hir, op, subspace, undo);
}

// Per-operation contribution to estimate_dense_work, for scoring a
// candidate schedule incrementally.
[[nodiscard]] double dense_work_contribution(WidthEffect effect, uint32_t before, uint32_t after);

}  // namespace detail

struct ActiveWidthCost {
    uint32_t peak_width = 0;
    double dense_work = 0.0;
};

// Returns peak active width and estimated dense work without allocating a
// per-operation transition vector.
[[nodiscard]] ActiveWidthCost summarize_active_width(const HirModule& hir);
[[nodiscard]] ActiveWidthCost summarize_active_width(const HirModule& hir,
                                                     std::span<const uint32_t> order);

// Returns one structural transition per HIR op without modifying hir.
// Unlike plan_sampling, this does not enforce the dense active-width limit:
// predicting a width trace does not require allocating a dense state.
[[nodiscard]] ActiveWidthTrace analyze_active_width(const HirModule& hir);

// Estimates dense work by summing 2^w for actions that touch coefficients.
// Uses the width before a collapsing measurement and after other dense actions.
// This breaks ties between schedules with equal peak width; it is a heuristic
// that does not account for kernel fusion, batching, or ISA dispatch.
[[nodiscard]] double estimate_dense_work(const ActiveWidthTrace& trace);

}  // namespace clifft
