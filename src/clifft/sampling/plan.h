#pragma once

// SamplingPlan is a private semantic IR produced after a circuit is compiled
// to HIR and optimized. It captures the action sequence needed to sample the
// circuit, including stochastic events as Boolean symbols, changes to the
// active state, record writes, and instrument boundaries. This separates
// compile-once planning from values determined for each shot.
//
// The plan is executor-independent. CPU layout, SIMD selection, dispatch, and
// device lowering belong to execution-specific layers, which should lower it
// to packed, preallocated storage before entering per-shot hot loops.
//
// An active coordinate is represented explicitly in the dense 2^k coefficient
// state. A dormant coordinate remains stabilizer-only until an operation makes
// it active. Affine symbols are per-shot Boolean values that carry stochastic
// dependencies without expanding the coefficient state.
//
// The symbolic-expression and stabilizer-coordinate split is informed by:
// SymFT: Universal Fault-Tolerant Quantum Circuit Simulation via Symbolic
// Clifford--Pauli Frames and Stabilizer Coordinates, arXiv:2607.28600.

#include "clifft/tableau/tableau.h"
#include "clifft/util/config.h"
#include "clifft/util/numeric.h"

#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace clifft::sampling {

// A symbol is a plan-local Boolean variable representing a sampled circuit
// outcome or a parity derived from earlier symbols.
enum class SymbolKind : uint8_t {
    Unused,        // Stable operation-order slot that this compiled plan does not need.
    Presampled,    // Available before the action stream, such as sampled noise.
    Derived,       // Computed as a parity of previously available symbols.
    Branch,        // Sampled while applying a measurement action.
    Readout,       // Sampled from a record-dependent readout channel.
    Instrument,    // Records an in-line computational instrument destination flip.
    ControlTable,  // Computed by looking up an entry in a classical control table.
};

// Strongly typed plan-local indices prevent unrelated storage from being
// indexed interchangeably.
enum class SymbolId : uint32_t {};
enum class RecordSlot : uint32_t {};
enum class ControlTableId : uint32_t {};
enum class NoiseSiteId : uint32_t {};
enum class InstrumentSiteId : uint32_t {};
enum class DetectorSlot : uint32_t {};
enum class ObservableSlot : uint32_t {};
enum class ExpValSlot : uint32_t {};

[[nodiscard]] constexpr uint32_t index(SymbolId id) noexcept {
    return static_cast<uint32_t>(id);
}
[[nodiscard]] constexpr uint32_t index(RecordSlot slot) noexcept {
    return static_cast<uint32_t>(slot);
}
[[nodiscard]] constexpr uint32_t index(ControlTableId id) noexcept {
    return static_cast<uint32_t>(id);
}
[[nodiscard]] constexpr uint32_t index(NoiseSiteId site) noexcept {
    return static_cast<uint32_t>(site);
}
[[nodiscard]] constexpr uint32_t index(InstrumentSiteId site) noexcept {
    return static_cast<uint32_t>(site);
}
[[nodiscard]] constexpr uint32_t index(DetectorSlot slot) noexcept {
    return static_cast<uint32_t>(slot);
}
[[nodiscard]] constexpr uint32_t index(ObservableSlot slot) noexcept {
    return static_cast<uint32_t>(slot);
}
[[nodiscard]] constexpr uint32_t index(ExpValSlot slot) noexcept {
    return static_cast<uint32_t>(slot);
}

// A parity expression over plan symbols, optionally XORed with true. For
// example, s0 ^ s2 ^ true can track how sampled noise and a measurement branch
// combine into a later sign or record bit. Terms are stored in strict ascending
// order; XOR construction removes duplicates.
class AffineBool {
  public:
    AffineBool() = default;
    explicit AffineBool(bool constant);
    AffineBool(bool constant, std::vector<SymbolId> terms);

    [[nodiscard]] static AffineBool symbol(SymbolId id);
    // Planner internals can preserve storage when they already produced the
    // canonical ordering. Debug builds validate this precondition.
    [[nodiscard]] static AffineBool from_canonical_terms(bool constant,
                                                         std::vector<SymbolId> terms);
    [[nodiscard]] bool constant() const { return constant_; }
    [[nodiscard]] const std::vector<SymbolId>& terms() const { return terms_; }
    [[nodiscard]] bool is_canonical() const;

    AffineBool& operator^=(const AffineBool& other);
    AffineBool& operator^=(AffineBool&& other);
    AffineBool& operator^=(bool value);

    friend bool operator==(const AffineBool&, const AffineBool&) = default;

  private:
    struct CanonicalTermsTag {};

    AffineBool(bool constant, std::vector<SymbolId> terms, CanonicalTermsTag);

    bool constant_ = false;
    std::vector<SymbolId> terms_;
};

[[nodiscard]] AffineBool operator^(AffineBool left, const AffineBool& right);
[[nodiscard]] AffineBool operator^(AffineBool left, bool right);
[[nodiscard]] AffineBool operator^(bool left, AffineBool right);

// Operations requiring coefficient-state work are expressed over active
// stabilizer coordinates. An active coordinate is represented explicitly in
// the dense 2^k coefficient state. ActivePauli stores the unsigned Hermitian
// operator i^popcount(x & z) X^x Z^z. Each action carries a separate AffineBool
// that can change its sign for each shot.
//
// Exponential storage requirements currently restrict dense active widths to
// below kDenseActiveWidthLimit, which fits in one uint64_t. This assertion
// requires reconsidering the mask representation if that limit ever grows.
static_assert(kDenseActiveWidthLimit <= std::numeric_limits<uint64_t>::digits);

struct ActivePauli {
    uint64_t x = 0;
    uint64_t z = 0;

    [[nodiscard]] bool is_identity() const;
};

// Applies exp(-i * pi * half_turns * P / 2) to the current active state.
struct RotateActivePauli {
    ActivePauli pauli;
    double half_turns = 0.0;
    // When true for a shot, use -P, equivalently negating half_turns.
    AffineBool sign;
};

// Promotes the next active coordinate and applies the rotation that introduced
// it. The planner has already rewritten later operations into the new basis.
struct PromoteDormantRotation {
    double half_turns = 0.0;
    // When true for a shot, negate the promoted generator, equivalently negating half_turns.
    AffineBool sign;
};

// Measuring a Pauli supported on the active coordinates requires sampling and
// collapsing the coefficient state. The selected pivot is then removed, so the
// active width decreases by one. The branch symbol holds the sampled eigenvalue
// bit; outcome combines it with symbolic corrections to produce the record bit.
struct MeasureActivePauli {
    ActivePauli pauli;
    uint32_t active_pivot = 0;
    SymbolId branch{};
    AffineBool outcome;
    RecordSlot record{};
};

// A random Pauli measurement supported outside the active coefficient state
// samples an unbiased branch and replaces the selected dormant stabilizer. It
// leaves the active state unchanged. The outcome combines the branch with
// symbolic corrections to produce the record bit.
struct MeasureDormantRandom {
    uint32_t dormant_pivot = 0;
    SymbolId branch{};
    AffineBool outcome;
    RecordSlot record{};
};

// A plan can carry a runtime Clifford frame over its first frame_width
// stabilizer coordinates. Before the first frame action those coordinates
// follow the static description above. From that action on, the frame holds a
// Clifford that differs between shots, and each shot decides which of its
// coordinates are active, so later coefficient work on them is expressed as
// frame actions. Coordinates at or above frame_width stay dormant |0>.
//
// FramePauli stores the unsigned Hermitian operator i^popcount(x & z) X^x Z^z
// on frame coordinates, one bit per coordinate in ceil(frame_width / 64) words.
struct FramePauli {
    std::vector<uint64_t> x;
    std::vector<uint64_t> z;

    [[nodiscard]] bool is_identity() const;

    friend bool operator==(const FramePauli&, const FramePauli&) = default;
};

// Applies a Clifford rotation exp(-i * pi * half_turns * (-1)^sign * P / 2)
// to the frame on shots where condition is true; SQRT, PAULI, and SQRT_DAG
// name half_turns of 1/2, 1, and 3/2. A sign flip t on a T gate leaves this
// kind of correction: exp(-i pi/8 (-1)^t P) = exp(+i pi/4 t P) exp(-i pi/8 P).
// When sign is true for a shot, a quarter turn reverses direction (SQRT <->
// SQRT_DAG); a Pauli turn is unchanged. Coefficients and active width are
// unchanged.
struct ApplyConditionalClifford {
    FramePauli pauli;
    CliffordRotation rotation = CliffordRotation::IDENTITY;
    AffineBool condition;
    // When true for a shot, use -P, reversing a quarter turn's direction.
    AffineBool sign{};
};

// Applies exp(-i * pi * half_turns * P / 2) to a Pauli on frame coordinates on
// shots where condition is true. The executor maps P through the frame, then
// rotates the active state or promotes one dormant frame coordinate.
struct RotateFramePauli {
    FramePauli pauli;
    double half_turns = 0.0;
    // When true for a shot, use -P, equivalently negating half_turns.
    AffineBool sign;
    AffineBool condition{true};
};

// Measures a Pauli on frame coordinates. The executor maps it through the
// frame and finds a fixed, unbiased, or coefficient-dependent outcome. The
// branch symbol holds the eigenvalue bit of the unsigned Pauli; outcome
// combines it with symbolic corrections to produce the record bit.
struct MeasureFramePauli {
    FramePauli pauli;
    SymbolId branch{};
    AffineBool outcome;
    RecordSlot record{};
};

// Ends a runtime Clifford frame whose state the plan knows: measurements have
// fixed a stabilizer on every frame coordinate, and the planner has moved
// their eigenvalue bits into the symbolic Pauli frame. Those measurements left
// every frame coordinate dormant, so no shot keeps coefficients. Every shot's
// frame returns to the identity, later actions address static coordinates
// again, and a later signed T region can start a new frame.
struct RetireFrame {};

// Hands one coordinate of a live runtime Clifford frame back to the static
// coordinates, while the rest of the frame continues. Measurements have left
// the frame's state an eigenstate of `pauli`, a Pauli on the first `width`
// frame coordinates, in every shot. The planner has changed coordinates so
// that this stabilizer is Z on coordinate width - 1, with the coordinate that
// was there in the place of `pivot`, and has moved its eigenvalue bit into the
// symbolic Pauli frame. Each shot's frame follows that change and drops the
// coordinate, which holds |0> and can serve a later region like any other
// dormant coordinate.
struct ReleaseFrameCoordinate {
    FramePauli pauli;
    uint32_t pivot = 0;
    uint32_t width = 0;
};

// Writes a deterministic expression to visible or hidden circuit record
// history without touching the state. Use DefineSymbol instead when an
// internal parity needs a reusable name but no record slot.
struct RecordClassical {
    AffineBool outcome;
    RecordSlot record{};
};

// Names an affine expression for reuse by later actions without adding a
// circuit record entry.
struct DefineSymbol {
    SymbolId symbol{};
    AffineBool value;
};

// Classical lookup table of 2^num_inputs unsigned 32-bit entries (1 <= num_inputs <= 16).
struct PlanControlTable {
    uint8_t num_inputs = 0;
    std::vector<uint32_t> entries;

    friend bool operator==(const PlanControlTable&, const PlanControlTable&) = default;
};

// Evaluates `inputs` left to right as a binary index into `table`, then writes
// the low `outputs.size()` bits of the selected entry (most significant bit
// first) to `outputs` and `records`.
struct LookupControlTable {
    ControlTableId table{};
    std::vector<AffineBool> inputs;
    std::vector<SymbolId> outputs;
    std::vector<RecordSlot> records;
};

// Samples whether a completed measurement record flips. The probability may
// depend on the record before the flip, so unlike Pauli noise this symbol is
// defined at its circuit position instead of before the action stream.
struct ApplyReadoutNoise {
    SymbolId flip{};
    AffineBool source;
    RecordSlot record{};
    double prob_zero_to_one = 0.0;
    double prob_one_to_zero = 0.0;
    // HIR readout-table identity for preparation-time external input binding.
    // Executable lowering does not retain it.
    std::optional<uint32_t> source_site = std::nullopt;
};

// Circuit outputs are XOR parities of measurement-record snapshots. A detector
// is written at its circuit position, where every referenced slot is current.
// Observable includes instead accumulate until one final write; if a referenced
// slot changes in between, the planner preserves its historical snapshot as an
// AffineBool. Otherwise it retains the cheaper RecordParity. Executors consume
// the chosen representation without repeating this freshness analysis.
//
// RecordParity is a parity over current circuit record slots. Construction
// sorts the slots and removes even multiplicities so every value has one
// deterministic representation.
class RecordParity {
  public:
    RecordParity() = default;
    RecordParity(bool constant, std::vector<RecordSlot> records);

    [[nodiscard]] bool constant() const { return constant_; }
    [[nodiscard]] const std::vector<RecordSlot>& records() const { return records_; }
    [[nodiscard]] bool is_canonical() const;

    friend bool operator==(const RecordParity&, const RecordParity&) = default;

  private:
    bool constant_ = false;
    std::vector<RecordSlot> records_;
};

// Observable writes retain the representation whose dependencies are still
// available at execution time. Record parity avoids expanding current record
// snapshots; affine form preserves historical values after a record changes.
using ObservableValue = std::variant<AffineBool, RecordParity>;

// Writes a detector parity after the planner has XORed its expected reference
// parity into the selected value. A nonzero postselected detector rejects the
// shot immediately; later actions and outputs are irrelevant for it.
struct WriteDetector {
    RecordParity outcome;
    DetectorSlot detector{};
    bool postselected = false;
};

// Writes one fully accumulated logical observable after the planner has XORed
// its expected reference parity into the selected value.
struct WriteObservable {
    ObservableValue outcome;
    ObservableSlot observable{};
};

// Writes a non-destructive Pauli expectation probe. The planner retains only
// the coefficient-kernel input, not the full transformed observable: an absent
// active projection means dormant X or Y support proved the result is zero.
struct ActiveExpectation {
    ActivePauli projection;
    AffineBool sign;
};

struct WriteExpectationValue {
    // Absence is an exact zero proved by dormant X or Y support. Keeping the
    // sign inside the active form prevents zero probes from carrying an
    // irrelevant expression.
    std::optional<ActiveExpectation> active;
    ExpValSlot exp_val{};
};

// Evaluates a non-destructive Pauli expectation probe through the shot's
// runtime Clifford frame. The executor maps pauli into active and dormant
// coordinates: dormant X or Y support gives zero, identity on active
// coordinates gives +/-1 from sign XOR the mapped frame sign, and any other
// active image scales the state expectation by that combined sign.
struct WriteFrameExpectationValue {
    FramePauli pauli;
    AffineBool sign;
    ExpValSlot exp_val{};
};

// Instruments share one semantic action because their execution forms differ
// only in how the source observable enters the dense state. The planner fixes
// that choice; runtime never performs localization or topology discovery.
enum class InstrumentMode : uint8_t {
    Classical,    // The source is the Boolean sign; no coefficient work is needed.
    Active,       // The source Pauli is already supported on active coordinates.
    Activate,     // Add one |0> coordinate before applying the source Pauli.
    DormantTrap,  // Sample a dormant-random source and let a continuation collapse it.
};

struct ApplyInstrument {
    InstrumentSiteId site{};
    InstrumentMode mode = InstrumentMode::Classical;
    // The source is identity for Classical and DormantTrap. Activate uses the
    // post-activation width, while Active uses the unchanged width.
    ActivePauli source;
    AffineBool sign;
    // Present when a computational destination can continue in-line. The
    // symbol is true exactly when that destination differs from its source.
    std::optional<SymbolId> destination_flip;
};

// Divides ahead-of-time execution segments. A continuation must preserve the
// live coefficients, active-coordinate meaning and order, active width,
// symbol and record values, and RNG position established here. It need not
// reproduce an arbitrary prior plan prefix byte-for-byte. The instrument
// action precedes this marker, so a trap resumes at the marker and samples only
// the replacement suffix's presampled-noise segment.
struct InstrumentBoundary {
    InstrumentSiteId site{};
    uint32_t next_noise_site = 0;
    uint32_t symbol_prefix_size = 0;
};

// Frame actions are the alternatives that name a Pauli on frame coordinates.
template <typename T>
concept FrameAction = requires(std::remove_cvref_t<T> action) {
    { action.pauli } -> std::same_as<FramePauli&>;
};

using SamplingAction =
    std::variant<RotateActivePauli, PromoteDormantRotation, MeasureActivePauli,
                 MeasureDormantRandom, RecordClassical, DefineSymbol, LookupControlTable,
                 ApplyReadoutNoise, WriteDetector, WriteObservable, WriteExpectationValue,
                 ApplyInstrument, InstrumentBoundary, ApplyConditionalClifford, RotateFramePauli,
                 MeasureFramePauli, WriteFrameExpectationValue, RetireFrame,
                 ReleaseFrameCoordinate>;

struct PlannedAction {
    // Dense active-coordinate widths immediately before and after this action.
    // Validation checks that adjacent actions form one continuous width chain.
    // From the first frame action on, each shot decides its own width and
    // these fields bound the dense coefficient width across all shots.
    uint32_t active_before = 0;
    uint32_t active_after = 0;
    SamplingAction action;
};

// One nonidentity outcome of a mutually exclusive Pauli-noise site. The
// identity outcome has the remaining probability and no symbol.
struct PresampledNoiseOutcome {
    SymbolId symbol{};
    double probability = 0.0;
};

struct PresampledNoiseSite {
    // Exact semantic probability copied from the HIR noise site. Execution
    // still uses the ordered outcome probabilities for channel selection.
    double total_probability = 0.0;
    std::vector<PresampledNoiseOutcome> outcomes;
    // HIR noise-table identity; absent for manually constructed plans.
    std::optional<uint32_t> source_site = std::nullopt;
};

// Plan-owned copy of one HIR instrument distribution. Source and destination
// indices use 0 for g and 1 for e. Computational entries are unconditional;
// their row sum is at most p_fire[source].
struct InstrumentDistribution {
    std::array<double, 2> p_fire{};
    std::array<std::array<double, 2>, 2> p_computational_dest{};
};

// CSR mapping from each SamplingPlan action to its one-based circuit source lines.
class PlanSourceMap {
  public:
    [[nodiscard]] bool empty() const { return size() == 0; }
    [[nodiscard]] size_t size() const { return offsets_.empty() ? 0 : offsets_.size() - 1; }
    [[nodiscard]] std::span<const uint32_t> lines_for(size_t action) const;

    void reserve(size_t num_actions, size_t num_source_lines = 0);
    void append(std::span<const uint32_t> source_lines);
    [[nodiscard]] bool is_valid_for(size_t num_actions) const;

  private:
    std::vector<uint32_t> source_lines_;
    std::vector<uint32_t> offsets_{0};
};

struct SamplingPlan {
    uint32_t num_qubits = 0;

    // Active width is the number of stabilizer coordinates represented in the
    // dense coefficient state, which contains 2^active_width entries. The
    // planner computes the peak while emitting actions so runtime lowering
    // can preallocate storage.
    uint32_t initial_active_width = 0;
    uint32_t peak_active_width = 0;

    // Number of leading stabilizer coordinates covered by the runtime Clifford
    // frame, or zero for a plan without frame actions.
    uint32_t frame_width = 0;
    // Lower bound on the peak dense width while a frame is live. The planner
    // counts only promotions required on every trajectory through the actions.
    uint32_t frame_peak_width_lower_bound = 0;

    // RecordSlot values below num_visible_records are returned to callers;
    // hidden records occupy the remaining contiguous slots. Validation checks
    // that every slot in both regions is written exactly once.
    uint32_t num_visible_records = 0;
    uint32_t num_hidden_records = 0;
    uint32_t num_detectors = 0;
    uint32_t num_observables = 0;
    uint32_t num_exp_vals = 0;

    // Present only for pure-state plans eligible for exact final-state
    // queries. It maps the final stabilizer coordinates used by the action
    // stream into physical qubits and is never read by ordinary dispatch.
    std::optional<Tableau> final_tableau;

    // Defining actions and noise-site membership remain owned by the action
    // stream and presampled distributions instead of being duplicated here.
    std::vector<SymbolKind> symbols;
    std::vector<PlanControlTable> control_tables;
    std::vector<PresampledNoiseSite> presampled_noise_sites;
    std::vector<InstrumentDistribution> instrument_distributions;
    std::vector<PlannedAction> actions;

    // Present only when a tooling caller requests source provenance during
    // planning. Ordinary compilation does not retain this debug sidecar.
    std::optional<PlanSourceMap> source_map;

    // Throws std::invalid_argument when the plan is structurally inconsistent.
    // This checks active-width transitions, masks, stable ids, record slots,
    // symbol definitions, and assignment-before-use.
    void validate() const;

    // Deterministic, executor-independent inspection for tests and diagnostics.
    [[nodiscard]] std::string inspect() const;
    [[nodiscard]] std::string inspect_action(size_t action) const;
    // Keeps action structure visible while bounding large affine expressions
    // for interactive tools. Full inspection remains available above.
    [[nodiscard]] std::string inspect_action_compact(size_t action) const;
};

// Estimates full coefficient-state traversals for a direct, unfused lowering.
// This is a planning diagnostic; an executor may fuse or specialize actions.
[[nodiscard]] uint32_t predicted_dense_passes(const SamplingAction& action);

}  // namespace clifft::sampling
