#pragma once

// Gate type enumeration and metadata for the circuit AST.
//
// This defines all gates supported by the Clifft parser, including:
// - Clifford gates (H, S, X, CX, etc.)
// - Named Pauli-product phase gates (SPP, TPP, and inverses)
// - Non-Clifford gates (T, T_DAG)
// - Measurements (M, MX, MPP, MR, MRX)
// - Resets (R, RX) - decomposed by parser into M + feedback
// - Annotations (TICK)
// - Classical feedback (CX/CY/CZ, CSPP/CSPP_DAG, and CR_PAULI with a rec control)
// - Computed record bits (MPARITY, CONTROL_TABLE, MCONTROL)

#include <cstdint>
#include <string_view>

namespace clifft {

enum class GateType : uint16_t {
    // Single-qubit Clifford gates
    H,
    S,
    S_DAG,
    X,
    Y,
    Z,

    // Additional single-qubit Cliffords
    SQRT_X,
    SQRT_X_DAG,
    SQRT_Y,
    SQRT_Y_DAG,
    H_XY,
    H_YZ,
    H_NXY,  // Stim: H but in the -X,Y plane
    H_NXZ,  // Stim: same as H_XZ but negated
    H_NYZ,  // Stim: H but in the -Y,Z plane
    C_XYZ,  // Period-3 Clifford rotations
    C_ZYX,
    C_NXYZ,
    C_NZYX,
    C_XNYZ,
    C_XYNZ,
    C_ZNYX,
    C_ZYNX,

    // Pauli-product Clifford phase gates
    SPP,
    SPP_DAG,

    // Non-Clifford gates
    T,
    T_DAG,
    TPP,
    TPP_DAG,

    // Parameterized rotation gates (continuous angles in half-turn units)
    R_X,
    R_Y,
    R_Z,
    U3,
    R_XX,
    R_YY,
    R_ZZ,
    R_PAULI,

    // Two-qubit Clifford gates
    CX,
    CY,
    CZ,
    SWAP,
    ISWAP,
    ISWAP_DAG,
    SQRT_XX,
    SQRT_XX_DAG,
    SQRT_YY,
    SQRT_YY_DAG,
    SQRT_ZZ,
    SQRT_ZZ_DAG,
    CXSWAP,
    CZSWAP,
    SWAPCX,
    XCX,
    XCY,
    XCZ,
    YCX,
    YCY,
    YCZ,

    // Measurements
    M,    // Z-basis measurement
    MX,   // X-basis measurement
    MY,   // Y-basis measurement
    MR,   // Measure + reset (Z-basis) - result visible
    MRX,  // Measure + reset (X-basis) - result visible
    MPP,  // Multi-Pauli measurement
    MXX,  // Pair measurement in XX basis (desugars to MPP)
    MYY,  // Pair measurement in YY basis (desugars to MPP)
    MZZ,  // Pair measurement in ZZ basis (desugars to MPP)

    // Resets (no visible measurement)
    R,    // Reset to |0> (Z-basis)
    RX,   // Reset to |+> (X-basis)
    RY,   // Reset to |+i> (Y-basis)
    MRY,  // Measure + reset (Y-basis) - result visible

    // Deterministic padding
    MPAD,  // Classical measurement padding (target is 0 or 1)

    // Identity no-ops (parsed for validation, never emitted to AST)
    I,         // Single-qubit identity
    II,        // Two-qubit identity
    I_ERROR,   // Single-qubit identity error (no-op)
    II_ERROR,  // Two-qubit identity error (no-op)

    // Noise channels
    X_ERROR,      // Single-qubit X error
    Y_ERROR,      // Single-qubit Y error
    Z_ERROR,      // Single-qubit Z error
    DEPOLARIZE1,  // Single-qubit depolarizing channel
    DEPOLARIZE2,  // Two-qubit depolarizing channel
    DEPOLARIZE3,  // Three-qubit depolarizing channel

    // Multi-parameter noise channels
    PAULI_CHANNEL_1,        // 3-arg: P(X), P(Y), P(Z)
    PAULI_CHANNEL_2,        // 15-arg: P(IX), P(IY), ..., P(ZZ)
    PAULI_CHANNEL_3,        // 63-arg: P(IIX), P(IIY), ..., P(ZZZ)
    CORRELATED_ERROR,       // E(p): correlated Pauli product error
    ELSE_CORRELATED_ERROR,  // Else-branch in a correlated error chain

    // Record-bit noise: emitted by the parser for noisy measurements like
    // M(p), and also writable directly in circuit text
    READOUT_NOISE,  // Classical bit-flip on a recorded result

    // QEC annotations
    DETECTOR,            // Detector declaration
    OBSERVABLE_INCLUDE,  // Observable accumulator

    // Annotations
    TICK,  // Timing layer marker (no-op)

    // Noncomputational trajectory annotations (require the noncomputational
    // sampling layer; ordinary compilation rejects them)
    LEVEL_TRANSITION,      // Per-site level transition; the tag names a model matrix
    LEAKAGE,               // Per-site source-preserving leakage with an inline probability
    LOSS,                  // Per-site uniform loss with an inline probability
    HERALD_LEAKAGE_EVENT,  // Record-only probe of leak_g or leak_e
    HERALD_LOSS_EVENT,     // Record-only probe of lost status

    // Simulation-only probes
    EXP_VAL,  // Non-destructive expectation value

    // Parse-time rewrites: the parser lowers these immediately; no AST node
    // ever carries these types.
    CH,   // Controlled-Hadamard (rewritten at parse time)
    CCX,  // Toffoli / controlled-controlled-X (rewritten at parse time)
    CCZ,  // Controlled-controlled-Z (rewritten at parse time)

    // Conditional partner annotations; appended to preserve existing gate values.
    LEAKAGE_INTERACTION,
    LOSS_INTERACTION,

    // Pauli-product phase gates applied in the shots where a measurement
    // record is 1: the first target is the record, the rest the product. The
    // parser lowers every other conditioned Clifford gate to these.
    CSPP,
    CSPP_DAG,

    // Computed record bits: parity of earlier records or classical table lookup.
    MPARITY,
    CONTROL_TABLE,
    MCONTROL,

    // Pauli-product general-angle rotation under a measurement record;
    // appended to preserve existing gate values.
    CR_PAULI,

    // Sentinel for unknown/unsupported gates
    UNKNOWN,
};

// Gate arity classification.
enum class GateArity : uint8_t {
    SINGLE,      // Single qubit (H, S, X, T, M, etc.)
    PAIR,        // Two qubits consumed in pairs (CX, CY, CZ)
    TRIPLE,      // Three qubits consumed in triples (3-qubit noise channels and gates)
    MULTI,       // Variable targets (MPP)
    ANNOTATION,  // No qubit targets (TICK)
};

// Centralized gate metadata. One entry per GateType, indexed by enum value.
// Booleans default to false so designated initializers only name true fields.
struct GateTraits {
    GateArity arity;
    // Unitary gate action (Clifford or not); excludes measurements, resets, noise, and annotations.
    bool unitary = false;
    bool clifford = false;
    // Produces a visible record bit, including classical padding and status probes.
    bool measurement = false;
    // Measures a quantum observable; only these measurements accept physical hooks.
    bool physical_measurement = false;
    bool reset = false;
    bool measure_reset = false;
    bool identity_noop = false;
    bool noise = false;
    // Lowered by the parser into other node kinds, so the gate never
    // appears as an AST node.
    bool parser_desugared = false;
    std::string_view name;
};

namespace detail {

constexpr auto S = GateArity::SINGLE;
constexpr auto P = GateArity::PAIR;
constexpr auto T = GateArity::TRIPLE;
constexpr auto ML = GateArity::MULTI;
constexpr auto A = GateArity::ANNOTATION;

// clang-format off
inline constexpr GateTraits kGateTraitsData[] = {
    // Single-qubit Cliffords
    {.arity = S, .unitary = true, .clifford = true, .name = "H"},
    {.arity = S, .unitary = true, .clifford = true, .name = "S"},
    {.arity = S, .unitary = true, .clifford = true, .name = "S_DAG"},
    {.arity = S, .unitary = true, .clifford = true, .name = "X"},
    {.arity = S, .unitary = true, .clifford = true, .name = "Y"},
    {.arity = S, .unitary = true, .clifford = true, .name = "Z"},
    {.arity = S, .unitary = true, .clifford = true, .name = "SQRT_X"},
    {.arity = S, .unitary = true, .clifford = true, .name = "SQRT_X_DAG"},
    {.arity = S, .unitary = true, .clifford = true, .name = "SQRT_Y"},
    {.arity = S, .unitary = true, .clifford = true, .name = "SQRT_Y_DAG"},
    {.arity = S, .unitary = true, .clifford = true, .name = "H_XY"},
    {.arity = S, .unitary = true, .clifford = true, .name = "H_YZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "H_NXY"},
    {.arity = S, .unitary = true, .clifford = true, .name = "H_NXZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "H_NYZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_XYZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_ZYX"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_NXYZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_NZYX"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_XNYZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_XYNZ"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_ZNYX"},
    {.arity = S, .unitary = true, .clifford = true, .name = "C_ZYNX"},
    // Pauli-product Clifford phase gates
    {.arity = ML, .unitary = true, .clifford = true, .name = "SPP"},
    {.arity = ML, .unitary = true, .clifford = true, .name = "SPP_DAG"},
    // Non-Clifford
    {.arity = S, .unitary = true, .name = "T"},
    {.arity = S, .unitary = true, .name = "T_DAG"},
    {.arity = ML, .unitary = true, .name = "TPP"},
    {.arity = ML, .unitary = true, .name = "TPP_DAG"},
    // Parameterized rotations
    {.arity = S, .unitary = true, .name = "R_X"},
    {.arity = S, .unitary = true, .name = "R_Y"},
    {.arity = S, .unitary = true, .name = "R_Z"},
    {.arity = S, .unitary = true, .name = "U3"},
    {.arity = P, .unitary = true, .name = "R_XX"},
    {.arity = P, .unitary = true, .name = "R_YY"},
    {.arity = P, .unitary = true, .name = "R_ZZ"},
    {.arity = ML, .unitary = true, .name = "R_PAULI"},
    // Two-qubit Cliffords
    {.arity = P, .unitary = true, .clifford = true, .name = "CX"},
    {.arity = P, .unitary = true, .clifford = true, .name = "CY"},
    {.arity = P, .unitary = true, .clifford = true, .name = "CZ"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SWAP"},
    {.arity = P, .unitary = true, .clifford = true, .name = "ISWAP"},
    {.arity = P, .unitary = true, .clifford = true, .name = "ISWAP_DAG"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SQRT_XX"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SQRT_XX_DAG"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SQRT_YY"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SQRT_YY_DAG"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SQRT_ZZ"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SQRT_ZZ_DAG"},
    {.arity = P, .unitary = true, .clifford = true, .name = "CXSWAP"},
    {.arity = P, .unitary = true, .clifford = true, .name = "CZSWAP"},
    {.arity = P, .unitary = true, .clifford = true, .name = "SWAPCX"},
    {.arity = P, .unitary = true, .clifford = true, .name = "XCX"},
    {.arity = P, .unitary = true, .clifford = true, .name = "XCY"},
    {.arity = P, .unitary = true, .clifford = true, .name = "XCZ"},
    {.arity = P, .unitary = true, .clifford = true, .name = "YCX"},
    {.arity = P, .unitary = true, .clifford = true, .name = "YCY"},
    {.arity = P, .unitary = true, .clifford = true, .name = "YCZ"},
    // Measurements
    {.arity = S, .measurement = true, .physical_measurement = true, .name = "M"},
    {.arity = S, .measurement = true, .physical_measurement = true, .name = "MX"},
    {.arity = S, .measurement = true, .physical_measurement = true, .name = "MY"},
    {.arity = S, .measurement = true, .physical_measurement = true, .measure_reset = true, .name = "MR"},
    {.arity = S, .measurement = true, .physical_measurement = true, .measure_reset = true, .name = "MRX"},
    {.arity = ML, .measurement = true, .physical_measurement = true, .name = "MPP"},
    {.arity = P, .measurement = true, .physical_measurement = true, .parser_desugared = true, .name = "MXX"},
    {.arity = P, .measurement = true, .physical_measurement = true, .parser_desugared = true, .name = "MYY"},
    {.arity = P, .measurement = true, .physical_measurement = true, .parser_desugared = true, .name = "MZZ"},
    // Resets
    {.arity = S, .reset = true, .name = "R"},
    {.arity = S, .reset = true, .name = "RX"},
    {.arity = S, .reset = true, .name = "RY"},
    {.arity = S, .measurement = true, .physical_measurement = true, .measure_reset = true, .name = "MRY"},
    // Deterministic padding
    {.arity = S, .measurement = true, .name = "MPAD"},
    // Identity no-ops
    {.arity = S, .unitary = true, .identity_noop = true, .name = "I"},
    {.arity = P, .unitary = true, .identity_noop = true, .name = "II"},
    {.arity = S, .identity_noop = true, .name = "I_ERROR"},
    {.arity = P, .identity_noop = true, .name = "II_ERROR"},
    // Noise channels
    {.arity = S, .noise = true, .name = "X_ERROR"},
    {.arity = S, .noise = true, .name = "Y_ERROR"},
    {.arity = S, .noise = true, .name = "Z_ERROR"},
    {.arity = S, .noise = true, .name = "DEPOLARIZE1"},
    {.arity = P, .noise = true, .name = "DEPOLARIZE2"},
    {.arity = T, .noise = true, .name = "DEPOLARIZE3"},
    {.arity = S, .noise = true, .name = "PAULI_CHANNEL_1"},
    {.arity = P, .noise = true, .name = "PAULI_CHANNEL_2"},
    {.arity = T, .noise = true, .name = "PAULI_CHANNEL_3"},
    {.arity = ML, .noise = true, .name = "CORRELATED_ERROR"},
    {.arity = ML, .noise = true, .name = "ELSE_CORRELATED_ERROR"},
    {.arity = S, .noise = true, .name = "READOUT_NOISE"},
    // QEC annotations
    {.arity = A, .name = "DETECTOR"},
    {.arity = A, .name = "OBSERVABLE_INCLUDE"},
    {.arity = A, .name = "TICK"},
    // Noncomputational trajectory annotations
    {.arity = S, .name = "LEVEL_TRANSITION"},
    {.arity = S, .name = "LEAKAGE"},
    {.arity = S, .name = "LOSS"},
    {.arity = S, .measurement = true, .name = "HERALD_LEAKAGE_EVENT"},
    {.arity = S, .measurement = true, .name = "HERALD_LOSS_EVENT"},
    // Simulation-only probes
    {.arity = ML, .name = "EXP_VAL"},
    // Parse-time rewrites: no AST nodes carry these types
    {.arity = P, .unitary = true, .parser_desugared = true, .name = "CH"},
    {.arity = T, .unitary = true, .parser_desugared = true, .name = "CCX"},
    {.arity = T, .unitary = true, .parser_desugared = true, .name = "CCZ"},
    // Conditional partner annotations
    {.arity = P, .name = "LEAKAGE_INTERACTION"},
    {.arity = P, .name = "LOSS_INTERACTION"},
    // Record-conditioned Pauli-product phase gates
    {.arity = ML, .name = "CSPP"},
    {.arity = ML, .name = "CSPP_DAG"},
    // Computed record bits
    {.arity = A, .measurement = true, .name = "MPARITY"},
    {.arity = A, .name = "CONTROL_TABLE"},
    {.arity = A, .measurement = true, .name = "MCONTROL"},
    // Record-conditioned Pauli-product rotation gate
    {.arity = ML, .name = "CR_PAULI"},
    // Sentinel
    {.arity = S, .name = "UNKNOWN"},
};
// clang-format on

static_assert(sizeof(kGateTraitsData) / sizeof(kGateTraitsData[0]) ==
                  static_cast<size_t>(GateType::UNKNOWN) + 1,
              "kGateTraitsData must have one entry per GateType");

constexpr bool clifford_implies_unitary() {
    for (const GateTraits& t : kGateTraitsData) {
        if (t.clifford && !t.unitary) {
            return false;
        }
    }
    return true;
}
constexpr bool unitary_excludes_channels() {
    for (const GateTraits& t : kGateTraitsData) {
        if (t.unitary && (t.measurement || t.reset || t.measure_reset || t.noise)) {
            return false;
        }
    }
    return true;
}
constexpr bool physical_measurements_produce_records() {
    for (const GateTraits& t : kGateTraitsData) {
        if ((t.physical_measurement && !t.measurement) ||
            (t.measure_reset && !t.physical_measurement)) {
            return false;
        }
    }
    return true;
}
static_assert(physical_measurements_produce_records(),
              "physical measurements produce records and include measure-reset gates");
static_assert(clifford_implies_unitary(), "every Clifford gate is a unitary");
static_assert(unitary_excludes_channels(),
              "a unitary gate is not a measurement, reset, or noise channel");

}  // namespace detail

// Lookup gate traits by enum value. O(1) array index.
inline constexpr const GateTraits& gate_traits(GateType g) {
    return detail::kGateTraitsData[static_cast<size_t>(g)];
}

inline constexpr GateArity gate_arity(GateType g) {
    return gate_traits(g).arity;
}
inline constexpr bool is_clifford(GateType g) {
    return gate_traits(g).clifford;
}
inline constexpr bool is_unitary(GateType g) {
    return gate_traits(g).unitary;
}
inline constexpr bool is_measurement(GateType g) {
    return gate_traits(g).measurement;
}
inline constexpr bool is_physical_measurement(GateType g) {
    return gate_traits(g).physical_measurement;
}
inline constexpr bool is_reset(GateType g) {
    return gate_traits(g).reset;
}
inline constexpr bool is_measure_reset(GateType g) {
    return gate_traits(g).measure_reset;
}
inline constexpr bool is_identity_noop(GateType g) {
    return gate_traits(g).identity_noop;
}
inline constexpr bool is_parser_desugared(GateType g) {
    return gate_traits(g).parser_desugared;
}
inline constexpr bool is_noise_gate(GateType g) {
    return gate_traits(g).noise;
}
inline constexpr bool is_exp_val(GateType g) {
    return g == GateType::EXP_VAL;
}
inline constexpr bool is_conditioned_phase_gate(GateType g) {
    return g == GateType::CSPP || g == GateType::CSPP_DAG || g == GateType::CR_PAULI;
}
inline constexpr bool is_inline_noncomputational_annotation(GateType g) {
    return g == GateType::LEAKAGE || g == GateType::LOSS;
}
inline constexpr bool is_noncomputational_herald(GateType g) {
    return g == GateType::HERALD_LEAKAGE_EVENT || g == GateType::HERALD_LOSS_EVENT;
}
inline constexpr bool is_noncomputational_interaction(GateType g) {
    return g == GateType::LEAKAGE_INTERACTION || g == GateType::LOSS_INTERACTION;
}
inline constexpr bool is_noncomputational_annotation(GateType g) {
    return g == GateType::LEVEL_TRANSITION || is_inline_noncomputational_annotation(g) ||
           is_noncomputational_herald(g) || is_noncomputational_interaction(g);
}
inline constexpr std::string_view gate_name(GateType g) {
    return gate_traits(g).name;
}

// Parse gate name string to GateType.
// Returns GateType::UNKNOWN for unrecognized names.
GateType parse_gate_name(std::string_view name);

}  // namespace clifft
