#pragma once

// Front-End: Trace Generation
//
// The Front-End consumes a parsed Circuit and produces a HirModule.
// It drives a native inverse tableau to absorb Clifford gates, and emits
// HeisenbergOps for non-Clifford gates (T, T_DAG) and measurements.
//
// Key algorithm:
// 1. Initialize the inverse tableau to identity
// 2. For each gate in the circuit:
//    - Clifford gates: apply to simulator (absorbed into tableau)
//    - T/TPP gates: emit T_GATE ops with rewound Pauli masks
//    - SPP and non-Clifford rotations: emit PHASE_ROTATION ops for the optimizer
//    - Canonicalized single-qubit Clifford rotations: absorb into the tableau
//    - Measurement: extract rewound observable, emit MEASURE
//    - Classical feedback: extract rewound Pauli, emit CONDITIONAL_PAULI,
//      CONDITIONAL_CLIFFORD, or CONDITIONAL_ROTATION
//    - MPARITY: emit RECORD_PARITY
//    - CONTROL_TABLE / MCONTROL: record table definition, emit RECORD_TABLE
// 3. Return HirModule with all emitted operations

#include "clifft/circuit/circuit.h"
#include "clifft/frontend/hir.h"

#include <cstddef>
#include <map>
#include <optional>
#include <string>

namespace clifft {

// Opt-in transition-instrument options for trace(). `transitions` maps a
// LEVEL_TRANSITION tag to its spec; LEAKAGE and LOSS need no entry (their
// probabilities are inline and their destinations are entirely in the trap
// remainder).
struct InstrumentTraceOptions {
    // The front-end remains model-free: the noncomputational layer compresses
    // each five-level matrix into InstrumentProbabilities before tracing.
    std::map<std::string, InstrumentProbabilities, std::less<>> transitions;

    // damping="neglect": dormant-random sites skip the expansion and the
    // no-fire back-action. trace() copies this module-wide setting once to
    // HirModule::neglect_instrument_damping.
    bool neglect_instrument_damping = false;

    // When set, trace() reports the hidden measurement slot it assigns to
    // the reset at this node index (in the circuit being traced) through
    // HirModule::forced_traceout_slot. The named node must be a single-target
    // pure reset (R/RX/RY), which trace() validates before processing the
    // circuit. nullopt means no slot is requested.
    std::optional<size_t> forced_traceout_node;
};

// Trace a circuit through the Front-End, producing a HirModule.
//
// This is the main entry point for the Front-End. It:
// - Absorbs Clifford gates into the tableau
// - Emits T_GATE ops for T/T_DAG, TPP/TPP_DAG, and equivalent Pauli rotations
// - Emits PHASE_ROTATION ops for other continuous rotations
// - Absorbs R_X/R_Y/R_Z components within 1e-12 half-turns of a Clifford angle
// - Emits HeisenbergOps for measurements
// - Emits HeisenbergOps for classical feedback (CX/CY/CZ, CSPP/CSPP_DAG, and
//   CR_PAULI with a rec control) and for computed record bits (MPARITY, MCONTROL)
// - With `instruments` supplied, materializes LEVEL_TRANSITION, LEAKAGE, and
//   LOSS annotations into INSTRUMENT ops (one per target, at their circuit
//   positions, mask = the rewound source projector Z_q); without it,
//   these annotations reject with a pointer to clifft.noncomp.sample.
// - Status probes and conditional partner interactions always reject here:
//   the noncomputational rewriter must resolve their status-dependent behavior
//   before tracing.
//
// Throws std::runtime_error if the circuit exceeds the conservative
// 65536-qubit safety ceiling, which bounds the dense tableau. Pauli masks
// are stored sparsely and grow with the traced operations.
// Throws std::overflow_error when circuit-node indices exceed the HIR's
// source-node range.
[[nodiscard]] HirModule trace(const Circuit& circuit,
                              const InstrumentTraceOptions* instruments = nullptr);

}  // namespace clifft
