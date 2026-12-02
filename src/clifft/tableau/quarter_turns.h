#pragma once

// Decomposition of a named Clifford gate into Pauli-product quarter turns.
//
// A quarter turn about a Hermitian Pauli P is the Clifford exp(-i pi/4 P),
// which the circuit language writes SPP P; its inverse is SPP_DAG P. Up to
// global phase, every Clifford gate is a product of quarter turns followed by
// a Pauli, for example
//
//   S  = SPP Z                                 H = SPP Y, then X
//   CZ = SPP_DAG Z0, then SPP_DAG Z1, then SPP Z0*Z1
//
// A gate applied under a classical condition cannot be absorbed into a
// tableau, but its quarter turns and Pauli can each be applied under that
// condition. The decomposition is derived from Tableau::from_named_gate, so it
// covers every gate that has a tableau there.

#include "clifft/circuit/gate_data.h"

#include <cstdint>
#include <vector>

namespace clifft {

// A Pauli on the targets of a gate: bit i of x and of z describes target i.
struct LocalPauli {
    uint8_t x = 0;
    uint8_t z = 0;

    [[nodiscard]] bool is_identity() const { return x == 0 && z == 0; }
    friend bool operator==(const LocalPauli&, const LocalPauli&) = default;
};

struct QuarterTurn {
    LocalPauli axis;
    // True for exp(+i pi/4 P).
    bool dagger = false;

    friend bool operator==(const QuarterTurn&, const QuarterTurn&) = default;
};

struct QuarterTurnDecomposition {
    // In application order.
    std::vector<QuarterTurn> turns;
    // Applied after the turns.
    LocalPauli pauli;
};

// The decomposition of a one- or two-qubit Clifford gate with the fewest
// quarter turns. Among those, one that needs no Pauli is preferred. Throws
// std::invalid_argument for a gate without a fixed tableau of that size.
[[nodiscard]] const QuarterTurnDecomposition& quarter_turn_decomposition(GateType gate);

}  // namespace clifft
