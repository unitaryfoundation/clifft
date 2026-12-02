#include "clifft/tableau/quarter_turns.h"

#include "clifft/tableau/tableau.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace clifft {

namespace {

constexpr uint32_t kMaxQubits = 2;

// An unsigned Pauli on two qubits: X factors in bits 0-1, Z factors in bits 2-3.
using Axis = uint8_t;

bool anticommute(Axis a, Axis b) {
    return (std::popcount(static_cast<unsigned>(((a & 3) & (b >> 2)) ^ ((a >> 2) & (b & 3)))) &
            1) != 0;
}

// How a Clifford permutes unsigned Paulis: the images of X0, X1, Z0, and Z1 as
// four Axis nibbles, lowest first.
using Action = uint16_t;
constexpr Action kIdentityAction = 0x8421;
constexpr size_t kNumActions = size_t{1} << 16;

// Follows an action by a quarter turn about `axis`, which multiplies each
// image that anticommutes with the axis by it.
Action then_turn(Action action, Axis axis) {
    Action result = 0;
    for (uint32_t generator = 0; generator < 4; ++generator) {
        Axis image = (action >> (4 * generator)) & 15;
        if (anticommute(image, axis)) {
            image ^= axis;
        }
        result = static_cast<Action>(result | (image << (4 * generator)));
    }
    return result;
}

// For every action reachable by quarter turns about the given axes, the last
// axis of a shortest word of turns that produces it; zero elsewhere and for
// the identity. Breadth-first search finds the words in order of length. The
// two-qubit Clifford group has 720 actions, so the search is small.
std::vector<Axis> shortest_words(std::span<const Axis> axes) {
    std::vector<Axis> last_axis(kNumActions, 0);
    std::vector<Action> frontier{kIdentityAction};
    while (!frontier.empty()) {
        std::vector<Action> next;
        for (Action action : frontier) {
            for (Axis axis : axes) {
                const Action reached = then_turn(action, axis);
                if (reached != kIdentityAction && last_axis[reached] == 0) {
                    last_axis[reached] = axis;
                    next.push_back(reached);
                }
            }
        }
        frontier = std::move(next);
    }
    return last_axis;
}

PauliString pauli_string(Axis axis, uint32_t num_qubits) {
    PauliString pauli(num_qubits);
    for (uint32_t q = 0; q < num_qubits; ++q) {
        pauli.set_pauli(q, ((axis >> q) & 1) != 0, ((axis >> (2 + q)) & 1) != 0);
    }
    pauli.set_sign(false);
    return pauli;
}

Axis axis_of(PauliStringView pauli) {
    Axis axis = 0;
    for (uint32_t q = 0; q < pauli.num_qubits(); ++q) {
        axis = static_cast<Axis>(axis | (pauli.x().bit_get(q) ? 1 << q : 0) |
                                 (pauli.z().bit_get(q) ? 1 << (2 + q) : 0));
    }
    return axis;
}

QuarterTurnDecomposition decompose(const Tableau& gate, const std::vector<Axis>& last_axis) {
    const uint32_t n = gate.num_qubits();
    Action action = kIdentityAction;
    for (uint32_t q = 0; q < n; ++q) {
        action = static_cast<Action>(action & ~(0xF << (4 * q)) & ~(0xF << (4 * (2 + q))));
        action = static_cast<Action>(action | (axis_of(gate.x_output(q)) << (4 * q)) |
                                     (axis_of(gate.z_output(q)) << (4 * (2 + q))));
    }

    // A quarter turn is an involution on unsigned Paulis, so undoing the last
    // axis of a shortest word leaves a shortest word for the rest.
    std::vector<Axis> axes;
    for (Action rest = action; rest != kIdentityAction; rest = then_turn(rest, axes.back())) {
        assert(last_axis[rest] != 0 && "quarter turns generate every Clifford action");
        axes.push_back(last_axis[rest]);
    }
    std::ranges::reverse(axes);

    // The turns reproduce the gate up to a Pauli, which depends on their
    // directions. Take the first choice of directions that needs none, or
    // else every turn forward.
    std::optional<QuarterTurnDecomposition> best;
    for (uint32_t daggers = 0; daggers < (uint32_t{1} << axes.size()); ++daggers) {
        QuarterTurnDecomposition candidate;
        Tableau turns(n);
        for (size_t i = 0; i < axes.size(); ++i) {
            const bool dagger = ((daggers >> i) & 1) != 0;
            turns =
                turns.then(Tableau::from_pauli_rotation(pauli_string(axes[i], n).view(), dagger));
            candidate.turns.push_back(
                {{static_cast<uint8_t>(axes[i] & 3), static_cast<uint8_t>(axes[i] >> 2)}, dagger});
        }
        // What remains flips the sign of X_q where it has a Z factor on q, and
        // of Z_q where it has an X factor.
        const Tableau remainder = turns.inverse().then(gate);
        for (uint32_t q = 0; q < n; ++q) {
            assert(axis_of(remainder.x_output(q)) == (1 << q) &&
                   axis_of(remainder.z_output(q)) == (1 << (2 + q)));
            candidate.pauli.z =
                static_cast<uint8_t>(candidate.pauli.z | (remainder.x_output(q).sign() << q));
            candidate.pauli.x =
                static_cast<uint8_t>(candidate.pauli.x | (remainder.z_output(q).sign() << q));
        }
        const bool exact = candidate.pauli.is_identity();
        if (!best || exact) {
            best = std::move(candidate);
        }
        if (exact) {
            break;
        }
    }
    return std::move(*best);
}

// One decomposition per gate type; empty for a gate without a one- or
// two-qubit tableau.
std::vector<std::optional<QuarterTurnDecomposition>> decompose_all() {
    constexpr std::array<Axis, 3> kOneQubitAxes{0b0001, 0b0100, 0b0101};
    std::array<Axis, 15> two_qubit_axes{};
    for (Axis axis = 1; axis < 16; ++axis) {
        two_qubit_axes[axis - 1] = axis;
    }
    const std::array<std::vector<Axis>, kMaxQubits> last_axis{shortest_words(kOneQubitAxes),
                                                              shortest_words(two_qubit_axes)};

    std::vector<std::optional<QuarterTurnDecomposition>> table(
        static_cast<size_t>(GateType::UNKNOWN));
    for (size_t i = 0; i < table.size(); ++i) {
        const auto gate = static_cast<GateType>(i);
        if (!is_clifford(gate) || gate_arity(gate) == GateArity::MULTI) {
            continue;
        }
        const Tableau& tableau = Tableau::from_named_gate(gate);
        assert(tableau.num_qubits() >= 1 && tableau.num_qubits() <= kMaxQubits);
        table[i] = decompose(tableau, last_axis[tableau.num_qubits() - 1]);
    }
    return table;
}

}  // namespace

const QuarterTurnDecomposition& quarter_turn_decomposition(GateType gate) {
    static const std::vector<std::optional<QuarterTurnDecomposition>> table = decompose_all();
    const auto index = static_cast<size_t>(gate);
    if (index >= table.size() || !table[index].has_value()) {
        throw std::invalid_argument("Gate has no quarter-turn decomposition: " +
                                    std::string(gate_name(gate)));
    }
    return *table[index];
}

}  // namespace clifft
