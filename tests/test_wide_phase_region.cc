#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/pauli_axis.h"
#include "clifft/optimizer/phase_region.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <variant>
#include <vector>

using namespace clifft;

namespace {

using Mask = BitMask<128>;
constexpr uint32_t width = 65;

Mask bit(uint32_t q) {
    Mask mask;
    mask.bit_set(q, true);
    return mask;
}

struct PhaseTerm {
    Mask parity;
    uint8_t coefficient;
    bool negative;
};

unsigned evaluate(const std::vector<PhaseTerm>& terms, Mask assignment) {
    unsigned value = 0;
    for (const auto& term : terms) {
        const bool eigenbit = ((term.parity & assignment).popcount() & 1) != 0;
        value += term.coefficient * (eigenbit != term.negative);
    }
    return value & 7;
}

// For graph generators K_q = X_q * product Z_neighbors, K(m) has X mask m,
// Z mask A*m, and XZ phase (-1) to the number of selected internal edges.
// This scalar formula avoids the optimizer's Pauli products and basis algebra.
PauliString graph_product(const std::vector<Mask>& neighbors, Mask selected) {
    PauliString result(width);
    unsigned edges = 0;
    for (uint32_t q = 0; q < width; ++q) {
        if (!selected.bit_get(q)) {
            continue;
        }
        result.mut_x().bit_set(q, true);
        for (uint32_t r = 0; r < width; ++r) {
            if (neighbors[q].bit_get(r)) {
                result.mut_z().bit_set(r, !result.z().bit_get(r));
                edges += r < q && selected.bit_get(r);
            }
        }
    }
    result.set_phase(static_cast<uint8_t>((2 * edges) & 3));
    return result;
}

std::vector<PhaseTerm> decode(const phase_detail::WideRewrite& rewrite,
                              const std::vector<Mask>& neighbors) {
    std::vector<PhaseTerm> terms;
    for (const auto& [axis, coefficient] : rewrite.phases) {
        Mask parity;
        for (uint32_t q = 0; q < width; ++q) {
            parity.bit_set(q, axis.x().bit_get(q));
        }
        const auto expected = graph_product(neighbors, parity);
        for (uint32_t q = 0; q < width; ++q) {
            REQUIRE(axis.z().bit_get(q) == expected.z().bit_get(q));
        }
        const unsigned phase = (unsigned(axis.phase()) + 4 - expected.phase()) & 3;
        REQUIRE((phase & 1) == 0);
        terms.push_back({parity, coefficient, phase == 2});
    }
    return terms;
}

// A T rotation about a signed product of Z on the listed qubits, or T_DAG.
struct ZRotation {
    std::vector<uint32_t> qubits;
    bool dagger = false;
    bool negative = false;
};

std::vector<phase_detail::AxisRotation> axis_rotations(const std::vector<ZRotation>& rotations,
                                                       uint32_t num_qubits) {
    std::vector<phase_detail::AxisRotation> result;
    for (const ZRotation& rotation : rotations) {
        PauliString axis(num_qubits);
        for (uint32_t q : rotation.qubits) {
            axis.set_pauli(q, false, true);
        }
        axis.set_sign(rotation.negative);
        result.push_back({std::move(axis), rotation.dagger});
    }
    return result;
}

// Eighths of a turn that diagonal rotations give a computational basis state.
unsigned eigenphase(const std::vector<ZRotation>& rotations, const std::vector<bool>& state) {
    unsigned value = 0;
    for (const ZRotation& rotation : rotations) {
        bool parity = rotation.negative;
        for (uint32_t q : rotation.qubits) {
            parity ^= state[q];
        }
        value += parity ? (rotation.dagger ? 7 : 1) : 0;
    }
    return value & 7;
}

unsigned eigenphase(const phase_detail::WideRewrite& rewrite, const std::vector<bool>& state) {
    unsigned value = 0;
    for (const auto& [axis, coefficient] : rewrite.phases) {
        bool parity = axis.sign();
        for (uint32_t q = 0; q < state.size(); ++q) {
            parity ^= axis.z().bit_get(q) && state[q];
        }
        value += parity ? coefficient : 0;
    }
    return value & 7;
}

}  // namespace

TEST_CASE("Rotation regions with more axes than two mask words keep their eigenphases",
          "[optimizer]") {
    // One T per qubit makes every Z an independent axis. Doubly controlled
    // phases on random triples add a cubic part, and repeated or inverted
    // rotations give the reduction something to cancel.
    constexpr uint32_t kQubits = 200;
    std::mt19937_64 rng(780);
    std::vector<ZRotation> rotations;
    for (uint32_t q = 0; q < kQubits; ++q) {
        rotations.push_back({{q}, false, q % 5 == 0});
    }
    for (unsigned gadget = 0; gadget < 60; ++gadget) {
        const uint32_t a = rng() % kQubits;
        const uint32_t b = (a + 1 + rng() % (kQubits - 1)) % kQubits;
        uint32_t c = rng() % kQubits;
        while (c == a || c == b) {
            c = rng() % kQubits;
        }
        const bool inverse = gadget % 4 == 3;
        for (const std::vector<uint32_t>& qubits :
             std::vector<std::vector<uint32_t>>{{a}, {b}, {c}, {a, b}, {a, c}, {b, c}, {a, b, c}}) {
            rotations.push_back({qubits, (qubits.size() == 2) != inverse, rng() % 3 == 0});
        }
    }
    for (uint32_t q = 0; q < kQubits; q += 2) {
        rotations.push_back({{q}, q % 4 == 0, false});
    }

    const auto axes = axis_rotations(rotations, kQubits);
    const KnownStabilizers fixed;
    phase_detail::WideBudget narrow_budget;
    const auto narrow = phase_detail::reduce_rotations(kQubits, axes, fixed, 128, narrow_budget);
    REQUIRE(std::get<phase_detail::ReductionLimit>(narrow) == phase_detail::ReductionLimit::Axes);

    phase_detail::WideBudget budget;
    const auto reduced =
        phase_detail::reduce_rotations(kQubits, axes, fixed, phase_detail::kMaxParityAxes, budget);
    const auto& rewrite = std::get<phase_detail::WideRewrite>(reduced);
    REQUIRE(rewrite.end == rotations.size());
    REQUIRE(rewrite.t_count < rotations.size());
    for (const auto& [axis, coefficient] : rewrite.phases) {
        REQUIRE(axis.x().is_zero());
        REQUIRE(axis.is_hermitian());
    }

    std::vector<bool> state(kQubits, false);
    const unsigned global_phase =
        (eigenphase(rotations, state) + 8 - eigenphase(rewrite, state)) & 7;
    for (unsigned sample = 0; sample < 200; ++sample) {
        for (uint32_t q = 0; q < kQubits; ++q) {
            state[q] = (rng() & 1) != 0;
        }
        CAPTURE(sample);
        REQUIRE(((eigenphase(rotations, state) + 8 - eigenphase(rewrite, state)) & 7) ==
                global_phase);
    }
}

TEST_CASE("Rotation regions name the limit that stops their reduction", "[optimizer]") {
    using phase_detail::ReductionLimit;
    using phase_detail::WideRewrite;
    const KnownStabilizers fixed;
    const auto single_t = [](uint32_t count) {
        std::vector<ZRotation> rotations;
        for (uint32_t q = 0; q < count; ++q) {
            rotations.push_back({{q}});
        }
        return rotations;
    };

    SECTION("independent axes") {
        constexpr uint32_t kQubits = 129;
        const auto axes = axis_rotations(single_t(kQubits), kQubits);
        phase_detail::WideBudget budget;
        const auto at_limit =
            phase_detail::reduce_rotations(kQubits, std::span(axes).first(128), fixed, 128, budget);
        REQUIRE(std::get<WideRewrite>(at_limit).end == 128);
        const auto over = phase_detail::reduce_rotations(kQubits, axes, fixed, 128, budget);
        REQUIRE(std::get<ReductionLimit>(over) == ReductionLimit::Axes);
        const auto wider = phase_detail::reduce_rotations(kQubits, axes, fixed, 129, budget);
        REQUIRE(std::get<WideRewrite>(wider).end == kQubits);
        REQUIRE(std::get<WideRewrite>(wider).t_count == kQubits);
    }

    SECTION("distinct parities") {
        constexpr uint32_t kQubits = 12;
        const auto axes = axis_rotations(single_t(kQubits), kQubits);
        phase_detail::WideBudget budget;
        budget.max_terms = kQubits - 1;
        const auto reduced = phase_detail::reduce_rotations(kQubits, axes, fixed, 128, budget);
        REQUIRE(std::get<ReductionLimit>(reduced) == ReductionLimit::Terms);
    }

    SECTION("axis pairs of one parity") {
        // A rotation about the product of every axis couples each pair of
        // them. The term limit bounds that table only with the widest masks:
        // 130 axes give 8,385 pairs beside 131 parities, while the 190 pairs
        // of 20 axes fit two-word masks and do not count.
        const auto with_product = [&](uint32_t qubits) {
            auto rotations = single_t(qubits);
            std::vector<uint32_t> all(qubits);
            std::iota(all.begin(), all.end(), 0u);
            rotations.push_back({all});
            return axis_rotations(rotations, qubits);
        };
        phase_detail::WideBudget tight;
        tight.max_terms = 1000;
        const auto stopped = phase_detail::reduce_rotations(130, with_product(130), fixed,
                                                            phase_detail::kMaxParityAxes, tight);
        REQUIRE(std::get<ReductionLimit>(stopped) == ReductionLimit::Terms);
        phase_detail::WideBudget loose;
        const auto reduced = phase_detail::reduce_rotations(130, with_product(130), fixed,
                                                            phase_detail::kMaxParityAxes, loose);
        REQUIRE(std::get<WideRewrite>(reduced).end == 131);

        phase_detail::WideBudget narrow;
        narrow.max_terms = 100;
        const auto two_words =
            phase_detail::reduce_rotations(20, with_product(20), fixed, 128, narrow);
        REQUIRE(std::get<WideRewrite>(two_words).end == 21);
    }

    SECTION("synthesis work") {
        // The allowance bounds the synthesis and not the pass that reads the
        // region, which here costs many times more than the allowance.
        constexpr uint32_t kQubits = 200;
        const auto axes = axis_rotations(single_t(kQubits), kQubits);
        phase_detail::WideBudget budget;
        budget.max_updates = 20000;
        const auto reduced = phase_detail::reduce_rotations(kQubits, axes, fixed,
                                                            phase_detail::kMaxParityAxes, budget);
        REQUIRE(std::get<WideRewrite>(reduced).end == kQubits);

        phase_detail::WideBudget exhausted;
        exhausted.max_updates = 1;
        const auto stopped = phase_detail::reduce_rotations(
            kQubits, axes, fixed, phase_detail::kMaxParityAxes, exhausted);
        REQUIRE(std::get<ReductionLimit>(stopped) == ReductionLimit::Search);
    }
}

TEST_CASE("Output aligned wide phase rewrites preserve signed eigenphases", "[optimizer]") {
    std::mt19937_64 rng(5522026);
    std::vector<Mask> neighbors(width);
    std::string clifford;
    for (unsigned edge = 0; edge < 100; ++edge) {
        const uint32_t a = rng() % width;
        const uint32_t b = rng() % width;
        if (a != b) {
            neighbors[a] ^= bit(b);
            neighbors[b] ^= bit(a);
            clifford += "CZ " + std::to_string(a) + " " + std::to_string(b) + "\n";
        }
    }
    for (uint32_t q = 0; q < width; ++q) {
        clifford += "H " + std::to_string(q) + "\n";
    }
    HirModule hir(width);
    hir.final_tableau = trace(parse(clifford)).final_tableau;
    std::vector<PhaseTerm> original;
    const auto emit = [&](Mask parity, bool dagger) {
        auto axis = graph_product(neighbors, parity);
        const bool negative = original.size() % 3 == 0;
        if (negative) {
            axis.negate();
        }
        // Paired sign and dagger flips preserve the intended nonconstant phase.
        dagger ^= negative;
        original.push_back({parity, uint8_t(dagger ? 7 : 1), negative});
        hir.append_tgate(dagger, PauliMask(axis.x(), axis.z(), axis.sign()));
    };

    // Identity rotations establish a full collection basis whose coordinates
    // obscure the small non-Clifford core.
    std::vector<Mask> basis;
    for (uint32_t q = 0; q < width; ++q) {
        basis.push_back(bit(q));
    }
    for (unsigned step = 0; step < 150; ++step) {
        const auto a = rng() % width;
        const auto b = rng() % width;
        if (a != b) {
            basis[a] ^= basis[b];
        }
    }
    for (auto parity : basis) {
        for (unsigned repeat = 0; repeat < 8; ++repeat) {
            emit(parity, false);
        }
    }

    const std::array<uint32_t, 9> core{0, 1, 2, 31, 32, 33, 62, 63, 64};
    for (uint32_t q = 0; q < width; ++q) {
        if (std::ranges::find(core, q) != core.end()) {
            continue;
        }
        std::array<Mask, 4> quartet{};
        for (unsigned j = 0; j < 3; ++j) {
            const auto selected = 1 + rng() % 511;
            for (unsigned k = 0; k < core.size(); ++k) {
                if (selected & (1U << k)) {
                    quartet[j] |= bit(core[k]);
                }
            }
        }
        quartet[3] = bit(q);
        // All fifteen parities on four bits sum to zero modulo eight. Their
        // projected odd columns obstruct synthesis in the collection basis;
        // the output basis makes the spectator direction disappear.
        for (unsigned subset = 1; subset < 16; ++subset) {
            Mask parity;
            for (unsigned j = 0; j < quartet.size(); ++j) {
                if (subset & (1U << j)) {
                    parity ^= quartet[j];
                }
            }
            if (!parity.is_zero()) {
                emit(parity, false);
            }
        }
    }
    for (unsigned a = 0; a < 3; ++a) {
        for (unsigned b = 0; b < 3; ++b) {
            if (a == b) {
                continue;
            }
            const auto x = bit(core[a]);
            const auto y = bit(core[3 + b]);
            const auto z = bit(core[6 + 3 - a - b]);
            // x+y+z-(x XOR y)-(x XOR z)-(y XOR z)+(x XOR y XOR z) = 4*x*y*z.
            for (auto parity : {x, y, z, x ^ y ^ z}) {
                emit(parity, false);
            }
            for (auto parity : {x ^ y, x ^ z, y ^ z}) {
                emit(parity, true);
            }
        }
    }

    const KnownStabilizers fixed(width);
    const optimizer_detail::CliffordAbsorption frame;
    auto without_output = hir;
    without_output.final_tableau.reset();
    phase_detail::WideBudget ordinary_budget, aligned_budget;
    const auto ordinary =
        phase_detail::try_wide_region(without_output, 0, fixed, frame, 128, ordinary_budget);
    const auto aligned = phase_detail::try_wide_region(hir, 0, fixed, frame, 128, aligned_budget);
    REQUIRE(ordinary);
    REQUIRE(aligned);
    REQUIRE_FALSE(ordinary_budget.work_exhausted);
    REQUIRE_FALSE(aligned_budget.work_exhausted);
    REQUIRE(aligned->end == hir.ops.size());
    REQUIRE(aligned->t_count < ordinary->t_count);

    // Allow the collected-basis rewrite to finish, then exhaust the allowance
    // during output alignment. Its signed phases and covered rotations survive.
    phase_detail::WideBudget limited;
    limited.max_updates = ordinary_budget.updates;
    const auto incumbent = phase_detail::try_wide_region(hir, 0, fixed, frame, 128, limited);
    REQUIRE(limited.work_exhausted);
    REQUIRE(incumbent);
    REQUIRE(incumbent->rotations == ordinary->rotations);
    REQUIRE(incumbent->phases == ordinary->phases);

    const auto rewritten = decode(*aligned, neighbors);
    const unsigned global_phase = (evaluate(original, {}) + 8 - evaluate(rewritten, {})) & 7;
    for (unsigned assignment = 0; assignment < 512; ++assignment) {
        for (unsigned sample = 0; sample < 2; ++sample) {
            Mask x;
            x.w[0] = rng();
            x.w[1] = rng() & 1;
            for (unsigned q = 0; q < core.size(); ++q) {
                x.bit_set(core[q], (assignment >> q) & 1);
            }
            CAPTURE(assignment, sample);
            REQUIRE((evaluate(original, x) + 8 - evaluate(rewritten, x)) % 8 == global_phase);
        }
    }
}
