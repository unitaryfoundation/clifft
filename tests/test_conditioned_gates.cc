// Conditioned Clifford gates and computed record bits: a gate named C plus a
// Clifford gate name applies that gate in the shots where a measurement record
// is 1, and MPARITY appends the parity of earlier records as a new record.
// The parser lowers a conditioned gate to quarter turns under the record, the
// planner turns each into conditional Clifford actions on a runtime frame, and
// each case below compares the complete joint distribution against an
// independent dense calculation.

#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/active_width_analysis.h"
#include "clifft/optimizer/commutation.h"
#include "clifft/optimizer/known_stabilizers.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/optimizer/peephole.h"
#include "clifft/optimizer/rotation_simplification_pass.h"
#include "clifft/optimizer/schedule_dependence.h"
#include "clifft/sampling/batch/executor.h"
#include "clifft/sampling/early_postselection.h"
#include "clifft/sampling/executable_plan.h"
#include "clifft/sampling/executor.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sampler.h"
#include "clifft/sampling/sharing_executor.h"
#include "clifft/util/hir_introspection.h"
#include "clifft/util/xoshiro.h"

#include "dense_circuit_oracle.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace clifft::test {
namespace {

using sampling::ApplyConditionalClifford;
using sampling::PlannedAction;
using sampling::SamplingPlan;

// Every Clifford gate the registry gives fixed targets, with its arity.
std::vector<std::pair<GateType, uint32_t>> fixed_target_cliffords() {
    std::vector<std::pair<GateType, uint32_t>> gates;
    for (size_t i = 0; i < static_cast<size_t>(GateType::UNKNOWN); ++i) {
        const auto gate = static_cast<GateType>(i);
        if (is_clifford(gate) && gate_arity(gate) != GateArity::MULTI) {
            gates.emplace_back(gate, gate_arity(gate) == GateArity::SINGLE ? 1 : 2);
        }
    }
    return gates;
}

SamplingPlan frame_plan(const Circuit& circuit) {
    return sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
}

template <typename Action>
size_t count_actions(const SamplingPlan& plan) {
    return static_cast<size_t>(
        std::ranges::count_if(plan.actions, [](const PlannedAction& planned) {
            return std::holds_alternative<Action>(planned.action);
        }));
}

std::string node_text(const AstNode& node) {
    std::string text{gate_name(node.gate)};
    for (const Target& target : node.targets) {
        text += ' ';
        if (target.is_inverted()) {
            text += '!';
        }
        if (target.is_rec()) {
            text += "rec[" + std::to_string(target.value()) + "]";
        } else {
            if (target.has_pauli()) {
                text += target.pauli_char();
            }
            text += std::to_string(target.value());
        }
    }
    return text;
}

// The nodes a source produces after its first line, one per string.
std::vector<std::string> lowered(const std::string& source) {
    const Circuit circuit = clifft::parse(source);
    std::vector<std::string> nodes;
    for (const AstNode& node : circuit.nodes) {
        if (node.source_line > 1) {
            nodes.push_back(node_text(node));
        }
    }
    return nodes;
}

using Nodes = std::vector<std::string>;

TEST_CASE("Parser lowers a conditioned Clifford gate to phase gates under its record",
          "[conditioned][parser]") {
    REQUIRE(lowered("M 5 6\nCS rec[-1] 0") == Nodes{"CSPP rec[1] Z0"});
    REQUIRE(lowered("M 5 6\nCS_DAG rec[-2] 0") == Nodes{"CSPP_DAG rec[0] Z0"});
    REQUIRE(lowered("M 5 6\nCSQRT_Z rec[-1] 3") == Nodes{"CSPP rec[1] Z3"});
    REQUIRE(lowered("M 5 6\nCSQRT_X_DAG rec[-1] 3") == Nodes{"CSPP_DAG rec[1] X3"});
    REQUIRE(lowered("M 5 6\nCSQRT_ZZ rec[-1] 3 4") == Nodes{"CSPP rec[1] Z3 Z4"});
    REQUIRE(lowered("M 5 6\nCS rec[-1] 0 rec[-2] 1 rec[-1] 2") ==
            Nodes{"CSPP rec[1] Z0", "CSPP rec[0] Z1", "CSPP rec[1] Z2"});

    SECTION("a Pauli stays ordinary feedback") {
        REQUIRE(lowered("M 5\nCX rec[-1] 0") == Nodes{"CX rec[0] 0"});
        REQUIRE(lowered("M 5\nCY rec[-1] 0") == Nodes{"CY rec[0] 0"});
        REQUIRE(lowered("M 5\nCZ rec[-1] 0") == Nodes{"CZ rec[0] 0"});
        REQUIRE(lowered("M 5\nCZ 0 rec[-1]") == Nodes{"CZ rec[0] 0"});
        REQUIRE(lowered("M 5 6\nCZ rec[-1] rec[-2]").empty());
        REQUIRE(lowered("M 5\nCX rec[-1] 0 1 2") == Nodes{"CX rec[0] 0", "CX 1 2"});
    }
    SECTION("a gate with turns and a Pauli") {
        const Nodes h = lowered("M 5\nCH rec[-1] 0");
        REQUIRE(h.size() == 2);
        REQUIRE(h[0].starts_with("CSPP"));
        REQUIRE(h[0].ends_with("rec[0] Y0"));
        REQUIRE((h[1] == "CX rec[0] 0" || h[1] == "CZ rec[0] 0"));
    }
    SECTION("an inverted control applies the gate and conditions its inverse") {
        REQUIRE(lowered("M 5\nCS !rec[-1] 0") == Nodes{"S 0", "CSPP_DAG rec[0] Z0"});
        REQUIRE(lowered("M 5\nCX !rec[-1] 0") == Nodes{"X 0", "CX rec[0] 0"});
        REQUIRE(lowered("M 5\nCSPP !rec[-1] X0*Z1") == Nodes{"SPP X0 Z1", "CSPP_DAG rec[0] X0 Z1"});
        REQUIRE(lowered("M 5\nCSPP_DAG !rec[-1] X0") == Nodes{"SPP_DAG X0", "CSPP rec[0] X0"});
        const Nodes swap = lowered("M 5\nCSWAP !rec[-1] 0 1");
        REQUIRE(swap.size() == 4);
        REQUIRE(swap[0] == "SWAP 0 1");
    }
    SECTION("phase gates about a product") {
        REQUIRE(lowered("M 5\nCSPP rec[-1] Z0*Z1*Z2") == Nodes{"CSPP rec[0] Z0 Z1 Z2"});
        REQUIRE(lowered("M 5\nCSPP_DAG rec[-1] X0*!Y2 rec[-1] Z3") ==
                Nodes{"CSPP_DAG rec[0] X0 !Y2", "CSPP_DAG rec[0] Z3"});
    }
    SECTION("the gates that also take a qubit control keep that meaning") {
        // A record group conditions the Clifford gate, a qubit group is the
        // controlled gate: CH and CCZ by their rewrites to T gates.
        const Circuit mixed = clifft::parse("M 5\nCCZ rec[-1] 0 1 2 3 4");
        REQUIRE(std::ranges::count(mixed.nodes, GateType::T, &AstNode::gate) +
                    std::ranges::count(mixed.nodes, GateType::T_DAG, &AstNode::gate) ==
                7);
        REQUIRE(std::ranges::count_if(mixed.nodes, [](const AstNode& node) {
                    return is_conditioned_phase_gate(node.gate);
                }) == 3);
        const Circuit plain = clifft::parse("M 5\nCH 0 1");
        REQUIRE(std::ranges::none_of(
            plain.nodes, [](const AstNode& node) { return is_conditioned_phase_gate(node.gate); }));
    }
    SECTION("every Clifford gate has a conditioned form") {
        for (const auto& [gate, arity] : fixed_target_cliffords()) {
            const std::string name = "C" + std::string(gate_name(gate));
            CAPTURE(name);
            const Circuit circuit =
                clifft::parse("M 5\n" + name + " rec[-1] 0" + (arity == 2 ? " 1" : ""));
            REQUIRE(circuit.num_measurements == 1);
            for (size_t i = 1; i < circuit.nodes.size(); ++i) {
                const AstNode& node = circuit.nodes[i];
                REQUIRE((is_conditioned_phase_gate(node.gate) || node.gate == GateType::CX ||
                         node.gate == GateType::CY || node.gate == GateType::CZ));
                REQUIRE(node.targets.at(0) == Target::rec(0));
            }
        }
    }
}

TEST_CASE("Parser rejects malformed conditioned gates", "[conditioned][parser]") {
    using Catch::Matchers::ContainsSubstring;
    const auto rejects = [](const std::string& source, const std::string& reason) {
        CAPTURE(source);
        REQUIRE_THROWS_WITH(clifft::parse(source), ContainsSubstring(reason));
    };
    rejects("CS 0 1", "a qubit control is not supported");
    rejects("M 5\nCS rec[-1] 0 1 2", "a qubit control is not supported");
    rejects("M 5\nCSPP 0 Z1", "a qubit control is not supported");
    rejects("M 5\nCS rec[-1]", "requires pairs of targets");
    rejects("M 5\nCSWAP rec[-1] 0", "requires triples of targets");
    rejects("M 5\nCSWAP rec[-1] 0 0", "requires distinct qubit targets");
    rejects("M 5 6\nCCZ rec[-1] rec[-2] 0", "takes one measurement record");
    rejects("M 5\nCX 0 rec[-1]", "takes one measurement record");
    rejects("M 5\nCS rec[-1] !0", "invalid modifiers");
    rejects("M 5\nCS(0.5) rec[-1] 0", "takes no arguments");
    rejects("M 5\nCS rec[-2] 0", "out of bounds");
    rejects("M 5\nCT rec[-1] 0", "only Clifford gates can be conditioned");
    rejects("M 5\nCR_Z(0.25) rec[-1] 0", "only Clifford gates can be conditioned");
    rejects("M 5\nCM rec[-1] 0", "Unknown gate");
    rejects("M 5\nS rec[-1] 0", "does not accept rec targets");
    rejects("M 5 6\nCZ rec[-1] rec[-1]", "distinct record targets");
}

TEST_CASE("Parser appends one record for MPARITY", "[conditioned][parser]") {
    using Catch::Matchers::ContainsSubstring;
    const Circuit circuit = clifft::parse("M 0 1 2\nMPARITY rec[-3] !rec[-1]\nMPARITY rec[-1]");
    REQUIRE(circuit.num_measurements == 5);
    REQUIRE(circuit.num_qubits == 3);
    REQUIRE(node_text(circuit.nodes[3]) == "MPARITY rec[0] !rec[2]");
    REQUIRE(node_text(circuit.nodes[4]) == "MPARITY rec[3]");

    REQUIRE_THROWS_WITH(clifft::parse("M 0\nMPARITY"), ContainsSubstring("requires targets"));
    REQUIRE_THROWS_WITH(clifft::parse("M 0\nMPARITY 0"), ContainsSubstring("rec[-k] references"));
    REQUIRE_THROWS_WITH(clifft::parse("M 0\nMPARITY(0.1) rec[-1]"),
                        ContainsSubstring("takes no arguments"));
    REQUIRE_THROWS_WITH(clifft::parse("MPARITY rec[-1]"), ContainsSubstring("out of bounds"));
}

TEST_CASE("Frontend emits a conditional quarter turn about the rewound Pauli",
          "[conditioned][frontend]") {
    const HirModule hir = clifft::trace(clifft::parse(R"(
        H 0
        M 1
        CS rec[-1] 0
        CS_DAG rec[-1] 0
        CSPP rec[-1] !Z0*Z1
        MPARITY rec[-1] !rec[-1]
    )"));
    REQUIRE(hir.num_measurements == 2);
    REQUIRE(hir.ops.size() == 5);
    REQUIRE(hir.has_conditional_clifford());
    REQUIRE_FALSE(hir.is_deterministic());

    // H rewinds Z0 to X0. A dagger or an inverted product negates the axis.
    const auto turn = [&](size_t index) {
        const HeisenbergOp& op = hir.ops[index];
        REQUIRE(op.op_type() == OpType::CONDITIONAL_CLIFFORD);
        REQUIRE(static_cast<uint32_t>(op.controlling_meas()) == 0);
        return format_pauli_mask(hir.mask_view(op));
    };
    REQUIRE(turn(1) == "+X0");
    REQUIRE(turn(2) == "-X0");
    REQUIRE(turn(3) == "-X0*Z1");

    const HeisenbergOp& parity = hir.ops[4];
    REQUIRE(parity.op_type() == OpType::RECORD_PARITY);
    REQUIRE(static_cast<uint32_t>(parity.meas_record_idx()) == 1);
    REQUIRE(parity.is_inverted());
    REQUIRE(hir.parity_targets.at(parity.parity_target_list_idx()) == std::vector<uint32_t>{0, 0});
}

TEST_CASE("A conditioned gate becomes conditional Cliffords on a runtime frame",
          "[conditioned][sampling]") {
    const auto check = [](const std::string& source, size_t cliffords, uint32_t frame_width) {
        CAPTURE(source);
        const Circuit circuit = clifft::parse(source);
        const SamplingPlan plan = frame_plan(circuit);
        REQUIRE(count_actions<ApplyConditionalClifford>(plan) == cliffords);
        REQUIRE(plan.frame_width == frame_width);
        REQUIRE(plan.peak_active_width == 0);
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(plan));
    };

    SECTION("a fair coin switches one quarter turn") {
        check("H 0 1\nM 0\nCS rec[-1] 1\nH 1\nM 1", 1, 1);
        check("H 0 1\nM 0\nCS_DAG rec[-1] 1\nCS_DAG rec[-1] 1\nH 1\nM 1", 2, 1);
        check("H 0\nM 0\nH 1 2\nCCZ rec[-1] 1 2\nH 1 2\nM 1 2", 3, 2);
    }
    SECTION("a gate that acts on |0> as a phase needs no frame") {
        check("H 0\nM 0\nCS rec[-1] 1\nCCZ rec[-1] 1 2\nM 1 2", 0, 0);
    }
    SECTION("a record with a fixed value needs no frame") {
        // The plan knows the bit, so the gate is absent or an ordinary gate.
        check("M 0\nH 1\nCS rec[-1] 1\nH 1\nM 1", 0, 0);
        check("X 0\nM 0\nH 1\nCS rec[-1] 1\nH 1\nM 1", 0, 0);
        check("MPAD 1\nH 1\nCH rec[-1] 1\nCS !rec[-1] 1\nH 1\nM 1", 0, 0);
    }
    SECTION("an inverted record with a random value") {
        check("H 0 1\nM !0\nCS rec[-1] 1\nH 1\nM 1", 1, 1);
        check("H 0 1\nM 0\nCS !rec[-1] 1\nH 1\nM 1", 1, 1);
    }
    SECTION("a fault that flips the axis adds the inverse turn on the fault") {
        check("H 0 1\nM 0\nZ_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1", 2, 1);
        // A fault that the target's state absorbs does not.
        check("H 0 1\nM 0\nX_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1", 1, 1);
        check("H 0\nM 0\nZ_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1", 1, 1);
    }
    SECTION("a parity record conditions like any other") {
        check("H 0 1 2\nM 0 1\nMPARITY rec[-1] rec[-2]\nCS rec[-1] 2\nH 2\nM 2", 1, 1);
        check("H 0 1 2\nM 0 1\nMPARITY !rec[-1] rec[-2]\nCS rec[-1] 2\nH 2\nM 2", 1, 1);
        check("H 0 1\nM 0\nMPARITY rec[-1] rec[-1]\nCS rec[-1] 1\nH 1\nM 1", 0, 0);
    }
}

TEST_CASE("Conditioned gates on qubits measured soon after keep the frame bounded",
          "[conditioned][sampling]") {
    // Qubit 1 enters the frame and stays unmeasured. Every round conditions a
    // gate on a different qubit and measures it at once.
    const auto rounds = [](uint32_t count) {
        std::string source = "MX 0\nCSQRT_X rec[-1] 1\n";
        for (uint32_t q = 2; q < 2 + count; ++q) {
            source += "MX 0\nCH rec[-1] " + std::to_string(q) + "\nM " + std::to_string(q) + "\n";
        }
        return source + "M 1\n";
    };
    for (uint32_t count : {8U, 64U}) {
        const SamplingPlan plan = frame_plan(clifft::parse(rounds(count)));
        REQUIRE(plan.frame_width == 2);
        REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(plan) == count - 1);
    }
    const Circuit small = clifft::parse(rounds(4));
    const SamplingPlan plan = frame_plan(small);
    REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(plan) == 3);
    require_distributions_equal(compute_dense_circuit_distribution(small),
                                compute_exact_plan_distribution(plan));
}

TEST_CASE("A conditioned gate on a reused qubit finds it released and reset",
          "[conditioned][sampling]") {
    // Qubit 1 stays in the frame. Qubit 2 takes a conditioned gate, is
    // measured and reset, and takes the next one. Each gate first releases the
    // coordinate the reset fixed, so the reset's outcome stays out of the
    // gate's sign and every round plans one conditional Clifford.
    const auto rounds = [](uint32_t count) {
        std::string source = "H 1\nMX 0\nCS rec[-1] 1\n";
        for (uint32_t round = 0; round < count; ++round) {
            source += "H 2\nCS rec[-" + std::to_string(round + 1) + "] 2\nMR 2\n";
        }
        return source + "MX 1\n";
    };
    for (uint32_t count : {8U, 64U}) {
        const SamplingPlan plan = frame_plan(clifft::parse(rounds(count)));
        REQUIRE(plan.frame_width == 2);
        REQUIRE(count_actions<ApplyConditionalClifford>(plan) == count + 1);
        REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(plan) == count - 1);
    }
    const Circuit small = clifft::parse(rounds(4));
    require_distributions_equal(compute_dense_circuit_distribution(small),
                                compute_exact_plan_distribution(frame_plan(small)));
}

TEST_CASE("Planning a conditioned gate without a runtime frame names the option",
          "[conditioned][sampling]") {
    using Catch::Matchers::ContainsSubstring;
    const HirModule hir = clifft::trace(clifft::parse("H 0 1\nM 0\nCS rec[-1] 1\nM 1"));
    REQUIRE_THROWS_WITH(sampling::plan_sampling(hir), ContainsSubstring("runtime_frame=True"));
    // Pauli feedback and computed bits need none.
    const Circuit plain =
        clifft::parse("H 0 1\nM 0 1\nMPARITY rec[-1] rec[-2]\nCY rec[-1] 2\nM 2\nDETECTOR rec[-2]");
    const SamplingPlan plan = sampling::plan_sampling(clifft::trace(plain));
    REQUIRE(plan.frame_width == 0);
    require_distributions_equal(compute_dense_circuit_distribution(plain),
                                compute_exact_plan_distribution(plan));
}

// The frame plan of a source after the given passes, checked against the dense
// oracle. Returns the optimized HIR.
HirModule check_after_passes(const std::string& source, HirPassManager passes) {
    CAPTURE(source);
    const Circuit circuit = clifft::parse(source);
    HirModule hir = clifft::trace(circuit);
    passes.run(hir);
    require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                compute_exact_hir_distribution(hir, {.runtime_frame = true}));
    return hir;
}

TEST_CASE("HIR passes keep a conditioned gate in place and carry Cliffords across it",
          "[conditioned][optimizer]") {
    SECTION("no operation swaps with a conditioned gate") {
        // The T gates and the conditioned gate act on different qubits.
        HirModule hir = clifft::trace(clifft::parse("H 0\nM 0\nT 1\nCS rec[-1] 2\nT 1"));
        REQUIRE(hir.ops[2].op_type() == OpType::CONDITIONAL_CLIFFORD);
        for (size_t other : {size_t{1}, size_t{3}}) {
            REQUIRE_FALSE(can_swap(hir.ops[other], hir.ops[2], hir));
            REQUIRE_FALSE(can_swap(hir.ops[2], hir.ops[other], hir));
        }
        PeepholeFusionPass peephole;
        peephole.run(hir);
        REQUIRE(peephole.fusions() == 0);
        REQUIRE(hir.num_t_gates() == 2);
    }
    SECTION("a fused S turns the axis of a later conditioned gate") {
        HirPassManager passes;
        passes.add_pass(std::make_unique<PeepholeFusionPass>());
        const HirModule hir =
            check_after_passes("H 0 1\nM 1\nT 0\nT 0\nCSQRT_X rec[-1] 0\nM 0", std::move(passes));
        REQUIRE(hir.num_t_gates() == 0);
    }
    SECTION("a fused Pauli flips the axis of a later conditioned gate") {
        HirPassManager passes;
        passes.add_pass(std::make_unique<PeepholeFusionPass>());
        const HirModule hir = check_after_passes(
            "H 0 1\nM 1\nR_Z(0.3) 0\nR_Z(0.7) 0\nCSQRT_Y rec[-1] 0\nM 0", std::move(passes));
        REQUIRE(std::ranges::none_of(hir.ops, [](const HeisenbergOp& op) {
            return op.op_type() == OpType::PHASE_ROTATION;
        }));
    }
    SECTION("a region reduced to a Clifford turns the axis of a later conditioned gate") {
        // Z1 stabilizes the state, so the T gates about Z0 and Z0*Z1 are an S.
        const HirModule hir =
            check_after_passes("H 0 2\nM 2\nT 0\nCX 0 1\nT 1\nCX 0 1\nCSQRT_X rec[-1] 0\nM 0 1",
                               default_hir_pass_manager());
        REQUIRE(hir.num_t_gates() == 0);
    }
    SECTION("a conditioned gate ends what the passes know about the state") {
        // After the conditioned H, Z1 stabilizes the state in half the shots
        // only, so the same two T gates no longer reduce.
        const HirModule hir =
            check_after_passes("H 0 2\nM 2\nCH rec[-1] 1\nT 0\nCX 0 1\nT 1\nCX 0 1\nH 0\nM 0 1",
                               default_hir_pass_manager());
        REQUIRE(hir.num_t_gates() == 2);

        // Likewise a rotation about Z1 is a phase on |0> and is removed, but
        // not once the conditioned H may have acted.
        for (const bool conditioned : {false, true}) {
            RotationSimplificationPass simplify;
            HirPassManager passes;
            passes.add_pass(simplify);
            check_after_passes(std::string("H 0\nM 0\n") + (conditioned ? "CH rec[-1] 1\n" : "") +
                                   "R_Z(0.3) 1\nH 1\nM 1",
                               std::move(passes));
            REQUIRE(simplify.rotations_removed() == (conditioned ? 0U : 1U));
        }

        // The width analysis moves the disturbed coordinate to the frame at
        // no width. The T gate may then activate it, as the frame plan's
        // bound says; without the T gate nothing does.
        const Circuit teleported = clifft::parse("MX 0\nCH rec[-1] 1\nT 1\nMX 1");
        const ActiveWidthTrace trace = analyze_active_width(clifft::trace(teleported));
        REQUIRE(trace.transitions.at(1).effect == WidthEffect::ConditionalClifford);
        REQUIRE(trace.transitions.at(1).after == 0);
        REQUIRE(trace.transitions.at(3).effect == WidthEffect::RotationNeutral);
        REQUIRE(trace.transitions.at(3).after == 1);
        REQUIRE(trace.peak_width == 1);
        REQUIRE(trace.final_width == 0);
        REQUIRE(frame_plan(teleported).peak_active_width == 1);
        for (const char* clifford_only :
             {"MX 0\nCH rec[-1] 1\nMX 1", "MX 0\nCH rec[-1] 1\nCCZ rec[-1] 1 2\nH 2\nM 1 2"}) {
            const ActiveWidthTrace flat =
                analyze_active_width(clifft::trace(clifft::parse(clifford_only)));
            REQUIRE(flat.transitions.at(1).effect == WidthEffect::ConditionalClifford);
            REQUIRE(flat.peak_width == 0);
            REQUIRE(flat.final_width == 0);
        }

        const HirModule traced = clifft::trace(clifft::parse("H 0\nM 0\nCSQRT_X rec[-1] 1\nM 2"));
        KnownStabilizers known(3);
        for (const HeisenbergOp& op : traced.ops) {
            known.advance(traced, op);
        }
        PauliString z1(3);
        z1.set_pauli(1, false, true);
        PauliString z2(3);
        z2.set_pauli(2, false, true);
        REQUIRE_FALSE(known.eigenvalue(z1).has_value());
        REQUIRE(known.eigenvalue(z2) == false);
    }
}

TEST_CASE("The dormant subspace keeps frame coordinates through undo and snapshots",
          "[conditioned][optimizer]") {
    const auto mask = [](const char* text) {
        const PauliString pauli = PauliString::from_text(text);
        return PauliMask(pauli.x(), pauli.z(), false);
    };
    SECTION("undo") {
        DormantSubspace subspace(3);
        DormantSubspace::UndoLog undo;
        // A conditioned gate about X0 moves qubit 0 to the frame at no width.
        REQUIRE(subspace.apply_conditioned(mask("+X__"), &undo));
        REQUIRE_FALSE(subspace.apply_conditioned(mask("+X__"), &undo));
        REQUIRE(subspace.active_width() == 0);
        REQUIRE_FALSE(subspace.contains(mask("+Z__")));
        // One rotation can activate it; a measurement then removes it.
        REQUIRE(subspace.activate_frame_coordinate(&undo));
        REQUIRE_FALSE(subspace.activate_frame_coordinate(&undo));
        REQUIRE(subspace.active_width() == 1);
        REQUIRE(subspace.apply_measurement(mask("+Z__"), &undo) ==
                DormantSubspace::MeasurementEffect::Active);
        REQUIRE(subspace.active_width() == 0);
        // A measurement of a coordinate still in the frame costs no width.
        REQUIRE(subspace.apply_conditioned(mask("+_X_"), &undo));
        REQUIRE(subspace.apply_measurement(mask("+_Z_"), &undo) ==
                DormantSubspace::MeasurementEffect::Active);
        REQUIRE(subspace.active_width() == 0);
        REQUIRE_FALSE(subspace.activate_frame_coordinate(&undo));

        subspace.rollback(undo);
        subspace.verify_invariants();
        REQUIRE(subspace.active_width() == 0);
        REQUIRE(subspace.contains(mask("+Z__")));
        REQUIRE_FALSE(subspace.activate_frame_coordinate());
        REQUIRE(subspace.apply_rotation(mask("+X__")));
        REQUIRE(subspace.active_width() == 1);
    }
    SECTION("snapshots") {
        DormantSubspace subspace(2);
        REQUIRE(subspace.apply_conditioned(mask("+X_")));
        const DormantSubspace::Snapshot snapshot = subspace.snapshot();
        REQUIRE(subspace.activate_frame_coordinate());
        REQUIRE(subspace.active_width() == 1);
        subspace.restore(snapshot);
        subspace.verify_invariants();
        REQUIRE(subspace.active_width() == 0);
        REQUIRE(subspace.activate_frame_coordinate());
    }
}

TEST_CASE("A computed bit stays after its inputs and before its readers",
          "[conditioned][optimizer]") {
    const HirModule hir = clifft::trace(clifft::parse(
        "H 0 1\nM 0 1\nMPARITY rec[-1] rec[-2]\nCX rec[-1] 2\nDETECTOR rec[-1]\nT 3"));
    REQUIRE(hir.ops.size() == 6);
    const HeisenbergOp& parity = hir.ops[2];
    REQUIRE(parity.op_type() == OpType::RECORD_PARITY);
    for (size_t reader_or_input : {size_t{0}, size_t{1}, size_t{3}, size_t{4}}) {
        CAPTURE(reader_or_input);
        REQUIRE_FALSE(can_swap(hir.ops[reader_or_input], parity, hir));
        REQUIRE_FALSE(can_swap(parity, hir.ops[reader_or_input], hir));
    }
    // It touches no qubit, so an unrelated gate or fault may cross it.
    REQUIRE(can_swap(parity, hir.ops[5], hir));
    const HirModule noisy =
        clifft::trace(clifft::parse("M 0\nX_ERROR(0.1) 1\nMPARITY rec[-1]\nZ_ERROR(0.1) 1"));
    REQUIRE(noisy.ops[2].op_type() == OpType::RECORD_PARITY);
    for (size_t noise : {size_t{1}, size_t{3}}) {
        REQUIRE(noisy.ops[noise].op_type() == OpType::NOISE);
        REQUIRE(can_swap(noisy.ops[noise], noisy.ops[2], noisy));
        REQUIRE(can_swap(noisy.ops[2], noisy.ops[noise], noisy));
    }

    const auto dependence = detail::ScheduleDependence::build(hir);
    const auto inputs = dependence.predecessors(2);
    REQUIRE(std::ranges::find(inputs, 0U) != inputs.end());
    REQUIRE(std::ranges::find(inputs, 1U) != inputs.end());
}

// A random circuit of Clifford gates, faults, measurements, resets, computed
// record bits, and conditioned gates on earlier records, ending with every
// qubit measured. With t_gates it also holds T gates, so that conditioned
// gates meet active coordinates.
std::string random_feed_forward_source(Xoshiro256PlusPlus& rng, uint32_t num_qubits, bool t_gates) {
    const auto below = [&](uint32_t bound) { return static_cast<uint32_t>(rng() % bound); };
    const auto qubit = [&] { return std::to_string(below(num_qubits)); };
    const auto distinct = [&] {
        const uint32_t a = below(num_qubits);
        const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
        return std::to_string(a) + " " + std::to_string(b);
    };
    // The exact plan distribution enumerates every fault and the dense oracle
    // branches on every record.
    constexpr uint32_t kMaxFaults = 5;
    constexpr uint32_t kMaxRecords = 10;
    uint32_t faults = 0;
    uint32_t records = 0;
    uint32_t rotations = 0;
    std::string source;
    const auto record = [&] {
        return std::string(below(4) == 0 ? "!" : "") + "rec[-" +
               std::to_string(1 + below(records)) + "]";
    };
    const auto measure = [&] {
        constexpr const char* kMeasurements[] = {"M ", "MX ", "MY ", "MR ", "MRX ", "M !"};
        source += kMeasurements[below(6)] + qubit() + "\n";
        ++records;
    };
    const auto conditioned = [&] {
        constexpr const char* kOneQubit[] = {"CX",      "CY",         "CZ",      "CS",
                                             "CS_DAG",  "CH",         "CSQRT_X", "CSQRT_X_DAG",
                                             "CSQRT_Y", "CSQRT_Y_DAG"};
        constexpr const char* kTwoQubit[] = {"CCX", "CCY", "CCZ", "CSWAP"};
        constexpr char kPaulis[] = {'X', 'Y', 'Z'};
        switch (below(4)) {
            case 0:
            case 1:
                source += std::string(kOneQubit[below(10)]) + " " + record() + " " + qubit() + "\n";
                break;
            case 2:
                source +=
                    std::string(kTwoQubit[below(4)]) + " " + record() + " " + distinct() + "\n";
                break;
            default: {
                const uint32_t a = below(num_qubits);
                const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
                source += std::string(below(2) == 0 ? "CSPP " : "CSPP_DAG ") + record() + " " +
                          (below(3) == 0 ? "!" : "") + kPaulis[below(3)] + std::to_string(a);
                if (below(2) == 0) {
                    source += std::string("*") + kPaulis[below(3)] + std::to_string(b);
                }
                source += "\n";
                break;
            }
        }
    };

    for (uint32_t q = 0; q < num_qubits; ++q) {
        if (below(3) != 0) {
            source += "H " + std::to_string(q) + "\n";
        }
    }
    const uint32_t steps = 10 + below(8);
    for (uint32_t step = 0; step < steps; ++step) {
        switch (below(12)) {
            case 0:
                source += "H " + qubit() + "\n";
                break;
            case 1:
                source += "S " + qubit() + "\n";
                break;
            case 2:
                source += "CX " + distinct() + "\n";
                break;
            case 3:
                if (t_gates && rotations < 4) {
                    ++rotations;
                    source += std::string(below(2) == 0 ? "T " : "T_DAG ") + qubit() + "\n";
                }
                break;
            case 4:
                if (faults < kMaxFaults) {
                    constexpr const char* kFaults[] = {"X_ERROR", "Y_ERROR", "Z_ERROR"};
                    ++faults;
                    source += std::string(kFaults[below(3)]) + "(0.2) " + qubit() + "\n";
                }
                break;
            case 5:
                if (records > 0 && faults < kMaxFaults) {
                    ++faults;
                    source +=
                        "READOUT_NOISE(0.25) rec[-" + std::to_string(1 + below(records)) + "]\n";
                }
                break;
            case 6:
                if (records > 0 && records < kMaxRecords) {
                    source += "MPARITY " + record();
                    for (uint32_t extra = below(3); extra > 0; --extra) {
                        source += " " + record();
                    }
                    source += "\n";
                    ++records;
                }
                break;
            case 7:
                if (below(2) == 0) {
                    source += "R " + qubit() + "\n";
                    break;
                }
                [[fallthrough]];
            case 8:
                if (records < kMaxRecords) {
                    measure();
                }
                break;
            default:
                if (records == 0) {
                    measure();
                }
                conditioned();
                break;
        }
    }
    if (records > 1) {
        source += "DETECTOR rec[-" + std::to_string(1 + below(records)) + "]\n";
    }
    for (uint32_t q = 0; q < num_qubits; ++q) {
        constexpr const char* kBases[] = {"M ", "MX ", "MY "};
        source += kBases[below(3)] + std::to_string(q) + "\n";
    }
    return source;
}

struct FeedForwardCoverage {
    uint32_t framed = 0;
    uint32_t active = 0;
    uint32_t retired = 0;
    uint32_t released = 0;
    uint32_t parity_controlled = 0;
};

// Checks the frame plan of a source against the dense oracle, from the traced
// HIR and from the HIR after the default passes.
SamplingPlan check_feed_forward(const std::string& source, FeedForwardCoverage& coverage) {
    const Circuit circuit = clifft::parse(source);
    const ExactPlanDistribution expected = compute_dense_circuit_distribution(circuit);
    HirModule hir = clifft::trace(circuit);
    SamplingPlan plan = sampling::plan_sampling(hir, {.runtime_frame = true});
    require_distributions_equal(expected, compute_exact_plan_distribution(plan));

    default_hir_pass_manager().run(hir);
    require_distributions_equal(expected,
                                compute_exact_hir_distribution(hir, {.runtime_frame = true}));

    const bool framed = count_actions<ApplyConditionalClifford>(plan) != 0;
    coverage.framed += framed;
    coverage.active += framed && plan.peak_active_width > 0;
    coverage.retired += count_actions<sampling::RetireFrame>(plan) != 0;
    coverage.released += count_actions<sampling::ReleaseFrameCoordinate>(plan) != 0;
    coverage.parity_controlled += framed && source.find("MPARITY") != std::string::npos;
    return plan;
}

TEST_CASE("Random feed-forward circuits match the dense oracle", "[conditioned][sampling]") {
    Xoshiro256PlusPlus rng(0x706);
    SECTION("at dense width zero") {
        FeedForwardCoverage coverage;
        for (uint32_t trial = 0; trial < 400; ++trial) {
            const std::string source = random_feed_forward_source(rng, 2 + trial % 3, false);
            CAPTURE(trial, source);
            const SamplingPlan plan = check_feed_forward(source, coverage);
            REQUIRE(plan.peak_active_width == 0);
        }
        CAPTURE(coverage.framed, coverage.retired, coverage.parity_controlled);
        REQUIRE(coverage.framed >= 200);
        REQUIRE(coverage.retired >= 50);
        REQUIRE(coverage.parity_controlled >= 50);
    }
    SECTION("rounds beside a qubit that stays in the frame") {
        // Qubit 1 takes a conditioned gate and is measured last. Each round
        // conditions a gate on another qubit and measures it, so the next
        // round's gate finds a coordinate to release.
        FeedForwardCoverage coverage;
        constexpr const char* kGates[] = {"CS", "CH", "CSQRT_X", "CSQRT_Y_DAG", "CS_DAG"};
        constexpr const char* kBases[] = {"M ", "MX ", "MY ", "MR "};
        const auto below = [&](uint32_t bound) { return static_cast<uint32_t>(rng() % bound); };
        for (uint32_t trial = 0; trial < 150; ++trial) {
            std::string source = "H 1\nMX 0\n" + std::string(kGates[below(5)]) + " rec[-1] 1\n";
            for (uint32_t q = 2; q < 6; ++q) {
                const std::string qubit = std::to_string(q);
                if (below(2) == 0) {
                    source += "H " + qubit + "\n";
                }
                if (below(3) == 0) {
                    source += "CX 1 " + qubit + "\n";
                }
                if (below(3) == 0) {
                    source += "Z_ERROR(0.2) " + qubit + "\n";
                }
                source += std::string(kGates[below(5)]) + " rec[-" +
                          std::to_string(1 + below(q - 1)) + "] " + qubit + "\n" +
                          kBases[below(4)] + qubit + "\n";
            }
            source += std::string(kBases[below(3)]) + "1\n";
            CAPTURE(trial, source);
            const SamplingPlan plan = check_feed_forward(source, coverage);
            REQUIRE(plan.peak_active_width == 0);
            REQUIRE(plan.frame_width <= 3);
        }
        CAPTURE(coverage.framed, coverage.released);
        REQUIRE(coverage.released >= 75);
    }
    SECTION("with T gates") {
        FeedForwardCoverage coverage;
        for (uint32_t trial = 0; trial < 400; ++trial) {
            const std::string source = random_feed_forward_source(rng, 2 + trial % 3, true);
            CAPTURE(trial, source);
            check_feed_forward(source, coverage);
        }
        CAPTURE(coverage.framed, coverage.active, coverage.retired);
        REQUIRE(coverage.framed >= 200);
        REQUIRE(coverage.active >= 100);
        REQUIRE(coverage.retired >= 20);
    }
}

// Requires sampled record patterns to follow the exact distribution of a plan.
void require_counts_follow(const SamplingPlan& plan, const std::map<uint64_t, uint32_t>& counts,
                           uint32_t shots) {
    std::map<uint64_t, double> expected;
    for (const ExactOutcomeEntry& entry : compute_exact_plan_distribution(plan).kept_outcomes) {
        expected[entry.outcome.visible_records] += entry.probability;
    }
    for (const auto& [bits, count] : counts) {
        CAPTURE(bits, count);
        REQUIRE(expected.contains(bits));
    }
    for (const auto& [bits, probability] : expected) {
        CAPTURE(bits, probability);
        const double observed = counts.contains(bits) ? double(counts.at(bits)) / shots : 0.0;
        const double sigma = std::sqrt(probability * (1.0 - probability) / shots);
        REQUIRE(std::abs(observed - probability) <= 6.0 * sigma + 1e-9);
    }
}

// Samples a frame plan on the scalar executor and on the shared one, and
// requires both to follow its exact distribution.
void require_sampling_follows(const SamplingPlan& plan, uint64_t seed) {
    constexpr uint32_t kCapacity = 500;
    constexpr uint32_t kBatches = 16;
    constexpr uint32_t kShots = kCapacity * kBatches;
    const sampling::ExecutablePlan executable(plan);
    {
        sampling::Executor executor(executable, seed);
        std::map<uint64_t, uint32_t> counts;
        for (uint32_t shot = 0; shot < kShots; ++shot) {
            executor.run_frame_shot();
            uint64_t bits = 0;
            for (size_t record = 0; record < executor.visible_records().size(); ++record) {
                bits |= uint64_t{executor.visible_records()[record]} << record;
            }
            ++counts[bits];
        }
        require_counts_follow(plan, counts, kShots);
    }
    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    const sampling::EarlyPostselection checks(executable);
    sampling::SharingExecutor executor(executable, noise, checks, kCapacity, 1, true, nullptr,
                                       sampling::kDefaultSharedWorkerStateBudget,
                                       sampling::BatchOutputMode::Rows);
    const SeedRoot root = seed_root_from_seed(seed + 1);
    std::map<uint64_t, uint32_t> counts;
    uint64_t splits = 0;
    for (uint32_t batch = 0; batch < kBatches; ++batch) {
        executor.run_batch(root, batch * kCapacity, kCapacity);
        REQUIRE(executor.surviving_shots() == kCapacity);
        splits += executor.num_splits();
        for (uint32_t lane = 0; lane < kCapacity; ++lane) {
            uint64_t bits = 0;
            for (uint32_t record = 0; record < plan.num_visible_records; ++record) {
                bits |= uint64_t{executor.measurement(lane, record)} << record;
            }
            ++counts[bits];
        }
    }
    require_counts_follow(plan, counts, kShots);
    REQUIRE(splits > 0);
}

TEST_CASE("Sampled feed-forward circuits follow their exact distribution",
          "[conditioned][sampling]") {
    Xoshiro256PlusPlus rng(0x7061);
    uint32_t sampled = 0;
    for (uint32_t trial = 0; sampled < 24; ++trial) {
        const std::string source = random_feed_forward_source(rng, 2 + trial % 3, trial % 2 == 1);
        CAPTURE(trial, source);
        const SamplingPlan plan = frame_plan(clifft::parse(source));
        if (count_actions<ApplyConditionalClifford>(plan) == 0) {
            continue;
        }
        ++sampled;
        require_sampling_follows(plan, 7060 + 2 * trial);
    }

    // Rounds that release a frame coordinate before each conditioned gate.
    const std::string rounds =
        "H 1\nMX 0\nCS rec[-1] 1\n"
        "H 2\nCX 1 2\nCSQRT_X rec[-1] 2\nM 2\n"
        "MX 0\nCH rec[-1] 3\nMX 3\n"
        "CSQRT_Y rec[-2] 4\nMR 4\n"
        "H 1\nM 1\n";
    CAPTURE(rounds);
    const SamplingPlan plan = frame_plan(clifft::parse(rounds));
    REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(plan) >= 1);
    require_sampling_follows(plan, 7200);

    // One qubit measured, reset, and gated again each round, which shots
    // that differ in its outcomes share after each release.
    const std::string reused =
        "H 1\nMX 0\nCS rec[-1] 1\n"
        "H 2\nCS rec[-1] 2\nMR 2\n"
        "H 2\nCS_DAG rec[-2] 2\nMR 2\n"
        "CH rec[-1] 2\nMR 2\n"
        "MX 1\n";
    CAPTURE(reused);
    const SamplingPlan reused_plan = frame_plan(clifft::parse(reused));
    REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(reused_plan) >= 2);
    require_sampling_follows(reused_plan, 7300);
}

}  // namespace
}  // namespace clifft::test
