// Conditioned unitary gates and computed record bits: a gate named C plus a
// unitary gate name applies that gate in the shots where a measurement record
// is 1, MPARITY appends the parity of earlier records, and CONTROL_TABLE with
// MCONTROL maps earlier record bits through an integer lookup table into new
// record bits. The parser lowers conditioned gates to quarter turns or Pauli
// rotations under the record, the planner turns them into conditional Clifford
// or conditioned frame-rotation actions on a runtime frame, and each case below
// compares the complete joint distribution against an independent dense
// calculation.

#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/active_width_analysis.h"
#include "clifft/optimizer/commutation.h"
#include "clifft/optimizer/known_stabilizers.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/optimizer/peephole.h"
#include "clifft/optimizer/phase_polynomial_pass.h"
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
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <map>
#include <numbers>
#include <string>
#include <variant>
#include <vector>

namespace clifft::test {
namespace {

using sampling::ApplyConditionalClifford;
using sampling::PlannedAction;
using sampling::RotateFramePauli;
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

TEST_CASE("Parser lowers conditioned non-Clifford gates to CR_PAULI", "[conditioned][parser]") {
    const auto cr_pauli_nodes = [](const std::string& source) {
        const Circuit circuit = clifft::parse(source);
        std::vector<std::pair<std::string, double>> out;
        for (const AstNode& node : circuit.nodes) {
            if (node.source_line > 1) {
                out.emplace_back(node_text(node), node.args.empty() ? 0.0 : node.args.at(0));
            }
        }
        return out;
    };
    using Pairs = std::vector<std::pair<std::string, double>>;

    REQUIRE(cr_pauli_nodes("M 5\nCT rec[-1] 0") == Pairs{{"CR_PAULI rec[0] Z0", 0.25}});
    REQUIRE(cr_pauli_nodes("M 5\nCT_DAG !rec[-1] 0") == Pairs{{"CR_PAULI !rec[0] Z0", -0.25}});
    REQUIRE(cr_pauli_nodes("M 5 6\nCT rec[-1] 0 !rec[-2] 1") ==
            Pairs{{"CR_PAULI rec[1] Z0", 0.25}, {"CR_PAULI !rec[0] Z1", 0.25}});
    REQUIRE(cr_pauli_nodes("M 5\nCTPP rec[-1] X0*!Y2") == Pairs{{"CR_PAULI rec[0] X0 !Y2", 0.25}});
    REQUIRE(cr_pauli_nodes("M 5\nCTPP_DAG !rec[-1] Z1*Z2") ==
            Pairs{{"CR_PAULI !rec[0] Z1 Z2", -0.25}});
    REQUIRE(cr_pauli_nodes("M 5\nCR_X(0.3) rec[-1] 2") == Pairs{{"CR_PAULI rec[0] X2", 0.3}});
    REQUIRE(cr_pauli_nodes("M 5\nCR_Y(-0.4) !rec[-1] 2") == Pairs{{"CR_PAULI !rec[0] Y2", -0.4}});
    REQUIRE(cr_pauli_nodes("M 5\nCR_Z(0.15) rec[-1] 2") == Pairs{{"CR_PAULI rec[0] Z2", 0.15}});
    REQUIRE(cr_pauli_nodes("M 5\nCR_XX(0.2) rec[-1] 0 1") == Pairs{{"CR_PAULI rec[0] X0 X1", 0.2}});
    REQUIRE(cr_pauli_nodes("M 5\nCRYY(-0.2) rec[-1] 0 1") ==
            Pairs{{"CR_PAULI rec[0] Y0 Y1", -0.2}});
    REQUIRE(cr_pauli_nodes("M 5\nCRZZ(0.35) !rec[-1] 0 1") ==
            Pairs{{"CR_PAULI !rec[0] Z0 Z1", 0.35}});
    REQUIRE(cr_pauli_nodes("M 5\nCR_PAULI(0.3) rec[-1] X0*!Z1") ==
            Pairs{{"CR_PAULI rec[0] X0 !Z1", 0.3}});
    REQUIRE(cr_pauli_nodes("M 5\nCU3(0.1, 0.2, 0.3) !rec[-1] 0") ==
            Pairs{{"CR_PAULI !rec[0] Z0", 0.3},
                  {"CR_PAULI !rec[0] Y0", 0.1},
                  {"CR_PAULI !rec[0] Z0", 0.2}});
    REQUIRE(cr_pauli_nodes("M 5\nCU(0.1, 0.2, 0.3) rec[-1] 0") ==
            Pairs{{"CR_PAULI rec[0] Z0", 0.3},
                  {"CR_PAULI rec[0] Y0", 0.1},
                  {"CR_PAULI rec[0] Z0", 0.2}});

    // Rewrite gates with T-type rotations accept a leading record control when
    // prefixed with C, while their unprefixed names keep qubit controls.
    const Pairs cch = cr_pauli_nodes("M 5\nCCH rec[-1] 0 1");
    REQUIRE(cch.size() == 5);
    REQUIRE(cch[0] == std::pair<std::string, double>{"CR_PAULI rec[0] Y1", 0.25});
    REQUIRE(cch[1] == std::pair<std::string, double>{"CR_PAULI rec[0] Z0 Y1", -0.25});
    REQUIRE(cch[2].first.starts_with("CSPP"));

    const Pairs cccz = cr_pauli_nodes("M 5\nCCCZ !rec[-1] 0 1 2");
    REQUIRE(cccz.size() == 7);
    for (const auto& [text, angle] : cccz) {
        REQUIRE(text.starts_with("CR_PAULI !rec[0] Z"));
        REQUIRE(std::abs(angle) == 0.25);
    }

    const Pairs cccx = cr_pauli_nodes("M 5\nCCCX rec[-1] 0 1 2");
    REQUIRE(cccx.size() == 7);
    REQUIRE(cccx.back() == std::pair<std::string, double>{"CR_PAULI rec[0] Z0 Z1 X2", 0.25});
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
    rejects("M 5\nCT(0.5) rec[-1] 0", "takes no arguments");
    rejects("CT 0 1", "a qubit control is not supported");
    rejects("CTPP 0 Z1", "a qubit control is not supported");
    rejects("CR_Z(0.2) 0 1", "a qubit control is not supported");
    rejects("M 5\nCCH rec[-1] 0", "requires triples of targets");
    rejects("M 5\nCCH rec[-1] 0 0", "requires distinct qubit targets");
    rejects("M 5\nCCCZ rec[-1] 0 1", "requires quadruples of targets");
    rejects("M 5\nCCCZ rec[-1] 0 1 0", "requires distinct qubit targets");
    rejects("M 5\nCCCX rec[-1] 0 1", "requires quadruples of targets");
    rejects("M 5\nCR_PAULI(0.2) rec[-1]", "requires pairs of targets");
    rejects("M 5\nCR_PAULI(0.2) rec[-1] 0", "Invalid Pauli in CR_PAULI");
    rejects("M 5\nCR_Z rec[-1] 0", "requires exactly 1 argument");
    rejects("M 5\nCU3(0.1, 0.2) rec[-1] 0", "requires exactly 3 arguments");
    rejects("M 5\nCS rec[-2] 0", "out of bounds");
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

TEST_CASE("Parser validates CONTROL_TABLE and MCONTROL", "[conditioned][parser]") {
    using Catch::Matchers::ContainsSubstring;
    const Circuit circuit = clifft::parse(R"(
        CONTROL_TABLE[decode](0, 1, 1, 3, 2, 0, 2, 1)
        CONTROL_TABLE[wide](0, 4294967295)
        M 0 1 2
        MCONTROL[decode](2) rec[-3] !rec[-2] rec[-1]
        MCONTROL[wide](32) rec[-2]
        MCONTROL[decode] rec[-1] rec[-2] rec[-3]
    )");
    REQUIRE(circuit.num_qubits == 3);
    REQUIRE(circuit.num_measurements == 3 + 2 + 32 + 1);
    REQUIRE(circuit.nodes.size() == 8);
    REQUIRE(circuit.nodes[0].gate == GateType::CONTROL_TABLE);
    REQUIRE(circuit.nodes[0].tag == "decode");
    REQUIRE(circuit.nodes[0].args == std::vector<double>{0, 1, 1, 3, 2, 0, 2, 1});
    REQUIRE(circuit.nodes[5].gate == GateType::MCONTROL);
    REQUIRE(circuit.nodes[5].tag == "decode");
    REQUIRE(circuit.nodes[5].args == std::vector<double>{2});
    REQUIRE(node_text(circuit.nodes[5]) == "MCONTROL rec[0] !rec[1] rec[2]");
    // Subsequent rec[-k] indices account for the two bits appended by the first MCONTROL.
    REQUIRE(node_text(circuit.nodes[6]) == "MCONTROL rec[3]");
    REQUIRE(circuit.nodes[7].args.empty());
    REQUIRE(node_text(circuit.nodes[7]) == "MCONTROL rec[36] rec[35] rec[34]");

    const auto rejects = [](std::string_view text, const char* reason) {
        CAPTURE(text);
        REQUIRE_THROWS_WITH(clifft::parse(text), ContainsSubstring(reason));
    };
    rejects("H[decode] 0", "Tags are only supported");
    rejects("CONTROL_TABLE(0, 1)", "requires a [name] tag");
    rejects("CONTROL_TABLE[t]", "parenthesized integer entries");
    rejects("CONTROL_TABLE[t]()", "2^n entries");
    rejects("CONTROL_TABLE[t](0)", "2^n entries");
    rejects("CONTROL_TABLE[t](0, 1, 2)", "2^n entries");
    rejects("CONTROL_TABLE[t](0, 1) 0", "takes no targets");
    rejects("CONTROL_TABLE[t](0, , 1, 2)", "Invalid CONTROL_TABLE entry");
    rejects("CONTROL_TABLE[t](0, 1,)", "Invalid CONTROL_TABLE entry");
    rejects("CONTROL_TABLE[t](-1, 0)", "Invalid CONTROL_TABLE entry");
    rejects("CONTROL_TABLE[t](1.0, 0)", "Invalid CONTROL_TABLE entry");
    rejects("CONTROL_TABLE[t](4294967296, 0)", "32-bit unsigned integer range");
    rejects("CONTROL_TABLE[t](0, 1)\nCONTROL_TABLE[t](1, 0)", "Duplicate CONTROL_TABLE name");
    rejects("M 0\nMCONTROL rec[-1]", "requires a [name] tag");
    rejects("M 0\nMCONTROL[t]() rec[-1]", "integer in [1, 32]");
    rejects("M 0\nMCONTROL[t](0) rec[-1]", "integer in [1, 32]");
    rejects("M 0\nMCONTROL[t](33) rec[-1]", "integer in [1, 32]");
    rejects("M 0\nMCONTROL[t](1.5) rec[-1]", "integer in [1, 32]");
    rejects("M 0\nMCONTROL[t]", "requires targets");
    rejects("M 0\nMCONTROL[t] 0", "rec[-k] references");
    rejects("MCONTROL[t] rec[-1]", "out of bounds");

    std::string seventeen_inputs = "M 0\nMCONTROL[t]";
    for (int i = 0; i < 17; ++i) {
        seventeen_inputs += " rec[-1]";
    }
    rejects(seventeen_inputs, "at most 16 input record targets");
}

TEST_CASE("Frontend resolves control tables and validates call widths", "[conditioned][frontend]") {
    using Catch::Matchers::ContainsSubstring;
    const HirModule hir = clifft::trace(clifft::parse(R"(
        CONTROL_TABLE[lut](0, 1, 2, 3)
        CONTROL_TABLE[max32](0, 4294967295)
        M 0 1
        MCONTROL[lut](2) rec[-2] !rec[-1]
        MCONTROL[lut](3) rec[-2] rec[-1]
        MCONTROL[max32](32) rec[-1]
    )"));
    REQUIRE(hir.control_tables.size() == 2);
    REQUIRE(hir.control_tables[0].name == "lut");
    REQUIRE(hir.control_tables[0].num_inputs == 2);
    REQUIRE(hir.control_tables[0].entries == std::vector<uint32_t>{0, 1, 2, 3});
    REQUIRE(hir.table_calls.size() == 3);
    REQUIRE(hir.table_calls[0].invert_mask == 0b10U);
    REQUIRE(hir.table_calls[0].first_meas_record == 2);
    REQUIRE(hir.table_calls[0].num_outputs == 2);
    REQUIRE(hir.table_calls[1].table_idx == 0);
    REQUIRE(hir.table_calls[1].first_meas_record == 4);
    REQUIRE(hir.table_calls[1].num_outputs == 3);
    REQUIRE(hir.num_measurements == 2 + 2 + 3 + 32);

    REQUIRE(format_hir_op(hir.ops[2], std::nullopt) == "RECORD_TABLE call=0 -> rec[2..3]");
    REQUIRE(format_hir_op(hir.ops[3], std::nullopt) == "RECORD_TABLE call=1 -> rec[4..6]");

    const auto rejects = [](std::string_view text, const char* reason) {
        CAPTURE(text);
        const Circuit parsed = clifft::parse(text);
        REQUIRE_THROWS_WITH(clifft::trace(parsed), ContainsSubstring(reason));
    };
    rejects("M 0\nMCONTROL[missing] rec[-1]", "Unbound control table: missing");
    rejects("M 0\nMCONTROL[late] rec[-1]\nCONTROL_TABLE[late](0, 1)",
            "Unbound control table: late");
    rejects("CONTROL_TABLE[lut](0, 1, 2, 3)\nM 0\nMCONTROL[lut](2) rec[-1]",
            "expects 2 input records, got 1");
    rejects("CONTROL_TABLE[lut](0, 1, 2, 4)\nM 0 1\nMCONTROL[lut](2) rec[-2] rec[-1]",
            "cannot represent table entry 4");
    rejects("CONTROL_TABLE[flag](0, 2)\nM 0\nMCONTROL[flag] rec[-1]",
            "cannot represent table entry 2");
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
    REQUIRE(hir.has_conditioned_gate());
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

TEST_CASE("Frontend emits conditional rotations and folds Clifford angles",
          "[conditioned][frontend]") {
    const HirModule hir = clifft::trace(clifft::parse(R"(
        H 0
        M 1
        CT rec[-1] 0
        CR_Z(0.3) !rec[-1] 0
        CTPP rec[-1] !Z0*Z1
        CR_Z(0.0) !rec[-1] 0
        CR_Z(0.5) rec[-1] 0
        CR_Z(1.0) rec[-1] 0
    )"));
    REQUIRE(hir.has_conditioned_gate());
    REQUIRE_FALSE(hir.is_deterministic());
    // M 1, CT, CR_Z(0.3), CTPP, CR_Z(0.5)->CONDITIONAL_CLIFFORD, CR_Z(1.0)->CONDITIONAL_PAULI.
    REQUIRE(hir.ops.size() == 6);

    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_ROTATION);
    REQUIRE_FALSE(hir.ops[1].is_inverted());
    REQUIRE(hir.conditional_rotation_angle(hir.ops[1]) == 0.25);
    REQUIRE(format_pauli_mask(hir.mask_view(hir.ops[1])) == "+X0");
    REQUIRE(format_hir_op(hir.ops[1], hir.mask_view(hir.ops[1]), &hir) ==
            "CR_PAULI rec[0] +X0 alpha=0.25");

    REQUIRE(hir.ops[2].op_type() == OpType::CONDITIONAL_ROTATION);
    REQUIRE(hir.ops[2].is_inverted());
    REQUIRE(hir.conditional_rotation_angle(hir.ops[2]) == 0.3);
    REQUIRE(format_hir_op(hir.ops[2], hir.mask_view(hir.ops[2]), &hir) ==
            "CR_PAULI !rec[0] +X0 alpha=0.3");

    REQUIRE(hir.ops[3].op_type() == OpType::CONDITIONAL_ROTATION);
    REQUIRE(hir.conditional_rotation_angle(hir.ops[3]) == 0.25);
    REQUIRE(format_pauli_mask(hir.mask_view(hir.ops[3])) == "-X0*Z1");

    REQUIRE(hir.ops[4].op_type() == OpType::CONDITIONAL_CLIFFORD);
    REQUIRE(hir.ops[5].op_type() == OpType::CONDITIONAL_PAULI);

    // Inverted Clifford angles fold to static Cliffords plus inverted turns.
    for (const char* source : {
             "H 0 1\nM 0\nCR_Z(0.0) !rec[-1] 1\nH 1\nM 1",
             "H 0 1\nM 0\nCR_Z(0.5) !rec[-1] 1\nH 1\nM 1",
             "H 0 1\nM 0\nCR_Z(-0.5) !rec[-1] 1\nH 1\nM 1",
             "H 0 1\nM 0\nCR_Z(1.0) !rec[-1] 1\nH 1\nM 1",
             "H 0 1\nM 0\nCU3(0.5, 1.0, -0.5) !rec[-1] 1\nH 1\nM 1",
         }) {
        CAPTURE(source);
        const Circuit circuit = clifft::parse(source);
        const HirModule folded = clifft::trace(circuit);
        REQUIRE(folded.conditional_rotation_angles.empty());
        require_distributions_equal(
            compute_dense_circuit_distribution(circuit),
            compute_exact_hir_distribution(folded, {.runtime_frame = true}));
    }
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
    SECTION("a fault that flips the axis records the sign on one conditional Clifford") {
        const auto single_turn = [](const std::string& source) {
            const SamplingPlan plan = frame_plan(clifft::parse(source));
            REQUIRE(count_actions<ApplyConditionalClifford>(plan) == 1);
            for (const auto& planned : plan.actions) {
                if (const auto* turn = std::get_if<ApplyConditionalClifford>(&planned.action)) {
                    return *turn;
                }
            }
            FAIL("expected one ApplyConditionalClifford");
            return ApplyConditionalClifford{};
        };
        check("H 0 1\nM 0\nZ_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1", 1, 1);
        const ApplyConditionalClifford signed_turn =
            single_turn("H 0 1\nM 0\nZ_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1");
        REQUIRE(signed_turn.condition.terms().size() == 1);
        REQUIRE(signed_turn.sign.terms().size() == 1);
        REQUIRE(signed_turn.condition != signed_turn.sign);
        // A fault that the target's state absorbs leaves no sign symbol.
        check("H 0 1\nM 0\nX_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1", 1, 1);
        REQUIRE(single_turn("H 0 1\nM 0\nX_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1")
                    .sign.terms()
                    .empty());
        check("H 0\nM 0\nZ_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1", 1, 1);
        REQUIRE(
            single_turn("H 0\nM 0\nZ_ERROR(0.25) 1\nCSQRT_Y rec[-1] 1\nM 1").sign.terms().empty());
        // When the sign parity equals the condition, it folds into the turn direction.
        check("H 0\nM 0\nCH rec[-1] 0\nM 0", 1, 1);
        REQUIRE(single_turn("H 0\nM 0\nCH rec[-1] 0\nM 0").sign.terms().empty());
        check("H 0\nM 0\nCH !rec[-1] 0\nM 0", 1, 1);
        REQUIRE(single_turn("H 0\nM 0\nCH !rec[-1] 0\nM 0").sign.terms().empty());
    }
    SECTION("a parity record conditions like any other") {
        check("H 0 1 2\nM 0 1\nMPARITY rec[-1] rec[-2]\nCS rec[-1] 2\nH 2\nM 2", 1, 1);
        check("H 0 1 2\nM 0 1\nMPARITY !rec[-1] rec[-2]\nCS rec[-1] 2\nH 2\nM 2", 1, 1);
        check("H 0 1\nM 0\nMPARITY rec[-1] rec[-1]\nCS rec[-1] 1\nH 1\nM 1", 0, 0);
    }
}

TEST_CASE("Conditioned non-Clifford gates match the dense oracle across conditions",
          "[conditioned][sampling]") {
    const auto check_exact = [](const std::string& source) {
        CAPTURE(source);
        const Circuit circuit = clifft::parse(source);
        const ExactPlanDistribution expected = compute_dense_circuit_distribution(circuit);
        HirModule hir = clifft::trace(circuit);
        const SamplingPlan plan = sampling::plan_sampling(hir, {.runtime_frame = true});
        require_distributions_equal(expected, compute_exact_plan_distribution(plan));
        default_hir_pass_manager().run(hir);
        require_distributions_equal(expected,
                                    compute_exact_hir_distribution(hir, {.runtime_frame = true}));
        return plan;
    };

    SECTION("single record and inverted record") {
        for (const char* gate : {
                 "CT rec[-1] 1",
                 "CT !rec[-1] 1",
                 "CT_DAG rec[-1] 1",
                 "CTPP rec[-1] X1*!Y2",
                 "CTPP_DAG !rec[-1] Z1*X2",
                 "CR_X(0.37) rec[-1] 1",
                 "CR_Y(-0.41) !rec[-1] 2",
                 "CR_Z(0.29) rec[-1] 1",
                 "CU3(0.31, -0.23, 0.47) !rec[-1] 1",
                 "CR_XX(0.33) rec[-1] 1 2",
                 "CR_YY(-0.27) !rec[-1] 1 2",
                 "CR_ZZ(0.43) rec[-1] 1 2",
                 "CR_PAULI(0.21) rec[-1] Y1*!Z2",
                 "CCH rec[-1] 1 2",
                 "CCH !rec[-1] 1 2",
             }) {
            check_exact(std::string("H 0 1\nCX 0 2\nT 1\nH 2\nM 0\n") + gate +
                        "\nH 1\nS 2\nH 2\nM 1 2");
        }
        check_exact("H 0 1 2 3\nT 2\nM 0\nCCCZ rec[-1] 1 2 3\nH 1 2 3\nM 1 2 3");
        check_exact("H 0 1 2\nS 3\nM 0\nCCCX !rec[-1] 1 2 3\nH 1 2 3\nM 1 2 3");
    }

    SECTION("parity condition") {
        for (const char* gate : {
                 "CT rec[-1] 2",
                 "CTPP rec[-1] X2*!Y3",
                 "CR_Z(0.37) rec[-1] 2",
                 "CR_PAULI(-0.29) !rec[-1] Z2*X3",
                 "CCH rec[-1] 2 3",
             }) {
            check_exact(std::string("H 0 1 2 3\nT 2\nM 0 1\nMPARITY rec[-2] !rec[-1]\n") + gate +
                        "\nH 2 3\nM 2 3");
        }
        check_exact(
            "H 0 1 2 3 4\nM 0 1\nMPARITY rec[-2] rec[-1]\nCCCZ rec[-1] 2 3 4\nH 2 3 4\nM 2 3 4");
    }

    SECTION("control table condition") {
        for (const char* gate : {
                 "CT rec[-2] 2",
                 "CTPP_DAG rec[-1] Y2*Z3",
                 "CR_Z(0.37) rec[-2] 2",
                 "CR_XX(-0.31) !rec[-1] 2 3",
                 "CU3(0.19, 0.43, -0.17) rec[-2] 2",
                 "CCH rec[-1] 2 3",
             }) {
            check_exact(std::string("CONTROL_TABLE[decode](0, 2, 3, 1)\n"
                                    "H 0 1 2 3\nT 3\nM 0 1\n"
                                    "MCONTROL[decode](2) rec[-2] !rec[-1]\n") +
                        gate + "\nCT !rec[-1] 3\nH 2 3\nM 2 3");
        }
        check_exact(
            "CONTROL_TABLE[lut](1, 0, 1, 0)\n"
            "H 0 1 2 3 4\nM 0 1\nMCONTROL[lut] rec[-2] rec[-1]\n"
            "CCCX rec[-1] 2 3 4\nH 2 3 4\nM 2 3 4");
    }

    SECTION("fixed conditions and dormant Z phases elide frame work") {
        // Fixed-false condition emits nothing.
        const SamplingPlan never = check_exact("M 0\nH 1\nCT rec[-1] 1\nCR_Z(0.3) rec[-1] 1\nM 1");
        REQUIRE(never.frame_width == 0);
        REQUIRE(never.peak_active_width == 0);
        REQUIRE(count_actions<RotateFramePauli>(never) == 0);

        const SamplingPlan inv_never =
            check_exact("X 0\nM 0\nH 1\nCT !rec[-1] 1\nCR_Z(0.3) !rec[-1] 1\nM 1");
        REQUIRE(inv_never.frame_width == 0);
        REQUIRE(inv_never.peak_active_width == 0);

        // Fixed-true condition becomes an ordinary static rotation without a frame.
        const SamplingPlan always =
            check_exact("X 0\nM 0\nH 1\nCT rec[-1] 1\nCR_Z(0.3) rec[-1] 1\nH 1\nM 1");
        REQUIRE(always.frame_width == 0);
        REQUIRE(always.peak_active_width == 1);

        // Fixed-false conditions do not flush an open commuting T region, and
        // fixed-true quarter-turn rotations join it, even across 60 simultaneous
        // qubits that would otherwise overflow the dense-state width limit.
        std::string wide_cancel = "MPAD 0\n";
        std::string wide_merge = "MPAD 1\n";
        std::string all_qubits;
        for (uint32_t q = 0; q < 60; ++q) {
            const std::string qs = std::to_string(q);
            all_qubits += " " + qs;
            wide_cancel += "H " + qs + "\nT " + qs + "\nCT rec[-1] " + qs + "\nCS rec[-1] " + qs +
                           "\nT_DAG " + qs + "\nH " + qs + "\n";
            wide_merge += "H " + qs + "\nT " + qs + "\nCT rec[-1] " + qs + "\nS_DAG " + qs +
                          "\nH " + qs + "\n";
        }
        wide_cancel += "M" + all_qubits + "\n";
        wide_merge += "M" + all_qubits + "\n";
        const SamplingPlan cancel_plan = frame_plan(clifft::parse(wide_cancel));
        REQUIRE(cancel_plan.frame_width == 0);
        REQUIRE(cancel_plan.peak_active_width == 0);
        const SamplingPlan merge_plan = frame_plan(clifft::parse(wide_merge));
        REQUIRE(merge_plan.frame_width == 0);
        REQUIRE(merge_plan.peak_active_width == 0);

        // Large exact binary64 half-turn angles reduce modulo 4 half-turns
        // without losing precision in both prepare_promotion and prepare_rotation.
        const SamplingPlan large_angle =
            check_exact("MX 0\nCR_X(562949953421312.375) rec[-1] 1\nM 1");
        const SamplingPlan small_angle = check_exact("MX 0\nCR_X(0.375) rec[-1] 1\nM 1");
        require_distributions_equal(compute_exact_plan_distribution(small_angle),
                                    compute_exact_plan_distribution(large_angle));
        const SamplingPlan large_active = sampling::plan_sampling(
            clifft::trace(clifft::parse("H 0\nT 0\nR_X(562949953421312.375) 0\nM 0")));
        const SamplingPlan small_active =
            sampling::plan_sampling(clifft::trace(clifft::parse("H 0\nT 0\nR_X(0.375) 0\nM 0")));
        require_distributions_equal(compute_exact_plan_distribution(small_active),
                                    compute_exact_plan_distribution(large_active));

        // Dormant |0> Z-phase rotations are global phases regardless of the record.
        const SamplingPlan phase_only = check_exact(
            "H 0\nM 0\nCT rec[-1] 1\nCR_ZZ(0.37) rec[-1] 1 2\nCCCZ rec[-1] 1 2 3\n"
            "M 1 2 3");
        REQUIRE(phase_only.frame_width == 0);
        REQUIRE(phase_only.peak_active_width == 0);
    }

    SECTION("near-T rotations agree across plans and firing conditions") {
        // Repetition makes an unsnapped angle shift P(MY=1) by over 1e-9.
        const auto replay_ones = [](const SamplingPlan& plan) {
            const sampling::ExecutablePlan exec(plan);
            sampling::Executor executor(exec, 1);
            const std::vector<uint8_t> records(exec.num_visible_records(), 1);
            const auto replay = exec.uses_runtime_frame() ? executor.replay_frame_shot(records)
                                                          : executor.replay_shot(records);
            REQUIRE(replay.reachable);
            return std::exp(replay.log_probability);
        };
        const auto ordinary =
            clifft::trace(clifft::parse("REPEAT 4096 {\nR_X(0.2500000000009) 1\n}\nMY 1"));
        for (bool frame : {false, true}) {
            const auto plan = sampling::plan_sampling(ordinary, {.runtime_frame = frame});
            CHECK(std::abs(replay_ones(plan) - 0.5) < 1e-12);
            if (frame) {
                CHECK(plan.peak_active_width == 0);
            }
        }

        const std::string rotations = "REPEAT 4096 {\nCR_X(0.2500000000009) rec[-1] 1\n}\nMY 1";
        const auto fixed = frame_plan(clifft::parse("MPAD 1\n" + rotations));
        CHECK(fixed.peak_active_width == 0);
        CHECK(std::abs(replay_ones(fixed) - 0.5) < 1e-12);
        const auto random = frame_plan(clifft::parse("MX 0\n" + rotations));
        CHECK(std::abs(2.0 * replay_ones(random) - 0.5) < 1e-12);
    }

    SECTION("coordinate release and retirement across conditioned rotations") {
        const SamplingPlan released = check_exact(
            "H 1\nMX 0\nCT rec[-1] 1\n"
            "H 2\nCR_Z(0.31) rec[-1] 2\nH 2\nMR 2\n"
            "H 2\nCT_DAG !rec[-2] 2\nH 2\nMR 2\n"
            "H 1\nM 1\n");
        REQUIRE(released.frame_width == 2);
        REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(released) >= 1);

        const SamplingPlan retired = check_exact(
            "H 0 1\nM 0\nCT rec[-1] 1\nH 1\nMR 0 1\n"
            "H 0 1\nM 0\nCR_Z(0.27) rec[-1] 1\nH 1\nM 0 1\n");
        REQUIRE(retired.peak_active_width == 1);
        REQUIRE(count_actions<sampling::RetireFrame>(retired) == 1);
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

TEST_CASE("HIR passes commute and fuse across conditioned gates while keeping control dependencies",
          "[conditioned][optimizer]") {
    SECTION("commuting ops swap and fuse across conditioned gates while conflicts block") {
        // T gates on qubit 1 commute with and fuse across a conditioned gate on
        // qubit 2, while the controlling measurement on qubit 0 stays ordered.
        HirModule hir =
            clifft::trace(clifft::parse("H 0 1 2\nM 0\nT 1\nCS rec[-1] 2\nT 1\nH 1 2\nM 1 2"));
        REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
        REQUIRE(hir.ops[1].op_type() == OpType::T_GATE);
        REQUIRE(hir.ops[2].op_type() == OpType::CONDITIONAL_CLIFFORD);
        REQUIRE(hir.ops[3].op_type() == OpType::T_GATE);
        REQUIRE(hir.ops[4].op_type() == OpType::MEASURE);
        REQUIRE_FALSE(can_swap(hir.ops[0], hir.ops[2], hir));
        REQUIRE_FALSE(can_swap(hir.ops[2], hir.ops[0], hir));
        for (size_t other : {size_t{1}, size_t{3}, size_t{4}}) {
            REQUIRE(can_swap(hir.ops[other], hir.ops[2], hir));
            REQUIRE(can_swap(hir.ops[2], hir.ops[other], hir));
        }
        // Measuring qubit 2 in X anticommutes with CS (Z2), so it cannot cross.
        REQUIRE_FALSE(can_swap(hir.ops[5], hir.ops[2], hir));
        REQUIRE_FALSE(can_swap(hir.ops[2], hir.ops[5], hir));

        PeepholeFusionPass peephole;
        HirPassManager passes;
        passes.add_pass(peephole);
        const HirModule fused = check_after_passes(
            "H 0 1 2\nM 0\nT 1\nCS rec[-1] 2\nT 1\nH 1 2\nM 1 2", std::move(passes));
        REQUIRE(peephole.fusions() == 1);
        REQUIRE(fused.num_t_gates() == 0);

        // Same-qubit commuting conditioned Clifford (CS about Z1) allows T 1 + T_DAG 1
        // cancellation; anticommuting conditioned Clifford (CH on qubit 1) blocks it.
        PeepholeFusionPass commuting_peephole;
        HirPassManager commuting_passes;
        commuting_passes.add_pass(commuting_peephole);
        const HirModule cancelled = check_after_passes(
            "H 0 1\nM 0\nT 1\nCS rec[-1] 1\nT_DAG 1\nH 1\nM 1", std::move(commuting_passes));
        REQUIRE(commuting_peephole.cancellations() == 1);
        REQUIRE(cancelled.num_t_gates() == 0);

        PeepholeFusionPass blocked_peephole;
        HirPassManager blocked_passes;
        blocked_passes.add_pass(blocked_peephole);
        const HirModule blocked = check_after_passes(
            "H 0 1\nM 0\nT 1\nCH rec[-1] 1\nT_DAG 1\nH 1\nM 1", std::move(blocked_passes));
        REQUIRE(blocked_peephole.cancellations() == 0);
        REQUIRE(blocked.num_t_gates() == 2);

        // Conditioned rotations follow the same commutation and fusion rules.
        HirModule rot_hir = clifft::trace(
            clifft::parse("H 0 1 2\nM 0\nT 1\nCR_X(0.3) rec[-1] 2\nT 1\nH 1 2\nM 1 2"));
        REQUIRE(rot_hir.ops[2].op_type() == OpType::CONDITIONAL_ROTATION);
        REQUIRE_FALSE(can_swap(rot_hir.ops[0], rot_hir.ops[2], rot_hir));
        REQUIRE_FALSE(can_swap(rot_hir.ops[2], rot_hir.ops[0], rot_hir));
        for (size_t other : {size_t{1}, size_t{3}}) {
            REQUIRE(can_swap(rot_hir.ops[other], rot_hir.ops[2], rot_hir));
            REQUIRE(can_swap(rot_hir.ops[2], rot_hir.ops[other], rot_hir));
        }
        PeepholeFusionPass rot_peephole;
        HirPassManager rot_passes;
        rot_passes.add_pass(rot_peephole);
        const HirModule rot_fused = check_after_passes(
            "H 0 1 2\nM 0\nT 1\nCR_X(0.3) rec[-1] 2\nT 1\nH 1 2\nM 1 2", std::move(rot_passes));
        REQUIRE(rot_peephole.fusions() == 1);
        REQUIRE(rot_fused.num_t_gates() == 0);
    }
    SECTION("control-record dependencies block swapping across parity table and readout noise") {
        // Readout noise on the controlling record cannot swap with the conditioned gate.
        const HirModule readout =
            clifft::trace(clifft::parse("H 0 1\nM(0.2) 0\nCS rec[-1] 1\nM 1"));
        REQUIRE(readout.ops[0].op_type() == OpType::MEASURE);
        REQUIRE(readout.ops[1].op_type() == OpType::READOUT_NOISE);
        REQUIRE(readout.ops[2].op_type() == OpType::CONDITIONAL_CLIFFORD);
        REQUIRE_FALSE(can_swap(readout.ops[1], readout.ops[2], readout));
        REQUIRE_FALSE(can_swap(readout.ops[2], readout.ops[1], readout));

        // Parity and control-table outputs block their conditioned consumers but
        // allow unrelated conditioned gates to swap.
        const HirModule parity = clifft::trace(clifft::parse(
            "H 0 1 2 3\nM 0 1\nMPARITY rec[-2] rec[-1]\nCS rec[-1] 2\nCS rec[-3] 3\nM 2 3"));
        REQUIRE(parity.ops[2].op_type() == OpType::RECORD_PARITY);
        REQUIRE(parity.ops[3].op_type() == OpType::CONDITIONAL_CLIFFORD);
        REQUIRE(parity.ops[4].op_type() == OpType::CONDITIONAL_CLIFFORD);
        REQUIRE_FALSE(can_swap(parity.ops[2], parity.ops[3], parity));
        REQUIRE_FALSE(can_swap(parity.ops[3], parity.ops[2], parity));
        REQUIRE(can_swap(parity.ops[2], parity.ops[4], parity));
        REQUIRE(can_swap(parity.ops[4], parity.ops[2], parity));

        const HirModule table = clifft::trace(
            clifft::parse("CONTROL_TABLE[lut](0, 1)\nH 0 1 2 3\nM 0 1\nMCONTROL[lut](1) rec[-2]\n"
                          "CR_Z(0.3) rec[-1] 2\nCR_Z(0.3) rec[-2] 3\nM 2 3"));
        REQUIRE(table.ops[2].op_type() == OpType::RECORD_TABLE);
        REQUIRE(table.ops[3].op_type() == OpType::CONDITIONAL_ROTATION);
        REQUIRE(table.ops[4].op_type() == OpType::CONDITIONAL_ROTATION);
        REQUIRE_FALSE(can_swap(table.ops[2], table.ops[3], table));
        REQUIRE_FALSE(can_swap(table.ops[3], table.ops[2], table));
        REQUIRE(can_swap(table.ops[2], table.ops[4], table));
        REQUIRE(can_swap(table.ops[4], table.ops[2], table));
    }
    SECTION("phase polynomial and terminal phase passes cross commuting conditioned gates") {
        // Z1 stabilizes |0>, so T(Z0) and T(Z0*Z1) reduce to S(Z0) across CS on qubit 2.
        PhasePolynomialPass phase;
        HirPassManager phase_passes;
        phase_passes.add_pass(phase);
        const HirModule reduced =
            check_after_passes("H 0 2\nM 2\nT 0\nCS rec[-1] 2\nCX 0 1\nT 1\nCX 0 1\nH 0 2\nM 0 1 2",
                               std::move(phase_passes));
        REQUIRE(phase.blocks_reduced() == 1);
        REQUIRE(reduced.num_t_gates() == 0);

        // Pulling an anticommuting conditioned Clifford across a Clifford phase prefix
        // conjugates its axis while preserving the joint distribution.
        PhasePolynomialPass pull_phase;
        HirPassManager pull_passes;
        pull_passes.add_pass(pull_phase);
        const HirModule pulled = check_after_passes(
            "H 0 1\nM 1\nT 0\nT 0\nCSQRT_X rec[-1] 0\nH 0\nM 0", std::move(pull_passes));
        REQUIRE(pull_phase.blocks_reduced() == 1);
        REQUIRE(pulled.num_t_gates() == 0);

        // Terminal phase before a commuting conditioned gate and matching measurement.
        PeepholeFusionPass terminal;
        HirPassManager terminal_passes;
        terminal_passes.add_pass(terminal);
        const HirModule cleaned = check_after_passes("H 0 1 2\nM 0\nT 1\nCS rec[-1] 2\nM 1 2",
                                                     std::move(terminal_passes));
        REQUIRE(terminal.cancellations() == 1);
        REQUIRE(cleaned.num_t_gates() == 0);
    }
    SECTION("staged runtime-frame passes preserve commuting regions without splitting them") {
        const Circuit circuit = clifft::parse("H 0 1\nMPP Z0*Z1\nT 0\nT_DAG 1\nH 0 1\nM 0 1");
        const ExactPlanDistribution expected = compute_dense_circuit_distribution(circuit);

        HirModule frame_hir = clifft::trace(circuit);
        default_hir_pass_manager(/*include_schedule=*/true, /*runtime_frame=*/true).run(frame_hir);
        const SamplingPlan frame = sampling::plan_sampling(frame_hir, {.runtime_frame = true});
        REQUIRE(frame.peak_active_width == 0);
        require_distributions_equal(expected, compute_exact_plan_distribution(frame));
    }
    SECTION("a fused S turns the axis of a later conditioned gate") {
        HirPassManager passes;
        passes.add_pass(std::make_unique<PeepholeFusionPass>());
        const HirModule hir =
            check_after_passes("H 0 1\nM 1\nT 0\nT 0\nCSQRT_X rec[-1] 0\nM 0", std::move(passes));
        REQUIRE(hir.num_t_gates() == 0);

        HirPassManager rot_passes;
        rot_passes.add_pass(std::make_unique<PeepholeFusionPass>());
        const HirModule rot_hir = check_after_passes(
            "H 0 1\nM 1\nT 0\nT 0\nCR_X(0.31) rec[-1] 0\nH 0\nM 0", std::move(rot_passes));
        REQUIRE(rot_hir.num_t_gates() == 0);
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

        const ActiveWidthTrace cond_rot_trace =
            analyze_active_width(clifft::trace(clifft::parse("MX 0\nCR_X(0.3) rec[-1] 1\nM 1")));
        REQUIRE(cond_rot_trace.transitions.at(1).effect == WidthEffect::RotationPromote);
        REQUIRE(cond_rot_trace.peak_width == 1);
        REQUIRE(cond_rot_trace.final_width == 0);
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

TEST_CASE("Multi-output RECORD_TABLE preserves hazards across every written record",
          "[conditioned][optimizer]") {
    const HirModule hir = clifft::trace(clifft::parse(R"(
        CONTROL_TABLE[decode](0, 1, 2, 3)
        M 0 1
        MCONTROL[decode](2) rec[-2] rec[-1]
        CX rec[-2] 2
        CZ rec[-1] 3
        READOUT_NOISE(0.1) rec[-1]
        T 4
    )"));
    REQUIRE(hir.ops.size() == 7);
    const HeisenbergOp& table_op = hir.ops[2];
    REQUIRE(table_op.op_type() == OpType::RECORD_TABLE);
    for (size_t dep : {size_t{0}, size_t{1}, size_t{3}, size_t{4}, size_t{5}}) {
        CAPTURE(dep);
        REQUIRE_FALSE(can_swap(hir.ops[dep], table_op, hir));
        REQUIRE_FALSE(can_swap(table_op, hir.ops[dep], hir));
    }
    // Unrelated quantum operations and Pauli noise commute across RECORD_TABLE.
    REQUIRE(can_swap(table_op, hir.ops[6], hir));
    REQUIRE(can_swap(hir.ops[6], table_op, hir));
    const HirModule noisy = clifft::trace(clifft::parse(
        "CONTROL_TABLE[lut](1, 0)\nM 0\nX_ERROR(0.1) 1\nMCONTROL[lut] rec[-1]\nZ_ERROR(0.1) 1"));
    REQUIRE(noisy.ops[2].op_type() == OpType::RECORD_TABLE);
    for (size_t noise : {size_t{1}, size_t{3}}) {
        REQUIRE(can_swap(noisy.ops[noise], noisy.ops[2], noisy));
        REQUIRE(can_swap(noisy.ops[2], noisy.ops[noise], noisy));
    }

    const auto dependence = detail::ScheduleDependence::build(hir);
    const auto inputs = dependence.predecessors(2);
    REQUIRE(std::ranges::find(inputs, 0U) != inputs.end());
    REQUIRE(std::ranges::find(inputs, 1U) != inputs.end());
    // Unrelated movable T_GATE at index 6 does not depend on the classical ops.
    REQUIRE(dependence.predecessors(6).empty());
}

TEST_CASE("Control table lookups match the dense oracle and compact executors",
          "[conditioned][sampling]") {
    const auto check_exact = [](const std::string& source, bool runtime_frame = true) {
        CAPTURE(source);
        const Circuit circuit = clifft::parse(source);
        const ExactPlanDistribution expected = compute_dense_circuit_distribution(circuit);
        HirModule hir = clifft::trace(circuit);
        const SamplingPlan plan = sampling::plan_sampling(hir, {.runtime_frame = runtime_frame});
        require_distributions_equal(expected, compute_exact_plan_distribution(plan));
        default_hir_pass_manager().run(hir);
        require_distributions_equal(
            expected, compute_exact_hir_distribution(hir, {.runtime_frame = runtime_frame}));
    };

    SECTION("multi-bit big-endian input index and output bit order") {
        check_exact(R"(
            CONTROL_TABLE[decode](0, 1, 1, 3, 2, 0, 2, 1)
            H 0 1 2 3 4
            T 3
            M 0 1 2
            MCONTROL[decode](2) rec[-3] !rec[-2] rec[-1]
            CS rec[-2] 3
            CH !rec[-1] 4
            H 3 4
            M 3 4
        )");
    }

    SECTION("one table reused across multiple calls and output widths") {
        check_exact(R"(
            CONTROL_TABLE[lut](0, 3, 1, 2)
            H 0 1 2
            M 0 1
            MCONTROL[lut](2) rec[-2] rec[-1]
            CS rec[-2] 2
            MCONTROL[lut](3) rec[-2] !rec[-1]
            CX rec[-3] 2
            CZ rec[-1] 2
            H 2
            M 2
        )");
    }

    SECTION("readout noise before and after MCONTROL") {
        check_exact(R"(
            CONTROL_TABLE[and2](0, 0, 0, 1)
            H 0 1 2
            M 0 1
            READOUT_NOISE(0.2) rec[-2]
            MCONTROL[and2] rec[-2] rec[-1]
            READOUT_NOISE(0.25) rec[-1]
            CS rec[-1] 2
            H 2
            M 2
            DETECTOR rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
        )");
    }

    SECTION("packed and shared execution with postselection and compact outputs") {
        // Pauli feedback from a 2-output MCONTROL flips active T-gate signs
        // without a runtime frame, exercising BatchExecutor, SharingExecutor +
        // SharingKey, EarlyPostselection, and compact_outputs together.
        const std::string source = R"(
            CONTROL_TABLE[syn](0, 3, 2, 1)
            H 0 1 2 3
            T 2 3
            X_ERROR(0.2) 0
            Z_ERROR(0.15) 2
            M 0 1
            MCONTROL[syn](2) rec[-2] rec[-1]
            CX rec[-2] 2
            CZ rec[-1] 3
            H 3
            T 2 3
            CX 2 3
            T_DAG 3
            H 2 3
            M 2 3
            DETECTOR rec[-4] rec[-3]
            DETECTOR rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-1] rec[-3]
        )";
        Circuit circuit = clifft::parse(source);
        HirModule hir = clifft::trace(circuit);
        hir.postselection.mask = {1, 0};
        const SamplingPlan plan =
            sampling::plan_sampling(hir, {.postselection_mask = hir.postselection.mask});
        REQUIRE(plan.frame_width == 0);
        REQUIRE(plan.peak_active_width == 2);
        const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
        double expected_obs_given_kept = 0.0;
        const double pass_prob = 1.0 - exact.discarded_probability;
        REQUIRE(pass_prob > 0.3);
        for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
            if ((entry.outcome.observables & 1U) != 0) {
                expected_obs_given_kept += entry.probability / pass_prob;
            }
        }

        const sampling::ExecutablePlan executable(plan);
        const sampling::ExecutablePlan compact = executable.compact_outputs(
            sampling::SamplingOutputs{sampling::RecordOutputs::Syndromes},
            /*early_postselection=*/true, /*survivor_counts=*/false);
        constexpr uint32_t kBatch = 256;
        constexpr uint32_t kBatches = 40;
        constexpr uint32_t kShots = kBatch * kBatches;

        // BatchExecutor on the compact plan
        {
            const sampling::PreparedBatchNoise noise(compact, sampling::BatchNoiseMode::Dense);
            sampling::BatchExecutor batch_exec(compact, kBatch, sampling::BatchOutputMode::Rows,
                                               sampling::BatchSamplingMode::Ordinary, &noise);
            const SeedRoot root = seed_root_from_seed(9101);
            uint32_t kept = 0;
            uint32_t obs_ones = 0;
            for (uint32_t b = 0; b < kBatches; ++b) {
                batch_exec.run_batch(root, b * kBatch, kBatch);
                kept += batch_exec.surviving_shots();
                for (uint32_t lane = 0; lane < batch_exec.surviving_shots(); ++lane) {
                    REQUIRE_FALSE(batch_exec.detector(lane, 0));
                    obs_ones += batch_exec.observable(lane, 0) ? 1U : 0U;
                }
            }
            const double pass_sigma = std::sqrt(pass_prob * (1.0 - pass_prob) / kShots);
            REQUIRE(std::abs(double(kept) / kShots - pass_prob) <= 6.0 * pass_sigma);
            const double obs_sigma =
                std::sqrt(expected_obs_given_kept * (1.0 - expected_obs_given_kept) / kept);
            REQUIRE(std::abs(double(obs_ones) / kept - expected_obs_given_kept) <= 6.0 * obs_sigma);
        }

        // SharingExecutor with SharingKey on the compact plan
        {
            const sampling::PreparedBatchNoise noise(compact, sampling::BatchNoiseMode::Dense);
            const sampling::EarlyPostselection checks(compact, /*enabled=*/true);
            const sampling::SharingKey key(compact);
            REQUIRE(key.separates_groups());
            sampling::SharingExecutor shared_exec(compact, noise, checks, kBatch, 2, true, &key,
                                                  sampling::kDefaultSharedWorkerStateBudget,
                                                  sampling::BatchOutputMode::AggregateSurvivors);
            const SeedRoot root = seed_root_from_seed(9102);
            uint32_t kept = 0;
            uint64_t splits = 0;
            std::array<uint64_t, 1> obs_counts{0};
            for (uint32_t b = 0; b < kBatches; ++b) {
                shared_exec.run_batch(root, b * kBatch, kBatch);
                kept += shared_exec.surviving_shots();
                splits += shared_exec.num_splits();
                (void)shared_exec.accumulate_survivor_counts(obs_counts);
            }
            REQUIRE(splits > 0);
            const double pass_sigma = std::sqrt(pass_prob * (1.0 - pass_prob) / kShots);
            REQUIRE(std::abs(double(kept) / kShots - pass_prob) <= 6.0 * pass_sigma);
            const double obs_sigma =
                std::sqrt(expected_obs_given_kept * (1.0 - expected_obs_given_kept) / kept);
            REQUIRE(std::abs(double(obs_counts[0]) / kept - expected_obs_given_kept) <=
                    6.0 * obs_sigma);
        }
    }
}

TEST_CASE("Control tables integrate with early postselection and sharing predicates",
          "[conditioned][sampling]") {
    SECTION("entrance checks retain table output symbols when records are kept") {
        const Circuit circuit = clifft::parse(R"(
            CONTROL_TABLE[id](0, 1)
            H 0 3 4
            T 3 4
            CX 3 4
            T 4
            H 3 4
            X_ERROR(0.3) 2
            M 0 2
            MCONTROL[id] rec[-2]
            DETECTOR rec[-1] rec[-2]
            M 3 4
        )");
        HirModule hir = clifft::trace(circuit);
        hir.postselection.mask = {1};
        const SamplingPlan plan =
            sampling::plan_sampling(hir, {.postselection_mask = hir.postselection.mask});
        const sampling::ExecutablePlan executable(plan);
        const sampling::EarlyPostselection checks(executable, /*enabled=*/true);
        // DETECTOR rec[-1] ^ rec[-2] reads the MCONTROL output symbol (from
        // random M 0) alongside the X_ERROR(0.3) 2 fault symbol, so it cannot
        // collapse to a pure-noise entrance check before MCONTROL runs.
        REQUIRE(checks.num_checks() == 0);

        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        constexpr uint32_t kBatch = 256;
        constexpr uint32_t kBatches = 20;
        constexpr uint32_t kShots = kBatch * kBatches;
        sampling::SharingExecutor shared_exec(executable, noise, checks, kBatch, 2, true, nullptr,
                                              sampling::kDefaultSharedWorkerStateBudget,
                                              sampling::BatchOutputMode::Rows);
        const SeedRoot root = seed_root_from_seed(9201);
        uint32_t kept = 0;
        uint32_t fault_survivors = 0;
        for (uint32_t b = 0; b < kBatches; ++b) {
            shared_exec.run_batch(root, b * kBatch, kBatch);
            kept += shared_exec.surviving_shots();
            for (uint32_t lane = 0; lane < shared_exec.surviving_shots(); ++lane) {
                REQUIRE(shared_exec.measurement(lane, 0) == shared_exec.measurement(lane, 1));
                fault_survivors += shared_exec.measurement(lane, 1);
            }
        }
        const double pass_sigma = std::sqrt(0.25 / kShots);
        REQUIRE(std::abs(double(kept) / kShots - 0.5) <= 6.0 * pass_sigma);
        const double fault_sigma = std::sqrt(0.21 / kept);
        REQUIRE(std::abs(double(fault_survivors) / kept - 0.3) <= 6.0 * fault_sigma);
    }

    SECTION("reusable unitary prefix and trajectory divergence account for table outputs") {
        // An MCONTROL output that feeds no downstream expression leaves a
        // unitary prefix reusable; one that feeds a later expression rejects it.
        const auto build_exec = [](std::string_view text) {
            const HirModule hir = clifft::trace(clifft::parse(text));
            return sampling::ExecutablePlan(sampling::plan_sampling(hir));
        };
        const sampling::ExecutablePlan inert = build_exec(R"(
            CONTROL_TABLE[id](0, 1)
            MPAD 0
            MCONTROL[id] rec[-1]
            H 0
            T 0
            H 0
            M 0
        )");
        REQUIRE(inert.has_reusable_unitary_prefix());

        const sampling::ExecutablePlan feeding = build_exec(R"(
            CONTROL_TABLE[id](0, 1)
            X_ERROR(0.2) 1
            M 1
            MCONTROL[id] rec[-1]
            H 0
            T 0
            CX rec[-1] 0
            T 0
            H 0
            M 0
        )");
        REQUIRE_FALSE(feeding.has_reusable_unitary_prefix());

        // 1-input, 8-output fanout where all 8 output bits flip active T signs:
        // divergence and shared-state reservation are both bounded by num_inputs = 1.
        const SamplingPlan fanout_plan = sampling::plan_sampling(clifft::trace(clifft::parse(R"(
            CONTROL_TABLE[fanout](0, 255)
            MPAD 0
            MCONTROL[fanout](8) rec[-1]
            H 0 1
            T 0 1
            CX rec[-8] 0
            CZ rec[-7] 0
            CX rec[-6] 1
            CZ rec[-5] 1
            H 0 1
            T 0 1
            CX rec[-4] 0
            CZ rec[-3] 0
            CX rec[-2] 1
            CZ rec[-1] 1
            H 0 1
            T 0 1
            M 0 1
        )")));
        const sampling::ExecutablePlan fanout_exec(fanout_plan);
        REQUIRE(fanout_exec.trajectory_divergence().mid_circuit_active_measurements == 1);

        const sampling::PreparedBatchNoise noise(fanout_exec, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(fanout_exec, /*enabled=*/false);
        const sampling::SharingKey key(fanout_exec);
        REQUIRE(key.separates_groups());
        sampling::SharingExecutor shared_exec(fanout_exec, noise, checks, 256, 2, true, &key,
                                              32 * 1024, sampling::BatchOutputMode::Rows);
        shared_exec.run_batch(seed_root_from_seed(9202), 0, 256);
        REQUIRE(shared_exec.surviving_shots() == 256);

        // Conversely, when num_inputs > splits (3 inputs, 2 sign-feeding outputs),
        // divergence counts only the 2 sign-feeding outputs.
        const sampling::ExecutablePlan narrow_out = build_exec(R"(
            CONTROL_TABLE[dec](0, 1, 2, 3, 4, 5, 6, 7)
            MPAD 0 0 0
            MCONTROL[dec](3) rec[-3] rec[-2] rec[-1]
            H 0 1
            T 0 1
            CX rec[-3] 0
            CX rec[-2] 1
            T 0 1
            M 0 1
        )");
        REQUIRE(narrow_out.trajectory_divergence().mid_circuit_active_measurements == 2);
    }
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
    // branches on every visible and hidden record.
    constexpr uint32_t kMaxFaults = 5;
    constexpr uint32_t kMaxTotalRecords = 12;
    uint32_t faults = 0;
    uint32_t records = 0;
    uint32_t total_records = num_qubits;
    uint32_t rotations = 0;
    const uint32_t lut1_first = below(2);
    const uint32_t e0 = below(4);
    const uint32_t e1 = (e0 + 1 + below(3)) % 4;
    std::string source = "CONTROL_TABLE[lut1](" + std::to_string(lut1_first) + ", " +
                         std::to_string(1 - lut1_first) + ")\nCONTROL_TABLE[lut2](" +
                         std::to_string(e0) + ", " + std::to_string(e1) + ", " +
                         std::to_string(below(4)) + ", " + std::to_string(below(4)) + ")\n";
    const auto record = [&] {
        return std::string(below(4) == 0 ? "!" : "") + "rec[-" +
               std::to_string(1 + below(records)) + "]";
    };
    const auto measure = [&] {
        if (total_records + 2 <= kMaxTotalRecords) {
            constexpr const char* kMeasurements[] = {"M ", "MX ", "MY ", "MR ", "MRX ", "M !"};
            const uint32_t choice = below(6);
            source += kMeasurements[choice] + qubit() + "\n";
            ++records;
            total_records += (choice == 3 || choice == 4) ? 2 : 1;
        } else {
            constexpr const char* kMeasurements[] = {"M ", "MX ", "MY ", "M !"};
            source += kMeasurements[below(4)] + qubit() + "\n";
            ++records;
            ++total_records;
        }
    };
    const auto conditioned = [&] {
        constexpr const char* kOneQubit[] = {"CX",      "CY",         "CZ",      "CS",
                                             "CS_DAG",  "CH",         "CSQRT_X", "CSQRT_X_DAG",
                                             "CSQRT_Y", "CSQRT_Y_DAG"};
        constexpr const char* kTwoQubit[] = {"CCX", "CCY", "CCZ", "CSWAP"};
        constexpr const char* kNonCliffordOne[] = {"CT", "CT_DAG", "CR_Z(0.31)", "CR_X(-0.19)"};
        constexpr char kPaulis[] = {'X', 'Y', 'Z'};
        if (t_gates && rotations < 4 && below(3) == 0) {
            ++rotations;
            switch (below(4)) {
                case 0:
                case 1:
                    source += std::string(kNonCliffordOne[below(4)]) + " " + record() + " " +
                              qubit() + "\n";
                    return;
                case 2:
                    if (num_qubits >= 3 && below(2) == 0) {
                        const uint32_t a = below(num_qubits);
                        const uint32_t b = (a + 1) % num_qubits;
                        const uint32_t c = (a + 2) % num_qubits;
                        source += std::string(below(2) == 0 ? "CCCZ " : "CCCX ") + record() + " " +
                                  std::to_string(a) + " " + std::to_string(b) + " " +
                                  std::to_string(c) + "\n";
                    } else {
                        source += "CCH " + record() + " " + distinct() + "\n";
                    }
                    return;
                default: {
                    const uint32_t a = below(num_qubits);
                    const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
                    const char* gate = below(2) == 0 ? "CTPP " : "CR_PAULI(0.23) ";
                    source += std::string(gate) + record() + " " + (below(3) == 0 ? "!" : "") +
                              kPaulis[below(3)] + std::to_string(a) + "*" + kPaulis[below(3)] +
                              std::to_string(b) + "\n";
                    return;
                }
            }
        }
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
                if (records > 0 && faults < kMaxFaults && total_records < kMaxTotalRecords) {
                    ++faults;
                    ++total_records;
                    source +=
                        "READOUT_NOISE(0.25) rec[-" + std::to_string(1 + below(records)) + "]\n";
                }
                break;
            case 6:
                if (records > 0 && total_records < kMaxTotalRecords) {
                    if (below(2) == 0) {
                        source += "MPARITY " + record();
                        for (uint32_t extra = below(3); extra > 0; --extra) {
                            source += " " + record();
                        }
                        source += "\n";
                        ++records;
                        ++total_records;
                    } else if (records >= 2 && total_records + 2 <= kMaxTotalRecords &&
                               below(2) == 0) {
                        const std::string first = record();
                        const std::string second = record();
                        source += "MCONTROL[lut2](2) " + first + " " + second + "\n";
                        records += 2;
                        total_records += 2;
                    } else {
                        source += "MCONTROL[lut1] " + record() + "\n";
                        ++records;
                        ++total_records;
                    }
                }
                break;
            case 7:
                if (below(2) == 0 && total_records < kMaxTotalRecords) {
                    source += "R " + qubit() + "\n";
                    ++total_records;
                    break;
                }
                [[fallthrough]];
            case 8:
                if (total_records < kMaxTotalRecords) {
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
    uint32_t table_controlled = 0;
};

// Checks the frame plan of a source against the dense oracle, from the traced
// HIR and from the HIR after the default passes.
SamplingPlan check_feed_forward(const std::string& source, FeedForwardCoverage& coverage) {
    const Circuit circuit = clifft::parse(source);
    const ExactPlanDistribution expected = compute_dense_circuit_distribution(circuit);
    HirModule hir = clifft::trace(circuit);
    SamplingPlan plan = sampling::plan_sampling(hir, {.runtime_frame = true});
    require_distributions_equal(expected, compute_exact_plan_distribution(plan));

    HirModule frame_hir = hir;
    default_hir_pass_manager(/*include_schedule=*/true, /*runtime_frame=*/true).run(frame_hir);
    require_distributions_equal(expected,
                                compute_exact_hir_distribution(frame_hir, {.runtime_frame = true}));

    default_hir_pass_manager().run(hir);
    require_distributions_equal(expected,
                                compute_exact_hir_distribution(hir, {.runtime_frame = true}));

    const bool framed = count_actions<ApplyConditionalClifford>(plan) != 0 ||
                        count_actions<RotateFramePauli>(plan) != 0;
    coverage.framed += framed;
    coverage.active += framed && plan.peak_active_width > 0;
    coverage.retired += count_actions<sampling::RetireFrame>(plan) != 0;
    coverage.released += count_actions<sampling::ReleaseFrameCoordinate>(plan) != 0;
    coverage.parity_controlled += framed && source.find("MPARITY") != std::string::npos;
    coverage.table_controlled += framed && source.find("MCONTROL") != std::string::npos;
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
        CAPTURE(coverage.framed, coverage.retired, coverage.parity_controlled,
                coverage.table_controlled);
        REQUIRE(coverage.framed >= 200);
        REQUIRE(coverage.retired >= 50);
        REQUIRE(coverage.parity_controlled >= 50);
        REQUIRE(coverage.table_controlled >= 50);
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
// requires both to follow its exact distribution. Returns whether the shared
// executor split into multiple trajectory groups.
bool require_sampling_follows(const SamplingPlan& plan, uint64_t seed) {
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
    uint32_t peak_groups = 0;
    for (uint32_t batch = 0; batch < kBatches; ++batch) {
        executor.run_batch(root, batch * kCapacity, kCapacity);
        REQUIRE(executor.surviving_shots() == kCapacity);
        splits += executor.num_splits();
        peak_groups = std::max(peak_groups, executor.peak_groups());
        for (uint32_t lane = 0; lane < kCapacity; ++lane) {
            uint64_t bits = 0;
            for (uint32_t record = 0; record < plan.num_visible_records; ++record) {
                bits |= uint64_t{executor.measurement(lane, record)} << record;
            }
            ++counts[bits];
        }
    }
    require_counts_follow(plan, counts, kShots);
    return splits > 0 || peak_groups > 1;
}

TEST_CASE("Sampled feed-forward circuits follow their exact distribution",
          "[conditioned][sampling]") {
    Xoshiro256PlusPlus rng(0x7061);
    uint32_t sampled = 0;
    uint32_t split_trials = 0;
    for (uint32_t trial = 0; sampled < 24; ++trial) {
        const std::string source = random_feed_forward_source(rng, 2 + trial % 3, trial % 2 == 1);
        CAPTURE(trial, source);
        const SamplingPlan plan = frame_plan(clifft::parse(source));
        if (count_actions<ApplyConditionalClifford>(plan) == 0 &&
            count_actions<RotateFramePauli>(plan) == 0) {
            continue;
        }
        ++sampled;
        split_trials += require_sampling_follows(plan, 7060 + 2 * trial) ? 1U : 0U;
    }
    // Unlike MPARITY, the planner keeps MCONTROL outputs as opaque symbols even
    // when their inputs are deterministic |0> measurements, so a few random
    // circuits emit conditional Cliffords that evaluate identically across shots.
    REQUIRE(split_trials >= 20);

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
    REQUIRE(require_sampling_follows(plan, 7200));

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
    REQUIRE(require_sampling_follows(reused_plan, 7300));
}

TEST_CASE(
    "Shared conditioned frame rotations preserve skipped tableaus and match independent shots",
    "[conditioned][sampling]") {
    const auto record_patterns = [](const sampling::SharingExecutor& executor,
                                    uint32_t num_records) {
        std::vector<uint64_t> patterns(executor.surviving_shots());
        for (uint32_t lane = 0; lane < patterns.size(); ++lane) {
            for (uint32_t record = 0; record < num_records; ++record) {
                patterns[lane] |= uint64_t{executor.measurement(lane, record)} << record;
            }
        }
        return patterns;
    };

    const auto check_against_independent = [&](const SamplingPlan& plan, uint64_t seed_base,
                                               uint32_t capacity = 193, uint32_t batches = 12) {
        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable, executable.has_postselection());
        const sampling::SharingKey key(executable);
        const auto make = [&](uint32_t initial_states, bool share,
                              const sampling::SharingKey* grouping = nullptr) {
            return sampling::SharingExecutor(
                executable, noise, checks, capacity, initial_states, share, grouping,
                sampling::kDefaultSharedWorkerStateBudget, sampling::BatchOutputMode::Rows);
        };
        sampling::SharingExecutor growing = make(1, true);
        sampling::SharingExecutor reserved = make(capacity, true);
        sampling::SharingExecutor keyed = make(1, true, &key);
        sampling::SharingExecutor independent = make(capacity, false);
        std::map<uint64_t, uint32_t> counts;
        uint64_t total_boundaries = 0;
        uint64_t total_splits = 0;
        for (uint32_t batch = 0; batch < batches; ++batch) {
            const SeedRoot root = seed_root_from_seed(seed_base + batch);
            growing.run_batch(root, 0, capacity);
            reserved.run_batch(root, 0, capacity);
            keyed.run_batch(root, 0, capacity);
            independent.run_batch(root, 0, capacity);
            total_boundaries += growing.storage_boundaries();
            total_splits += growing.num_splits();
            const auto expected = record_patterns(independent, plan.num_visible_records);
            REQUIRE(record_patterns(growing, plan.num_visible_records) == expected);
            REQUIRE(record_patterns(reserved, plan.num_visible_records) == expected);
            REQUIRE(record_patterns(keyed, plan.num_visible_records) == expected);
            if (!executable.has_postselection()) {
                for (uint64_t bits : expected) {
                    ++counts[bits];
                }
            }
        }
        if (!executable.has_postselection()) {
            require_counts_follow(plan, counts, capacity * batches);
        }
        return std::pair{total_boundaries, total_splits};
    };

    SECTION(
        "three-way split on a dormant promotion separates quiet and both signed firing groups") {
        // X_ERROR(0.4) 1 anticommutes with Z1 on dormant |0>, giving CR_Y(0.37)
        // a shot-dependent sign while rec[0] selects whether it fires; EXP_VAL X1
        // then takes three distinct values: 0 (quiet) and +/-sin(0.37 * pi).
        // On qubit 3, quiet lanes stay in |0> so M 3 is deterministically 0.
        const Circuit circuit = clifft::parse(
            "H 0\nM 0\nX_ERROR(0.4) 1\nCR_Y(0.37) rec[-1] 1\nEXP_VAL X1\nM 1\n"
            "H 2\nM 2\nCR_X(0.43) rec[-1] 3\nM 3\n");
        const SamplingPlan plan = frame_plan(circuit);
        REQUIRE(plan.peak_active_width == 1);
        REQUIRE(count_actions<sampling::RetireFrame>(plan) == 1);
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(plan));
        const auto [boundaries, splits] = check_against_independent(plan, 8100);
        REQUIRE(boundaries > 0);
        REQUIRE(splits > 0);

        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        sampling::SharingExecutor shared(executable, noise, checks, 256, 1, true, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
        shared.run_batch(seed_root_from_seed(8150), 0, 256);
        const double mag = std::sin(0.37 * std::numbers::pi);
        uint32_t exp_zero = 0;
        uint32_t exp_pos = 0;
        uint32_t exp_neg = 0;
        uint32_t quiet_q3 = 0;
        uint32_t fired_q3_ones = 0;
        for (uint32_t lane = 0; lane < 256; ++lane) {
            const double val = shared.exp_val(lane, 0);
            if (shared.measurement(lane, 0) == 0) {
                ++exp_zero;
                REQUIRE(std::abs(val) <= 1e-12);
            } else if (val > 0.0) {
                ++exp_pos;
                REQUIRE(std::abs(val - mag) <= 1e-12);
            } else {
                ++exp_neg;
                REQUIRE(std::abs(val + mag) <= 1e-12);
            }
            if (shared.measurement(lane, 2) == 0) {
                ++quiet_q3;
                REQUIRE(shared.measurement(lane, 3) == 0);
            } else {
                fired_q3_ones += shared.measurement(lane, 3);
            }
        }
        REQUIRE(exp_zero > 50);
        REQUIRE(exp_pos > 20);
        REQUIRE(exp_neg > 20);
        REQUIRE(quiet_q3 > 50);
        REQUIRE(fired_q3_ones > 10);
    }

    SECTION("prior conditioned Cliffords propagate tableau axis signs and shot row signs") {
        // CS_DAG before CR_X maps X1 to -Y1 in the tableau (axis_sign = true),
        // and two CS gates before CR_Y leave Z1 as a shot-dependent Pauli row
        // sign (shot_flips = true) without changing the unsigned tableau.
        for (const char* source : {
                 "H 0 1\nM 0\nCS_DAG rec[-1] 1\nCR_X(0.3) rec[-1] 1\nM 1\n",
                 "H 0 1\nM 0\nCS rec[-1] 1\nCS rec[-1] 1\nCR_Y(0.3) rec[-1] 1\nM 1\n",
             }) {
            CAPTURE(source);
            const Circuit circuit = clifft::parse(source);
            const SamplingPlan plan = frame_plan(circuit);
            require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                        compute_exact_plan_distribution(plan));
            const auto [boundaries, splits] = check_against_independent(plan, 8180);
            REQUIRE(splits > 0);
        }
    }

    SECTION("multiple groups sharing one tableau promote without disturbing quiet lanes") {
        // Unconditional R_X(0.29) 1 with Z_ERROR(0.5) 1 splits the batch into two
        // coefficient groups that still share one tableau. A conditioned promotion
        // on qubit 2 then forks that shared tableau once for both firing tails
        // (both when quiet lanes remain and when the condition always fires).
        for (const auto& [coin, capacity] :
             {std::pair{"H 0\nM 0\n", 193U}, std::pair{"X 0\nX_ERROR(0.02) 0\nM 0\n", 16U}}) {
            CAPTURE(coin);
            const Circuit circuit = clifft::parse(std::string(coin) +
                                                  "Z_ERROR(0.5) 1\nR_X(0.29) 1\n"
                                                  "Z_ERROR(0.45) 2\nCR_X(0.33) rec[-1] 2\n"
                                                  "CX 1 2\nMY 1\nM 2\n");
            const SamplingPlan plan = frame_plan(circuit);
            require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                        compute_exact_plan_distribution(plan));
            const auto [boundaries, splits] = check_against_independent(plan, 8200, capacity, 24);
            REQUIRE(splits > 0);
        }
    }

    SECTION("conditioned rotation on an already-active coordinate splits states without forking") {
        // Qubit 1 is promoted unconditionally; CR_Z(0.41) rec[-1] 1 acts on that
        // active coordinate without promoting, followed by frame expectation probes.
        const Circuit circuit = clifft::parse(
            "H 0 1\nT 1\nX_ERROR(0.35) 1\nM 0\n"
            "CR_Z(0.41) rec[-1] 1\n"
            "EXP_VAL X1 Y1 Z1\n"
            "H 1\nM 1\n");
        const SamplingPlan plan = frame_plan(circuit);
        REQUIRE(plan.peak_active_width == 1);
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(plan));

        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        sampling::SharingExecutor shared(executable, noise, checks, 128, 1, true, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
        sampling::SharingExecutor independent(executable, noise, checks, 128, 128, false, nullptr,
                                              sampling::kDefaultSharedWorkerStateBudget,
                                              sampling::BatchOutputMode::Rows);
        shared.run_batch(seed_root_from_seed(8300), 0, 128);
        independent.run_batch(seed_root_from_seed(8300), 0, 128);
        REQUIRE(shared.peak_groups() <= 4);
        REQUIRE(record_patterns(shared, plan.num_visible_records) ==
                record_patterns(independent, plan.num_visible_records));
        for (uint32_t lane = 0; lane < 128; ++lane) {
            for (uint32_t col = 0; col < 3; ++col) {
                REQUIRE(std::abs(shared.exp_val(lane, col) - independent.exp_val(lane, col)) <=
                        1e-12);
            }
        }
    }

    SECTION("quiet batches keep narrow state layout until a conditioned promotion fires") {
        const Circuit circuit = clifft::parse(
            "X_ERROR(0.05) 0\nM 0\n"
            "H 1 2 3 4\n"
            "CT rec[-1] 1\nCT rec[-1] 2\nCR_Z(0.31) rec[-1] 3\nCR_Z(-0.23) rec[-1] 4\n"
            "H 1 2 3 4\nM 1 2 3 4\n");
        const SamplingPlan plan = frame_plan(circuit);
        const sampling::ExecutablePlan executable(plan);
        REQUIRE(executable.initial_capacity_width() == 0);
        REQUIRE(executable.peak_active_width() == 4);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        constexpr uint32_t kLanes = 8;
        sampling::SharingExecutor reused(executable, noise, checks, kLanes, kLanes, true, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
        sampling::SharingExecutor independent(executable, noise, checks, kLanes, kLanes, false,
                                              nullptr, sampling::kDefaultSharedWorkerStateBudget,
                                              sampling::BatchOutputMode::Rows);
        const SeedRoot root = seed_root_from_seed(8400);
        uint32_t quiet_batches = 0;
        uint32_t fired_batches = 0;
        for (uint32_t batch = 0; batch < 120; ++batch) {
            reused.run_batch(root, batch * kLanes, kLanes);
            independent.run_batch(root, batch * kLanes, kLanes);
            const auto rows = record_patterns(reused, plan.num_visible_records);
            REQUIRE(rows == record_patterns(independent, plan.num_visible_records));
            const bool any_fired =
                std::ranges::any_of(rows, [](uint64_t bits) { return (bits & 1U) != 0; });
            quiet_batches += !any_fired;
            fired_batches += any_fired;
            REQUIRE(reused.state_layout_width() == (any_fired ? 4U : 0U));
        }
        REQUIRE(quiet_batches > 20);
        REQUIRE(fired_batches > 5);
    }

    SECTION("postselection and coordinate release with conditioned rotations") {
        Circuit circuit = clifft::parse(
            "H 0 1 2\nX_ERROR(0.25) 0\nM 0\n"
            "CT rec[-1] 1\nCR_Z(0.35) !rec[-1] 2\n"
            "H 2\nMR 2\n"
            "DETECTOR rec[-1]\n"
            "H 2\nCR_X(0.27) rec[-2] 2\nM 2\n"
            "H 1\nM 1\n");
        HirModule hir = clifft::trace(circuit);
        hir.postselection.mask = {1};
        const SamplingPlan plan = sampling::plan_sampling(
            hir, {.postselection_mask = hir.postselection.mask, .runtime_frame = true});
        REQUIRE(count_actions<sampling::ReleaseFrameCoordinate>(plan) >= 1);
        require_distributions_equal(
            compute_dense_circuit_distribution(
                circuit,
                sampling::SamplingPlanOptions{.postselection_mask = hir.postselection.mask}),
            compute_exact_plan_distribution(plan));
        check_against_independent(plan, 8500, 129, 10);
    }

    SECTION("compacting to syndrome outputs re-prepares frame rotation conditions") {
        // Dropping visible measurement records renumbers expression registers;
        // ExecuteFrameRotation::condition must be re-prepared onto the compact table.
        const Circuit circuit = clifft::parse(
            "MR 0\nMRX 0\nMRX 1\n"
            "CT rec[-1] 0\nCCH rec[-1] 0 1\n"
            "MX 0\nM 1\n"
            "DETECTOR rec[-4]\n"
            "OBSERVABLE_INCLUDE(0) rec[-1] rec[-5]\n");
        const SamplingPlan plan = frame_plan(circuit);
        const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
        require_distributions_equal(compute_dense_circuit_distribution(circuit), exact);
        std::array<double, 4> expected{};
        for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
            const size_t key =
                (entry.outcome.detectors & 1U) | ((entry.outcome.observables & 1U) << 1);
            expected[key] += entry.probability;
        }

        const sampling::ExecutablePlan executable(plan);
        const sampling::ExecutablePlan compact = executable.compact_outputs(
            sampling::SamplingOutputs{sampling::RecordOutputs::Syndromes},
            /*early_postselection=*/false, /*survivor_counts=*/false);
        constexpr uint32_t kCapacity = 500;
        constexpr uint32_t kBatches = 20;
        constexpr uint32_t kShots = kCapacity * kBatches;

        const sampling::PreparedBatchNoise noise(compact, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(compact);
        sampling::SharingExecutor shared(compact, noise, checks, kCapacity, 1, true, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
        std::array<uint32_t, 4> counts{};
        const SeedRoot root = seed_root_from_seed(8600);
        for (uint32_t batch = 0; batch < kBatches; ++batch) {
            shared.run_batch(root, batch * kCapacity, kCapacity);
            for (uint32_t lane = 0; lane < kCapacity; ++lane) {
                const size_t key = uint32_t{shared.detector(lane, 0)} |
                                   (uint32_t{shared.observable(lane, 0)} << 1);
                ++counts[key];
            }
        }
        for (size_t key = 0; key < 4; ++key) {
            CAPTURE(key, expected[key], counts[key]);
            const double sigma = std::sqrt(expected[key] * (1.0 - expected[key]) / kShots);
            REQUIRE(std::abs(double(counts[key]) / kShots - expected[key]) <= 6.0 * sigma + 1e-9);
        }
    }
}

TEST_CASE("Signed conditioned quarter turns skip false controls and share across axis signs",
          "[conditioned][sampling]") {
    const auto record_patterns = [](const sampling::SharingExecutor& executor,
                                    uint32_t num_records) {
        std::vector<uint64_t> rows(executor.surviving_shots(), 0);
        for (uint32_t lane = 0; lane < rows.size(); ++lane) {
            uint64_t bits = 0;
            for (uint32_t col = 0; col < num_records; ++col) {
                bits |= uint64_t{executor.measurement(lane, col)} << col;
            }
            rows[lane] = bits;
        }
        return rows;
    };

    const auto run_and_compare = [&](const std::string& source, uint64_t seed, uint32_t lanes,
                                     uint32_t max_expected_groups, uint64_t max_expected_splits,
                                     bool check_exact = true) {
        CAPTURE(source);
        const Circuit circuit = clifft::parse(source);
        const SamplingPlan plan = frame_plan(circuit);
        if (check_exact) {
            require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                        compute_exact_plan_distribution(plan));
        }
        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        sampling::SharingExecutor shared(executable, noise, checks, lanes, 1, true, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
        sampling::SharingExecutor independent(executable, noise, checks, lanes, lanes, false,
                                              nullptr, sampling::kDefaultSharedWorkerStateBudget,
                                              sampling::BatchOutputMode::Rows);
        const SeedRoot root = seed_root_from_seed(seed);
        shared.run_batch(root, 0, lanes);
        independent.run_batch(root, 0, lanes);
        REQUIRE(shared.peak_groups() <= max_expected_groups);
        REQUIRE(shared.num_splits() <= max_expected_splits);
        REQUIRE(record_patterns(shared, plan.num_visible_records) ==
                record_patterns(independent, plan.num_visible_records));
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            for (uint32_t col = 0; col < plan.num_exp_vals; ++col) {
                REQUIRE(std::abs(shared.exp_val(lane, col) - independent.exp_val(lane, col)) <=
                        1e-12);
            }
        }
        return record_patterns(shared, plan.num_visible_records);
    };

    SECTION("false control keeps shots in one group across both axis signs") {
        // Control is symbolic with probability 1e-9 (always false in this batch),
        // while the axis sign flips on ~half the shots.
        const auto rows = run_and_compare(
            "X_ERROR(1e-9) 0\nM 0\nH 1\nZ_ERROR(0.5) 1\nCSQRT_Y rec[-1] 1\nM 1", 9101, 256, 1, 0);
        REQUIRE(std::ranges::all_of(rows, [](uint64_t bits) { return (bits & 1U) == 0; }));
    }

    SECTION("true control keeps shots in one group across both axis signs") {
        // Control is symbolic with probability 1 - 1e-9 (always true in this batch),
        // while Z_ERROR(0.5) selects SQRT_Y (M 1 = 1) vs SQRT_Y_DAG (M 1 = 0).
        const auto rows = run_and_compare(
            "X_ERROR(0.999999999) 0\nM 0\nH 1\nZ_ERROR(0.5) 1\nCSQRT_Y rec[-1] 1\nM 1", 9102, 256,
            1, 0);
        uint32_t ones = 0;
        for (uint64_t bits : rows) {
            REQUIRE((bits & 1U) == 1);
            ones += static_cast<uint32_t>((bits >> 1) & 1U);
        }
        // Both signs were exercised and produced opposite measurement outcomes.
        REQUIRE(ones > 64);
        REQUIRE(ones < 192);
    }

    SECTION("mixed control and axis sign split only on the control") {
        const std::string source = "H 0 1\nM 0\nZ_ERROR(0.5) 1\nCSQRT_Y rec[-1] 1\nM 1";
        run_and_compare(source, 9103, 256, 2, 1);
        run_and_compare("H 0 1\nM 0\nZ_ERROR(0.5) 1\nCSQRT_Y !rec[-1] 1\nM 1", 9104, 256, 2, 1);
    }

    SECTION("commuting runs compose signed turns on distinct and repeated Paulis") {
        // Two distinct commuting signed turns sharing one control: 8 (control, sign1, sign2)
        // combinations stay in at most 2 groups.
        run_and_compare(
            "H 0 1 2\nM 0\nZ_ERROR(0.5) 1\nZ_ERROR(0.5) 2\n"
            "CSQRT_Y rec[-1] 1\nCSQRT_Y rec[-1] 2\nM 1 2",
            9105, 256, 2, 1);
        // Deterministic check on SharingExecutor directly (not just shared vs
        // independent, since both take prepare_clifford_run): when control
        // rec[0] fires, each target measurement is the complement of its sign.
        {
            const auto rows = run_and_compare(
                "MX 0 1 2\nH 3 4\nCZ rec[-2] 3 rec[-1] 4\n"
                "CSQRT_Y rec[-3] 3 rec[-3] 4\nM 3 4",
                9112, 256, 2, 1);
            uint32_t firing = 0;
            for (uint64_t bits : rows) {
                if ((bits & 1U) != 0) {
                    ++firing;
                    const uint64_t sign0 = (bits >> 1) & 1U;
                    const uint64_t sign1 = (bits >> 2) & 1U;
                    REQUIRE(((bits >> 3) & 1U) == (sign0 ^ 1U));
                    REQUIRE(((bits >> 4) & 1U) == (sign1 ^ 1U));
                }
            }
            REQUIRE(firing > 64);
        }
        // Repeated signed turns on the same Pauli with independent controls and opposite bases.
        run_and_compare(
            "H 0 1 2\nM 0 1\nZ_ERROR(0.5) 2\n"
            "CSQRT_Y rec[-2] 2\nCSQRT_Y rec[-1] 2\nM 2",
            9106, 256, 2, 1);
        run_and_compare(
            "H 0 1 2\nM 0 1\nZ_ERROR(0.5) 2\n"
            "CSQRT_Y rec[-2] 2\nCSQRT_Y_DAG rec[-1] 2\nM 2",
            9107, 256, 2, 1);
        run_and_compare(
            "H 0 1 2\nM 0 1\nZ_ERROR(0.5) 2\n"
            "CSQRT_Y rec[-2] 2\nZ_ERROR(0.5) 2\nCSQRT_Y_DAG rec[-1] 2\nM 2",
            9111, 256, 2, 1);
        // Deterministic check for repeated signed turns on the same Pauli:
        // when neither fires, M 4 == s1; when both fire, S_Y^dag X^s2 S_Y Z^s1 |+>
        // = Z^(s1 ^ s2) |+>, so H 4; M 4 == s1 ^ s2.
        {
            const auto rows = run_and_compare(
                "MX 0 1 2 3\nH 4\nCZ rec[-2] 4\nCSQRT_Y rec[-4] 4\n"
                "CX rec[-1] 4\nCSQRT_Y_DAG rec[-3] 4\nH 4\nM 4",
                9113, 256, 2, 1);
            uint32_t neither = 0;
            uint32_t both = 0;
            for (uint64_t bits : rows) {
                const uint64_t c1 = bits & 1U;
                const uint64_t c2 = (bits >> 1) & 1U;
                const uint64_t s1 = (bits >> 2) & 1U;
                const uint64_t s2 = (bits >> 3) & 1U;
                const uint64_t m = (bits >> 4) & 1U;
                if (c1 == 0 && c2 == 0) {
                    ++neither;
                    REQUIRE(m == s1);
                } else if (c1 == 1 && c2 == 1) {
                    ++both;
                    REQUIRE(m == (s1 ^ s2));
                }
            }
            REQUIRE(neither > 32);
            REQUIRE(both > 32);
        }
    }

    SECTION("non-commuting signed turns combine per-shot frame signs with axis signs") {
        // The second turn does not commute with the first, so it uses the mapped
        // path where shot_flips interacts with action.sign, followed by active T
        // and expectation probes.
        const std::string source =
            "H 0 1 2\nM 0 1\nZ_ERROR(0.5) 2\nCSQRT_Y rec[-2] 2\n"
            "X_ERROR(0.5) 2\nCSQRT_X rec[-1] 2\nEXP_VAL X2 Y2 Z2\nH 2\nM 2";
        run_and_compare(source, 9108, 256, 4, 3);
        const std::string with_t =
            "H 0 1 2\nM 0 1\nZ_ERROR(0.5) 2\nCSQRT_Y rec[-2] 2\n"
            "X_ERROR(0.5) 2\nCSQRT_X rec[-1] 2\nT 2\nEXP_VAL X2 Y2 Z2\nH 2\nM 2";
        run_and_compare(with_t, 9109, 256, 16, 15);
        // Deterministic check on the mapped path: when both controls fire,
        // S_X X^s2 S_Y Z^s1 |+> = S_X |1 ^ s1 ^ s2> has MY == s1 ^ s2.
        {
            const auto rows = run_and_compare(
                "MX 0 1 2 3\nH 4\nCZ rec[-2] 4\nCSQRT_Y rec[-4] 4\n"
                "CX rec[-1] 4\nCSQRT_X rec[-3] 4\nMY 4",
                9114, 256, 4, 3);
            uint32_t both = 0;
            for (uint64_t bits : rows) {
                const uint64_t c1 = bits & 1U;
                const uint64_t c2 = (bits >> 1) & 1U;
                const uint64_t s1 = (bits >> 2) & 1U;
                const uint64_t s2 = (bits >> 3) & 1U;
                if (c1 == 1 && c2 == 1) {
                    ++both;
                    REQUIRE(((bits >> 4) & 1U) == (s1 ^ s2));
                }
            }
            REQUIRE(both > 32);
        }
    }

    SECTION("axis-sign faults count toward divergence only when a frame rotation follows") {
        const std::string base =
            "MX 0\nH 1 2 3 4 5 6 7 8\nT 1 2 3 4 5 6 7 8\n"
            "Z_ERROR(0.5) 1 2 3 4 5 6 7 8\n"
            "CSQRT_Y rec[-1] 1 rec[-1] 2 rec[-1] 3 rec[-1] 4 "
            "rec[-1] 5 rec[-1] 6 rec[-1] 7 rec[-1] 8\n";
        const std::string without_later_t = base + "EXP_VAL Y1\n";
        const sampling::ExecutablePlan no_later(frame_plan(clifft::parse(without_later_t)));
        REQUIRE(no_later.trajectory_divergence().expected_sign_faults == 0.0);
        REQUIRE(no_later.frame_batch_capacity(8192) == 8192);
        run_and_compare(without_later_t, 9115, 256, 2, 1, /*check_exact=*/false);

        const std::string with_later_t = base + "T 1 2 3 4 5 6 7 8\nEXP_VAL Y1\n";
        const sampling::ExecutablePlan has_later(frame_plan(clifft::parse(with_later_t)));
        REQUIRE_THAT(has_later.trajectory_divergence().expected_sign_faults,
                     Catch::Matchers::WithinAbs(4.0, 1e-12));
        REQUIRE(has_later.frame_batch_capacity(8192) == 256);
    }

    SECTION("compacting to syndrome outputs preserves signed conditional Cliffords") {
        const Circuit circuit = clifft::parse(
            "H 0 1\nM 0\nZ_ERROR(0.5) 1\nCSQRT_Y rec[-1] 1\nM 1\n"
            "DETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n");
        const SamplingPlan plan = frame_plan(circuit);
        const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
        require_distributions_equal(compute_dense_circuit_distribution(circuit), exact);
        std::array<double, 4> expected{};
        for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
            const size_t key =
                (entry.outcome.detectors & 1U) | ((entry.outcome.observables & 1U) << 1);
            expected[key] += entry.probability;
        }
        const sampling::ExecutablePlan executable(plan);
        const sampling::ExecutablePlan compact = executable.compact_outputs(
            sampling::SamplingOutputs{sampling::RecordOutputs::Syndromes},
            /*early_postselection=*/false, /*survivor_counts=*/false);
        const sampling::PreparedBatchNoise noise(compact, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(compact);
        constexpr uint32_t kCapacity = 256;
        constexpr uint32_t kBatches = 40;
        constexpr uint32_t kShots = kCapacity * kBatches;
        sampling::SharingExecutor shared(compact, noise, checks, kCapacity, 1, true, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
        std::array<uint32_t, 4> counts{};
        const SeedRoot root = seed_root_from_seed(9110);
        for (uint32_t batch = 0; batch < kBatches; ++batch) {
            shared.run_batch(root, batch * kCapacity, kCapacity);
            REQUIRE(shared.peak_groups() <= 2);
            for (uint32_t lane = 0; lane < kCapacity; ++lane) {
                const size_t key = uint32_t{shared.detector(lane, 0)} |
                                   (uint32_t{shared.observable(lane, 0)} << 1);
                ++counts[key];
            }
        }
        for (size_t key = 0; key < 4; ++key) {
            CAPTURE(key, expected[key], counts[key]);
            const double sigma = std::sqrt(expected[key] * (1.0 - expected[key]) / kShots);
            REQUIRE(std::abs(double(counts[key]) / kShots - expected[key]) <= 6.0 * sigma + 1e-9);
        }
    }
}

}  // namespace
}  // namespace clifft::test
