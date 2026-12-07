// Front-End unit tests
//
// Tests the trace() function which converts Circuit -> HirModule
// Key invariant: Clifford gates are absorbed, T gates emit HeisenbergOps
// with correctly rewound Pauli masks.

#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/util/hir_introspection.h"
#include "clifft/util/numeric.h"

#include "reference_clifford.h"
#include "test_helpers.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

using namespace clifft;
using clifft::test::ReferencePauli;
using clifft::test::ReferenceTableau;
using clifft::test::X;
using clifft::test::Z;

TEST_CASE("Front-End records origins for readout and correlated noise sites", "[frontend]") {
    const std::string reset = GENERATE("MR", "MRX", "MRY");
    const auto circuit = parse("REPEAT 2 {\nPAULI_CHANNEL_1(0,0,0) 0\n" + reset +
                               " !0\nREADOUT_NOISE(0.2) rec[-1]\n}\n"
                               "E(0.1) X0\nELSE_CORRELATED_ERROR(0.2) Y0");
    REQUIRE(circuit.nodes[0].source_line == circuit.nodes[3].source_line);
    const auto hir = trace(circuit);
    REQUIRE(hir.noise_sites.size() == 3);
    CHECK(hir.noise_sites[0].source_node == 0);
    CHECK(hir.noise_sites[1].source_node == 3);
    CHECK(hir.noise_sites[2].source_node == 6);
    CHECK(hir.noise_sites[0].channels.empty());
    CHECK(hir.noise_sites[1].channels.empty());
    // The inverted measure-reset is carried by the Clifford frame, so only
    // the explicit READOUT_NOISE instructions create readout sites.
    REQUIRE(hir.readout_noise.size() == 2);
    CHECK(hir.readout_noise[0].source_node == 2);
    CHECK(hir.readout_noise[1].source_node == 5);
    const auto copy = hir;
    CHECK(copy.noise_sites == hir.noise_sites);
    CHECK(copy.readout_noise == hir.readout_noise);
}

// Reference channel masks for the noise tests. These are 2-qubit circuits,
// so the low uint64_t word captures the full mask; comparisons go through
// operator==(MaskView, uint64_t) in test_helpers.h.
struct NoiseChannelMasks {
    uint64_t destab_mask;
    uint64_t stab_mask;
    double prob;
};

static std::string make_pauli_channel3_args(size_t nonzero_idx, double prob) {
    std::string args;
    for (size_t k = 0; k < 63; ++k) {
        if (!args.empty()) {
            args += ", ";
        }
        args += std::to_string(k == nonzero_idx ? prob : 0.0);
    }
    return args;
}

static NoiseChannelMasks rewind_pauli_reference(const ReferenceTableau& rewinder,
                                                ReferencePauli pauli, double prob) {
    pauli.set_sign(false);
    const ReferencePauli rewound = rewinder.apply(pauli);
    uint64_t x = 0;
    uint64_t z = 0;
    for (uint32_t q = 0; q < rewound.num_qubits(); ++q) {
        x |= static_cast<uint64_t>(rewound.x(q)) << q;
        z |= static_cast<uint64_t>(rewound.z(q)) << q;
    }
    return {x, z, prob};
}

static void set_reference_pauli(ReferencePauli& pauli, uint32_t qubit, int pauli_type) {
    pauli.set_pauli(qubit, pauli_type == 1 || pauli_type == 2, pauli_type == 2 || pauli_type == 3);
}

TEST_CASE("Frontend: identity circuit produces empty HIR", "[frontend]") {
    auto circuit = parse("TICK");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 0);
    REQUIRE(hir.num_qubits == 0);
}

TEST_CASE("Frontend: pure Clifford circuit produces empty HIR", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        S 0
        CX 0 1
        H 1
    )");
    auto hir = trace(circuit);

    // All Cliffords absorbed - no HIR ops
    REQUIRE(hir.num_ops() == 0);
    REQUIRE(hir.num_qubits == 2);
}

TEST_CASE("Frontend: single T gate on qubit 0", "[frontend]") {
    auto circuit = parse("T 0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);

    // Without any Cliffords, rewound Z0 is just Z0
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);   // No X
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(0));  // Z on qubit 0
    REQUIRE(hir.sign(hir.ops[0]) == false);
}

TEST_CASE("Frontend: H then T - rewound Z becomes X", "[frontend]") {
    // "H 0; T 0" should emit HIR with mask corresponding to +X axis
    auto circuit = parse(R"(
        H 0
        T 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);

    // After H, the Z observable is conjugated to X
    // So the T gate's rewound Z is X on qubit 0
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));  // X on qubit 0
    REQUIRE(hir.stab_mask(hir.ops[0]) == 0);       // No Z
    REQUIRE(hir.sign(hir.ops[0]) == false);
}

TEST_CASE("Frontend: H; S; T rewinds Z to X because S commutes with Z", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        S 0
        T 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);

    // S commutes with Z, so rewound Z after H;S is still X
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));  // X on qubit 0
    REQUIRE(hir.stab_mask(hir.ops[0]) == 0);       // No Z
}

TEST_CASE("Frontend: T_DAG gate", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        T_DAG 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);
    REQUIRE(hir.ops[0].is_dagger() == true);       // T_dag, not T
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));  // X on qubit 0
}

TEST_CASE("Frontend: multiple T gates on different qubits", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        H 1
        T 0 1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);

    // T on qubit 0: rewound Z is X0
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));  // X on qubit 0
    REQUIRE(hir.stab_mask(hir.ops[0]) == 0);

    // T on qubit 1: rewound Z is X1
    REQUIRE(hir.ops[1].op_type() == OpType::T_GATE);
    REQUIRE(hir.destab_mask(hir.ops[1]) == X(1));  // X on qubit 1
    REQUIRE(hir.stab_mask(hir.ops[1]) == 0);
}

TEST_CASE("Frontend: SPP gates are absorbed as signed Clifford products", "[frontend]") {
    struct RotationCase {
        const char* source;
        const char* reference;
    };
    const RotationCase cases[] = {
        {"SPP X0*Y1*Z2", "H 0\nH_YZ 1\nCX 1 0\nCX 2 0\nS 0\nCX 2 0\nCX 1 0\nH_YZ 1\nH 0"},
        {"SPP_DAG !X0", "SQRT_X 0"},
    };

    for (const auto& test_case : cases) {
        CAPTURE(test_case.source);
        const HirModule hir = trace(parse(test_case.source));
        const HirModule reference = trace(parse(test_case.reference));

        CHECK(hir.ops.empty());
        CHECK(hir.pauli_masks.size() == 0);
        REQUIRE(hir.final_tableau.has_value());
        REQUIRE(reference.final_tableau.has_value());
        CHECK(*hir.final_tableau == *reference.final_tableau);
    }
}

TEST_CASE("Frontend: TPP emits one T gate per product", "[frontend]") {
    auto hir = trace(parse("H 0\nTPP X0*Z1 Y2"));

    REQUIRE(hir.num_ops() == 2);
    CHECK(hir.ops[0].op_type() == OpType::T_GATE);
    CHECK(hir.destab_mask(hir.ops[0]) == 0);
    CHECK(hir.stab_mask(hir.ops[0]) == (Z(0) | Z(1)));
    CHECK(!hir.ops[0].is_dagger());
    CHECK(hir.ops[1].op_type() == OpType::T_GATE);
    CHECK(hir.destab_mask(hir.ops[1]) == X(2));
    CHECK(hir.stab_mask(hir.ops[1]) == Z(2));
    CHECK(!hir.ops[1].is_dagger());
}

TEST_CASE("Frontend: TPP inversion is stored on the Pauli sign", "[frontend]") {
    auto hir = trace(parse("TPP !Z0\nTPP_DAG !Z1"));

    REQUIRE(hir.num_ops() == 2);
    CHECK(!hir.ops[0].is_dagger());
    CHECK(hir.ops[1].is_dagger());
    CHECK(hir.sign(hir.ops[0]));
    CHECK(hir.sign(hir.ops[1]));
}

TEST_CASE("Frontend: TPP rewinding preserves a negative Pauli sign", "[frontend]") {
    auto hir = trace(parse("X 0\nTPP Z0"));

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::T_GATE);
    CHECK(hir.sign(hir.ops[0]));
}

TEST_CASE("Frontend: CX entangles qubits - T sees multi-qubit Pauli", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        CX 0 1
        T 1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);

    // After H 0; CX 0 1:
    // Z1 rewound = (CX H)_dag Z1 (CX H) = H_dag CX_dag Z1 CX H = H_dag (Z0 Z1) H = X0 Z1
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));  // X on qubit 0
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(1));    // Z on qubit 1
}

TEST_CASE("Frontend: Z-basis measurement", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        M 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);

    // After H, Z0 is conjugated to X0
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));  // X on qubit 0
    REQUIRE(hir.stab_mask(hir.ops[0]) == 0);
    REQUIRE(hir.ops[0].meas_record_idx() == MeasRecordIdx{0});
}

TEST_CASE("Frontend: X-basis measurement", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        MX 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);

    // MX measures X observable
    // After H, X0 is conjugated to Z0
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(0));  // Z on qubit 0
}

TEST_CASE("Frontend: reset R as first-class operation", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        R 0
    )");
    auto hir = trace(circuit);

    // R decomposes into hidden MEASURE + CONDITIONAL with absolute index
    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[0].is_hidden());  // Hidden measurement for reset
    REQUIRE(hir.ops[0].meas_record_idx() ==
            MeasRecordIdx{0});  // Hidden index starts at num_measurements=0
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[1].controlling_meas() == ControllingMeasIdx{0});  // References the hidden meas
    REQUIRE(hir.num_measurements == 0);  // R has no visible measurement
    REQUIRE(hir.num_hidden_measurements == 1);
}

TEST_CASE("Frontend: MR as first-class operation", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        MR 0
    )");
    auto hir = trace(circuit);

    // MR produces a visible MEASURE followed by CONDITIONAL with absolute index
    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[0].meas_record_idx() == MeasRecordIdx{0});
    REQUIRE(!hir.ops[0].is_hidden());  // MR has visible measurement
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[1].controlling_meas() == ControllingMeasIdx{0});
    REQUIRE(hir.num_measurements == 1);
    REQUIRE(hir.num_hidden_measurements == 0);
}

TEST_CASE("Frontend: MRX as first-class operation", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        MRX 0
    )");
    auto hir = trace(circuit);

    // MRX produces a visible MEASURE followed by CONDITIONAL with absolute index
    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(!hir.ops[0].is_hidden());  // MRX has visible measurement
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[1].controlling_meas() == ControllingMeasIdx{0});
    REQUIRE(hir.num_measurements == 1);
    REQUIRE(hir.num_hidden_measurements == 0);
}

TEST_CASE("Frontend: mixed visible and hidden measurement index layout", "[frontend]") {
    // M 0 -> visible meas_idx=0
    // R 1 -> hidden meas_idx=2 (starts at num_measurements), conditional refs 2
    // MR 2 -> visible meas_idx=1, conditional refs 1
    // Layout: [0,num_measurements) visible, [num_measurements,..) hidden
    auto circuit = parse(R"(
        M 0
        R 1
        MR 2
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_measurements == 2);         // M and MR are visible
    REQUIRE(hir.num_hidden_measurements == 1);  // R contributes one hidden

    // Op 0: M 0 -> visible, meas_idx=0
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(!hir.ops[0].is_hidden());
    REQUIRE(hir.ops[0].meas_record_idx() == MeasRecordIdx{0});

    // Op 1: hidden MEASURE from R 1 -> meas_idx=2 (first hidden slot)
    REQUIRE(hir.ops[1].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[1].is_hidden());
    REQUIRE(hir.ops[1].meas_record_idx() == MeasRecordIdx{2});

    // Op 2: CONDITIONAL_PAULI from R 1 -> references hidden meas_idx=2
    REQUIRE(hir.ops[2].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[2].controlling_meas() == ControllingMeasIdx{2});

    // Op 3: MR 2 -> visible, meas_idx=1
    REQUIRE(hir.ops[3].op_type() == OpType::MEASURE);
    REQUIRE(!hir.ops[3].is_hidden());
    REQUIRE(hir.ops[3].meas_record_idx() == MeasRecordIdx{1});

    // Op 4: CONDITIONAL_PAULI from MR 2 -> references visible meas_idx=1
    REQUIRE(hir.ops[4].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[4].controlling_meas() == ControllingMeasIdx{1});

    REQUIRE(hir.num_ops() == 5);
}

TEST_CASE("Frontend: measurement record indexing", "[frontend]") {
    auto circuit = parse(R"(
        M 0
        M 1
        M 2
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 3);
    REQUIRE(hir.ops[0].meas_record_idx() == MeasRecordIdx{0});
    REQUIRE(hir.ops[1].meas_record_idx() == MeasRecordIdx{1});
    REQUIRE(hir.ops[2].meas_record_idx() == MeasRecordIdx{2});
}

TEST_CASE("Frontend: MPP single Pauli product", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        H 1
        MPP X0*X1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);

    // MPP X0*X1 measures the X0tensorX1 observable
    // After H on both qubits, X is conjugated to Z
    // So rewound X0*X1 = Z0*Z1
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);            // No X
    REQUIRE(hir.stab_mask(hir.ops[0]) == (Z(0) | Z(1)));  // Z on qubits 0 and 1
}

TEST_CASE("Frontend: MPP Z product", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        CX 0 1
        MPP Z0*Z1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);

    // After H 0; CX 0 1:
    // Z0 rewound = X0
    // Z1 rewound = X0 Z1
    // Product Z0*Z1 = X0 * (X0 Z1) = Z1 (X0 cancels)
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(1));  // Just Z1
}

// =============================================================================
// EXP_VAL tests
// =============================================================================

TEST_CASE("Frontend: EXP_VAL single Z product - no Cliffords", "[frontend][exp_val]") {
    auto circuit = parse("EXP_VAL Z0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::EXP_VAL);
    REQUIRE(hir.ops[0].exp_val_idx() == ExpValIdx{0});
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(0));
    REQUIRE(hir.num_exp_vals == 1);
}

TEST_CASE("Frontend: EXP_VAL X after Hadamard rewinds to Z", "[frontend][exp_val]") {
    auto circuit = parse(R"(
        H 0
        EXP_VAL X0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::EXP_VAL);
    // After H, X0 is conjugated to Z0
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(0));
}

TEST_CASE("Frontend: EXP_VAL multi-qubit product with Cliffords", "[frontend][exp_val]") {
    auto circuit = parse(R"(
        H 0
        H 1
        EXP_VAL X0*X1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::EXP_VAL);
    // After H on both qubits, X is conjugated to Z
    REQUIRE(hir.destab_mask(hir.ops[0]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[0]) == (Z(0) | Z(1)));
}

TEST_CASE("Frontend: EXP_VAL multiple products get consecutive indices", "[frontend][exp_val]") {
    auto circuit = parse(R"(
        EXP_VAL X0
        EXP_VAL Z0*Z1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::EXP_VAL);
    REQUIRE(hir.ops[0].exp_val_idx() == ExpValIdx{0});
    REQUIRE(hir.ops[1].op_type() == OpType::EXP_VAL);
    REQUIRE(hir.ops[1].exp_val_idx() == ExpValIdx{1});
    REQUIRE(hir.num_exp_vals == 2);
}

TEST_CASE("Frontend: EXP_VAL single instruction with multiple products", "[frontend][exp_val]") {
    auto circuit = parse("EXP_VAL X0 Z1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.num_exp_vals == 2);

    REQUIRE(hir.ops[0].op_type() == OpType::EXP_VAL);
    REQUIRE(hir.ops[0].exp_val_idx() == ExpValIdx{0});
    REQUIRE(hir.destab_mask(hir.ops[0]) == X(0));
    REQUIRE(hir.stab_mask(hir.ops[0]) == 0);

    REQUIRE(hir.ops[1].op_type() == OpType::EXP_VAL);
    REQUIRE(hir.ops[1].exp_val_idx() == ExpValIdx{1});
    REQUIRE(hir.destab_mask(hir.ops[1]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[1]) == Z(1));
}

TEST_CASE("Frontend: EXP_VAL does not affect measurement indices", "[frontend][exp_val]") {
    auto circuit = parse(R"(
        M 0
        EXP_VAL X0
        M 1
    )");
    auto hir = trace(circuit);

    // Two measurements and one EXP_VAL
    REQUIRE(hir.num_measurements == 2);
    REQUIRE(hir.num_exp_vals == 1);

    // Find the ops by type
    size_t meas_count = 0;
    size_t exp_val_count = 0;
    for (const auto& op : hir.ops) {
        if (op.op_type() == OpType::MEASURE) {
            if (meas_count == 0) {
                REQUIRE(op.meas_record_idx() == MeasRecordIdx{0});
            } else {
                REQUIRE(op.meas_record_idx() == MeasRecordIdx{1});
            }
            ++meas_count;
        } else if (op.op_type() == OpType::EXP_VAL) {
            REQUIRE(op.exp_val_idx() == ExpValIdx{0});
            ++exp_val_count;
        }
    }
    REQUIRE(meas_count == 2);
    REQUIRE(exp_val_count == 1);
}

TEST_CASE("Frontend: EXP_VAL source map entries preserved", "[frontend][exp_val]") {
    auto circuit = parse(R"(
        EXP_VAL Z0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.source_map.size() == hir.num_ops());
    REQUIRE(!hir.source_map[0].empty());
}

TEST_CASE("Frontend: EXP_VAL multi-product source map entries preserved", "[frontend][exp_val]") {
    auto circuit = parse("EXP_VAL X0 Z1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.source_map.size() == hir.num_ops());
    REQUIRE(hir.source_map[0] == std::vector<uint32_t>{1});
    REQUIRE(hir.source_map[1] == std::vector<uint32_t>{1});
}

TEST_CASE("Frontend: EXP_VAL rewind matches MPP rewind", "[frontend][exp_val]") {
    // Same Pauli product through the same Clifford circuit should yield
    // the same rewound masks whether it's MPP or EXP_VAL
    auto circuit_mpp = parse(R"(
        H 0
        CX 0 1
        MPP X0*Z1
    )");
    auto hir_mpp = trace(circuit_mpp);

    auto circuit_ev = parse(R"(
        H 0
        CX 0 1
        EXP_VAL X0*Z1
    )");
    auto hir_ev = trace(circuit_ev);

    REQUIRE(hir_mpp.num_ops() == 1);
    REQUIRE(hir_ev.num_ops() == 1);
    REQUIRE(hir_mpp.destab_mask(hir_mpp.ops[0]) == hir_ev.destab_mask(hir_ev.ops[0]));
    REQUIRE(hir_mpp.stab_mask(hir_mpp.ops[0]) == hir_ev.stab_mask(hir_ev.ops[0]));
    REQUIRE(hir_mpp.sign(hir_mpp.ops[0]) == hir_ev.sign(hir_ev.ops[0]));
}

TEST_CASE("Frontend: EXP_VAL inversion parity flips sign", "[frontend][exp_val]") {
    Circuit circuit;
    circuit.num_qubits = 2;
    circuit.num_exp_vals = 1;
    circuit.nodes.push_back(
        {GateType::EXP_VAL,
         {Target::pauli(0, Target::kPauliX).inverted(), Target::pauli(1, Target::kPauliY)},
         {},
         1});

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::EXP_VAL);
    REQUIRE(hir.destab_mask(hir.ops[0]) == (X(0) | X(1)));
    REQUIRE(hir.stab_mask(hir.ops[0]) == Z(1));
    REQUIRE(hir.sign(hir.ops[0]));
}

TEST_CASE("Frontend: accepts circuits above the old fixed mask width", "[frontend]") {
    // Circuits above 128 used to throw at trace(). With
    // runtime-width Pauli mask storage, trace() accepts widths up to the
    // frontend qubit ceiling (65536).
    Circuit circuit;
    circuit.num_qubits = 129;
    REQUIRE_NOTHROW(trace(circuit));
}

TEST_CASE("Frontend: noise channels on a wide register match dense rewinding",
          "[frontend][noise][high_qubit]") {
    // Entangle qubits in four different mask words so every rewound
    // generator spans several words, then check each stored channel against
    // the product rewound through the dense tableau.
    const auto circuit = parse(R"(
        H 3 150
        S 70
        CX 3 70 150 199 70 150
        CZ 3 199
        H 70
        DEPOLARIZE1(0.03) 199
        DEPOLARIZE2(0.15) 3 150
        DEPOLARIZE3(0.63) 3 70 199
    )");
    const HirModule hir = trace(circuit);
    REQUIRE(hir.num_qubits == 200);
    REQUIRE(hir.noise_sites.size() == 3);
    const Tableau inverse = hir.final_tableau->inverse();

    const std::vector<std::vector<uint32_t>> site_qubits = {{199}, {3, 150}, {3, 70, 199}};
    for (size_t site = 0; site < site_qubits.size(); ++site) {
        const std::vector<uint32_t>& qubits = site_qubits[site];
        const auto& channels = hir.noise_sites[site].channels;
        REQUIRE(channels.size() == (size_t{1} << (2 * qubits.size())) - 1);
        size_t multi_word_channels = 0;

        // Channels enumerate one Pauli per qubit (I, X, Y, Z) with the first
        // qubit most significant, skipping the all-identity product.
        for (size_t code = 1; code <= channels.size(); ++code) {
            CAPTURE(site, code);
            PauliString product(hir.num_qubits);
            for (size_t i = 0; i < qubits.size(); ++i) {
                const size_t pauli = (code >> (2 * (qubits.size() - 1 - i))) & 3;
                product.set_pauli(qubits[i], pauli == 1 || pauli == 2, pauli == 2 || pauli == 3);
            }
            const PauliString expected = inverse.apply(product.view());
            const PauliMaskView stored = hir.noise_channel_masks.at(channels[code - 1].mask);
            REQUIRE(stored.x() == expected.x());
            REQUIRE(stored.z() == expected.z());
            REQUIRE_FALSE(stored.sign());
            // Exactly the nonzero words of the dense product are stored.
            REQUIRE(same_body(stored, PauliMask(expected.x(), expected.z(), false)));
            multi_word_channels += stored.words().size() > 1;
        }
        REQUIRE(multi_word_channels > 0);
    }
}

TEST_CASE("Frontend: rejects circuits above the qubit ceiling", "[frontend]") {
    Circuit circuit;
    circuit.num_qubits = 65537;
    REQUIRE_THROWS_AS(trace(circuit), std::runtime_error);
}

TEST_CASE("Frontend: high-qubit Pauli bits survive the runtime-arena round trip",
          "[frontend][high_qubit]") {
    // Trace a circuit with Paulis on qubits 150 and 199 -- a fixed-width
    // 128-bit scratch buffer anywhere in the trace path would silently
    // drop these bits before they reach the arena.

    const uint32_t kHigh = 150;
    REQUIRE(kHigh > 128);

    auto circuit = parse(R"(
        H 150
        T 150
        H 199
        M 199
    )");
    circuit.num_qubits = 200;
    circuit.num_measurements = 1;

    auto hir = trace(circuit);

    // T 150 after H 150: rewound Z on q150 becomes X on q150.
    REQUIRE(hir.ops.size() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::T_GATE);
    REQUIRE(hir.destab_mask(hir.ops[0]).bit_get(kHigh));
    REQUIRE(hir.pauli_masks.num_words() == 200 / 64 + 1);
    // The mask stores the one word that holds q150, not the register width.
    REQUIRE(hir.mask_view(hir.ops[0]).words().size() == 1);

    // M 199 after H 199: rewound Z on q199 becomes X on q199.
    REQUIRE(hir.ops[1].op_type() == OpType::MEASURE);
    REQUIRE(hir.destab_mask(hir.ops[1]).bit_get(199));
}

TEST_CASE("Frontend: T count tracking", "[frontend]") {
    auto circuit = parse(R"(
        H 0
        T 0
        T 1
        T_DAG 2
        M 0
    )");
    auto hir = trace(circuit);

    // 3 T/T_dag gates + 1 measurement
    REQUIRE(hir.num_ops() == 4);
    REQUIRE(hir.num_t_gates() == 3);
}

// =============================================================================
// Classical Control Tests
// =============================================================================

TEST_CASE("Frontend: classical feedback sees un-collapsed tableau", "[frontend][classical]") {
    // With Clifford Frame Determinism, the AOT tableau never collapses.
    // After H 0, inv_state.xs[0] = Z_0 (H swaps X<->Z). The CX rec[-1] 0
    // extracts the rewound X from the un-collapsed tableau.
    auto circuit = parse(R"(
        H 0
        M 0
        CX rec[-1] 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);

    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[1].controlling_meas() == ControllingMeasIdx{0});

    // Un-collapsed tableau after H: xs[0] = Z_0
    REQUIRE(hir.destab_mask(hir.ops[1]) == 0);
    REQUIRE(hir.stab_mask(hir.ops[1]) == Z(0));
}

TEST_CASE("Frontend: classical feedback on entangled qubits", "[frontend][classical]") {
    // With Clifford Frame Determinism the AOT frame never collapses.
    // After H 0; CX 0 1, inv_state.zs[1] = X_0 * Z_1 (un-collapsed).
    auto circuit = parse(R"(
        H 0
        CX 0 1
        M 0
        CZ rec[-1] 1
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[1].controlling_meas() == ControllingMeasIdx{0});

    // Un-collapsed: rewound Z_1 through H 0; CX 0 1 gives X_0 * Z_1
    REQUIRE(hir.destab_mask(hir.ops[1]) == X(0));
    REQUIRE(hir.stab_mask(hir.ops[1]) == Z(1));
}

TEST_CASE("Frontend: multiple resets in sequence", "[frontend][classical]") {
    // Multiple resets with Clifford Frame Determinism: the AOT frame never
    // collapses, so the tableau remains un-collapsed throughout.
    auto circuit = parse(R"(
        H 0
        H 1
        R 0
        R 1
        T 0 1
    )");
    auto hir = trace(circuit);

    // Each R decomposes into MEASURE + CONDITIONAL, then T 0, T 1
    REQUIRE(hir.num_ops() == 6);

    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);            // R 0 measure
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);  // R 0 correction
    REQUIRE(hir.ops[2].op_type() == OpType::MEASURE);            // R 1 measure
    REQUIRE(hir.ops[3].op_type() == OpType::CONDITIONAL_PAULI);  // R 1 correction
    REQUIRE(hir.ops[4].op_type() == OpType::T_GATE);             // T 0
    REQUIRE(hir.ops[5].op_type() == OpType::T_GATE);             // T 1

    // Without collapse, the tableau after H still maps Z_0 -> X_0, Z_1 -> X_1.
    // The T gates see the un-collapsed rewound Pauli.
    REQUIRE(hir.destab_mask(hir.ops[4]) == X(0));
    REQUIRE(hir.stab_mask(hir.ops[4]) == 0);
    REQUIRE(hir.destab_mask(hir.ops[5]) == X(1));
    REQUIRE(hir.stab_mask(hir.ops[5]) == 0);
}

TEST_CASE("Frontend: deterministic measurement with outcome 1 preserves the sign",
          "[frontend][regression]") {
    // X flips |0> to |1>, so the rewound measurement has negative sign.
    auto circuit = parse(R"(
        X 0
        M 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.sign(hir.ops[0]));
}

TEST_CASE("Frontend: deterministic MX measurement with outcome 1", "[frontend][regression]") {
    // H;X|0> = H|1> = |->, so the rewound X measurement has negative sign.
    auto circuit = parse(R"(
        X 0
        H 0
        MX 0
    )");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.sign(hir.ops[0]));
}

TEST_CASE("Frontend: broadcast classical feedback accepts two record targets",
          "[frontend][regression]") {
    // Test that classical feedback loop handles multiple pairs
    // Manually construct circuit with broadcast CX feedback
    Circuit circuit;
    circuit.num_qubits = 2;
    circuit.num_measurements = 2;

    // H 0; H 1
    circuit.nodes.push_back({GateType::H, {Target::qubit(0)}, {0.0}});
    circuit.nodes.push_back({GateType::H, {Target::qubit(1)}, {0.0}});

    // M 0; M 1
    circuit.nodes.push_back({GateType::M, {Target::qubit(0)}, {0.0}});
    circuit.nodes.push_back({GateType::M, {Target::qubit(1)}, {0.0}});

    // CX rec[-2] 0 rec[-1] 1 (broadcast form)
    AstNode cx_node;
    cx_node.gate = GateType::CX;
    cx_node.targets.push_back(Target::rec(0));  // rec[-2] -> absolute 0
    cx_node.targets.push_back(Target::qubit(0));
    cx_node.targets.push_back(Target::rec(1));  // rec[-1] -> absolute 1
    cx_node.targets.push_back(Target::qubit(1));
    circuit.nodes.push_back(cx_node);

    auto hir = trace(circuit);

    // M 0, M 1, CX rec[-2] 0, CX rec[-1] 1
    REQUIRE(hir.num_ops() == 4);

    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[0].meas_record_idx() == MeasRecordIdx{0});

    REQUIRE(hir.ops[1].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[1].meas_record_idx() == MeasRecordIdx{1});

    // Both conditional paulis should be emitted
    REQUIRE(hir.ops[2].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[2].controlling_meas() == ControllingMeasIdx{0});

    REQUIRE(hir.ops[3].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[3].controlling_meas() == ControllingMeasIdx{1});
}

TEST_CASE("Frontend: CY classical feedback applies Y", "[frontend]") {
    const HirModule hir = trace(parse("M 1\nCY rec[-1] 0"));
    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[1].op_type() == OpType::CONDITIONAL_PAULI);
    REQUIRE(hir.ops[1].controlling_meas() == ControllingMeasIdx{0});
    REQUIRE(format_pauli_mask(hir.mask_view(hir.ops[1])) == "+Y0");
}

TEST_CASE("Frontend: record feedback on another two-qubit gate throws", "[frontend]") {
    // The parser lowers conditioned gates, so only a hand-built circuit can
    // carry a record on a gate without a feedback form.
    Circuit circuit;
    circuit.num_qubits = 1;
    circuit.num_measurements = 1;
    circuit.nodes.push_back({GateType::M, {Target::qubit(0)}, {}});
    circuit.nodes.push_back({GateType::SWAP, {Target::rec(0), Target::qubit(0)}, {}});
    REQUIRE_THROWS_AS(trace(circuit), std::runtime_error);
}

// =============================================================================
// Noise and QEC Emission Tests
// =============================================================================

TEST_CASE("Frontend: DEPOLARIZE1 produces 3 rewound channels", "[frontend][noise]") {
    // DEPOLARIZE1(p) on a single qubit should produce 3 NoiseChannels (X, Y, Z)
    // each with probability p/3.
    Circuit circuit;
    circuit.num_qubits = 1;

    AstNode dep1;
    dep1.gate = GateType::DEPOLARIZE1;
    dep1.args = {0.03};  // Total error probability
    dep1.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(dep1);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::NOISE);

    auto site_idx = hir.ops[0].noise_site_idx();
    REQUIRE(static_cast<uint32_t>(site_idx) == 0);
    REQUIRE(hir.noise_sites.size() == 1);

    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 3);

    // Each channel should have probability p/3 = 0.01
    for (const auto& ch : site.channels) {
        REQUIRE(ch.prob == Catch::Approx(0.01));
    }
}

TEST_CASE("Frontend: X_ERROR produces single channel", "[frontend][noise]") {
    Circuit circuit;
    circuit.num_qubits = 1;

    AstNode x_err;
    x_err.gate = GateType::X_ERROR;
    x_err.args = {0.001};
    x_err.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(x_err);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::NOISE);

    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 1);
    REQUIRE(site.channels[0].prob == Catch::Approx(0.001));

    // X on qubit 0 at t=0 (identity tableau): destab=1, stab=0
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).x() == 1);
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).z() == 0);
}

TEST_CASE("Frontend: Z_ERROR produces single channel", "[frontend][noise]") {
    Circuit circuit;
    circuit.num_qubits = 1;

    AstNode z_err;
    z_err.gate = GateType::Z_ERROR;
    z_err.args = {0.002};
    z_err.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(z_err);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 1);
    REQUIRE(site.channels[0].prob == Catch::Approx(0.002));

    // Z on qubit 0 at t=0: destab=0, stab=1
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).x() == 0);
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).z() == 1);
}

TEST_CASE("Frontend: Y_ERROR produces single channel", "[frontend][noise]") {
    Circuit circuit;
    circuit.num_qubits = 1;

    AstNode y_err;
    y_err.gate = GateType::Y_ERROR;
    y_err.args = {0.003};
    y_err.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(y_err);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 1);
    REQUIRE(site.channels[0].prob == Catch::Approx(0.003));

    // Y = iXZ on qubit 0 at t=0: destab=1, stab=1
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).x() == 1);
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).z() == 1);
}

TEST_CASE("Frontend: DEPOLARIZE2 produces 15 channels", "[frontend][noise]") {
    // DEPOLARIZE2(p) on qubits 0,1 should produce 15 channels (all non-II Paulis)
    Circuit circuit;
    circuit.num_qubits = 2;

    AstNode dep2;
    dep2.gate = GateType::DEPOLARIZE2;
    dep2.args = {0.15};  // Total error probability
    dep2.targets.push_back(Target::qubit(0));
    dep2.targets.push_back(Target::qubit(1));
    circuit.nodes.push_back(dep2);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::NOISE);

    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 15);
    CHECK(site.total_probability == 0.15);

    // Each channel should have probability p/15 = 0.01
    for (const auto& ch : site.channels) {
        REQUIRE(ch.prob == Catch::Approx(0.01));
    }
}

TEST_CASE("Frontend: DEPOLARIZE3 produces 63 channels", "[frontend][noise]") {
    auto circuit = parse("DEPOLARIZE3(0.63) 0 1 2");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::NOISE);
    REQUIRE(hir.noise_sites.size() == 1);
    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 63);
    CHECK(site.total_probability == 0.63);

    for (const auto& ch : site.channels) {
        CHECK(ch.prob == Catch::Approx(0.01));
    }

    auto first = hir.noise_channel_masks.at(site.channels[0].mask);
    CHECK(first.x() == 4);
    CHECK(first.z() == 0);

    auto last = hir.noise_channel_masks.at(site.channels.back().mask);
    CHECK(last.x() == 0);
    CHECK(last.z() == 7);
}

TEST_CASE("Frontend: noise rewinding through H gate", "[frontend][noise]") {
    // H 0, X_ERROR 0
    // X after H becomes Z (at t=0, the error manifests as Z)
    Circuit circuit;
    circuit.num_qubits = 1;

    AstNode h;
    h.gate = GateType::H;
    h.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(h);

    AstNode x_err;
    x_err.gate = GateType::X_ERROR;
    x_err.args = {0.01};
    x_err.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(x_err);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 1);

    // X after H = Z at t=0: destab=0, stab=1
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).x() == 0);
    REQUIRE(hir.noise_channel_masks.at(site.channels[0].mask).z() == 1);
}

TEST_CASE("Frontend: Y_ERROR rewinds through entangling Cliffords", "[frontend][noise]") {
    auto circuit = parse("H 0\nCX 0 1\nY_ERROR(0.02) 1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::NOISE);
    REQUIRE(hir.noise_sites.size() == 1);
    REQUIRE(hir.noise_sites[0].channels.size() == 1);

    ReferenceTableau rewinder(2);
    rewinder.append_cx(0, 1);
    rewinder.append_h(0);
    ReferencePauli pauli(2);
    set_reference_pauli(pauli, 1, 2);
    const auto expected = rewind_pauli_reference(rewinder, pauli, 0.02);

    const auto& actual = hir.noise_sites[0].channels[0];
    CHECK(hir.noise_channel_masks.at(actual.mask).x() == expected.destab_mask);
    CHECK(hir.noise_channel_masks.at(actual.mask).z() == expected.stab_mask);
    CHECK(actual.prob == Catch::Approx(expected.prob));
}

TEST_CASE("Frontend: DEPOLARIZE2 rewinds through entangling Cliffords", "[frontend][noise]") {
    auto circuit = parse("H 0\nCX 0 1\nDEPOLARIZE2(0.15) 0 1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.ops[0].op_type() == OpType::NOISE);
    REQUIRE(hir.noise_sites.size() == 1);
    REQUIRE(hir.noise_sites[0].channels.size() == 15);

    ReferenceTableau rewinder(2);
    rewinder.append_cx(0, 1);
    rewinder.append_h(0);

    double channel_prob = 0.15 / 15.0;
    std::vector<NoiseChannelMasks> expected;
    for (int p1 = 0; p1 <= 3; ++p1) {
        for (int p2 = 0; p2 <= 3; ++p2) {
            if (p1 == 0 && p2 == 0)
                continue;
            ReferencePauli pauli(2);
            set_reference_pauli(pauli, 0, p1);
            set_reference_pauli(pauli, 1, p2);
            expected.push_back(rewind_pauli_reference(rewinder, pauli, channel_prob));
        }
    }

    const auto& actual_site = hir.noise_sites[0];
    REQUIRE(actual_site.channels.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        auto av = hir.noise_channel_masks.at(actual_site.channels[i].mask);
        CHECK(av.x() == expected[i].destab_mask);
        CHECK(av.z() == expected[i].stab_mask);
        CHECK(actual_site.channels[i].prob == Catch::Approx(expected[i].prob));
    }
}

TEST_CASE("Frontend: READOUT_NOISE emission", "[frontend][noise]") {
    // Manually construct a circuit with READOUT_NOISE
    // (normally parser decomposes M(p) into M + READOUT_NOISE)
    Circuit circuit;
    circuit.num_qubits = 1;
    circuit.num_measurements = 1;

    // First, a measurement
    AstNode m;
    m.gate = GateType::M;
    m.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(m);

    // Then readout noise on that measurement
    AstNode rn;
    rn.gate = GateType::READOUT_NOISE;
    rn.args = {0.005};
    rn.targets.push_back(Target::rec(0));  // Absolute index 0
    circuit.nodes.push_back(rn);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[0].op_type() == OpType::MEASURE);
    REQUIRE(hir.ops[1].op_type() == OpType::READOUT_NOISE);

    // Verify the readout noise index points to correct entry
    REQUIRE(static_cast<uint32_t>(hir.ops[1].readout_noise_idx()) == 0);
    REQUIRE(hir.readout_noise.size() == 1);
    REQUIRE(hir.readout_noise[0].meas_idx == 0);
    REQUIRE(hir.readout_noise[0].prob_zero_to_one == Catch::Approx(0.005));
    REQUIRE(hir.readout_noise[0].prob_one_to_zero == Catch::Approx(0.005));
}

TEST_CASE("Frontend: DETECTOR emission", "[frontend][qec]") {
    // M 0, M 1, DETECTOR rec[-1] rec[-2]
    Circuit circuit;
    circuit.num_qubits = 2;
    circuit.num_measurements = 2;
    circuit.num_detectors = 1;

    AstNode m0, m1;
    m0.gate = GateType::M;
    m0.targets.push_back(Target::qubit(0));
    m1.gate = GateType::M;
    m1.targets.push_back(Target::qubit(1));
    circuit.nodes.push_back(m0);
    circuit.nodes.push_back(m1);

    AstNode det;
    det.gate = GateType::DETECTOR;
    det.targets.push_back(Target::rec(1));  // rec[-1] -> absolute 1
    det.targets.push_back(Target::rec(0));  // rec[-2] -> absolute 0
    circuit.nodes.push_back(det);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 3);
    REQUIRE(hir.ops[2].op_type() == OpType::DETECTOR);

    // Verify the detector index points to correct target list
    REQUIRE(static_cast<uint32_t>(hir.ops[2].detector_idx()) == 0);
    REQUIRE(hir.detector_targets.size() == 1);
    REQUIRE(hir.detector_targets[0].size() == 2);
    REQUIRE(hir.detector_targets[0][0] == 1);  // rec[-1]
    REQUIRE(hir.detector_targets[0][1] == 0);  // rec[-2]
    REQUIRE(hir.num_detectors == 1);
}

TEST_CASE("Frontend: OBSERVABLE_INCLUDE emission", "[frontend][qec]") {
    // M 0, OBSERVABLE_INCLUDE(0) rec[-1]
    Circuit circuit;
    circuit.num_qubits = 1;
    circuit.num_measurements = 1;
    circuit.num_observables = 1;

    AstNode m;
    m.gate = GateType::M;
    m.targets.push_back(Target::qubit(0));
    circuit.nodes.push_back(m);

    AstNode obs;
    obs.gate = GateType::OBSERVABLE_INCLUDE;
    obs.args = {0};                         // Observable index
    obs.targets.push_back(Target::rec(0));  // rec[-1] -> absolute 0
    circuit.nodes.push_back(obs);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.ops[1].op_type() == OpType::OBSERVABLE);

    auto obs_idx = hir.ops[1].observable_idx();
    REQUIRE(static_cast<uint32_t>(obs_idx) == 0);

    REQUIRE(hir.observable_targets.size() == 1);
    REQUIRE(hir.observable_targets[0].size() == 1);
    REQUIRE(hir.observable_targets[0][0] == 0);
    REQUIRE(hir.num_observables == 1);
}

TEST_CASE("Frontend: multiple OBSERVABLE_INCLUDE accumulate", "[frontend][qec]") {
    // M 0 1, OBSERVABLE_INCLUDE(0) rec[-2], OBSERVABLE_INCLUDE(0) rec[-1]
    Circuit circuit;
    circuit.num_qubits = 2;
    circuit.num_measurements = 2;
    circuit.num_observables = 1;

    AstNode m;
    m.gate = GateType::M;
    m.targets.push_back(Target::qubit(0));
    m.targets.push_back(Target::qubit(1));
    circuit.nodes.push_back(m);

    AstNode obs1;
    obs1.gate = GateType::OBSERVABLE_INCLUDE;
    obs1.args = {0};
    obs1.targets.push_back(Target::rec(0));  // rec[-2] -> absolute 0
    circuit.nodes.push_back(obs1);

    AstNode obs2;
    obs2.gate = GateType::OBSERVABLE_INCLUDE;
    obs2.args = {0};
    obs2.targets.push_back(Target::rec(1));  // rec[-1] -> absolute 1
    circuit.nodes.push_back(obs2);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 4);  // 2 measurements + 2 observable includes
    REQUIRE(hir.ops[2].op_type() == OpType::OBSERVABLE);
    REQUIRE(hir.ops[3].op_type() == OpType::OBSERVABLE);

    // Both should reference observable 0
    REQUIRE(static_cast<uint32_t>(hir.ops[2].observable_idx()) == 0);
    REQUIRE(static_cast<uint32_t>(hir.ops[3].observable_idx()) == 0);

    // Each has its own target list
    REQUIRE(hir.observable_targets.size() == 2);
    REQUIRE(hir.observable_targets[0][0] == 0);
    REQUIRE(hir.observable_targets[1][0] == 1);
}

TEST_CASE("Frontend: noise broadcasting", "[frontend][noise]") {
    // X_ERROR(0.01) 0 1 2 should produce 3 separate noise sites
    Circuit circuit;
    circuit.num_qubits = 3;

    AstNode x_err;
    x_err.gate = GateType::X_ERROR;
    x_err.args = {0.01};
    x_err.targets.push_back(Target::qubit(0));
    x_err.targets.push_back(Target::qubit(1));
    x_err.targets.push_back(Target::qubit(2));
    circuit.nodes.push_back(x_err);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 3);
    REQUIRE(hir.noise_sites.size() == 3);

    // Each site should have X error on its respective qubit
    // Qubit 0: destab=1, Qubit 1: destab=2, Qubit 2: destab=4
    REQUIRE(hir.noise_channel_masks.at(hir.noise_sites[0].channels[0].mask).x() == 1);
    REQUIRE(hir.noise_channel_masks.at(hir.noise_sites[1].channels[0].mask).x() == 2);
    REQUIRE(hir.noise_channel_masks.at(hir.noise_sites[2].channels[0].mask).x() == 4);
}

TEST_CASE("Frontend: DEPOLARIZE2 broadcasting", "[frontend][noise]") {
    // DEPOLARIZE2(0.15) 0 1 2 3 should produce 2 separate noise sites
    Circuit circuit;
    circuit.num_qubits = 4;

    AstNode dep2;
    dep2.gate = GateType::DEPOLARIZE2;
    dep2.args = {0.15};
    dep2.targets.push_back(Target::qubit(0));
    dep2.targets.push_back(Target::qubit(1));
    dep2.targets.push_back(Target::qubit(2));
    dep2.targets.push_back(Target::qubit(3));
    circuit.nodes.push_back(dep2);

    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 2);
    REQUIRE(hir.noise_sites.size() == 2);

    // Each site should have 15 channels
    REQUIRE(hir.noise_sites[0].channels.size() == 15);
    REQUIRE(hir.noise_sites[1].channels.size() == 15);
}

TEST_CASE("Frontend: DEPOLARIZE1 after Clifford produces 3 rewound masks", "[frontend][noise]") {
    // A pure Clifford circuit with DEPOLARIZE1 0 produces an HIR NOISE node
    // pointing to a NoiseSite of exactly 3 rewound Pauli masks.
    auto circuit = parse("H 0\nCX 0 1\nDEPOLARIZE1(0.01) 0");

    auto hir = trace(circuit);

    // Should have exactly one NOISE op
    size_t noise_count = 0;
    for (const auto& op : hir.ops) {
        if (op.op_type() == OpType::NOISE) {
            noise_count++;
            auto idx = op.noise_site_idx();
            const auto& site = hir.noise_sites[static_cast<uint32_t>(idx)];
            // Exactly 3 Pauli masks (X, Y, Z)
            REQUIRE(site.channels.size() == 3);
        }
    }
    REQUIRE(noise_count == 1);
}

TEST_CASE("Frontend: full QEC circuit with noise and detectors",
          "[frontend][noise][qec][integration]") {
    // A simple QEC-like circuit with noise and detectors
    const char* circuit_text = R"(
        R 0 1
        H 0
        CX 0 1
        DEPOLARIZE2(0.001) 0 1
        M 0 1
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    )";

    auto circuit = parse(circuit_text);
    auto hir = trace(circuit);

    // Count operation types
    size_t noise_ops = 0, visible_measure_ops = 0, hidden_measure_ops = 0;
    size_t detector_ops = 0, observable_ops = 0;
    size_t reset_ops = 0;

    for (const auto& op : hir.ops) {
        switch (op.op_type()) {
            case OpType::NOISE:
                noise_ops++;
                break;
            case OpType::MEASURE:
                if (op.is_hidden()) {
                    hidden_measure_ops++;
                } else {
                    visible_measure_ops++;
                }
                break;
            case OpType::CONDITIONAL_PAULI:
                reset_ops++;  // Count conditionals as "reset ops" for this test
                break;
            case OpType::DETECTOR:
                detector_ops++;
                break;
            case OpType::OBSERVABLE:
                observable_ops++;
                break;
            default:
                break;
        }
    }

    // R 0, R 1 produce 2 hidden measurements
    // M 0 1 produces 2 visible measurements
    REQUIRE(visible_measure_ops == 2);
    REQUIRE(hidden_measure_ops == 2);
    // 2 resets from R 0 1 (conditional corrections)
    REQUIRE(reset_ops == 2);
    // 1 DEPOLARIZE2 -> 1 noise site with 15 channels
    REQUIRE(noise_ops == 1);
    REQUIRE(hir.noise_sites[0].channels.size() == 15);
    // 1 DETECTOR
    REQUIRE(detector_ops == 1);
    // 1 OBSERVABLE_INCLUDE
    REQUIRE(observable_ops == 1);

    REQUIRE(hir.num_detectors == 1);
    REQUIRE(hir.num_observables == 1);
}

// --- MPAD and measurement inversion ---

TEST_CASE("Frontend: MPAD emits zero-weight measurements", "[frontend]") {
    auto circuit = parse("MPAD 1 0 1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 3);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(hir.ops[i].op_type() == OpType::MEASURE);
        CHECK(hir.destab_mask(hir.ops[i]) == 0);
        CHECK(hir.stab_mask(hir.ops[i]) == 0);
    }
    CHECK(hir.sign(hir.ops[0]) == true);   // MPAD 1
    CHECK(hir.sign(hir.ops[1]) == false);  // MPAD 0
    CHECK(hir.sign(hir.ops[2]) == true);   // MPAD 1
}

TEST_CASE("Frontend: inverted M flips sign", "[frontend]") {
    // M !0 on a fresh qubit in |0> state: rewound Z is just Z0 with sign=false.
    // Inversion flips it to sign=true.
    auto circuit = parse("M !0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::MEASURE);
    CHECK(hir.sign(hir.ops[0]) == true);
}

TEST_CASE("Frontend: non-inverted M has sign false on fresh qubit", "[frontend]") {
    auto circuit = parse("M 0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::MEASURE);
    CHECK(hir.sign(hir.ops[0]) == false);
}

TEST_CASE("Frontend: alias ZCX produces same HIR as CX", "[frontend]") {
    auto hir_cx = trace(parse("CX 0 1\nM 0 1"));
    auto hir_zcx = trace(parse("ZCX 0 1\nM 0 1"));

    REQUIRE(hir_cx.num_ops() > 0);
    REQUIRE(hir_cx.num_ops() == hir_zcx.num_ops());
    for (size_t i = 0; i < hir_cx.num_ops(); ++i) {
        CHECK(hir_cx.destab_mask(hir_cx.ops[i]) == hir_zcx.destab_mask(hir_zcx.ops[i]));
        CHECK(hir_cx.stab_mask(hir_cx.ops[i]) == hir_zcx.stab_mask(hir_zcx.ops[i]));
    }
}

TEST_CASE("Frontend: I gate produces empty HIR", "[frontend]") {
    auto circuit = parse("I 0\nI 1\nI 2");
    auto hir = trace(circuit);
    CHECK(hir.num_ops() == 0);
}

// --- Clifford Expansion ---

TEST_CASE("Frontend: expanded Cliffords are fully absorbed into tableau", "[frontend]") {
    auto circuit = parse("ISWAP 0 1\nC_XYZ 0\nSQRT_XX 0 1\nSWAP 0 1");
    auto hir = trace(circuit);
    CHECK(hir.num_ops() == 0);
}

TEST_CASE("Frontend: SQRT_X and SQRT_X_DAG cancel", "[frontend]") {
    auto circuit = parse("SQRT_X 0\nSQRT_X_DAG 0\nM 0");
    auto hir = trace(circuit);
    // Only measurement op remains (the Cliffords cancel)
    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::MEASURE);
}

// --- Multi-Parameter Noise ---

TEST_CASE("Frontend: PAULI_CHANNEL_1 emits noise with correct channel count", "[frontend]") {
    // PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0 -> 3 channels (X, Y, Z)
    auto circuit = parse("PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::NOISE);
    REQUIRE(hir.noise_sites.size() == 1);
    CHECK(hir.noise_sites[0].channels.size() == 3);
    CHECK(hir.noise_sites[0].total_probability == Catch::Approx(0.6));
    CHECK(hir.noise_sites[0].channels[0].prob == Catch::Approx(0.1));
    CHECK(hir.noise_sites[0].channels[1].prob == Catch::Approx(0.2));
    CHECK(hir.noise_sites[0].channels[2].prob == Catch::Approx(0.3));
}

TEST_CASE("Frontend: PAULI_CHANNEL_1 skips zero-probability channels", "[frontend]") {
    // Only X has nonzero prob -> 1 channel
    auto circuit = parse("PAULI_CHANNEL_1(0.1, 0.0, 0.0) 0");
    auto hir = trace(circuit);

    REQUIRE(hir.noise_sites.size() == 1);
    CHECK(hir.noise_sites[0].channels.size() == 1);
    CHECK(hir.noise_sites[0].channels[0].prob == Catch::Approx(0.1));
}

TEST_CASE("Frontend: PAULI_CHANNEL_2 emits noise with up to 15 channels", "[frontend]") {
    auto circuit = parse(
        "PAULI_CHANNEL_2(0.01, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, "
        "0.0, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.04) 0 1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.noise_sites.size() == 1);
    // 4 nonzero channels: IX(0.01), XI(0.02), ZI(0.03), ZZ(0.04)
    CHECK(hir.noise_sites[0].channels.size() == 4);
}

TEST_CASE("Frontend: PAULI_CHANNEL_3 emits selected channels", "[frontend]") {
    auto circuit = parse("PAULI_CHANNEL_3(" + make_pauli_channel3_args(62, 0.07) + ") 0 1 2");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.noise_sites.size() == 1);
    REQUIRE(hir.noise_sites[0].channels.size() == 1);
    CHECK(hir.noise_sites[0].channels[0].prob == Catch::Approx(0.07));

    auto mask = hir.noise_channel_masks.at(hir.noise_sites[0].channels[0].mask);
    CHECK(mask.x() == 0);
    CHECK(mask.z() == 7);
}

TEST_CASE("Frontend: correlated error emits one noise channel", "[frontend][noise]") {
    auto circuit = parse("E(0.25) X0 Z1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::NOISE);
    REQUIRE(hir.noise_sites.size() == 1);

    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 1);
    CHECK(site.channels[0].prob == Catch::Approx(0.25));

    auto mask = hir.noise_channel_masks.at(site.channels[0].mask);
    CHECK(mask.x() == 1);
    CHECK(mask.z() == 2);
}

TEST_CASE("Frontend: correlated error chain is one noise site", "[frontend][noise]") {
    auto circuit = parse(
        "E(0.2) X0\n"
        "ELSE_CORRELATED_ERROR(0.25) Z1\n"
        "ELSE_CORRELATED_ERROR(0.3333333333333333) X0 Z1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::NOISE);
    REQUIRE(hir.noise_sites.size() == 1);

    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 3);
    CHECK(site.channels[0].prob == Catch::Approx(0.2));
    CHECK(site.channels[1].prob == Catch::Approx(0.2));
    CHECK(site.channels[2].prob == Catch::Approx(0.2));

    auto first = hir.noise_channel_masks.at(site.channels[0].mask);
    CHECK(first.x() == 1);
    CHECK(first.z() == 0);

    auto second = hir.noise_channel_masks.at(site.channels[1].mask);
    CHECK(second.x() == 0);
    CHECK(second.z() == 2);

    auto third = hir.noise_channel_masks.at(site.channels[2].mask);
    CHECK(third.x() == 1);
    CHECK(third.z() == 2);
}

TEST_CASE("Frontend: correlated identity link consumes chain probability", "[frontend][noise]") {
    auto circuit = parse("E(0.5) X0 X0\nELSE_CORRELATED_ERROR(1.0) X0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    REQUIRE(hir.noise_sites.size() == 1);
    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 1);
    CHECK(site.channels[0].prob == Catch::Approx(0.5));

    auto mask = hir.noise_channel_masks.at(site.channels[0].mask);
    CHECK(mask.x() == 1);
    CHECK(mask.z() == 0);
}

TEST_CASE("Frontend: correlated chain total is clamped to one", "[frontend][noise]") {
    // Folded sequentially in round-to-nearest double arithmetic, these links
    // sum one ulp above one even though the chain is exhaustive.
    auto circuit = parse(
        "E(0.08) X0\n"
        "ELSE_CORRELATED_ERROR(0.45) Z0\n"
        "ELSE_CORRELATED_ERROR(1) X1");
    auto hir = trace(circuit);

    REQUIRE(hir.noise_sites.size() == 1);
    const auto& site = hir.noise_sites[0];
    REQUIRE(site.channels.size() == 3);
    CHECK(site.channels[0].prob == Catch::Approx(0.08));
    CHECK(site.channels[1].prob == Catch::Approx(0.414));
    CHECK(site.channels[2].prob == Catch::Approx(0.506));
    CHECK(site.total_probability == 1.0);
}

TEST_CASE("Frontend: stray else correlated error is rejected", "[frontend][noise]") {
    Circuit circuit;
    circuit.num_qubits = 1;
    circuit.nodes.push_back(
        {GateType::ELSE_CORRELATED_ERROR, {Target::pauli(0, Target::kPauliX)}, {0.1}, 1});

    REQUIRE_THROWS_AS(trace(circuit), std::runtime_error);
}

// =============================================================================
// Phase rotation tracing tests
// =============================================================================

TEST_CASE("Frontend: R_Z emits PHASE_ROTATION", "[frontend][rotation]") {
    auto circuit = parse("R_Z(0.375) 0");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(hir.ops[0].alpha() == Catch::Approx(0.375));
}

TEST_CASE("Tracing uses the same T tolerance for ordinary and conditioned rotations",
          "[frontend][rotation][conditioned]") {
    for (const auto& [literal, expected] : {
             std::pair{"2.2499999999991", 0.25},
             std::pair{"1.7500000000009", -0.25},
             std::pair{"-0.2499999999989", -0.2499999999989},
             std::pair{"0.2500000000011", 0.2500000000011},
         }) {
        CAPTURE(literal);
        const auto hir = trace(
            parse(std::string("MX 0\nR_X(") + literal + ") 1\nCR_X(" + literal + ") rec[-1] 1"));
        REQUIRE(hir.num_ops() == 3);
        if (std::abs(expected) == 0.25) {
            REQUIRE(hir.ops[1].op_type() == OpType::T_GATE);
            CHECK(hir.ops[1].is_dagger() == (expected < 0));
        } else {
            REQUIRE(hir.ops[1].op_type() == OpType::PHASE_ROTATION);
            CHECK(hir.ops[1].alpha() == expected);
        }
        CHECK(hir.conditional_rotation_angle(hir.ops[2]) == expected);
    }
}

TEST_CASE("Tracing reduces ordinary and conditioned rotation angles modulo four half turns",
          "[frontend][rotation][conditioned]") {
    for (const auto& [literal, expected] : {
             std::pair{"4.125", 0.125},
             std::pair{"-4.375", -0.375},
             std::pair{"2.125", -1.875},
             std::pair{"562949953421312.125", 0.125},
         }) {
        CAPTURE(literal);
        const auto hir = trace(
            parse(std::string("MX 0\nR_Z(") + literal + ") 1\nCR_Z(" + literal + ") rec[-1] 1"));
        REQUIRE(hir.num_ops() == 3);
        REQUIRE(hir.ops[1].op_type() == OpType::PHASE_ROTATION);
        CHECK(hir.ops[1].alpha() == expected);
        CHECK(hir.conditional_rotation_angle(hir.ops[2]) == expected);
    }
}

TEST_CASE("Frontend: non-Clifford R_X and R_Y emit rotations", "[frontend][rotation]") {
    for (const char* source : {"R_X(0.3) 0", "R_Y(0.3) 0"}) {
        CAPTURE(source);
        auto hir = trace(parse(source));

        REQUIRE(hir.num_ops() == 1);
        CHECK(hir.ops[0].op_type() == OpType::PHASE_ROTATION);
        CHECK(hir.ops[0].alpha() == Catch::Approx(0.3));
        CHECK(hir.pauli_masks.size() == 1);
    }
}

TEST_CASE("Frontend: U3 absorbs exact Clifford components", "[frontend][rotation]") {
    auto circuit = parse("U3(0.5, 0.25, 0.125) 0");
    auto hir = trace(circuit);

    // U3 = R_Z(phi) * R_Y(theta) * R_Z(lambda). The R_Y(0.5)
    // component is absorbed, leaving lambda and phi as rotations.
    REQUIRE(hir.num_ops() == 2);
    CHECK(hir.pauli_masks.size() == 2);
    // lambda=0.125 first, then phi=0.25
    REQUIRE(hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(hir.ops[0].alpha() == Catch::Approx(0.125));
    REQUIRE(hir.ops[1].op_type() == OpType::T_GATE);
    CHECK_FALSE(hir.ops[1].is_dagger());
}

TEST_CASE("Frontend: U3 absorbs components within the Clifford tolerance", "[frontend][rotation]") {
    constexpr double delta = 0.5 * kRotationCanonicalizationTolerance;
    Circuit circuit;
    circuit.num_qubits = 1;
    circuit.nodes.push_back(
        {GateType::U3, {Target::qubit(0)}, {0.5 + delta, -1.0 - delta, 1.5 - delta}, 1});
    const auto hir = trace(circuit);
    const auto reference = trace(parse("U3(0.5, -1.0, 1.5) 0"));

    CHECK(hir.num_ops() == 0);
    CHECK(hir.pauli_masks.size() == 0);
    REQUIRE(hir.final_tableau.has_value());
    REQUIRE(reference.final_tableau.has_value());
    CHECK(*hir.final_tableau == *reference.final_tableau);
}

TEST_CASE("Frontend: exact Clifford axis rotations match named gates", "[frontend][rotation]") {
    struct AxisCase {
        const char* axis;
        const char* sqrt_gate;
        const char* pauli_gate;
        const char* sqrt_dag_gate;
    };
    const AxisCase axes[] = {
        {"X", "SQRT_X", "X", "SQRT_X_DAG"},
        {"Y", "SQRT_Y", "Y", "SQRT_Y_DAG"},
        {"Z", "S", "Z", "S_DAG"},
    };

    struct AngleCase {
        const char* alpha;
        int residue;
    };
    const AngleCase angles[] = {
        {"-3.0", 2}, {"-2.5", 3}, {"-2.0", 0}, {"-1.5", 1}, {"-1.0", 2}, {"-0.5", 3}, {"0.0", 0},
        {"0.5", 1},  {"1.0", 2},  {"1.5", 3},  {"2.0", 0},  {"2.5", 1},  {"3.0", 2},
    };

    for (const auto& axis : axes) {
        const char* named_gates[] = {"I", axis.sqrt_gate, axis.pauli_gate, axis.sqrt_dag_gate};
        for (const auto& angle : angles) {
            CAPTURE(axis.axis, angle.alpha);
            const std::string source = "R_" + std::string(axis.axis) + "(" + angle.alpha + ") 0";
            const std::string reference_source = std::string(named_gates[angle.residue]) + " 0";
            auto hir = trace(parse(source));
            const auto reference = trace(parse(reference_source));

            CHECK(hir.num_ops() == 0);
            CHECK(hir.pauli_masks.size() == 0);
            REQUIRE(hir.final_tableau.has_value());
            REQUIRE(reference.final_tableau.has_value());
            CHECK(*hir.final_tableau == *reference.final_tableau);
        }
    }
}

TEST_CASE("Frontend: Clifford tolerance has an explicit boundary", "[frontend][rotation]") {
    constexpr double inside = 0.5 + 0.5 * kRotationCanonicalizationTolerance;
    Circuit inside_circuit;
    inside_circuit.num_qubits = 1;
    inside_circuit.nodes.push_back({GateType::R_Z, {Target::qubit(0)}, {inside}, 1});
    const auto inside_hir = trace(inside_circuit);
    const auto reference = trace(parse("S 0"));

    CHECK(inside_hir.num_ops() == 0);
    CHECK(inside_hir.pauli_masks.size() == 0);
    REQUIRE(inside_hir.final_tableau.has_value());
    REQUIRE(reference.final_tableau.has_value());
    CHECK(*inside_hir.final_tableau == *reference.final_tableau);

    constexpr double outside = 0.5 + 2.0 * kRotationCanonicalizationTolerance;
    Circuit outside_circuit;
    outside_circuit.num_qubits = 1;
    outside_circuit.nodes.push_back({GateType::R_Z, {Target::qubit(0)}, {outside}, 1});
    const auto outside_hir = trace(outside_circuit);

    REQUIRE(outside_hir.num_ops() == 1);
    CHECK(outside_hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(outside_hir.ops[0].alpha() == outside);
    CHECK(outside_hir.pauli_masks.size() == 1);
}

TEST_CASE("Frontend: largest finite rotation angle is classified without overflow",
          "[frontend][rotation]") {
    const auto reference = trace(parse("I 0"));
    for (GateType gate : {GateType::R_X, GateType::R_Y, GateType::R_Z}) {
        CAPTURE(gate_name(gate));
        Circuit circuit;
        circuit.num_qubits = 1;
        circuit.nodes.push_back(
            {gate, {Target::qubit(0)}, {std::numeric_limits<double>::max()}, 1});
        const auto hir = trace(circuit);

        CHECK(hir.num_ops() == 0);
        CHECK(hir.pauli_masks.size() == 0);
        REQUIRE(hir.final_tableau.has_value());
        REQUIRE(reference.final_tableau.has_value());
        CHECK(*hir.final_tableau == *reference.final_tableau);
    }
}

TEST_CASE("Frontend: R_ZZ emits PHASE_ROTATION on two-qubit Pauli", "[frontend][rotation]") {
    auto circuit = parse("R_ZZ(0.3) 0 1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(hir.ops[0].alpha() == Catch::Approx(0.3));
    // ZZ: stab_mask should have bits 0 and 1 set, destab should be zero
    CHECK(hir.stab_mask(hir.ops[0]).bit_get(0));
    CHECK(hir.stab_mask(hir.ops[0]).bit_get(1));
    CHECK(hir.destab_mask(hir.ops[0]).is_zero());
}

TEST_CASE("Frontend: R_XX emits PHASE_ROTATION with X masks", "[frontend][rotation]") {
    auto circuit = parse("R_XX(0.3) 0 1");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    // XX: destab_mask should have bits 0 and 1 set
    CHECK(hir.destab_mask(hir.ops[0]).bit_get(0));
    CHECK(hir.destab_mask(hir.ops[0]).bit_get(1));
    CHECK(hir.stab_mask(hir.ops[0]).is_zero());
}

TEST_CASE("Frontend: R_PAULI emits PHASE_ROTATION on arbitrary Pauli", "[frontend][rotation]") {
    auto circuit = parse("R_PAULI(0.1) X0*Y1*Z2");
    auto hir = trace(circuit);

    REQUIRE(hir.num_ops() == 1);
    CHECK(hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(hir.ops[0].alpha() == Catch::Approx(0.1));
    // X0: destab bit 0, Y1: both bits 1, Z2: stab bit 2
    CHECK(hir.destab_mask(hir.ops[0]).bit_get(0));
    CHECK(hir.destab_mask(hir.ops[0]).bit_get(1));
    CHECK(!hir.destab_mask(hir.ops[0]).bit_get(2));
    CHECK(!hir.stab_mask(hir.ops[0]).bit_get(0));
    CHECK(hir.stab_mask(hir.ops[0]).bit_get(1));
    CHECK(hir.stab_mask(hir.ops[0]).bit_get(2));
}

TEST_CASE("Frontend: Clifford-valued product rotations match named gates", "[frontend][rotation]") {
    struct RotationCase {
        const char* source;
        const char* reference;
    };
    const RotationCase cases[] = {
        {"R_ZZ(1.0) 0 1", "Z 0 1"},
        {"R_XX(-1.0) 0 1", "X 0 1"},
        {"R_YY(3.0) 0 1", "Y 0 1"},
        {"R_PAULI(-3.0) X0*Y1*Z2", "X 0\nY 1\nZ 2"},
        {"R_PAULI(1.0) X0*Z64*Y129", "X 0\nZ 64\nY 129"},
        {"R_XX(0.5) 0 1", "SQRT_XX 0 1"},
        {"R_YY(-0.5) 0 1", "SQRT_YY_DAG 0 1"},
        {"R_ZZ(2.5) 0 1", "SQRT_ZZ 0 1"},
        {"R_PAULI(0.5) X0*Y1*Z2", "H 0\nH_YZ 1\nCX 1 0\nCX 2 0\nS 0\nCX 2 0\nCX 1 0\nH_YZ 1\nH 0"},
    };

    for (const auto& test_case : cases) {
        CAPTURE(test_case.source);
        const HirModule hir = trace(parse(test_case.source));
        const HirModule reference = trace(parse(test_case.reference));

        CHECK(hir.ops.empty());
        CHECK(hir.pauli_masks.size() == 0);
        REQUIRE(hir.final_tableau.has_value());
        REQUIRE(reference.final_tableau.has_value());
        CHECK(*hir.final_tableau == *reference.final_tableau);
    }
}

TEST_CASE("Frontend: pair square-root rotations match Pauli-product tracing",
          "[frontend][rotation]") {
    struct RotationCase {
        const char* pair_rotation;
        const char* pauli_product;
    };
    const RotationCase cases[] = {
        {"R_XX(0.5) 0 1", "SPP X0*X1"}, {"R_XX(-0.5) 0 1", "SPP_DAG X0*X1"},
        {"R_YY(0.5) 0 1", "SPP Y0*Y1"}, {"R_YY(-0.5) 0 1", "SPP_DAG Y0*Y1"},
        {"R_ZZ(0.5) 0 1", "SPP Z0*Z1"}, {"R_ZZ(-0.5) 0 1", "SPP_DAG Z0*Z1"},
    };

    for (const auto& test_case : cases) {
        CAPTURE(test_case.pair_rotation, test_case.pauli_product);
        const HirModule pair_hir = trace(parse(test_case.pair_rotation));
        const HirModule product_hir = trace(parse(test_case.pauli_product));

        CHECK(pair_hir.ops.empty());
        CHECK(pair_hir.pauli_masks.size() == 0);
        CHECK(product_hir.ops.empty());
        CHECK(product_hir.pauli_masks.size() == 0);
        REQUIRE(pair_hir.final_tableau.has_value());
        REQUIRE(product_hir.final_tableau.has_value());
        CHECK(*pair_hir.final_tableau == *product_hir.final_tableau);
    }
}

TEST_CASE("Frontend: product Pauli canonicalization uses the shared tolerance",
          "[frontend][rotation]") {
    constexpr double inside = 1.0 + 0.5 * kRotationCanonicalizationTolerance;
    Circuit inside_circuit;
    inside_circuit.num_qubits = 2;
    inside_circuit.nodes.push_back(
        {GateType::R_ZZ, {Target::qubit(0), Target::qubit(1)}, {inside}, 1});
    const HirModule inside_hir = trace(inside_circuit);
    const HirModule reference = trace(parse("Z 0 1"));

    CHECK(inside_hir.ops.empty());
    CHECK(inside_hir.pauli_masks.size() == 0);
    REQUIRE(inside_hir.final_tableau.has_value());
    REQUIRE(reference.final_tableau.has_value());
    CHECK(*inside_hir.final_tableau == *reference.final_tableau);

    constexpr double outside = 1.0 + 2.0 * kRotationCanonicalizationTolerance;
    Circuit outside_circuit;
    outside_circuit.num_qubits = 2;
    outside_circuit.nodes.push_back(
        {GateType::R_ZZ, {Target::qubit(0), Target::qubit(1)}, {outside}, 1});
    const HirModule outside_hir = trace(outside_circuit);

    REQUIRE(outside_hir.ops.size() == 1);
    CHECK(outside_hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(outside_hir.ops[0].alpha() == outside);
    CHECK(outside_hir.pauli_masks.size() == 1);

    constexpr double sqrt_inside = 0.5 - 0.5 * kRotationCanonicalizationTolerance;
    Circuit sqrt_inside_circuit;
    sqrt_inside_circuit.num_qubits = 2;
    sqrt_inside_circuit.nodes.push_back(
        {GateType::R_XX, {Target::qubit(0), Target::qubit(1)}, {sqrt_inside}, 1});
    const HirModule sqrt_inside_hir = trace(sqrt_inside_circuit);
    const HirModule sqrt_reference = trace(parse("SQRT_XX 0 1"));

    CHECK(sqrt_inside_hir.ops.empty());
    CHECK(sqrt_inside_hir.pauli_masks.size() == 0);
    REQUIRE(sqrt_inside_hir.final_tableau.has_value());
    REQUIRE(sqrt_reference.final_tableau.has_value());
    CHECK(*sqrt_inside_hir.final_tableau == *sqrt_reference.final_tableau);

    constexpr double sqrt_outside = 0.5 - 2.0 * kRotationCanonicalizationTolerance;
    Circuit sqrt_outside_circuit;
    sqrt_outside_circuit.num_qubits = 2;
    sqrt_outside_circuit.nodes.push_back(
        {GateType::R_XX, {Target::qubit(0), Target::qubit(1)}, {sqrt_outside}, 1});
    const HirModule sqrt_outside_hir = trace(sqrt_outside_circuit);

    REQUIRE(sqrt_outside_hir.ops.size() == 1);
    CHECK(sqrt_outside_hir.ops[0].op_type() == OpType::PHASE_ROTATION);
    CHECK(sqrt_outside_hir.ops[0].alpha() == sqrt_outside);
    CHECK(sqrt_outside_hir.pauli_masks.size() == 1);
}

TEST_CASE("Frontend: R_Z omits its source-representation global phase", "[frontend][rotation]") {
    auto circuit = parse("R_Z(0.25) 0");
    auto hir = trace(circuit);

    CHECK(hir.num_ops() == 1);
}

TEST_CASE("Trace rejects a programmatic inverted READOUT_NOISE target") {
    // The parser refuses inverted rec targets; a hand-built AST node must
    // not slip past lowering with the inversion silently ignored.
    Circuit c = parse("M 0\n");
    c.nodes.push_back({GateType::READOUT_NOISE, {Target::rec(0).inverted()}, {0.1, 0.2}, 0});
    REQUIRE_THROWS_WITH(trace(c), Catch::Matchers::ContainsSubstring("inverted record targets"));
}

TEST_CASE("Trace rejects programmatic invalid READOUT_NOISE probabilities") {
    Circuit c = parse("M 0\n");
    c.nodes.push_back({GateType::READOUT_NOISE, {Target::rec(0)}, {clifft::test::opaque_nan()}, 0});
    REQUIRE_THROWS_WITH(trace(c), Catch::Matchers::ContainsSubstring("finite"));
}

TEST_CASE("Standalone READOUT_NOISE lowers one- and two-argument forms") {
    auto hir1 = trace(parse("M 0\nREADOUT_NOISE(0.25) rec[-1]\n"));
    REQUIRE(hir1.readout_noise.size() == 1);
    REQUIRE(hir1.readout_noise[0].prob_zero_to_one == Catch::Approx(0.25));
    REQUIRE(hir1.readout_noise[0].prob_one_to_zero == Catch::Approx(0.25));
    REQUIRE(hir1.readout_noise[0].is_symmetric());

    auto hir2 = trace(parse("M 0\nREADOUT_NOISE(0.25, 0.5) rec[-1]\n"));
    REQUIRE(hir2.readout_noise.size() == 1);
    REQUIRE(hir2.readout_noise[0].prob_zero_to_one == Catch::Approx(0.25));
    REQUIRE(hir2.readout_noise[0].prob_one_to_zero == Catch::Approx(0.5));
    REQUIRE_FALSE(hir2.readout_noise[0].is_symmetric());
}

TEST_CASE("Trace rejects noncomputational annotations with a pointer to the entry point") {
    REQUIRE_THROWS_WITH(trace(parse("LEVEL_TRANSITION[t] 0\n")),
                        Catch::Matchers::ContainsSubstring("noncomp.sample"));
    REQUIRE_THROWS_WITH(trace(parse("LEAKAGE(0.1) 0\n")),
                        Catch::Matchers::ContainsSubstring("noncomp.sample"));
    REQUIRE_THROWS_WITH(trace(parse("LOSS(0.1) 0\n")),
                        Catch::Matchers::ContainsSubstring("noncomp.sample"));
}
