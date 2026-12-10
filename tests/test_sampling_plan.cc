#include "clifft/sampling/executable_plan.h"
#include "clifft/sampling/plan.h"
#include "clifft/util/numeric.h"

#include "test_helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using clifft::sampling::ActiveExpectation;
using clifft::sampling::ActivePauli;
using clifft::sampling::AffineBool;
using clifft::sampling::ApplyConditionalClifford;
using clifft::sampling::ApplyInstrument;
using clifft::sampling::ApplyReadoutNoise;
using clifft::sampling::DefineSymbol;
using clifft::sampling::DetectorSlot;
using clifft::sampling::ExpValSlot;
using clifft::sampling::FramePauli;
using clifft::sampling::InstrumentBoundary;
using clifft::sampling::InstrumentDistribution;
using clifft::sampling::InstrumentMode;
using clifft::sampling::InstrumentSiteId;
using clifft::sampling::MeasureActivePauli;
using clifft::sampling::MeasureDormantRandom;
using clifft::sampling::MeasureFramePauli;
using clifft::sampling::ObservableSlot;
using clifft::sampling::PlannedAction;
using clifft::sampling::PresampledNoiseOutcome;
using clifft::sampling::PresampledNoiseSite;
using clifft::sampling::PromoteDormantRotation;
using clifft::sampling::RecordClassical;
using clifft::sampling::RecordParity;
using clifft::sampling::RecordSlot;
using clifft::sampling::ReleaseFrameCoordinate;
using clifft::sampling::RetireFrame;
using clifft::sampling::RotateActivePauli;
using clifft::sampling::RotateFramePauli;
using clifft::sampling::SamplingPlan;
using clifft::sampling::SymbolId;
using clifft::sampling::SymbolKind;
using clifft::sampling::WriteDetector;
using clifft::sampling::WriteExpectationValue;
using clifft::sampling::WriteFrameExpectationValue;
using clifft::sampling::WriteObservable;

namespace {

SamplingPlan valid_plan() {
    const SymbolId noise{0};
    const SymbolId branch{1};
    const SymbolId derived{2};
    const SymbolId instrument_flip{3};

    SamplingPlan plan;
    plan.num_qubits = 2;
    plan.peak_active_width = 1;
    plan.num_visible_records = 1;
    plan.num_hidden_records = 1;
    plan.symbols = {SymbolKind::Presampled, SymbolKind::Branch, SymbolKind::Derived,
                    SymbolKind::Instrument};
    plan.presampled_noise_sites = {PresampledNoiseSite{0.1, {PresampledNoiseOutcome{noise, 0.1}}}};
    plan.instrument_distributions = {InstrumentDistribution{{0.0, 0.0}, {}}};
    plan.actions = {
        PlannedAction{0, 1, PromoteDormantRotation{0.25, AffineBool::symbol(noise)}},
        PlannedAction{1, 0,
                      MeasureActivePauli{ActivePauli{1, 0}, 0, branch,
                                         AffineBool::symbol(branch) ^ AffineBool::symbol(noise),
                                         RecordSlot{0}}},
        PlannedAction{0, 0, DefineSymbol{derived, AffineBool::symbol(branch) ^ true}},
        PlannedAction{0, 0, RecordClassical{AffineBool::symbol(derived), RecordSlot{1}}},
        PlannedAction{
            0, 0,
            ApplyInstrument{
                InstrumentSiteId{0}, InstrumentMode::Classical, {}, AffineBool{}, instrument_flip}},
        PlannedAction{0, 0, InstrumentBoundary{InstrumentSiteId{0}, 1, 4}},
    };
    return plan;
}

SamplingPlan valid_rotation_plan() {
    SamplingPlan plan;
    plan.num_qubits = 1;
    plan.initial_active_width = 1;
    plan.peak_active_width = 1;
    plan.actions = {
        PlannedAction{1, 1, RotateActivePauli{ActivePauli{1, 0}, 0.25, AffineBool{}}},
    };
    return plan;
}

// A frame over two coordinates: a conditional quarter turn about X0, a T
// rotation about Z0*Z1 that promotes one coordinate, and a measurement of X1.
SamplingPlan valid_frame_plan() {
    const SymbolId noise{0};
    const SymbolId branch{1};
    SamplingPlan plan;
    plan.num_qubits = 2;
    plan.frame_width = 2;
    plan.peak_active_width = 1;
    plan.num_visible_records = 1;
    plan.symbols = {SymbolKind::Presampled, SymbolKind::Branch};
    plan.presampled_noise_sites = {PresampledNoiseSite{0.1, {PresampledNoiseOutcome{noise, 0.1}}}};
    plan.actions = {
        PlannedAction{
            0, 0,
            ApplyConditionalClifford{FramePauli{{0b01}, {0}}, clifft::CliffordRotation::SQRT,
                                     AffineBool::symbol(noise)}},
        PlannedAction{0, 1,
                      RotateFramePauli{FramePauli{{0}, {0b11}}, 0.25, AffineBool::symbol(noise)}},
        PlannedAction{1, 1,
                      MeasureFramePauli{FramePauli{{0b10}, {0}}, branch, AffineBool::symbol(branch),
                                        RecordSlot{0}}},
    };
    return plan;
}

SamplingPlan valid_dormant_measurement_plan() {
    const SymbolId branch{0};
    SamplingPlan plan;
    plan.num_qubits = 1;
    plan.num_visible_records = 1;
    plan.symbols = {SymbolKind::Branch};
    plan.actions = {
        PlannedAction{0, 0,
                      MeasureDormantRandom{0, branch, AffineBool::symbol(branch), RecordSlot{0}}},
    };
    return plan;
}

SamplingPlan valid_output_plan() {
    const SymbolId readout{0};
    SamplingPlan plan;
    plan.num_qubits = 1;
    plan.num_visible_records = 1;
    plan.num_detectors = 1;
    plan.num_observables = 1;
    plan.symbols = {SymbolKind::Readout};
    plan.actions = {
        PlannedAction{0, 0, RecordClassical{AffineBool{}, RecordSlot{0}}},
        PlannedAction{0, 0, ApplyReadoutNoise{readout, AffineBool{}, RecordSlot{0}, 0.1, 0.2}},
        PlannedAction{0, 0,
                      WriteDetector{RecordParity{false, {RecordSlot{0}}}, DetectorSlot{0}, true}},
        PlannedAction{0, 0,
                      WriteObservable{RecordParity{false, {RecordSlot{0}}}, ObservableSlot{0}}},
    };
    return plan;
}

}  // namespace

TEST_CASE("Sampling plan affine expressions are canonical") {
    const SymbolId s0{0};
    const SymbolId s1{1};
    const SymbolId s2{2};
    AffineBool expression(false, {s2, s0, s2, s1, s1});

    REQUIRE(expression == AffineBool::symbol(s0));
    REQUIRE((expression ^ expression) == AffineBool(false));
    REQUIRE((true ^ expression).constant());
    REQUIRE((true ^ expression).terms() == std::vector<SymbolId>{s0});

    AffineBool inserted(false, {s0, s2});
    inserted ^= AffineBool::symbol(s1);
    REQUIRE(inserted.terms() == std::vector<SymbolId>{s0, s1, s2});
    inserted ^= AffineBool::symbol(s2);
    REQUIRE(inserted.terms() == std::vector<SymbolId>{s0, s1});

    AffineBool moved;
    moved ^= AffineBool(true, {s2, s0});
    REQUIRE(moved == AffineBool(true, {s0, s2}));
    moved ^= AffineBool(false, {s0, s1});
    REQUIRE(moved == AffineBool(true, {s1, s2}));
}

TEST_CASE("Sampling plan validates symbolic and active state invariants") {
    SamplingPlan plan = valid_plan();
    REQUIRE_NOTHROW(plan.validate());

    const std::string text = plan.inspect();
    REQUIRE(text.find("sampling_plan qubits=2 initial_width=0 peak_width=1") != std::string::npos);
    REQUIRE(text.find("s0 kind=presampled") != std::string::npos);
    REQUIRE(text.find("1 w1->0 dense_passes=2 MEASURE_ACTIVE X0") != std::string::npos);
    REQUIRE(text.find("outcome=s0^s1 record=r0") != std::string::npos);
    REQUIRE(text.find("5 w0 dense_passes=0 INSTRUMENT_BOUNDARY site=0 ") != std::string::npos);
}

TEST_CASE("Sampling plan compact inspection bounds affine expressions") {
    SamplingPlan plan;
    std::vector<SymbolId> terms;
    for (uint32_t i = 0; i < 12; ++i) {
        terms.push_back(SymbolId{i});
    }
    plan.actions.push_back(PlannedAction{
        0,
        0,
        RecordClassical{AffineBool(false, std::move(terms)), RecordSlot{0}},
    });

    REQUIRE(plan.inspect_action(0).find("s11") != std::string::npos);
    const std::string compact = plan.inspect_action_compact(0);
    REQUIRE(compact.find("s0^s1^s2^s3^...(+8)") != std::string::npos);
    REQUIRE(compact.find("s4") == std::string::npos);
}

TEST_CASE("Sampling plan rejects inconsistent noise site totals") {
    SamplingPlan plan = valid_plan();
    plan.presampled_noise_sites[0].total_probability = 0.2;

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan rejects symbolic use before assignment") {
    SamplingPlan plan = valid_plan();
    auto& promotion = std::get<PromoteDormantRotation>(plan.actions[0].action);
    promotion.sign = AffineBool::symbol(SymbolId{1});

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan rejects invalid symbol definitions") {
    SECTION("an action cannot define a presampled symbol") {
        SamplingPlan plan = valid_plan();
        plan.symbols[2] = SymbolKind::Presampled;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("an action cannot define an unused symbol") {
        SamplingPlan plan = valid_plan();
        plan.symbols[2] = SymbolKind::Unused;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("a dynamic symbol requires a defining action") {
        SamplingPlan plan = valid_plan();
        plan.symbols.push_back(SymbolKind::Branch);
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("action defines an out-of-range symbol") {
        SamplingPlan plan = valid_plan();
        std::get<DefineSymbol>(plan.actions[2].action).symbol = SymbolId{4};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("two actions define the same symbol") {
        SamplingPlan plan = valid_plan();
        std::get<DefineSymbol>(plan.actions[2].action).symbol = SymbolId{1};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("branch kind is defined by a derived-symbol action") {
        SamplingPlan plan = valid_plan();
        plan.symbols[2] = SymbolKind::Branch;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("derived kind is defined by a measurement") {
        SamplingPlan plan = valid_plan();
        plan.symbols[1] = SymbolKind::Derived;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("expression references an out-of-range symbol") {
        SamplingPlan plan = valid_plan();
        std::get<PromoteDormantRotation>(plan.actions[0].action).sign =
            AffineBool::symbol(SymbolId{4});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("derived symbol references itself") {
        SamplingPlan plan = valid_plan();
        std::get<DefineSymbol>(plan.actions[2].action).value = AffineBool::symbol(SymbolId{2});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("symbol kind is unrecognized") {
        SamplingPlan plan = valid_plan();
        plan.symbols[2] = static_cast<SymbolKind>(std::numeric_limits<uint8_t>::max());
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan rejects Pauli bits above active width") {
    SamplingPlan plan = valid_plan();
    auto& measurement = std::get<MeasureActivePauli>(plan.actions[1].action);
    measurement.pauli.x = 2;

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan rejects record slots outside stable storage") {
    SamplingPlan plan = valid_plan();
    auto& record = std::get<RecordClassical>(plan.actions[3].action);
    record.record = RecordSlot{2};

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling record parity construction canonicalizes XOR terms") {
    const RecordParity parity{
        true, {RecordSlot{2}, RecordSlot{0}, RecordSlot{2}, RecordSlot{1}, RecordSlot{0}}};

    REQUIRE(parity.constant());
    REQUIRE(parity.records() == std::vector<RecordSlot>{RecordSlot{1}});
}

TEST_CASE("Sampling plan validates affine observable values") {
    SamplingPlan plan = valid_output_plan();
    auto& observable = std::get<WriteObservable>(plan.actions[3].action);
    observable.outcome = AffineBool::symbol(SymbolId{1});

    REQUIRE_THROWS_WITH(plan.validate(),
                        "invalid SamplingPlan: action 3 references symbol s1 out of range");
}

TEST_CASE("Sampling plan rejects stale readout sources") {
    SamplingPlan plan = valid_output_plan();
    auto& readout = std::get<ApplyReadoutNoise>(plan.actions[1].action);
    readout.source = AffineBool(true);

    REQUIRE_THROWS_WITH(
        plan.validate(),
        "invalid SamplingPlan: action 1 readout source disagrees with the current record value");
}

TEST_CASE("Sampling plan rejects duplicate record writes") {
    SamplingPlan plan = valid_plan();
    auto& record = std::get<RecordClassical>(plan.actions[3].action);
    record.record = RecordSlot{0};

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan requires every declared record slot to be written") {
    SamplingPlan plan = valid_plan();
    ++plan.num_hidden_records;

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan rejects measurement pivots outside Pauli support") {
    const SymbolId branch{0};
    SamplingPlan plan;
    plan.num_qubits = 2;
    plan.initial_active_width = 2;
    plan.peak_active_width = 2;
    plan.num_visible_records = 1;
    plan.symbols = {SymbolKind::Branch};
    plan.actions = {
        PlannedAction{2, 1,
                      MeasureActivePauli{ActivePauli{1, 0}, 1, branch, AffineBool::symbol(branch),
                                         RecordSlot{0}}},
    };

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);

    auto& measurement = std::get<MeasureActivePauli>(plan.actions[0].action);
    measurement.pauli = ActivePauli{0, 1};
    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);

    measurement.active_pivot = 0;
    REQUIRE_NOTHROW(plan.validate());
}

TEST_CASE("Sampling plan requires sampled branches in measurement outcomes") {
    SamplingPlan active = valid_plan();
    auto& active_measurement = std::get<MeasureActivePauli>(active.actions[1].action);
    active_measurement.outcome = AffineBool::symbol(SymbolId{0});
    REQUIRE_THROWS_AS(active.validate(), std::invalid_argument);

    SamplingPlan dormant = valid_dormant_measurement_plan();
    std::get<MeasureDormantRandom>(dormant.actions[0].action).outcome = AffineBool{};
    REQUIRE_THROWS_AS(dormant.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan rejects invalid dimensions and action contracts") {
    SECTION("initial width exceeds the circuit") {
        SamplingPlan plan;
        plan.initial_active_width = 1;
        plan.peak_active_width = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("peak width is below the initial width") {
        SamplingPlan plan;
        plan.num_qubits = 1;
        plan.initial_active_width = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("declared peak is not reached") {
        SamplingPlan plan = valid_plan();
        plan.peak_active_width = 2;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("action stream breaks the width chain") {
        SamplingPlan plan = valid_plan();
        plan.actions[1].active_before = 0;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active rotation changes width") {
        SamplingPlan plan = valid_rotation_plan();
        plan.actions[0].active_after = 0;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active rotation Pauli is identity") {
        SamplingPlan plan = valid_rotation_plan();
        std::get<RotateActivePauli>(plan.actions[0].action).pauli = ActivePauli{};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("dormant promotion does not increase width") {
        SamplingPlan plan = valid_plan();
        plan.actions[0].active_after = 0;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active measurement does not decrease width") {
        SamplingPlan plan = valid_plan();
        plan.actions[1].active_after = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("dormant measurement changes width") {
        SamplingPlan plan = valid_dormant_measurement_plan();
        plan.actions[0].active_after = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("classical record changes width") {
        SamplingPlan plan = valid_plan();
        plan.actions[3].active_after = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("symbol definition changes width") {
        SamplingPlan plan = valid_plan();
        plan.actions[2].active_after = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("instrument boundary changes width") {
        SamplingPlan plan = valid_plan();
        plan.actions[5].active_after = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active measurement Pauli is identity") {
        SamplingPlan plan = valid_plan();
        std::get<MeasureActivePauli>(plan.actions[1].action).pauli = ActivePauli{};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active measurement pivot is out of range") {
        SamplingPlan plan = valid_plan();
        std::get<MeasureActivePauli>(plan.actions[1].action).active_pivot = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("dormant measurement pivot is out of range") {
        SamplingPlan plan = valid_dormant_measurement_plan();
        std::get<MeasureDormantRandom>(plan.actions[0].action).dormant_pivot = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("instrument site is out of range") {
        SamplingPlan plan = valid_plan();
        std::get<InstrumentBoundary>(plan.actions[5].action).site = InstrumentSiteId{1};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("instrument mode is unrecognized") {
        SamplingPlan plan = valid_plan();
        std::get<ApplyInstrument>(plan.actions[4].action).mode =
            static_cast<InstrumentMode>(std::numeric_limits<uint8_t>::max());
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan validates runtime frame actions") {
    REQUIRE_NOTHROW(valid_frame_plan().validate());

    SECTION("frame Pauli has the wrong word count") {
        SamplingPlan plan = valid_frame_plan();
        std::get<ApplyConditionalClifford>(plan.actions[0].action).pauli.x.push_back(0);
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("conditional Clifford sign references an unknown symbol") {
        SamplingPlan plan = valid_frame_plan();
        std::get<ApplyConditionalClifford>(plan.actions[0].action).sign =
            AffineBool::symbol(SymbolId{99});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("conditional Clifford inspection includes sign only when non-false") {
        SamplingPlan plan = valid_frame_plan();
        REQUIRE(plan.inspect_action(0).find("sign=") == std::string::npos);
        REQUIRE(clifft::sampling::ExecutablePlan(plan).inspect_action(0).find("sign=") ==
                std::string::npos);
        std::get<ApplyConditionalClifford>(plan.actions[0].action).sign =
            AffineBool::symbol(SymbolId{0});
        REQUIRE_NOTHROW(plan.validate());
        REQUIRE(plan.inspect_action(0).find("sign=s0") != std::string::npos);
        const clifft::sampling::ExecutablePlan executable(plan);
        REQUIRE(executable.inspect_action(0).find("sign=e") != std::string::npos);
    }

    SECTION("lowering folds a constant conditional Clifford sign into the rotation") {
        SamplingPlan plan = valid_frame_plan();
        std::get<ApplyConditionalClifford>(plan.actions[0].action).sign = AffineBool(true);
        REQUIRE_NOTHROW(plan.validate());
        const std::string folded = clifft::sampling::ExecutablePlan(plan).inspect_action(0);
        REQUIRE(folded.find("FRAME_CLIFFORD X0 half_turns=1.5 ") != std::string::npos);
        REQUIRE(folded.find(" sign=") == std::string::npos);

        std::get<ApplyConditionalClifford>(plan.actions[0].action).sign =
            AffineBool(true, {SymbolId{0}});
        REQUIRE_NOTHROW(plan.validate());
        const std::string mixed = clifft::sampling::ExecutablePlan(plan).inspect_action(0);
        REQUIRE(mixed.find("FRAME_CLIFFORD X0 half_turns=1.5 ") != std::string::npos);
        REQUIRE(mixed.find(" sign=e") != std::string::npos);
    }

    SECTION("row-sign-only frame Cliffords count toward divergence only before a frame rotation") {
        const SymbolId control{0};
        const SymbolId axis_sign{1};
        const auto make_plan = [&](std::vector<PlannedAction> actions) {
            SamplingPlan plan;
            plan.num_qubits = 1;
            plan.frame_width = 1;
            for (const PlannedAction& action : actions) {
                plan.peak_active_width = std::max(plan.peak_active_width, action.active_after);
            }
            plan.symbols = {SymbolKind::Presampled, SymbolKind::Presampled};
            plan.presampled_noise_sites = {
                PresampledNoiseSite{0.1, {PresampledNoiseOutcome{control, 0.1}}},
                PresampledNoiseSite{0.4, {PresampledNoiseOutcome{axis_sign, 0.4}}},
            };
            plan.actions = std::move(actions);
            REQUIRE_NOTHROW(plan.validate());
            return clifft::sampling::ExecutablePlan(plan);
        };
        const PlannedAction signed_turn{
            0, 0,
            ApplyConditionalClifford{FramePauli{{1}, {0}}, clifft::CliffordRotation::SQRT,
                                     AffineBool::symbol(control), AffineBool::symbol(axis_sign)}};
        const PlannedAction pauli_turn{
            0, 0,
            ApplyConditionalClifford{FramePauli{{1}, {0}}, clifft::CliffordRotation::PAULI,
                                     AffineBool::symbol(axis_sign)}};
        const PlannedAction rotation{0, 1,
                                     RotateFramePauli{FramePauli{{0}, {1}}, 0.25, AffineBool{}}};
        const PlannedAction retire{0, 0, clifft::sampling::RetireFrame{}};

        REQUIRE_THAT(make_plan({signed_turn}).trajectory_divergence().expected_sign_faults,
                     Catch::Matchers::WithinAbs(0.1, 1e-12));
        REQUIRE_THAT(
            make_plan({signed_turn, rotation}).trajectory_divergence().expected_sign_faults,
            Catch::Matchers::WithinAbs(0.5, 1e-12));
        REQUIRE_THAT(
            make_plan({signed_turn, retire, rotation}).trajectory_divergence().expected_sign_faults,
            Catch::Matchers::WithinAbs(0.1, 1e-12));
        REQUIRE(make_plan({pauli_turn}).trajectory_divergence().expected_sign_faults == 0.0);
        REQUIRE_THAT(make_plan({pauli_turn, rotation}).trajectory_divergence().expected_sign_faults,
                     Catch::Matchers::WithinAbs(0.4, 1e-12));
    }

    SECTION("frame Pauli has a bit outside the frame") {
        SamplingPlan plan = valid_frame_plan();
        std::get<RotateFramePauli>(plan.actions[1].action).pauli.z = {0b111};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame Pauli is identity") {
        SamplingPlan plan = valid_frame_plan();
        std::get<MeasureFramePauli>(plan.actions[2].action).pauli = FramePauli{{0}, {0}};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame actions need a declared frame") {
        SamplingPlan plan = valid_frame_plan();
        plan.frame_width = 0;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("declared frame needs a frame action") {
        SamplingPlan plan = valid_rotation_plan();
        plan.frame_width = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame is wider than the qubit count") {
        SamplingPlan plan = valid_frame_plan();
        plan.num_qubits = 3;
        plan.frame_width = 3;
        REQUIRE_NOTHROW(plan.validate());
        plan.num_qubits = 2;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active action follows the start of the frame") {
        SamplingPlan plan = valid_frame_plan();
        plan.actions.push_back(valid_rotation_plan().actions[0]);
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame rotation lowers the width bound") {
        SamplingPlan plan = valid_frame_plan();
        plan.actions[1].active_after = 0;
        plan.actions[2].active_before = 0;
        plan.actions[2].active_after = 0;
        plan.peak_active_width = 0;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame rotation angle is not finite") {
        SamplingPlan plan = valid_frame_plan();
        std::get<RotateFramePauli>(plan.actions[1].action).half_turns = clifft::test::opaque_nan();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame measurement changes the width bound") {
        SamplingPlan plan = valid_frame_plan();
        plan.actions[2].active_after = 0;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("frame retirement") {
        SamplingPlan plan = valid_frame_plan();
        plan.actions.push_back(PlannedAction{1, 0, RetireFrame{}});
        REQUIRE_NOTHROW(plan.validate());

        SamplingPlan active = plan;
        active.actions.back().active_after = 1;
        REQUIRE_THROWS_AS(active.validate(), std::invalid_argument);

        SamplingPlan twice = plan;
        twice.actions.push_back(PlannedAction{0, 0, RetireFrame{}});
        REQUIRE_THROWS_AS(twice.validate(), std::invalid_argument);

        // A frame action after the retirement starts a new frame.
        SamplingPlan restarted = plan;
        restarted.actions.push_back(plan.actions[0]);
        REQUIRE_NOTHROW(restarted.validate());
    }

    SECTION("frame coordinate release") {
        // The measurement left X1 known. It is released with the frame's
        // last coordinate, which leaves one frame coordinate.
        const auto released = [](FramePauli pauli, uint32_t pivot, uint32_t width) {
            SamplingPlan plan = valid_frame_plan();
            plan.actions.push_back(
                PlannedAction{1, 1, ReleaseFrameCoordinate{std::move(pauli), pivot, width}});
            return plan;
        };
        const SamplingPlan plan = released(FramePauli{{0b10}, {0}}, 1, 2);
        REQUIRE_NOTHROW(plan.validate());
        REQUIRE_NOTHROW(released(FramePauli{{0b11}, {0b01}}, 0, 2).validate());
        REQUIRE_NOTHROW(released(FramePauli{{0}, {0b11}}, 1, 2).validate());

        // The frame pairs a stabilizer that has X factors with Z on the
        // pivot, which commutes with it where the stabilizer has only Z.
        REQUIRE_THROWS_AS(released(FramePauli{{0b01}, {0b10}}, 1, 2).validate(),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(released(FramePauli{{0}, {0b01}}, 1, 2).validate(),
                          std::invalid_argument);
        // Coordinate 1 is in use, so the frame cannot end before it.
        SamplingPlan skipping = released(FramePauli{{0b01}, {0}}, 0, 1);
        skipping.actions.back().active_after = 0;
        REQUIRE_THROWS_AS(skipping.validate(), std::invalid_argument);
        REQUIRE_THROWS_AS(released(FramePauli{{0b10}, {0}}, 1, 3).validate(),
                          std::invalid_argument);

        SamplingPlan widened = plan;
        widened.actions.back().active_after = 0;
        REQUIRE_THROWS_AS(widened.validate(), std::invalid_argument);

        SamplingPlan retired = plan;
        retired.actions.insert(retired.actions.end() - 1, PlannedAction{1, 0, RetireFrame{}});
        retired.actions.back().active_before = 0;
        retired.actions.back().active_after = 0;
        REQUIRE_THROWS_AS(retired.validate(), std::invalid_argument);
    }

    SECTION("frame is combined with an instrument") {
        SamplingPlan plan = valid_frame_plan();
        plan.instrument_distributions = {InstrumentDistribution{{0.0, 0.0}, {}}};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan rejects invalid numeric metadata") {
    SECTION("record count overflows stable slots") {
        SamplingPlan plan;
        plan.num_visible_records = std::numeric_limits<uint32_t>::max();
        plan.num_hidden_records = 1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("active rotation angle is not finite") {
        SamplingPlan plan = valid_rotation_plan();
        std::get<RotateActivePauli>(plan.actions[0].action).half_turns = clifft::test::opaque_nan();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("dormant promotion angle is not finite") {
        SamplingPlan plan = valid_plan();
        std::get<PromoteDormantRotation>(plan.actions[0].action).half_turns =
            clifft::test::opaque_infinity();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan validates noise distributions and output actions") {
    REQUIRE_NOTHROW(valid_output_plan().validate());

    SECTION("a noise symbol cannot name two outcomes") {
        SamplingPlan plan = valid_plan();
        plan.presampled_noise_sites[0].outcomes.push_back(PresampledNoiseOutcome{SymbolId{0}, 0.2});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("noise outcome probabilities cannot exceed one in total") {
        SamplingPlan plan = valid_plan();
        const SymbolId second_noise{3};
        plan.symbols.push_back(SymbolKind::Presampled);
        plan.presampled_noise_sites[0].outcomes[0].probability = 0.6;
        plan.presampled_noise_sites[0].outcomes.push_back(
            PresampledNoiseOutcome{second_noise, 0.6});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("readout requires an assigned record") {
        SamplingPlan plan = valid_output_plan();
        plan.actions.erase(plan.actions.begin());
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("readout probabilities are bounded") {
        SamplingPlan plan = valid_output_plan();
        std::get<ApplyReadoutNoise>(plan.actions[1].action).prob_zero_to_one = 1.1;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }

    SECTION("every declared output is written exactly once") {
        SamplingPlan plan = valid_output_plan();
        plan.actions.pop_back();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan rejects active widths unsupported by dense storage") {
    SamplingPlan plan;
    plan.num_qubits = clifft::kDenseActiveWidthLimit;
    plan.initial_active_width = clifft::kDenseActiveWidthLimit;
    plan.peak_active_width = clifft::kDenseActiveWidthLimit;

    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("Sampling plan safely rejects a transition stream above dense width") {
    constexpr uint32_t kMalformedWidth = clifft::kDenseActiveWidthLimit + 10;
    SamplingPlan plan;
    plan.num_qubits = kMalformedWidth;
    plan.peak_active_width = clifft::kDenseActiveWidthLimit - 1;
    for (uint32_t width = 0; width < kMalformedWidth; ++width) {
        plan.actions.push_back(
            PlannedAction{width, width + 1, PromoteDormantRotation{0.25, AffineBool{}}});
    }
    plan.actions.push_back(PlannedAction{kMalformedWidth, kMalformedWidth,
                                         RotateActivePauli{ActivePauli{1, 0}, 0.25, AffineBool{}}});

    try {
        plan.validate();
        FAIL("malformed active-width stream should be rejected");
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        const std::string expected =
            "action " + std::to_string(clifft::kDenseActiveWidthLimit - 1) +
            " reaches active width " + std::to_string(clifft::kDenseActiveWidthLimit);
        REQUIRE(message.find(expected) != std::string::npos);
    }
}

TEST_CASE("Sampling plan distinguishes dormant branch labels from records") {
    const SymbolId branch{0};
    SamplingPlan plan = valid_dormant_measurement_plan();
    std::get<MeasureDormantRandom>(plan.actions[0].action).outcome =
        AffineBool::symbol(branch) ^ true;

    REQUIRE_NOTHROW(plan.validate());
    REQUIRE(plan.inspect().find("branch=s0 outcome=1^s0 record=r0") != std::string::npos);
}

TEST_CASE("Sampling plan validates expectation output slots and zero probes") {
    SamplingPlan plan;
    plan.num_qubits = 1;
    plan.initial_active_width = 1;
    plan.peak_active_width = 1;
    plan.num_exp_vals = 2;
    plan.actions = {
        PlannedAction{1, 1,
                      WriteExpectationValue{ActiveExpectation{ActivePauli{1, 1}, AffineBool(true)},
                                            ExpValSlot{0}}},
        PlannedAction{1, 1, WriteExpectationValue{std::nullopt, ExpValSlot{1}}},
    };

    REQUIRE_NOTHROW(plan.validate());
    const std::string text = plan.inspect();
    REQUIRE(text.find("dense_passes=1 WRITE_EXPECTATION") != std::string::npos);
    REQUIRE(text.find("dense_passes=0 WRITE_EXPECTATION zero exp_val=v1") != std::string::npos);

    SECTION("duplicate slot") {
        std::get<WriteExpectationValue>(plan.actions[1].action).exp_val = ExpValSlot{0};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("active probe sign references an unavailable symbol") {
        std::get<WriteExpectationValue>(plan.actions[0].action).active->sign =
            AffineBool::symbol(SymbolId{0});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan validates exact-query metadata") {
    SamplingPlan unitary = valid_rotation_plan();
    unitary.final_tableau = clifft::Tableau(1);
    REQUIRE_NOTHROW(unitary.validate());
    REQUIRE(unitary.inspect().find("final_state_queries=1") != std::string::npos);

    SECTION("tableau width") {
        unitary.final_tableau = clifft::Tableau(2);
        REQUIRE_THROWS_AS(unitary.validate(), std::invalid_argument);
    }

    SECTION("nonunitary action stream") {
        SamplingPlan measured = valid_dormant_measurement_plan();
        measured.final_tableau = clifft::Tableau(1);
        REQUIRE_THROWS_AS(measured.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan predicts only state touching dense passes") {
    SamplingPlan plan = valid_rotation_plan();
    REQUIRE_NOTHROW(plan.validate());
    REQUIRE(clifft::sampling::predicted_dense_passes(plan.actions[0].action) == 1);
    REQUIRE(clifft::sampling::predicted_dense_passes(PromoteDormantRotation{0.25, AffineBool{}}) ==
            1);
    REQUIRE(clifft::sampling::predicted_dense_passes(MeasureActivePauli{}) == 2);
    REQUIRE(clifft::sampling::predicted_dense_passes(MeasureDormantRandom{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(RecordClassical{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(DefineSymbol{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(clifft::sampling::LookupControlTable{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(ApplyReadoutNoise{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(WriteDetector{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(WriteObservable{}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(WriteExpectationValue{
                ActiveExpectation{ActivePauli{1, 0}, AffineBool{}}, ExpValSlot{0}}) == 1);
    REQUIRE(clifft::sampling::predicted_dense_passes(WriteExpectationValue{
                ActiveExpectation{ActivePauli{}, AffineBool{}}, ExpValSlot{0}}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(
                WriteExpectationValue{std::nullopt, ExpValSlot{0}}) == 0);
    REQUIRE(clifft::sampling::predicted_dense_passes(WriteFrameExpectationValue{
                FramePauli{{1}, {0}}, AffineBool{}, ExpValSlot{0}}) == 1);
    REQUIRE(clifft::sampling::predicted_dense_passes(InstrumentBoundary{}) == 0);
}

TEST_CASE("Sampling plan validates frame expectation actions") {
    SamplingPlan plan;
    plan.num_qubits = 2;
    plan.frame_width = 1;
    plan.peak_active_width = 1;
    plan.num_exp_vals = 3;
    plan.symbols = {SymbolKind::Presampled};
    plan.presampled_noise_sites = {
        PresampledNoiseSite{0.2, {PresampledNoiseOutcome{SymbolId{0}, 0.2}}},
    };
    plan.actions = {
        PlannedAction{0, 1, PromoteDormantRotation{0.25, AffineBool{}}},
        PlannedAction{1, 1,
                      ApplyConditionalClifford{FramePauli{{1}, {0}}, clifft::CliffordRotation::SQRT,
                                               AffineBool::symbol(SymbolId{0})}},
        PlannedAction{1, 1,
                      WriteFrameExpectationValue{FramePauli{{1}, {0}},
                                                 AffineBool::symbol(SymbolId{0}), ExpValSlot{0}}},
        PlannedAction{1, 1, WriteExpectationValue{std::nullopt, ExpValSlot{1}}},
        PlannedAction{1, 1,
                      WriteExpectationValue{ActiveExpectation{ActivePauli{}, AffineBool(true)},
                                            ExpValSlot{2}}},
    };

    REQUIRE_NOTHROW(plan.validate());
    const std::string text = plan.inspect();
    REQUIRE(text.find("dense_passes=1 WRITE_FRAME_EXPECTATION X0 sign=s0 exp_val=v0") !=
            std::string::npos);

    SECTION("static active projection is rejected while the frame is live") {
        plan.actions[4] =
            PlannedAction{1, 1,
                          WriteExpectationValue{ActiveExpectation{ActivePauli{1, 0}, AffineBool{}},
                                                ExpValSlot{2}}};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("identity frame Pauli is rejected") {
        std::get<WriteFrameExpectationValue>(plan.actions[2].action).pauli = FramePauli{{0}, {0}};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("duplicate expectation slot across static and frame writes is rejected") {
        std::get<WriteFrameExpectationValue>(plan.actions[2].action).exp_val = ExpValSlot{1};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan validates control table lookups") {
    using clifft::sampling::ControlTableId;
    using clifft::sampling::LookupControlTable;
    using clifft::sampling::PlanControlTable;

    SamplingPlan plan;
    plan.num_qubits = 2;
    plan.num_visible_records = 4;
    plan.symbols = {
        SymbolKind::Branch,       SymbolKind::Branch,  SymbolKind::ControlTable,
        SymbolKind::ControlTable, SymbolKind::Readout,
    };
    plan.control_tables = {
        PlanControlTable{.num_inputs = 2, .entries = {0, 2, 3, 1}},
    };
    plan.actions = {
        PlannedAction{
            0, 0,
            MeasureDormantRandom{0, SymbolId{0}, AffineBool::symbol(SymbolId{0}), RecordSlot{0}}},
        PlannedAction{
            0, 0,
            MeasureDormantRandom{1, SymbolId{1}, AffineBool::symbol(SymbolId{1}), RecordSlot{1}}},
        PlannedAction{0, 0,
                      LookupControlTable{
                          ControlTableId{0},
                          {AffineBool::symbol(SymbolId{0}), AffineBool::symbol(SymbolId{1}) ^ true},
                          {SymbolId{2}, SymbolId{3}},
                          {RecordSlot{2}, RecordSlot{3}},
                      }},
        PlannedAction{0, 0,
                      ApplyReadoutNoise{SymbolId{4}, AffineBool::symbol(SymbolId{3}), RecordSlot{3},
                                        0.1, 0.1}},
    };

    REQUIRE_NOTHROW(plan.validate());
    const std::string text = plan.inspect();
    REQUIRE(text.find("control_tables=1") != std::string::npos);
    REQUIRE(text.find("control_table 0 inputs=2 entries=4") != std::string::npos);
    REQUIRE(text.find("CONTROL_TABLE table=0 inputs=s0,1^s1 outputs=s2,s3 records=r2,r3") !=
            std::string::npos);

    SECTION("table id out of range") {
        std::get<LookupControlTable>(plan.actions[2].action).table = ControlTableId{1};
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("table entry count disagrees with declared input width") {
        plan.control_tables[0].entries.pop_back();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("lookup input count disagrees with table") {
        std::get<LookupControlTable>(plan.actions[2].action).inputs.pop_back();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("output symbol and record counts disagree") {
        std::get<LookupControlTable>(plan.actions[2].action).records.pop_back();
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("entry exceeds output bit width") {
        plan.control_tables[0].entries[1] = 4;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("input expression references lookup output before assignment") {
        std::get<LookupControlTable>(plan.actions[2].action).inputs[0] =
            AffineBool::symbol(SymbolId{2});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}

TEST_CASE("Sampling plan validates and formats conditioned frame rotations") {
    SamplingPlan plan;
    plan.num_qubits = 2;
    plan.frame_width = 2;
    plan.peak_active_width = 2;
    plan.num_visible_records = 1;
    plan.symbols = {SymbolKind::Presampled, SymbolKind::Branch};
    plan.presampled_noise_sites = {
        PresampledNoiseSite{0.25, {PresampledNoiseOutcome{SymbolId{0}, 0.25}}},
    };
    plan.actions = {
        PlannedAction{
            0, 0,
            MeasureDormantRandom{0, SymbolId{1}, AffineBool::symbol(SymbolId{1}), RecordSlot{0}}},
        PlannedAction{0, 1, RotateFramePauli{FramePauli{{1}, {0}}, 0.25, AffineBool{}}},
        PlannedAction{1, 2,
                      RotateFramePauli{FramePauli{{2}, {0}}, 0.3, AffineBool::symbol(SymbolId{0}),
                                       AffineBool::symbol(SymbolId{1})}},
    };

    REQUIRE_NOTHROW(plan.validate());
    CHECK(plan.inspect_action(1).find("condition=") == std::string::npos);
    CHECK(plan.inspect_action(2).find("ROTATE_FRAME X1 half_turns=0.3 sign=s0 condition=s1") !=
          std::string::npos);
    CHECK(plan.inspect_action_compact(2).find("condition=s1") != std::string::npos);

    const clifft::sampling::ExecutablePlan executable(plan);
    CHECK(executable.inspect_action(1).find("condition=") == std::string::npos);
    CHECK(executable.inspect_action(2).find("condition=e") != std::string::npos);
    CHECK(executable.trajectory_divergence().sign_dormant_measurements == 1);

    SECTION("condition references out-of-range symbol") {
        std::get<RotateFramePauli>(plan.actions[2].action).condition =
            AffineBool::symbol(SymbolId{5});
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
    SECTION("condition references symbol before assignment") {
        std::swap(plan.actions[0], plan.actions[2]);
        plan.actions[0].active_before = 0;
        plan.actions[0].active_after = 1;
        plan.actions[1].active_before = 1;
        plan.actions[1].active_after = 2;
        plan.actions[2].active_before = 2;
        plan.actions[2].active_after = 2;
        REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
    }
}
