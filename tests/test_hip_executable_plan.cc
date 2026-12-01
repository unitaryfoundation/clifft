#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/sampling/hip/executable_plan.h"
#include "clifft/sampling/kernels.h"
#include "clifft/sampling/planner.h"
#include "clifft/util/shot_seed_domains.h"

#include "gpu_replay_cases.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

using clifft::sampling::AffineBool;
using clifft::sampling::PresampledNoiseOutcome;
using clifft::sampling::PresampledNoiseSite;
using clifft::sampling::SamplingPlan;
using clifft::sampling::SymbolId;
using clifft::sampling::SymbolKind;
using clifft::sampling::hip::coefficient_bytes_per_shot;
using clifft::sampling::hip::ExecutablePlan;
using clifft::sampling::hip::ExecutionTier;
using clifft::sampling::hip::kMaxSupportedActiveWidth;
using clifft::sampling::hip::select_execution_tier;
using clifft::sampling::hip::detail::ActionTag;

namespace {

SamplingPlan plan_from(std::string_view circuit_text) {
    return clifft::sampling::plan_sampling(clifft::trace(clifft::parse(circuit_text)));
}

}  // namespace

TEST_CASE("HIP sampling has an independent random stream domain") {
    STATIC_REQUIRE(clifft::kHipSamplingExecutorDomain != clifft::kSamplingExecutorDomain);
}

TEST_CASE("HIP device layout sizes coefficient workspace consistently") {
    STATIC_REQUIRE(clifft::sampling::hip::detail::coefficient_state_capacity(0) == 1);
    STATIC_REQUIRE(clifft::sampling::hip::detail::coefficient_scratch_capacity(0) == 1);
    STATIC_REQUIRE(clifft::sampling::hip::detail::coefficient_elements_per_shot(0) == 4);
    STATIC_REQUIRE(clifft::sampling::hip::detail::coefficient_state_capacity(4) == 16);
    STATIC_REQUIRE(clifft::sampling::hip::detail::coefficient_scratch_capacity(4) == 8);
    STATIC_REQUIRE(clifft::sampling::hip::detail::coefficient_elements_per_shot(4) == 48);
}

TEST_CASE("HIP executable lowers existing sampling action names") {
    const SamplingPlan plan = plan_from(R"(
        H 0
        T 0
        M 0
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        EXP_VAL Z0
    )");

    const ExecutablePlan executable(plan);

    REQUIRE(executable.actions().size() == plan.actions.size());
    REQUIRE(executable.actions()[0].tag == ActionTag::PromoteDormantRotation);
    REQUIRE(executable.actions()[1].tag == ActionTag::MeasureActivePauli);
    REQUIRE(executable.actions()[2].tag == ActionTag::WriteDetector);
    REQUIRE((executable.actions()[2].flags & clifft::sampling::hip::detail::kRecordParity) != 0);
    REQUIRE(executable.actions()[3].tag == ActionTag::WriteExpectationValue);
    REQUIRE(executable.actions()[4].tag == ActionTag::WriteObservable);
    REQUIRE((executable.actions()[4].flags & clifft::sampling::hip::detail::kRecordParity) != 0);
    REQUIRE(executable.num_exp_vals() == 1);
}

TEST_CASE("HIP executable inspection identifies packed modification points") {
    using Catch::Matchers::ContainsSubstring;

    const ExecutablePlan executable(plan_from("H 0\nT 0\nM 0\nDETECTOR rec[-1]\n"));
    const std::string diagnostic = executable.inspect();

    REQUIRE(executable.num_actions() == executable.actions().size());
    REQUIRE(executable.packed_bytes() >= executable.actions().size_bytes());
    REQUIRE_THAT(diagnostic, ContainsSubstring("HIP executable: actions="));
    REQUIRE_THAT(diagnostic, ContainsSubstring("PromoteDormantRotation"));
    REQUIRE_THAT(diagnostic, ContainsSubstring("MeasureActivePauli"));
    REQUIRE_THAT(diagnostic, ContainsSubstring("WriteDetector"));
}

TEST_CASE("HIP executable preserves selected output representations") {
    const SamplingPlan plan = plan_from(R"(
        X_ERROR(1) 1
        X_ERROR(1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        READOUT_NOISE(1) rec[-1]
        OBSERVABLE_INCLUDE(1) rec[-1]
    )");
    const ExecutablePlan executable(plan);

    REQUIRE(executable.actions().size() == 4);
    const auto& historical = executable.actions()[2];
    REQUIRE(historical.tag == ActionTag::WriteObservable);
    REQUIRE((historical.flags & clifft::sampling::hip::detail::kRecordParity) == 0);
    const auto& historical_expression = executable.expressions()[historical.expression];
    REQUIRE(historical_expression.term_count == 1);
    const auto& planned_record =
        std::get<clifft::sampling::RecordClassical>(plan.actions[0].action);
    REQUIRE(planned_record.outcome.terms().size() == 1);
    const uint32_t historical_symbol = static_cast<uint32_t>(planned_record.outcome.terms()[0]);
    REQUIRE(historical_symbol != 0);
    REQUIRE(executable.expression_terms()[historical_expression.term_begin] == historical_symbol);

    const auto& current = executable.actions()[3];
    REQUIRE(current.tag == ActionTag::WriteObservable);
    REQUIRE((current.flags & clifft::sampling::hip::detail::kRecordParity) != 0);
    const auto& current_expression = executable.expressions()[current.expression];
    REQUIRE(current_expression.term_count == 1);
    REQUIRE(executable.expression_terms()[current_expression.term_begin] == 0);
}

TEST_CASE("HIP executable packs affine terms and categorical noise") {
    SamplingPlan plan;
    plan.symbols = {SymbolKind::Presampled, SymbolKind::Presampled};
    plan.presampled_noise_sites = {PresampledNoiseSite{
        0.25,
        {PresampledNoiseOutcome{SymbolId{0}, 0.125}, PresampledNoiseOutcome{SymbolId{1}, 0.125}}}};

    const ExecutablePlan executable(plan);

    REQUIRE(executable.noise_sites().size() == 1);
    REQUIRE(executable.noise_outcomes().size() == 2);
    REQUIRE(executable.noise_outcomes()[0].cumulative_probability == 0.125);
    REQUIRE(executable.noise_outcomes()[1].cumulative_probability == 0.25);
}

TEST_CASE("HIP executable flattens shared Pauli preparation") {
    const SamplingPlan plan = plan_from(R"(
        R_X(0.13) 0
        R_Y(-0.27) 1
        R_PAULI(0.31) X0*Y1
        MPP X0*Z1
    )");
    const ExecutablePlan executable(plan);

    bool saw_promotion = false;
    bool saw_rotation = false;
    bool saw_measurement = false;
    for (size_t index = 0; index < plan.actions.size(); ++index) {
        const auto& planned = plan.actions[index];
        const auto& packed = executable.actions()[index];
        if (const auto* rotation =
                std::get_if<clifft::sampling::RotateActivePauli>(&planned.action)) {
            const auto prepared = clifft::sampling::prepare_rotation(
                rotation->pauli, planned.active_before, rotation->half_turns);
            REQUIRE(packed.x == prepared.pauli.x);
            REQUIRE(packed.z == prepared.pauli.z);
            REQUIRE(packed.pair_stride == prepared.pauli.pairing_bit);
            REQUIRE(packed.phase_real == prepared.pauli.even_phase.real());
            REQUIRE(packed.phase_imag == prepared.pauli.even_phase.imag());
            REQUIRE(packed.value0 == prepared.cosine);
            REQUIRE(packed.value1 == prepared.sine);
            saw_rotation = true;
        } else if (const auto* promotion =
                       std::get_if<clifft::sampling::PromoteDormantRotation>(&planned.action)) {
            const auto prepared = clifft::sampling::prepare_promotion(promotion->half_turns);
            REQUIRE(packed.value0 == prepared.cosine);
            REQUIRE(packed.value1 == prepared.sine);
            saw_promotion = true;
        } else if (const auto* measurement =
                       std::get_if<clifft::sampling::MeasureActivePauli>(&planned.action)) {
            const auto prepared = clifft::sampling::prepare_measurement(
                measurement->pauli, planned.active_before, measurement->active_pivot);
            REQUIRE(packed.x == prepared.pauli.x);
            REQUIRE(packed.z == prepared.pauli.z);
            REQUIRE(packed.pair_stride == 0);
            REQUIRE(packed.phase_real == prepared.pauli.even_phase.real());
            REQUIRE(packed.phase_imag == prepared.pauli.even_phase.imag());
            REQUIRE(packed.index2 == prepared.pivot);
            saw_measurement = true;
        }
    }
    REQUIRE(saw_promotion);
    REQUIRE(saw_rotation);
    REQUIRE(saw_measurement);
}

TEST_CASE("HIP executable lowers widths beyond the first device tier") {
    using Catch::Matchers::ContainsSubstring;

    SamplingPlan wide;
    wide.num_qubits = 5;
    wide.initial_active_width = 5;
    wide.peak_active_width = 5;
    const ExecutablePlan lowered(wide);
    REQUIRE(lowered.peak_active_width() == 5);

    SamplingPlan absurd;
    absurd.num_qubits = kMaxSupportedActiveWidth + 1;
    absurd.initial_active_width = kMaxSupportedActiveWidth + 1;
    absurd.peak_active_width = kMaxSupportedActiveWidth + 1;
    REQUIRE_THROWS_WITH(ExecutablePlan(absurd), ContainsSubstring("peak active width"));

    SamplingPlan unbound;
    unbound.symbols = {SymbolKind::Presampled};
    REQUIRE_THROWS_WITH(ExecutablePlan(unbound), ContainsSubstring("presampled symbol"));
}

TEST_CASE("HIP executable identifies cultivation cooperative width") {
    const SamplingPlan plan = clifft::sampling::plan_sampling(
        clifft::trace(clifft::parse_file(CLIFFT_FIXTURES_DIR "/cultivation_d5.stim")));

    REQUIRE(plan.peak_active_width == 10);

    const ExecutablePlan lowered(plan);
    REQUIRE(lowered.peak_active_width() == 10);
    REQUIRE(select_execution_tier(10, sizeof(double), 64u * 1024u) == ExecutionTier::BlockShared);
}

TEST_CASE("HIP tier selection follows the coefficient storage budget") {
    // Per-shot coefficient storage is 3 * 2^k elements: 24 * 2^k bytes FP64.
    REQUIRE(coefficient_bytes_per_shot(10, sizeof(double)) == 24u * 1024u);
    REQUIRE(coefficient_bytes_per_shot(11, sizeof(double)) == 48u * 1024u);
    REQUIRE(coefficient_bytes_per_shot(12, sizeof(double)) == 96u * 1024u);

    constexpr uint64_t kLds64 = 64u * 1024u;    // gfx942
    constexpr uint64_t kLds160 = 160u * 1024u;  // gfx950

    // Narrow plans stay on the thread-per-shot tier regardless of budget.
    REQUIRE(select_execution_tier(4, sizeof(double), kLds64) == ExecutionTier::ThreadPerShot);
    REQUIRE(select_execution_tier(4, sizeof(float), 0) == ExecutionTier::ThreadPerShot);

    REQUIRE(select_execution_tier(11, sizeof(double), kLds64) == ExecutionTier::BlockShared);
    REQUIRE(select_execution_tier(12, sizeof(double), kLds64) == ExecutionTier::BlockGlobal);
    REQUIRE(select_execution_tier(12, sizeof(double), kLds160) == ExecutionTier::BlockShared);
    REQUIRE(select_execution_tier(13, sizeof(double), kLds160) == ExecutionTier::BlockGlobal);

    // FP32 fits one more active coordinate in the same memory.
    REQUIRE(select_execution_tier(12, sizeof(float), kLds64) == ExecutionTier::BlockShared);
    REQUIRE(select_execution_tier(13, sizeof(float), kLds160) == ExecutionTier::BlockShared);

    REQUIRE(select_execution_tier(20, sizeof(double), kLds160) == ExecutionTier::BlockGlobal);
    REQUIRE(select_execution_tier(23, sizeof(double), kLds160) == ExecutionTier::BlockGlobal);
}

TEST_CASE("HIP replay circuits preserve visible and hidden record layout") {
    for (const auto& test_case : clifft::test::kGpuReplayCases) {
        CAPTURE(test_case.name);
        const ExecutablePlan executable(plan_from(test_case.circuit));
        REQUIRE(executable.num_visible_records() == test_case.visible);
        REQUIRE(executable.num_records() == test_case.visible + test_case.hidden);
        REQUIRE(executable.peak_active_width() >= test_case.min_active_width);
        if (test_case.hidden != 0 && test_case.min_active_width != 0) {
            REQUIRE(std::ranges::any_of(executable.actions(), [&](const auto& action) {
                return action.tag == ActionTag::MeasureActivePauli &&
                       action.index1 >= test_case.visible;
            }));
        }
    }
    const ExecutablePlan batched(plan_from(clifft::test::kResetBatchCircuit));
    REQUIRE(batched.num_visible_records() == 2);
    REQUIRE(batched.num_records() == 3);
    REQUIRE(batched.peak_active_width() >= 1);
}

TEST_CASE("HIP execution rejects a plan with a runtime Clifford frame") {
    const std::string_view circuit = "H 0 1\nMPP Z0*Z1\nT 0\nT_DAG 1\nH 0 1\nM 0 1\n";
    REQUIRE_NOTHROW(ExecutablePlan(plan_from(circuit)));
    const SamplingPlan frame = clifft::sampling::plan_sampling(
        clifft::trace(clifft::parse(circuit)), {.runtime_frame = true});
    REQUIRE(frame.frame_width != 0);
    REQUIRE_THROWS_AS(ExecutablePlan(frame), std::invalid_argument);
}

TEST_CASE("HIP execution rejects a plan with control tables") {
    const SamplingPlan plan = plan_from("CONTROL_TABLE[lut](1, 0)\nM 0\nMCONTROL[lut] rec[-1]\n");
    REQUIRE_THROWS_WITH(ExecutablePlan(plan), Catch::Matchers::ContainsSubstring("control tables"));
}
