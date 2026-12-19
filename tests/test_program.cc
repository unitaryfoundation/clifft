#include "clifft/api/program.h"
#include "clifft/api/reference_syndrome.h"
#include "clifft/api/sampling_preparation.h"
#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/active_width_analysis.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/optimizer/peephole.h"
#include "clifft/optimizer/phase_polynomial.h"
#include "clifft/sampling/batch/executor.h"
#include "clifft/sampling/batch/tuning.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sampler.h"

#include "instrument_test_helpers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace clifft::test {

namespace {

using sampling::BatchNoiseMode;
using sampling::BatchOutputMode;

constexpr std::array kNoiseModes = {BatchNoiseMode::Dense, BatchNoiseMode::Sparse,
                                    BatchNoiseMode::SiteSparse, BatchNoiseMode::SiteRows};

// The first detector is postselected when its mask entry is set. The expectation
// probe and the record outputs exist only in the compiled plan.
Program compile_preparation_program(std::vector<uint8_t> postselection_mask) {
    const auto source = parse(R"(
        H 0
        T 0
        EXP_VAL X0
        DEPOLARIZE1(0.05) 0
        H 0
        M 0
        DETECTOR rec[-1]
        H 1
        T 1
        H 1
        M(0.1) 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    )");
    auto hir = trace(source);
    hir.postselection.mask = std::move(postselection_mask);
    return Program::compile(source, hir, false);
}

}  // namespace

TEST_CASE("Program preserves the original plan across bounded reconstruction failures",
          "[reconstruction]") {
    const auto source = parse("H 0 1\nT 0 1\nH 0 1\nM 0 1\nDETECTOR rec[-1]\n");
    const auto hir = trace(source);
    const auto original = Program::compile(source, hir, false);
    REQUIRE(original.original().peak_active_width() == 2);
    for (bool keep_records : {false, true}) {
        REQUIRE_FALSE(original.uses_reconstruction(keep_records));
        REQUIRE(&original.sampling_plan(keep_records) == &original.original());
    }
    const auto selected = Program::compile(source, hir, true);
    for (bool keep_records : {false, true}) {
        REQUIRE(selected.uses_reconstruction(keep_records));
        REQUIRE(selected.sampling_plan(keep_records).peak_active_width() == 1);
    }
    REQUIRE(selected.original().inspect() == original.original().inspect());
    auto limits = ReconstructionLimits{};
    limits.max_operations = source.nodes.size();
    const auto at_source_limit = Program::compile(source, hir, true, limits);
    --limits.max_operations;
    const auto oversized = Program::compile(source, hir, true, limits);
    for (bool keep_records : {false, true}) {
        REQUIRE(at_source_limit.uses_reconstruction(keep_records));
        REQUIRE(at_source_limit.sampling_plan(keep_records).inspect() ==
                selected.sampling_plan(keep_records).inspect());
    }
    limits = {};
    limits.max_dilation_qubits = 1;
    const auto bounded = Program::compile(source, hir, true, limits);
    for (const auto* fallback : {&bounded, &oversized}) {
        for (bool keep_records : {false, true}) {
            REQUIRE_FALSE(fallback->uses_reconstruction(keep_records));
            REQUIRE_FALSE(fallback->reconstruction_fallback_reason(keep_records).empty());
            REQUIRE(&fallback->sampling_plan(keep_records) == &fallback->original());
            REQUIRE(fallback->original().inspect() == original.original().inspect());
        }
    }
}

// `pairs` Bell pairs whose T and T_DAG cancel unless an X error flips one sign,
// and `plain` qubits with one T gate. Planned in this order, a pair needs an
// active qubit in the ordinary plan and none on a runtime Clifford frame; a
// plain qubit needs one either way.
Circuit signed_pairs(uint32_t pairs, uint32_t plain) {
    std::string prepare;
    std::string rotate;
    std::string measure;
    for (uint32_t p = 0; p < pairs; ++p) {
        const std::string a = std::to_string(2 * p);
        const std::string b = std::to_string(2 * p + 1);
        prepare += "H " + a + "\nCX " + a + " " + b + "\nX_ERROR(0.05) " + a + "\n";
        rotate += "T " + a + "\nT_DAG " + b + "\n";
        measure += "MPP X" + a + "*X" + b + "\n";
    }
    for (uint32_t q = 2 * pairs; q < 2 * pairs + plain; ++q) {
        prepare += "H " + std::to_string(q) + "\n";
        rotate += "T " + std::to_string(q) + "\n";
        measure += "H " + std::to_string(q) + "\nM " + std::to_string(q) + "\n";
    }
    return parse(prepare + rotate + measure);
}

TEST_CASE("Staged lowering respects the dense width limit in the supplied HIR order") {
    const sampling::SamplingPlanOptions frame{.runtime_frame = true};
    auto hir = trace(signed_pairs(0, kDenseActiveWidthLimit));
    REQUIRE_THROWS_AS(Program::lower(hir, frame), std::overflow_error);
    default_hir_pass_manager().run(hir);
    REQUIRE(Program::lower(hir, frame).original().peak_active_width() == 1);
}

TEST_CASE("A live frame enforces the dense limit on guaranteed promotions",
          "[runtime_frame][reconstruction]") {
    // The signed pair starts a frame. Each subsequent rotation acts on a
    // fresh coordinate, while reconstruction can measure them one at a time.
    std::string targets;
    for (uint32_t i = 0; i < kDenseActiveWidthLimit - 1; ++i) {
        targets += " " + std::to_string(i + 4);
    }
    const std::string prefix =
        "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nMX 2\nR_X(0.137)" + targets + "\n";

    // The random measurement can disable the last promotion.
    const auto conditional = trace(parse(prefix + "CR_X(0.137) rec[-1] 3\n"));
    const auto plan = sampling::plan_sampling(conditional, {.runtime_frame = true});
    REQUIRE(plan.frame_width >= kDenseActiveWidthLimit);
    REQUIRE(plan.peak_width_lower_bound == kDenseActiveWidthLimit - 1);

    const Circuit source = parse(prefix + "R_X(0.137) 3\nM 3" + targets + "\n");
    const HirModule hir = trace(source);
    REQUIRE_THROWS_AS(Program::lower(hir, {.runtime_frame = true}), std::overflow_error);
    for (auto frame : {std::optional<bool>{true}, std::optional<bool>{}}) {
        CAPTURE(frame);
        const Program program = Program::compile(source, hir, std::nullopt, {}, frame);
        REQUIRE_FALSE(program.has_original());
        REQUIRE(program.sampling_plan(true).peak_active_width() == 1);
    }
}

TEST_CASE("Program keeps a runtime Clifford frame plan on request") {
    const Circuit source = signed_pairs(4, 1);
    const HirModule hir = trace(source);
    const auto compile = [&](std::optional<bool> runtime_frame) {
        return Program::compile(source, hir, false, {}, runtime_frame);
    };
    const Program ordinary = compile(false);
    REQUIRE_FALSE(ordinary.original().uses_runtime_frame());
    REQUIRE(ordinary.original().peak_active_width() == 5);
    REQUIRE_FALSE(ordinary.runtime_frame_fallback_reason().empty());

    const Program frame = compile(true);
    REQUIRE(frame.original().uses_runtime_frame());
    REQUIRE(frame.original().peak_active_width() == 1);
    REQUIRE(frame.runtime_frame_fallback_reason().empty());
    REQUIRE(frame.num_visible_records() == ordinary.num_visible_records());
    REQUIRE(&frame.sampling_plan(true) == &frame.original());

    // The frame plan starts from the source circuit, whatever passes ran on
    // the given HIR, unless original_hir_unoptimized tells compile() to reuse
    // original_hir without re-tracing.
    HirModule optimized = hir;
    default_hir_pass_manager().run(optimized);
    const std::string after_passes =
        sampling::ExecutablePlan(sampling::plan_sampling(optimized, {.runtime_frame = true}))
            .inspect();
    REQUIRE(after_passes != frame.original().inspect());
    REQUIRE(Program::compile(source, optimized, false, {}, true).original().inspect() ==
            frame.original().inspect());
    REQUIRE(Program::compile(source, optimized, false, {}, true, /*original_hir_unoptimized=*/true)
                .original()
                .inspect() == after_passes);

    // A circuit without a sign that varies keeps its ordinary plan.
    const Circuit fixed = parse("H 0 1\nT 0 1\nCX 0 1\nT 1\nH 0 1\nM 0 1\n");
    const HirModule fixed_hir = trace(fixed);
    const Program unchanged = Program::compile(fixed, fixed_hir, false, {}, true);
    REQUIRE_FALSE(unchanged.original().uses_runtime_frame());
    REQUIRE_FALSE(unchanged.runtime_frame_fallback_reason().empty());
    REQUIRE(unchanged.original().inspect() ==
            Program::compile(fixed, fixed_hir, false).original().inspect());
}

TEST_CASE("Automatic runtime frame selection needs a wide plan and a clear reduction") {
    struct Case {
        uint32_t pairs;
        uint32_t plain;
        bool selected;
    };
    // The ordinary width is pairs + plain and the frame's is plain.
    // At the dense limit the ordinary plan overflows, so a frame can win
    // even when the reduction is below the usual margin.
    const Case cases[] = {{16, 0, true},
                          {15, 0, false},
                          {4, 12, true},
                          {3, 13, false},
                          {3, kDenseActiveWidthLimit - 4, false},
                          {3, kDenseActiveWidthLimit - 3, true}};
    for (const Case& c : cases) {
        CAPTURE(c.pairs, c.plain);
        const Circuit source = signed_pairs(c.pairs, c.plain);
        const HirModule hir = trace(source);
        const Program automatic = Program::compile(source, hir, false, {}, std::nullopt);
        REQUIRE(automatic.original().uses_runtime_frame() == c.selected);
        REQUIRE(automatic.runtime_frame_fallback_reason().empty() == c.selected);
        REQUIRE(automatic.original().peak_active_width() ==
                (c.selected ? c.plain : c.pairs + c.plain));
    }
    // Below the width floor the choice is made before a frame is planned, so
    // the reason is the same with and without a signed region.
    const Circuit narrow_fixed = parse("H 0 1\nT 0 1\nCX 0 1\nT 1\nH 0 1\nM 0 1\n");
    const HirModule narrow_fixed_hir = trace(narrow_fixed);
    const Circuit narrow_signed = signed_pairs(3, 0);
    const std::string floor_reason =
        Program::compile(narrow_signed, trace(narrow_signed), false, {}, std::nullopt)
            .runtime_frame_fallback_reason();
    REQUIRE(Program::compile(narrow_fixed, narrow_fixed_hir, false, {}, std::nullopt)
                .runtime_frame_fallback_reason() == floor_reason);
    REQUIRE(Program::compile(narrow_fixed, narrow_fixed_hir, false, {}, true)
                .runtime_frame_fallback_reason() != floor_reason);

    // An ordinary plan too wide for a dense state leaves only the frame plan.
    const Circuit wide = signed_pairs(70, 0);
    const HirModule wide_hir = trace(wide);
    REQUIRE_THROWS_AS(Program::compile(wide, wide_hir, false), std::overflow_error);
    const Program rescued = Program::compile(wide, wide_hir, false, {}, std::nullopt);
    REQUIRE(rescued.has_original());
    REQUIRE(rescued.original().uses_runtime_frame());
    REQUIRE(rescued.original().peak_active_width() == 0);
}

TEST_CASE("A winning frame skips ordinary plan construction", "[runtime_frame]") {
    const auto compile = [](uint32_t pairs) {
        const auto source = signed_pairs(pairs, 16 - pairs);
        auto hir = trace(source);
        // The frame starts from a fresh trace, so only ordinary lowering
        // sees this truncated prefix. It makes the call observable.
        hir.logical_noise_prefix = {0};
        return Program::compile(source, hir, false, {}, std::nullopt);
    };
    REQUIRE(compile(4).original().uses_runtime_frame());
    REQUIRE_THROWS_AS(compile(3), std::invalid_argument);
}

TEST_CASE("Automatic frame planning fuses rotations when reconstruction is unavailable",
          "[runtime_frame][reconstruction]") {
    // A signed T pair starts the frame. Sixteen fresh rotations promote a
    // coordinate each, but thirteen cancel with their inverses before planning.
    const auto source = parse(R"(
        X_ERROR(0.5) 0
        M 0
        DETECTOR rec[-1]
        H 1
        T 1
        X_ERROR(0.25) 1
        T 1
        R_X(0.137) 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17
        R_X(-0.137) 5 6 7 8 9 10 11 12 13 14 15 16 17
        MX 1
        DETECTOR rec[-1]
        CX 2 5
        M 2 3 4 5
    )");
    auto hir = trace(source);
    const auto requested = Program::compile(source, hir, false, {}, true);
    REQUIRE(requested.original().uses_runtime_frame());
    REQUIRE(requested.original().peak_active_width() == 16);

    ReconstructionLimits limits;
    limits.max_operations = 0;
    const auto bounded = Program::compile(source, hir, std::nullopt, limits, std::nullopt);
    const auto disabled = Program::compile(source, hir, false, {}, std::nullopt);
    for (const auto* program : {&bounded, &disabled}) {
        REQUIRE(program->original().uses_runtime_frame());
        REQUIRE(program->original().peak_active_width() == 3);
    }

    const auto automatic = Program::compile(source, hir, std::nullopt, {}, std::nullopt);
    REQUIRE(automatic.original().peak_active_width() == 17);
    for (bool keep_records : {false, true}) {
        REQUIRE(&bounded.sampling_plan(keep_records) == &bounded.original());
        REQUIRE(automatic.uses_reconstruction(keep_records));
        REQUIRE(automatic.sampling_plan(keep_records).peak_active_width() == 1);
    }

    // The rotations on qubit 5 cancel, so it copies qubit 2 exactly.
    constexpr uint32_t kShots = 256;
    const auto samples = sampling::sample(bounded.sampling_plan(true), kShots, 23);
    REQUIRE(samples.measurements.size() == kShots * 6);
    for (size_t i = 0; i < samples.measurements.size(); i += 6) {
        REQUIRE(samples.measurements[i + 2] == samples.measurements[i + 5]);
    }

    hir.postselection.mask = {1, 0};
    const auto postselected = Program::compile(source, hir, false, {}, std::nullopt);
    REQUIRE_FALSE(postselected.original().uses_runtime_frame());
    REQUIRE(postselected.original().peak_active_width() == 17);
}

TEST_CASE("Frame selection keeps a narrower plan that needs no frame", "[reconstruction]") {
    // T T is an S gate. The ordinary planner activates every qubit for the
    // first T; the frame planner reduces each pair and leaves no frame action.
    const auto circuit = [](uint32_t qubits) {
        std::string all;
        for (uint32_t q = 0; q < qubits; ++q) {
            all += " " + std::to_string(q);
        }
        return parse("H" + all + "\nT" + all + "\nT" + all + "\nH" + all + "\nM" + all + "\n");
    };
    for (const bool automatic : {false, true}) {
        CAPTURE(automatic);
        const std::optional<bool> runtime_frame = automatic ? std::nullopt : std::optional(true);
        const Circuit source = circuit(16);
        const HirModule hir = trace(source);
        const Program ordinary = Program::compile(source, hir, false);
        REQUIRE(ordinary.original().peak_active_width() == 16);
        const Program reduced = Program::compile(source, hir, false, {}, runtime_frame);
        REQUIRE_FALSE(reduced.original().uses_runtime_frame());
        REQUIRE(reduced.original().peak_active_width() == 0);
        REQUIRE_FALSE(reduced.runtime_frame_fallback_reason().empty());
        REQUIRE(reduced.runtime_frame_fallback_reason() !=
                Program::compile(parse("H 0\nM 0\n"), trace(parse("H 0\nM 0\n")), false, {}, true)
                    .runtime_frame_fallback_reason());

        // A reduced plan without a frame runs on every executor, so it is
        // kept however little it saves. Here one qubit gets the second T.
        const Circuit one_pair = parse("H" + std::string(" 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15") +
                                       "\nT 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\nT 0\n"
                                       "H 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n"
                                       "M 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n");
        const HirModule one_pair_hir = trace(one_pair);
        REQUIRE(Program::compile(one_pair, one_pair_hir, false).original().peak_active_width() ==
                16);
        const Program one_fewer =
            Program::compile(one_pair, one_pair_hir, false, {}, runtime_frame);
        REQUIRE_FALSE(one_fewer.original().uses_runtime_frame());
        REQUIRE(one_fewer.original().peak_active_width() == 15);

        // The reduced plan is the only one a dense state can hold.
        const Circuit wide = circuit(kDenseActiveWidthLimit + 5);
        const HirModule wide_hir = trace(wide);
        REQUIRE_THROWS_AS(Program::compile(wide, wide_hir, false), std::overflow_error);
        const Program fits = Program::compile(wide, wide_hir, false, {}, runtime_frame);
        REQUIRE(fits.original().peak_active_width() == 0);
    }
}

TEST_CASE("Frame selection reports what a frame does not support", "[reconstruction]") {
    const std::string pair = "H 0\nCX 0 1\nX_ERROR(0.1) 0\nT 0\nT_DAG 1\n";
    const InstrumentTraceOptions jump = source_dependent_jump_options();
    const Circuit instrumented = parse(pair + "LEVEL_TRANSITION[jump] 0\nM 0 1\n");
    const HirModule instrumented_hir = trace(instrumented, &jump);
    const std::string_view unsupported =
        sampling::runtime_frame_unsupported_reason(instrumented_hir);
    REQUIRE_FALSE(unsupported.empty());
    const Program fallback = Program::compile(instrumented, instrumented_hir, false, {}, true);
    REQUIRE_FALSE(fallback.original().uses_runtime_frame());
    REQUIRE(fallback.runtime_frame_fallback_reason() == unsupported);

    const Circuit probed = parse(pair + "EXP_VAL X0*X1 Z0\nM 0 1\n");
    const HirModule probed_hir = trace(probed);
    REQUIRE(sampling::runtime_frame_unsupported_reason(probed_hir).empty());
    const Program probed_program = Program::compile(probed, probed_hir, false, {}, true);
    REQUIRE(probed_program.original().uses_runtime_frame());
    REQUIRE(probed_program.runtime_frame_fallback_reason().empty());
}

TEST_CASE("Frame selection names the limit that leaves a T region unreduced",
          "[reconstruction][expensive]") {
    // Every pair adds an independent axis to the one T region: one more than
    // the reducer's parity masks hold. The region then keeps a signed rotation
    // for every pair, which no dense state fits.
    const Circuit source = signed_pairs(phase_detail::kMaxParityAxes + 1, 0);
    const std::string limit = std::to_string(phase_detail::kMaxParityAxes);
    try {
        (void)Program::compile(source, trace(source), false, {}, true);
        FAIL("a region beyond the axis limit must not fit a dense state");
    } catch (const std::overflow_error& overflow) {
        REQUIRE(std::string_view(overflow.what()).find(limit) != std::string_view::npos);
    }
}

TEST_CASE("Frame selection keeps an ordinary plan beside a T region left unreduced",
          "[reconstruction]") {
    // A signed Bell pair starts a frame, and the spare measurement ends its
    // region. Then a T layer and its inverse on fresh |+> qubits give the
    // frame planner one axis per qubit, and two T gates about the product of
    // all of them couple every pair of axes. With 640 qubits that is more
    // pairs than the reducer's term limit. Unreduced, the region needs an
    // active qubit per axis in every shot, so the frame plan fails. The
    // peephole pass cancels the layer and fuses the two T gates into a
    // Clifford, so the ordinary plan needs one active qubit, for the pair.
    const auto compile = [](uint32_t fresh) {
        std::string text = "H 0\nCX 0 1\nX_ERROR(0.05) 0\nT 0\nT_DAG 1\nH 2\nM 2\n";
        std::string chain;
        std::string unchain;
        for (uint32_t q = 3; q < 3 + fresh; ++q) {
            const std::string name = std::to_string(q);
            text += "H " + name + "\nT " + name + "\nT_DAG " + name + "\n";
            if (q + 1 < 3 + fresh) {
                const std::string step = "CX " + name + " " + std::to_string(q + 1) + "\n";
                chain += step;
                unchain = step + unchain;
            }
        }
        const std::string last = std::to_string(2 + fresh);
        text += chain + "T " + last + "\nT " + last + "\n" + unchain + "MPP X0*X1\n";
        const Circuit source = parse(text);
        HirModule hir = trace(source);
        PeepholeFusionPass().run(hir);
        return Program::compile(source, hir, false, {}, true);
    };
    const Program reduced = compile(8);
    REQUIRE(reduced.original().uses_runtime_frame());
    REQUIRE(reduced.runtime_frame_fallback_reason().empty());

    const Program program = compile(640);
    REQUIRE_FALSE(program.original().uses_runtime_frame());
    REQUIRE(program.original().peak_active_width() == 1);
    const std::string limit = std::to_string(phase_detail::WideBudget().max_terms);
    REQUIRE(program.runtime_frame_fallback_reason().find(limit) != std::string::npos);
}

TEST_CASE("The reference shot keeps the frame planner's error beside the ordinary one",
          "[reconstruction]") {
    // A T gate on each of 640 |+> qubits needs an active qubit apiece in an
    // ordinary plan. Two more about the product of every Z couple each pair of
    // axes, more pairs than the reducer's term limit, so the frame plan fails
    // as well, and its error is the one that names a limit.
    constexpr uint32_t kQubits = 640;
    std::string text;
    std::string chain;
    std::string unchain;
    std::string product;
    for (uint32_t q = 0; q < kQubits; ++q) {
        const std::string name = std::to_string(q);
        text += "H " + name + "\nT " + name + "\n";
        product += (q == 0 ? "X" : "*X") + name;
        if (q + 1 < kQubits) {
            const std::string step = "CX " + name + " " + std::to_string(q + 1) + "\n";
            chain += step;
            unchain = step + unchain;
        }
    }
    const std::string last = std::to_string(kQubits - 1);
    text += chain + "T " + last + "\nT " + last + "\n" + unchain;
    text += "MPP " + product + "\nDETECTOR rec[-1]\n";
    const HirModule hir = trace(parse(text));
    const std::string limit = std::to_string(phase_detail::WideBudget().max_terms);
    const auto error_of = [&](bool runtime_frame) {
        try {
            (void)compute_reference_syndrome(hir, nullptr, {}, runtime_frame);
        } catch (const std::overflow_error& overflow) {
            return std::string(overflow.what());
        }
        return std::string();
    };
    const std::string ordinary = error_of(false);
    REQUIRE_FALSE(ordinary.empty());
    REQUIRE(ordinary.find(limit) == std::string::npos);
    const std::string with_frame = error_of(true);
    REQUIRE(with_frame.starts_with(ordinary));
    REQUIRE(with_frame.find(limit) != std::string::npos);
}

TEST_CASE("Automatic frame selection takes a reconstruction below its width floor",
          "[reconstruction]") {
    // Bell pairs with a signed T pair each. A second T layer on eight of them
    // can promote one coordinate per pair, so the frame plan's bound is 8 and
    // its shots start at width 0. The second layer matters for full records
    // but drops out of the detectors, which only read the other half of
    // those pairs. Their remaining measurements can be sampled jointly.
    std::string text;
    std::string evens;
    constexpr uint32_t kPairs = 20;
    constexpr uint32_t kSecond = 8;
    for (uint32_t p = 0; p < kPairs; ++p) {
        const std::string a = std::to_string(2 * p);
        const std::string b = std::to_string(2 * p + 1);
        text += "H " + a + "\nCX " + a + " " + b + "\nX_ERROR(0.01) " + a + "\nT " + a +
                "\nT_DAG " + b + "\n";
        if (p < kSecond) {
            evens += " " + a;
        }
    }
    text += "H" + evens + "\nT" + evens + "\nH" + evens + "\n";
    for (uint32_t p = 0; p < kPairs; ++p) {
        const std::string a = std::to_string(2 * p);
        const std::string b = std::to_string(2 * p + 1);
        text += p < kSecond ? "M " + a + "\nMX " + b + "\n" : "MPP X" + a + "*X" + b + "\n";
        text += "DETECTOR rec[-1]\n";
    }
    const Circuit source = parse(text);
    const HirModule hir = trace(source);
    const Program requested = Program::compile(source, hir, std::nullopt, {}, true);
    const Program automatic = Program::compile(source, hir, std::nullopt, {}, std::nullopt);
    for (const Program* program : {&requested, &automatic}) {
        REQUIRE(program->original().uses_runtime_frame());
        REQUIRE(program->original().initial_capacity_width() == 0);
        REQUIRE(program->original().peak_active_width() == kSecond);
    }
    for (bool keep_records : {false, true}) {
        CAPTURE(keep_records);
        REQUIRE(requested.sampling_plan(keep_records).uses_runtime_frame());
        REQUIRE(automatic.uses_reconstruction(keep_records));
        const auto& sampled = automatic.sampling_plan(keep_records);
        REQUIRE(sampled.has_joint_frame_measurements() == !keep_records);
        REQUIRE(sampled.peak_active_width() == (keep_records ? 1 : 0));
    }

    // No shot of this frame plan needs an active qubit: every pair only has
    // its signed T pair, and each check is a product over seven pairs. A
    // static reconstruction needs active qubits, while both frame
    // settings retain joint sampling at width zero.
    constexpr uint32_t kChecked = 28;
    std::string overlapping;
    for (uint32_t p = 0; p < kChecked; ++p) {
        const std::string a = std::to_string(2 * p);
        const std::string b = std::to_string(2 * p + 1);
        overlapping += "H " + a + "\nCX " + a + " " + b + "\nX_ERROR(0.01) " + a + "\nT " + a +
                       "\nT_DAG " + b + "\n";
    }
    for (uint32_t check = 0; check < 24; ++check) {
        std::string product;
        for (const uint32_t offset : {0u, 1u, 2u, 5u, 8u, 13u, 17u}) {
            const uint32_t p = (check + offset) % kChecked;
            product += (product.empty() ? "" : "*") + ("X" + std::to_string(2 * p)) + "*X" +
                       std::to_string(2 * p + 1);
        }
        overlapping += "MPP " + product + "\nDETECTOR rec[-1]\n";
    }
    const Circuit checked = parse(overlapping);
    const HirModule checked_hir = trace(checked);
    const Program without_frame = Program::compile(checked, checked_hir);
    for (bool keep_records : {false, true}) {
        CAPTURE(keep_records);
        const uint32_t reconstructed =
            without_frame.sampling_plan(keep_records).peak_active_width();
        REQUIRE(reconstructed != 0);
        REQUIRE(reconstructed < 16);
    }
    for (const std::optional<bool> setting : {std::optional(true), std::optional<bool>()}) {
        CAPTURE(setting.has_value());
        const Program program = Program::compile(checked, checked_hir, std::nullopt, {}, setting);
        REQUIRE(program.original().uses_runtime_frame());
        REQUIRE(program.original().peak_active_width() == 0);
        for (bool keep_records : {false, true}) {
            CAPTURE(keep_records);
            REQUIRE(program.original().has_joint_frame_measurements());
            REQUIRE(&program.sampling_plan(keep_records) == &program.original());
        }
    }
}

TEST_CASE("A small phase core still needs a joint readout proof",
          "[reconstruction][runtime_frame]") {
    // One signed pair cancels up to a Clifford, but a single conditional
    // turn does not qualify for the joint solver. Static scheduling still
    // drops the last qubit when sampling the detector.
    const auto source = parse(
        "H 0 2\nCX 0 1\nX_ERROR(0.1) 0\nT 0 2\nT_DAG 1\n"
        "MPP X0*X1\nDETECTOR rec[-1]\nH 2\nM 2\n");
    GlobalSamplingReconstructor reconstructor(source);
    const auto trial = reconstructor.reconstruct(ReconstructionOutputs::Detectors, true);
    REQUIRE(trial.reconstruction);
    REQUIRE_FALSE(trial.reconstruction->peak_active_width.has_value());
    const auto program = Program::compile(source, trace(source), std::nullopt, {}, std::nullopt);
    REQUIRE(program.uses_reconstruction(false));
    REQUIRE_FALSE(program.sampling_plan(false).uses_runtime_frame());
    REQUIRE(program.sampling_plan(false).peak_active_width() <
            program.original().peak_active_width());
}

TEST_CASE("Automatic reconstruction counts only unavoidable frame growth",
          "[runtime_frame][reconstruction]") {
    // Four signed T pairs start a frame at width zero.
    const auto signed_ts = [](const std::string& qubits) {
        return "H" + qubits + "\nT" + qubits + "\nX_ERROR(0.05)" + qubits + "\nT" + qubits + "\n";
    };
    const auto prefix = "X_ERROR(0.5) 0\nM 0\nDETECTOR rec[-1]\n" + signed_ts(" 1 2 3 4");

    // Each parity omits one axis. Reconstruction can defer its rotation
    // until the first parity measurement frees a coordinate.
    constexpr uint32_t kAxes = 18;
    std::string targets;
    std::string checks;
    for (uint32_t omit = 0; omit < kAxes; ++omit) {
        targets += " " + std::to_string(5 + omit);
        std::string product;
        for (uint32_t q = 0; q < kAxes; ++q) {
            if (q != omit) {
                product += (product.empty() ? "Z" : "*Z") + std::to_string(5 + q);
            }
        }
        checks += "MPP " + product + "\nDETECTOR rec[-1]\n";
    }
    checks += "MX 1 2 3 4\n";

    // Every X rotation promotes a fresh coordinate on a complete trajectory.
    const auto source = parse(prefix + "R_X(0.137)" + targets + "\n" + checks);
    auto hir = trace(source);
    const auto automatic = Program::compile(source, hir, std::nullopt, {}, std::nullopt);
    const auto requested = Program::compile(source, hir, std::nullopt, {}, true);
    REQUIRE(automatic.original().uses_runtime_frame());
    REQUIRE(automatic.original().initial_capacity_width() == 0);
    REQUIRE(automatic.original().peak_active_width() == kAxes);

    // The first detector can reject the shot before any growth.
    hir.postselection.mask.assign(hir.num_detectors, 0);
    hir.postselection.mask[0] = 1;
    const auto postselected = Program::compile(source, hir, std::nullopt, {}, std::nullopt);
    REQUIRE(postselected.sampling_preparation(true).checks().num_checks() == 1);

    // Here the third T on each axis promotes it only if the X fault fired.
    const auto loose =
        parse(prefix + signed_ts(targets) + "H_YZ" + targets + "\nT" + targets + "\n" + checks);
    const auto loose_hir = trace(loose);
    const auto loose_auto = Program::compile(loose, loose_hir, std::nullopt, {}, std::nullopt);
    const auto loose_off = Program::compile(loose, loose_hir);
    REQUIRE(loose_auto.original().peak_active_width() == kAxes);

    for (bool keep_records : {false, true}) {
        CAPTURE(keep_records);
        REQUIRE(automatic.uses_reconstruction(keep_records));
        REQUIRE(automatic.sampling_plan(keep_records).peak_active_width() == kAxes - 1);
        REQUIRE(requested.sampling_plan(keep_records).uses_runtime_frame());
        REQUIRE(postselected.sampling_plan(keep_records).uses_runtime_frame());
        REQUIRE(loose_off.uses_reconstruction(keep_records));
        REQUIRE(loose_off.sampling_plan(keep_records).peak_active_width() == kAxes - 1);
        REQUIRE(loose_auto.sampling_plan(keep_records).uses_runtime_frame());
    }
}

TEST_CASE("An explicitly requested frame yields to reconstruction only up to its static width",
          "[reconstruction]") {
    // Each loose qubit gets two T gates with a fault between them and, after a
    // basis change, a third. On a frame the pair needs no active qubit and the
    // third T needs one only in shots where the fault fired, which the plan
    // cannot tell: its width bound counts every loose qubit. A plain qubit
    // needs one active qubit in every shot. Reading Z makes the last T on
    // each loose qubit irrelevant, so reconstruction exposes a joint readout.
    // Reading X keeps that T and the static schedule needs one active qubit.
    const auto circuit = [](uint32_t loose, uint32_t plain, bool read_x) {
        std::string prepare;
        std::string rotate;
        std::string turn;
        std::string measure;
        for (uint32_t q = 0; q < loose + plain; ++q) {
            const std::string s = std::to_string(q);
            prepare += "H " + s + "\n";
            if (q < loose) {
                rotate += "T " + s + "\nX_ERROR(0.05) " + s + "\nT " + s + "\n";
                turn += "H_YZ " + s + "\nT " + s + "\n";
                if (read_x)
                    measure += "H " + s + "\n";
                measure += "M " + s + "\nDETECTOR rec[-1]\n";
            } else {
                rotate += "T " + s + "\n";
                measure += "H " + s + "\nM " + s + "\nDETECTOR rec[-1]\n";
            }
        }
        return parse(prepare + rotate + turn + measure);
    };
    struct Case {
        uint32_t plain;
        bool read_x;
        bool reconstructed;
    };
    for (const Case& c :
         {Case{0, false, true}, Case{1, false, true}, Case{0, true, false}, Case{1, true, true}}) {
        CAPTURE(c.plain, c.read_x);
        const Circuit source = circuit(4, c.plain, c.read_x);
        const HirModule hir = trace(source);
        const Program ordinary = Program::compile(source, hir);
        const Program frame = Program::compile(source, hir, std::nullopt, {}, true);
        REQUIRE(frame.original().uses_runtime_frame());
        REQUIRE(frame.original().peak_active_width() == 4 + c.plain);
        REQUIRE(frame.original().initial_capacity_width() == c.plain);
        for (bool keep_records : {false, true}) {
            CAPTURE(keep_records);
            REQUIRE(ordinary.sampling_plan(keep_records).peak_active_width() == 1);
            const auto& sampled = frame.sampling_plan(keep_records);
            REQUIRE((&sampled != &frame.original()) == c.reconstructed);
            REQUIRE(sampled.has_joint_frame_measurements() == !c.read_x);
            if (c.reconstructed) {
                REQUIRE(sampled.peak_active_width() == frame.original().initial_capacity_width());
                REQUIRE(sampled.uses_runtime_frame() == !c.read_x);
            }
            REQUIRE(frame.reconstruction_fallback_reason(keep_records).empty() == c.reconstructed);
        }
    }
}

TEST_CASE("Program optimizes tied reconstruction schedules after lowering", "[reconstruction]") {
    const auto source = parse("H 0\nT 0\nT_DAG 0\nH 0\nM 0\nDETECTOR rec[-1]\n");
    const auto hir = trace(source);
    const auto original = Program::compile(source, hir, false);
    REQUIRE(original.original().peak_active_width() == 1);

    // A tied reconstruction schedule can collapse to width zero after post-lowering passes.
    const auto selected = Program::compile(source, hir);
    for (bool keep_records : {false, true}) {
        REQUIRE(selected.uses_reconstruction(keep_records));
        REQUIRE(selected.sampling_plan(keep_records).peak_active_width() == 0);
    }

    auto limits = ReconstructionLimits{};
    limits.max_lowering_bytes = 0;
    const auto guarded = Program::compile(source, hir, true, limits);
    for (bool keep_records : {false, true}) {
        REQUIRE_FALSE(guarded.uses_reconstruction(keep_records));
        REQUIRE_FALSE(guarded.reconstruction_fallback_reason(keep_records).empty());
        REQUIRE(&guarded.sampling_plan(keep_records) == &guarded.original());
    }
    REQUIRE(guarded.original().inspect() == original.original().inspect());
}

TEST_CASE("Program shares reconstruction preparation across asymmetric output variants",
          "[reconstruction]") {
    // With measurements only and zero detectors/observables, the detector-only
    // variant skips reconstruction while the record-preserving variant still
    // reconstructs from the shared preparation.
    {
        const auto source = parse("H 0 1\nT 0 1\nH 0 1\nM 0 1\n");
        const auto hir = trace(source);
        const auto program = Program::compile(source, hir, true);
        REQUIRE_FALSE(program.uses_reconstruction(false));
        REQUIRE(program.uses_reconstruction(true));
        REQUIRE(program.sampling_plan(true).peak_active_width() == 1);
    }

    // When only the record-preserving schedule exceeds max_schedule_operations,
    // detector-only sampling retains reconstruction while record sampling falls back.
    {
        const auto source = parse(
            "H 0 1 2\nT 0 1 2\nH 0 1 2\nM 0 1 2\nDETECTOR rec[-3]\n"
            "OBSERVABLE_INCLUDE(0) rec[-3]\n");
        const auto hir = trace(source);

        // Detectors schedules 3 rotations + 1 output measurement on 3 qubits (4 + 3 = 7),
        // while Records schedules 3 rotations + 3 distinct output measurements (6 + 3 = 9).
        ReconstructionLimits limits;
        limits.max_schedule_operations = 7;
        const auto program = Program::compile(source, hir, true, limits);
        REQUIRE(program.uses_reconstruction(false));
        REQUIRE_FALSE(program.uses_reconstruction(true));
        REQUIRE_FALSE(program.reconstruction_fallback_reason(true).empty());
        REQUIRE(&program.sampling_plan(true) == &program.original());
    }
}

TEST_CASE("Selective preparation removes unrequested storage and work") {
    using sampling::RecordOutputs;
    const auto program = compile_preparation_program({});
    const auto& original = program.original();
    const auto& syndromes = program.sampling_preparation(RecordOutputs::Syndromes).plan();
    REQUIRE(syndromes.num_visible_records() == 0);
    REQUIRE(syndromes.num_hidden_records() == 1);
    const sampling::BatchExecutor compact_worker(syndromes, 65);
    const sampling::BatchExecutor full_worker(original, 65);
    REQUIRE(compact_worker.record_columns().num_columns() <
            full_worker.record_columns().num_columns());
    REQUIRE(&program.sampling_preparation({RecordOutputs::Syndromes, true}).plan() == &syndromes);
    REQUIRE(syndromes.num_detectors() == original.num_detectors());
    REQUIRE(syndromes.num_observables() == original.num_observables());
    REQUIRE(syndromes.num_exp_vals() == 0);
    REQUIRE(syndromes.estimated_batch_lane_work(BatchOutputMode::Rows) <
            original.estimated_batch_lane_work(BatchOutputMode::Rows));
    const auto& measurements = program.sampling_preparation(RecordOutputs::Measurements).plan();
    REQUIRE(measurements.num_visible_records() == original.num_visible_records());
    REQUIRE(measurements.num_detectors() == 0);
    REQUIRE(measurements.num_observables() == 0);
    REQUIRE(measurements.num_exp_vals() == 0);
    REQUIRE(measurements.num_actions() < original.num_actions());
    const auto& summaries =
        program
            .sampling_preparation(RecordOutputs::Measurements,
                                  {.early_postselection = false, .survivor_counts = true})
            .plan();
    REQUIRE(summaries.num_observables() == original.num_observables());
    REQUIRE(summaries.num_detectors() == 0);
    REQUIRE(&program.sampling_preparation(RecordOutputs::Syndromes) ==
            &Program(program).sampling_preparation(RecordOutputs::Syndromes));
}

TEST_CASE("Program prepares each sampling output once and shares it across copies") {
    const Program program = compile_preparation_program({1, 0});
    const std::string inspected = program.sampling_plan(false).inspect();

    const auto& counts = program.sampling_preparation(false);
    const auto& rows = program.sampling_preparation(true);
    REQUIRE(&program.sampling_preparation(false) == &counts);
    REQUIRE(&program.sampling_preparation(true) == &rows);
    REQUIRE(&rows.plan() == &program.sampling_plan(true));
    REQUIRE(&counts.plan() != &program.sampling_plan(false));

    const auto& compiled = program.sampling_plan(false);
    REQUIRE(counts.plan().num_visible_records() == 0);
    REQUIRE(counts.plan().num_actions() < compiled.num_actions());
    REQUIRE(counts.plan().estimated_batch_lane_work(BatchOutputMode::Rows) ==
            compiled.estimated_batch_lane_work(BatchOutputMode::AggregateSurvivors));
    REQUIRE(rows.plan().num_exp_vals() == 1);

    std::vector<const void*> noise_addresses;
    for (BatchNoiseMode mode : kNoiseModes) {
        const auto& noise = counts.noise(mode);
        REQUIRE(&counts.noise(mode) == &noise);
        REQUIRE(noise.mode() == mode);
        noise_addresses.push_back(&noise);
    }
    std::ranges::sort(noise_addresses);
    REQUIRE(std::ranges::adjacent_find(noise_addresses) == noise_addresses.end());
    REQUIRE(&counts.checks() == &counts.checks());
    REQUIRE(&counts.sharing_key() == &counts.sharing_key());

    REQUIRE(&program.sampling_preparation(false, {.early_postselection = false}) != &counts);

    const Program copy = program;
    REQUIRE(&copy.sampling_preparation(false) == &counts);
    REQUIRE(&copy.original() == &program.original());

    REQUIRE(program.sampling_plan(false).inspect() == inspected);
    REQUIRE(&program.sampling_plan(false) == &program.original());

    const Program unselected = compile_preparation_program({0, 0});
    REQUIRE(&unselected.sampling_preparation(false, {.early_postselection = true}) ==
            &unselected.sampling_preparation(false, {.early_postselection = false}));
}

TEST_CASE("Concurrent first use prepares one shared sampling preparation") {
    const Program program = compile_preparation_program({1, 0});
    constexpr size_t kThreads = 8;
    std::array<std::array<const void*, 4>, kThreads> seen{};
    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    for (size_t thread = 0; thread < kThreads; ++thread) {
        threads.emplace_back([&, thread] {
            while (!start.load()) {
                std::this_thread::yield();
            }
            const auto& preparation = program.sampling_preparation(false);
            seen[thread] = {&preparation, &preparation.noise(BatchNoiseMode::SiteRows),
                            &preparation.checks(), &preparation.sharing_key()};
        });
    }
    start.store(true);
    for (auto& thread : threads) {
        thread.join();
    }
    for (const auto& addresses : seen) {
        REQUIRE(addresses == seen.front());
        for (const void* address : addresses) {
            REQUIRE(address != nullptr);
        }
    }
}

TEST_CASE("Count only sampling reuses dense noise with bounded packed storage") {
    using namespace sampling;
    const auto source = parse_file(std::string(CLIFFT_FIXTURES_DIR) + "/msc_d3.stim");
    auto hir = trace(source);
    hir.postselection.mask.assign(hir.num_detectors, 1);
    default_hir_pass_manager().run(hir);
    const auto program = Program::compile(source, hir, false);
    const auto& preparation = program.sampling_preparation(false, {.early_postselection = false});
    const auto& plan = preparation.plan();
    const auto& dense = preparation.noise(BatchNoiseMode::Dense);
    REQUIRE(dense.num_carriers() > 0);
    REQUIRE(preparation.noise(BatchNoiseMode::SiteSparse).num_carriers() == 0);
    REQUIRE(&preparation.noise(BatchNoiseMode::Dense) == &dense);

    constexpr uint32_t capacity = 256;
    constexpr auto output = BatchOutputMode::AggregateSurvivors;
    for (auto mode : {BatchSamplingMode::Ordinary, BatchSamplingMode::FixedFaults}) {
        CAPTURE(mode);
        const auto dense_bytes =
            batch_detail::batch_worker_storage_bytes(plan, capacity, output, mode, &dense);
        REQUIRE(dense_bytes <
                batch_detail::batch_worker_storage_bytes(plan, capacity, output, mode));
        const uint64_t extra = kDefaultBatchWorkerBudget - dense_bytes;
        const auto policy = resolve_batch_execution_policy(plan, 4096, 1, 1, output, std::nullopt,
                                                           mode, extra, 0, &dense);
        REQUIRE(policy.lane_capacity == capacity);
        REQUIRE(resolve_batch_execution_policy(plan, 4096, 1, 1, output, std::nullopt, mode, extra)
                    .lane_capacity < capacity);
        const auto candidates = batch_detail::batch_tuning_candidates(
            plan, 4096, 1, 1, RecordOutputs::None, mode, extra, {1, 1}, 0, 0, &dense);
        REQUIRE(std::ranges::any_of(candidates, [](const auto& candidate) {
            return candidate.policy.lane_capacity == capacity;
        }));

        const auto sample_counts = [&](const PreparedBatchNoise* noise) {
            return mode == BatchSamplingMode::Ordinary
                       ? sample_survivors(plan, 4096, 73, false, 1, std::nullopt, capacity,
                                          std::nullopt, noise)
                       : sample_k_survivors(plan, 4096, 3, 73, false, 1, std::nullopt, capacity,
                                            std::nullopt, noise);
        };
        const auto expected = sample_counts(nullptr);
        const auto actual = sample_counts(&dense);
        REQUIRE(actual.passed_shots > 0);
        REQUIRE(actual.passed_shots < actual.total_shots);
        REQUIRE(actual.passed_shots == expected.passed_shots);
        REQUIRE(actual.logical_errors == expected.logical_errors);
        REQUIRE(actual.observable_ones == expected.observable_ones);
    }
}

TEST_CASE(
    "Program compiles reconstructed plans when the original HIR exceeds the dense width limit",
    "[reconstruction]") {
    using sampling::RecordOutputs;
    const auto make_wide = [](bool include_syndromes) {
        std::string ancillas;
        std::string parity_cx;
        for (uint32_t q = 2; q < 64; ++q) {
            ancillas += " " + std::to_string(q);
            parity_cx += " " + std::to_string(q) + " 64";
        }
        std::string text =
            "H 0 1" + ancillas + "\nT 0 1" + ancillas + "\nH 0 1\nCX" + parity_cx + "\nM 0 1 64\n";
        if (include_syndromes) {
            text += "DETECTOR rec[-3] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-3]\n";
        }
        return parse(text);
    };

    const auto source = make_wide(true);
    auto hir = trace(source);
    default_hir_pass_manager().run(hir);
    REQUIRE_THROWS_AS(Program::compile(source, hir, false), std::overflow_error);

    // Both output variants reconstruct below kDenseActiveWidthLimit without an original plan.
    const auto both = Program::compile(source, hir, true);
    REQUIRE_FALSE(both.has_original());
    REQUIRE_THROWS_AS(both.original(), std::overflow_error);
    REQUIRE(both.num_qubits() == 65);
    REQUIRE(both.num_visible_records() == 3);
    REQUIRE(both.num_detectors() == 1);
    REQUIRE(both.num_observables() == 1);
    REQUIRE(both.num_exp_vals() == 0);
    REQUIRE_FALSE(both.has_postselection());
    for (bool keep_records : {false, true}) {
        REQUIRE(both.has_sampling_plan(keep_records));
        REQUIRE(both.uses_reconstruction(keep_records));
        REQUIRE(both.reconstruction_fallback_reason(keep_records).empty());
        REQUIRE(both.sampling_plan(keep_records).peak_active_width() == 1);
        REQUIRE(both.sampling_preparation(keep_records).plan().peak_active_width() == 1);
        REQUIRE_THROWS_AS(both.sampling_preparation(keep_records, {.fixed_faults = true}),
                          std::overflow_error);
    }

    // Asymmetric detector-only success: unreferenced graph-state measurements keep
    // retained-record active width >= kDenseActiveWidthLimit while syndromes fit.
    {
        std::string graph_qubits;
        std::string cz_edges;
        constexpr uint32_t kGraphCount = 160;
        for (uint32_t i = 0; i < kGraphCount; ++i) {
            graph_qubits += " " + std::to_string(2 + i);
        }
        for (uint32_t shift : {1U, 17U, 43U, 71U}) {
            for (uint32_t i = 0; i < kGraphCount; ++i) {
                cz_edges += " " + std::to_string(2 + i) + " " +
                            std::to_string(2 + ((i + shift) % kGraphCount));
            }
        }
        const auto detector_only_source = parse(
            "H 0 1" + graph_qubits + "\nT 0 1" + graph_qubits + "\nH 0 1\nCZ" + cz_edges + "\nMX" +
            graph_qubits + "\nM 0 1\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n");
        auto detector_only_hir = trace(detector_only_source);
        default_hir_pass_manager().run(detector_only_hir);
        const auto detector_only = Program::compile(detector_only_source, detector_only_hir, true);
        REQUIRE_FALSE(detector_only.has_original());
        REQUIRE(detector_only.has_sampling_plan(false));
        REQUIRE_FALSE(detector_only.has_sampling_plan(true));
        REQUIRE(detector_only.uses_reconstruction(false));
        REQUIRE_FALSE(detector_only.uses_reconstruction(true));
        REQUIRE(detector_only.reconstruction_fallback_reason(true) ==
                "reconstruction reaches the dense active-width limit");
        REQUIRE(detector_only.sampling_plan(false).peak_active_width() == 1);
        REQUIRE(detector_only.sampling_preparation(RecordOutputs::Syndromes)
                    .plan()
                    .peak_active_width() == 1);
        REQUIRE_THROWS_AS(detector_only.sampling_plan(true), std::overflow_error);
        REQUIRE_THROWS_AS(detector_only.sampling_preparation(true), std::overflow_error);
        REQUIRE_THROWS_AS(detector_only.sampling_preparation(RecordOutputs::Measurements),
                          std::overflow_error);
    }

    // Reconstructed noiseless reference shot succeeds when sequential reference planning overflows.
    {
        std::string ancillas;
        std::string parity_cx;
        for (uint32_t q = 2; q < 64; ++q) {
            ancillas += " " + std::to_string(q);
            parity_cx += " " + std::to_string(q) + " 64";
        }
        const auto noisy_det_source = parse(
            "H 0 1" + ancillas + "\nT 0 1" + ancillas + "\nCX" + parity_cx +
            "\nX 65\nX_ERROR(0.1) 65\nM 64 65\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n");
        const auto noisy_det_hir = trace(noisy_det_source);
        REQUIRE_THROWS_AS(compute_reference_syndrome(noisy_det_hir), std::overflow_error);
        const auto ref = compute_reference_syndrome(noisy_det_hir, &noisy_det_source);
        REQUIRE(ref.detectors == std::vector<uint8_t>{1});
        REQUIRE(ref.observables == std::vector<uint8_t>{1});
    }

    // Random parities sign a T pair on each of 40 Bell pairs, so the sequential
    // reference plan needs 40 active qubits: it plans, and no state holds it.
    // A frame plans the pairs at width zero.
    {
        std::string qubits;
        std::string evens;
        std::string odds;
        std::string parities;
        for (uint32_t p = 0; p < 40; ++p) {
            const std::string a = std::to_string(2 * p);
            const std::string b = std::to_string(2 * p + 1);
            qubits += " " + a + " " + b;
            evens += " " + a;
            odds += " " + b;
            parities += "MPP Z" + a + "*Z" + b + "\n";
        }
        const auto signed_hir = trace(
            parse("H" + qubits + "\n" + parities + "T" + evens + "\nT_DAG" + odds + "\nH" + qubits +
                  "\nM" + qubits + "\nMPAD 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"));
        const auto ref = compute_reference_syndrome(signed_hir, nullptr, {}, true);
        REQUIRE(ref.detectors == std::vector<uint8_t>{1});
        REQUIRE(ref.observables == std::vector<uint8_t>{1});
    }

    // 65 such pairs, chained by CX gates and checked one by one. The default
    // passes split the regions a frame reduces, so the frame reference needs
    // the circuit traced again; from the optimized HIR it stays too wide.
    {
        constexpr uint32_t kPairs = 65;
        std::string text;
        for (uint32_t p = 0; p < kPairs; ++p) {
            const std::string a = std::to_string(2 * p);
            const std::string b = std::to_string(2 * p + 1);
            text +=
                "H " + a + " " + b + "\nMPP Z" + a + "*Z" + b + "\nT " + a + "\nT_DAG " + b + "\n";
        }
        for (uint32_t p = 0; p + 1 < kPairs; ++p) {
            text += "CX " + std::to_string(2 * p) + " " + std::to_string(2 * p + 2) + "\n";
        }
        for (uint32_t p = 0; p < kPairs; ++p) {
            text += "MPP X" + std::to_string(2 * p) + "*X" + std::to_string(2 * p + 1) +
                    "\nDETECTOR rec[-1]\n";
        }
        const auto chained_source = parse(text);
        auto chained_hir = trace(chained_source);
        default_hir_pass_manager().run(chained_hir);
        const auto ref =
            compute_reference_syndrome(chained_hir, nullptr, {}, true, &chained_source);
        REQUIRE(ref.detectors.size() == kPairs);
        // It is the reference of the frame planned from the circuit's own trace.
        REQUIRE(ref.detectors ==
                compute_reference_syndrome(trace(chained_source), nullptr, {}, true).detectors);
    }

    // The frame plan of a reference states a bound that its one shot can
    // reach. Here 44 rotations each activate a qubit: the frame plan starts at
    // width zero and the shot grows to 44, while reconstruction needs none of
    // them for the detector. Reconstruction is preferred to the frame plan.
    {
        std::string rotated;
        std::string parity = "MPP Z8";
        for (uint32_t q = 8; q < 52; ++q) {
            rotated += " " + std::to_string(q);
            if (q != 8) {
                parity += "*Z" + std::to_string(q);
            }
        }
        const auto widening_source = parse(
            "H 0 1 2 3 4 5 6 7\nMPP Z0*Z1 Z2*Z3 Z4*Z5 Z6*Z7\nT 0 2 4 6\nT_DAG 1 3 5 7\nR_X(0.2)" +
            rotated + "\n" + parity +
            "\nMPAD 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n");
        const auto ref = compute_reference_syndrome(trace(widening_source), &widening_source, {},
                                                    true, &widening_source);
        REQUIRE(ref.detectors == std::vector<uint8_t>{1});
        REQUIRE(ref.observables == std::vector<uint8_t>{1});
    }

    // Forty rotations about Z on one qubit raise the frame plan's bound to
    // 40, the width of the sequential plan, although the shot keeps one
    // active qubit. With no reconstruction to turn to, the frame plan is the
    // reference a state can hold.
    {
        constexpr uint32_t kPairs = 40;
        std::string qubits;
        std::string evens;
        std::string odds;
        std::string parities;
        std::string rotations;
        for (uint32_t p = 0; p < kPairs; ++p) {
            const std::string a = std::to_string(2 * p);
            const std::string b = std::to_string(2 * p + 1);
            qubits += " " + a + " " + b;
            evens += " " + a;
            odds += " " + b;
            parities += "MPP Z" + a + "*Z" + b + "\n";
            rotations += "R_Z(0.2) 0\n";
        }
        const auto tied_hir =
            trace(parse("H" + qubits + "\n" + parities + "T" + evens + "\nT_DAG" + odds + "\n" +
                        rotations + "H" + qubits + "\nM" + qubits +
                        "\nMPAD 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"));
        const auto ref = compute_reference_syndrome(tied_hir, nullptr, {}, true);
        REQUIRE(ref.detectors == std::vector<uint8_t>{1});
    }

    // Asymmetric record-only success: zero detectors and observables skip detector reconstruction.
    const auto record_source = make_wide(false);
    auto record_hir = trace(record_source);
    default_hir_pass_manager().run(record_hir);
    const auto record_only = Program::compile(record_source, record_hir, true);
    REQUIRE_FALSE(record_only.has_original());
    REQUIRE_FALSE(record_only.has_sampling_plan(false));
    REQUIRE(record_only.has_sampling_plan(true));
    REQUIRE_FALSE(record_only.uses_reconstruction(false));
    REQUIRE(record_only.uses_reconstruction(true));
    REQUIRE(record_only.sampling_plan(true).peak_active_width() == 1);
    REQUIRE(record_only.sampling_preparation(true).plan().peak_active_width() == 1);
    REQUIRE_THROWS_AS(record_only.sampling_plan(false), std::overflow_error);
    REQUIRE_THROWS_AS(record_only.sampling_preparation(false), std::overflow_error);

    // Compilation fails when neither variant can reconstruct below kDenseActiveWidthLimit.
    ReconstructionLimits tight_dilation;
    tight_dilation.max_dilation_qubits = 1;
    REQUIRE_THROWS_AS(Program::compile(source, hir, true, tight_dilation), std::overflow_error);
}

TEST_CASE("Automatic reconstruction guards small postselected drops and breaks ties by work",
          "[reconstruction]") {
    const auto d5_source = parse_file(std::string(CLIFFT_FIXTURES_DIR) + "/coherent_d5_r5.stim");
    auto d5_hir = trace(d5_source);
    d5_hir.postselection.mask.assign(d5_hir.num_detectors, 1);
    default_hir_pass_manager().run(d5_hir);

    const auto auto_postselected = Program::compile(d5_source, d5_hir);
    const auto forced_postselected = Program::compile(d5_source, d5_hir, true);
    for (bool keep_records : {false, true}) {
        REQUIRE_FALSE(auto_postselected.uses_reconstruction(keep_records));
        REQUIRE(forced_postselected.uses_reconstruction(keep_records));
        REQUIRE(forced_postselected.sampling_plan(keep_records).peak_active_width() + 2 ==
                auto_postselected.sampling_plan(keep_records).peak_active_width());
    }

    auto unselected_hir = trace(d5_source);
    default_hir_pass_manager().run(unselected_hir);
    const auto auto_unselected = Program::compile(d5_source, unselected_hir);
    for (bool keep_records : {false, true}) {
        REQUIRE(auto_unselected.uses_reconstruction(keep_records));
        REQUIRE(auto_unselected.sampling_plan(keep_records).peak_active_width() ==
                forced_postselected.sampling_plan(keep_records).peak_active_width());
    }

    // Small postselected width drops that do not inflate actions keep reconstruction.
    const auto compact_source = parse(R"(
        H 0 1 2
        T 0 1 2
        CX 0 1
        CX 1 2
        T 0 1 2
        H 0 1 2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    )");
    auto compact_hir = trace(compact_source);
    compact_hir.postselection.mask.assign(compact_hir.num_detectors, 1);
    const auto compact_auto = Program::compile(compact_source, compact_hir);
    const auto compact_orig = Program::compile(compact_source, compact_hir, false);
    REQUIRE(compact_auto.uses_reconstruction(false));
    REQUIRE(compact_auto.sampling_plan(false).peak_active_width() + 1 ==
            compact_orig.sampling_plan(false).peak_active_width());
    REQUIRE(compact_auto.sampling_plan(false).num_actions() <=
            compact_orig.sampling_plan(false).num_actions());

    // Equal-width ties select reconstruction when actions do not grow and work is lower,
    // and keep the original otherwise.
    const auto msc3_source = parse_file(std::string(CLIFFT_FIXTURES_DIR) + "/msc_d3.stim");
    auto msc3_hir = trace(msc3_source);
    msc3_hir.postselection.mask.assign(msc3_hir.num_detectors, 1);
    default_hir_pass_manager().run(msc3_hir);
    const auto msc3_auto = Program::compile(msc3_source, msc3_hir);
    const auto msc3_orig = Program::compile(msc3_source, msc3_hir, false);
    REQUIRE(msc3_auto.uses_reconstruction(false));
    REQUIRE(msc3_auto.sampling_plan(false).peak_active_width() ==
            msc3_orig.sampling_plan(false).peak_active_width());

    const auto d3_source = parse_file(std::string(CLIFFT_FIXTURES_DIR) + "/coherent_d3_r3.stim");
    auto d3_hir = trace(d3_source);
    d3_hir.postselection.mask.assign(d3_hir.num_detectors, 1);
    default_hir_pass_manager().run(d3_hir);
    const auto d3_auto = Program::compile(d3_source, d3_hir);
    const auto d3_orig = Program::compile(d3_source, d3_hir, false);
    REQUIRE_FALSE(d3_auto.uses_reconstruction(false));
    REQUIRE(d3_auto.sampling_plan(false).peak_active_width() ==
            d3_orig.sampling_plan(false).peak_active_width());
    REQUIRE(d3_auto.reconstruction_fallback_reason(false) ==
            "original plan has lower or equal estimated work");
}

}  // namespace clifft::test
