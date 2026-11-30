// Optimizer pass and compilation pipeline benchmarks for the CPU canary.

#include "clifft/api/program.h"
#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/active_width_schedule_pass.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/optimizer/peephole.h"
#include "clifft/optimizer/phase_polynomial_pass.h"
#include "clifft/optimizer/schedule_dependence.h"
#include "clifft/optimizer/statevector_squeeze_pass.h"
#include "clifft/sampling/planner.h"

#include "support.h"

#include <benchmark/benchmark.h>
#include <cstdint>
#include <sstream>
#include <string>

using namespace clifft;
using namespace clifft::bench;

namespace {

HirModule parallel_t_hir(uint32_t num_qubits) {
    std::ostringstream source;
    source << "T";
    for (uint32_t qubit = 0; qubit < num_qubits; ++qubit) {
        source << " " << qubit;
    }
    return trace(parse(source.str()));
}

// Prepares the incumbent ActiveWidthSchedulePass::run() times below: parsed
// and traced, then PeepholeFusionPass and StatevectorSqueezePass, matching
// the pipeline the pass is documented to follow and never the full default
// manager, so a later default-pipeline change cannot fold the scheduling
// pass into this preparation step and time it twice.
HirModule prepare_for_schedule_pass(const char* fixture_name) {
    auto hir = trace(parse_file(fixture(fixture_name)));
    PeepholeFusionPass{}.run(hir);
    StatevectorSqueezePass{}.run(hir);
    return hir;
}

// Expansion-only suffixes have no useful bypass destination. This wide convoy
// catches accidental per-T full-mask commutation scans in squeeze planning.
void squeeze_parallel_t(benchmark::State& state) {
    auto hir = parallel_t_hir(8192);
    if (hir.ops.size() != 8192) {
        state.SkipWithError("unexpected parallel-T HIR size");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        StatevectorSqueezePass{}.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// Each measurement moves left across the noise site of every other qubit and
// stops at its own, so the cost is the number of measurement-noise checks on a
// register that spans many mask words.
void squeeze_measure_wide_noise(benchmark::State& state) {
    constexpr uint32_t kQubits = 2048;
    std::ostringstream source;
    for (uint32_t qubit = 0; qubit < kQubits; ++qubit) {
        source << "DEPOLARIZE1(0.001) " << qubit << "\n";
    }
    for (uint32_t qubit = 0; qubit < kQubits; ++qubit) {
        source << "M " << qubit << "\n";
    }
    const HirModule original = trace(parse(source.str()));
    HirModule validation = original;
    StatevectorSqueezePass{}.run(validation);
    if (validation.ops.size() != 2 * kQubits || validation.ops[0].op_type() != OpType::NOISE ||
        validation.ops[1].op_type() != OpType::MEASURE) {
        state.SkipWithError("unexpected wide-noise squeeze order");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto hir = original;
        StatevectorSqueezePass{}.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// Unsupported observers must end collection immediately, rather than making
// each new region inspect the same long suffix again.
void phase_measurement_barriers(benchmark::State& state, int64_t size) {
    std::string source = "H 0\n";
    for (int64_t i = 0; i < size; ++i) {
        source += "T 0\nMX 0\n";
    }
    const auto original = trace(parse(source));
    for ([[maybe_unused]] auto _ : state) {
        auto hir = original;
        PhasePolynomialPass pass;
        pass.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// Repeated Clifford extraction should transform each input operation once,
// without walking the remaining circuit for every removed factor.
void phase_clifford_regions(benchmark::State& state, int64_t size) {
    std::string source;
    for (int64_t i = 0; i < size; ++i) {
        source += "H 0\nT 0\nT 0\n";
    }
    const auto original = trace(parse(source));
    for ([[maybe_unused]] auto _ : state) {
        auto hir = original;
        PhasePolynomialPass pass;
        pass.run(hir);
        benchmark::DoNotOptimize(hir.final_tableau);
    }
}

// Forty independent axes repeatedly exhaust the default 32-variable cap,
// exposing collection costs across many rank-limited regions.
void phase_rank_limited_region(benchmark::State& state, int64_t size) {
    std::ostringstream source;
    for (int64_t i = 0; i < size; ++i) {
        source << "TPP X" << (i % 40) << "\n";
    }
    HirModule original = trace(parse(source.str()));
    if (original.ops.size() != static_cast<size_t>(size) || original.num_qubits != 40) {
        state.SkipWithError("unexpected rank-limited HIR");
        return;
    }
    // Measure the phase rewrite alone, without provenance or frame updates.
    original.source_map.clear();
    original.final_tableau.reset();
    for ([[maybe_unused]] auto _ : state) {
        auto hir = original;
        PhasePolynomialPass pass;
        pass.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// Postselection lookahead must stop once no eligible measurements remain in the
// bounded horizon, rather than scanning the remaining suffix on every region.
void phase_postselection(benchmark::State& state, int64_t size) {
    std::string source = "H 0\nM 1\nDETECTOR rec[-1]\n";
    for (int64_t i = 0; i < size; ++i) {
        source += "T 0\nH 0\n";
    }
    source += "M 0\n";
    auto original = trace(parse(source));
    original.postselection.mask = {1};
    for ([[maybe_unused]] auto _ : state) {
        auto hir = original;
        PhasePolynomialPass pass;
        pass.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// Cultivation combines parsing, optimization, postselection planning, and
// active-state lowering, protecting the complete compiler pipeline's latency.
void compile_plan_cultivation_d5(benchmark::State& state) {
    // Keep filesystem behavior outside the compiler pipeline being measured.
    const auto source = read_fixture("cultivation_d5.stim");
    const auto validation = compile_text(source);
    if (validation.peak_active_width() != 10) {
        state.SkipWithError("unexpected cultivation active width");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto plan = compile_text(source);
        benchmark::DoNotOptimize(plan);
    }
}

// Reconstruction lowers noise parities onto auxiliary wires. Time both output
// variants and their optimization pipelines as well as the original plan.
void compile_reconstruction_msc_d5(benchmark::State& state) {
    const auto text = read_fixture("reconstruction_msc_d5.stim");
    const auto compile = [&] {
        const auto source = parse(text);
        auto hir = trace(source);
        default_hir_pass_manager().run(hir);
        return Program::compile(source, hir, true);
    };
    const auto validation = compile();
    for (bool records : {false, true}) {
        if (!validation.uses_reconstruction(records) ||
            validation.sampling_plan(records).peak_active_width() != 6) {
            state.SkipWithError("MSC reconstruction did not select width six");
            return;
        }
    }
    for ([[maybe_unused]] auto _ : state) {
        auto program = compile();
        benchmark::DoNotOptimize(program);
    }
}

// End-to-end compile timing through the scheduling pass: each iteration
// copies a freshly parsed-and-traced HIR, then runs the full
// Peephole+Squeeze+Schedule+plan_sampling pipeline the pass is documented
// to follow, protecting the complete compile path a production pipeline
// with scheduling enabled would pay -- not just the pass's own run() cost
// schedule_pass_coherent_d5_r5 below isolates.
void compile_schedule_plan_coherent_d5_r5(benchmark::State& state) {
    const HirModule source = trace(parse_file(fixture("coherent_d5_r5.stim")));
    HirModule validation = source;
    PeepholeFusionPass{}.run(validation);
    StatevectorSqueezePass{}.run(validation);
    ActiveWidthSchedulePass{}.run(validation);
    const sampling::SamplingPlan validation_plan = sampling::plan_sampling(validation);
    if (validation_plan.peak_active_width != 13) {
        state.SkipWithError("unexpected coherent d5 r5 scheduled plan peak");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        HirModule hir = source;
        PeepholeFusionPass{}.run(hir);
        StatevectorSqueezePass{}.run(hir);
        ActiveWidthSchedulePass{}.run(hir);
        auto plan = sampling::plan_sampling(hir);
        benchmark::DoNotOptimize(plan);
    }
}

// coherent_d5_r5 is the corpus's slow fixture for this pass: its beam
// search branches on tens of simultaneously-ready, mutually independent
// expanding rotations at many steps, so this benchmark protects the
// two-phase scoring cost that keeps that branching affordable. Each
// iteration copies the prepared HIR fresh so it always times a first-time
// schedule rather than a no-op repeat on an already-scheduled HIR.
void schedule_pass_coherent_d5_r5(benchmark::State& state) {
    const HirModule prepared = prepare_for_schedule_pass("coherent_d5_r5.stim");
    HirModule validation = prepared;
    ActiveWidthSchedulePass validation_pass;
    validation_pass.run(validation);
    if (validation_pass.result_peak() != 13) {
        state.SkipWithError("unexpected coherent d5 r5 scheduled peak");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        HirModule hir = prepared;
        benchmark::DoNotOptimize(hir);
        ActiveWidthSchedulePass{}.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// cultivation_d5 is far cheaper than coherent_d5_r5 for this pass, so this
// benchmark protects the pass's typical cost separately from its
// worst-case cost above.
void schedule_pass_cultivation_d5(benchmark::State& state) {
    const HirModule prepared = prepare_for_schedule_pass("cultivation_d5.stim");
    HirModule validation = prepared;
    ActiveWidthSchedulePass validation_pass;
    validation_pass.run(validation);
    if (validation_pass.result_peak() != 10) {
        state.SkipWithError("unexpected cultivation d5 scheduled peak");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        HirModule hir = prepared;
        benchmark::DoNotOptimize(hir);
        ActiveWidthSchedulePass{}.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// Eight independent 256-qubit stabilizer patches across 2,048 qubits (32 mask
// words), each encoding two promoting T gates and one neutral T gate before
// noisy syndrome rounds and X-basis readout. Unscheduled execution promotes
// all eight patches before any readout collapses them; scheduling retires each
// patch before promoting the next while exercising multi-word dependence
// indexing, dormant-subspace updates, and neutral-rotation sinking.
void schedule_pass_wide_low_width_2048(benchmark::State& state) {
    constexpr uint32_t kBlocks = 8;
    constexpr uint32_t kQubitsPerBlock = 256;
    constexpr uint32_t kRounds = 2;
    constexpr uint32_t kMeasPerRound = kBlocks * (kQubitsPerBlock / 2);

    std::ostringstream source;
    for (uint32_t block = 0; block < kBlocks; ++block) {
        const uint32_t base = block * kQubitsPerBlock;
        source << "H " << base << " " << (base + 2) << "\n";
        source << "T " << base << " " << (base + 2) << "\n";
        source << "CX " << base << " " << (base + 2) << "\n";
        source << "T " << (base + 2) << "\n";
        for (uint32_t data = 4; data < kQubitsPerBlock; data += 2) {
            source << "CX " << base << " " << (base + data) << "\n";
        }
    }
    for (uint32_t round = 0; round < kRounds; ++round) {
        for (uint32_t block = 0; block < kBlocks; ++block) {
            const uint32_t base = block * kQubitsPerBlock;
            for (uint32_t q = base; q < base + kQubitsPerBlock; ++q) {
                source << "DEPOLARIZE1(0.001) " << q << "\n";
            }
            for (uint32_t anc_offset = 1; anc_offset < kQubitsPerBlock; anc_offset += 2) {
                const uint32_t anc = base + anc_offset;
                const uint32_t left = base + anc_offset - 1;
                const uint32_t right = base + ((anc_offset + 1) % kQubitsPerBlock);
                source << "R " << anc << "\nCX " << left << " " << anc << "\nCX " << right << " "
                       << anc << "\nM " << anc << "\n";
                if (round > 0) {
                    source << "DETECTOR rec[-1] rec[-" << (1 + kMeasPerRound) << "]\n";
                }
            }
        }
    }
    for (uint32_t block = 0; block < kBlocks; ++block) {
        const uint32_t base = block * kQubitsPerBlock;
        for (uint32_t data = 0; data < kQubitsPerBlock; data += 2) {
            source << "MX " << (base + data) << "\n";
        }
    }

    HirModule prepared = trace(parse(source.str()));
    PeepholeFusionPass{}.run(prepared);
    StatevectorSqueezePass{}.run(prepared);

    HirModule validation = prepared;
    ActiveWidthSchedulePass validation_pass;
    validation_pass.run(validation);
    if (!validation_pass.applied() || validation_pass.incumbent_peak() != 9 ||
        validation_pass.result_peak() != 1) {
        state.SkipWithError("unexpected wide low-width scheduled peak");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        HirModule hir = prepared;
        benchmark::DoNotOptimize(hir);
        ActiveWidthSchedulePass{}.run(hir);
        benchmark::DoNotOptimize(hir.ops.size());
    }
}

// surface_d7_r7 is pure Clifford (no T_GATE/PHASE_ROTATION), so
// ActiveWidthSchedulePass::run() early-exits on it before ever building
// detail::ScheduleDependence -- none of the schedule_pass_* benchmarks
// above ever pay for this build on this fixture. This benchmark
// deliberately bypasses that early exit to measure ScheduleDependence::build()
// in isolation on a noisy QEC circuit with hundreds of movable measurements,
// covering conflict-index construction, commutation checks, and transitive
// ancestor pruning.
void schedule_dependence_build_surface_d7(benchmark::State& state) {
    const HirModule prepared = prepare_for_schedule_pass("surface_d7_r7_p001.stim");
    size_t movable_count = 0;
    for (const auto& op : prepared.ops) {
        movable_count += op.op_type() == OpType::MEASURE || op.op_type() == OpType::T_GATE ||
                         op.op_type() == OpType::PHASE_ROTATION;
    }
    if (prepared.ops.size() != 3925 || movable_count != 482) {
        state.SkipWithError("unexpected surface d7 r7 op or movable count");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        detail::ScheduleDependence dependence = detail::ScheduleDependence::build(prepared);
        benchmark::DoNotOptimize(dependence);
    }
}

BENCHMARK(squeeze_parallel_t)->Name("squeeze_parallel_t_8192");
BENCHMARK(squeeze_measure_wide_noise)->Name("squeeze_measure_wide_noise_2048");
BENCHMARK_CAPTURE(phase_measurement_barriers, 4096, 4096)->Name("phase_measurement_barriers_4096");
BENCHMARK_CAPTURE(phase_clifford_regions, 4096, 4096)->Name("phase_clifford_regions_4096");
BENCHMARK_CAPTURE(phase_rank_limited_region, 32000, 32000)->Name("phase_rank_limited_region_32000");
BENCHMARK_CAPTURE(phase_postselection, 4096, 4096)->Name("phase_postselection_4096");
BENCHMARK(compile_plan_cultivation_d5)->Name("compile_plan_cultivation_d5");
BENCHMARK(compile_reconstruction_msc_d5)->Name("compile_reconstruction_msc_d5");
BENCHMARK(compile_schedule_plan_coherent_d5_r5)->Name("compile_schedule_plan_coherent_d5_r5");
BENCHMARK(schedule_pass_coherent_d5_r5)->Name("schedule_pass_coherent_d5_r5");
BENCHMARK(schedule_pass_cultivation_d5)->Name("schedule_pass_cultivation_d5");
BENCHMARK(schedule_pass_wide_low_width_2048)->Name("schedule_pass_wide_low_width_2048");
BENCHMARK(schedule_dependence_build_surface_d7)->Name("schedule_dependence_build_surface_d7");

}  // namespace
