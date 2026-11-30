// External-input and noncomputational leakage/loss CPU sampling benchmarks.

#include "clifft/circuit/parser.h"
#include "clifft/noncomp/program.h"
#include "clifft/sampling/batch/executor.h"
#include "clifft/sampling/batch/external_inputs.h"
#include "clifft/sampling/executor.h"

#include "support.h"

#include <benchmark/benchmark.h>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

using namespace clifft;
using namespace clifft::bench;

namespace {

Circuit surface_d7_with_cx_event(GateType event_gate, double rate) {
    const auto source = parse_file(fixture("surface_d7_r7_p001.stim"));
    auto circuit = source.metadata_only_copy();
    for (const auto& node : source.nodes) {
        circuit.nodes.push_back(node);
        if (node.gate == GateType::CX) {
            for (const auto target : node.targets) {
                circuit.nodes.push_back({event_gate, {target}, {rate}});
            }
        }
    }
    return circuit;
}

// Isolate reusable quantum execution; sample_fixed_leakage_surface below also
// measures dynamic input generation, worker setup, and output materialization.
template <bool Packed>
void external_inputs(benchmark::State& state, bool surface) {
    std::string text;
    for (uint32_t round = 0; round < 64; ++round) {
        text += "H 0\nT 0\nZ_ERROR(0.1) 0\nH 0\nM(0.1) 0\nR 0\n";
    }
    const auto plan =
        surface ? compile_circuit(fixture("surface_d7_r7_p001.stim")) : compile_text(text);
    if (surface ? plan.num_batch_noise_carriers() == 0 : plan.peak_active_width() == 0) {
        state.SkipWithError("external input benchmark did not select the expected execution path");
        return;
    }
    constexpr uint32_t shots = 256;
    const auto root = make_seed_root(shots, uint64_t{831});
    sampling::BatchExternalInputs inputs(plan, shots);
    std::vector<uint8_t> noise(static_cast<size_t>(shots) * plan.num_presampled_symbols());
    std::vector<sampling::ReadoutNoiseInput> readout(static_cast<size_t>(shots) *
                                                     plan.num_readout_noise_sites());
    Xoshiro256PlusPlus rng(81);
    const auto set_bit = [](std::span<uint64_t> column, uint32_t lane) {
        column[lane >> 6] |= uint64_t{1} << (lane & 63);
    };
    for (uint32_t lane = 0; lane < shots; ++lane) {
        for (uint32_t input = 0; input < plan.num_presampled_symbols(); ++input) {
            const bool value = rng() % 100 == 0;
            noise[static_cast<size_t>(lane) * plan.num_presampled_symbols() + input] = value;
            if (value) {
                set_bit(inputs.noise(input), lane);
            }
        }
        for (uint32_t site = 0; site < plan.num_readout_noise_sites(); ++site) {
            const bool zero = rng() % 100 == 0;
            const bool one = rng() % 100 == 0;
            readout[static_cast<size_t>(lane) * plan.num_readout_noise_sites() + site] = {zero,
                                                                                          one};
            if (zero) {
                set_bit(inputs.readout_zero(site), lane);
            }
            if (one) {
                set_bit(inputs.readout_one(site), lane);
            }
        }
    }
    if constexpr (Packed) {
        sampling::BatchExecutor executor(plan, shots, sampling::BatchOutputMode::Rows,
                                         sampling::BatchSamplingMode::ExternalInputs);
        for ([[maybe_unused]] auto _ : state) {
            executor.run_batch(root, 0, shots, inputs);
            benchmark::DoNotOptimize(executor.measurement(shots - 1, 0));
        }
    } else {
        sampling::Executor executor(plan, 831);
        for ([[maybe_unused]] auto _ : state) {
            for (uint32_t lane = 0; lane < shots; ++lane) {
                executor.run_shot(std::span(noise).subspan(
                                      static_cast<size_t>(lane) * plan.num_presampled_symbols(),
                                      plan.num_presampled_symbols()),
                                  std::span(readout).subspan(
                                      static_cast<size_t>(lane) * plan.num_readout_noise_sites(),
                                      plan.num_readout_noise_sites()));
                benchmark::DoNotOptimize(executor.visible_records());
            }
        }
    }
    state.SetItemsProcessed(state.iterations() * shots);
    state.counters["active_width"] = plan.peak_active_width();
    state.counters["noise_carriers"] = plan.num_batch_noise_carriers();
}

// Reuse the quantum preparation, but include the classical input walk and all
// per-call allocation and row output costs paid by a prepared-program user.
void sample_fixed_leakage_surface(benchmark::State& state) {
    const auto circuit = surface_d7_with_cx_event(GateType::LEAKAGE, 0.001);
    const PartnerEffect depolarize{.pauli = {0.25, 0.25, 0.25}};
    const auto model = NonComputationalModel::from_spec(
        {1, 0, 0, 0, 0}, {}, {{{1, 0, 0.5, 0.5, 0.5}, {0, 1, 0.5, 0.5, 0.5}}}, {},
        {.leaked = depolarize, .lost = depolarize}, {});
    const NonComputationalProgram program(circuit, model);
    if (program.strategy() != NonComputationalExecution::Fixed) {
        state.SkipWithError("leakage benchmark did not select fixed execution");
        return;
    }
    constexpr uint32_t shots = 2048;
    {
        const auto warmup = program.sample(shots, 831, 1, shots, true);
        if (!warmup.stats || warmup.stats->packed_shots != shots ||
            warmup.stats->batch_size != shots || warmup.stats->peak_active_width != 0) {
            state.SkipWithError("leakage benchmark did not select the expected packed path");
            return;
        }
        if (warmup.stats->packed_classical_shots != shots) {
            state.SkipWithError("leakage benchmark did not generate dynamic packed inputs");
            return;
        }
        state.counters["batch_size"] = warmup.stats->batch_size;
        state.counters["active_width"] = *warmup.stats->peak_active_width;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = program.sample(shots, 831, 1, shots);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * shots);
}

// Protect automatic selection where packed classical work repays a wider
// non-Clifford state.
void sample_fixed_nonclifford_auto(benchmark::State& state) {
    const auto circuit = parse(
        "H 0 1 2 3 4 5\nT 0 1 2 3 4 5\nLOSS(0.001) 6\n"
        "REPEAT 256 {\nX_ERROR(0.001) 6\nM 6\n}\n"
        "H 0 1 2 3 4 5\nM 0 1 2 3 4 5");
    const auto model = NonComputationalModel::from_spec(
        {1, 0, 0, 0, 0}, {}, {{{1, 0, 0.5, 0.5, 0.5}, {0, 1, 0.5, 0.5, 0.5}}}, {}, {}, {});
    const NonComputationalProgram program(circuit, model);
    constexpr uint32_t shots = 2048;
    const auto warmup = program.sample(shots, 831, 1, std::nullopt, true);
    if (program.strategy() != NonComputationalExecution::Fixed || !warmup.stats ||
        warmup.stats->peak_active_width != 6) {
        state.SkipWithError("non-Clifford benchmark did not retain the expected fixed plan");
        return;
    }
    state.counters["batch_size"] = warmup.stats->batch_size;
    state.counters["active_width"] = *warmup.stats->peak_active_width;
    for ([[maybe_unused]] auto _ : state) {
        auto result = program.sample(shots, 831);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * shots);
}

// Skip-gate loss prevents fixed execution; reuse the surface fixture to track
// online frame evolution with resets, Pauli noise, and detector output.
void sample_online_loss_surface(benchmark::State& state) {
    const auto circuit = surface_d7_with_cx_event(GateType::LOSS, 0.001);
    const auto model = NonComputationalModel::from_spec(
        {1, 0, 0, 0, 0}, {}, {{{1, 0, 0.5, 0.5, 0.5}, {0, 1, 0.5, 0.5, 0.5}}}, {});
    const NonComputationalProgram program(circuit, model, NonComputationalExecution::Online);
    constexpr uint32_t shots = 64;
    const auto warmup = program.sample(shots, 831, 1, std::nullopt, true);
    if (program.strategy() != NonComputationalExecution::Online || !warmup.stats ||
        warmup.stats->online_shots != shots || warmup.stats->continuation_compilations != 0 ||
        warmup.stats->peak_active_width != 0 ||
        warmup.measurements.size() != static_cast<size_t>(shots) * circuit.num_measurements ||
        warmup.detectors.size() != static_cast<size_t>(shots) * circuit.num_detectors) {
        state.SkipWithError("loss benchmark did not execute the expected online workload");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = program.sample(shots, 831, 1);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * shots);
}

BENCHMARK_CAPTURE(external_inputs<false>, surface_scalar, true)
    ->Name("external_inputs_surface_d7_scalar_256_shots");
BENCHMARK_CAPTURE(external_inputs<true>, surface_packed, true)
    ->Name("external_inputs_surface_d7_packed_256_shots");
BENCHMARK_CAPTURE(external_inputs<false>, nonclifford_scalar, false)
    ->Name("external_inputs_nonclifford_scalar_256_shots");
BENCHMARK_CAPTURE(external_inputs<true>, nonclifford_packed, false)
    ->Name("external_inputs_nonclifford_packed_256_shots");
BENCHMARK(sample_fixed_leakage_surface)->Name("sample_fixed_leakage_surface_d7_2048_shots");
BENCHMARK(sample_fixed_nonclifford_auto)->Name("sample_fixed_nonclifford_auto_2048_shots");
BENCHMARK(sample_online_loss_surface)->Name("sample_online_loss_surface_d7_64_shots");

}  // namespace
