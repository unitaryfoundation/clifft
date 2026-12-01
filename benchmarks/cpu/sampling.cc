// Standard, native, count-only, and shared survivor CPU sampling benchmarks.

#include "clifft/api/program.h"
#include "clifft/api/sampler.h"
#include "clifft/api/sampling_preparation.h"
#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sampler.h"
#include "clifft/sampling/sharing_executor.h"

#include "support.h"

#include <array>
#include <benchmark/benchmark.h>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>

using namespace clifft;
using namespace clifft::bench;

namespace {

constexpr uint32_t kSharedBatchCapacity = 8192;
constexpr uint32_t kSharedInitialStates = 128;
constexpr uint32_t kSharedShots = 65536;

std::string exp_val_heavy_text(uint32_t num_qubits, uint32_t num_probes) {
    std::ostringstream source;
    for (uint32_t qubit = 0; qubit < num_qubits; ++qubit) {
        source << "H " << qubit << "\n";
    }
    for (uint32_t qubit = 0; qubit + 1 < num_qubits; ++qubit) {
        source << "CX " << qubit << " " << (qubit + 1) << "\n";
    }
    static constexpr const char* basis[3] = {"X", "Y", "Z"};
    for (uint32_t probe = 0; probe < num_probes; ++probe) {
        uint32_t q1 = probe % num_qubits;
        uint32_t q2 = (probe * 7 + 3) % num_qubits;
        uint32_t q3 = (probe * 11 + 5) % num_qubits;
        if (q2 == q1) {
            q2 = (q2 + 1) % num_qubits;
        }
        if (q3 == q1 || q3 == q2) {
            q3 = (q3 + 2) % num_qubits;
        }
        source << "EXP_VAL " << basis[probe % 3] << q1 << "*" << basis[(probe / 3) % 3] << q2 << "*"
               << basis[(probe / 9) % 3] << q3 << "\n";
    }
    return source.str();
}

// Cultivation keeps the quantum width small enough to share thousands of noisy
// trajectories while retaining selected detector checks.
// Reuse compilation across calibration and repetitions within each process.
template <uint32_t Distance>
const Program& shared_cultivation_program() {
    static const Program program = [] {
        const auto name = Distance == 3
                              ? "msc_d3.stim"
                              : "reconstruction_msc_d" + std::to_string(Distance) + ".stim";
        const auto circuit = parse_file(fixture(name.c_str()));
        auto hir = trace(circuit);
        hir.postselection.mask.assign(hir.num_detectors, 1);
        default_hir_pass_manager().run(hir);
        return Program::compile(circuit, hir, true);
    }();
    return program;
}

// One independently built copy of the immutable preparation shared execution
// reads: count-only plan, noise metadata, early checks, and optional grouping key.
class SharedPreparation {
  public:
    SharedPreparation(const Program& program, sampling::BatchNoiseMode mode, bool group)
        : preparation_(program.sampling_plan(false), false, true, true),
          plan_(preparation_.plan()),
          noise_(preparation_.noise(mode)),
          checks_(preparation_.checks()),
          key_(group ? &preparation_.sharing_key() : nullptr) {}

    const sampling::ExecutablePlan& plan() const { return plan_; }
    const sampling::PreparedBatchNoise& noise() const { return noise_; }
    const sampling::EarlyPostselection& checks() const { return checks_; }
    const sampling::SharingKey* key() const { return key_; }

  private:
    SamplingPreparation preparation_;
    const sampling::ExecutablePlan& plan_;
    const sampling::PreparedBatchNoise& noise_;
    const sampling::EarlyPostselection& checks_;
    const sampling::SharingKey* key_;
};

// Inspect the same prepared execution outside timing: a configured call alone
// does not establish that noise rejection and state sharing do useful work.
bool validate_shared_cultivation(benchmark::State& state, const Program& program,
                                 sampling::BatchNoiseMode mode, bool group,
                                 bool expect_reconstruction) {
    const auto& original = program.sampling_plan(false);
    const SharedPreparation prepared(program, mode, group);
    const auto& plan = prepared.plan();
    const auto& checks = prepared.checks();
    const auto* key = prepared.key();
    sampling::SharingExecutor executor(plan, prepared.noise(), checks, kSharedBatchCapacity,
                                       kSharedInitialStates, true, key);
    executor.run_batch(seed_root_from_seed(731), 0, kSharedBatchCapacity);
    if (program.uses_reconstruction(false) != expect_reconstruction ||
        plan.peak_active_width() == 0 || !plan.has_postselection() || checks.num_checks() == 0 ||
        executor.entrance_rejected() == 0 || executor.surviving_shots() == 0 ||
        executor.peak_groups() <= 1 ||
        executor.peak_groups() >= kSharedBatchCapacity - executor.entrance_rejected() ||
        (group && key->num_bits() == 0) ||
        plan.num_expression_registers() >= original.num_expression_registers()) {
        state.SkipWithError("cultivation did not exercise the expected shared preparation");
        return false;
    }
    state.counters["active_width"] = plan.peak_active_width();
    state.counters["reconstructed"] = program.uses_reconstruction(false);
    state.counters["capacity"] = kSharedBatchCapacity;
    state.counters["probe_peak_groups"] = executor.peak_groups();
    return true;
}

// Dense arbitrary two-qubit layers drive the width-10 coefficient-state path
// instead of the mostly Clifford and noise-oriented execution paths below.
void sample_qv10(benchmark::State& state) {
    const auto plan = compile_circuit(fixture("qv10.stim"));
    if (plan.peak_active_width() != 10) {
        state.SkipWithError("unexpected QV-10 active width");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 100, 0);
        benchmark::DoNotOptimize(result);
    }
}

// Sparse noisy QEC with T gates and postselection protects survivor sampling
// at moderate active width.
void sample_cultivation_d5(benchmark::State& state) {
    const auto plan = compile_circuit(fixture("cultivation_d5.stim"));
    if (plan.peak_active_width() != 10) {
        state.SkipWithError("unexpected cultivation active width");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample_survivors(plan, 1000, 0, false);
        benchmark::DoNotOptimize(result);
    }
}

// Most shots reject before the noisy suffix. Retained survivor records keep
// that suffix observable while exposing noise work wasted on rejected shots.
void sample_early_rejection(benchmark::State& state) {
    auto hir = trace(parse(R"(
        X_ERROR(0.99) 0
        M 0
        DETECTOR rec[-1]
        REPEAT 4096 {
            R 1
            DEPOLARIZE1(0.005) 1
            M 1
        }
    )"));
    default_hir_pass_manager().run(hir);
    const std::array<uint8_t, 1> mask{1};
    const sampling::ExecutablePlan plan(sampling::plan_sampling(hir, {.postselection_mask = mask}));
    const auto validation = sampling::sample_survivors(plan, 4096, 0, true, 1, std::nullopt, 1);
    if (!plan.has_postselection() || plan.num_visible_records() != 4097 ||
        validation.passed_shots == 0 || validation.passed_shots >= 410) {
        state.SkipWithError("unexpected early-rejection workload");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample_survivors(plan, 1000, 0, true, 1, std::nullopt, 1);
        benchmark::DoNotOptimize(result);
    }
}

// Coherent QEC protects production squeeze decisions and coefficient-state
// execution at width 13, beyond the width-10 workloads above.
// Raw parities match this fixture's zero ideal reference. Automatic reference
// sampling would retain its injected R_Z errors and choose a random syndrome.
void sample_coherent_d5(benchmark::State& state) {
    const auto plan = compile_circuit(fixture("coherent_d5_r5.stim"));
    if (plan.peak_active_width() != 13) {
        state.SkipWithError("unexpected coherent d5 active width");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 100, 0);
        benchmark::DoNotOptimize(result);
    }
}

// This low-noise Clifford workload keeps most noise sites dormant, making
// symbolic dispatch and gap sampling dominant in the single-word frame regime.
void sample_surface_d7(benchmark::State& state) {
    const auto plan = compile_circuit(fixture("surface_d7_r7_p001.stim"));
    if (plan.peak_active_width() != 0 || plan.num_qubits() > 128) {
        state.SkipWithError("unexpected surface d7 plan shape");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 10000, 0);
        benchmark::DoNotOptimize(result);
    }
}

// High physical noise forces most noise sites to fire, protecting the
// full-mask XOR and popcount path used to compose Pauli errors.
void sample_surface_d5_high_noise(benchmark::State& state) {
    const auto plan = compile_circuit(fixture("surface_d5_r5_p05.stim"));
    if (plan.peak_active_width() != 0 || plan.num_qubits() > 128) {
        state.SkipWithError("unexpected high-noise surface d5 plan shape");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 10000, 0);
        benchmark::DoNotOptimize(result);
    }
}

// The larger Clifford surface workload crosses the single-word frame boundary,
// protecting runtime-width mask handling without active coefficient state.
void sample_surface_d11(benchmark::State& state) {
    const auto plan = compile_circuit(fixture("surface_d11_r11_p001.stim"));
    if (plan.peak_active_width() != 0 || plan.num_qubits() <= 128) {
        state.SkipWithError("unexpected surface d11 plan shape");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 1000, 0);
        benchmark::DoNotOptimize(result);
    }
}

// Weight-three probes protect EXP_VAL frame conjugation and the dormant/active
// split; each probe must walk both halves of the full Pauli mask.
void sample_exp_val(benchmark::State& state) {
    const auto plan = compile_text(exp_val_heavy_text(20, 200));
    if (plan.num_exp_vals() != 200) {
        state.SkipWithError("unexpected EXP_VAL count");
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 100000, 0);
        benchmark::DoNotOptimize(result);
    }
}

// One record, detector, and observable per shot. The output copy sees three
// one-column tables, the opposite regime from the surface-code rows.
void sample_narrow_output(benchmark::State& state) {
    const auto plan =
        compile_text("X_ERROR(0.01) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n");
    for ([[maybe_unused]] auto _ : state) {
        auto result = sampling::sample(plan, 100000, 0);
        benchmark::DoNotOptimize(result);
    }
}

// Complete calls include worker construction and survivor row collection.
void sample_native_cultivation_d5(benchmark::State& state, sampling::SamplingOutputs outputs) {
    const auto& program = shared_cultivation_program<5>();
    const auto warmup = clifft::sample_survivors(program, kSharedShots, 731, outputs);
    if (warmup.execution.executor != sampling::SamplingExecutor::Shared ||
        warmup.passed_shots == 0 || warmup.passed_shots >= kSharedShots ||
        (outputs.syndromes() &&
         warmup.detectors.size() !=
             warmup.passed_shots * outputs.stride(program.original().num_detectors()))) {
        state.SkipWithError("native cultivation did not select shared survivor execution");
        return;
    }
    uint64_t seed = 732;
    for ([[maybe_unused]] auto _ : state) {
        auto result = clifft::sample_survivors(program, kSharedShots, seed++, outputs);
        benchmark::DoNotOptimize(result);
    }
    state.counters["capacity"] = warmup.execution.batch_size;
    state.SetItemsProcessed(state.iterations() * kSharedShots);
}

// Width-zero calls spend their time drawing noise and collecting outputs, so
// these rows follow the automatic batch capacity and noise preparation.
void sample_native_surface_d7(benchmark::State& state, bool postselect,
                              sampling::SamplingOutputs outputs) {
    const auto circuit = parse_file(fixture("surface_d7_r7_p001.stim"));
    auto hir = trace(circuit);
    if (postselect) {
        hir.postselection.mask.assign(hir.num_detectors, 1);
    }
    default_hir_pass_manager().run(hir);
    const Program program = Program::compile(circuit, hir);
    const auto warmup = clifft::sample_survivors(program, kSharedShots, 731, outputs);
    if (program.original().peak_active_width() != 0 ||
        warmup.execution.executor != sampling::SamplingExecutor::Packed ||
        warmup.passed_shots == 0 || (warmup.passed_shots == kSharedShots) == postselect) {
        state.SkipWithError("surface d7 did not run the expected width-zero packed call");
        return;
    }
    uint64_t seed = 732;
    for ([[maybe_unused]] auto _ : state) {
        auto result = clifft::sample_survivors(program, kSharedShots, seed++, outputs);
        benchmark::DoNotOptimize(result);
    }
    state.counters["capacity"] = warmup.execution.batch_size;
    state.SetItemsProcessed(state.iterations() * kSharedShots);
}

// Count-only calls use the public API's selected preparation before worker setup.
void sample_count_only_msc(benchmark::State& state, bool fixed_faults,
                           std::optional<uint32_t> batch_size) {
    const auto& program = shared_cultivation_program<3>();
    const auto& preparation = program.sampling_preparation(
        false,
        {.early_postselection = false, .fixed_faults = fixed_faults, .survivor_counts = true});
    const auto& plan = preparation.plan();
    const auto* noise = &preparation.noise(sampling::BatchNoiseMode::Dense);
    constexpr uint32_t shots = 200'000;
    for ([[maybe_unused]] auto _ : state) {
        auto result = fixed_faults
                          ? sampling::sample_k_survivors(plan, shots, 3, 73, false, 1, std::nullopt,
                                                         batch_size, std::nullopt, noise)
                          : sampling::sample_survivors(plan, shots, 73, false, 1, std::nullopt,
                                                       batch_size, std::nullopt, noise);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * shots);
}

// Pinned shared-execution configurations track steady-state cultivation
// sampling throughput across d3, d5, and d7 after warming preparation.
template <uint32_t Distance>
void sample_shared_cultivation(benchmark::State& state, sampling::BatchNoiseMode mode, bool group) {
    const auto& program = shared_cultivation_program<Distance>();
    if (!validate_shared_cultivation(state, program, mode, group, Distance != 3)) {
        return;
    }
    const SamplingOptions options{.threads = 1,
                                  .batch_size = kSharedBatchCapacity,
                                  .sharing = true,
                                  .group_by_noise = group,
                                  .noise_preparation = mode};
    const auto warmup = clifft::sample_survivors(program, kSharedShots, 731, false, options);
    if (warmup.execution.executor != sampling::SamplingExecutor::Shared ||
        warmup.total_shots != kSharedShots || warmup.passed_shots == 0 ||
        warmup.passed_shots >= warmup.total_shots ||
        warmup.observable_ones.size() != program.original().num_observables()) {
        state.SkipWithError("unexpected shared survivor counts");
        return;
    }
    uint64_t seed = 732;
    for ([[maybe_unused]] auto _ : state) {
        auto result = clifft::sample_survivors(program, kSharedShots, seed++, false, options);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * kSharedShots);
}

// Repeated worker construction from the retained Program. With Program reuse
// this row times per-call worker allocation plus lookup of the shared
// preparation; compilation and sampling dispatch are excluded.
void prepare_shared_cultivation_d5(benchmark::State& state) {
    const auto& program = shared_cultivation_program<5>();
    constexpr auto mode = sampling::BatchNoiseMode::SiteRows;
    if (!validate_shared_cultivation(state, program, mode, true, true)) {
        return;
    }
    const auto make_worker = [&] {
        const auto& preparation = program.sampling_preparation(
            false, {.early_postselection = true, .survivor_counts = true});
        return sampling::SharingExecutor(preparation.plan(), preparation.noise(mode),
                                         preparation.checks(), kSharedBatchCapacity,
                                         kSharedInitialStates, true, &preparation.sharing_key());
    };
    {
        auto warm = make_worker();
        benchmark::DoNotOptimize(warm);
    }
    for ([[maybe_unused]] auto _ : state) {
        auto worker = make_worker();
        benchmark::DoNotOptimize(worker);
    }
}

// First-use cost of the immutable preparation, excluding compilation and
// workers: output compaction, noise metadata, early checks, and grouping metadata.
void prepare_shared_cultivation_d5_first_use(benchmark::State& state) {
    const auto& program = shared_cultivation_program<5>();
    constexpr auto mode = sampling::BatchNoiseMode::SiteRows;
    if (!validate_shared_cultivation(state, program, mode, true, true)) {
        return;
    }
    for ([[maybe_unused]] auto _ : state) {
        SharedPreparation prepared(program, mode, true);
        benchmark::DoNotOptimize(prepared);
    }
}

std::string runtime_frame_rounds_text(uint32_t pairs, uint32_t rounds) {
    std::ostringstream source;
    const uint32_t num_qubits = 2 * pairs;
    for (uint32_t round = 0; round < rounds; ++round) {
        // Prepare Bell pairs coupled by CZ so every pair keeps its Z_{2p} Z_{2p+1}
        // stabilizer (allowing T/T_DAG to cancel in the fixed-sign core) while
        // the X stabilizers span neighboring pairs.
        source << "H";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair);
        }
        source << "\nCX";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair) << " " << (2 * pair + 1);
        }
        source << "\n";
        if (pairs > 1) {
            source << "CZ";
            for (uint32_t pair = 0; pair + 1 < pairs; ++pair) {
                source << " " << (2 * pair + 1) << " " << (2 * (pair + 1));
            }
            source << "\n";
        }
        // Pauli faults before the T layer give each pair's T/T_DAG a shot-
        // dependent sign, triggering conditional Cliffords on the frame.
        source << "X_ERROR(0.015)";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair);
        }
        source << "\nT";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair);
        }
        source << "\nT_DAG";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair + 1);
        }
        // Add two non-cancelling parity T rotations so the fixed-sign core also
        // carries a small active quantum state alongside the frame.
        if (pairs >= 3) {
            source << "\nCX 0 2 2 4\nT 2 4\nCX 2 4 0 2";
        }
        source << "\n";
        // Uncompute the entangling layer and measure + reset every qubit so
        // frame measurements run and fix the full frame state, retiring it
        // before the next round.
        if (pairs > 1) {
            source << "CZ";
            for (uint32_t pair = 0; pair + 1 < pairs; ++pair) {
                source << " " << (2 * pair + 1) << " " << (2 * (pair + 1));
            }
            source << "\n";
        }
        source << "CX";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair) << " " << (2 * pair + 1);
        }
        source << "\nH";
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            source << " " << (2 * pair);
        }
        source << "\nMR";
        for (uint32_t qubit = 0; qubit < num_qubits; ++qubit) {
            source << " " << qubit;
        }
        source << "\n";
    }
    return source.str();
}

const Program& runtime_frame_program() {
    static const Program program = [] {
        const auto circuit = parse(runtime_frame_rounds_text(8, 4));
        auto hir = trace(circuit);
        default_hir_pass_manager().run(hir);
        return Program::compile(circuit, hir, false, true, {}, true);
    }();
    return program;
}

bool validate_runtime_frame_plan(benchmark::State& state, const Program& program,
                                 const sampling::ExecutablePlan& plan) {
    if (!plan.uses_runtime_frame()) {
        state.SkipWithError("expected a runtime Clifford frame plan: " +
                            program.runtime_frame_fallback_reason());
        return false;
    }
    uint32_t retirements = 0;
    uint32_t cliffords = 0;
    uint32_t cliffords_after_retirement = 0;
    uint32_t frame_measurements = 0;
    for (size_t i = 0; i < plan.num_actions(); ++i) {
        const std::string action = plan.inspect_action(i);
        if (action == "FRAME_RETIREMENT") {
            ++retirements;
        } else if (action.starts_with("FRAME_CLIFFORD ")) {
            ++cliffords;
            if (retirements > 0) {
                ++cliffords_after_retirement;
            }
        } else if (action.starts_with("FRAME_MEASUREMENT ")) {
            ++frame_measurements;
        }
    }
    if (plan.peak_active_width() == 0 || retirements == 0 || cliffords_after_retirement == 0 ||
        cliffords <= cliffords_after_retirement || frame_measurements == 0) {
        state.SkipWithError("runtime frame plan did not exercise retirement and restart");
        return false;
    }
    state.counters["active_width"] = plan.peak_active_width();
    state.counters["retirements"] = retirements;
    return true;
}

// Exercises scalar Executor or shared SharingExecutor execution on a
// multi-round runtime Clifford frame plan where noise triggers conditional
// Cliffords and each round measures, retires, and restarts the frame.
void sample_runtime_frame(benchmark::State& state, bool shared, uint32_t shots) {
    const auto& program = runtime_frame_program();
    if (!validate_runtime_frame_plan(state, program, program.sampling_plan(true))) {
        return;
    }
    const SamplingOptions options{
        .threads = 1,
        .batch_size = shared ? std::optional<uint32_t>{kSharedBatchCapacity} : std::nullopt,
        .sharing = shared};
    const uint32_t warmup_shots = shared ? shots : 64;
    const auto warmup =
        clifft::sample(program, warmup_shots, 731, sampling::SamplingOutputs(true), options);
    const auto expected =
        shared ? sampling::SamplingExecutor::Shared : sampling::SamplingExecutor::Scalar;
    if (warmup.execution.executor != expected) {
        state.SkipWithError("unexpected executor on runtime frame plan");
        return;
    }
    uint64_t seed = 732;
    for ([[maybe_unused]] auto _ : state) {
        auto result =
            clifft::sample(program, shots, seed++, sampling::SamplingOutputs(true), options);
        benchmark::DoNotOptimize(result);
    }
    if (shared) {
        state.counters["capacity"] = warmup.execution.batch_size;
    }
    state.SetItemsProcessed(state.iterations() * shots);
}

// Builds a single wide signed T region whose fixed-sign core cancels while
// interleaved X_ERROR faults turn paired weight-3 T/T_DAG layers into hundreds
// of firing conditional Cliffords on a two-word frame tableau.
std::string runtime_frame_cliffords_text(uint32_t num_qubits, uint32_t paired_layers,
                                         double error_rate) {
    std::ostringstream source;
    source << "H";
    for (uint32_t q = 0; q < num_qubits; ++q) {
        source << " " << q;
    }
    source << "\n";
    for (uint32_t layer = 0; layer < paired_layers; ++layer) {
        const uint32_t s1 = 1 + (layer % 3);
        const uint32_t s2 = 4 + ((layer * 2) % 5);
        for (uint32_t q = 0; q < num_qubits; ++q) {
            const uint32_t a = (q + s1) % num_qubits;
            const uint32_t b = (q + s2) % num_qubits;
            source << "CX " << a << " " << q << " " << b << " " << q << "\nT " << q << "\nCX " << b
                   << " " << q << " " << a << " " << q << "\n";
        }
        source << "X_ERROR(" << error_rate << ")";
        for (uint32_t q = 0; q < num_qubits; ++q) {
            source << " " << q;
        }
        source << "\n";
        for (uint32_t q = 0; q < num_qubits; ++q) {
            const uint32_t a = (q + s1) % num_qubits;
            const uint32_t b = (q + s2) % num_qubits;
            source << "CX " << a << " " << q << " " << b << " " << q << "\nT_DAG " << q << "\nCX "
                   << b << " " << q << " " << a << " " << q << "\n";
        }
    }
    source << "H";
    for (uint32_t q = 0; q < num_qubits; ++q) {
        source << " " << q;
    }
    source << "\nM";
    for (uint32_t q = 0; q < num_qubits; ++q) {
        source << " " << q;
    }
    source << "\n";
    return source.str();
}

const Program& runtime_frame_cliffords_program() {
    static const Program program = [] {
        const auto circuit = parse(runtime_frame_cliffords_text(72, 8, 0.15));
        auto hir = trace(circuit);
        default_hir_pass_manager().run(hir);
        return Program::compile(circuit, hir, false, true, {}, true);
    }();
    return program;
}

// Times conditional Cliffords on a two-word runtime frame tableau where
// hundreds of turns fire per shot, so every shot ends on its own tableau. The
// scalar Executor and the SharingExecutor apply the turns with different code;
// the shared row runs each call as one batch.
void sample_runtime_frame_cliffords(benchmark::State& state, bool shared, uint32_t shots) {
    const auto& program = runtime_frame_cliffords_program();
    const auto& plan = program.sampling_plan(true);
    if (!plan.uses_runtime_frame()) {
        state.SkipWithError("expected a runtime Clifford frame plan: " +
                            program.runtime_frame_fallback_reason());
        return;
    }
    uint32_t cliffords = 0;
    for (size_t i = 0; i < plan.num_actions(); ++i) {
        if (plan.inspect_action(i).starts_with("FRAME_CLIFFORD ")) {
            ++cliffords;
        }
    }
    if (plan.num_qubits() <= 64 || cliffords < 500) {
        state.SkipWithError("heavy conditional-Clifford plan did not reach expected size");
        return;
    }
    const SamplingOptions options{
        .threads = 1,
        .batch_size = shared ? std::optional<uint32_t>{shots} : std::nullopt,
        .sharing = shared};
    const uint32_t warmup_shots = shared ? shots : 16;
    const auto warmup =
        clifft::sample(program, warmup_shots, 731, sampling::SamplingOutputs(true), options);
    const auto expected =
        shared ? sampling::SamplingExecutor::Shared : sampling::SamplingExecutor::Scalar;
    if (warmup.execution.executor != expected) {
        state.SkipWithError("unexpected executor on heavy conditional-Clifford plan");
        return;
    }
    uint64_t seed = 732;
    for ([[maybe_unused]] auto _ : state) {
        auto result =
            clifft::sample(program, shots, seed++, sampling::SamplingOutputs(true), options);
        benchmark::DoNotOptimize(result);
    }
    state.counters["active_width"] = plan.peak_active_width();
    state.counters["cliffords"] = cliffords;
    if (shared) {
        state.counters["capacity"] = warmup.execution.batch_size;
    }
    state.SetItemsProcessed(state.iterations() * shots);
}

BENCHMARK(sample_qv10)->Name("sample_qv10_100_shots");
BENCHMARK(sample_cultivation_d5)->Name("sample_cultivation_d5_1000_shots");
BENCHMARK(sample_early_rejection)->Name("sample_early_rejection_1000_shots");
BENCHMARK(sample_coherent_d5)->Name("sample_coherent_d5_r5_100_shots");
BENCHMARK(sample_surface_d7)->Name("sample_surface_d7_r7_10000_shots");
BENCHMARK(sample_surface_d5_high_noise)->Name("sample_surface_d5_r5_high_noise_10000_shots");
BENCHMARK(sample_surface_d11)->Name("sample_surface_d11_r11_1000_shots");
BENCHMARK(sample_exp_val)->Name("sample_exp_val_20q_200_probes_100000_shots");
BENCHMARK(sample_narrow_output)->Name("sample_narrow_output_100000_shots");

BENCHMARK_CAPTURE(sample_native_cultivation_d5, counts, sampling::SamplingOutputs(false))
    ->Name("sample_native_cultivation_d5_counts_65536_shots");
BENCHMARK_CAPTURE(sample_native_cultivation_d5, full, sampling::SamplingOutputs(true))
    ->Name("sample_native_cultivation_d5_rows_65536_shots");
BENCHMARK_CAPTURE(sample_native_cultivation_d5, packed_syndromes,
                  sampling::SamplingOutputs(sampling::RecordOutputs::Syndromes, true))
    ->Name("sample_native_cultivation_d5_packed_syndromes_65536_shots");

BENCHMARK_CAPTURE(sample_native_surface_d7, postselected_counts, true,
                  sampling::SamplingOutputs(false))
    ->Name("sample_native_surface_d7_postselected_counts_65536_shots");
BENCHMARK_CAPTURE(sample_native_surface_d7, packed_syndromes, false,
                  sampling::SamplingOutputs(sampling::RecordOutputs::Syndromes, true))
    ->Name("sample_native_surface_d7_packed_syndromes_65536_shots");

BENCHMARK_CAPTURE(sample_count_only_msc, ordinary_auto, false, std::nullopt)
    ->Name("sample_count_only_msc_d3_auto");
BENCHMARK_CAPTURE(sample_count_only_msc, ordinary_packed, false, uint32_t{256})
    ->Name("sample_count_only_msc_d3_packed");
BENCHMARK_CAPTURE(sample_count_only_msc, fixed_faults_auto, true, std::nullopt)
    ->Name("sample_k_count_only_msc_d3_auto");
BENCHMARK_CAPTURE(sample_count_only_msc, fixed_faults_packed, true, uint32_t{256})
    ->Name("sample_k_count_only_msc_d3_packed");

BENCHMARK_CAPTURE(sample_shared_cultivation<3>, grouped_d3, sampling::BatchNoiseMode::SiteRows,
                  true)
    ->Name("sample_shared_cultivation_d3_compact_grouped_65536_shots");
BENCHMARK_CAPTURE(sample_shared_cultivation<5>, grouped_d5, sampling::BatchNoiseMode::SiteRows,
                  true)
    ->Name("sample_shared_cultivation_d5_compact_grouped_65536_shots");
BENCHMARK_CAPTURE(sample_shared_cultivation<7>, incremental_d7,
                  sampling::BatchNoiseMode::SiteSparse, false)
    ->Name("sample_shared_cultivation_d7_compact_65536_shots");
BENCHMARK(prepare_shared_cultivation_d5)->Name("prepare_shared_cultivation_d5_compact_grouped");
BENCHMARK(prepare_shared_cultivation_d5_first_use)
    ->Name("prepare_shared_cultivation_d5_first_use_compact_grouped");
BENCHMARK_CAPTURE(sample_runtime_frame, scalar, false, 4096)
    ->Name("sample_runtime_frame_scalar_4096_shots");
BENCHMARK_CAPTURE(sample_runtime_frame, shared, true, 16384)
    ->Name("sample_runtime_frame_shared_16384_shots");
BENCHMARK_CAPTURE(sample_runtime_frame_cliffords, scalar, false, 64)
    ->Name("sample_runtime_frame_cliffords_scalar_64_shots");
BENCHMARK_CAPTURE(sample_runtime_frame_cliffords, shared, true, 256)
    ->Name("sample_runtime_frame_cliffords_shared_256_shots");

}  // namespace
