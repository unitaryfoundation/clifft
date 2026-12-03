#pragma once

// Native sampling selects a prepared executor from the program and this call.
// Program owns immutable preparation; workers and collected rows belong to the
// call. The plan-only sampler remains available to WebAssembly.

#include "clifft/api/program.h"
#include "clifft/sampling/sampler.h"
#include "clifft/sampling/sharing_executor.h"

namespace clifft {

// Unset expert overrides select deterministic policies for this call.
struct SamplingOptions {
    uint32_t threads = 1;
    std::optional<sampling::ThreadLayout> thread_layout = std::nullopt;
    std::optional<uint32_t> batch_size = std::nullopt;
    std::optional<double> tuning_budget_seconds = std::nullopt;
    std::optional<bool> sharing = std::nullopt;
    std::optional<bool> group_by_noise = std::nullopt;
    std::optional<sampling::BatchNoiseMode> noise_preparation = std::nullopt;
    uint64_t max_worker_state_bytes = sampling::kDefaultSharedWorkerStateBudget;
};

// Options that run a call with the CPU settings an earlier result recorded,
// such as a calibrated one. A seeded call then repeats that result's rows when
// the program, shots, seed, and outputs are the same.
[[nodiscard]] SamplingOptions replay_options(const sampling::SamplingExecution& execution);

// Automatic admission uses only the compiled plan and resolved call settings.
[[nodiscard]] bool should_share_sampling(const sampling::ExecutablePlan& plan, uint32_t shots,
                                         sampling::SamplingOutputs outputs,
                                         sampling::ThreadLayout layout,
                                         uint64_t max_worker_state_bytes) noexcept;

[[nodiscard]] sampling::SamplingResult sample(const Program& program, uint32_t shots,
                                              std::optional<uint64_t> seed = std::nullopt,
                                              sampling::SamplingOutputs outputs = {},
                                              const SamplingOptions& options = {});

[[nodiscard]] sampling::SamplingSurvivorResult sample_survivors(
    const Program& program, uint32_t shots, std::optional<uint64_t> seed = std::nullopt,
    sampling::SamplingOutputs outputs = false, const SamplingOptions& options = {});

}  // namespace clifft
