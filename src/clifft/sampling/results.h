#pragma once

#include "clifft/sampling/batch/policy.h"
#include "clifft/sampling/outputs.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace clifft::sampling {

enum class SamplingExecutor { Scalar, Packed, Shared };

// Effective CPU settings, recorded after selection and any capacity tuning.
struct SamplingExecution {
    SamplingExecutor executor = SamplingExecutor::Scalar;
    bool sharing = false;
    uint32_t batch_size = 1;
    uint32_t shot_workers = 1;
    uint32_t intra_shot_workers = 1;
    SamplingOutputs outputs;
    std::optional<BatchNoiseMode> noise_preparation;
    bool group_by_noise = false;
    std::optional<uint64_t> max_worker_state_bytes;

    friend bool operator==(const SamplingExecution&, const SamplingExecution&) = default;
};

struct BatchTuningTrial {
    bool sharing = false;
    uint32_t batch_size = 1;
    uint32_t shot_workers = 1;
    std::optional<BatchNoiseMode> noise_preparation;
    bool group_by_noise = false;
    uint64_t warmup_shots = 0;
    uint64_t shots = 0;
    double setup_seconds = 0;
    double warmup_seconds = 0;
    double elapsed_seconds = 0;
    // Rate of the fastest timed probe. Other processes can only slow a probe
    // down, so the fastest one is the least disturbed.
    double fastest_shots_per_second = 0;

    [[nodiscard]] bool used_warmup() const noexcept { return shots == 0 && warmup_seconds > 0; }

    [[nodiscard]] double shots_per_second() const noexcept {
        if (used_warmup()) {
            return static_cast<double>(warmup_shots) / warmup_seconds;
        }
        return fastest_shots_per_second;
    }
};

struct BatchTuningReport {
    bool sharing = false;
    uint32_t batch_size = 1;
    uint32_t baseline_batch_size = 1;
    uint32_t shot_workers = 1;
    uint32_t intra_shot_workers = 1;
    std::optional<BatchNoiseMode> noise_preparation;
    bool group_by_noise = false;
    uint64_t trial_shots = 0;
    double elapsed_seconds = 0;
    bool sufficient_measurements = false;
    std::string stop_reason;
    std::vector<BatchTuningTrial> trials;
};

// Backend-neutral row-major outputs from ordinary sampling.
struct SamplingResult {
    std::vector<uint8_t> measurements;
    std::vector<uint8_t> detectors;
    std::vector<uint8_t> observables;
    std::vector<double> exp_vals;
    std::optional<BatchTuningReport> batch_tuning;
    SamplingExecution execution;
};

// Backend-neutral outputs from postselected survivor sampling.
struct SamplingSurvivorResult {
    uint32_t total_shots = 0;
    uint32_t passed_shots = 0;
    uint32_t logical_errors = 0;
    std::vector<uint64_t> observable_ones;
    std::vector<uint8_t> measurements;
    std::vector<uint8_t> detectors;
    std::vector<uint8_t> observables;
    std::vector<double> exp_vals;
    std::optional<BatchTuningReport> batch_tuning;
    SamplingExecution execution;
};

}  // namespace clifft::sampling
