// Native execution selection, reusable shared workers, and ordered row collection.

#include "clifft/api/sampler.h"

#include "clifft/api/sampling_preparation.h"
#include "clifft/sampling/batch/executor.h"
#include "clifft/sampling/batch/output.h"
#include "clifft/util/shot_parallel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace clifft {
namespace {

using namespace sampling;

SharedWorkerKey shared_worker_key(const ExecutablePlan& plan, const SamplingExecution& execution,
                                  SamplingOutputs outputs) noexcept {
    const auto budget = execution.max_worker_state_bytes.value_or(kMaxExplicitBatchStateBudget);
    return SharedWorkerKey{
        .output_mode = outputs.rows() ? BatchOutputMode::Rows : BatchOutputMode::AggregateSurvivors,
        .noise_mode = *execution.noise_preparation,
        .lane_capacity = execution.batch_size,
        .max_worker_state_bytes = shares_groups(plan) ? budget : 0,
        .group_by_noise = shares_groups(plan) && execution.group_by_noise,
    };
}

template <typename Result>
Result run_shared(const SamplingPreparation& preparation, uint32_t shots,
                  std::optional<uint64_t> seed, SamplingOutputs outputs,
                  const SamplingExecution& execution,
                  std::vector<std::unique_ptr<SharedWorker>>& workers) {
    constexpr bool survivors = std::is_same_v<Result, SamplingSurvivorResult>;
    const auto& plan = preparation.plan();
    Result result;
    result.execution = execution;
    if constexpr (survivors) {
        result.total_shots = shots;
        result.observable_ones.resize(plan.num_observables());
    } else {
        batch_detail::resize_output_rows(result, shots, plan, outputs);
    }
    if (shots == 0) {
        return result;
    }
    const auto& noise = preparation.noise(*execution.noise_preparation);
    const auto* checks = shares_groups(plan) ? &preparation.checks() : nullptr;
    const auto* key = execution.group_by_noise ? &preparation.sharing_key() : nullptr;
    const auto worker_key = shared_worker_key(plan, execution, outputs);
    const uint32_t capacity = execution.batch_size;
    const uint32_t batch_count = static_cast<uint32_t>((uint64_t{shots} + capacity - 1) / capacity);
    batch_detail::SurvivorRowCollector rows(shots, capacity, survivors && outputs.rows());
    const auto root = make_seed_root(shots, seed);
    std::vector<std::unique_ptr<SharedWorker>> active(execution.shot_workers);
    std::atomic<size_t> next_warm{0};
    (void)run_shot_ranges(
        batch_count, execution.shot_workers,
        [&](uint32_t index) {
            auto& worker = active[index];
            if (!worker) {
                const size_t warm = next_warm.fetch_add(1, std::memory_order_relaxed);
                if (warm < workers.size()) {
                    worker = std::move(workers[warm]);
                    worker->passed = worker->logical_errors = 0;
                    std::fill(worker->observable_ones.begin(), worker->observable_ones.end(), 0);
                } else {
                    worker = std::make_unique<SharedWorker>(plan, noise, checks, key, worker_key);
                }
            }
            return worker.get();
        },
        [&](auto& worker, ShotRange range) {
            std::visit(
                [&](auto& executor) {
                    for (uint32_t batch = range.begin; batch < range.end; ++batch) {
                        const uint32_t first = static_cast<uint32_t>(uint64_t{batch} * capacity);
                        executor.run_batch(root, first, std::min(capacity, shots - first));
                        if constexpr (survivors) {
                            worker->passed += executor.surviving_shots();
                            worker->logical_errors +=
                                executor.accumulate_survivor_counts(worker->observable_ones);
                            if (outputs.rows()) {
                                auto& batch_rows = rows.batch(first);
                                batch_detail::resize_output_rows(
                                    batch_rows, executor.surviving_shots(), plan, outputs);
                                batch_detail::copy_batch_rows(batch_rows, executor, plan, outputs,
                                                              executor.surviving_shots());
                            }
                        } else {
                            batch_detail::copy_batch_rows(result, executor, plan, outputs);
                        }
                    }
                },
                worker->executor);
        },
        1, WorkerInitialization::OnWorkerThread);
    if constexpr (survivors) {
        for (const auto& worker : active) {
            // An OpenMP runtime can supply fewer threads than requested.
            if (!worker) {
                continue;
            }
            result.passed_shots += worker->passed;
            result.logical_errors += worker->logical_errors;
            for (size_t i = 0; i < result.observable_ones.size(); ++i) {
                result.observable_ones[i] += worker->observable_ones[i];
            }
        }
        if (outputs.rows()) {
            rows.finish(result);
        }
    }
    // Preserve both active workers and any unconsumed warm workers for reuse.
    std::vector<std::unique_ptr<SharedWorker>> kept;
    kept.reserve(std::max(workers.size(), active.size()));
    for (auto& worker : active) {
        if (worker) {
            kept.push_back(std::move(worker));
        }
    }
    for (auto& worker : workers) {
        if (worker) {
            kept.push_back(std::move(worker));
        }
    }
    workers = std::move(kept);
    return result;
}

// Noise preparations calibration tries for the leading packed or shared
// candidate. Dense draws the same faults as Sparse and propagates them
// through every intermediate column, so Sparse stands in for both.
constexpr std::array kTunedNoiseModes{BatchNoiseMode::Sparse, BatchNoiseMode::SiteSparse,
                                      BatchNoiseMode::SiteRows};

// Timing a noise preparation builds its tables, which then stay with the
// Program. The SiteRows table grows with the product of noise outcomes and
// expression registers, so calibration leaves it out above this size. A call
// that requests SiteRows builds it at any size.
constexpr uint64_t kMaxTunedNoiseRowBytes = 64 * 1024 * 1024;

template <typename Result>
Result sample_program(const Program& program, uint32_t shots, std::optional<uint64_t> seed,
                      SamplingOutputs outputs, const SamplingOptions& options) {
    constexpr bool survivors = std::is_same_v<Result, SamplingSurvivorResult>;
    const auto& compiled = program.sampling_plan(outputs.measurements());
    if constexpr (!survivors) {
        if (!outputs.rows() || program.has_postselection()) {
            throw std::invalid_argument("fixed-row sampling requires outputs and no postselection");
        }
    }
    if (compiled.has_instruments() || compiled.num_unbound_presampled_symbols() != 0) {
        throw std::invalid_argument(
            "sampling requires a fixed plan with bound noise distributions");
    }
    batch_detail::validate_tuning_budget(options.tuning_budget_seconds);
    if (options.batch_size == 0 || options.max_worker_state_bytes == 0) {
        throw std::invalid_argument("batch_size and max_worker_state_bytes must be positive");
    }
    const ThreadLayout layout =
        options.sharing == true && !options.thread_layout
            ? ThreadLayout{.shot_workers = std::min(shots, resolve_thread_budget(options.threads)),
                           .intra_shot_workers = 1}
            : resolve_thread_layout(compiled, shots, options.threads, options.thread_layout);
    const bool frame = compiled.uses_runtime_frame();
    const bool joint = compiled.has_joint_frame_measurements();
    const bool unsupported_probes =
        !frame && outputs.expectations() && compiled.num_exp_vals() != 0;
    if (frame && !joint && options.noise_preparation.has_value() && options.sharing != true) {
        throw std::invalid_argument(
            "noise_preparation on a runtime Clifford frame plan requires sharing=True");
    }
    if (options.noise_preparation.has_value()) {
        if (options.batch_size == 1) {
            throw std::invalid_argument(
                "noise_preparation is incompatible with scalar batch_size=1");
        }
        if (options.thread_layout.has_value() && layout.intra_shot_workers > 1) {
            throw std::invalid_argument(
                "noise_preparation is incompatible with intra-shot workers");
        }
    }
    if (options.group_by_noise == true && options.sharing != true) {
        throw std::invalid_argument("group_by_noise=True requires sharing=True");
    }
    if (options.sharing == true) {
        if (!kPackedBatchExecutionAvailable) {
            throw std::invalid_argument(
                "sharing=True is unavailable in builds without packed batch execution");
        }
        if (unsupported_probes) {
            throw std::invalid_argument(
                "sharing=True with retained EXP_VAL outputs requires a runtime Clifford frame");
        }
        if (options.batch_size == 1) {
            throw std::invalid_argument("sharing=True is incompatible with scalar batch_size=1");
        }
        if (layout.intra_shot_workers > 1) {
            throw std::invalid_argument("sharing=True is incompatible with intra-shot workers");
        }
    }
    const bool supported = kPackedBatchExecutionAvailable && !unsupported_probes &&
                           options.batch_size != 1 && layout.intra_shot_workers == 1;

    uint32_t workers = std::max(uint32_t{1}, layout.shot_workers);
    const uint32_t width = compiled.peak_active_width();
    const bool grouped = shares_groups(compiled);
    const auto mode = outputs.rows() ? BatchOutputMode::Rows : BatchOutputMode::AggregateSurvivors;
    const auto tuning_start = options.tuning_budget_seconds
                                  ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    bool shared = options.sharing.value_or(false);
    if (!options.sharing && !options.batch_size && supported && grouped) {
        shared =
            should_share_sampling(compiled, shots, outputs, layout, options.max_worker_state_bytes);
    }
    const bool calibrating = shots > 1 && options.tuning_budget_seconds.value_or(0) > 0;
    // Only static plans have two different batched implementations to compare.
    const bool compare_executors = !options.sharing && supported && !frame && calibrating;
    const bool fits_states =
        !(shared || compare_executors) || !grouped ||
        options.max_worker_state_bytes / SharingExecutor::group_storage_bytes(compiled, width) >= 2;
    if (!fits_states) {
        if (options.sharing == true) {
            throw std::invalid_argument(
                "max_worker_state_bytes must hold at least two shared states");
        }
        shared = false;
    }
    // The joint solver uses independent draws from fixed probabilities.
    // Reuse its batched implementation and tuning even with sharing disabled.
    const bool packed_joint = joint && supported && !shared && shots > 1 &&
                              (options.batch_size || shots >= kDefaultMinAutoBatchShots);
    const auto shared_noise_mode = options.noise_preparation.value_or(BatchNoiseMode::SiteSparse);
    const SamplingPreparation* shared_preparation = nullptr;
    const auto joint_worker_limit = [&](BatchNoiseMode noise_mode, uint32_t lanes) {
        const auto bytes = shared_preparation->joint_worker_bytes(lanes, noise_mode, mode);
        if (options.batch_size) {
            return bytes <= kMaxExplicitBatchStateBudget ? workers : 0u;
        }
        return batch_detail::automatic_worker_limit(bytes);
    };
    uint32_t safe = 0;
    if (packed_joint || ((shared || compare_executors) && fits_states)) {
        shared_preparation = &program.sampling_preparation(
            outputs,
            {.early_postselection = compiled.has_postselection(), .survivor_counts = survivors});
        assert(shared_preparation->plan().peak_active_width() == width &&
               "output preparation must preserve compiled peak active width");
        if (packed_joint) {
            if (options.batch_size) {
                safe = std::min({*options.batch_size, shots, kMaxExplicitBatchShots});
                if (!joint_worker_limit(shared_noise_mode, safe)) {
                    throw std::invalid_argument(
                        "explicit batch_size exceeds the 64 MiB per-worker limit for packed joint "
                        "measurements. Request a smaller batch_size");
                }
            } else {
                // Bound all smaller tuning candidates by the largest batch's footprint.
                for (auto lanes = std::min(shots, kDefaultMaxAutoBatchShots);
                     lanes >= kDefaultMinAutoBatchShots; lanes = std::bit_floor(lanes - 1)) {
                    if (const auto limit = joint_worker_limit(shared_noise_mode, lanes)) {
                        safe = lanes;
                        workers = std::min(workers, limit);
                        break;
                    }
                }
            }
        } else {
            const auto& noise = shared_preparation->noise(shared_noise_mode);
            const auto* key = grouped && options.group_by_noise.value_or(false)
                                  ? &shared_preparation->sharing_key()
                                  : nullptr;
            safe = max_safe_shared_capacity(shared_preparation->plan(), noise, key,
                                            options.max_worker_state_bytes, mode);
        }
        if (safe < 2) {
            if (options.sharing == true) {
                throw std::invalid_argument(
                    "shared execution requires capacity for at least two lanes");
            }
            shared = false;
        }
    }
    auto run_ordinary = [&](std::optional<uint32_t> capacity, std::optional<double> budget,
                            std::optional<ThreadLayout> run_layout,
                            std::optional<BatchNoiseMode> noise_mode = std::nullopt) {
        const auto& preparation = program.sampling_preparation(
            outputs, {.early_postselection = false, .survivor_counts = survivors});
        const PreparedBatchNoise* noise = nullptr;
        const bool tuning_packed =
            budget.value_or(0) > 0 && shots > 1 && layout.intra_shot_workers == 1;
        if (shots != 0 && capacity != 1 && !frame &&
            (capacity || tuning_packed ||
             automatic_batch_eligible(preparation.plan(), shots, layout.intra_shot_workers,
                                      mode))) {
            noise = &preparation.noise(noise_mode.value_or(options.noise_preparation.value_or(
                select_batch_noise_mode(preparation.plan(), shots, options.batch_size))));
        }
        if constexpr (survivors) {
            return sampling::sample_survivors(preparation.plan(), shots, seed, outputs,
                                              options.threads, run_layout, capacity, budget, noise);
        } else {
            return sampling::sample(preparation.plan(), shots, seed, options.threads, run_layout,
                                    capacity, budget, outputs, noise);
        }
    };
    // The ordinary packed executor can only calibrate static plans.
    const bool calibrate_ordinary = kPackedBatchExecutionAvailable && options.sharing != true &&
                                    options.batch_size != 1 && !frame &&
                                    layout.intra_shot_workers == 1 && calibrating;
    if (safe < 2 && !calibrate_ordinary) {
        return run_ordinary(options.batch_size, options.tuning_budget_seconds,
                            options.thread_layout);
    }

    // The shared configuration of this call. An ordinary baseline replaces
    // the policy when calibration starts from ordinary execution.
    SamplingExecution execution;
    BatchExecutionPolicy policy;
    if (safe >= 2) {
        execution.sharing = !packed_joint;
        execution.executor =
            grouped && execution.sharing ? SamplingExecutor::Shared : SamplingExecutor::Packed;
        execution.outputs = outputs;
        if (grouped && execution.sharing) {
            execution.max_worker_state_bytes = options.max_worker_state_bytes;
            execution.group_by_noise = options.group_by_noise.value_or(false);
        }
        execution.noise_preparation = shared_noise_mode;
        // Postselection can discard shots early, so it keeps full batches.
        const uint32_t capacity = compiled.has_postselection()
                                      ? safe
                                      : shared_preparation->plan().frame_batch_capacity(safe);
        policy = resolve_shared_execution_policy(capacity, shots, workers);
        if (options.batch_size) {
            if (shots == 0) {
                policy.lane_capacity = *options.batch_size;
            } else {
                policy.lane_capacity =
                    packed_joint ? safe
                                 : std::min(*options.batch_size, std::max(shots, uint32_t{2}));
                policy.worker_count = static_cast<uint32_t>(std::min<uint64_t>(
                    workers, (uint64_t{shots} + policy.lane_capacity - 1) / policy.lane_capacity));
            }
        }
        policy.sharing = execution.sharing;
        policy.noise_mode = shared_noise_mode;
        policy.group_by_noise = execution.group_by_noise;
    }
    std::optional<BatchTuningReport> tuning;
    // Workers of the calibration trial that was selected, warm for the
    // requested shots.
    std::vector<std::unique_ptr<SharedWorker>> tuned_workers;
    if (options.tuning_budget_seconds) {
        // The report of a calibration that keeps the baseline untimed.
        const auto untimed = [&](const char* stop_reason) {
            BatchTuningReport report;
            report.sharing = policy.sharing;
            report.batch_size = report.baseline_batch_size = policy.lane_capacity;
            report.shot_workers = policy.worker_count;
            report.noise_preparation = policy.noise_mode;
            report.group_by_noise = policy.group_by_noise;
            report.stop_reason = stop_reason;
            return report;
        };
        if (shots == 0) {
            tuning = untimed("zero_shots");
        } else if (*options.tuning_budget_seconds == 0) {
            tuning = untimed("zero_budget");
        } else {
            const auto now = [&] {
                return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                     tuning_start)
                    .count();
            };
            std::vector<batch_detail::BatchTuningCandidate> candidates;
            if (safe >= 2) {
                const auto& plan = shared_preparation->plan();
                const uint64_t row_bytes = batch_detail::output_row_bytes(plan, outputs);
                // A requested capacity is the only shared candidate. Without
                // sharing=True, calibration offers it only where every lane
                // can hold its own state.
                if (!options.batch_size) {
                    candidates = shared_tuning_candidates(safe, shots, workers, row_bytes,
                                                          policy.lane_capacity);
                } else if (options.sharing == true || policy.lane_capacity <= safe) {
                    candidates =
                        shared_tuning_candidates(std::max(safe, policy.lane_capacity), shots,
                                                 workers, row_bytes, policy.lane_capacity);
                    candidates.resize(std::min<size_t>(candidates.size(), 1));
                }
                for (auto& candidate : candidates) {
                    candidate.policy.sharing = policy.sharing;
                    candidate.policy.noise_mode = policy.noise_mode;
                    candidate.policy.group_by_noise = policy.group_by_noise;
                }
            }
            // Only ordinary candidates rebuild workers for every call.
            const auto uses_ordinary = [joint](const BatchExecutionPolicy& candidate) {
                return !candidate.sharing && !joint;
            };
            const SamplingPreparation* ordinary = nullptr;
            // Ordinary candidates of the capacity sweep under one noise preparation.
            const auto ordinary_plan = [&](BatchNoiseMode noise_mode) {
                return batch_detail::ordinary_tuning_plan(ordinary->plan(), shots, workers, outputs,
                                                          survivors, &ordinary->noise(noise_mode),
                                                          options.batch_size);
            };
            if (calibrate_ordinary) {
                ordinary = &program.sampling_preparation(
                    outputs, {.early_postselection = false, .survivor_counts = survivors});
                auto alternates = ordinary_plan(options.noise_preparation.value_or(
                    select_batch_noise_mode(ordinary->plan(), shots, options.batch_size)));
                // Measure the automatic baseline first, followed by the alternate
                // executor's baseline, so tight budgets still compare executors.
                if (!shared) {
                    candidates.swap(alternates.candidates);
                    policy = alternates.baseline;
                }
                if (!candidates.empty() && !alternates.candidates.empty()) {
                    candidates.insert(candidates.begin() + 1, alternates.candidates.front());
                    candidates.insert(candidates.end(), alternates.candidates.begin() + 1,
                                      alternates.candidates.end());
                }
            }
            // After the capacity sweep, calibration changes one more setting of
            // the leading candidate at a time: the grouping of a shared batch,
            // then the noise preparation of a packed or shared one.
            // The sharing key takes time to build, so it waits for a grouping
            // trial that can run.
            const bool tune_grouping =
                safe >= 2 && grouped && !options.group_by_noise &&
                SharingKey::would_separate_groups(shared_preparation->plan());
            const bool tune_noise = !options.noise_preparation && compiled.num_noise_sites() != 0;
            // Trials still to come after the capacity sweep: those later,
            // and one more of the baseline if another candidate leads by then.
            size_t later =
                (tune_grouping ? 1 : 0) + (tune_noise ? kTunedNoiseModes.size() - 1 : 0) + 1;
            // One capacity leaves nothing to compare, unless its grouping or
            // noise preparation can still vary. A single shot compares nothing.
            const bool settings_vary =
                calibrating && !candidates.empty() &&
                ((tune_grouping && candidates.front().policy.sharing) ||
                 (tune_noise && candidates.front().policy.lane_capacity > 1));
            if (candidates.empty()) {
                tuning = untimed("output_budget");
            } else if (candidates.size() == 1 && !settings_vary) {
                tuning = untimed("single_candidate");
            } else {
                batch_detail::BatchTuningSweep sweep(
                    candidates.front().policy, 1,
                    std::max(0.0, *options.tuning_budget_seconds - now()),
                    make_seed_root(shots, seed), now,
                    calibrate_ordinary ? std::optional{shots} : std::nullopt);
                using Workers = std::vector<std::unique_ptr<SharedWorker>>;
                std::shared_ptr<Workers> trial_workers;
                SamplingExecution trial;
                const auto make_probe =
                    [&](BatchExecutionPolicy candidate) -> batch_detail::BatchTuningProbe {
                    if (uses_ordinary(candidate)) {
                        return batch_detail::make_ordinary_tuning_probe(
                            ordinary->plan(), candidate, outputs, survivors,
                            candidate.noise_mode ? &ordinary->noise(*candidate.noise_mode)
                                                 : nullptr);
                    }
                    trial = execution;
                    trial.batch_size = candidate.lane_capacity;
                    trial.shot_workers = candidate.worker_count;
                    trial.noise_preparation = candidate.noise_mode;
                    trial.group_by_noise = candidate.group_by_noise;
                    trial_workers = std::make_shared<Workers>();
                    return [&preparation = *shared_preparation, outputs, trial, trial_workers](
                               uint32_t count, uint64_t trial_seed) {
                        (void)run_shared<Result>(preparation, count, trial_seed, outputs, trial,
                                                 *trial_workers);
                    };
                };
                auto leader = candidates.front();
                // The leading shared trial keeps its workers until the sweep
                // ends. Calibration leaves the idle cache alone, so losing
                // trials cannot leave workers in it.
                std::shared_ptr<Workers> leader_workers;
                const auto lead = [&](const batch_detail::BatchTuningCandidate& candidate,
                                      bool leads) {
                    if (leads) {
                        leader = candidate;
                        leader_workers = std::move(trial_workers);
                    }
                    trial_workers.reset();
                };
                const auto measure = [&](const batch_detail::BatchTuningCandidate& candidate,
                                         size_t remaining) {
                    lead(candidate, sweep.measure(candidate, remaining, make_probe));
                };
                for (size_t i = 0; i < candidates.size(); ++i) {
                    measure(candidates[i], candidates.size() - i + later);
                }
                // Capacity a shared worker fits with the given noise preparation and grouping.
                const auto shared_capacity = [&](BatchNoiseMode noise_mode, bool group) {
                    return max_safe_shared_capacity(
                        shared_preparation->plan(), shared_preparation->noise(noise_mode),
                        group ? &shared_preparation->sharing_key() : nullptr,
                        options.max_worker_state_bytes, mode);
                };
                if (tune_grouping) {
                    auto alternative = leader;
                    alternative.policy.group_by_noise = !leader.policy.group_by_noise;
                    // The capacity check builds the sharing key. Past the
                    // deadline the sweep only records that the candidate went
                    // untimed, so nothing is built for it.
                    if (leader.policy.sharing &&
                        (!sweep.has_time() ||
                         leader.policy.lane_capacity <=
                             shared_capacity(*leader.policy.noise_mode,
                                             alternative.policy.group_by_noise))) {
                        measure(alternative, later);
                    }
                    --later;
                }
                if (tune_noise && leader.policy.lane_capacity > 1) {
                    const auto start = leader.policy;
                    // Whether the leader's capacity fits with another noise
                    // preparation. The check builds that preparation.
                    const auto fits = [&](BatchNoiseMode noise_mode) {
                        const bool use_shared_worker = !uses_ordinary(start);
                        const auto& plan =
                            (use_shared_worker ? shared_preparation : ordinary)->plan();
                        if (noise_mode == BatchNoiseMode::SiteRows &&
                            PreparedBatchNoise::outcome_row_bytes(plan) > kMaxTunedNoiseRowBytes) {
                            return false;
                        }
                        if (packed_joint) {
                            return start.worker_count <=
                                   joint_worker_limit(noise_mode, start.lane_capacity);
                        }
                        if (use_shared_worker) {
                            return start.lane_capacity <=
                                   shared_capacity(noise_mode, start.group_by_noise);
                        }
                        // The other preparation changes a packed worker's
                        // storage, so the capacity must fit again.
                        return std::ranges::any_of(
                            ordinary_plan(noise_mode).candidates, [&](const auto& candidate) {
                                return candidate.policy.lane_capacity == start.lane_capacity &&
                                       candidate.policy.worker_count == start.worker_count;
                            });
                    };
                    // A requested batch size starts from a preparation outside
                    // the tuned ones, which leaves one more to try.
                    later = 1 + static_cast<size_t>(std::ranges::count_if(
                                    kTunedNoiseModes, [&](BatchNoiseMode noise_mode) {
                                        return noise_mode != start.noise_mode;
                                    }));
                    for (const BatchNoiseMode noise_mode : kTunedNoiseModes) {
                        if (noise_mode == start.noise_mode) {
                            continue;
                        }
                        auto alternative = leader;
                        alternative.policy.noise_mode = noise_mode;
                        // Past the deadline the sweep only records that the
                        // candidate went untimed, so nothing is built for it.
                        if (!sweep.has_time() || fits(noise_mode)) {
                            measure(alternative, later);
                        }
                        --later;
                    }
                }
                lead(candidates.front(), sweep.confirm_baseline(candidates.front(), make_probe));
                tuning = sweep.finish();
                // No other setting of the one capacity fit its limits.
                if (candidates.size() == 1 && tuning->trials.size() == 1 &&
                    tuning->stop_reason == "insufficient_measurements") {
                    tuning->stop_reason = "single_candidate";
                }
                policy = BatchExecutionPolicy{.lane_capacity = tuning->batch_size,
                                              .worker_count = tuning->shot_workers,
                                              .sharing = tuning->sharing,
                                              .noise_mode = tuning->noise_preparation,
                                              .group_by_noise = tuning->group_by_noise};
                // The sweep keeps the baseline when its timings fall short,
                // whichever trial led.
                if (leader_workers && leader.policy == policy) {
                    tuned_workers = std::move(*leader_workers);
                }
            }
            tuning->elapsed_seconds = now();
            if (uses_ordinary(policy)) {
                auto result = run_ordinary(policy.lane_capacity, std::nullopt,
                                           ThreadLayout{policy.worker_count, 1}, policy.noise_mode);
                result.batch_tuning = std::move(tuning);
                return result;
            }
        }
    }
    execution.batch_size = policy.lane_capacity;
    execution.shot_workers = policy.worker_count;
    execution.noise_preparation = policy.noise_mode;
    execution.group_by_noise = policy.group_by_noise;
    const auto& preparation = *shared_preparation;
    const auto worker_key = shared_worker_key(preparation.plan(), execution, outputs);
    auto call_workers = preparation.borrow_shared_workers(worker_key, execution.shot_workers);
    // Idle workers of earlier calls come first. The selected trial's workers
    // fill in for those the cache lacks, so a call never returns more workers
    // than it runs.
    for (auto& worker : tuned_workers) {
        if (call_workers.size() >= execution.shot_workers) {
            break;
        }
        call_workers.push_back(std::move(worker));
    }
    auto result = run_shared<Result>(preparation, shots, seed, outputs, execution, call_workers);
    if (execution.shot_workers != 0) {
        preparation.return_shared_workers(worker_key, std::move(call_workers));
    }
    result.batch_tuning = std::move(tuning);
    return result;
}

}  // namespace

SamplingOptions replay_options(const sampling::SamplingExecution& execution) {
    SamplingOptions options{.batch_size = execution.batch_size,
                            .sharing = execution.sharing,
                            .group_by_noise = execution.group_by_noise,
                            .noise_preparation = execution.noise_preparation};
    // An empty call ran no workers, which a thread layout cannot express.
    if (execution.shot_workers != 0) {
        options.thread_layout =
            sampling::ThreadLayout{.shot_workers = execution.shot_workers,
                                   .intra_shot_workers = execution.intra_shot_workers};
    }
    if (execution.max_worker_state_bytes) {
        options.max_worker_state_bytes = *execution.max_worker_state_bytes;
    }
    return options;
}

bool should_share_sampling(const sampling::ExecutablePlan& compiled, uint32_t shots,
                           sampling::SamplingOutputs outputs, sampling::ThreadLayout layout,
                           uint64_t max_worker_state_bytes) noexcept {
    using namespace sampling;
    const uint32_t width = compiled.peak_active_width();
    // A plan without coefficients has nothing to share unless its shots share
    // the tableau of a runtime Clifford frame.
    if (!shares_groups(compiled) || layout.intra_shot_workers != 1) {
        return false;
    }
    constexpr uint32_t kMinSharedStates = 2;
    // A frame plan's width is an upper bound that its shots may not reach.
    // Sizing every group for it keeps a batch within the budget however far
    // its states grow.
    const uint64_t state_capacity =
        max_worker_state_bytes / SharingExecutor::group_storage_bytes(compiled, width);
    if (state_capacity < kMinSharedStates) {
        return false;
    }
    // Call-level estimate of the lanes shots share. It ignores the worker
    // count, although each shot worker runs its own smaller batch.
    const auto lanes = static_cast<uint32_t>(
        std::min<uint64_t>({shots, kMaxAutoSharedBatchShots, state_capacity}));
    if (outputs.expectations() && compiled.num_exp_vals() != 0) {
        return compiled.uses_runtime_frame() && shots >= kDefaultMinAutoBatchShots &&
               compiled.has_bounded_trajectory_divergence(lanes);
    }
    // Shots of a frame plan can share both tableau and coefficient work.
    if (compiled.has_postselection() || compiled.uses_runtime_frame()) {
        return shots >= kDefaultMinAutoBatchShots;
    }
    constexpr uint32_t kMinUnitaryPrefixShots = 16;
    if (compiled.num_presampled_symbols() == 0 && !compiled.has_readout_noise() && width >= 8 &&
        shots >= kMinUnitaryPrefixShots && compiled.has_reusable_unitary_prefix()) {
        return true;
    }
    return shots >= kDefaultMinAutoBatchShots && compiled.has_bounded_trajectory_divergence(lanes);
}

sampling::SamplingResult sample(const Program& program, uint32_t shots,
                                std::optional<uint64_t> seed, sampling::SamplingOutputs outputs,
                                const SamplingOptions& options) {
    return sample_program<sampling::SamplingResult>(program, shots, seed, outputs, options);
}

sampling::SamplingSurvivorResult sample_survivors(const Program& program, uint32_t shots,
                                                  std::optional<uint64_t> seed,
                                                  sampling::SamplingOutputs outputs,
                                                  const SamplingOptions& options) {
    return sample_program<sampling::SamplingSurvivorResult>(program, shots, seed, outputs, options);
}

}  // namespace clifft
