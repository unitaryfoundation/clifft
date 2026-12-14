#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/sampling/batch/bits.h"
#include "clifft/sampling/batch/tuning.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sampler.h"

#include "test_helpers.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <set>

using namespace clifft::sampling;
using clifft::sampling::batch_detail::batch_tuning_candidates;
using clifft::sampling::batch_detail::BatchTuningCandidate;
using clifft::sampling::batch_detail::sweep_batch_candidates;

namespace {

ExecutablePlan compile_tuning_plan(const char* source) {
    return ExecutablePlan(plan_sampling(clifft::trace(clifft::parse(source))));
}

}  // namespace

TEST_CASE("Batch tuning selects measured throughput and accounts for discarded trials") {
    const std::array<BatchTuningCandidate, 3> candidates{
        {{{1, 2}, 2, 2}, {{64, 2}, 128, 128}, {{256, 2}, 512, 512}}};
    double clock = 0;
    uint64_t attempted = 0;
    std::vector<uint32_t> order;
    std::set<uint64_t> seeds;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.3, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            order.push_back(policy.lane_capacity);
            clock += 0.002;
            return [&, policy](uint32_t shots, uint64_t seed) {
                REQUIRE(seeds.insert(seed).second);
                attempted += shots;
                const double rate = policy.lane_capacity == 256  ? 100000
                                    : policy.lane_capacity == 64 ? 50000
                                                                 : 1000;
                clock += shots / rate;
            };
        });
    REQUIRE(order == std::vector<uint32_t>{1, 64, 256});
    REQUIRE(report.batch_size == 256);
    REQUIRE(report.baseline_batch_size == 1);
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.shot_workers == 2);
    REQUIRE(report.trial_shots == attempted);
    REQUIRE(report.elapsed_seconds == clock);
    REQUIRE(report.trials.size() == 3);
    uint64_t reported = 0;
    for (const auto& trial : report.trials) {
        REQUIRE(trial.shots > 0);
        REQUIRE(trial.setup_seconds > 0);
        reported += trial.shots + trial.warmup_shots;
    }
    REQUIRE(reported == attempted);
}

TEST_CASE("Batch tuning reports budget exhaustion when only the baseline can be measured") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{64, 1}, 64, 64}, {{1, 1}, 1, 1}}};
    double clock = 0;
    size_t prepared = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.01, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy) {
            ++prepared;
            return [&](uint32_t, uint64_t) { clock += 0.1; };
        });
    REQUIRE(prepared == 1);
    REQUIRE(report.batch_size == 64);
    REQUIRE(report.trial_shots == 64);
    REQUIRE(report.trials.front().shots == 0);
    REQUIRE(report.trials.front().used_warmup());
    REQUIRE(report.trials.front().shots_per_second() > 0);
    REQUIRE_FALSE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "budget_exhausted");
}

TEST_CASE("Batch tuning amortizes setup over the call for workers built on every call") {
    const bool first_use = GENERATE(false, true);
    // A shared candidate keeps its workers, so its setup is not charged again.
    const bool sharing = GENERATE(false, true);
    const std::array<BatchTuningCandidate, 2> candidates{
        {{{1, 1}, 1, 4096}, {{64, 1, sharing}, 64, 4096}}};
    for (const auto production_shots :
         {std::optional<uint32_t>{}, std::optional<uint32_t>{65}, std::optional<uint32_t>{10000}}) {
        CAPTURE(production_shots.value_or(0));
        double clock = 0;
        std::array<uint32_t, 2> constructions{};
        uint32_t largest_packed_probe = 0;
        const auto report = sweep_batch_candidates(
            candidates, candidates.front().policy, 1, 0.25, clifft::seed_root_from_seed(42),
            [&] { return clock; },
            [&](BatchExecutionPolicy policy) {
                const bool packed = policy.lane_capacity > 1;
                ++constructions[packed];
                clock += packed && !first_use ? 0.02 : 0.0001;
                return [&, packed, first = true](uint32_t shots, uint64_t) mutable {
                    if (packed && first && first_use) {
                        clock += 0.02;
                    }
                    first = false;
                    if (packed) {
                        largest_packed_probe = std::max(largest_packed_probe, shots);
                    }
                    // Even one packed batch exceeds the chunk-growth threshold.
                    // Its one-time setup must still amortize over production.
                    clock += shots / (packed ? 32000.0 : 10000.0);
                };
            },
            production_shots);
        REQUIRE(report.sufficient_measurements);
        REQUIRE(report.batch_size == (production_shots == 65 && !sharing ? 1 : 64));
        REQUIRE(report.sharing == (report.batch_size == 64 && sharing));
        REQUIRE(constructions == std::array<uint32_t, 2>{1, 1});
        REQUIRE(largest_packed_probe == 64);
        REQUIRE(report.trials.back().setup_seconds == Catch::Approx(first_use ? 0.0001 : 0.02));
        REQUIRE(report.trials.back().shots_per_second() == Catch::Approx(32000));
    }
}

TEST_CASE("Batch tuning can compare first probes without steady state measurements") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{1, 1}, 1, 1}, {{64, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.1, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            clock += 0.001;
            return [&, policy](uint32_t, uint64_t) {
                clock += policy.lane_capacity == 1 ? 0.06 : 0.03;
            };
        });
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.batch_size == 64);
    REQUIRE(report.trial_shots == 65);
    REQUIRE(report.stop_reason == "completed");
    for (const auto& trial : report.trials) {
        REQUIRE(trial.used_warmup());
        REQUIRE(trial.shots == 0);
        REQUIRE(trial.setup_seconds == Catch::Approx(0.001));
        REQUIRE(trial.warmup_seconds > trial.setup_seconds);
    }
}

TEST_CASE("Batch tuning prefers steady state timings when they are available") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{1, 1}, 1, 1}, {{64, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.3, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy, first = true](uint32_t shots, uint64_t) mutable {
                clock += first ? 0.02 : shots / (policy.lane_capacity == 1 ? 100.0 : 10000.0);
                first = false;
            };
        });
    REQUIRE(report.batch_size == 64);
    REQUIRE(report.sufficient_measurements);
    REQUIRE_FALSE(report.trials.back().used_warmup());
    REQUIRE(report.trials.back().shots_per_second() == Catch::Approx(10000));
}

TEST_CASE("Batch tuning completes when the final measured candidate overruns its share") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{1, 1}, 1, 1}, {{64, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.2, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy](uint32_t, uint64_t) {
                clock += policy.lane_capacity == 1 ? 0.03 : 0.2;
            };
        });
    REQUIRE(report.trials.size() == candidates.size());
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.batch_size == 64);
    REQUIRE(report.elapsed_seconds > 0.2);
    REQUIRE(report.stop_reason == "completed");
}

TEST_CASE("Batch tuning completes when the last candidate uses the remaining time") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{1, 1}, 1, 1}, {{64, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 1, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy) { return [&](uint32_t, uint64_t) { clock += 0.125; }; });
    REQUIRE(report.elapsed_seconds == 1);
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "completed");
    for (const auto& trial : report.trials) {
        REQUIRE(trial.shots > 0);
    }
}

TEST_CASE("Batch tuning reports exhaustion when final candidate setup leaves no probe time") {
    const std::array<BatchTuningCandidate, 3> candidates{
        {{{1, 1}, 1, 1}, {{64, 1}, 64, 64}, {{256, 1}, 256, 256}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.3, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            if (policy.lane_capacity == 256) {
                clock += 0.3;
            }
            return [&](uint32_t, uint64_t) { clock += 0.01; };
        });
    REQUIRE(report.trials.size() == candidates.size());
    REQUIRE(report.trials.back().warmup_shots == 0);
    REQUIRE(report.trials.back().shots == 0);
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "budget_exhausted");
}

TEST_CASE("Batch tuning finds packed speedups and skips probes unlikely to fit the budget") {
    const std::array<BatchTuningCandidate, 5> candidates{{{{1, 1}, 1, 8192},
                                                          {{64, 1}, 64, 8192},
                                                          {{256, 1}, 256, 8192},
                                                          {{1024, 1}, 1024, 8192},
                                                          {{2048, 1}, 2048, 8192}}};
    for (const double budget : {0.25, 1.0, 2.0}) {
        CAPTURE(budget);
        double clock = 0;
        std::vector<uint32_t> prepared;
        const auto report = sweep_batch_candidates(
            candidates, candidates.front().policy, 1, budget, clifft::seed_root_from_seed(42),
            [&] { return clock; },
            [&](BatchExecutionPolicy policy) {
                prepared.push_back(policy.lane_capacity);
                return [&, policy](uint32_t shots, uint64_t) {
                    const double per_shot = policy.lane_capacity == 1     ? 0.0162
                                            : policy.lane_capacity == 64  ? 0.001
                                            : policy.lane_capacity == 256 ? 0.00062
                                                                          : 0.0006;
                    clock += shots * per_shot;
                };
            });
        REQUIRE(report.sufficient_measurements);
        REQUIRE(report.batch_size > 1);
        REQUIRE(report.elapsed_seconds <= budget);
        REQUIRE(report.stop_reason == "budget_exhausted");
        // The first packed candidate must be tried even though extrapolating
        // from scalar timing would reject it under the default budget.
        REQUIRE(prepared.at(1) == 64);
        REQUIRE(std::ranges::find(prepared, 2048) == prepared.end());
    }
}

TEST_CASE("Batch tuning charges preparation to the budget before starting shots") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{1, 1}, 1, 1}, {{64, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.01, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy) {
            clock += 0.02;
            return [&](uint32_t, uint64_t) { FAIL("expired calibration must not run shots"); };
        });
    REQUIRE(report.batch_size == 1);
    REQUIRE(report.trial_shots == 0);
    REQUIRE(report.elapsed_seconds == 0.02);
    REQUIRE_FALSE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "budget_exhausted");
}

TEST_CASE("Batch tuning retains the default when measured rates tie") {
    const std::array<BatchTuningCandidate, 2> candidates{{{{64, 1}, 64, 64}, {{1, 1}, 1, 1}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 16, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy) {
            return [&](uint32_t shots, uint64_t) { clock += static_cast<double>(shots) / 64; };
        });
    REQUIRE(report.trials.size() == 2);
    REQUIRE(report.batch_size == 64);
}

TEST_CASE("Batch tuning times a candidate past its slice until its rate settles") {
    const std::array<BatchTuningCandidate, 5> candidates{{{{1, 1}, 1, 1},
                                                          {{64, 1}, 64, 64},
                                                          {{128, 1}, 128, 128},
                                                          {{256, 1}, 256, 256},
                                                          {{512, 1}, 512, 512}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.5, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy, first = true](uint32_t shots, uint64_t) mutable {
                // First use of the 64-lane workers costs more than their 0.1 s slice.
                clock += (first && policy.lane_capacity == 64 ? 0.12 : 0.0) + shots / 100000.0;
                first = false;
            };
        });
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.trials.size() == candidates.size());
    const auto& slow_start = report.trials[1];
    REQUIRE(slow_start.warmup_seconds > 0.1);
    REQUIRE_FALSE(slow_start.used_warmup());
    // The second timed probe is no faster than the first, so the rate has settled.
    REQUIRE(slow_start.shots == 2 * 64);
    REQUIRE(slow_start.shots_per_second() == Catch::Approx(100000));
}

TEST_CASE("Batch tuning keeps timing a candidate whose workers are still warming up") {
    // The baseline's workers reach their steady rate over several probes, each
    // longer than its slice. An alternative settles at once at 0.8 of that rate.
    const std::array<BatchTuningCandidate, 4> candidates{
        {{{256, 1, true}, 256, 256}, {{64, 1}, 64, 64}, {{128, 1}, 64, 64}, {{512, 1}, 64, 64}}};
    double clock = 0;
    std::array<uint32_t, 2> probes{};
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 40.0, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            const bool baseline = policy.lane_capacity == 256;
            return [&, baseline, probe = 0](uint32_t shots, uint64_t) mutable {
                ++probes[baseline];
                const std::array ramp{20.0, 30.0, 60.0, 90.0, 100.0};
                const double rate =
                    baseline ? ramp[std::min<size_t>(probe++, ramp.size() - 1)] : 80.0;
                clock += shots / rate;
            };
        });
    REQUIRE(report.stop_reason == "completed");
    // Probes at 20 (first use), 30, 60, 90, 100 and 100 shots per second: the
    // sixth is the first that is no faster than the one before it.
    REQUIRE(report.trials.front().shots == 5 * 256);
    REQUIRE(report.trials.front().shots_per_second() == Catch::Approx(100));
    REQUIRE(report.batch_size == 256);
    REQUIRE(report.sharing);
}

TEST_CASE("Batch tuning gives a candidate one timed probe when each exceeds its slice") {
    // Each probe of the 8192-lane candidate takes longer than its 25 s slice.
    // It is still speeding up after the first timed probe, yet stops there and
    // leaves the rest of the budget to the candidates after it.
    std::vector<BatchTuningCandidate> candidates{{{64, 1}, 64, 64}, {{8192, 1, true}, 8192, 8192}};
    for (const uint32_t capacity : {128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        candidates.push_back({{capacity, 1}, 64, 64});
    }
    double clock = 0;
    uint32_t large_probes = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 200.0, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy](uint32_t shots, uint64_t) {
                if (policy.lane_capacity == 8192) {
                    clock += std::array{40.0, 30.0, 28.0}[std::min<uint32_t>(large_probes++, 2)];
                } else {
                    clock += shots / 1000.0;
                }
            };
        });
    REQUIRE(large_probes == 2);
    REQUIRE(report.trials[1].shots == 8192);
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.trials.size() == candidates.size());
}

TEST_CASE("Batch tuning stops timing a candidate far behind the selection") {
    // Rates relative to the 64-lane baseline: 0.4, 0.6 and 1.2.
    const std::array<BatchTuningCandidate, 4> candidates{
        {{{64, 1}, 64, 64}, {{1, 1}, 64, 64}, {{128, 1}, 64, 64}, {{256, 1}, 64, 64}}};
    double clock = 0;
    std::array<uint32_t, 4> probes{};
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 4.0, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            const size_t index = policy.lane_capacity == 64    ? 0
                                 : policy.lane_capacity == 1   ? 1
                                 : policy.lane_capacity == 128 ? 2
                                                               : 3;
            const double rate = std::array{1000.0, 400.0, 600.0, 1200.0}[index];
            return [&, index, rate](uint32_t shots, uint64_t) {
                ++probes[index];
                clock += shots / rate;
            };
        });
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.batch_size == 256);
    // The first probe warms up and four timed probes confirm the gap.
    REQUIRE(probes[1] == 5);
    REQUIRE(report.trials[1].shots == 4 * 64);
    // A candidate within reach of the selection keeps its whole slice, and
    // the time the slow one returned goes to those after it.
    REQUIRE(probes[2] > 5);
    REQUIRE(report.trials[2].elapsed_seconds > report.trials[0].elapsed_seconds);
}

TEST_CASE("Batch tuning rates a candidate by its fastest timed probe") {
    // Every other probe of the packed candidate runs at half speed, as when
    // another process takes its core for a while.
    const std::array<BatchTuningCandidate, 2> candidates{{{{1, 1}, 64, 64}, {{64, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 2.0, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy, probe = 0](uint32_t shots, uint64_t) mutable {
                const bool disturbed = policy.lane_capacity == 64 && probe++ % 2 == 1;
                clock += shots / (policy.lane_capacity == 1 ? 900.0 : disturbed ? 500.0 : 1000.0);
            };
        });
    const auto& packed = report.trials[1];
    REQUIRE(packed.shots > 2 * 64);
    REQUIRE(packed.shots / packed.elapsed_seconds < 900);
    REQUIRE(packed.shots_per_second() == Catch::Approx(1000));
    REQUIRE(report.batch_size == 64);
}

TEST_CASE("Batch tuning times the baseline again before another candidate replaces it") {
    using clifft::sampling::batch_detail::BatchTuningSweep;
    // The baseline runs first, while the machine is slow, and at its real rate
    // when timed again. The alternative is steady throughout.
    const double real_rate = GENERATE(100.0, 60.0);
    const BatchTuningCandidate baseline{{256, 1, true}, 64, 64};
    const BatchTuningCandidate alternative{{64, 1, true}, 64, 64};
    double clock = 0;
    uint32_t baseline_trials = 0;
    const auto make_probe = [&](BatchExecutionPolicy policy) {
        const double rate = policy.lane_capacity == 64 ? 80.0
                            : ++baseline_trials == 1   ? 30.0
                                                       : real_rate;
        return [&, rate](uint32_t shots, uint64_t) { clock += shots / rate; };
    };
    BatchTuningSweep sweep(baseline.policy, 1, 60.0, clifft::seed_root_from_seed(42),
                           [&] { return clock; });
    REQUIRE(sweep.measure(baseline, 3, make_probe));
    REQUIRE(sweep.measure(alternative, 2, make_probe));
    // At 100 shots per second the baseline takes the selection back. At 60 the
    // alternative stays more than the margin ahead.
    REQUIRE(sweep.confirm_baseline(baseline, make_probe) == (real_rate == 100.0));
    const auto report = sweep.finish();
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.trials.size() == 3);
    REQUIRE(report.trials[2].batch_size == 256);
    REQUIRE(report.trials[2].shots_per_second() == Catch::Approx(real_rate));
    REQUIRE(report.batch_size == (real_rate == 100.0 ? 256u : 64u));
}

TEST_CASE("Batch tuning does not time a leading baseline again") {
    using clifft::sampling::batch_detail::BatchTuningSweep;
    const BatchTuningCandidate baseline{{256, 1}, 64, 64};
    const BatchTuningCandidate alternative{{64, 1}, 64, 64};
    double clock = 0;
    uint32_t prepared = 0;
    const auto make_probe = [&](BatchExecutionPolicy policy) {
        ++prepared;
        return [&, policy](uint32_t shots, uint64_t) {
            clock += shots / (policy.lane_capacity == 256 ? 100.0 : 80.0);
        };
    };
    BatchTuningSweep sweep(baseline.policy, 1, 60.0, clifft::seed_root_from_seed(42),
                           [&] { return clock; });
    REQUIRE(sweep.measure(baseline, 3, make_probe));
    REQUIRE_FALSE(sweep.measure(alternative, 2, make_probe));
    REQUIRE_FALSE(sweep.confirm_baseline(baseline, make_probe));
    REQUIRE(prepared == 2);
    REQUIRE(sweep.finish().trials.size() == 2);
}

TEST_CASE("Batch tuning sweep reports each new selection and its noise settings") {
    using clifft::sampling::batch_detail::BatchTuningSweep;
    const BatchTuningCandidate baseline{{1, 2}, 2, 2};
    const BatchTuningCandidate slower{
        {.lane_capacity = 64, .worker_count = 2, .noise_mode = BatchNoiseMode::Sparse}, 128, 128};
    const BatchTuningCandidate faster{{.lane_capacity = 256,
                                       .worker_count = 1,
                                       .sharing = true,
                                       .noise_mode = BatchNoiseMode::SiteRows,
                                       .group_by_noise = true},
                                      256,
                                      256};
    double clock = 0;
    const auto probe_at = [&](double rate) {
        return [&, rate](BatchExecutionPolicy) {
            return [&, rate](uint32_t shots, uint64_t) { clock += shots / rate; };
        };
    };
    BatchTuningSweep sweep(
        baseline.policy, 1, 3.0, clifft::seed_root_from_seed(42), [&] { return clock; }, 100000);
    REQUIRE(sweep.measure(baseline, 3, probe_at(1000)));
    REQUIRE_FALSE(sweep.measure(slower, 2, probe_at(900)));
    REQUIRE(sweep.measure(faster, 1, probe_at(5000)));
    const auto report = sweep.finish();
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.sharing);
    REQUIRE(report.batch_size == 256);
    REQUIRE(report.shot_workers == 1);
    REQUIRE(report.noise_preparation == BatchNoiseMode::SiteRows);
    REQUIRE(report.group_by_noise);
    REQUIRE(report.trials.size() == 3);
    REQUIRE_FALSE(report.trials[0].noise_preparation.has_value());
    REQUIRE(report.trials[1].noise_preparation == BatchNoiseMode::Sparse);
    REQUIRE_FALSE(report.trials[1].group_by_noise);
    REQUIRE(report.trials[2].group_by_noise);
}

TEST_CASE("Batch tuning packed capacities leave no gap wider than a factor of two") {
    const auto plan = compile_tuning_plan("H 0\nT 0\nM 0");
    const auto candidates = batch_tuning_candidates(plan, 1 << 20, 1, 1, RecordOutputs::All,
                                                    BatchSamplingMode::Ordinary, 0, {1, 1});
    std::vector<uint32_t> capacities;
    for (const auto& candidate : candidates) {
        if (candidate.policy.lane_capacity > 1) {
            capacities.push_back(candidate.policy.lane_capacity);
        }
    }
    std::ranges::sort(capacities);
    REQUIRE(capacities.size() >= 2);
    REQUIRE(capacities.front() == kDefaultMinAutoBatchShots);
    REQUIRE(capacities.back() == kMaxExplicitBatchShots);
    for (size_t i = 1; i < capacities.size(); ++i) {
        REQUIRE(capacities[i] <= 2 * capacities[i - 1]);
    }
}

TEST_CASE("Batch tuning replaces the selection only beyond the measurement margin") {
    const double gain = GENERATE(1.02, 1.05);
    const std::array<BatchTuningCandidate, 2> candidates{{{{64, 1}, 64, 64}, {{256, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 4.0, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy](uint32_t shots, uint64_t) {
                clock += shots / (policy.lane_capacity == 64 ? 1000.0 : 1000.0 * gain);
            };
        });
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.batch_size == (gain > 1.03 ? 256 : 64));
}

TEST_CASE("Batch tuning keeps a baseline that was timed only by its first probe") {
    // First use takes most of the budget, so no second probe of the baseline
    // fits, while the alternative is timed after its own first probe.
    const std::array<BatchTuningCandidate, 2> candidates{{{{64, 1}, 64, 64}, {{1, 1}, 64, 64}}};
    double clock = 0;
    const auto report = sweep_batch_candidates(
        candidates, candidates.front().policy, 1, 0.25, clifft::seed_root_from_seed(42),
        [&] { return clock; },
        [&](BatchExecutionPolicy policy) {
            return [&, policy](uint32_t shots, uint64_t) {
                clock += policy.lane_capacity == 64 ? 0.15 : shots / 10000.0;
            };
        });
    REQUIRE(report.trials.size() == 2);
    REQUIRE(report.trials.front().used_warmup());
    REQUIRE(report.trials.back().shots > 0);
    REQUIRE(report.trials.back().shots_per_second() > report.trials.front().shots_per_second());
    REQUIRE_FALSE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "insufficient_measurements");
    REQUIRE(report.batch_size == 64);
}

TEST_CASE("Batch tuning accepts a baseline whose second timing ran past its first probe") {
    using clifft::sampling::batch_detail::BatchTuningSweep;
    // First use of the baseline takes most of the budget, so its first trial
    // ends after one probe. Timed again at the end, it runs at its real rate,
    // which the alternative beats by more than the margin.
    const BatchTuningCandidate baseline{{256, 1, true}, 64, 64};
    const BatchTuningCandidate alternative{{64, 1, true}, 64, 64};
    double clock = 0;
    uint32_t baseline_probes = 0;
    const auto make_probe = [&](BatchExecutionPolicy policy) {
        return [&, policy](uint32_t shots, uint64_t) {
            if (policy.lane_capacity == 64) {
                clock += shots / 80000.0;
            } else {
                clock += ++baseline_probes == 1 ? 0.15 : shots / 40000.0;
            }
        };
    };
    BatchTuningSweep sweep(baseline.policy, 1, 0.25, clifft::seed_root_from_seed(42),
                           [&] { return clock; });
    REQUIRE(sweep.measure(baseline, 3, make_probe));
    REQUIRE(sweep.measure(alternative, 2, make_probe));
    REQUIRE_FALSE(sweep.confirm_baseline(baseline, make_probe));
    const auto report = sweep.finish();
    REQUIRE(report.trials.size() == 3);
    REQUIRE(report.trials.front().used_warmup());
    REQUIRE(report.trials.back().shots > 0);
    REQUIRE(report.trials.back().shots_per_second() == Catch::Approx(40000));
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.stop_reason == "completed");
    REQUIRE(report.batch_size == 64);
}

TEST_CASE("Batch tuning accepts a baseline first rated by its second timing") {
    using clifft::sampling::batch_detail::BatchTuningSweep;
    // Preparing the baseline takes longer than its first slice, so that trial
    // runs no probe. Timed at the end, the baseline is slower than the
    // alternative by more than the margin.
    const BatchTuningCandidate baseline{{256, 1, true}, 64, 64};
    const BatchTuningCandidate alternative{{64, 1, true}, 64, 64};
    double clock = 0;
    uint32_t baseline_trials = 0;
    const auto make_probe = [&](BatchExecutionPolicy policy) {
        if (policy.lane_capacity == 256 && ++baseline_trials == 1) {
            clock += 0.09;
        }
        const double rate = policy.lane_capacity == 64 ? 80000.0 : 40000.0;
        return [&, rate](uint32_t shots, uint64_t) { clock += shots / rate; };
    };
    BatchTuningSweep sweep(baseline.policy, 1, 0.25, clifft::seed_root_from_seed(42),
                           [&] { return clock; });
    REQUIRE_FALSE(sweep.measure(baseline, 3, make_probe));
    REQUIRE(sweep.measure(alternative, 2, make_probe));
    REQUIRE_FALSE(sweep.confirm_baseline(baseline, make_probe));
    const auto report = sweep.finish();
    REQUIRE(report.trials.size() == 3);
    REQUIRE(report.trials.front().warmup_shots == 0);
    REQUIRE(report.trials.front().shots == 0);
    REQUIRE(report.trials.back().shots_per_second() == Catch::Approx(40000));
    REQUIRE(report.sufficient_measurements);
    REQUIRE(report.batch_size == 64);
}

TEST_CASE("Batch tuning explores above the automatic width cutoff with bounded storage") {
    const auto plan =
        compile_tuning_plan("H 0 1 2 3 4 5 6 7 8\nT 0 1 2 3 4 5 6 7 8\nM 0 1 2 3 4 5 6 7 8");
    REQUIRE(plan.peak_active_width() == 9);
    auto baseline =
        resolve_batch_execution_policy(plan, 8193, 2, 1, BatchOutputMode::Rows, std::nullopt);
    REQUIRE(baseline.lane_capacity == 1);
    baseline.worker_count = 2;
    const auto candidates = batch_tuning_candidates(plan, 8193, 2, 1, RecordOutputs::All,
                                                    BatchSamplingMode::Ordinary, 0, baseline);
    REQUIRE(candidates.size() >= 3);
    for (const auto& candidate : candidates) {
        REQUIRE(candidate.min_probe_shots >= candidate.policy.worker_count);
        REQUIRE(candidate.max_probe_shots <= 8193);
        if (candidate.policy.lane_capacity > 1) {
            const auto bytes = batch_detail::batch_worker_storage_bytes(
                plan, candidate.policy.lane_capacity, BatchOutputMode::Rows,
                BatchSamplingMode::Ordinary);
            REQUIRE(bytes <= kDefaultBatchWorkerBudget);
            REQUIRE(bytes * candidate.policy.worker_count <= kDefaultBatchTotalWorkerBudget);
        }
    }
    const auto constrained = batch_tuning_candidates(plan, 8193, 2, 1, RecordOutputs::All,
                                                     BatchSamplingMode::FixedFaults,
                                                     kDefaultBatchWorkerBudget, baseline);
    REQUIRE(constrained.size() == 1);
    REQUIRE(constrained.front().policy.lane_capacity == 1);
    REQUIRE(batch_tuning_candidates(plan, 8193, 2, 2, RecordOutputs::All,
                                    BatchSamplingMode::Ordinary, 0, baseline)
                .size() == 1);
}

TEST_CASE("Batch tuning deduplicates clipped capacities and respects total worker memory") {
    const auto plan = compile_tuning_plan("H 0\nT 0\nM 0");
    const auto small = batch_tuning_candidates(plan, 7, 2, 1, RecordOutputs::All,
                                               BatchSamplingMode::Ordinary, 0, {1, 2});
    REQUIRE(small.size() == 2);
    REQUIRE(small.back().policy.lane_capacity == 7);
    REQUIRE(small.back().policy.worker_count == 1);
    REQUIRE(small.back().min_probe_shots == 7);
    const auto constrained = batch_tuning_candidates(plan, 100000, 16, 1, RecordOutputs::All,
                                                     BatchSamplingMode::Ordinary,
                                                     kDefaultBatchWorkerBudget / 2, {1, 16});
    REQUIRE(constrained.size() == 1);
}

TEST_CASE("Batch tuning charges page rounded classical workspace at each capacity") {
    const auto plan = compile_tuning_plan("M 0");
    constexpr uint32_t capacity = 64;
    constexpr uint64_t columns = 7;
    const auto executor_bytes = batch_detail::batch_worker_storage_bytes(
        plan, capacity, BatchOutputMode::Rows, BatchSamplingMode::ExternalInputs);
    const auto column_bytes = packed_bit_columns_storage_bytes(columns, capacity);
    REQUIRE(column_bytes > columns * sizeof(uint64_t));
    const auto extra = kDefaultBatchWorkerBudget - executor_bytes - column_bytes + 1;
    const auto candidates =
        batch_tuning_candidates(plan, 10000, 1, 1, RecordOutputs::All,
                                BatchSamplingMode::ExternalInputs, extra, {1, 1}, columns);
    REQUIRE(candidates.size() == 1);
    CHECK(candidates.front().policy.lane_capacity == 1);

    constexpr uint32_t workers = 9;
    const auto total_extra =
        kDefaultBatchTotalWorkerBudget / workers - executor_bytes - columns * sizeof(uint64_t);
    const auto total_limited = batch_tuning_candidates(plan, 100000, workers, 1, RecordOutputs::All,
                                                       BatchSamplingMode::ExternalInputs,
                                                       total_extra, {1, workers}, columns);
    REQUIRE(total_limited.size() == 1);
}

TEST_CASE("Batch tuning budgets only the requested output columns") {
    const auto plan = compile_tuning_plan(
        "EXP_VAL Z0\nM 0\nMPAD 0 0 0 0 0 0 0 0\n"
        "DETECTOR rec[-9]\nOBSERVABLE_INCLUDE(8) rec[-9]");
    constexpr uint32_t shots = 1 << 23;
    const auto check = [&](SamplingOutputs outputs, uint64_t bytes) {
        const auto tuning =
            batch_detail::ordinary_tuning_plan(plan, shots, 1, outputs, true, nullptr);
        REQUIRE_FALSE(tuning.candidates.empty());
        CHECK(tuning.candidates.front().max_probe_shots ==
              batch_detail::max_batch_probe_shots(shots, bytes));
    };
    // Each bit array starts on a new byte. Expectation values stay doubles.
    check(RecordOutputs::All, 9 + 1 + 9 + sizeof(double));
    check({RecordOutputs::All, true}, 2 + 1 + 2 + sizeof(double));
    check({RecordOutputs::Measurements, true}, 2);
    check({RecordOutputs::Syndromes, true}, 1 + 2);
    check(RecordOutputs::None, 0);
}

TEST_CASE("Batch tuning bounds herald and final status probe outputs") {
    const auto plan = compile_tuning_plan("M 0");
    constexpr uint64_t sidecar_bytes = 1024 * 1024;
    const auto candidates =
        batch_tuning_candidates(plan, 10000, 1, 1, RecordOutputs::All, BatchSamplingMode::Ordinary,
                                0, {1, 1}, 0, sidecar_bytes);
    REQUIRE(candidates.size() == 1);
    CHECK(candidates.front().max_probe_shots == 7);
    CHECK(batch_tuning_candidates(plan, 10000, 1, 1, RecordOutputs::All,
                                  BatchSamplingMode::Ordinary, 0, {1, 1}, 0, 8 * sidecar_bytes)
              .empty());
}

TEST_CASE("Batch tuning validates budgets even for empty sampling calls") {
    const auto plan = compile_tuning_plan("M 0");
    for (double budget : {-1.0, clifft::test::opaque_infinity(), clifft::test::opaque_nan()}) {
        REQUIRE_THROWS_AS(sample(plan, 0, 42, 1, std::nullopt, std::nullopt, budget),
                          std::invalid_argument);
    }
    // A requested batch size leaves the plan sampler nothing to calibrate.
    const auto fixed = sample(plan, 65, 42, 1, std::nullopt, 64, 0.1);
    REQUIRE(fixed.batch_tuning->stop_reason == "single_candidate");
    REQUIRE(fixed.batch_tuning->trials.empty());
    REQUIRE(fixed.batch_tuning->batch_size == 64);
    REQUIRE(fixed.measurements == sample(plan, 65, 42, 1, std::nullopt, 64).measurements);
    const auto empty = sample(plan, 0, 42, 1, std::nullopt, std::nullopt, 0.1);
    REQUIRE(empty.measurements.empty());
    REQUIRE(empty.batch_tuning->stop_reason == "zero_shots");
    REQUIRE(empty.batch_tuning->trial_shots == 0);
    const auto zero_budget = sample(plan, 65, 42, 1, std::nullopt, std::nullopt, 0.0);
    REQUIRE(zero_budget.batch_tuning->stop_reason == "zero_budget");
    REQUIRE(zero_budget.measurements == sample(plan, 65, 42).measurements);
}

TEST_CASE("Batch tuning skips all probes when wide packed candidates exceed memory limits") {
    const auto plan = compile_tuning_plan(
        "H 0 1 2 3 4 5 6 7 8 9 10 11 12 13\n"
        "T 0 1 2 3 4 5 6 7 8 9 10 11 12 13\nM 0");
    REQUIRE(plan.peak_active_width() == 14);
    const auto result = sample(plan, 65, 42, 1, std::nullopt, std::nullopt, 0.1);
    REQUIRE(result.batch_tuning->stop_reason == "single_candidate");
    REQUIRE(result.batch_tuning->trials.empty());
    REQUIRE(result.batch_tuning->trial_shots == 0);
    REQUIRE(result.batch_tuning->batch_size == 1);
    REQUIRE(result.measurements == sample(plan, 65, 42).measurements);
}
