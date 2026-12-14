#pragma once

#include "clifft/sampling/batch/policy.h"
#include "clifft/sampling/results.h"
#include "clifft/util/shot_seed.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace clifft::sampling::batch_detail {

using BatchTuningProbe = std::function<void(uint32_t, uint64_t)>;

struct BatchTuningCandidate {
    BatchExecutionPolicy policy;
    uint32_t min_probe_shots;
    uint32_t max_probe_shots;
};

struct OrdinaryTuningPlan {
    BatchExecutionPolicy baseline;
    std::vector<BatchTuningCandidate> candidates;
};

// The ordinary baseline and its capacity candidates. A requested batch size
// is the baseline and the only candidate.
[[nodiscard]] OrdinaryTuningPlan ordinary_tuning_plan(
    const ExecutablePlan& plan, uint32_t shots, uint32_t shot_workers, SamplingOutputs outputs,
    bool survivors, const PreparedBatchNoise* noise,
    std::optional<uint32_t> batch_size = std::nullopt);

[[nodiscard]] BatchTuningProbe make_ordinary_tuning_probe(const ExecutablePlan& plan,
                                                          BatchExecutionPolicy policy,
                                                          SamplingOutputs outputs, bool survivors,
                                                          const PreparedBatchNoise* noise);

// Calibration bounds row allocations independently of worker storage budgets.
[[nodiscard]] uint64_t output_row_bytes(const ExecutablePlan& plan, SamplingOutputs outputs);

[[nodiscard]] inline uint32_t max_batch_probe_shots(uint32_t shots, uint64_t row_bytes) noexcept {
    constexpr uint64_t kProbeOutputBudget = 8 * 1024 * 1024;
    return static_cast<uint32_t>(
        std::min<uint64_t>(shots, kProbeOutputBudget / std::max<uint64_t>(1, row_bytes)));
}

void validate_tuning_budget(std::optional<double> tuning_budget_seconds);

// For samplers whose batch size is the only calibrated setting, so a requested
// one leaves nothing to calibrate.
void validate_batch_tuning_options(std::optional<uint32_t> batch_size,
                                   std::optional<double> tuning_budget_seconds);

[[nodiscard]] std::vector<BatchTuningCandidate> batch_tuning_candidates(
    const ExecutablePlan& plan, uint32_t shots, uint32_t shot_workers, uint32_t intra_shot_workers,
    SamplingOutputs outputs, BatchSamplingMode sampling_mode, uint64_t additional_worker_bytes,
    BatchExecutionPolicy baseline, uint64_t additional_worker_bit_columns = 0,
    uint64_t additional_output_row_bytes = 0, const PreparedBatchNoise* noise = nullptr);

// Times candidates one at a time within a soft budget and tracks the fastest.
// The clock and probes are injected so budget and selection behavior can be
// tested without depending on machine load or the speed of a particular CPU.
// production_shots amortizes setup and first use over one call for candidates
// that build their workers on every call. Shared workers outlive a call, so
// shared candidates compare by warm throughput. Unset selects every candidate
// by throughput alone.
template <typename Now>
class BatchTuningSweep {
  public:
    BatchTuningSweep(BatchExecutionPolicy baseline, uint32_t intra_shot_workers,
                     double budget_seconds, const SeedRoot& calibration_root, Now now,
                     std::optional<uint32_t> production_shots = std::nullopt)
        : now_(std::move(now)),
          start_(now_()),
          budget_seconds_(budget_seconds),
          calibration_root_(calibration_root),
          production_shots_(production_shots),
          baseline_(baseline),
          selection_(baseline) {
        assert(!production_shots || *production_shots > 0);
        report_.baseline_batch_size = baseline.lane_capacity;
        report_.intra_shot_workers = intra_shot_workers;
        report_.stop_reason = "completed";
    }

    // Times one candidate within an equal share of the remaining budget.
    // remaining counts this candidate and those still to come. Returns whether
    // the candidate became the selection.
    template <typename MakeProbe>
    bool measure(const BatchTuningCandidate& candidate, size_t remaining, MakeProbe&& make_probe) {
        const auto rated = time_candidate(candidate, remaining, make_probe);
        if (!rated) {
            return false;
        }
        if (candidate.policy == baseline_) {
            baseline_selection_rate_ = rated->selection_rate;
            baseline_timed_ = report_.trials.back().shots != 0;
        }
        // The first measured candidate becomes the selection. A later one
        // replaces it only by more than the noise between two measurements.
        if (rated->selection_rate <= kSelectionMargin * best_selection_rate_) {
            return false;
        }
        best_selection_rate_ = rated->selection_rate;
        best_rate_ = rated->rate;
        selection_ = candidate.policy;
        return true;
    }

    // Times the baseline once more when another candidate holds the selection,
    // and returns whether the baseline took it back. The baseline is timed
    // first, when the machine may not have reached its steady speed: threads of
    // a young process pinned to a set of cores take tens of milliseconds to
    // spread across them. The faster of its two rates decides.
    template <typename MakeProbe>
    bool confirm_baseline(const BatchTuningCandidate& baseline, MakeProbe&& make_probe) {
        assert(baseline.policy == baseline_ && "only the baseline is timed twice");
        if (selection_ == baseline_) {
            return false;
        }
        const auto rated = time_candidate(baseline, 1, make_probe);
        if (!rated) {
            return false;
        }
        baseline_timed_ = baseline_timed_ || report_.trials.back().shots != 0;
        // Setup can use up the baseline's first slice and leave it unrated.
        if (baseline_selection_rate_ && rated->selection_rate <= *baseline_selection_rate_) {
            return false;
        }
        baseline_selection_rate_ = rated->selection_rate;
        if (best_selection_rate_ > kSelectionMargin * rated->selection_rate) {
            return false;
        }
        best_selection_rate_ = rated->selection_rate;
        best_rate_ = rated->rate;
        selection_ = baseline_;
        return true;
    }

    // Whether the budget still has time for another candidate.
    [[nodiscard]] bool has_time() { return !exhausted_ && now_() - start_ < budget_seconds_; }

    // The automatic policy can differ from the first candidate when its
    // probe would exceed the output budget.
    [[nodiscard]] BatchTuningReport finish(
        std::optional<BatchExecutionPolicy> fallback = std::nullopt) {
        report_.elapsed_seconds = now_() - start_;
        // Completing a candidate's repetitions is normal. The budget only leaves
        // the sweep incomplete when it prevents measuring a candidate at all.
        if (report_.stop_reason == "completed" && measured_ != offered_) {
            report_.stop_reason = "insufficient_measurements";
        }
        // An unmeasured baseline cannot justify selecting an alternative, even if
        // the latter happened to finish a cheap probe before the deadline. Nor
        // can a baseline rated by first probes alone, which pay for first use,
        // when another candidate was timed after its own.
        const auto timed = [](const BatchTuningTrial& trial) { return trial.shots != 0; };
        const bool baseline_rated =
            baseline_selection_rate_.has_value() &&
            (baseline_timed_ || std::ranges::none_of(report_.trials, timed));
        report_.sufficient_measurements = measured_ >= 2 && baseline_rated;
        if (!report_.sufficient_measurements) {
            selection_ = fallback.value_or(baseline_);
            if (report_.stop_reason != "budget_exhausted") {
                report_.stop_reason = "insufficient_measurements";
            }
        }
        report_.sharing = selection_.sharing;
        report_.batch_size = selection_.lane_capacity;
        report_.shot_workers = selection_.worker_count;
        report_.noise_preparation = selection_.noise_mode;
        report_.group_by_noise = selection_.group_by_noise;
        return std::move(report_);
    }

  private:
    struct Rated {
        // Throughput of the fastest timed probe.
        double rate = 0;
        // The same after any setup is charged over the production call.
        double selection_rate = 0;
    };

    // Runs the probes of one candidate and records its trial. Empty when the
    // budget left no probe a rate could come from.
    template <typename MakeProbe>
    std::optional<Rated> time_candidate(const BatchTuningCandidate& candidate, size_t remaining,
                                        MakeProbe&& make_probe) {
        assert(remaining > 0 && "the timed candidate counts as remaining");
        ++offered_;
        if (exhausted_) {
            return std::nullopt;
        }
        const double candidate_start = now_();
        const double time_left = budget_seconds_ - (candidate_start - start_);
        if (time_left <= 0) {
            report_.stop_reason = "budget_exhausted";
            exhausted_ = true;
            return std::nullopt;
        }
        auto& packed = packed_timings_[candidate.policy.sharing];
        // Scalar timing cannot predict a packed speedup. After a packed probe,
        // use its throughput to avoid starting larger probes near the deadline.
        if (packed.best_rate_per_worker > 0 &&
            candidate.policy.lane_capacity > packed.smallest_capacity &&
            candidate.min_probe_shots /
                    (packed.best_rate_per_worker * candidate.policy.worker_count) >
                time_left) {
            report_.stop_reason = "budget_exhausted";
            return std::nullopt;
        }
        const double slice = time_left / static_cast<double>(remaining);
        BatchTuningTrial trial;
        trial.sharing = candidate.policy.sharing;
        trial.batch_size = candidate.policy.lane_capacity;
        trial.shot_workers = candidate.policy.worker_count;
        trial.noise_preparation = candidate.policy.noise_mode;
        trial.group_by_noise = candidate.policy.group_by_noise;
        {
            auto probe = make_probe(candidate.policy);
            trial.setup_seconds = now_() - candidate_start;
            // Every probe draws new shots. Replaying one seed flatters small
            // batches, whose branch pattern the processor learns.
            auto run = [&](uint32_t shots) {
                const auto words =
                    derive_state(calibration_root_, probe_index_++, kBatchCalibrationDomain);
                const double before = now_();
                probe(shots, words[0]);
                const double elapsed = now_() - before;
                report_.trial_shots += shots;
                return elapsed;
            };
            const auto within_slice = [&] { return now_() - candidate_start < slice; };
            const auto within_budget = [&] { return now_() - start_ < budget_seconds_; };
            if (within_slice() && within_budget()) {
                trial.warmup_seconds = run(candidate.min_probe_shots);
                trial.warmup_shots = candidate.min_probe_shots;
            }
            uint32_t shots = candidate.min_probe_shots;
            // Probes long enough to time, and whether the latest of them was
            // still faster than every probe before it.
            uint32_t timed_probes = 0;
            bool speeding_up = true;
            // The first probe pays for first use, and the workers of a large
            // batch can take several more to reach their steady rate. Probes
            // therefore continue past the slice while the rate is still
            // rising, and refine it inside the slice afterwards. A candidate
            // whose probes each take longer than the slice gets one timed
            // probe, so it cannot use up the budget of those after it.
            while (trial.warmup_shots != 0 && within_budget() && (speeding_up || within_slice())) {
                const double rate = trial.shots_per_second();
                if (rate > 0 && shots / rate > budget_seconds_ - (now_() - start_)) {
                    break;
                }
                if (timed_probes != 0 && !within_slice() && shots / rate > slice) {
                    break;
                }
                const double elapsed = run(shots);
                trial.shots += shots;
                trial.elapsed_seconds += elapsed;
                const double probe_rate = elapsed > 0 ? shots / elapsed : 0;
                if (elapsed >= kMinProbeSeconds || shots == candidate.max_probe_shots) {
                    ++timed_probes;
                    speeding_up = timed_probes < kMinTimedProbes ||
                                  probe_rate > kSelectionMargin * trial.fastest_shots_per_second;
                }
                trial.fastest_shots_per_second =
                    std::max(trial.fastest_shots_per_second, probe_rate);
                // A candidate whose rate has settled far behind the selection
                // cannot overtake it, so its remaining time passes to the
                // candidates still to come.
                if (!speeding_up && timed_probes >= kMinEarlyStopProbes &&
                    trial.shots_per_second() < kContenderFraction * best_rate_) {
                    break;
                }
                // Longer chunks amortize worker launch and clock overhead on
                // cheap circuits.
                if (elapsed < kMinProbeSeconds) {
                    shots = static_cast<uint32_t>(std::min<uint64_t>(
                        static_cast<uint64_t>(shots) * 2, candidate.max_probe_shots));
                }
            }
        }
        report_.trials.push_back(trial);
        if (trial.warmup_shots == 0 && trial.shots == 0) {
            report_.stop_reason = "budget_exhausted";
        }
        const double rate = trial.shots_per_second();
        if (rate <= 0) {
            return std::nullopt;
        }
        ++measured_;
        if (trial.batch_size > 1) {
            packed.best_rate_per_worker =
                std::max(packed.best_rate_per_worker, rate / trial.shot_workers);
            packed.smallest_capacity = packed.smallest_capacity == 0
                                           ? trial.batch_size
                                           : std::min(packed.smallest_capacity, trial.batch_size);
        }
        double selection_rate = rate;
        if (production_shots_ && !trial.sharing) {
            // Preallocated buffers can incur page faults on their first use.
            // Charge this excess once, not once per chunk or once per shot.
            const double first_use_seconds =
                trial.used_warmup()
                    ? 0.0
                    : std::max(0.0, trial.warmup_seconds - trial.warmup_shots / rate);
            selection_rate = *production_shots_ /
                             (trial.setup_seconds + first_use_seconds + *production_shots_ / rate);
        }
        return Rated{.rate = rate, .selection_rate = selection_rate};
    }

    // A shorter probe times worker launch and the clock more than the shots.
    static constexpr double kMinProbeSeconds = 0.001;

    // A rate counts as settled once a second probe of that length is no
    // faster than the first.
    static constexpr uint32_t kMinTimedProbes = 2;

    // Another process on the same core can halve a probe's rate, so only a
    // settled rate below this fraction of the selection stops a candidate early.
    static constexpr double kContenderFraction = 0.5;

    // New workers can run their first few calls at one slow rate while their
    // memory is still being mapped, which two equal probes would take for
    // settled. A candidate is dropped early only after this many.
    static constexpr uint32_t kMinEarlyStopProbes = 4;

    // Two calibrations of one candidate differ by a few percent even when its
    // fastest probe is undisturbed.
    static constexpr double kSelectionMargin = 1.03;

    struct PackedTiming {
        double best_rate_per_worker = 0;
        uint32_t smallest_capacity = 0;
    };

    Now now_;
    double start_;
    double budget_seconds_;
    SeedRoot calibration_root_;
    std::optional<uint32_t> production_shots_;
    BatchExecutionPolicy baseline_;
    BatchExecutionPolicy selection_;
    BatchTuningReport report_;
    double best_selection_rate_ = 0;
    // The faster rate of the baseline's trials, once one of them has a rate.
    std::optional<double> baseline_selection_rate_;
    // Whether a trial of the baseline ran probes after its first.
    bool baseline_timed_ = false;
    // Throughput of the selection, before any setup is charged to it.
    double best_rate_ = 0;
    // Ordinary and shared packed candidates are timed separately.
    std::array<PackedTiming, 2> packed_timings_{};
    size_t offered_ = 0;
    size_t measured_ = 0;
    uint64_t probe_index_ = 0;
    bool exhausted_ = false;
};

// Measures a fixed list of candidates in order and reports the selection.
template <typename Now, typename MakeProbe>
BatchTuningReport sweep_batch_candidates(std::span<const BatchTuningCandidate> candidates,
                                         BatchExecutionPolicy baseline, uint32_t intra_shot_workers,
                                         double budget_seconds, const SeedRoot& calibration_root,
                                         Now&& now, MakeProbe&& make_probe,
                                         std::optional<uint32_t> production_shots = std::nullopt) {
    BatchTuningSweep sweep(baseline, intra_shot_workers, budget_seconds, calibration_root,
                           std::forward<Now>(now), production_shots);
    for (size_t i = 0; i < candidates.size(); ++i) {
        (void)sweep.measure(candidates[i], candidates.size() - i, make_probe);
    }
    return sweep.finish();
}

}  // namespace clifft::sampling::batch_detail
