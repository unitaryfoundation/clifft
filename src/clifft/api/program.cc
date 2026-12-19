#include "clifft/api/program.h"

#include "clifft/api/sampling_preparation.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/active_width_analysis.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/optimizer/peephole.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sharing_executor.h"
#include "clifft/util/numeric.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace clifft {

struct Program::Data {
    struct SamplingVariant {
        std::optional<sampling::ExecutablePlan> plan;
        std::string reason = "reconstruction is disabled";
    };

    struct EarlyCheckPreparations {
        std::array<detail::LazyPrepared<SamplingPreparation>, 2> by_early_postselection;
    };

    struct SummaryPreparations {
        std::array<EarlyCheckPreparations, 2> by_survivor_counts;
    };

    struct OutputPreparations {
        std::array<SummaryPreparations, 2> by_fixed_faults;
    };

    explicit Data(sampling::ExecutablePlan plan)
        : num_qubits(plan.num_qubits()),
          num_visible_records(plan.num_visible_records()),
          num_hidden_records(plan.num_hidden_records()),
          num_detectors(plan.num_detectors()),
          num_observables(plan.num_observables()),
          num_exp_vals(plan.num_exp_vals()),
          has_postselection(plan.has_postselection()),
          original(std::move(plan)) {
        if (original->uses_runtime_frame()) {
            runtime_frame_fallback_reason.clear();
        }
    }

    explicit Data(const HirModule& hir, std::string overflow_reason = {})
        : num_qubits(hir.num_qubits),
          num_visible_records(hir.num_measurements),
          num_hidden_records(hir.num_hidden_measurements),
          num_detectors(hir.num_detectors),
          num_observables(hir.num_observables),
          num_exp_vals(hir.num_exp_vals),
          has_postselection(std::ranges::any_of(
              std::span(hir.postselection.mask)
                  .first(std::min<size_t>(hir.num_detectors, hir.postselection.mask.size())),
              [](uint8_t flag) { return flag != 0; })),
          original_overflow_reason(std::move(overflow_reason)) {}

    uint32_t num_qubits = 0;
    uint32_t num_visible_records = 0;
    uint32_t num_hidden_records = 0;
    uint32_t num_detectors = 0;
    uint32_t num_observables = 0;
    uint32_t num_exp_vals = 0;
    bool has_postselection = false;

    std::optional<sampling::ExecutablePlan> original;
    std::string original_overflow_reason;
    std::string runtime_frame_fallback_reason = "runtime_frame is disabled";
    // Prepared once during compilation, then immutable for concurrent sampling.
    std::array<SamplingVariant, 2> variants;
    std::array<OutputPreparations, 4> preparations;
};

Program::Program(sampling::ExecutablePlan original, std::string runtime_frame_fallback_reason) {
    auto data = std::make_shared<Data>(std::move(original));
    if (!data->original->uses_runtime_frame()) {
        data->runtime_frame_fallback_reason = std::move(runtime_frame_fallback_reason);
    }
    data_ = std::move(data);
}

Program::Program(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

sampling::SamplingPlan plan_required_frame(const HirModule& hir) {
    const auto optimize = [&] {
        HirModule optimized = hir;
        default_hir_pass_manager().run(optimized);
        return sampling::plan_sampling(optimized, {.runtime_frame = true});
    };
    sampling::SamplingPlan original;
    try {
        original = sampling::plan_sampling(hir, {.runtime_frame = true});
    } catch (const std::overflow_error&) {
        return optimize();
    }
    if (original.peak_active_width == 0) {
        return original;
    }

    // A smaller upper bound can hide a larger guaranteed allocation. When
    // both lower bounds are loose, width 23 limits one optimized scalar
    // state's coefficients and scratch to 192 MiB.
    constexpr uint32_t kMaxOptimizedFrameWidth = 23;
    try {
        auto candidate = optimize();
        const uint32_t width = candidate.peak_active_width;
        if (width < original.peak_active_width &&
            candidate.peak_width_lower_bound <= original.peak_width_lower_bound &&
            (width <= kMaxOptimizedFrameWidth || width < original.peak_width_lower_bound)) {
            return candidate;
        }
    } catch (const std::overflow_error&) {
        // The original order still fits.
    } catch (const std::bad_alloc&) {
        // The optional optimization can run out of memory building the schedule.
    }
    return original;
}

Program Program::lower(const HirModule& hir, sampling::SamplingPlanOptions options) {
    sampling::ExecutablePlan plan(sampling::plan_sampling(hir, options));
    if (!options.runtime_frame) {
        return Program(std::move(plan));
    }
    const auto unsupported = sampling::runtime_frame_unsupported_reason(hir);
    return Program(
        std::move(plan),
        std::string(unsupported.empty()
                        ? "no T region or conditioned gate needs a runtime Clifford frame"
                        : unsupported));
}

// A small phase core is a search hint. The executable must also prove that
// the remaining measurements can be sampled jointly.
static std::optional<sampling::ExecutablePlan> try_joint_readout(
    const GlobalReconstruction& layer, const PostselectionMetadata& postselection,
    const ReconstructionLimits& limits) {
    try {
        auto lowered = lower_global_reconstruction(layer, postselection, limits);
        if (lowered.hir) {
            sampling::ExecutablePlan plan(
                sampling::plan_sampling(*lowered.hir, {.runtime_frame = true}));
            if (plan.has_joint_frame_measurements())
                return plan;
        }
    } catch (const std::overflow_error&) {
        // The static schedule may still fit.
    } catch (const std::bad_alloc&) {
        // Release the optional candidate before scheduling.
    }
    return std::nullopt;
}

Program Program::compile(const Circuit& source, const HirModule& original_hir,
                         std::optional<bool> reconstruction, const ReconstructionLimits& limits,
                         std::optional<bool> runtime_frame, bool original_hir_unoptimized) {
    // A conditioned gate other than a Pauli requires a frame at any width.
    const bool frame_required = runtime_frame != false && original_hir.has_conditioned_gate();
    const auto plan_on_frame = [&] {
        std::optional<HirModule> traced;
        if (!original_hir_unoptimized) {
            traced.emplace(trace(source));
            traced->postselection = original_hir.postselection;
        }
        const HirModule& hir = traced ? *traced : original_hir;
        return frame_required ? plan_required_frame(hir)
                              : sampling::plan_sampling(hir, {.runtime_frame = true});
    };
    // The automatic choice compares a frame plan's upper bound on the active
    // width with an ordinary plan's width. Below this ordinary width,
    // coefficient work costs less than maintaining the frame; at it, one state
    // holds a MiB of coefficients.
    constexpr uint32_t kMinOrdinaryWidthForRuntimeFrame = 16;

    // Without conditioned gates or instruments, the dormant stabilizers
    // give the exact ordinary peak. A winning frame needs only this number.
    // At the dense limit, let the ordinary planner report the overflow.
    std::optional<uint32_t> ordinary_width;
    if (!runtime_frame.has_value() && !frame_required && original_hir.instrument_sites.empty() &&
        original_hir.num_qubits >= kMinOrdinaryWidthForRuntimeFrame) {
        const uint32_t peak = summarize_active_width(original_hir).peak_width;
        if (peak >= kMinOrdinaryWidthForRuntimeFrame && peak < kDenseActiveWidthLimit) {
            ordinary_width = peak;
        }
    }
    std::shared_ptr<Data> data;
    if (ordinary_width) {
        data = std::make_shared<Data>(original_hir);
    } else {
        try {
            data = std::make_shared<Data>(sampling::ExecutablePlan(
                frame_required ? plan_on_frame() : sampling::plan_sampling(original_hir)));
            ordinary_width = data->original->peak_active_width();
            if (frame_required && !data->original->uses_runtime_frame()) {
                data->runtime_frame_fallback_reason =
                    "conditioned gates are planned without a runtime Clifford frame";
            }
        } catch (const std::overflow_error& overflow) {
            if (reconstruction == false && runtime_frame == false) {
                throw;
            }
            data = std::make_shared<Data>(original_hir, overflow.what());
            if (frame_required) {
                data->runtime_frame_fallback_reason = overflow.what();
            }
        }
    }
    // With this much less width, a frame plan on the scalar executor
    // still samples faster than the ordinary plan shared or packed.
    constexpr uint32_t kMinRuntimeFrameWidthReduction = 4;
    constexpr auto kReducedWithoutFrame =
        "signed T regions reduce without a runtime Clifford frame";
    const auto beats_ordinary = [&](const sampling::SamplingPlan& plan) {
        const uint32_t reduction = plan.frame_width ? kMinRuntimeFrameWidthReduction : 1;
        return !ordinary_width || plan.peak_active_width + reduction <= *ordinary_width;
    };
    uint32_t frame_width_lower_bound = 0;
    if (runtime_frame != false && !frame_required) {
        std::string& reason = data->runtime_frame_fallback_reason;
        reason.clear();
        const bool compare_upper_bound = !runtime_frame.has_value() && ordinary_width.has_value();
        if (compare_upper_bound && *ordinary_width < kMinOrdinaryWidthForRuntimeFrame) {
            // Decided without tracing or planning the circuit a second time.
            reason = "ordinary plan is narrower than " +
                     std::to_string(kMinOrdinaryWidthForRuntimeFrame);
        } else if (const std::string_view unsupported =
                       sampling::runtime_frame_unsupported_reason(original_hir);
                   !unsupported.empty()) {
            reason = unsupported;
        } else {
            try {
                const auto candidate = plan_on_frame();
                sampling::ExecutablePlan frame(candidate);
                // The initial allocation covers all static actions. Rotations
                // on fresh axes can force a larger state while a frame is live.
                const uint32_t required_width = candidate.peak_width_lower_bound;
                // Signed regions can reduce without leaving a frame action:
                // their corrections cancel or compose to Paulis. That plan
                // runs on every executor, so any width it saves is kept.
                const bool needs_frame = frame.uses_runtime_frame();
                if (needs_frame && !runtime_frame.has_value() && !data->has_postselection) {
                    // A rejected shot can stop before the frame reaches the
                    // minimum width of a complete trajectory.
                    frame_width_lower_bound = required_width;
                }
                if (!needs_frame && !beats_ordinary(candidate)) {
                    reason = "no signed T region is narrower on a runtime Clifford frame";
                } else if (runtime_frame == true && data->original &&
                           required_width > data->original->peak_active_width()) {
                    reason = "runtime Clifford frame requires a dense state of width at least " +
                             std::to_string(required_width) +
                             ", but the ordinary plan needs only " +
                             std::to_string(data->original->peak_active_width());
                } else if (needs_frame && compare_upper_bound && !beats_ordinary(candidate)) {
                    reason = "runtime Clifford frame reduces peak active width by fewer than " +
                             std::to_string(kMinRuntimeFrameWidthReduction);
                } else {
                    if (!needs_frame) {
                        reason = kReducedWithoutFrame;
                    }
                    data->num_hidden_records = frame.num_hidden_records();
                    data->original.emplace(std::move(frame));
                    data->original_overflow_reason.clear();
                }
            } catch (const std::overflow_error& overflow) {
                reason = overflow.what();
            }
        }
    }
    // A deferred ordinary plan is still needed when the frame loses.
    if (ordinary_width && !data->original) {
        data->original.emplace(sampling::plan_sampling(original_hir));
        assert(data->original->peak_active_width() == *ordinary_width);
    }
    if (reconstruction == false && !data->original) {
        throw std::overflow_error(data->original_overflow_reason + " (runtime frame fallback: " +
                                  data->runtime_frame_fallback_reason + ")");
    }

    // An explicitly requested frame yields to reconstruction up to its initial
    // capacity. Auto also counts unavoidable growth and accepts reconstructions
    // below the ordinary width threshold, capped by the frame's upper bound.
    const bool frame_original = data->original && data->original->uses_runtime_frame();
    uint32_t width_limit =
        data->original ? data->original->peak_active_width() : kDenseActiveWidthLimit;
    if (frame_original) {
        const uint32_t initial = data->original->initial_capacity_width();
        const uint32_t narrow_limit = std::min(kMinOrdinaryWidthForRuntimeFrame - 1, width_limit);
        width_limit = runtime_frame.has_value()
                          ? initial
                          : std::max({initial, frame_width_lower_bound, narrow_limit});
    }
    // Spend the full scheduling budget when a dense original state already costs
    // over a MiB in coefficients, or reconstruction is the only sampling path.
    auto budget = limits;
    constexpr uint32_t kSmallOriginalWidth = 16;
    constexpr uint32_t kSmallScheduleBudget = 2048;
    if (!reconstruction.has_value() && width_limit <= kSmallOriginalWidth) {
        budget.max_schedule_operations =
            std::min(budget.max_schedule_operations, kSmallScheduleBudget);
    }
    const bool compare_cost = !reconstruction.has_value() && data->original.has_value();
    // Estimate sharing on the original to avoid building a static plan just
    // to price the search. A narrower reconstruction may use packed execution.
    const bool favor_sharing =
        compare_cost && !runtime_frame.has_value() && !frame_original &&
        data->original->has_bounded_trajectory_divergence(sampling::kMaxAutoSharedBatchShots);
    const bool try_joint = runtime_frame != false && !favor_sharing;
    const auto fits_width = [&](uint32_t width) {
        return width < width_limit || (width == width_limit && (compare_cost || frame_original));
    };
    const bool has_syndrome_outputs = source.num_detectors != 0 || source.num_observables != 0;
    std::optional<GlobalSamplingReconstructor> reconstructor;
    std::optional<bool> syndrome_actions_inflated;
    for (bool keep_records : {false, true}) {
        if (reconstruction == false) {
            break;
        }
        auto& variant = data->variants[keep_records];
        if (data->num_exp_vals != 0) {
            variant.reason = "EXP_VAL requires the original state evolution";
            continue;
        }
        if (data->original && data->original->peak_active_width() == 0 &&
            (!frame_original || data->original->has_joint_frame_measurements())) {
            variant.reason = "original active width is already zero";
            continue;
        }
        if (!has_syndrome_outputs && (!keep_records || source.num_measurements == 0)) {
            variant.reason = "no requested sampling outputs";
            continue;
        }
        if (!reconstructor) {
            reconstructor.emplace(source, budget);
        }
        const auto outputs =
            keep_records ? ReconstructionOutputs::Records : ReconstructionOutputs::Detectors;
        auto result = reconstructor->reconstruct(outputs, try_joint);
        if (result.reconstruction && !result.reconstruction->peak_active_width.has_value()) {
            variant.plan =
                try_joint_readout(*result.reconstruction, original_hir.postselection, budget);
            if (variant.plan && fits_width(variant.plan->peak_active_width())) {
                variant.reason = "joint readout needs at most one active qubit";
                continue;
            }
            // Rebuild from the prepared dilation only if the proof or width check fails.
            variant.plan.reset();
            result.reconstruction.reset();
            result = reconstructor->reconstruct(outputs);
        }
        if (keep_records) {
            reconstructor.reset();
        }
        if (!result.reconstruction) {
            variant.reason = std::move(result.fallback_reason);
            continue;
        }
        // A tied schedule can become narrower after HIR optimization. Skip wider
        // schedules when an original plan exists. On overflow, the only viable
        // plan can emerge after lowering even if its schedule is too wide.
        if (data->original && *result.reconstruction->peak_active_width > width_limit) {
            variant.reason = frame_original
                                 ? "reconstruction schedule is wider than the runtime Clifford "
                                   "frame plan allows"
                                 : "reconstruction schedule does not reduce peak active width";
            continue;
        }
        auto lowered =
            lower_global_reconstruction(*result.reconstruction, original_hir.postselection, budget);
        result.reconstruction.reset();
        if (!lowered.hir) {
            variant.reason = std::move(lowered.fallback_reason);
            continue;
        }
        // Reconstructed HIR is already scheduled; run the remaining default
        // passes so caller-owned pass objects reflect only the original HIR.
        auto passes = default_hir_pass_manager(/*include_schedule=*/false);
        passes.run(*lowered.hir);
        // Check peak width before plan_sampling(), which enforces the active-width
        // cap and would otherwise throw on a wide candidate.
        const uint32_t width = summarize_active_width(*lowered.hir).peak_width;
        if (!fits_width(width)) {
            variant.reason =
                frame_original   ? "reconstruction is wider than the runtime Clifford frame plan "
                                   "allows"
                : data->original ? "reconstruction does not reduce peak active width"
                                 : "reconstruction reaches the dense active-width limit";
            continue;
        }
        sampling::ExecutablePlan executable(sampling::plan_sampling(*lowered.hir));
        lowered.hir.reset();
        const bool actions_inflated =
            compare_cost &&
            uint64_t{executable.num_actions()} * 10 > uint64_t{data->original->num_actions()} * 11;
        if (!keep_records) {
            syndrome_actions_inflated = actions_inflated;
        }
        // Under postselection on narrow originals, small width drops whose
        // syndrome plan inflates actions add more trajectory splits than the
        // narrower state saves. When both schedules are static, use the
        // syndrome comparison so record writes alone cannot trip the guard.
        // A joint readout has no comparable static action count.
        constexpr uint32_t kMinPostselectedWidthReduction = 3;
        if (compare_cost && data->has_postselection && width != 0 && width < width_limit &&
            width_limit <= kSmallOriginalWidth &&
            width_limit - width < kMinPostselectedWidthReduction &&
            syndrome_actions_inflated.value_or(actions_inflated)) {
            variant.reason =
                "postselected reconstruction saves at most two qubits while increasing actions";
            continue;
        }
        if (compare_cost && !frame_original && width == width_limit) {
            const auto work = [](const sampling::ExecutablePlan& p) {
                return saturating_add_u64(
                    p.estimated_batch_lane_work(sampling::BatchOutputMode::AggregateSurvivors),
                    uint64_t{p.num_actions()} + p.num_noise_sites());
            };
            if (executable.num_actions() > data->original->num_actions() ||
                work(executable) >= work(*data->original)) {
                variant.reason = "original plan has lower or equal estimated work";
                continue;
            }
        }
        if (!data->original) {
            variant.reason = "only reconstruction fits";
        } else if (width < width_limit) {
            variant.reason = "static reconstruction reduces the active width";
        } else {
            variant.reason = frame_original
                                 ? "static reconstruction fits the frame width budget"
                                 : "static reconstruction reduces estimated work at the same width";
        }
        if (favor_sharing)
            variant.reason += " (joint search skipped because the original plan can share work)";
        variant.plan.emplace(std::move(executable));
    }

    if (!data->original && !data->variants[false].plan && !data->variants[true].plan) {
        const std::string& det_reason = data->variants[false].reason;
        const std::string& rec_reason = data->variants[true].reason;
        const std::string detail = (det_reason == rec_reason || !has_syndrome_outputs)
                                       ? rec_reason
                                       : "syndromes: " + det_reason + "; records: " + rec_reason;
        const std::string frame_detail =
            runtime_frame == false
                ? std::string()
                : "runtime frame fallback: " + data->runtime_frame_fallback_reason + "; ";
        throw std::overflow_error(data->original_overflow_reason + " (" + frame_detail +
                                  "reconstruction fallback: " + detail + ")");
    }

    // A tighter frame bound can cut the scheduling budget or exclude a
    // narrower reconstruction. Retry only if neither output uses one.
    if (frame_width_lower_bound < kMinOrdinaryWidthForRuntimeFrame || data->variants[false].plan ||
        data->variants[true].plan) {
        return Program(std::move(data));
    }
    try {
        // Recreate source order without retaining a second HIR throughout
        // reconstruction or replaying caller-owned passes.
        auto hir = original_hir_unoptimized ? original_hir : trace(source);
        hir.postselection = original_hir.postselection;
        PeepholeFusionPass fusion;
        fusion.run(hir);
        if (!fusion.fusions() && !fusion.cancellations()) {
            return Program(std::move(data));
        }
        const auto fused = sampling::plan_sampling(hir, {.runtime_frame = true});
        if (fused.peak_active_width < frame_width_lower_bound &&
            (frame_original || beats_ordinary(fused))) {
            auto improved = std::make_shared<Data>(sampling::ExecutablePlan(fused));
            if (!fused.frame_width) {
                improved->runtime_frame_fallback_reason = kReducedWithoutFrame;
            }
            if (reconstruction != false) {
                for (bool keep_records : {false, true}) {
                    improved->variants[keep_records].reason =
                        data->variants[keep_records].reason + " (before the frame planning retry)";
                }
            }
            data = std::move(improved);
        }
    } catch (const std::overflow_error&) {
        // The original order still fits.
    } catch (const std::bad_alloc&) {
        // Keep the original plan if the optional search runs out of memory.
    }
    return Program(std::move(data));
}

bool Program::has_original() const noexcept {
    return data_->original.has_value();
}

bool Program::has_sampling_plan(bool keep_records) const noexcept {
    return data_->variants[keep_records].plan.has_value() || data_->original.has_value();
}

const sampling::ExecutablePlan& Program::original() const {
    if (!data_->original) {
        throw std::overflow_error(
            "original plan is unavailable: " + data_->original_overflow_reason +
            "; exact queries, replay, and fixed-fault sampling require the original plan");
    }
    return *data_->original;
}

const sampling::ExecutablePlan& Program::sampling_plan(bool keep_records) const {
    if (const auto& candidate = data_->variants[keep_records].plan) {
        return *candidate;
    }
    if (data_->original) {
        return *data_->original;
    }
    const char* variant_name =
        keep_records ? "full-record sampling plan" : "detector/observable sampling plan";
    const char* alternative = keep_records ? "keep_records=False or keep_records='syndromes'"
                                           : "keep_records=True or keep_records='measurements'";
    throw std::overflow_error(std::string(variant_name) +
                              " is unavailable: " + data_->original_overflow_reason +
                              " (reconstruction fallback: " + data_->variants[keep_records].reason +
                              "); use " + alternative);
}

bool Program::uses_reconstruction(bool keep_records) const noexcept {
    return data_->variants[keep_records].plan.has_value();
}

const std::string& Program::reconstruction_fallback_reason(bool keep_records) const {
    static const std::string empty;
    const auto& variant = data_->variants[keep_records];
    return variant.plan ? empty : variant.reason;
}

const std::string& Program::sampling_selection_reason(bool keep_records) const {
    return data_->variants[keep_records].reason;
}

const std::string& Program::runtime_frame_fallback_reason() const noexcept {
    return data_->runtime_frame_fallback_reason;
}

uint32_t Program::num_qubits() const noexcept {
    return data_->num_qubits;
}

uint32_t Program::num_visible_records() const noexcept {
    return data_->num_visible_records;
}

uint32_t Program::num_hidden_records() const noexcept {
    return data_->num_hidden_records;
}

uint32_t Program::num_detectors() const noexcept {
    return data_->num_detectors;
}

uint32_t Program::num_observables() const noexcept {
    return data_->num_observables;
}

uint32_t Program::num_exp_vals() const noexcept {
    return data_->num_exp_vals;
}

bool Program::has_postselection() const noexcept {
    return data_->has_postselection;
}

const SamplingPreparation& Program::sampling_preparation(sampling::SamplingOutputs outputs,
                                                         SamplingPreparationOptions options) const {
    const auto& plan = options.fixed_faults ? original() : sampling_plan(outputs.measurements());
    const bool separate_fixed_slot =
        options.fixed_faults && uses_reconstruction(outputs.measurements());
    const bool early = options.early_postselection && plan.has_postselection();
    const bool survivor_counts =
        !outputs.rows() ||
        (outputs.records == sampling::RecordOutputs::Measurements && options.survivor_counts);
    return data_->preparations[static_cast<size_t>(outputs.records)]
        .by_fixed_faults[separate_fixed_slot]
        .by_survivor_counts[survivor_counts]
        .by_early_postselection[early]
        .get(plan, outputs, early, survivor_counts);
}

}  // namespace clifft
