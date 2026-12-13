#pragma once

// Owns a circuit's compiled ExecutablePlan (when below the dense active-width
// limit) together with optional reconstructed sampling plans with or without
// measurement records, plus the sampling preparation derived from them on
// first use. Copies share both, including bounded idle shared-worker storage
// checked out exclusively by each call. State queries, exact probabilities,
// replay, and fixed-fault sampling require the original plan. On request the
// original plan carries a runtime Clifford frame, which keeps signed T regions
// at the active width of their fixed-sign core.

#include "clifft/optimizer/global_reconstruction.h"
#include "clifft/sampling/executable_plan.h"
#include "clifft/sampling/planner.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace clifft {

class HirPassManager;
class SamplingPreparation;

// Selects execution requirements independently of the retained output rows.
struct SamplingPreparationOptions {
    bool early_postselection = true;
    bool fixed_faults = false;
    bool survivor_counts = false;
};

// Plan a circuit that needs a frame in source order and with compiler-managed
// HIR passes. Keep a working order when the optimized dense state may be large.
[[nodiscard]] sampling::SamplingPlan plan_required_frame(const HirModule& hir);

class Program {
  public:
    // Wraps an ExecutablePlan built outside compile(), recording
    // runtime_frame_fallback_reason when original does not use a runtime frame.
    explicit Program(sampling::ExecutablePlan original,
                     std::string runtime_frame_fallback_reason = "runtime_frame is disabled");

    // Optionally try optimization passes on a copy of the supplied HIR. Use
    // the same planning options for both versions and prefer the optimized
    // version when the peak active widths tie.
    [[nodiscard]] static Program lower(const HirModule& hir,
                                       sampling::SamplingPlanOptions options = {},
                                       HirPassManager* hir_passes = nullptr);

    // original_hir is the trace of source, optionally rewritten by HIR passes
    // that keep the sampling distribution: reconstruction and the frame plan
    // both start from source again. When original_hir_unoptimized is true,
    // original_hir is an unmodified trace of source and the frame plan reuses
    // it without tracing source again.
    //
    // An unset reconstruction or runtime_frame selects automatically. With
    // runtime_frame true or unset, the circuit is also planned on a runtime
    // Clifford frame. HIR passes split the regions a frame reduces, so that
    // plan starts from an unoptimized trace of source. True prefers the frame
    // unless its dense state must grow wider than the ordinary plan. The
    // automatic choice requires an unavailable or sufficiently wider ordinary plan.
    // A circuit with a conditioned gate other than a Pauli has no ordinary
    // plan: it takes the frame plan under either setting, and runtime_frame
    // false throws std::invalid_argument.
    [[nodiscard]] static Program compile(const Circuit& source, const HirModule& original_hir,
                                         std::optional<bool> reconstruction = std::nullopt,
                                         const ReconstructionLimits& limits = {},
                                         std::optional<bool> runtime_frame = false,
                                         bool original_hir_unoptimized = false);

    [[nodiscard]] bool has_original() const noexcept;
    [[nodiscard]] bool has_sampling_plan(bool keep_records) const noexcept;
    [[nodiscard]] const sampling::ExecutablePlan& original() const;
    [[nodiscard]] const sampling::ExecutablePlan& sampling_plan(bool keep_records) const;
    [[nodiscard]] bool uses_reconstruction(bool keep_records) const noexcept;
    [[nodiscard]] const std::string& reconstruction_fallback_reason(bool keep_records) const;
    // Why the original plan carries no runtime Clifford frame; empty when it does.
    [[nodiscard]] const std::string& runtime_frame_fallback_reason() const noexcept;

    [[nodiscard]] uint32_t num_qubits() const noexcept;
    [[nodiscard]] uint32_t num_visible_records() const noexcept;
    [[nodiscard]] uint32_t num_hidden_records() const noexcept;
    [[nodiscard]] uint32_t num_detectors() const noexcept;
    [[nodiscard]] uint32_t num_observables() const noexcept;
    [[nodiscard]] uint32_t num_exp_vals() const noexcept;
    [[nodiscard]] bool has_postselection() const noexcept;

    // Output-specific preparation, shared by later calls and Program copies.
    // Fixed-fault sampling uses the original plan to preserve fault identities.
    // Survivor summaries retain observables even without their per-shot rows.
    // Bit packing affects collection only and shares the same preparation.
    [[nodiscard]] const SamplingPreparation& sampling_preparation(
        sampling::SamplingOutputs outputs, SamplingPreparationOptions options = {}) const;

  private:
    struct Data;
    explicit Program(std::shared_ptr<const Data> data);

    std::shared_ptr<const Data> data_;
};

}  // namespace clifft
