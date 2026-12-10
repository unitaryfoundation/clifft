#include "clifft/optimizer/hir_pass_manager.h"

#include "clifft/optimizer/active_width_schedule_pass.h"

#include <algorithm>
#include <stdexcept>

namespace clifft {

void HirPassManager::add_pass(std::unique_ptr<HirPass> pass) {
    owned_.push_back(std::move(pass));
    add_pass(*owned_.back());
}

void HirPassManager::add_pass(HirPass& pass) {
    // Appending a scheduler replaces an adjacent scheduler so callers adding an
    // explicit pass to the default pipeline do not run scheduling twice.
    if (!passes_.empty() && dynamic_cast<ActiveWidthSchedulePass*>(&pass) &&
        dynamic_cast<ActiveWidthSchedulePass*>(passes_.back())) {
        passes_.back() = &pass;
        return;
    }
    passes_.push_back(&pass);
}

void HirPassManager::run(HirModule& hir) {
    for (auto& pass : passes_) {
        pass->run(hir);
    }
}

void HirPassManager::require_optimizations() const {
    if (!std::ranges::all_of(passes_, &HirPass::preserves_sampling_distribution)) {
        throw std::invalid_argument(
            "hir_passes contains a pass that changes the sampling distribution. "
            "Run the pass directly on the traced HIR before calling lower().");
    }
}

}  // namespace clifft
