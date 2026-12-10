#pragma once

#include "clifft/frontend/hir.h"

namespace clifft {

/// Abstract base class for HIR optimization passes.
class HirPass {
  public:
    virtual void run(HirModule& hir) = 0;
    // compile() and lower() can choose a plan that skips the supplied passes.
    // Only optimizations that preserve the sampling distribution can opt in.
    virtual bool preserves_sampling_distribution() const { return false; }
    virtual ~HirPass() = default;
};

}  // namespace clifft
