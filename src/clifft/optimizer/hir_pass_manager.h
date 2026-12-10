#pragma once

#include "clifft/optimizer/hir_pass.h"

#include <memory>
#include <vector>

namespace clifft {

/// Runs a sequence of optimization passes over an HirModule.
///
/// Passes execute in the order they were added. Each pass receives
/// the HirModule mutated by all prior passes.
class HirPassManager {
  public:
    HirPassManager() = default;
    HirPassManager(HirPassManager&&) = default;
    HirPassManager& operator=(HirPassManager&&) = default;
    HirPassManager(const HirPassManager&) = delete;
    HirPassManager& operator=(const HirPassManager&) = delete;

    void add_pass(std::unique_ptr<HirPass> pass);
    // The caller keeps a borrowed pass alive for the lifetime of the manager.
    void add_pass(HirPass& pass);
    [[nodiscard]] bool empty() const { return passes_.empty(); }
    void run(HirModule& hir);

    // Alternative plans may skip these passes, so they must all preserve
    // the circuit's sampling distribution.
    void require_optimizations() const;

  private:
    std::vector<std::unique_ptr<HirPass>> owned_;
    std::vector<HirPass*> passes_;
};

}  // namespace clifft
