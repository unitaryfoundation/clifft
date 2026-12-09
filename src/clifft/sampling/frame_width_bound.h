// Cross-shot upper bound on the dense coefficient width of a runtime frame.
#pragma once

#include "clifft/sampling/plan.h"
#include "clifft/util/mask_view.h"

#include <algorithm>

namespace clifft::sampling {

// In an X-only frame prefix, coefficient directions come from the entry state
// and X rotations. Conditional X quarter turns commute with those directions.
// X measurements fix products up to a sign, so directions are counted modulo
// the measured products. Their combined support bounds their rank on every shot.
class FrameWidthBound {
  public:
    template <FrameAction T>
    uint32_t after(const T& action, uint32_t before, uint32_t extent, bool entering) {
        if (entering) {
            support_.assign(action.pauli.x.size(), 0);
            for (uint32_t q = 0; q < before; ++q) {
                MutableMaskView{support_}.bit_set(q, true);
            }
            x_only_ = true;
        }
        if constexpr (!std::is_same_v<T, WriteFrameExpectationValue>) {
            x_only_ = x_only_ && MaskView{action.pauli.z}.is_zero();
        }
        if (x_only_) {
            support_.resize(action.pauli.x.size());
        }
        MutableMaskView support{support_};
        if constexpr (std::is_same_v<T, RotateFramePauli>) {
            const uint32_t width = std::min({before + 1, extent, kDenseActiveWidthLimit - 1});
            if (!x_only_) {
                return width;
            }
            support.or_with(MaskView{action.pauli.x});
            return std::min(width, static_cast<uint32_t>(support.popcount()));
        } else if constexpr (std::is_same_v<T, ReleaseFrameCoordinate>) {
            const uint32_t width = std::min(before, action.width - 1);
            if (!x_only_) {
                return width;
            }
            // Substitute the released product's other factors for its pivot,
            // then move the last coordinate into the vacated position.
            if (support.bit_get(action.pivot)) {
                support.or_with(MaskView{action.pauli.x});
            }
            support.bit_set(action.pivot, false);
            support.bit_swap(action.pivot, action.width - 1);
            return std::min(width, static_cast<uint32_t>(support.popcount()));
        } else {
            return before;
        }
    }

  private:
    std::vector<uint64_t> support_;
    bool x_only_ = true;
};

}  // namespace clifft::sampling
