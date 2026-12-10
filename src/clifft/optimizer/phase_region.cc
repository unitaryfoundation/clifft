#include "clifft/optimizer/phase_region.h"

#include "clifft/optimizer/pauli_axis.h"

#include <algorithm>
#include <limits>

namespace clifft::phase_detail {
using optimizer_detail::body_bit;
using optimizer_detail::CliffordAbsorption;
using optimizer_detail::pivot_of;

template <size_t N>
BitMask<N> PhaseRegion<N>::coordinates(PauliString& body) const {
    Mask result;
    for (const auto& [pivot, row] : rows) {
        if (body_bit(body, pivot)) {
            body.mut_x().xor_with(row.axis.x());
            body.mut_z().xor_with(row.axis.z());
            result ^= row.coordinates;
        }
    }
    return result;
}

template <size_t N>
bool PhaseRegion<N>::add_rotation(const PauliString& axis, bool dagger, uint32_t num_qubits,
                                  const KnownStabilizers& fixed,
                                  const KnownStabilizers* postselected, uint32_t variable_limit,
                                  Work& work) {
    const size_t words = (num_qubits + 63) / 64;
    work.charge((num_qubits + 3 * axes.size() + 1) * words);
    auto reduced = fixed.reduce_body(axis);
    const bool entry_stabilizer = reduced.x().is_zero() && reduced.z().is_zero();
    if ((postselected && !postselected->commutes(axis.view())) ||
        std::ranges::any_of(axes, [&](const auto& g) { return !axis.view().commutes(g.view()); }) ||
        (!entry_stabilizer && !required.commutes(axis.view()))) {
        return false;
    }
    auto mask = coordinates(reduced);
    const bool new_axis = !reduced.x().is_zero() || !reduced.z().is_zero();
    if (new_axis && axes.size() == variable_limit) {
        capped = true;
        return false;
    }
    if constexpr (N > 64) {
        // A full table can still update or cancel an existing parity.
        // Stop before changing the basis so this prefix can be synthesized.
        const auto& terms = polynomial.terms();
        if (terms.size() == work.max_terms && (new_axis || !terms.contains(mask))) {
            work.term_limit_reached = true;
            return false;
        }
    }
    if (new_axis) {
        Mask next;
        next.bit_set(axes.size(), true);
        const auto pivot = pivot_of(reduced);
        rows.emplace(pivot, Row{std::move(reduced), mask ^ next});
        mask = next;
        auto generator = axis;
        generator.set_sign(false);
        axes.push_back(std::move(generator));
    }
    auto residual = axis_product(axes, mask, num_qubits);
    auto unsigned_axis = axis;
    unsigned_axis.set_sign(false);
    residual.right_multiply(unsigned_axis.view());
    const auto negative = available.eigenvalue(residual);
    if (!negative) {
        return false;
    }
    if (!residual.x().is_zero() || !residual.z().is_zero()) {
        residual.set_sign(residual.sign() ^ *negative);
        required.insert(std::move(residual));
    }
    int coefficient = dagger != axis.sign() ? -1 : 1;
    if (*negative) {
        coefficient = -coefficient;
    }
    polynomial.add(mask, coefficient, work);
    return true;
}

template <size_t N>
bool PhaseRegion<N>::extend(const HirModule& hir, const KnownStabilizers& fixed,
                            const CliffordAbsorption& frame, const KnownStabilizers* postselected,
                            uint32_t variable_limit, Work& work) {
    const size_t words = (hir.num_qubits + 63) / 64;
    const auto& op = hir.ops[end];
    const auto type = op.op_type();
    if (type == OpType::T_GATE) {
        if (!add_rotation(frame.read(hir.mask_view(op), hir.num_qubits), op.is_dagger(),
                          hir.num_qubits, fixed, postselected, variable_limit, work)) {
            return false;
        }
        rotations.push_back(end);
    } else if (type == OpType::NOISE) {
        const auto& channels = hir.noise_sites[static_cast<uint32_t>(op.noise_site_idx())].channels;
        for (const auto& channel : channels) {
            work.charge((hir.num_qubits + axes.size() + 1) * words);
            auto axis = frame.read(hir.noise_channel_masks.at(channel.mask), hir.num_qubits);
            if (channel.prob > 0 && (!required.commutes(axis.view()) ||
                                     std::ranges::any_of(axes, [&](const PauliString& g) {
                                         return !axis.view().commutes(g.view());
                                     }))) {
                return false;
            }
            if (channel.prob > 0) {
                available.intersect(axis.view());
            }
        }
    } else if (type == OpType::MEASURE || type == OpType::CONDITIONAL_PAULI ||
               type == OpType::CONDITIONAL_CLIFFORD || type == OpType::CONDITIONAL_ROTATION ||
               type == OpType::EXP_VAL) {
        work.charge((hir.num_qubits + 2 * axes.size() + 1) * words);
        const auto axis = frame.read(hir.mask_view(op), hir.num_qubits);
        if (!required.commutes(axis.view())) {
            return false;
        }
        Mask flip;
        for (size_t j = 0; j < axes.size(); ++j) {
            if (!axis.view().commutes(axes[j].view())) {
                flip.bit_set(static_cast<uint32_t>(j), true);
            }
        }
        const auto difference = polynomial.derivative(flip, work);
        if (!difference) {
            return false;
        }
        auto pulled = axis;
        work.charge((difference->parity.popcount() + 1) * words);
        const auto correction = axis_product(axes, difference->parity, hir.num_qubits);
        pulled.right_multiply(correction.view());
        // U^dag M U carries the negative phase difference.
        pulled.add_phase(static_cast<uint8_t>((-int(difference->constant) / 2) & 3));
        assert(pulled.is_hermitian());
        observers.push_back({end, std::move(pulled)});
        available.intersect(axis.view());
    } else if (type != OpType::DETECTOR && type != OpType::OBSERVABLE &&
               type != OpType::READOUT_NOISE && type != OpType::RECORD_PARITY &&
               type != OpType::RECORD_TABLE) {
        return false;
    }
    ++end;
    return true;
}

template struct PhaseRegion<64>;
template struct PhaseRegion<128>;
template struct PhaseRegion<kMaxParityAxes>;

namespace {
using Mask = BitMask<128>;

template <size_t N>
WideRewrite materialize(const PhaseReduction<N>& reduction, const std::vector<PauliString>& axes,
                        size_t end, uint32_t width, WideBudget& budget) {
    WideRewrite result{end, reduction.core_width, reduction.t_count, {}, {}, {}, false};
    for (const auto& [mask, c] : reduction.phases) {
        budget.charge((mask.popcount() + 1) * ((width + 63) / 64));
        result.phases.emplace_back(axis_product(axes, mask, width), c);
    }
    return result;
}

std::optional<WideRewrite> synthesize_aligned(const PhaseRegion<128>& region, const HirModule& hir,
                                              size_t end, const KnownStabilizers& fixed,
                                              const CliffordAbsorption& frame, WideBudget& budget) {
    const size_t words = (hir.num_qubits + 63) / 64;
    if (!hir.final_tableau) {
        return std::nullopt;
    }
    std::vector<PauliString> preferred;
    struct Change {
        Mask old_coordinates, new_coordinates;
    };
    std::map<uint32_t, Change> conversion;
    for (uint32_t q = 0; q < hir.num_qubits && preferred.size() < region.axes.size(); ++q) {
        budget.charge((hir.num_qubits + 4 * region.axes.size() + 1) * words);
        budget.charge(hir.num_qubits);
        auto axis = frame.read(hir.final_tableau->unsigned_z_preimage(q));
        axis.set_sign(false);
        if (!region.required.commutes(axis.view()) ||
            std::ranges::any_of(region.axes,
                                [&](const auto& g) { return !axis.view().commutes(g.view()); }) ||
            std::ranges::any_of(preferred,
                                [&](const auto& g) { return !axis.view().commutes(g.view()); }))
            continue;
        auto reduced = fixed.reduce_body(axis);
        auto old = region.coordinates(reduced);
        if (!reduced.x().is_zero() || !reduced.z().is_zero() || old.is_zero())
            continue;
        Mask next;
        next.bit_set(preferred.size(), true);
        for (const auto& [pivot, row] : conversion) {
            if (old.bit_get(pivot)) {
                old ^= row.old_coordinates;
                next ^= row.new_coordinates;
            }
        }
        if (!old.is_zero()) {
            conversion.emplace(old.lowest_bit(), Change{old, next});
            preferred.push_back(std::move(axis));
        }
    }
    if (preferred.size() != region.axes.size()) {
        return std::nullopt;
    }
    PhasePolynomial<128> aligned;
    for (const auto& [mask, coefficient] : region.polynomial.terms()) {
        budget.charge((hir.num_qubits + 3 * region.axes.size() + 1) * words);
        auto remaining = mask;
        Mask converted;
        for (const auto& [pivot, row] : conversion) {
            if (remaining.bit_get(pivot)) {
                remaining ^= row.old_coordinates;
                converted ^= row.new_coordinates;
            }
        }
        assert(remaining.is_zero());
        auto residual = axis_product(region.axes, mask, hir.num_qubits);
        residual.right_multiply(axis_product(preferred, converted, hir.num_qubits).view());
        const auto negative = region.available.eigenvalue(residual);
        if (!negative) {
            return std::nullopt;
        }
        const int signed_coefficient = *negative ? -coefficient : coefficient;
        aligned.add(converted, signed_coefficient, budget);
    }
    auto reduction = aligned.synthesize(preferred.size(), budget);
    return materialize(reduction, preferred, end, hir.num_qubits, budget);
}

}  // namespace

std::optional<WideRewrite> try_wide_region(const HirModule& hir, size_t start,
                                           const KnownStabilizers& fixed,
                                           const optimizer_detail::CliffordAbsorption& frame,
                                           uint32_t variable_limit, WideBudget& budget,
                                           const KnownStabilizers* postselected,
                                           std::optional<size_t> final_observer_end) {
    std::optional<WideRewrite> best;
    size_t best_rotation_count = 0;
    PhaseRegion<128> region(start, fixed);
    auto& rotations = region.rotations;
    auto& observers = region.observers;
    try {
        auto consider = [&](WideRewrite candidate) {
            // Count the untouched rotations after the incumbent over the same input range.
            size_t t_count = rotations.size();
            size_t core_width = region.axes.size();
            if (best) {
                t_count -= best_rotation_count - best->t_count;
                core_width = best->core_width;
            }
            if (candidate.t_count < t_count ||
                (candidate.t_count == t_count && candidate.core_width < core_width)) {
                best_rotation_count = rotations.size();
                best = std::move(candidate);
            }
        };
        auto synthesize_prefix = [&](bool final_observer) {
            const size_t end = rotations.back() + 1;
            const auto width = region.axes.size();
            PhaseReduction<128> reduction;
            if (final_observer) {
                // A reduction lets us drop every phase after the pulled observers.
                if (region.polynomial.odd_terms() < rotations.size())
                    return true;
                if (auto linear = region.polynomial.linear_reduction(width, budget))
                    return linear->t_count < rotations.size();
                const auto core = region.polynomial.core_axes(width, budget);
                if (core.size() < width)
                    return true;
                if (rotations.size() == core.size())
                    return false;
                reduction = region.polynomial.synthesize(width, core, budget);
                if (reduction.t_count < rotations.size())
                    return true;
            } else {
                reduction = region.polynomial.synthesize(width, budget);
                consider(materialize(reduction, region.axes, end, hir.num_qubits, budget));
            }
            // Core rank is a lower bound on T count in every equivalent basis.
            if (reduction.t_count == reduction.core_width)
                return false;
            if (auto aligned = synthesize_aligned(region, hir, end, fixed, frame, budget)) {
                if (final_observer)
                    return aligned->t_count < rotations.size() || aligned->core_width < width;
                consider(std::move(*aligned));
            }
            return false;
        };
        size_t first_search_rotations = 0;
        while (region.end < hir.ops.size()) {
            const auto type = hir.ops[region.end].op_type();
            // Search the first wide prefix and the complete region. Intervening observers
            // can use a linear polynomial directly without another basis search.
            const bool intermediate = !final_observer_end || region.end + 1 < *final_observer_end;
            if (intermediate && type != OpType::T_GATE && region.axes.size() > 64 &&
                first_search_rotations == 0) {
                first_search_rotations = rotations.size();
                synthesize_prefix(false);
            }
            if ((type == OpType::MEASURE || type == OpType::CONDITIONAL_PAULI ||
                 type == OpType::CONDITIONAL_CLIFFORD || type == OpType::CONDITIONAL_ROTATION ||
                 type == OpType::EXP_VAL) &&
                intermediate && first_search_rotations &&
                rotations.size() > first_search_rotations &&
                (observers.empty() || observers.back().index < rotations.back())) {
                if (auto linear = region.polynomial.linear_reduction(region.axes.size(), budget)) {
                    consider(materialize(*linear, region.axes, rotations.back() + 1, hir.num_qubits,
                                         budget));
                }
            }
            if (!region.extend(hir, fixed, frame, postselected, variable_limit, budget))
                break;
        }
        if (region.axes.size() > 64) {
            const bool at_final_observer =
                final_observer_end && region.end >= *final_observer_end && !observers.empty();
            bool elide = at_final_observer && best && best_rotation_count == rotations.size();
            if (rotations.size() != first_search_rotations && !elide)
                elide = synthesize_prefix(at_final_observer);
            if (elide) {
                return WideRewrite{region.end,           0,   0, {}, std::move(rotations),
                                   std::move(observers), true};
            }
        }
    } catch (const SearchLimit&) {
        // A completed prefix is still usable when an extension exhausts the budget.
    }
    if (best) {
        // Both lists grow in source order. Keep only the entries covered by this rewrite.
        rotations.resize(best_rotation_count);
        while (!observers.empty() && observers.back().index >= best->end) {
            observers.pop_back();
        }
        best->rotations = std::move(rotations);
        best->observers = std::move(observers);
    }
    return best;
}

namespace {

// reduce_rotations with parity masks of N bits.
template <size_t N>
std::variant<WideRewrite, ReductionLimit> reduce_rotations_as(
    uint32_t num_qubits, std::span<const AxisRotation> rotations, const KnownStabilizers& fixed,
    uint32_t max_axes, WideBudget& budget) {
    assert(max_axes <= N);
    PhaseRegion<N> region(0, fixed);
    WideBudget reading{.max_updates = std::numeric_limits<size_t>::max(),
                       .max_terms = budget.max_terms};
    try {
        for (const AxisRotation& rotation : rotations) {
            if (!region.add_rotation(rotation.axis, rotation.dagger, num_qubits, fixed, nullptr,
                                     max_axes, reading)) {
                break;
            }
            ++region.end;
        }
        if (region.capped) {
            return ReductionLimit::Axes;
        }
        if (reading.term_limit_reached) {
            return ReductionLimit::Terms;
        }
        const auto reduction =
            region.polynomial.synthesize(static_cast<uint32_t>(region.axes.size()), budget);
        return materialize(reduction, region.axes, region.end, num_qubits, budget);
    } catch (const SearchLimit&) {
        return budget.term_limit_reached || reading.term_limit_reached ? ReductionLimit::Terms
                                                                       : ReductionLimit::Search;
    }
}

}  // namespace

std::variant<WideRewrite, ReductionLimit> reduce_rotations(uint32_t num_qubits,
                                                           std::span<const AxisRotation> rotations,
                                                           const KnownStabilizers& fixed,
                                                           uint32_t max_axes, WideBudget& budget) {
    // Most regions fit two-word masks, which keep the scratch tables small.
    // A region that outgrows them is read again with the widest masks.
    constexpr uint32_t kNarrowAxes = 128;
    auto reduced = reduce_rotations_as<kNarrowAxes>(num_qubits, rotations, fixed,
                                                    std::min(max_axes, kNarrowAxes), budget);
    const ReductionLimit* limit = std::get_if<ReductionLimit>(&reduced);
    if (limit != nullptr && *limit == ReductionLimit::Axes && max_axes > kNarrowAxes) {
        reduced =
            reduce_rotations_as<kMaxParityAxes>(num_qubits, rotations, fixed, max_axes, budget);
    }
    return reduced;
}
}  // namespace clifft::phase_detail
