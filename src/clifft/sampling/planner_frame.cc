#include "clifft/sampling/planner_frame.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace clifft::sampling::internal {

namespace {

PlannerPauli single_x(uint32_t num_qubits, uint32_t q) {
    PlannerPauli result(num_qubits);
    result.set_pauli(q, true, false);
    return result;
}

PlannerPauli single_z(uint32_t num_qubits, uint32_t q) {
    PlannerPauli result(num_qubits);
    result.set_pauli(q, false, true);
    return result;
}

PlannerPauli positive_body_xor(const PlannerPauli& left, const PlannerPauli& right) {
    // Callers only combine canonical generator rows whose nonidentity supports
    // are disjoint. Overlapping supports could contribute a phase that this
    // body-only helper intentionally does not compute.
    PlannerPauli result(left);
    result.mut_x().xor_with(right.x());
    result.mut_z().xor_with(right.z());
    result.set_sign(false);
    return result;
}

bool anticommutes(const PlannerPauli& left, const PlannerPauli& right) {
    return !left.view().commutes(right.view());
}

bool has_x_below(const PlannerPauli& pauli, uint32_t end) {
    const uint32_t complete_words = end / 64;
    for (uint32_t w = 0; w < complete_words; ++w) {
        if (pauli.x().words[w] != 0) {
            return true;
        }
    }
    const uint32_t tail = end % 64;
    return tail != 0 && (pauli.x().words[complete_words] & ((uint64_t{1} << tail) - 1)) != 0;
}

template <typename Callback>
void for_each_set_bit(MaskView mask, uint32_t end, Callback&& callback) {
    for (uint32_t w = 0; w < mask.num_words() && 64 * w < end; ++w) {
        uint64_t pending = mask.words[w];
        if (64 * (w + 1) > end && end % 64 != 0) {
            pending &= (uint64_t{1} << (end % 64)) - 1;
        }
        while (pending != 0) {
            callback(64 * w + std::countr_zero(pending));
            pending &= pending - 1;
        }
    }
}

uint8_t mask_y_phase(MaskView x, MaskView z, uint32_t num_qubits) {
    assert(x.num_words() == z.num_words());
    const uint32_t num_words = (num_qubits + 63) / 64;
    assert(x.num_words() == num_words);
    const uint64_t last_mask =
        num_qubits % 64 == 0 ? ~uint64_t{0} : (uint64_t{1} << (num_qubits % 64)) - 1;
    uint32_t count = 0;
    for (uint32_t w = 0; w < num_words; ++w) {
        uint64_t overlap = x.words[w] & z.words[w];
        if (w + 1 == num_words) {
            overlap &= last_mask;
        }
        count += std::popcount(overlap);
    }
    return static_cast<uint8_t>(count & 3U);
}

}  // namespace

CoordinateFrame::CoordinateFrame(uint32_t num_qubits)
    : num_qubits_(num_qubits),
      num_words_((num_qubits + 63) / 64),
      current_to_initial_(num_qubits),
      ix_to_cx_(static_cast<size_t>(num_qubits) * num_words_, 0),
      ix_to_cz_(ix_to_cx_.size(), 0),
      iz_to_cx_(ix_to_cx_.size(), 0),
      iz_to_cz_(ix_to_cx_.size(), 0),
      round_trip_z_(num_words_, 0) {
    for (uint32_t p = 0; p < num_qubits_; ++p) {
        const size_t entry = static_cast<size_t>(p) * num_words_ + p / 64;
        const uint64_t bit = uint64_t{1} << (p % 64);
        ix_to_cx_[entry] = bit;
        iz_to_cz_[entry] = bit;
    }
}

PlannerPauli CoordinateFrame::to_current(const PlannerPauli& initial) {
    assert(initial.num_qubits() == num_qubits_);
    return to_current(initial.x(), initial.z(), initial.sign());
}

PlannerPauli CoordinateFrame::to_current(MaskView initial_x, MaskView initial_z, bool negative) {
    assert(initial_x.num_words() == num_words_ && initial_z.num_words() == num_words_);
    PlannerPauli current(num_qubits_);
    MutableMaskView cx = current.mut_x();
    MutableMaskView cz = current.mut_z();
    for_each_set_bit(initial_x, num_qubits_, [&](uint32_t p) {
        const size_t offset = static_cast<size_t>(p) * num_words_;
        cx.xor_with(MaskView{std::span<const uint64_t>(ix_to_cx_).subspan(offset, num_words_)});
        cz.xor_with(MaskView{std::span<const uint64_t>(ix_to_cz_).subspan(offset, num_words_)});
    });
    for_each_set_bit(initial_z, num_qubits_, [&](uint32_t p) {
        const size_t offset = static_cast<size_t>(p) * num_words_;
        cx.xor_with(MaskView{std::span<const uint64_t>(iz_to_cx_).subspan(offset, num_words_)});
        cz.xor_with(MaskView{std::span<const uint64_t>(iz_to_cz_).subspan(offset, num_words_)});
    });
    current.set_sign(false);

    // Generator signs affect the sign, not the symplectic coordinates. Forward
    // evaluation recovers the phase difference against the input Hermitian Pauli
    // without allocating a round-trip PauliString.
    uint8_t round_trip_phase = current.phase();
    bool touched = false;
    auto accumulate_generator = [&](PauliStringView generator) {
        touched = true;
        bool crossing = false;
        for (uint32_t w = 0; w < num_words_; ++w) {
            crossing ^= (std::popcount(round_trip_z_[w] & generator.x().words[w]) & 1U) != 0;
            round_trip_z_[w] ^= generator.z().words[w];
        }
        round_trip_phase = (round_trip_phase + generator.phase() + (crossing ? 2U : 0U)) & 3U;
    };
    for_each_set_bit(current.x(), num_qubits_,
                     [&](uint32_t q) { accumulate_generator(current_to_initial_.x_output(q)); });
    for_each_set_bit(current.z(), num_qubits_,
                     [&](uint32_t q) { accumulate_generator(current_to_initial_.z_output(q)); });
    if (touched) {
        std::ranges::fill(round_trip_z_, uint64_t{0});
    }

    const uint8_t initial_phase =
        (mask_y_phase(initial_x, initial_z, num_qubits_) + (negative ? 2U : 0U)) & 3U;
    const uint8_t delta = (round_trip_phase - initial_phase) & 3U;
    assert(delta == 0 || delta == 2);
    if (delta == 2) {
        current.negate();
    }
    return current;
}

PlannerPauli CoordinateFrame::to_initial(const PlannerPauli& current) const {
    return current_to_initial_.apply(current.view());
}

void CoordinateFrame::rebuild_transpose() {
    std::ranges::fill(ix_to_cx_, uint64_t{0});
    std::ranges::fill(ix_to_cz_, uint64_t{0});
    std::ranges::fill(iz_to_cx_, uint64_t{0});
    std::ranges::fill(iz_to_cz_, uint64_t{0});
    for (uint32_t q = 0; q < num_qubits_; ++q) {
        const PauliStringView x_gen = current_to_initial_.x_output(q);
        const PauliStringView z_gen = current_to_initial_.z_output(q);
        xor_x_generator_delta(q, x_gen.x(), x_gen.z());
        xor_z_generator_delta(q, z_gen.x(), z_gen.z());
    }
}

void CoordinateFrame::xor_x_generator_delta(uint32_t q, MaskView dx, MaskView dz) {
    const uint32_t w = q / 64;
    const uint64_t bit = uint64_t{1} << (q % 64);
    for_each_set_bit(dx, num_qubits_, [&](uint32_t p) {
        iz_to_cz_[static_cast<size_t>(p) * num_words_ + w] ^= bit;
    });
    for_each_set_bit(dz, num_qubits_, [&](uint32_t p) {
        ix_to_cz_[static_cast<size_t>(p) * num_words_ + w] ^= bit;
    });
}

void CoordinateFrame::xor_z_generator_delta(uint32_t q, MaskView dx, MaskView dz) {
    const uint32_t w = q / 64;
    const uint64_t bit = uint64_t{1} << (q % 64);
    for_each_set_bit(dx, num_qubits_, [&](uint32_t p) {
        iz_to_cx_[static_cast<size_t>(p) * num_words_ + w] ^= bit;
    });
    for_each_set_bit(dz, num_qubits_, [&](uint32_t p) {
        ix_to_cx_[static_cast<size_t>(p) * num_words_ + w] ^= bit;
    });
}

void CoordinateFrame::set_x_generator(uint32_t q, PauliStringView next) {
    const PauliStringView prev = current_to_initial_.x_output(q);
    xor_x_generator_delta(q, prev.x(), prev.z());
    xor_x_generator_delta(q, next.x(), next.z());
    current_to_initial_.set_x_output(q, next);
}

void CoordinateFrame::set_z_generator(uint32_t q, PauliStringView next) {
    const PauliStringView prev = current_to_initial_.z_output(q);
    xor_z_generator_delta(q, prev.x(), prev.z());
    xor_z_generator_delta(q, next.x(), next.z());
    current_to_initial_.set_z_output(q, next);
}

void CoordinateFrame::multiply_x_generator(uint32_t q, PauliStringView rhs) {
    xor_x_generator_delta(q, rhs.x(), rhs.z());
    current_to_initial_.right_multiply_x_output(q, rhs);
}

void CoordinateFrame::multiply_z_generator(uint32_t q, PauliStringView rhs) {
    xor_z_generator_delta(q, rhs.x(), rhs.z());
    current_to_initial_.right_multiply_z_output(q, rhs);
}

void CoordinateFrame::change_basis(const PlannerTableau& new_basis_in_old_coordinates) {
    PlannerTableau previous(std::move(current_to_initial_));
    assert(new_basis_in_old_coordinates.num_qubits() == previous.num_qubits());
    current_to_initial_ = PlannerTableau(new_basis_in_old_coordinates.num_qubits());
    for (uint32_t q = 0; q < new_basis_in_old_coordinates.num_qubits(); ++q) {
        const PlannerPauli x = previous.apply(new_basis_in_old_coordinates.x_output(q));
        const PlannerPauli z = previous.apply(new_basis_in_old_coordinates.z_output(q));
        current_to_initial_.set_x_output(q, x.view());
        current_to_initial_.set_z_output(q, z.view());
    }
    rebuild_transpose();
    assert(current_to_initial_.satisfies_invariants());
}

// These transformations preserve the symplectic relations by construction.
// A full invariant scan is cubic in Debug builds, so exhaustive equivalence
// tests validate them instead of rescanning the tableau after every event.
void CoordinateFrame::promote_dormant(const PlannerPauli& promoted, uint32_t active_width,
                                      uint32_t dormant_pivot) {
    const uint32_t n = current_to_initial_.num_qubits();
    assert(promoted.num_qubits() == n && active_width < n && dormant_pivot >= active_width &&
           dormant_pivot < n);

    PlannerPauli mapped_promoted = to_initial(promoted);
    PlannerPauli pivot_stabilizer(current_to_initial_.z_output(dormant_pivot));

    // The new promoted pair replaces the selected dormant pair. Every other
    // generator that anticommutes with the promoted Pauli acquires the old
    // pivot stabilizer, preserving the same symplectic basis as the generic
    // frame composition without materializing its identity rows.
    for_each_set_bit(promoted.z(), n, [&](uint32_t q) {
        if (q != dormant_pivot) {
            multiply_x_generator(q, pivot_stabilizer.view());
        }
    });
    for_each_set_bit(promoted.x(), n, [&](uint32_t q) {
        if (q != dormant_pivot) {
            multiply_z_generator(q, pivot_stabilizer.view());
        }
    });

    if (dormant_pivot != active_width) {
        set_x_generator(dormant_pivot, current_to_initial_.x_output(active_width));
        set_z_generator(dormant_pivot, current_to_initial_.z_output(active_width));
    }
    set_x_generator(active_width, mapped_promoted.view());
    set_z_generator(active_width, pivot_stabilizer.view());
}

void CoordinateFrame::measure_dormant(const PlannerPauli& measured, uint32_t dormant_pivot) {
    const uint32_t n = current_to_initial_.num_qubits();
    assert(measured.num_qubits() == n && dormant_pivot < n);

    PlannerPauli mapped_measured = to_initial(measured);
    // Avoid an allocation per measurement: updates skip the pivot Z row, which
    // is copied into X before the final write overwrites that source row.
    const PauliStringView pivot_stabilizer = current_to_initial_.z_output(dormant_pivot);

    for_each_set_bit(measured.z(), n, [&](uint32_t q) {
        if (q != dormant_pivot) {
            multiply_x_generator(q, pivot_stabilizer);
        }
    });
    for_each_set_bit(measured.x(), n, [&](uint32_t q) {
        if (q != dormant_pivot) {
            multiply_z_generator(q, pivot_stabilizer);
        }
    });
    set_x_generator(dormant_pivot, pivot_stabilizer);
    set_z_generator(dormant_pivot, mapped_measured.view());
}

void CoordinateFrame::measure_active(const PlannerPauli& measured, uint32_t active_width,
                                     uint32_t pivot) {
    localize_active(measured, active_width, pivot, true);
}

void CoordinateFrame::release_active(const PlannerPauli& measured, uint32_t active_width,
                                     uint32_t pivot) {
    localize_active(measured, active_width, pivot, false);
}

void CoordinateFrame::localize_active(const PlannerPauli& measured, uint32_t active_width,
                                      uint32_t pivot, bool keep_order) {
    assert(measured.num_qubits() == current_to_initial_.num_qubits() && active_width > 0 &&
           active_width <= current_to_initial_.num_qubits() && pivot < active_width);

    const bool diagonal = !has_x_below(measured, active_width);
    PlannerPauli mapped_measured = to_initial(measured);
    PlannerPauli pivot_conjugate(diagonal ? current_to_initial_.x_output(pivot)
                                          : current_to_initial_.z_output(pivot));

    if (!diagonal) {
        for_each_set_bit(measured.x(), active_width, [&](uint32_t q) {
            if (q != pivot) {
                multiply_z_generator(q, pivot_conjugate.view());
            }
        });
    }
    for_each_set_bit(measured.z(), active_width, [&](uint32_t q) {
        if (q != pivot) {
            multiply_x_generator(q, pivot_conjugate.view());
        }
    });

    if (keep_order) {
        for (uint32_t q = pivot; q + 1 < active_width; ++q) {
            set_x_generator(q, current_to_initial_.x_output(q + 1));
            set_z_generator(q, current_to_initial_.z_output(q + 1));
        }
    } else if (pivot + 1 != active_width) {
        set_x_generator(pivot, current_to_initial_.x_output(active_width - 1));
        set_z_generator(pivot, current_to_initial_.z_output(active_width - 1));
    }
    set_x_generator(active_width - 1, pivot_conjugate.view());
    set_z_generator(active_width - 1, mapped_measured.view());
}

namespace {

// Writes the symmetric difference of two block lists sorted by block: a merge
// that drops blocks whose words cancel. Two long parities read a few rounds
// apart share most of their blocks, so the result is usually far shorter than
// either input and is not reserved up front.
void xor_blocks(std::span<const PackedParity::Block> left,
                std::span<const PackedParity::Block> right,
                std::vector<PackedParity::Block>& merged) {
    merged.clear();
    size_t i = 0;
    size_t j = 0;
    while (i < left.size() || j < right.size()) {
        if (j == right.size() || (i < left.size() && left[i].block < right[j].block)) {
            merged.push_back(left[i++]);
        } else if (i == left.size() || right[j].block < left[i].block) {
            merged.push_back(right[j++]);
        } else {
            PackedParity::Block entry = left[i++];
            uint64_t any = 0;
            for (uint32_t lane = 0; lane < PackedParity::kBlockWords; ++lane) {
                entry.words[lane] ^= right[j].words[lane];
                any |= entry.words[lane];
            }
            ++j;
            if (any != 0) {
                merged.push_back(entry);
            }
        }
    }
}

}  // namespace

PackedParity::PackedParity(const AffineBool& expression) : constant_(expression.constant()) {
    assert(expression.is_canonical());
    pack(expression.terms(), blocks_);
}

void PackedParity::pack(std::span<const SymbolId> terms, std::vector<Block>& blocks) {
    for (size_t i = 0; i < terms.size();) {
        const uint32_t block = index(terms[i]) / (64 * kBlockWords);
        Block entry{block, {}};
        while (i < terms.size() && index(terms[i]) / (64 * kBlockWords) == block) {
            const uint32_t symbol = index(terms[i]);
            entry.words[(symbol / 64) & (kBlockWords - 1)] |= uint64_t{1} << (symbol % 64);
            ++i;
        }
        blocks.push_back(entry);
    }
}

size_t PackedParity::num_terms() const noexcept {
    size_t count = 0;
    for (const Block& entry : blocks_) {
        for (uint64_t word : entry.words) {
            count += static_cast<size_t>(std::popcount(word));
        }
    }
    return count;
}

AffineBool PackedParity::to_affine() const {
    std::vector<SymbolId> terms;
    terms.reserve(num_terms());
    for (const Block& entry : blocks_) {
        const size_t base_word = static_cast<size_t>(entry.block) * kBlockWords;
        for (uint32_t lane = 0; lane < kBlockWords; ++lane) {
            uint64_t word = entry.words[lane];
            while (word != 0) {
                const auto bit = static_cast<uint32_t>(std::countr_zero(word));
                terms.push_back(SymbolId{static_cast<uint32_t>((base_word + lane) * 64 + bit)});
                word &= word - 1;
            }
        }
    }
    return AffineBool::from_canonical_terms(constant_, std::move(terms));
}

PackedParity& PackedParity::operator^=(const PackedParity& other) {
    constant_ ^= other.constant_;
    if (other.blocks_.empty()) {
        return *this;
    }
    std::vector<Block> merged;
    xor_blocks(blocks_, other.blocks_, merged);
    blocks_ = std::move(merged);
    return *this;
}

void PackedParity::assign(const PackedParity& other) {
    constant_ = other.constant_;
    if (blocks_.capacity() < other.blocks_.size()) {
        blocks_.clear();
        blocks_.reserve(std::max(other.blocks_.size(), 2 * blocks_.capacity()));
    }
    blocks_.assign(other.blocks_.begin(), other.blocks_.end());
}

PackedParity operator^(const PackedParity& left, const PackedParity& right) {
    PackedParity result;
    result.constant_ = left.constant_ != right.constant_;
    xor_blocks(left.blocks_, right.blocks_, result.blocks_);
    return result;
}

PackedParity& PackedParity::operator^=(const AffineBool& other) {
    // A few terms, such as an operation's own noise sign or a branch symbol,
    // toggle in place instead of rebuilding a long block list.
    constexpr size_t kMaxInPlaceTerms = 8;
    if (other.terms().size() > kMaxInPlaceTerms) {
        return *this ^= PackedParity(other);
    }
    constant_ ^= other.constant();
    for (SymbolId term : other.terms()) {
        const uint32_t symbol = index(term);
        const uint32_t block = symbol / (64 * kBlockWords);
        const uint32_t lane = (symbol / 64) & (kBlockWords - 1);
        const uint64_t mask = uint64_t{1} << (symbol % 64);
        const auto it = std::ranges::lower_bound(blocks_, block, {}, &Block::block);
        if (it == blocks_.end() || it->block != block) {
            Block entry{block, {}};
            entry.words[lane] = mask;
            blocks_.insert(it, entry);
            continue;
        }
        it->words[lane] ^= mask;
        if ((it->words[0] | it->words[1] | it->words[2] | it->words[3]) == 0) {
            blocks_.erase(it);
        }
    }
    return *this;
}

SymbolicPauliFrame::SymbolicPauliFrame(uint32_t num_qubits, uint32_t num_symbols)
    : num_qubits_(num_qubits),
      num_symbols_(num_symbols),
      x_rows_(num_qubits),
      z_rows_(num_qubits),
      x_constants_(num_qubits, 0),
      z_constants_(num_qubits, 0),
      scratch_blocks_(((static_cast<size_t>(num_symbols) + 63) / 64 + kBlockWords - 1) /
                      kBlockWords),
      dirty_groups_((scratch_blocks_.size() + 63) / 64, 0) {}

void SymbolicPauliFrame::apply(const PlannerPauli& correction, const AffineBool& condition) {
    assert(correction.num_qubits() == num_qubits_ &&
           "symbolic Pauli correction width must match the planner frame");
    apply(correction.x(), correction.z(), condition);
}

void SymbolicPauliFrame::apply(MaskView correction_x, MaskView correction_z,
                               const AffineBool& condition) {
    const auto& terms = condition.terms();
    cond_blocks_.clear();
    if (!terms.empty()) {
        assert(condition.is_canonical());
        if (index(terms.back()) >= num_symbols_) {
            throw std::logic_error(
                "sampling symbolic Pauli condition contains an out-of-range symbol");
        }
        PackedParity::pack(terms, cond_blocks_);
    }
    apply_blocks(correction_x, correction_z, cond_blocks_, condition.constant());
}

void SymbolicPauliFrame::apply(MaskView correction_x, MaskView correction_z,
                               const PackedParity& condition) {
    assert(
        (!condition.has_terms() ||
         static_cast<size_t>(condition.blocks_.back().block) * 64 * kBlockWords < num_symbols_) &&
        "symbolic Pauli condition must range over the frame's symbols");
    apply_blocks(correction_x, correction_z, condition.blocks_, condition.constant());
}

void SymbolicPauliFrame::apply_blocks(MaskView correction_x, MaskView correction_z,
                                      std::span<const BlockEntry> condition, bool cond_constant) {
    const size_t num_words = (static_cast<size_t>(num_qubits_) + 63) / 64;
    assert(correction_x.num_words() == num_words && correction_z.num_words() == num_words &&
           "symbolic Pauli correction width must match the planner frame");
    if (condition.empty() && !cond_constant) {
        return;
    }

    // Noise corrections are usually one- or two-qubit Paulis. Iterating their
    // packed support avoids testing every physical qubit for each noise term.
    const uint32_t tail_bits = num_qubits_ % 64;
    const uint64_t last_word_mask = tail_bits == 0 ? ~uint64_t{0} : (uint64_t{1} << tail_bits) - 1;
    for (size_t word = 0; word < num_words; ++word) {
        const uint64_t x_bits = correction_x.words[word];
        const uint64_t z_bits = correction_z.words[word];
        uint64_t support = x_bits | z_bits;
        if (word + 1 == num_words) {
            support &= last_word_mask;
        }
        while (support != 0) {
            const uint32_t bit = std::countr_zero(support);
            const uint32_t qubit = static_cast<uint32_t>(64 * word + bit);
            const uint64_t mask = uint64_t{1} << bit;
            if ((x_bits & mask) != 0) {
                x_constants_[qubit] ^= static_cast<uint8_t>(cond_constant);
                xor_packed_condition(x_rows_[qubit], condition);
            }
            if ((z_bits & mask) != 0) {
                z_constants_[qubit] ^= static_cast<uint8_t>(cond_constant);
                xor_packed_condition(z_rows_[qubit], condition);
            }
            support &= support - 1;
        }
    }
}

AffineBool SymbolicPauliFrame::sign_for(const PlannerPauli& observable) {
    assert(observable.num_qubits() == num_qubits_ &&
           "symbolic Pauli observable width must match the planner frame");
    return sign_for(observable.x(), observable.z());
}

AffineBool SymbolicPauliFrame::sign_for(MaskView observable_x, MaskView observable_z) {
    read_sign(observable_x, observable_z, sign_scratch_);
    return sign_scratch_.to_affine();
}

void SymbolicPauliFrame::read_sign(MaskView observable_x, MaskView observable_z,
                                   PackedParity& sign) {
    const size_t num_words = (static_cast<size_t>(num_qubits_) + 63) / 64;
    assert(observable_x.num_words() == num_words && observable_z.num_words() == num_words &&
           "symbolic Pauli observable width must match the planner frame");

    bool constant = false;
    hit_rows_.clear();
    const uint32_t tail_bits = num_qubits_ % 64;
    const uint64_t last_word_mask = tail_bits == 0 ? ~uint64_t{0} : (uint64_t{1} << tail_bits) - 1;
    for (size_t word = 0; word < num_words; ++word) {
        const uint64_t x_bits = observable_x.words[word];
        const uint64_t z_bits = observable_z.words[word];
        uint64_t support = x_bits | z_bits;
        if (word + 1 == num_words) {
            support &= last_word_mask;
        }
        while (support != 0) {
            const uint32_t bit = std::countr_zero(support);
            const uint32_t q = static_cast<uint32_t>(64 * word + bit);
            const uint64_t mask = uint64_t{1} << bit;
            if ((x_bits & mask) != 0) {
                constant ^= z_constants_[q] != 0;
                if (!z_rows_[q].empty()) {
                    hit_rows_.push_back(&z_rows_[q]);
                }
            }
            if ((z_bits & mask) != 0) {
                constant ^= x_constants_[q] != 0;
                if (!x_rows_[q].empty()) {
                    hit_rows_.push_back(&x_rows_[q]);
                }
            }
            support &= support - 1;
        }
    }

    sign.constant_ = constant;
    sign.blocks_.clear();
    if (hit_rows_.empty()) {
        return;
    }
    if (hit_rows_.size() == 1) {
        sign.blocks_ = *hit_rows_[0];
        return;
    }

    uint32_t min_group = std::numeric_limits<uint32_t>::max();
    uint32_t max_group = 0;
    for (const auto* row : hit_rows_) {
        for (const BlockEntry& entry : *row) {
            const uint32_t group = entry.block >> 6U;
            dirty_groups_[group] |= uint64_t{1} << (entry.block & 63U);
            min_group = std::min(min_group, group);
            max_group = std::max(max_group, group);
            WordBlock& dst = scratch_blocks_[entry.block];
            for (uint32_t lane = 0; lane < kBlockWords; ++lane) {
                dst[lane] ^= entry.words[lane];
            }
        }
    }

    // Groups and the blocks within them are visited in ascending order, so
    // the result is sorted by block.
    for (uint32_t group = min_group; group <= max_group; ++group) {
        uint64_t dirty = std::exchange(dirty_groups_[group], uint64_t{0});
        while (dirty != 0) {
            const uint32_t b = (group << 6U) + static_cast<uint32_t>(std::countr_zero(dirty));
            const WordBlock words = std::exchange(scratch_blocks_[b], WordBlock{});
            if ((words[0] | words[1] | words[2] | words[3]) != 0) {
                sign.blocks_.push_back({b, words});
            }
            dirty &= dirty - 1;
        }
    }
}

void SymbolicPauliFrame::xor_packed_condition(std::vector<BlockEntry>& row,
                                              std::span<const BlockEntry> condition) {
    // A long condition, such as a record fed back after many rounds, merges
    // in one pass. Short ones, such as a noise symbol, update in place.
    constexpr size_t kMaxInPlaceBlocks = 8;
    if (condition.size() > kMaxInPlaceBlocks) {
        // Swapping keeps both buffers, so repeated long writes do not allocate.
        xor_blocks(row, condition, merge_scratch_);
        row.swap(merge_scratch_);
        return;
    }
    auto xor_into_block = [](WordBlock& dst, const WordBlock& src) noexcept {
        uint64_t any = 0;
        for (uint32_t lane = 0; lane < kBlockWords; ++lane) {
            dst[lane] ^= src[lane];
            any |= dst[lane];
        }
        return any != 0;
    };

    size_t search_from = 0;
    for (const BlockEntry& cb : condition) {
        if (row.empty() || cb.block > row.back().block) {
            row.push_back(cb);
            search_from = row.size();
            continue;
        }
        if (cb.block == row.back().block) {
            if (!xor_into_block(row.back().words, cb.words)) {
                row.pop_back();
            }
            search_from = row.size();
            continue;
        }
        auto it = std::ranges::lower_bound(row.begin() + static_cast<std::ptrdiff_t>(search_from),
                                           row.end(), cb.block, {}, &BlockEntry::block);
        if (it != row.end() && it->block == cb.block) {
            if (xor_into_block(it->words, cb.words)) {
                search_from = static_cast<size_t>(it - row.begin()) + 1;
            } else {
                const auto next_it = row.erase(it);
                search_from = static_cast<size_t>(next_it - row.begin());
            }
        } else {
            const auto inserted_it = row.insert(it, cb);
            search_from = static_cast<size_t>(inserted_it - row.begin()) + 1;
        }
    }
}

PlannerTableau dormant_promotion_frame(const PlannerPauli& promoted, uint32_t active_width,
                                       uint32_t dormant_pivot) {
    const uint32_t n = promoted.num_qubits();
    PlannerTableau frame(n);
    const PlannerPauli old_stabilizer = single_z(n, dormant_pivot);

    // CoordinateFrame::promote_dormant is the in-place production twin. This
    // builder remains necessary for final-state maps and as its test oracle;
    // keep their pivot ordering and fixups in sync.
    //
    // The rows express the new coordinate generators in the old basis. Making
    // the promoted Pauli the next X generator turns its rotation into a
    // single-coordinate expansion; the stabilizer products keep every other
    // generator in a canonical symplectic pair.
    for (uint32_t q = 0; q < active_width; ++q) {
        PlannerPauli x = single_x(n, q);
        PlannerPauli z = single_z(n, q);
        if (anticommutes(x, promoted)) {
            x = positive_body_xor(x, old_stabilizer);
        }
        if (anticommutes(z, promoted)) {
            z = positive_body_xor(z, old_stabilizer);
        }
        frame.set_x_output(q, x.view());
        frame.set_z_output(q, z.view());
    }

    frame.set_x_output(active_width, promoted.view());
    frame.set_z_output(active_width, old_stabilizer.view());

    for (uint32_t old_q = active_width; old_q < n; ++old_q) {
        if (old_q == dormant_pivot) {
            continue;
        }
        PlannerPauli x = single_x(n, old_q);
        PlannerPauli z = single_z(n, old_q);
        if (anticommutes(x, promoted)) {
            x = positive_body_xor(x, old_stabilizer);
        }
        if (anticommutes(z, promoted)) {
            z = positive_body_xor(z, old_stabilizer);
        }
        const uint32_t new_q = old_q == active_width ? dormant_pivot : old_q;
        frame.set_x_output(new_q, x.view());
        frame.set_z_output(new_q, z.view());
    }

    if (!frame.satisfies_invariants()) {
        throw std::logic_error("sampling planner produced an invalid promotion frame");
    }
    return frame;
}

PlannerTableau dormant_measurement_frame(const PlannerPauli& measured, uint32_t dormant_pivot) {
    const uint32_t n = measured.num_qubits();
    PlannerTableau frame(n);
    const PlannerPauli old_stabilizer = single_z(n, dormant_pivot);

    // CoordinateFrame::measure_dormant is the in-place production twin. This
    // builder is its independent test oracle; keep their pivot replacement and
    // fixups in sync.
    //
    // Replacing one dormant Z generator with the measured Pauli represents the
    // collapsed eigenspace without changing the dense coefficient state.
    for (uint32_t q = 0; q < n; ++q) {
        if (q == dormant_pivot) {
            continue;
        }
        PlannerPauli x = single_x(n, q);
        PlannerPauli z = single_z(n, q);
        if (anticommutes(x, measured)) {
            x = positive_body_xor(x, old_stabilizer);
        }
        if (anticommutes(z, measured)) {
            z = positive_body_xor(z, old_stabilizer);
        }
        frame.set_x_output(q, x.view());
        frame.set_z_output(q, z.view());
    }

    frame.set_x_output(dormant_pivot, old_stabilizer.view());
    frame.set_z_output(dormant_pivot, measured.view());

    if (!frame.satisfies_invariants()) {
        throw std::logic_error("sampling planner produced an invalid dormant measurement frame");
    }
    return frame;
}

PlannerTableau active_measurement_frame(const PlannerPauli& measured, uint32_t active_width,
                                        uint32_t pivot) {
    const uint32_t n = measured.num_qubits();
    PlannerTableau frame(n);
    const bool diagonal = !has_x_below(measured, active_width);
    const PlannerPauli pivot_x = single_x(n, pivot);
    const PlannerPauli pivot_z = single_z(n, pivot);

    // CoordinateFrame::measure_active is the in-place production twin. This
    // builder is its independent test oracle; keep their pivot compaction and
    // fixups in sync.
    //
    // Moving the measured Pauli to the last active Z generator gives the
    // direct measurement kernel one coordinate to remove. The cumulative
    // frame maps later operations into the remaining packed coordinates.
    frame.set_z_output(active_width - 1, measured.view());
    frame.set_x_output(active_width - 1, diagonal ? pivot_x.view() : pivot_z.view());

    uint32_t new_q = 0;
    for (uint32_t old_q = 0; old_q < active_width; ++old_q) {
        if (old_q == pivot) {
            continue;
        }
        PlannerPauli x = single_x(n, old_q);
        PlannerPauli z = single_z(n, old_q);
        if (diagonal) {
            if (measured.z().bit_get(old_q)) {
                x = positive_body_xor(x, pivot_x);
            }
        } else {
            if (measured.x().bit_get(old_q)) {
                z = positive_body_xor(z, pivot_z);
            }
            if (measured.z().bit_get(old_q)) {
                x = positive_body_xor(x, pivot_z);
            }
        }
        frame.set_x_output(new_q, x.view());
        frame.set_z_output(new_q, z.view());
        ++new_q;
    }

    if (!frame.satisfies_invariants()) {
        throw std::logic_error("sampling planner produced an invalid active measurement frame");
    }
    return frame;
}

}  // namespace clifft::sampling::internal
