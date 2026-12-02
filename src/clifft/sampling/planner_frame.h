#pragma once

#include "clifft/sampling/plan.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace clifft::sampling::internal {

using PlannerPauli = PauliString;
using PlannerTableau = Tableau;

// Tracks the cumulative relationship between physical HIR coordinates and the
// packed stabilizer coordinates selected while planning. Maintains an unsigned
// transpose of current_to_initial_ so sparse physical Paulis map into current
// coordinates without scanning all 2n generator rows.
class CoordinateFrame {
  public:
    explicit CoordinateFrame(uint32_t num_qubits);

    [[nodiscard]] PlannerPauli to_current(MaskView initial_x, MaskView initial_z,
                                          bool negative = false);
    [[nodiscard]] PlannerPauli to_current(const PlannerPauli& initial);
    [[nodiscard]] PlannerPauli to_initial(const PlannerPauli& current) const;

    [[nodiscard]] const PlannerTableau& current_to_initial() const { return current_to_initial_; }

    void change_basis(const PlannerTableau& new_basis_in_old_coordinates);

    // Apply the planner's structured basis changes without constructing and
    // composing an identity-heavy intermediate tableau. Inputs use the current
    // coordinates, and the resulting coordinate order matches the generic
    // frame constructors below.
    void promote_dormant(const PlannerPauli& promoted, uint32_t active_width,
                         uint32_t dormant_pivot);
    void measure_dormant(const PlannerPauli& measured, uint32_t dormant_pivot);
    void measure_active(const PlannerPauli& measured, uint32_t active_width, uint32_t pivot);
    // measure_active without the reordering a dense state needs: the measured
    // Pauli still becomes Z on the last of the leading coordinates, and the
    // coordinate that was there takes the pivot's place.
    void release_active(const PlannerPauli& measured, uint32_t active_width, uint32_t pivot);

  private:
    void localize_active(const PlannerPauli& measured, uint32_t active_width, uint32_t pivot,
                         bool keep_order);
    void rebuild_transpose();
    void xor_x_generator_delta(uint32_t q, MaskView dx, MaskView dz);
    void xor_z_generator_delta(uint32_t q, MaskView dx, MaskView dz);
    void set_x_generator(uint32_t q, PauliStringView next);
    void set_z_generator(uint32_t q, PauliStringView next);
    void multiply_x_generator(uint32_t q, PauliStringView rhs);
    void multiply_z_generator(uint32_t q, PauliStringView rhs);

    uint32_t num_qubits_;
    uint32_t num_words_;
    PlannerTableau current_to_initial_;
    // Row p holds bit q of z_output(q).z[p], x_output(q).z[p], z_output(q).x[p],
    // and x_output(q).x[p] respectively.
    std::vector<uint64_t> ix_to_cx_;
    std::vector<uint64_t> ix_to_cz_;
    std::vector<uint64_t> iz_to_cx_;
    std::vector<uint64_t> iz_to_cz_;
    std::vector<uint64_t> round_trip_z_;
};

// Tracks how sampled Boolean symbols contribute Pauli corrections in the
// initial physical coordinates using sparse sorted 256-symbol (4 x uint64_t)
// blocks per generator row so narrow frames vectorize across contiguous words
// while wide frames allocate only active symbol blocks. Discarded before
// executable lowering or hot execution.
class SymbolicPauliFrame {
  public:
    SymbolicPauliFrame(uint32_t num_qubits, uint32_t num_symbols);

    void ensure_symbols(uint32_t num_symbols);
    void apply(MaskView correction_x, MaskView correction_z, const AffineBool& condition);
    void apply(const PlannerPauli& correction, const AffineBool& condition);
    [[nodiscard]] AffineBool sign_for(MaskView observable_x, MaskView observable_z);
    [[nodiscard]] AffineBool sign_for(const PlannerPauli& observable);

    // Replaces any anticommuting row read across min_hot_epochs distinct write
    // epochs while exceeding max_terms with one derived symbol. Counting write
    // epochs rather than same-round reads leaves short multi-stabilizer QEC and
    // cultivation circuits untouched while bounding multi-round growth.
    template <typename DefineSymbolFn>
    void compact_for(MaskView observable_x, MaskView observable_z, size_t max_terms,
                     uint8_t min_hot_epochs, DefineSymbolFn&& define_symbol) {
        assert(min_hot_epochs > 0 && min_hot_epochs <= kEpochCountMask);
        for_each_anticommuting_row(
            observable_x, observable_z, [&](std::vector<BlockEntry>& row, uint8_t& hot_state) {
                if (row.size() * (64 * kBlockWords) <= max_terms) {
                    hot_state = 0;
                    return;
                }
                const uint32_t count = count_row_terms(row);
                if (count <= max_terms) {
                    hot_state = 0;
                    return;
                }
                if ((hot_state & kReadInCurrentEpoch) != 0) {
                    return;
                }
                const uint8_t epochs = static_cast<uint8_t>((hot_state & kEpochCountMask) + 1U);
                if (epochs < min_hot_epochs) {
                    hot_state = static_cast<uint8_t>(epochs | kReadInCurrentEpoch);
                    return;
                }
                const SymbolId symbol = define_symbol(extract_row_parity(row, count));
                set_row_symbol(row, hot_state, symbol);
            });
    }

  private:
    static constexpr uint32_t kBlockWords = 4;
    static constexpr uint8_t kReadInCurrentEpoch = 0x80;
    static constexpr uint8_t kEpochCountMask = 0x7f;
    using WordBlock = std::array<uint64_t, kBlockWords>;

    struct BlockEntry {
        uint32_t block = 0;
        WordBlock words{};
    };

    template <typename Visitor>
    void for_each_anticommuting_row(MaskView observable_x, MaskView observable_z,
                                    Visitor&& visitor) {
        const size_t num_words = (static_cast<size_t>(num_qubits_) + 63) / 64;
        const uint32_t tail_bits = num_qubits_ % 64;
        const uint64_t last_word_mask =
            tail_bits == 0 ? ~uint64_t{0} : (uint64_t{1} << tail_bits) - 1;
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
                    visitor(z_rows_[q], z_hot_epochs_[q]);
                }
                if ((z_bits & mask) != 0) {
                    visitor(x_rows_[q], x_hot_epochs_[q]);
                }
                support &= support - 1;
            }
        }
    }

    [[nodiscard]] static uint32_t count_row_terms(const std::vector<BlockEntry>& row) noexcept;
    [[nodiscard]] AffineBool extract_row_parity(const std::vector<BlockEntry>& row,
                                                uint32_t count) const;
    void set_row_symbol(std::vector<BlockEntry>& row, uint8_t& hot_state, SymbolId symbol);
    void xor_packed_condition(std::vector<BlockEntry>& row, uint8_t& hot_state, uint8_t& constant,
                              bool cond_constant);

    uint32_t num_qubits_;
    uint32_t num_symbols_;
    std::vector<std::vector<BlockEntry>> x_rows_;
    std::vector<std::vector<BlockEntry>> z_rows_;
    std::vector<uint8_t> x_hot_epochs_;
    std::vector<uint8_t> z_hot_epochs_;
    std::vector<uint8_t> x_constants_;
    std::vector<uint8_t> z_constants_;
    std::vector<WordBlock> scratch_blocks_;
    std::vector<uint64_t> dirty_groups_;
    std::vector<const std::vector<BlockEntry>*> hit_rows_;
    std::vector<BlockEntry> cond_blocks_;
};

// Each tableau maps newly selected planner coordinates into the previous
// coordinate basis.
[[nodiscard]] PlannerTableau dormant_promotion_frame(const PlannerPauli& promoted,
                                                     uint32_t active_width, uint32_t dormant_pivot);
[[nodiscard]] PlannerTableau dormant_measurement_frame(const PlannerPauli& measured,
                                                       uint32_t dormant_pivot);
[[nodiscard]] PlannerTableau active_measurement_frame(const PlannerPauli& measured,
                                                      uint32_t active_width, uint32_t pivot);

}  // namespace clifft::sampling::internal
