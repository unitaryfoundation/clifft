#include "clifft/optimizer/tohpe.h"

#include "clifft/optimizer/phase_polynomial.h"

#include <algorithm>
#include <bit>
#include <bitset>
#include <cassert>
#include <cstddef>
#include <map>
#include <optional>
#include <utility>

namespace clifft::phase_detail {

namespace {

// TOHPE has cubic worst-case cost in the number of columns. A fixed search
// bound keeps the default compiler inexpensive; projection still works above it.
using Selection = std::bitset<kMaxTohpeColumns>;

struct Row {
    std::vector<uint64_t> features;
    Selection selection;
};

template <size_t N>
Selection dependency(const std::vector<BitMask<N>>& columns, uint32_t width) {
    const size_t feature_count = width * (width + 1) / 2;
    std::vector<std::optional<Row>> pivots(feature_count);
    for (size_t i = 0; i < columns.size(); ++i) {
        Row row{std::vector<uint64_t>((feature_count + 63) / 64), {}};
        row.selection.set(i);
        std::copy_n(columns[i].w.begin(), (width + 63) / 64, row.features.begin());
        for (auto bits = columns[i]; !bits.is_zero();) {
            const auto low = bits.lowest_bit();
            bits.clear_lowest_bit();
            for (auto rest = bits; !rest.is_zero(); rest.clear_lowest_bit()) {
                const auto high = rest.lowest_bit();
                const size_t feature = width + high * (high - 1) / 2 + low;
                row.features[feature / 64] |= uint64_t{1} << (feature % 64);
            }
        }
        bool independent = false;
        for (size_t word = row.features.size(); word-- > 0;) {
            while (row.features[word]) {
                const size_t pivot = word * 64 + 63 - std::countl_zero(row.features[word]);
                if (!pivots[pivot]) {
                    pivots[pivot] = std::move(row);
                    independent = true;
                    break;
                }
                for (size_t j = 0; j <= word; ++j) {
                    row.features[j] ^= pivots[pivot]->features[j];
                }
                row.selection ^= pivots[pivot]->selection;
            }
            if (independent) {
                break;
            }
        }
        if (!independent) {
            // An odd selection of every column only adds back the removed
            // column. As the first dependency it also spans the whole kernel.
            if (row.selection.count() == columns.size() && columns.size() % 2) {
                return {};
            }
            return row.selection;
        }
    }
    return {};
}

}  // namespace

template <size_t N>
std::vector<BitMask<N>> tohpe(std::vector<BitMask<N>> columns, uint32_t core_width) {
    assert(core_width <= N);
    if (columns.size() <= core_width || columns.size() > kMaxTohpeColumns) {
        return columns;
    }
    std::ranges::sort(columns);
    // Algorithm 2 of Vandaele, arXiv:2407.08695. The kernel constraints on
    // linear and pair features preserve all cubic signature moments when the
    // selected columns are translated together. Odd selections add the shift.
    while (columns.size() > core_width) {
        const auto selected = dependency(columns, core_width);
        if (selected.none()) {
            break;
        }
        const bool odd = selected.count() % 2;
        std::map<BitMask<N>, size_t> scores;
        for (size_t i = 0; i < columns.size(); ++i) {
            // A translated column can vanish, or cancel the extra odd column.
            scores[columns[i]] += selected[i] ? 1 : 2 * odd;
            for (size_t j = 0; j < i; ++j) {
                if (selected[i] != selected[j]) {
                    scores[columns[i] ^ columns[j]] += 2;
                }
            }
        }
        BitMask<N> shift;
        size_t best = odd;
        for (const auto& [candidate, score] : scores) {
            if (score > best) {
                best = score;
                shift = candidate;
            }
        }
        if (shift.is_zero()) {
            break;
        }
        [[maybe_unused]] const size_t before = columns.size();
        for (size_t i = 0; i < columns.size(); ++i) {
            if (selected[i]) {
                columns[i] ^= shift;
            }
        }
        if (odd) {
            columns.push_back(shift);
        }
        std::ranges::sort(columns);
        size_t written = 0;
        for (size_t i = 0; i < columns.size();) {
            size_t end = i + 1;
            while (end < columns.size() && columns[end] == columns[i]) {
                ++end;
            }
            if (!columns[i].is_zero() && (end - i) % 2) {
                columns[written++] = columns[i];
            }
            i = end;
        }
        columns.resize(written);
        assert(columns.size() < before);
    }
    return columns;
}

template std::vector<BitMask<64>> tohpe(std::vector<BitMask<64>>, uint32_t);
template std::vector<BitMask<128>> tohpe(std::vector<BitMask<128>>, uint32_t);
template std::vector<BitMask<kMaxParityAxes>> tohpe(std::vector<BitMask<kMaxParityAxes>>, uint32_t);

}  // namespace clifft::phase_detail
