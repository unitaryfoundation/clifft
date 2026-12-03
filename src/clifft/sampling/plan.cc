#include "clifft/sampling/plan.h"

#include "clifft/util/numeric.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace clifft::sampling {

namespace {

template <typename>
[[maybe_unused]] inline constexpr bool kAlwaysFalse = false;

template <typename Id>
void release_excess_capacity(std::vector<Id>& terms) {
    // Heavy cancellation leaves a tiny parity inside a large input buffer.
    // Reallocating once bounds retained memory across long record histories.
    if (terms.capacity() > 16 && terms.size() * 4 < terms.capacity()) {
        std::vector<Id>(terms.begin(), terms.end()).swap(terms);
    }
}

std::vector<SymbolId> xor_terms(std::span<const SymbolId> left, std::span<const SymbolId> right) {
    // Canonical inputs are sorted and unique, so XOR is their symmetric
    // difference: a term present in both inputs cancels.
    std::vector<SymbolId> result;
    result.reserve(left.size() + right.size());
    size_t i = 0;
    size_t j = 0;
    while (i < left.size() || j < right.size()) {
        if (j == right.size() || (i < left.size() && index(left[i]) < index(right[j]))) {
            result.push_back(left[i++]);
        } else if (i == left.size() || index(right[j]) < index(left[i])) {
            result.push_back(right[j++]);
        } else {
            ++i;
            ++j;
        }
    }
    release_excess_capacity(result);
    return result;
}

template <typename Id>
std::vector<Id> canonicalize_terms(std::vector<Id> terms) {
    // XOR retains exactly the terms with odd multiplicity. Sorting also gives
    // expressions one deterministic representation.
    std::sort(terms.begin(), terms.end(),
              [](Id left, Id right) { return index(left) < index(right); });
    size_t out = 0;
    for (size_t begin = 0; begin < terms.size();) {
        size_t end = begin + 1;
        while (end < terms.size() && terms[end] == terms[begin]) {
            ++end;
        }
        if (((end - begin) & 1U) != 0) {
            terms[out++] = terms[begin];
        }
        begin = end;
    }
    terms.resize(out);
    release_excess_capacity(terms);
    return terms;
}

constexpr bool is_recognized_symbol_kind(SymbolKind kind) {
    switch (kind) {
        case SymbolKind::Unused:
        case SymbolKind::Presampled:
        case SymbolKind::Derived:
        case SymbolKind::Branch:
        case SymbolKind::Readout:
        case SymbolKind::Instrument:
        case SymbolKind::ControlTable:
            return true;
    }
    return false;
}

constexpr bool is_recognized_instrument_mode(InstrumentMode mode) {
    switch (mode) {
        case InstrumentMode::Classical:
        case InstrumentMode::Active:
        case InstrumentMode::Activate:
        case InstrumentMode::DormantTrap:
            return true;
    }
    return false;
}

[[noreturn]] void invalid_plan(std::string message) {
    throw std::invalid_argument("invalid SamplingPlan: " + std::move(message));
}

void validate_pauli(const ActivePauli& pauli, uint32_t expected_width, uint32_t action_index) {
    const uint64_t width_mask =
        expected_width == 0 ? uint64_t{0} : (uint64_t{1} << expected_width) - 1;
    if ((pauli.x & ~width_mask) != 0 || (pauli.z & ~width_mask) != 0) {
        invalid_plan("action " + std::to_string(action_index) +
                     " Pauli has bits outside its active width");
    }
}

void validate_frame_pauli(const FramePauli& pauli, uint32_t frame_width, uint32_t action_index) {
    const size_t num_words = (static_cast<size_t>(frame_width) + 63) / 64;
    if (pauli.x.size() != num_words || pauli.z.size() != num_words) {
        invalid_plan("action " + std::to_string(action_index) +
                     " frame Pauli does not match the frame width");
    }
    if (frame_width % 64 != 0) {
        const uint64_t padding = ~uint64_t{0} << (frame_width % 64);
        if (((pauli.x.back() | pauli.z.back()) & padding) != 0) {
            invalid_plan("action " + std::to_string(action_index) +
                         " frame Pauli has bits outside the frame width");
        }
    }
    if (pauli.is_identity()) {
        invalid_plan("action " + std::to_string(action_index) + " frame Pauli is identity");
    }
}

void validate_measurement_pivot(const MeasureActivePauli& measurement, uint32_t action_index) {
    // Pair updates need an X-support pivot; diagonal updates remove a Z-support coordinate.
    const uint64_t pivot_bit = uint64_t{1} << measurement.active_pivot;
    const bool valid = measurement.pauli.x != 0 ? (measurement.pauli.x & pivot_bit) != 0
                                                : (measurement.pauli.z & pivot_bit) != 0;
    if (!valid) {
        invalid_plan("action " + std::to_string(action_index) +
                     " measurement pivot is outside the relevant Pauli support");
    }
}

template <typename Callback>
void for_each_defined_symbol(const SamplingAction& action, Callback&& callback) {
    std::visit(
        [&](const auto& typed) {
            using T = std::decay_t<decltype(typed)>;
            if constexpr (std::is_same_v<T, MeasureActivePauli> ||
                          std::is_same_v<T, MeasureDormantRandom> ||
                          std::is_same_v<T, MeasureFramePauli>) {
                callback(typed.branch);
            } else if constexpr (std::is_same_v<T, DefineSymbol>) {
                callback(typed.symbol);
            } else if constexpr (std::is_same_v<T, LookupControlTable>) {
                for (SymbolId output : typed.outputs) {
                    callback(output);
                }
            } else if constexpr (std::is_same_v<T, ApplyReadoutNoise>) {
                callback(typed.flip);
            } else if constexpr (std::is_same_v<T, ApplyInstrument>) {
                if (typed.destination_flip.has_value()) {
                    callback(*typed.destination_flip);
                }
            } else if constexpr (std::is_same_v<T, RotateActivePauli> ||
                                 std::is_same_v<T, PromoteDormantRotation> ||
                                 std::is_same_v<T, RecordClassical> ||
                                 std::is_same_v<T, WriteDetector> ||
                                 std::is_same_v<T, WriteObservable> ||
                                 std::is_same_v<T, WriteExpectationValue> ||
                                 std::is_same_v<T, WriteFrameExpectationValue> ||
                                 std::is_same_v<T, InstrumentBoundary> ||
                                 std::is_same_v<T, ApplyConditionalClifford> ||
                                 std::is_same_v<T, RotateFramePauli> ||
                                 std::is_same_v<T, RetireFrame> ||
                                 std::is_same_v<T, ReleaseFrameCoordinate>) {
            } else {
                static_assert(kAlwaysFalse<T>, "Unhandled SamplingAction alternative");
            }
        },
        action);
}

void validate_expression(const SamplingPlan& plan,
                         std::span<const std::optional<uint32_t>> definitions,
                         const AffineBool& expression, uint32_t action_index,
                         std::optional<SymbolId> allowed_current_definition = std::nullopt) {
    if (!expression.is_canonical()) {
        invalid_plan("action " + std::to_string(action_index) +
                     " has a noncanonical affine expression");
    }
    for (SymbolId term : expression.terms()) {
        const uint32_t symbol_index = index(term);
        if (symbol_index >= plan.symbols.size()) {
            invalid_plan("action " + std::to_string(action_index) + " references symbol s" +
                         std::to_string(symbol_index) + " out of range");
        }
        if (plan.symbols[symbol_index] == SymbolKind::Presampled) {
            continue;
        }
        if (!definitions[symbol_index].has_value()) {
            invalid_plan("symbol s" + std::to_string(symbol_index) + " has no defining action");
        }
        const bool current_is_allowed =
            allowed_current_definition == term && *definitions[symbol_index] == action_index;
        if (*definitions[symbol_index] >= action_index && !current_is_allowed) {
            invalid_plan("action " + std::to_string(action_index) + " references symbol s" +
                         std::to_string(symbol_index) + " before assignment");
        }
    }
}

void validate_measurement_outcome(const SamplingPlan& plan,
                                  std::span<const std::optional<uint32_t>> definitions,
                                  const AffineBool& outcome, SymbolId branch,
                                  uint32_t action_index) {
    validate_expression(plan, definitions, outcome, action_index, branch);
    if (std::ranges::find(outcome.terms(), branch) == outcome.terms().end()) {
        invalid_plan("action " + std::to_string(action_index) +
                     " measurement outcome omits branch s" + std::to_string(index(branch)));
    }
}

void validate_record(const SamplingPlan& plan, RecordSlot record, uint32_t action_index,
                     std::unordered_set<uint32_t>& written_records) {
    const uint64_t total = static_cast<uint64_t>(plan.num_visible_records) +
                           static_cast<uint64_t>(plan.num_hidden_records);
    if (index(record) >= total) {
        invalid_plan("action " + std::to_string(action_index) + " record slot " +
                     std::to_string(index(record)) + " out of range");
    }
    if (!written_records.insert(index(record)).second) {
        invalid_plan("action " + std::to_string(action_index) + " writes record slot " +
                     std::to_string(index(record)) + " more than once");
    }
}

void validate_written_record(const SamplingPlan& plan, RecordSlot record, uint32_t action_index,
                             const std::unordered_set<uint32_t>& written_records) {
    const uint64_t total = static_cast<uint64_t>(plan.num_visible_records) +
                           static_cast<uint64_t>(plan.num_hidden_records);
    if (index(record) >= total || !written_records.contains(index(record))) {
        invalid_plan("action " + std::to_string(action_index) + " reads record slot " +
                     std::to_string(index(record)) + " before assignment");
    }
}

void validate_record_parity(const SamplingPlan& plan, const RecordParity& parity,
                            uint32_t action_index,
                            const std::unordered_set<uint32_t>& written_records) {
    assert(parity.is_canonical() && "record parity construction must preserve canonical terms");
    for (RecordSlot record : parity.records()) {
        validate_written_record(plan, record, action_index, written_records);
    }
}

void validate_observable_value(const SamplingPlan& plan, const ObservableValue& value,
                               std::span<const std::optional<uint32_t>> definitions,
                               uint32_t action_index,
                               const std::unordered_set<uint32_t>& written_records) {
    if (const auto* expression = std::get_if<AffineBool>(&value)) {
        validate_expression(plan, definitions, *expression, action_index);
    } else {
        validate_record_parity(plan, std::get<RecordParity>(value), action_index, written_records);
    }
}

}  // namespace

std::span<const uint32_t> PlanSourceMap::lines_for(size_t action) const {
    if (action >= size()) {
        throw std::out_of_range("sampling plan source-map action is out of range");
    }
    const uint32_t begin = offsets_[action];
    const uint32_t end = offsets_[action + 1];
    return std::span<const uint32_t>(source_lines_).subspan(begin, end - begin);
}

void PlanSourceMap::reserve(size_t num_actions, size_t num_source_lines) {
    offsets_.reserve(num_actions + 1);
    source_lines_.reserve(num_source_lines);
}

void PlanSourceMap::append(std::span<const uint32_t> source_lines) {
    constexpr size_t kMaxOffset = std::numeric_limits<uint32_t>::max();
    if (source_lines_.size() > kMaxOffset ||
        source_lines.size() > kMaxOffset - source_lines_.size()) {
        throw std::length_error("sampling plan source map exceeds uint32 range");
    }
    source_lines_.insert(source_lines_.end(), source_lines.begin(), source_lines.end());
    offsets_.push_back(static_cast<uint32_t>(source_lines_.size()));
}

bool PlanSourceMap::is_valid_for(size_t num_actions) const {
    if (offsets_.size() != num_actions + 1 || offsets_.empty() || offsets_.front() != 0 ||
        offsets_.back() != source_lines_.size()) {
        return false;
    }
    return std::ranges::is_sorted(offsets_);
}

AffineBool::AffineBool(bool constant) : constant_(constant) {}

AffineBool::AffineBool(bool constant, std::vector<SymbolId> terms)
    : constant_(constant), terms_(canonicalize_terms(std::move(terms))) {}

AffineBool::AffineBool(bool constant, std::vector<SymbolId> terms, CanonicalTermsTag)
    : constant_(constant), terms_(std::move(terms)) {
    assert(is_canonical() && "trusted affine terms must be sorted and unique");
}

AffineBool AffineBool::symbol(SymbolId id) {
    return AffineBool(false, {id}, CanonicalTermsTag{});
}

AffineBool AffineBool::xor_all(std::span<const AffineBool* const> values, bool constant) {
    if (values.empty()) {
        return AffineBool(constant);
    }
    if (values.size() == 1) {
        return constant ? (*values[0] ^ true) : *values[0];
    }
    if (values.size() == 2) {
        return (*values[0] ^ *values[1]) ^ constant;
    }
    std::vector<std::span<const SymbolId>> non_empty;
    non_empty.reserve(values.size());
    for (const AffineBool* value : values) {
        constant ^= value->constant_;
        if (!value->terms_.empty()) {
            non_empty.emplace_back(value->terms_);
        }
    }
    if (non_empty.empty()) {
        return AffineBool(constant);
    }
    if (non_empty.size() == 1) {
        return AffineBool::from_canonical_terms(
            constant, std::vector<SymbolId>(non_empty[0].begin(), non_empty[0].end()));
    }
    if (non_empty.size() == 2) {
        return AffineBool::from_canonical_terms(constant, xor_terms(non_empty[0], non_empty[1]));
    }
    // Pairwise sorted-merge reduction runs in O(T log k) total term work
    // without re-sorting already canonical inputs.
    std::vector<std::vector<SymbolId>> layer;
    layer.reserve((non_empty.size() + 1) / 2);
    for (size_t i = 0; i + 1 < non_empty.size(); i += 2) {
        layer.push_back(xor_terms(non_empty[i], non_empty[i + 1]));
    }
    if ((non_empty.size() & 1U) != 0) {
        const auto last = non_empty.back();
        layer.emplace_back(last.begin(), last.end());
    }
    while (layer.size() > 1) {
        std::vector<std::vector<SymbolId>> next;
        next.reserve((layer.size() + 1) / 2);
        for (size_t i = 0; i + 1 < layer.size(); i += 2) {
            next.push_back(xor_terms(layer[i], layer[i + 1]));
        }
        if ((layer.size() & 1U) != 0) {
            next.push_back(std::move(layer.back()));
        }
        layer = std::move(next);
    }
    return AffineBool::from_canonical_terms(constant, std::move(layer.front()));
}

AffineBool AffineBool::from_canonical_terms(bool constant, std::vector<SymbolId> terms) {
    return AffineBool(constant, std::move(terms), CanonicalTermsTag{});
}

bool AffineBool::is_canonical() const {
    for (size_t i = 1; i < terms_.size(); ++i) {
        if (index(terms_[i - 1]) >= index(terms_[i])) {
            return false;
        }
    }
    return true;
}

RecordParity::RecordParity(bool constant, std::vector<RecordSlot> records)
    : constant_(constant), records_(canonicalize_terms(std::move(records))) {}

bool RecordParity::is_canonical() const {
    for (size_t i = 1; i < records_.size(); ++i) {
        if (index(records_[i - 1]) >= index(records_[i])) {
            return false;
        }
    }
    return true;
}

AffineBool& AffineBool::operator^=(const AffineBool& other) {
    constant_ ^= other.constant_;
    if (other.terms_.empty()) {
        return *this;
    }
    if (other.terms_.size() == 1) {
        const SymbolId term = other.terms_.front();
        if (terms_.empty() || index(terms_.back()) < index(term)) {
            // Forward planning usually introduces symbols in ascending order.
            // Preserve vector capacity instead of rebuilding the full parity.
            terms_.push_back(term);
            return *this;
        }
        auto position = std::lower_bound(
            terms_.begin(), terms_.end(), term,
            [](SymbolId left, SymbolId right) { return index(left) < index(right); });
        if (position != terms_.end() && *position == term) {
            terms_.erase(position);
        } else {
            terms_.insert(position, term);
        }
        return *this;
    }
    terms_ = xor_terms(terms_, other.terms_);
    return *this;
}

AffineBool& AffineBool::operator^=(AffineBool&& other) {
    if (other.terms_.empty()) {
        constant_ ^= other.constant_;
        return *this;
    }
    if (terms_.empty()) {
        constant_ ^= other.constant_;
        terms_ = std::move(other.terms_);
        return *this;
    }
    return *this ^= static_cast<const AffineBool&>(other);
}

AffineBool& AffineBool::operator^=(bool value) {
    constant_ ^= value;
    return *this;
}

AffineBool operator^(AffineBool left, const AffineBool& right) {
    left ^= right;
    return left;
}

AffineBool operator^(AffineBool left, bool right) {
    left ^= right;
    return left;
}

AffineBool operator^(bool left, AffineBool right) {
    right ^= left;
    return right;
}

bool ActivePauli::is_identity() const {
    return x == 0 && z == 0;
}

bool FramePauli::is_identity() const {
    const auto is_zero = [](uint64_t word) { return word == 0; };
    return std::ranges::all_of(x, is_zero) && std::ranges::all_of(z, is_zero);
}

uint32_t predicted_dense_passes(const SamplingAction& action) {
    return std::visit(
        [](const auto& typed) -> uint32_t {
            using T = std::decay_t<decltype(typed)>;
            if constexpr (std::is_same_v<T, RotateActivePauli>) {
                return 1;
            } else if constexpr (std::is_same_v<T, PromoteDormantRotation>) {
                return 1;
            } else if constexpr (std::is_same_v<T, MeasureActivePauli>) {
                // Sampling requires one reduction before the branch is known,
                // then a second traversal to collapse and compact that branch.
                return 2;
            } else if constexpr (std::is_same_v<T, ApplyInstrument>) {
                switch (typed.mode) {
                    case InstrumentMode::Classical:
                    case InstrumentMode::DormantTrap:
                        return 0;
                    case InstrumentMode::Active:
                    case InstrumentMode::Activate:
                        // One population reduction followed by a filter or collapse pass.
                        return 2;
                }
                return 0;
            } else if constexpr (std::is_same_v<T, WriteExpectationValue>) {
                return typed.active.has_value() && !typed.active->projection.is_identity() ? 1 : 0;
            } else if constexpr (std::is_same_v<T, RotateFramePauli> ||
                                 std::is_same_v<T, WriteFrameExpectationValue>) {
                return 1;
            } else if constexpr (std::is_same_v<T, MeasureFramePauli>) {
                // The frame decides each shot whether the outcome needs
                // coefficient work; count the dense case.
                return 2;
            } else if constexpr (std::is_same_v<T, MeasureDormantRandom> ||
                                 std::is_same_v<T, RecordClassical> ||
                                 std::is_same_v<T, DefineSymbol> ||
                                 std::is_same_v<T, LookupControlTable> ||
                                 std::is_same_v<T, ApplyReadoutNoise> ||
                                 std::is_same_v<T, WriteDetector> ||
                                 std::is_same_v<T, WriteObservable> ||
                                 std::is_same_v<T, InstrumentBoundary> ||
                                 std::is_same_v<T, ApplyConditionalClifford> ||
                                 std::is_same_v<T, RetireFrame> ||
                                 std::is_same_v<T, ReleaseFrameCoordinate>) {
                return 0;
            } else {
                static_assert(kAlwaysFalse<T>, "Unhandled SamplingAction alternative");
            }
        },
        action);
}

void SamplingPlan::validate() const {
    if (initial_active_width > num_qubits) {
        invalid_plan("initial active width exceeds qubit count");
    }
    if (peak_active_width > num_qubits || peak_active_width < initial_active_width) {
        invalid_plan("peak active width is inconsistent with plan dimensions");
    }
    if (peak_active_width >= kDenseActiveWidthLimit) {
        invalid_plan("peak active width must be below " + std::to_string(kDenseActiveWidthLimit) +
                     " for dense coefficient storage");
    }
    const uint64_t total_records = static_cast<uint64_t>(num_visible_records) + num_hidden_records;
    if (total_records > std::numeric_limits<uint32_t>::max()) {
        invalid_plan("record count exceeds uint32 range");
    }
    if (final_tableau.has_value() && final_tableau->num_qubits() != num_qubits) {
        invalid_plan("final tableau width does not match the qubit count");
    }
    if (frame_width > num_qubits) {
        invalid_plan("frame width exceeds qubit count");
    }
    if (frame_width != 0 && !instrument_distributions.empty()) {
        invalid_plan("a runtime Clifford frame cannot be combined with instruments");
    }
    if (source_map.has_value() && !source_map->is_valid_for(actions.size())) {
        invalid_plan("source map does not match the action stream");
    }
    if (presampled_noise_sites.size() > std::numeric_limits<uint32_t>::max() ||
        instrument_distributions.size() > std::numeric_limits<uint32_t>::max() ||
        control_tables.size() > std::numeric_limits<uint32_t>::max()) {
        invalid_plan("noise, instrument, or control-table count exceeds uint32 range");
    }
    std::vector<uint32_t> control_table_max_entries(control_tables.size(), 0);
    for (uint32_t table_index = 0; table_index < control_tables.size(); ++table_index) {
        const PlanControlTable& table = control_tables[table_index];
        if (table.num_inputs < 1 || table.num_inputs > kMaxControlTableInputs ||
            table.entries.size() != (size_t{1} << table.num_inputs)) {
            invalid_plan("control table " + std::to_string(table_index) +
                         " has invalid input width or entry count");
        }
        control_table_max_entries[table_index] = std::ranges::max(table.entries);
    }
    const uint32_t num_noise_sites = static_cast<uint32_t>(presampled_noise_sites.size());
    const uint32_t num_instrument_sites = static_cast<uint32_t>(instrument_distributions.size());

    for (uint32_t site_index = 0; site_index < instrument_distributions.size(); ++site_index) {
        const InstrumentDistribution& distribution = instrument_distributions[site_index];
        for (uint8_t source = 0; source < 2; ++source) {
            if (!is_probability(distribution.p_fire[source])) {
                invalid_plan("instrument site " + std::to_string(site_index) +
                             " has an invalid fire probability");
            }
            double computational = 0.0;
            for (uint8_t destination = 0; destination < 2; ++destination) {
                const double probability = distribution.p_computational_dest[source][destination];
                if (!is_probability(probability)) {
                    invalid_plan("instrument site " + std::to_string(site_index) +
                                 " has an invalid destination probability");
                }
                computational += probability;
            }
            if (computational > distribution.p_fire[source] + 1e-12) {
                invalid_plan("instrument site " + std::to_string(site_index) +
                             " computational destinations exceed its fire probability");
            }
        }
    }

    std::vector<bool> bound_noise_symbols(symbols.size(), false);
    for (uint32_t site_index = 0; site_index < presampled_noise_sites.size(); ++site_index) {
        const PresampledNoiseSite& site = presampled_noise_sites[site_index];
        if (!is_probability(site.total_probability)) {
            invalid_plan("noise site " + std::to_string(site_index) +
                         " has an invalid total probability");
        }
        double total_probability = 0.0;
        for (const PresampledNoiseOutcome& outcome : site.outcomes) {
            const uint32_t symbol_index = index(outcome.symbol);
            if (symbol_index >= symbols.size() || symbols[symbol_index] != SymbolKind::Presampled) {
                invalid_plan("noise site " + std::to_string(site_index) +
                             " references an incompatible symbol");
            }
            if (bound_noise_symbols[symbol_index]) {
                invalid_plan("presampled noise symbol s" + std::to_string(symbol_index) +
                             " is bound more than once");
            }
            if (!is_probability(outcome.probability) || outcome.probability == 0.0) {
                invalid_plan("noise site " + std::to_string(site_index) +
                             " has a nonpositive outcome probability");
            }
            bound_noise_symbols[symbol_index] = true;
            total_probability += outcome.probability;
        }
        if (!is_finite_robust(total_probability) || total_probability > 1.0 + 1e-12) {
            invalid_plan("noise site " + std::to_string(site_index) +
                         " outcome probabilities exceed one");
        }
        if (((site.total_probability == 0.0) != (total_probability == 0.0)) ||
            std::abs(total_probability - site.total_probability) > 1e-12) {
            invalid_plan("noise site " + std::to_string(site_index) +
                         " total probability disagrees with its outcomes");
        }
    }

    std::vector<std::optional<uint32_t>> actual_definitions(symbols.size());
    for (uint32_t action_index = 0; action_index < actions.size(); ++action_index) {
        for_each_defined_symbol(actions[action_index].action, [&](SymbolId symbol) {
            const uint32_t symbol_index = index(symbol);
            if (symbol_index >= symbols.size()) {
                invalid_plan("action " + std::to_string(action_index) + " defines symbol s" +
                             std::to_string(symbol_index) + " out of range");
            }
            if (actual_definitions[symbol_index].has_value()) {
                invalid_plan("symbol s" + std::to_string(symbol_index) +
                             " is defined more than once");
            }
            actual_definitions[symbol_index] = action_index;
        });
    }

    for (uint32_t symbol_index = 0; symbol_index < symbols.size(); ++symbol_index) {
        const SymbolKind kind = symbols[symbol_index];
        if (!is_recognized_symbol_kind(kind)) {
            invalid_plan("symbol s" + std::to_string(symbol_index) + " has an unrecognized kind");
        }
        if (kind == SymbolKind::Unused) {
            if (actual_definitions[symbol_index].has_value()) {
                invalid_plan("unused symbol s" + std::to_string(symbol_index) +
                             " must not have a definition");
            }
            continue;
        }
        if (kind == SymbolKind::Presampled) {
            if (actual_definitions[symbol_index].has_value()) {
                invalid_plan("presampled symbol s" + std::to_string(symbol_index) +
                             " must be presampled");
            }
            continue;
        }
        if (!actual_definitions[symbol_index].has_value()) {
            invalid_plan("symbol s" + std::to_string(symbol_index) + " has no defining action");
        }
        const SamplingAction& action = actions[*actual_definitions[symbol_index]].action;
        if (kind == SymbolKind::Branch && !std::holds_alternative<MeasureActivePauli>(action) &&
            !std::holds_alternative<MeasureDormantRandom>(action) &&
            !std::holds_alternative<MeasureFramePauli>(action)) {
            invalid_plan("branch symbol s" + std::to_string(symbol_index) +
                         " must be defined by a measurement");
        }
        if (kind == SymbolKind::Derived && !std::holds_alternative<DefineSymbol>(action)) {
            invalid_plan("derived symbol s" + std::to_string(symbol_index) +
                         " must be defined by DefineSymbol");
        }
        if (kind == SymbolKind::Readout && !std::holds_alternative<ApplyReadoutNoise>(action)) {
            invalid_plan("readout symbol s" + std::to_string(symbol_index) +
                         " must be defined by ApplyReadoutNoise");
        }
        if (kind == SymbolKind::Instrument && !std::holds_alternative<ApplyInstrument>(action)) {
            invalid_plan("instrument symbol s" + std::to_string(symbol_index) +
                         " must be defined by ApplyInstrument");
        }
        if (kind == SymbolKind::ControlTable &&
            !std::holds_alternative<LookupControlTable>(action)) {
            invalid_plan("control-table symbol s" + std::to_string(symbol_index) +
                         " must be defined by LookupControlTable");
        }
    }

    uint32_t active_width = initial_active_width;
    uint32_t observed_peak = active_width;
    std::unordered_set<uint32_t> written_records;
    std::unordered_set<uint32_t> written_detectors;
    std::unordered_set<uint32_t> written_observables;
    std::unordered_set<uint32_t> written_exp_vals;
    std::vector<const AffineBool*> record_values(total_records, nullptr);
    std::vector<std::optional<AffineBool>> derived_record_values(total_records);
    uint32_t observed_instruments = 0;
    uint32_t observed_instrument_boundaries = 0;
    uint32_t previous_noise_boundary = 0;
    uint32_t previous_symbol_boundary = 0;
    // Set by a frame action and cleared when the frame retires. While it is
    // set, actions cannot address coefficient coordinates directly, because
    // each shot's frame decides where they are.
    bool frame_live = false;
    bool frame_used = false;
    // Leading coordinates the frame has used so far: the active ones when it
    // started and every coordinate a frame Pauli has named. A shot's active
    // coordinates stay inside this set.
    uint32_t frame_extent = 0;
    const auto require_static_coordinates = [&](uint32_t action_index) {
        if (frame_live) {
            invalid_plan("action " + std::to_string(action_index) +
                         " addresses active coordinates after the runtime Clifford frame starts");
        }
    };
    const auto enter_frame = [&](const FramePauli& pauli, uint32_t active_before,
                                 uint32_t action_index) {
        if (frame_width == 0 || active_before > frame_width) {
            invalid_plan("action " + std::to_string(action_index) +
                         " needs a runtime Clifford frame covering every active coordinate");
        }
        validate_frame_pauli(pauli, frame_width, action_index);
        frame_live = true;
        frame_used = true;
        frame_extent = std::max(frame_extent, active_before);
        for (size_t word = pauli.x.size(); word-- > 0;) {
            if (const uint64_t bits = pauli.x[word] | pauli.z[word]; bits != 0) {
                frame_extent =
                    std::max(frame_extent, static_cast<uint32_t>(64 * word + std::bit_width(bits)));
                break;
            }
        }
    };
    written_records.reserve(std::min<size_t>(
        actions.size(), static_cast<uint64_t>(num_visible_records) + num_hidden_records));
    for (uint32_t action_index = 0; action_index < actions.size(); ++action_index) {
        const PlannedAction& planned = actions[action_index];
        if (planned.active_before != active_width || planned.active_before > num_qubits ||
            planned.active_after > num_qubits) {
            invalid_plan("action " + std::to_string(action_index) +
                         " breaks the active-width chain");
        }
        const uint32_t action_max_width = std::max(planned.active_before, planned.active_after);
        if (action_max_width >= kDenseActiveWidthLimit) {
            invalid_plan("action " + std::to_string(action_index) + " reaches active width " +
                         std::to_string(action_max_width) +
                         ", but dense storage requires widths below " +
                         std::to_string(kDenseActiveWidthLimit));
        }

        if (final_tableau.has_value() &&
            !std::holds_alternative<RotateActivePauli>(planned.action) &&
            !std::holds_alternative<PromoteDormantRotation>(planned.action) &&
            !std::holds_alternative<WriteExpectationValue>(planned.action)) {
            invalid_plan("final tableau is retained for a nonunitary action stream");
        }
        std::visit(
            [&](const auto& typed) {
                using T = std::decay_t<decltype(typed)>;
                if constexpr (std::is_same_v<T, RotateActivePauli>) {
                    require_static_coordinates(action_index);
                    if (planned.active_after != planned.active_before) {
                        invalid_plan("active rotation changes active width");
                    }
                    validate_pauli(typed.pauli, planned.active_before, action_index);
                    if (typed.pauli.is_identity()) {
                        invalid_plan("active rotation Pauli is identity");
                    }
                    if (!is_finite_robust(typed.half_turns)) {
                        invalid_plan("active rotation angle is not finite");
                    }
                    validate_expression(*this, actual_definitions, typed.sign, action_index);
                } else if constexpr (std::is_same_v<T, PromoteDormantRotation>) {
                    require_static_coordinates(action_index);
                    if (planned.active_after != planned.active_before + 1) {
                        invalid_plan("dormant promotion has an invalid width");
                    }
                    if (!is_finite_robust(typed.half_turns)) {
                        invalid_plan("dormant promotion angle is not finite");
                    }
                    validate_expression(*this, actual_definitions, typed.sign, action_index);
                } else if constexpr (std::is_same_v<T, MeasureActivePauli>) {
                    require_static_coordinates(action_index);
                    if (planned.active_before == 0 ||
                        planned.active_after + 1 != planned.active_before ||
                        typed.active_pivot >= planned.active_before) {
                        invalid_plan("active measurement has an invalid width or pivot");
                    }
                    validate_pauli(typed.pauli, planned.active_before, action_index);
                    if (typed.pauli.is_identity()) {
                        invalid_plan("active measurement Pauli is identity");
                    }
                    validate_measurement_pivot(typed, action_index);
                    validate_measurement_outcome(*this, actual_definitions, typed.outcome,
                                                 typed.branch, action_index);
                    validate_record(*this, typed.record, action_index, written_records);
                    record_values[index(typed.record)] = &typed.outcome;
                } else if constexpr (std::is_same_v<T, MeasureDormantRandom>) {
                    if (planned.active_after != planned.active_before ||
                        typed.dormant_pivot < planned.active_before ||
                        typed.dormant_pivot >= num_qubits || typed.dormant_pivot < frame_extent) {
                        invalid_plan("dormant measurement has an invalid width or pivot");
                    }
                    validate_measurement_outcome(*this, actual_definitions, typed.outcome,
                                                 typed.branch, action_index);
                    validate_record(*this, typed.record, action_index, written_records);
                    record_values[index(typed.record)] = &typed.outcome;
                } else if constexpr (std::is_same_v<T, RecordClassical>) {
                    if (planned.active_after != planned.active_before) {
                        invalid_plan("classical record changes active width");
                    }
                    validate_expression(*this, actual_definitions, typed.outcome, action_index);
                    validate_record(*this, typed.record, action_index, written_records);
                    record_values[index(typed.record)] = &typed.outcome;
                } else if constexpr (std::is_same_v<T, DefineSymbol>) {
                    if (planned.active_after != planned.active_before) {
                        invalid_plan("symbol definition changes active width");
                    }
                    validate_expression(*this, actual_definitions, typed.value, action_index);
                } else if constexpr (std::is_same_v<T, LookupControlTable>) {
                    if (planned.active_after != planned.active_before) {
                        invalid_plan("control table lookup changes active width");
                    }
                    const uint32_t table_index = index(typed.table);
                    if (table_index >= control_tables.size()) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " references control table out of range");
                    }
                    const PlanControlTable& table = control_tables[table_index];
                    if (typed.inputs.size() != table.num_inputs) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " control table input count disagrees with table");
                    }
                    if (typed.outputs.empty() || typed.outputs.size() > kMaxControlTableOutputs ||
                        typed.outputs.size() != typed.records.size()) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " control table has invalid output or record count");
                    }
                    if (static_cast<size_t>(std::bit_width(
                            control_table_max_entries[table_index])) > typed.outputs.size()) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " control table entry exceeds output bit count");
                    }
                    for (const AffineBool& input : typed.inputs) {
                        validate_expression(*this, actual_definitions, input, action_index);
                    }
                    for (size_t j = 0; j < typed.outputs.size(); ++j) {
                        if (symbols[index(typed.outputs[j])] != SymbolKind::ControlTable) {
                            invalid_plan("action " + std::to_string(action_index) +
                                         " control table output symbol has incompatible kind");
                        }
                        validate_record(*this, typed.records[j], action_index, written_records);
                        const uint32_t record_index = index(typed.records[j]);
                        derived_record_values[record_index] = AffineBool::symbol(typed.outputs[j]);
                        record_values[record_index] = &*derived_record_values[record_index];
                    }
                } else if constexpr (std::is_same_v<T, ApplyReadoutNoise>) {
                    if (planned.active_after != planned.active_before ||
                        !is_probability(typed.prob_zero_to_one) ||
                        !is_probability(typed.prob_one_to_zero)) {
                        invalid_plan("readout noise has invalid width or probabilities");
                    }
                    validate_expression(*this, actual_definitions, typed.source, action_index);
                    validate_written_record(*this, typed.record, action_index, written_records);
                    const uint32_t record_index = index(typed.record);
                    if (record_values[record_index] == nullptr ||
                        *record_values[record_index] != typed.source) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " readout source disagrees with the current record value");
                    }
                    derived_record_values[record_index] =
                        typed.source ^ AffineBool::symbol(typed.flip);
                    record_values[record_index] = &*derived_record_values[record_index];
                } else if constexpr (std::is_same_v<T, WriteDetector>) {
                    if (planned.active_after != planned.active_before ||
                        index(typed.detector) >= num_detectors ||
                        !written_detectors.insert(index(typed.detector)).second) {
                        invalid_plan("detector write has invalid width or slot");
                    }
                    validate_record_parity(*this, typed.outcome, action_index, written_records);
                } else if constexpr (std::is_same_v<T, WriteObservable>) {
                    if (planned.active_after != planned.active_before ||
                        index(typed.observable) >= num_observables ||
                        !written_observables.insert(index(typed.observable)).second) {
                        invalid_plan("observable write has invalid width or slot");
                    }
                    validate_observable_value(*this, typed.outcome, actual_definitions,
                                              action_index, written_records);
                } else if constexpr (std::is_same_v<T, WriteExpectationValue>) {
                    if (typed.active.has_value() && !typed.active->projection.is_identity()) {
                        require_static_coordinates(action_index);
                    }
                    if (planned.active_after != planned.active_before ||
                        index(typed.exp_val) >= num_exp_vals ||
                        !written_exp_vals.insert(index(typed.exp_val)).second) {
                        invalid_plan("expectation write has invalid width or slot");
                    }
                    if (typed.active.has_value()) {
                        validate_pauli(typed.active->projection, planned.active_before,
                                       action_index);
                        validate_expression(*this, actual_definitions, typed.active->sign,
                                            action_index);
                    }
                } else if constexpr (std::is_same_v<T, ApplyInstrument>) {
                    if (index(typed.site) != observed_instruments ||
                        index(typed.site) >= num_instrument_sites) {
                        invalid_plan("instrument action has an invalid or out-of-order site id");
                    }
                    const bool width_unchanged = planned.active_after == planned.active_before;
                    if (!is_recognized_instrument_mode(typed.mode)) {
                        invalid_plan("instrument action has an unrecognized mode");
                    }
                    switch (typed.mode) {
                        case InstrumentMode::Classical:
                            if (!width_unchanged || !typed.source.is_identity()) {
                                invalid_plan("classical instrument has invalid width or source");
                            }
                            break;
                        case InstrumentMode::Active:
                            if (!width_unchanged || typed.source.is_identity()) {
                                invalid_plan("active instrument has invalid width or source");
                            }
                            validate_pauli(typed.source, planned.active_before, action_index);
                            break;
                        case InstrumentMode::Activate:
                            if (planned.active_after != planned.active_before + 1 ||
                                typed.source.is_identity()) {
                                invalid_plan("activating instrument has invalid width or source");
                            }
                            validate_pauli(typed.source, planned.active_after, action_index);
                            break;
                        case InstrumentMode::DormantTrap:
                            if (!width_unchanged || !typed.source.is_identity() ||
                                typed.destination_flip.has_value() || typed.sign != AffineBool{}) {
                                invalid_plan("dormant trap instrument has incompatible fields");
                            }
                            break;
                    }
                    if (typed.mode != InstrumentMode::DormantTrap &&
                        !typed.destination_flip.has_value()) {
                        invalid_plan("in-line instrument omits its destination-flip symbol");
                    }
                    validate_expression(*this, actual_definitions, typed.sign, action_index);
                    ++observed_instruments;
                } else if constexpr (std::is_same_v<T, InstrumentBoundary>) {
                    if (planned.active_after != planned.active_before ||
                        index(typed.site) >= num_instrument_sites ||
                        typed.next_noise_site > num_noise_sites ||
                        typed.next_noise_site < previous_noise_boundary || action_index == 0 ||
                        index(typed.site) != observed_instrument_boundaries ||
                        typed.symbol_prefix_size > symbols.size() ||
                        typed.symbol_prefix_size < previous_symbol_boundary) {
                        invalid_plan("instrument boundary has an invalid width or site id");
                    }
                    const auto* instrument =
                        std::get_if<ApplyInstrument>(&actions[action_index - 1].action);
                    if (instrument == nullptr || instrument->site != typed.site) {
                        invalid_plan("instrument boundary must immediately follow its action");
                    }
                    previous_noise_boundary = typed.next_noise_site;
                    previous_symbol_boundary = typed.symbol_prefix_size;
                    ++observed_instrument_boundaries;
                } else if constexpr (std::is_same_v<T, ApplyConditionalClifford>) {
                    enter_frame(typed.pauli, planned.active_before, action_index);
                    if (planned.active_after != planned.active_before ||
                        typed.rotation == CliffordRotation::IDENTITY ||
                        static_cast<uint8_t>(typed.rotation) > 3) {
                        invalid_plan("conditional Clifford has an invalid width or rotation");
                    }
                    validate_expression(*this, actual_definitions, typed.condition, action_index);
                } else if constexpr (std::is_same_v<T, RotateFramePauli>) {
                    enter_frame(typed.pauli, planned.active_before, action_index);
                    // The rotation can promote one coordinate the frame already
                    // uses. The bound stops below the dense-state limit, which
                    // the executor enforces on the widths shots reach.
                    if (planned.active_after < std::min({planned.active_before + 1, frame_extent,
                                                         kDenseActiveWidthLimit - 1}) ||
                        planned.active_after > frame_width) {
                        invalid_plan("frame rotation has an invalid width bound");
                    }
                    if (!is_finite_robust(typed.half_turns)) {
                        invalid_plan("frame rotation angle is not finite");
                    }
                    validate_expression(*this, actual_definitions, typed.sign, action_index);
                    validate_expression(*this, actual_definitions, typed.condition, action_index);
                } else if constexpr (std::is_same_v<T, MeasureFramePauli>) {
                    enter_frame(typed.pauli, planned.active_before, action_index);
                    if (planned.active_after != planned.active_before) {
                        invalid_plan("frame measurement changes the active-width bound");
                    }
                    validate_measurement_outcome(*this, actual_definitions, typed.outcome,
                                                 typed.branch, action_index);
                    validate_record(*this, typed.record, action_index, written_records);
                    record_values[index(typed.record)] = &typed.outcome;
                } else if constexpr (std::is_same_v<T, WriteFrameExpectationValue>) {
                    enter_frame(typed.pauli, planned.active_before, action_index);
                    if (planned.active_after != planned.active_before ||
                        index(typed.exp_val) >= num_exp_vals ||
                        !written_exp_vals.insert(index(typed.exp_val)).second) {
                        invalid_plan("frame expectation write has invalid width or slot");
                    }
                    validate_expression(*this, actual_definitions, typed.sign, action_index);
                } else if constexpr (std::is_same_v<T, RetireFrame>) {
                    if (!frame_live) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " retires a runtime Clifford frame that is not live");
                    }
                    if (planned.active_after != 0) {
                        invalid_plan("frame retirement leaves active coordinates");
                    }
                    frame_live = false;
                    frame_extent = 0;
                } else if constexpr (std::is_same_v<T, ReleaseFrameCoordinate>) {
                    if (!frame_live) {
                        invalid_plan("action " + std::to_string(action_index) +
                                     " releases a coordinate of a runtime Clifford frame that "
                                     "is not live");
                    }
                    validate_frame_pauli(typed.pauli, frame_width, action_index);
                    const auto has = [&](const std::vector<uint64_t>& mask, uint32_t q) {
                        return ((mask[q / 64] >> (q % 64)) & 1U) != 0;
                    };
                    // The release drops the last coordinate, so none the
                    // frame has used may lie past it.
                    bool inside = typed.width != 0 && typed.width <= frame_width &&
                                  typed.width >= frame_extent && typed.pivot < typed.width;
                    for (uint32_t q = typed.width; inside && q < frame_width; ++q) {
                        inside = !has(typed.pauli.x, q) && !has(typed.pauli.z, q);
                    }
                    // The frame pairs the stabilizer with Z on the pivot, or
                    // with X there when the stabilizer is diagonal, and the
                    // two must anticommute.
                    const bool diagonal =
                        std::ranges::all_of(typed.pauli.x, [](uint64_t word) { return word == 0; });
                    if (!inside || !has(diagonal ? typed.pauli.z : typed.pauli.x, typed.pivot)) {
                        invalid_plan("frame release has an invalid stabilizer, pivot, or width");
                    }
                    // The released coordinate is dormant in every shot.
                    if (planned.active_after != std::min(planned.active_before, typed.width - 1)) {
                        invalid_plan("frame release has an invalid width bound");
                    }
                    frame_extent = typed.width - 1;
                } else {
                    static_assert(kAlwaysFalse<T>, "Unhandled SamplingAction alternative");
                }
            },
            planned.action);

        active_width = planned.active_after;
        observed_peak = std::max(observed_peak, active_width);
    }
    if (observed_peak != peak_active_width) {
        invalid_plan("declared peak active width does not match the action stream");
    }
    if (frame_used != (frame_width != 0)) {
        invalid_plan("declared frame width does not match the action stream");
    }
    if (written_records.size() != total_records) {
        invalid_plan("declared record count does not match the action stream");
    }
    if (written_detectors.size() != num_detectors ||
        written_observables.size() != num_observables || written_exp_vals.size() != num_exp_vals) {
        invalid_plan(
            "declared detector, observable, or expectation count does not match the action stream");
    }
    if (observed_instruments != num_instrument_sites ||
        observed_instrument_boundaries != num_instrument_sites) {
        invalid_plan("declared instrument count does not match the action stream");
    }
}

}  // namespace clifft::sampling
