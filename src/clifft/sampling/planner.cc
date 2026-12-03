#include "clifft/sampling/planner.h"

#include "clifft/optimizer/phase_region.h"
#include "clifft/optimizer/stabilizer_basis.h"
#include "clifft/sampling/planner_frame.h"
#include "clifft/util/hir_introspection.h"
#include "clifft/util/numeric.h"
#include "clifft/util/symplectic.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clifft::sampling {

namespace {

using Pauli = internal::PlannerPauli;
using Tableau = internal::PlannerTableau;
using internal::CoordinateFrame;
using internal::PackedParity;
using internal::SymbolicPauliFrame;

struct ResolvedPauli {
    Pauli body;
    AffineBool sign;
};

ResolvedPauli resolve_pauli(MaskView initial_x, MaskView initial_z, const AffineBool& initial_sign,
                            CoordinateFrame& coordinates, SymbolicPauliFrame& symbolic_frame) {
    AffineBool sign = initial_sign;
    sign ^= symbolic_frame.sign_for(initial_x, initial_z);
    Pauli body = coordinates.to_current(initial_x, initial_z);
    sign ^= body.sign();
    body.set_sign(false);
    return ResolvedPauli{std::move(body), std::move(sign)};
}

std::optional<uint32_t> first_x_at_or_above(const Pauli& pauli, uint32_t begin) {
    const uint32_t n = pauli.num_qubits();
    if (begin >= n) {
        return std::nullopt;
    }
    const MaskView x = pauli.x();
    const uint32_t num_words = x.num_words();
    const uint32_t last_bits = n % 64;
    const uint64_t last_mask = last_bits == 0 ? ~uint64_t{0} : (uint64_t{1} << last_bits) - 1;
    for (uint32_t w = begin / 64; w < num_words; ++w) {
        uint64_t word = x.words[w];
        if (w == begin / 64) {
            word &= ~uint64_t{0} << (begin % 64);
        }
        if (w + 1 == num_words) {
            word &= last_mask;
        }
        if (word != 0) {
            return 64 * w + std::countr_zero(word);
        }
    }
    return std::nullopt;
}

std::optional<uint32_t> last_x_below(const Pauli& pauli, uint32_t end) {
    assert(end <= pauli.num_qubits());
    if (end == 0) {
        return std::nullopt;
    }
    const MaskView x = pauli.x();
    for (uint32_t w = (end - 1) / 64 + 1; w-- > 0;) {
        uint64_t word = x.words[w];
        if (64 * (w + 1) > end && end % 64 != 0) {
            word &= (uint64_t{1} << (end % 64)) - 1;
        }
        if (word != 0) {
            return 64 * w + 63 - std::countl_zero(word);
        }
    }
    return std::nullopt;
}

std::optional<uint32_t> first_z_below(const Pauli& pauli, uint32_t end) {
    assert(end <= pauli.num_qubits());
    if (end == 0) {
        return std::nullopt;
    }
    const MaskView z = pauli.z();
    for (uint32_t w = 0; 64 * w < end; ++w) {
        uint64_t word = z.words[w];
        if (64 * (w + 1) > end && end % 64 != 0) {
            word &= (uint64_t{1} << (end % 64)) - 1;
        }
        if (word != 0) {
            return 64 * w + std::countr_zero(word);
        }
    }
    return std::nullopt;
}

ActivePauli active_projection(const Pauli& pauli, uint32_t active_width) {
    assert(active_width < kDenseActiveWidthLimit);
    if (active_width == 0) {
        return {};
    }
    const uint64_t mask = (uint64_t{1} << active_width) - 1;
    return ActivePauli{pauli.x().words[0] & mask, pauli.z().words[0] & mask};
}

SymbolId reserve_symbol(SamplingPlan& plan) {
    const SymbolId symbol{static_cast<uint32_t>(plan.symbols.size())};
    plan.symbols.emplace_back();
    return symbol;
}

std::span<const uint32_t> source_lines_for(const HirModule& hir, size_t operation_index) {
    assert(hir.source_map.size() == hir.ops.size() &&
           "retained HIR provenance must remain parallel to operations");
    return hir.source_map[operation_index];
}

void append_action(SamplingPlan& plan, PlannedAction action,
                   std::span<const uint32_t> source_lines) {
    plan.actions.push_back(std::move(action));
    if (plan.source_map.has_value()) {
        plan.source_map->append(source_lines);
    }
}

void define_symbol(SamplingPlan& plan, SymbolId symbol, SymbolKind kind) {
    SymbolKind& stored_kind = plan.symbols.at(index(symbol));
    if (stored_kind != SymbolKind::Unused) {
        throw std::logic_error("sampling planner attempted to redefine a reserved symbol");
    }
    stored_kind = kind;
}

bool option_bit(std::span<const uint8_t> values, uint32_t index) {
    return index < values.size() && values[index] != 0;
}

RecordParity make_record_parity(std::span<const uint32_t> records, bool constant) {
    std::vector<RecordSlot> slots;
    slots.reserve(records.size());
    for (uint32_t record : records) {
        slots.push_back(RecordSlot{record});
    }
    return RecordParity{constant, std::move(slots)};
}

struct ObservableRecordReference {
    uint32_t record = 0;
    uint32_t generation = 0;
};

void canonicalize_record_snapshots(std::vector<ObservableRecordReference>& references) {
    std::ranges::sort(references, [](const auto& left, const auto& right) {
        if (left.record != right.record) {
            return left.record < right.record;
        }
        return left.generation < right.generation;
    });
    size_t output = 0;
    for (size_t begin = 0; begin < references.size();) {
        size_t end = begin + 1;
        while (end < references.size() && references[end].record == references[begin].record &&
               references[end].generation == references[begin].generation) {
            ++end;
        }
        if ((end - begin) % 2 != 0) {
            references[output++] = references[begin];
        }
        begin = end;
    }
    references.resize(output);
}

struct PlanningRecord {
    // The record as actions write it. It may name earlier parities through
    // derived symbols.
    std::optional<AffineBool> value;
    // The same value over HIR symbols alone, held until its last reader:
    // frame feedback, a conditioned gate or a parity record.
    std::optional<PackedParity> expanded;
    uint32_t generation = 0;
    // An observable read the current generation.
    bool snapshot_taken = false;
};

struct PendingObservable {
    std::vector<ObservableRecordReference> record_snapshots;
    std::vector<uint32_t> source_lines;
};

// Only rotations and measurements may change their position relative to noise.
void validate_logical_noise_prefix(const HirModule& hir) {
    if (!hir.has_logical_noise_prefix()) {
        return;
    }
    const auto num_noise_sites = static_cast<uint32_t>(hir.noise_sites.size());
    uint32_t schedule_count = 0;
    for (size_t i = 0; i < hir.ops.size(); ++i) {
        const HeisenbergOp& op = hir.ops[i];
        const uint32_t entry = hir.logical_noise_prefix[i];
        if (entry > num_noise_sites) {
            throw std::invalid_argument("sampling planner logical noise prefix at operation " +
                                        std::to_string(i) + " exceeds the noise site count");
        }
        const OpType type = op.op_type();
        const bool may_cross_noise =
            type == OpType::T_GATE || type == OpType::PHASE_ROTATION || type == OpType::MEASURE;
        if (!may_cross_noise && entry != schedule_count) {
            throw std::invalid_argument(
                "sampling planner logical noise prefix at operation " + std::to_string(i) +
                " must equal its schedule position for an operation that cannot move across "
                "noise");
        }
        if (type == OpType::NOISE) {
            ++schedule_count;
        }
    }
}

// Resolve noise-dependent signs without exposing optional HIR metadata to
// the planning loop. Symbol bases also allow references to later noise sites.
class NoiseSigns {
  public:
    explicit NoiseSigns(const HirModule& hir) : hir_(hir) {
        validate_logical_noise_prefix(hir);
        if (hir.has_logical_noise_prefix()) {
            symbol_bases_.resize(hir.noise_sites.size());
        }
    }

    void record_symbols(uint32_t site, uint32_t first_symbol) {
        if (!symbol_bases_.empty()) {
            symbol_bases_[site] = first_symbol;
        }
    }

    void check_symbols([[maybe_unused]] uint32_t site, [[maybe_unused]] size_t first_symbol) const {
        assert((symbol_bases_.empty() || symbol_bases_[site] == first_symbol) &&
               "noise symbol allocation disagrees with the planning prepass");
    }

    // Moving a Z rotation across an X error reverses its angle if the error
    // fires. XOR the crossed anticommuting channels to correct either direction.
    [[nodiscard]] AffineBool sign_for(size_t operation_index, uint32_t noise_count) {
        const HeisenbergOp& op = hir_.ops[operation_index];
        AffineBool sign(hir_.sign(op));
        if (symbol_bases_.empty()) {
            return sign;
        }
        const uint32_t original_count = hir_.logical_noise_prefix[operation_index];
        if (noise_count == original_count) {
            return sign;
        }
        ensure_site_index();
        const PauliMaskView axis = hir_.mask_view(op);
        const uint32_t begin = std::min(noise_count, original_count);
        const uint32_t end = std::max(noise_count, original_count);
        candidate_sites_.clear();
        collect_sites_in_range(axis.x(), sites_with_z_, begin, end);
        collect_sites_in_range(axis.z(), sites_with_x_, begin, end);
        if (candidate_sites_.empty()) {
            return sign;
        }
        std::ranges::sort(candidate_sites_);
        const auto unique_end = std::ranges::unique(candidate_sites_).begin();
        candidate_sites_.erase(unique_end, candidate_sites_.end());

        std::vector<SymbolId> crossed_symbols;
        for (uint32_t site : candidate_sites_) {
            uint32_t local_index = 0;
            for (const NoiseChannel& channel : hir_.noise_sites[site].channels) {
                if (channel.prob == 0.0) {
                    continue;
                }
                if (anti_commute(axis, hir_.noise_channel_masks.at(channel.mask))) {
                    crossed_symbols.push_back(SymbolId{symbol_bases_[site] + local_index});
                }
                ++local_index;
            }
        }
        if (!crossed_symbols.empty()) {
            sign ^= AffineBool::from_canonical_terms(false, std::move(crossed_symbols));
        }
        return sign;
    }

  private:
    void ensure_site_index() {
        if (site_index_built_) {
            return;
        }
        site_index_built_ = true;
        sites_with_x_.resize(hir_.num_qubits);
        sites_with_z_.resize(hir_.num_qubits);
        auto record_mask = [&](SparseMaskView mask, uint32_t site,
                               std::vector<std::vector<uint32_t>>& lists) {
            mask.for_each_set_bit([&](uint32_t q) {
                if (q >= hir_.num_qubits) {
                    return;
                }
                auto& list = lists[q];
                if (list.empty() || list.back() != site) {
                    list.push_back(site);
                }
            });
        };
        for (uint32_t site = 0; site < hir_.noise_sites.size(); ++site) {
            for (const NoiseChannel& channel : hir_.noise_sites[site].channels) {
                if (channel.prob == 0.0) {
                    continue;
                }
                const PauliMaskView view = hir_.noise_channel_masks.at(channel.mask);
                record_mask(view.x(), site, sites_with_x_);
                record_mask(view.z(), site, sites_with_z_);
            }
        }
    }

    void collect_sites_in_range(SparseMaskView mask,
                                const std::vector<std::vector<uint32_t>>& lists, uint32_t begin,
                                uint32_t end) {
        mask.for_each_set_bit([&](uint32_t q) {
            if (q >= hir_.num_qubits) {
                return;
            }
            const auto& list = lists[q];
            auto it = std::ranges::lower_bound(list, begin);
            while (it != list.end() && *it < end) {
                candidate_sites_.push_back(*it);
                ++it;
            }
        });
    }

    const HirModule& hir_;
    // First symbol for each noise site's nonzero channels. Unneeded without
    // recorded positions, so ordinary planning does not allocate this table.
    std::vector<uint32_t> symbol_bases_;
    bool site_index_built_ = false;
    std::vector<std::vector<uint32_t>> sites_with_x_;
    std::vector<std::vector<uint32_t>> sites_with_z_;
    std::vector<uint32_t> candidate_sites_;
};

struct PlanningRequirements {
    uint32_t symbol_count = 0;
    bool supports_final_state_queries = true;
    std::optional<size_t> last_instrument_op;
    // For each record, the last operation that needs its value over HIR
    // symbols alone, if any does.
    std::vector<std::optional<size_t>> expanded_record_last_use;
};

bool operation_supports_final_state_queries(OpType type) {
    switch (type) {
        case OpType::T_GATE:
        case OpType::PHASE_ROTATION:
        case OpType::EXP_VAL:
            return true;
        case OpType::MEASURE:
        case OpType::CONDITIONAL_PAULI:
        case OpType::CONDITIONAL_CLIFFORD:
        case OpType::CONDITIONAL_ROTATION:
        case OpType::NOISE:
        case OpType::READOUT_NOISE:
        case OpType::INSTRUMENT:
        case OpType::DETECTOR:
        case OpType::OBSERVABLE:
        case OpType::RECORD_PARITY:
        case OpType::RECORD_TABLE:
        case OpType::NUM_OP_TYPES:
            return false;
    }
    return false;
}

PlanningRequirements inspect_planning_requirements(const HirModule& hir, NoiseSigns& noise_signs) {
    PlanningRequirements result;
    auto add = [&](size_t amount) {
        if (amount > std::numeric_limits<uint32_t>::max() - result.symbol_count) {
            throw std::length_error("sampling planner symbol count exceeds uint32 range");
        }
        result.symbol_count += static_cast<uint32_t>(amount);
    };

    uint32_t expected_noise_site = 0;
    for (size_t i = 0; i < hir.ops.size(); ++i) {
        const HeisenbergOp& op = hir.ops[i];
        result.supports_final_state_queries &= operation_supports_final_state_queries(op.op_type());
        switch (op.op_type()) {
            case OpType::MEASURE:
            case OpType::READOUT_NOISE:
                add(1);
                break;
            case OpType::INSTRUMENT:
                result.last_instrument_op = i;
                add(1);
                break;
            case OpType::NOISE: {
                const uint32_t site_index = static_cast<uint32_t>(op.noise_site_idx());
                if (site_index >= hir.noise_sites.size()) {
                    throw std::invalid_argument("sampling planner noise site is out of range");
                }
                if (site_index != expected_noise_site) {
                    throw std::invalid_argument(
                        "sampling planner noise sites are not in circuit order");
                }
                ++expected_noise_site;
                noise_signs.record_symbols(site_index, result.symbol_count);
                const NoiseSite& site = hir.noise_sites[site_index];
                add(std::ranges::count_if(site.channels, [](const NoiseChannel& channel) {
                    return channel.prob != 0.0;
                }));
                break;
            }
            case OpType::T_GATE:
            case OpType::PHASE_ROTATION:
            case OpType::EXP_VAL:
                break;
            case OpType::CONDITIONAL_PAULI:
            case OpType::CONDITIONAL_CLIFFORD:
            case OpType::DETECTOR:
            case OpType::OBSERVABLE:
            case OpType::RECORD_PARITY:
                break;
            case OpType::CONDITIONAL_ROTATION:
                if (op.conditional_rotation_angle_idx() >= hir.conditional_rotation_angles.size()) {
                    throw std::invalid_argument(
                        "sampling planner conditional rotation angle is out of range");
                }
                break;
            case OpType::RECORD_TABLE: {
                const uint32_t call_idx = op.table_call_idx();
                if (call_idx >= hir.table_calls.size()) {
                    throw std::invalid_argument(
                        "sampling planner control table call is out of range");
                }
                const ControlTableCall& call = hir.table_calls[call_idx];
                if (call.num_outputs == 0 || call.num_outputs > kMaxControlTableOutputs ||
                    call.num_outputs != op.table_num_outputs()) {
                    throw std::invalid_argument(
                        "sampling planner control table call has invalid output count");
                }
                add(call.num_outputs);
                break;
            }
            case OpType::NUM_OP_TYPES:
                throw std::invalid_argument("sampling planner does not support HIR operation " +
                                            op_type_to_str(op.op_type()) + " at index " +
                                            std::to_string(i));
        }
    }

    // Frame feedback, conditioned gates and parity records read a record over
    // HIR symbols. Walking backward meets each record's last such reader first.
    std::vector<std::optional<size_t>>& last_use = result.expanded_record_last_use;
    last_use.assign(static_cast<size_t>(hir.num_measurements) + hir.num_hidden_measurements,
                    std::nullopt);
    const auto need = [&](size_t record, size_t operation) {
        if (record < last_use.size() && !last_use[record].has_value()) {
            last_use[record] = operation;
        }
    };
    for (size_t i = hir.ops.size(); i-- > 0;) {
        const HeisenbergOp& op = hir.ops[i];
        switch (op.op_type()) {
            case OpType::CONDITIONAL_PAULI:
            case OpType::CONDITIONAL_CLIFFORD:
            case OpType::CONDITIONAL_ROTATION:
                need(static_cast<size_t>(op.controlling_meas()), i);
                break;
            case OpType::RECORD_PARITY: {
                const uint32_t targets = op.parity_target_list_idx();
                if (targets < hir.parity_targets.size()) {
                    for (uint32_t record : hir.parity_targets[targets]) {
                        need(record, i);
                    }
                }
                break;
            }
            default:
                break;
        }
    }
    return result;
}

std::vector<uint32_t> initialize_site_metadata(const HirModule& hir, SamplingPlan& plan) {
    plan.presampled_noise_sites.resize(hir.noise_sites.size());
    for (uint32_t site = 0; site < hir.noise_sites.size(); ++site) {
        plan.presampled_noise_sites[site].source_site = site;
        plan.presampled_noise_sites[site].total_probability =
            hir.noise_sites[site].total_probability;
    }
    plan.instrument_distributions.reserve(hir.instrument_sites.size());
    for (uint32_t site = 0; site < hir.instrument_sites.size(); ++site) {
        const InstrumentProbabilities& probabilities = hir.instrument_sites[site].probabilities;
        InstrumentDistribution distribution;
        for (uint8_t source = 0; source < 2; ++source) {
            distribution.p_fire[source] = probabilities.p_fire[source];
            for (uint8_t destination = 0; destination < 2; ++destination) {
                distribution.p_computational_dest[source][destination] =
                    probabilities.p_computational_dest[source][destination];
            }
        }
        plan.instrument_distributions.push_back(distribution);
    }
    plan.control_tables.reserve(hir.control_tables.size());
    std::vector<uint32_t> control_table_max_entries;
    control_table_max_entries.reserve(hir.control_tables.size());
    for (const ControlTable& table : hir.control_tables) {
        if (table.num_inputs < 1 || table.num_inputs > kMaxControlTableInputs ||
            table.entries.size() != (size_t{1} << table.num_inputs)) {
            throw std::invalid_argument(
                "sampling planner control table has invalid input width or entry count");
        }
        control_table_max_entries.push_back(std::ranges::max(table.entries));
        plan.control_tables.push_back(PlanControlTable{
            .num_inputs = table.num_inputs,
            .entries = table.entries,
        });
    }
    return control_table_max_entries;
}

// A parity with at most this many terms is always written in full, so plans
// for short circuits keep the expressions they had without derived symbols.
constexpr size_t kMinReferencedParityTerms = 1024;

// A classical record parity with more terms than this is named by one derived
// symbol so chained parities store a bounded term count per link.
constexpr size_t kMaxInlineRecordTerms = 16;

// Allocates derived symbols after the HIR symbol range and writes long sign
// parities relative to the previous parity read for the same Pauli.
//
// A repeated measurement on unreset qubits reads the same Pauli each round,
// and its sign differs from the previous one by the faults and outcomes since.
// With S the name of the previous sign, the new sign is written as S plus the
// changed terms when that is shorter than the full parity:
//
//   round k:    DefineSymbol s9 = s7 ^ n41 ^ n42
//               MeasureActivePauli outcome = s9 ^ b12
//
// The symbolic frame is never rewritten, so every planning decision reads the
// same parities with or without this encoding. Derived symbols appear only in
// the expressions that actions store.
class DerivedSymbolEmitter {
  public:
    DerivedSymbolEmitter(SamplingPlan& plan, uint32_t base_symbol_count)
        : plan_(plan), base_symbol_count_(base_symbol_count) {}

    // A continuation replays symbols below its boundary, and derived symbols
    // lie above every boundary, so they are used only after the last one.
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] uint32_t count() const noexcept { return num_derived_; }

    [[nodiscard]] SymbolId emit(AffineBool value, uint32_t active_width,
                                std::span<const uint32_t> source_lines) {
        if (num_derived_ == std::numeric_limits<uint32_t>::max() - base_symbol_count_) {
            throw std::length_error("sampling planner symbol count exceeds uint32 range");
        }
        const SymbolId symbol{base_symbol_count_ + num_derived_++};
        append_action(
            plan_,
            PlannedAction{active_width, active_width, DefineSymbol{symbol, std::move(value)}},
            source_lines);
        return symbol;
    }

    // Returns the parity as an action should store it: in full, or as the
    // name of the previous parity for this Pauli plus the terms that changed.
    [[nodiscard]] AffineBool shorten(MaskView pauli_x, MaskView pauli_z, const PackedParity& parity,
                                     uint32_t active_width,
                                     std::span<const uint32_t> source_lines) {
        const size_t num_terms = parity.num_terms();
        if (!enabled_ || num_terms <= kMinReferencedParityTerms) {
            return parity.to_affine();
        }
        key_.clear();
        key_.insert(key_.end(), pauli_x.words.begin(), pauli_x.words.end());
        key_.insert(key_.end(), pauli_z.words.begin(), pauli_z.words.end());
        const auto [entry, inserted] = previous_.try_emplace(key_);
        PreviousParity& previous = entry->second;
        if (!inserted) {
            const PackedParity changed = parity ^ previous.parity;
            // A reference stores the changed terms and the previous name in a
            // definition, and the new name in the action.
            if (changed.num_terms() + 2 < num_terms) {
                if (!previous.name.has_value()) {
                    // The earlier action keeps its full parity; naming it now
                    // repeats those terms once.
                    previous.name = emit(AffineBool::from_canonical_terms(
                                             false, previous.parity.to_affine().terms()),
                                         active_width, source_lines);
                }
                if (changed.has_terms()) {
                    previous.name = emit(
                        AffineBool::symbol(*previous.name) ^
                            AffineBool::from_canonical_terms(false, changed.to_affine().terms()),
                        active_width, source_lines);
                }
                previous.parity.assign(parity);
                return AffineBool::symbol(*previous.name) ^ parity.constant();
            }
        }
        previous.parity.assign(parity);
        previous.name.reset();
        return parity.to_affine();
    }

    [[nodiscard]] AffineBool shorten(MaskView pauli_x, MaskView pauli_z, AffineBool parity,
                                     uint32_t active_width,
                                     std::span<const uint32_t> source_lines) {
        if (!enabled_ || parity.terms().size() <= kMinReferencedParityTerms) {
            return parity;
        }
        return shorten(pauli_x, pauli_z, PackedParity(parity), active_width, source_lines);
    }

  private:
    struct PreviousParity {
        // The parity at the last read of this Pauli.
        PackedParity parity;
        // The derived symbol holding that parity's symbols, once a later read
        // referred to it.
        std::optional<SymbolId> name;
    };

    struct MaskHash {
        [[nodiscard]] size_t operator()(const std::vector<uint64_t>& words) const noexcept {
            // 64-bit FNV-1a over the mask words.
            uint64_t hash = 0xcbf29ce484222325ULL;
            for (uint64_t word : words) {
                hash ^= word;
                hash *= 0x100000001b3ULL;
            }
            return static_cast<size_t>(hash);
        }
    };

    SamplingPlan& plan_;
    uint32_t base_symbol_count_ = 0;
    uint32_t num_derived_ = 0;
    bool enabled_ = true;
    std::vector<uint64_t> key_;
    std::unordered_map<std::vector<uint64_t>, PreviousParity, MaskHash> previous_;
};

// Emits a rotation about a Pauli already resolved into current coordinates and
// returns whether it promoted a dormant coordinate.
bool emit_rotation(ResolvedPauli resolved, std::optional<uint32_t> dormant_pivot, double half_turns,
                   SamplingPlan& plan, uint32_t& active_width, CoordinateFrame& coordinates,
                   std::span<const uint32_t> source_lines) {
    if (!dormant_pivot.has_value()) {
        const ActivePauli active = active_projection(resolved.body, active_width);
        if (active.is_identity()) {
            return false;
        }
        append_action(
            plan,
            PlannedAction{active_width, active_width,
                          RotateActivePauli{active, half_turns, std::move(resolved.sign)}},
            source_lines);
        return false;
    }

    if (active_width + 1 >= kDenseActiveWidthLimit) {
        throw std::overflow_error(
            "sampling planner active width would reach " + std::to_string(active_width + 1) +
            ", but the dense-state limit is " + std::to_string(kDenseActiveWidthLimit));
    }

    coordinates.promote_dormant(resolved.body, active_width, *dormant_pivot);
    append_action(plan,
                  PlannedAction{active_width, active_width + 1,
                                PromoteDormantRotation{half_turns, std::move(resolved.sign)}},
                  source_lines);
    ++active_width;
    plan.peak_active_width = std::max(plan.peak_active_width, active_width);
    return true;
}

bool process_rotation(MaskView body_x, MaskView body_z, double half_turns, const AffineBool& sign,
                      SamplingPlan& plan, uint32_t& active_width, CoordinateFrame& coordinates,
                      SymbolicPauliFrame& symbolic_frame, DerivedSymbolEmitter& derived,
                      std::span<const uint32_t> source_lines) {
    ResolvedPauli resolved = resolve_pauli(body_x, body_z, sign, coordinates, symbolic_frame);
    const std::optional<uint32_t> dormant_pivot = first_x_at_or_above(resolved.body, active_width);
    if (dormant_pivot.has_value() && !resolved.sign.terms().empty()) {
        // Z on a dormant |0> coordinate stabilizes the state and anticommutes
        // with the promoted Pauli, so the symbolic sign moves into the Pauli
        // frame as Z on the pivot instead of branching the promotion.
        const bool constant = resolved.sign.constant();
        if (constant) {
            resolved.sign ^= true;
        }
        const PauliStringView stabilizer =
            coordinates.current_to_initial().z_output(*dormant_pivot);
        symbolic_frame.apply(stabilizer.x(), stabilizer.z(), resolved.sign);
        resolved.sign = AffineBool(constant);
    }
    if (!dormant_pivot.has_value() &&
        !active_projection(resolved.body, active_width).is_identity()) {
        resolved.sign =
            derived.shorten(body_x, body_z, std::move(resolved.sign), active_width, source_lines);
    }
    return emit_rotation(std::move(resolved), dormant_pivot, half_turns, plan, active_width,
                         coordinates, source_lines);
}

// Measures a resolved Pauli with X support on a dormant |0> coordinate. The
// outcome is unbiased; the coordinate frame takes the measured Pauli as that
// coordinate's new stabilizer and the symbolic frame its branch correction.
AffineBool measure_dormant_random(const ResolvedPauli& resolved, uint32_t dormant_pivot,
                                  RecordSlot record, SymbolId branch, SamplingPlan& plan,
                                  uint32_t active_width, CoordinateFrame& coordinates,
                                  SymbolicPauliFrame& symbolic_frame,
                                  std::span<const uint32_t> source_lines) {
    coordinates.measure_dormant(resolved.body, dormant_pivot);

    define_symbol(plan, branch, SymbolKind::Branch);
    const PauliStringView correction = coordinates.current_to_initial().x_output(dormant_pivot);
    symbolic_frame.apply(correction.x(), correction.z(), AffineBool::symbol(branch));
    AffineBool outcome = resolved.sign ^ AffineBool::symbol(branch);
    append_action(plan,
                  PlannedAction{active_width, active_width,
                                MeasureDormantRandom{dormant_pivot, branch, outcome, record}},
                  source_lines);
    return outcome;
}

AffineBool process_measurement(const ResolvedPauli& resolved, RecordSlot record, SymbolId branch,
                               SamplingPlan& plan, uint32_t& active_width,
                               CoordinateFrame& coordinates, SymbolicPauliFrame& symbolic_frame,
                               std::span<const uint32_t> source_lines) {
    const std::optional<uint32_t> dormant_pivot = first_x_at_or_above(resolved.body, active_width);
    if (dormant_pivot.has_value()) {
        return measure_dormant_random(resolved, *dormant_pivot, record, branch, plan, active_width,
                                      coordinates, symbolic_frame, source_lines);
    }

    const ActivePauli active = active_projection(resolved.body, active_width);
    if (active.is_identity()) {
        append_action(
            plan, PlannedAction{active_width, active_width, RecordClassical{resolved.sign, record}},
            source_lines);
        return resolved.sign;
    }

    std::optional<uint32_t> pivot = last_x_below(resolved.body, active_width);
    if (!pivot.has_value()) {
        pivot = first_z_below(resolved.body, active_width);
    }
    if (!pivot.has_value()) {
        throw std::logic_error("sampling planner could not select an active measurement pivot");
    }

    Pauli active_body(resolved.body.num_qubits());
    active_body.mut_x().words[0] = active.x;
    active_body.mut_z().words[0] = active.z;
    active_body.set_sign(false);
    coordinates.measure_active(active_body, active_width, *pivot);

    define_symbol(plan, branch, SymbolKind::Branch);
    const PauliStringView correction = coordinates.current_to_initial().x_output(active_width - 1);
    symbolic_frame.apply(correction.x(), correction.z(), AffineBool::symbol(branch));
    const AffineBool outcome = resolved.sign ^ AffineBool::symbol(branch);
    append_action(plan,
                  PlannedAction{active_width, active_width - 1,
                                MeasureActivePauli{active, *pivot, branch, outcome, record}},
                  source_lines);
    --active_width;
    return outcome;
}

void process_instrument(const HirModule& hir, const HeisenbergOp& op, uint32_t next_noise_site,
                        SamplingPlan& plan, uint32_t& active_width, CoordinateFrame& coordinates,
                        SymbolicPauliFrame& symbolic_frame, DensePauliScratch& dense,
                        std::span<const uint32_t> source_lines) {
    const InstrumentSiteId site{static_cast<uint32_t>(op.instrument_site_idx())};
    const InstrumentSite& hir_site = hir.instrument_sites.at(index(site));
    const SymbolId destination_flip_symbol = reserve_symbol(plan);
    const uint32_t symbol_prefix_size = static_cast<uint32_t>(plan.symbols.size());
    const InstrumentDistribution& distribution = plan.instrument_distributions.at(index(site));
    dense.load(hir.mask_view(op));
    ResolvedPauli resolved =
        resolve_pauli(dense.x(), dense.z(), AffineBool(hir.sign(op)), coordinates, symbolic_frame);
    const std::optional<uint32_t> dormant_pivot = first_x_at_or_above(resolved.body, active_width);

    InstrumentMode mode = InstrumentMode::Classical;
    ActivePauli source;
    AffineBool sign = std::move(resolved.sign);
    uint32_t active_after = active_width;

    if (dormant_pivot.has_value()) {
        // Equal no-fire factors normalize away. Otherwise exact damping needs
        // the dormant-coherent source represented in the dense state.
        if (hir.neglect_instrument_damping || distribution.p_fire[0] == distribution.p_fire[1]) {
            mode = InstrumentMode::DormantTrap;
            sign = AffineBool{};
        } else {
            if (active_width + 1 >= kDenseActiveWidthLimit) {
                throw std::overflow_error("sampling planner active width would reach " +
                                          std::to_string(active_width + 1) +
                                          ", but the dense-state limit is " +
                                          std::to_string(kDenseActiveWidthLimit));
            }
            coordinates.promote_dormant(resolved.body, active_width, *dormant_pivot);
            ++active_after;
            mode = InstrumentMode::Activate;
            // The promotion frame installs this observable as the next X
            // generator, so rediscovering it through a local inverse is wasteful.
            source.x = uint64_t{1} << active_width;
        }
    } else {
        source = active_projection(resolved.body, active_width);
        // An identity projection means the source is already determined by
        // the symbolic sign; otherwise its active Pauli needs coefficient work.
        mode = source.is_identity() ? InstrumentMode::Classical : InstrumentMode::Active;
    }

    std::optional<SymbolId> destination_symbol;
    if (mode != InstrumentMode::DormantTrap) {
        // Only an in-line computational destination needs the reserved flip;
        // a trapped continuation resolves its destination instead.
        destination_symbol = destination_flip_symbol;
        define_symbol(plan, destination_flip_symbol, SymbolKind::Instrument);
    }
    append_action(plan,
                  PlannedAction{active_width, active_after,
                                ApplyInstrument{site, mode, source, sign, destination_symbol}},
                  source_lines);

    if (destination_symbol.has_value()) {
        dense.load(hir.pauli_masks.at(hir_site.destination_flip_mask));
        symbolic_frame.apply(dense.x(), dense.z(), AffineBool::symbol(*destination_symbol));
    }
    active_width = active_after;
    plan.peak_active_width = std::max(plan.peak_active_width, active_width);
    // A trapped shot resumes here so it cannot execute the instrument twice.
    append_action(plan,
                  PlannedAction{active_width, active_width,
                                InstrumentBoundary{site, next_noise_site, symbol_prefix_size}},
                  source_lines);
}

// Names the limit that kept the frame planner from reducing a T region.
std::string describe(phase_detail::ReductionLimit limit, const phase_detail::WideBudget& budget) {
    switch (limit) {
        case phase_detail::ReductionLimit::Axes:
            return "a T region with more than " + std::to_string(phase_detail::kMaxParityAxes) +
                   " independent rotation axes was not reduced";
        case phase_detail::ReductionLimit::Terms:
            return "a T region with a phase polynomial of more than " +
                   std::to_string(budget.max_terms) + " terms was not reduced";
        case phase_detail::ReductionLimit::Search:
            return "a T region was not reduced within the planner's work allowance";
    }
    return "a T region was not reduced";
}

// An entry sign with more terms than this is named by one derived symbol that
// every conditional Clifford needing it shares.
constexpr size_t kInlineEntrySignTerms = 16;

// A phase rotation of 1/4 or 7/4 half-turns modulo two is a T or T_DAG gate up
// to global phase. trace() emits parameterized gates such as R_Z(0.25) in that
// form. Returns the signed quarter turn, or no value for any other angle.
std::optional<double> quarter_turn(double alpha) {
    const double reduced = alpha - 2.0 * std::floor(alpha / 2.0);
    if (std::abs(reduced - 0.25) < kRotationCanonicalizationTolerance) {
        return 0.25;
    }
    if (std::abs(reduced - 1.75) < kRotationCanonicalizationTolerance) {
        return -0.25;
    }
    return std::nullopt;
}

// Plans T regions and later operations for SamplingPlanOptions::runtime_frame.
//
// T rotations, including phase rotations by a quarter turn, are held back
// while they commute, so a region can be reduced as one phase polynomial.
// Relative to the reference trajectory, where every symbol is false, a
// rotation whose sign carries the symbol parity t splits as
//
//   exp(-i pi/8 (-1)^t P) = exp(+i pi/4 t P) exp(-i pi/8 P).
//
// The fixed-sign rotations act on the reference state, whose dormant
// coordinates are stabilized by Z, so they reduce to a smaller T core and a
// Clifford correction that the static coordinate frame absorbs. The factors
// exp(+i pi/4 t P) differ between shots and become conditional Clifford
// actions on a runtime frame. A region without such factors is reduced the
// same way and needs no frame. Once a frame is live, each shot decides which
// frame coordinates are active, so later coefficient work on them is planned
// as frame actions and active_width is an upper bound. The rotations of a
// later region that do not touch the frame's coordinates are reduced the same
// way; the others are applied one at a time through the frame.
//
// A conditioned gate is a quarter turn that a record bit switches on, so it
// becomes conditional Clifford actions directly. It starts a frame when none is
// live and adds the dormant coordinate its Pauli has X support on, as a later
// rotation does.
//
// A frame ends when the plan knows its state. Every frame measurement leaves a
// stabilizer whose eigenvalue bit is the measurement's branch symbol, and it
// holds until an action that anticommutes with it. Once such stabilizers fix
// every frame coordinate, as after measuring or resetting every qubit of a
// factory, the planner localizes them the way it plans active measurements
// with known outcomes: each becomes Z on a dormant coordinate and its
// eigenvalue bit moves into the symbolic frame. The plan then retires the
// frame, and the next signed region starts a new one from the reference state.
// Where the stabilizers fix only some frame coordinates, the next region
// releases those the same way and the frame continues on the rest.
//
// Signs are kept factored while a region is held back. The symbolic frame at
// region entry contributes one sign per independent axis, and every other
// axis is a parity of those; updates made inside the region are tracked
// separately. A state-preparation history shared by a thousand rotations is
// then stored once per independent axis instead of once per rotation.
class FrameRegions {
  public:
    FrameRegions(const HirModule& hir, SamplingPlan& plan, uint32_t& active_width,
                 CoordinateFrame& coordinates, SymbolicPauliFrame& symbolic_frame,
                 uint32_t num_hir_symbols, DerivedSymbolEmitter& derived)
        : hir_(hir),
          plan_(plan),
          active_width_(active_width),
          coordinates_(coordinates),
          symbolic_frame_(symbolic_frame),
          num_hir_symbols_(num_hir_symbols),
          derived_(derived),
          added_((hir.num_qubits + 63) / 64),
          scratch_((hir.num_qubits + 63) / 64) {}

    // True when planning changed the static coordinates, which the final
    // tableau then has to follow.
    [[nodiscard]] bool coordinates_changed() const { return coordinates_changed_; }
    [[nodiscard]] uint32_t frame_width() const noexcept { return frame_width_; }

    // Mirrors a symbolic-frame update made while a region is held back.
    template <typename Parity>
    void note_frame_update(MaskView x, MaskView z, const Parity& condition) {
        if (updates_.has_value()) {
            updates_->apply(x, z, condition);
        }
    }

    // op_sign is the rotation's own sign at its circuit position.
    void add_t_gate(size_t operation, double half_turns, AffineBool op_sign) {
        added_.load(hir_.mask_view(hir_.ops[operation]));
        const MaskView x = added_.x();
        const MaskView z = added_.z();
        // Commutation is linear in the Pauli and the entry rows are a basis of
        // the pending axes, so the new axis commutes with every pending
        // rotation exactly when it commutes with every row.
        const PauliCommutation axis(added_);
        if (std::ranges::any_of(entry_rows_, [&](const EntryRow& row) {
                return axis.anti_commutes(row.body.x(), row.body.z());
            })) {
            flush();
        }
        if (pending_.empty()) {
            settle_known_frame(source_lines(operation), /*release_partial=*/true);
            drop_inert_frame_terms();
            updates_.emplace(hir_.num_qubits, num_hir_symbols_);
        }
        op_sign ^= updates_->sign_for(x, z);
        pending_.push_back({operation, half_turns, std::move(op_sign), entry_parity(x, z)});
    }

    // Called before every other operation that reads or changes the quantum
    // state, with that operation's source lines. Emits the held-back region,
    // retires a frame whose state the plan knows, and returns whether a frame
    // is live; the operation then plans itself as a frame action.
    bool begin_operation(std::span<const uint32_t> lines) {
        flush();
        settle_known_frame(lines, /*release_partial=*/false);
        return live_;
    }

    // Emits the held-back region.
    void flush() {
        if (pending_.empty()) {
            return;
        }
        const std::vector<size_t> lowered = lower_region();
        auto next_lowered = lowered.begin();
        for (size_t i = 0; i < pending_.size(); ++i) {
            if (next_lowered != lowered.end() && *next_lowered == i) {
                ++next_lowered;
                continue;
            }
            const PendingRotation& rotation = pending_[i];
            const std::span<const uint32_t> lines = source_lines(rotation.operation);
            // current_axis() leaves the rotation's Pauli in scratch_.
            Pauli axis = current_axis(rotation);
            AffineBool sign = derived_.shorten(scratch_.x(), scratch_.z(), full_sign(rotation),
                                               active_width_, lines);
            emit(std::move(axis), std::move(sign), rotation.half_turns, lines);
        }
        pending_.clear();
        entry_rows_.clear();
        entry_signs_.clear();
        entry_symbols_.clear();
        updates_.reset();
    }

    // A rotation on the runtime frame (starting the frame when not yet live).
    // X support outside the frame adds that coordinate to it; pure Z support
    // on dormant |0> coordinates is an unobservable phase.
    void rotate(ResolvedPauli resolved, double half_turns, std::span<const uint32_t> lines,
                AffineBool condition = AffineBool(true)) {
        if (!live_) {
            frame_width_ = active_width_;
        }
        if (const auto pivot = first_x_at_or_above(resolved.body, frame_width_)) {
            coordinates_.promote_dormant(resolved.body, frame_width_, *pivot);
            coordinates_changed_ = true;
            resolved.body = Pauli(hir_.num_qubits);
            resolved.body.set_pauli(frame_width_, true, false);
            ++frame_width_;
        }
        FramePauli pauli = frame_projection(resolved.body);
        if (pauli.is_identity()) {
            if (!live_) {
                frame_width_ = 0;
            }
            return;
        }
        disturb(resolved.body);
        live_ = true;
        // Each shot decides whether this rotation promotes a coordinate, so
        // the bound is loose. The executor allocates for the width at frame
        // entry and grows when a shot needs more, which is also where the
        // dense-state limit applies.
        const uint32_t after =
            std::min({active_width_ + 1, frame_width_, kDenseActiveWidthLimit - 1});
        append_action(
            plan_,
            PlannedAction{active_width_, after,
                          RotateFramePauli{std::move(pauli), half_turns, std::move(resolved.sign),
                                           std::move(condition)}},
            lines);
        active_width_ = after;
        plan_.peak_active_width = std::max(plan_.peak_active_width, active_width_);
    }

    // Resolves a conditioned gate's Pauli after releasing any frame
    // coordinates fixed by earlier measurements and stripping inert dormant Z
    // terms. A gate on a qubit measured and reset round after round then finds
    // it dormant in |0>, keeping the frame bounded and the reset's outcome out
    // of the gate's sign.
    ResolvedPauli resolve_conditioned_pauli(size_t operation, std::span<const uint32_t> lines) {
        assert(pending_.empty());
        const HeisenbergOp& op = hir_.ops[operation];
        scratch_.load(hir_.mask_view(op));
        ResolvedPauli resolved{coordinates_.to_current(scratch_.x(), scratch_.z()), AffineBool()};
        if (live_ && !known_.empty()) {
            settle_known_frame(lines, /*release_partial=*/true);
            resolved.body = coordinates_.to_current(scratch_.x(), scratch_.z());
        }
        drop_inert_frame_terms(&resolved.body);
        resolved.sign = symbolic_frame_.sign_for(scratch_.x(), scratch_.z()) ^
                        (hir_.sign(op) != resolved.body.sign());
        resolved.body.set_sign(false);
        return resolved;
    }

    // A conditioned gate: the quarter turn exp(-i pi/4 P) about the Pauli of
    // a CONDITIONAL_CLIFFORD operation on the shots where its record bit is 1,
    // called after begin_operation().
    //
    // Let U be the turn with its sign s, and split the record bit m and the
    // sign into constants and symbol parities, m = c ^ m' and s = d ^ t. Where
    // c is set, U^m = U (U^-1)^m', so U is applied to every shot and its
    // inverse takes the condition m'. With A the turn in the fixed direction
    // d, U is A on the shots with t = 0 and A^-1 on the others, so U^m' counts
    // m' (1 - 2 t) = (m' ^ t) - t turns of A: the conditional Cliffords A on
    // m' ^ t and A^-1 on t, and A on m' alone when the sign has no symbols.
    void conditional_quarter_turn(size_t operation, AffineBool condition,
                                  std::span<const uint32_t> lines) {
        ResolvedPauli resolved = resolve_conditioned_pauli(operation, lines);
        if (condition.constant()) {
            apply_quarter_turn(resolved);
            condition ^= true;
            resolved.sign ^= true;
        }
        if (condition.terms().empty()) {
            return;
        }
        if (!live_) {
            frame_width_ = active_width_;
        }
        if (const auto pivot = first_x_at_or_above(resolved.body, frame_width_)) {
            coordinates_.promote_dormant(resolved.body, frame_width_, *pivot);
            coordinates_changed_ = true;
            resolved.body = Pauli(hir_.num_qubits);
            resolved.body.set_pauli(frame_width_, true, false);
            ++frame_width_;
        }
        FramePauli pauli = frame_projection(resolved.body);
        if (pauli.is_identity()) {
            // Only Z factors on dormant |0> coordinates: a phase.
            if (!live_) {
                frame_width_ = 0;
            }
            return;
        }
        const CliffordRotation forward =
            resolved.sign.constant() ? CliffordRotation::SQRT_DAG : CliffordRotation::SQRT;
        const CliffordRotation backward =
            resolved.sign.constant() ? CliffordRotation::SQRT : CliffordRotation::SQRT_DAG;
        const auto emit_turn = [&](CliffordRotation rotation, AffineBool on) {
            if (on.terms().empty()) {
                return;
            }
            append_action(plan_,
                          PlannedAction{active_width_, active_width_,
                                        ApplyConditionalClifford{pauli, rotation, std::move(on)}},
                          lines);
            live_ = true;
        };
        const AffineBool sign_symbols =
            AffineBool::from_canonical_terms(false, resolved.sign.terms());
        emit_turn(forward, condition ^ sign_symbols);
        emit_turn(backward, sign_symbols);
    }

    // A conditioned non-Clifford rotation exp(-i alpha pi/2 P) on the shots
    // selected by `condition`, called after begin_operation(). A fixed-true
    // condition plans an unconditional rotation without forcing a frame; a
    // shot-dependent condition emits a RotateFramePauli gated by `condition`.
    void conditional_rotation(size_t operation, double half_turns, AffineBool condition,
                              std::span<const uint32_t> lines) {
        ResolvedPauli resolved = resolve_conditioned_pauli(operation, lines);
        if (condition.terms().empty()) {
            if (condition.constant()) {
                emit(std::move(resolved.body), std::move(resolved.sign), half_turns, lines);
            }
            return;
        }
        rotate(std::move(resolved), half_turns, lines, std::move(condition));
    }

    // A measurement after the frame is live. An X pivot outside the frame is
    // an unbiased outcome that the static coordinate frame absorbs as before.
    AffineBool measure(ResolvedPauli resolved, RecordSlot record, SymbolId branch,
                       std::span<const uint32_t> lines) {
        assert(live_);
        if (const auto pivot = first_x_at_or_above(resolved.body, frame_width_)) {
            // The static frame absorbs this measurement by replacing a
            // stabilizer outside the runtime frame, and it rewrites the frame
            // coordinates so that the frame's state keeps its expression in
            // them. The known stabilizers keep theirs as well.
            auto carried = known_stabilizers();
            for (auto& [axis, eigenvalue] : carried) {
                axis = coordinates_.to_current(axis);
                eigenvalue ^= axis.sign();
                axis.set_sign(false);
                restrict_below(axis, frame_width_);
            }
            AffineBool outcome =
                measure_dormant_random(resolved, *pivot, record, branch, plan_, active_width_,
                                       coordinates_, symbolic_frame_, lines);
            known_.clear();
            for (auto& [axis, eigenvalue] : carried) {
                learn(axis, std::move(eigenvalue));
            }
            return outcome;
        }
        FramePauli pauli = frame_projection(resolved.body);
        if (pauli.is_identity()) {
            append_action(
                plan_,
                PlannedAction{active_width_, active_width_, RecordClassical{resolved.sign, record}},
                lines);
            return std::move(resolved.sign);
        }
        // The frame's state becomes an eigenstate of the measured Pauli. Its Z
        // factors outside the frame act on dormant |0> coordinates.
        disturb(resolved.body);
        Pauli inside = resolved.body;
        restrict_below(inside, frame_width_);
        learn(inside, AffineBool::symbol(branch));
        define_symbol(plan_, branch, SymbolKind::Branch);
        AffineBool outcome = resolved.sign ^ AffineBool::symbol(branch);
        append_action(plan_,
                      PlannedAction{active_width_, active_width_,
                                    MeasureFramePauli{std::move(pauli), branch, outcome, record}},
                      lines);
        return outcome;
    }

    // An expectation probe after the frame is live. Non-destructive probes keep
    // known frame stabilizers valid; dormant X or Y outside the frame proves a
    // zero expectation and dormant Z outside the frame folds into resolved.sign.
    void write_expectation(ResolvedPauli resolved, ExpValSlot slot,
                           std::span<const uint32_t> lines) {
        assert(live_);
        if (first_x_at_or_above(resolved.body, frame_width_).has_value()) {
            append_action(plan_,
                          PlannedAction{active_width_, active_width_,
                                        WriteExpectationValue{std::nullopt, slot}},
                          lines);
            return;
        }
        FramePauli pauli = frame_projection(resolved.body);
        if (pauli.is_identity()) {
            append_action(
                plan_,
                PlannedAction{
                    active_width_, active_width_,
                    WriteExpectationValue{
                        ActiveExpectation{ActivePauli{}, std::move(resolved.sign)}, slot}},
                lines);
            return;
        }
        append_action(plan_,
                      PlannedAction{active_width_, active_width_,
                                    WriteFrameExpectationValue{std::move(pauli),
                                                               std::move(resolved.sign), slot}},
                      lines);
    }

    // Records the final frame width and gives every frame Pauli that many
    // words. A plan whose regions left no frame action needs no frame.
    void finish() {
        assert(pending_.empty());
        max_frame_width_ = std::max(max_frame_width_, frame_width_);
        const size_t words = (static_cast<size_t>(max_frame_width_) + 63) / 64;
        bool has_frame_action = false;
        for (PlannedAction& planned : plan_.actions) {
            std::visit(
                [&](auto& typed) {
                    if constexpr (FrameAction<decltype(typed)>) {
                        typed.pauli.x.resize(words);
                        typed.pauli.z.resize(words);
                        has_frame_action = true;
                    }
                },
                planned.action);
        }
        plan_.frame_width = has_frame_action ? max_frame_width_ : 0;
    }

  private:
    using KnownStabilizerBasis = optimizer_detail::StabilizerBasis<AffineBool>;

    struct PendingRotation {
        size_t operation = 0;
        double half_turns = 0.0;
        // The rotation's own sign and the symbolic-frame updates made between
        // region entry and its circuit position.
        AffineBool sign;
        // Entry signs whose parity completes the sign, as indices into
        // entry_signs_ held in an AffineBool's term list.
        AffineBool entry;
    };

    // One row of the echelon basis over the exact masks of the region's axes.
    struct EntryRow {
        Pauli body;
        uint32_t pivot = 0;
        // The parity of entry signs that gives this row's sign.
        AffineBool entry;
    };

    [[nodiscard]] std::span<const uint32_t> source_lines(size_t operation) const {
        return plan_.source_map.has_value() ? source_lines_for(hir_, operation)
                                            : std::span<const uint32_t>{};
    }

    [[nodiscard]] Pauli current_axis(const PendingRotation& rotation) {
        const HeisenbergOp& op = hir_.ops[rotation.operation];
        scratch_.load(hir_.mask_view(op));
        return coordinates_.to_current(scratch_.x(), scratch_.z());
    }

    // Emits a rotation about a signed current-coordinate Pauli: a frame
    // rotation once a frame is live, a static action before.
    void emit(Pauli body, AffineBool sign, double half_turns, std::span<const uint32_t> lines) {
        sign ^= body.sign();
        body.set_sign(false);
        ResolvedPauli resolved{std::move(body), std::move(sign)};
        if (live_) {
            rotate(std::move(resolved), half_turns, lines);
        } else {
            const std::optional<uint32_t> dormant_pivot =
                first_x_at_or_above(resolved.body, active_width_);
            coordinates_changed_ |= emit_rotation(std::move(resolved), dormant_pivot, half_turns,
                                                  plan_, active_width_, coordinates_, lines);
        }
    }

    // Expresses the sign that the symbolic frame at region entry gives a
    // Pauli as a parity of entry signs. The sign is linear in the Pauli's
    // exact mask, so an axis that is a product of earlier ones reuses theirs,
    // and an independent axis adds its own. Two axes that differ by a
    // stabilizer of the reference state are independent here: a fault that
    // flipped that stabilizer gives them different signs.
    [[nodiscard]] AffineBool entry_parity(MaskView x, MaskView z) {
        Pauli body(hir_.num_qubits);
        body.mut_x().xor_with(x);
        body.mut_z().xor_with(z);
        AffineBool parity;
        for (const EntryRow& row : entry_rows_) {
            if (optimizer_detail::body_bit(body, row.pivot)) {
                body.mut_x().xor_with(row.body.x());
                body.mut_z().xor_with(row.body.z());
                parity ^= row.entry;
            }
        }
        if (body.x().is_zero() && body.z().is_zero()) {
            return parity;
        }
        // The frame at entry is the current one without the updates since.
        const AffineBool own =
            AffineBool::symbol(SymbolId{static_cast<uint32_t>(entry_signs_.size())});
        entry_signs_.push_back(symbolic_frame_.sign_for(x, z) ^ updates_->sign_for(x, z));
        const uint32_t pivot = optimizer_detail::pivot_of(body);
        entry_rows_.push_back({std::move(body), pivot, parity ^ own});
        return own;
    }

    // The sign on the reference trajectory, where every symbol is false.
    [[nodiscard]] bool reference_sign(const PendingRotation& rotation) const {
        bool sign = rotation.sign.constant();
        for (SymbolId entry : rotation.entry.terms()) {
            sign ^= entry_signs_[index(entry)].constant();
        }
        return sign;
    }

    // The complete sign, for a rotation emitted without a conditional Clifford.
    [[nodiscard]] AffineBool full_sign(const PendingRotation& rotation) const {
        AffineBool sign = rotation.sign;
        for (SymbolId entry : rotation.entry.terms()) {
            sign ^= entry_signs_[index(entry)];
        }
        return sign;
    }

    // The symbol-dependent part of the sign. A long entry sign appears as its
    // derived symbol, which is defined in the plan on first use.
    [[nodiscard]] AffineBool sign_condition(const PendingRotation& rotation,
                                            std::span<const uint32_t> lines) {
        AffineBool condition = AffineBool::from_canonical_terms(false, rotation.sign.terms());
        entry_symbols_.resize(entry_signs_.size());
        for (SymbolId entry : rotation.entry.terms()) {
            const std::vector<SymbolId>& terms = entry_signs_[index(entry)].terms();
            if (terms.size() <= kInlineEntrySignTerms) {
                condition ^= AffineBool::from_canonical_terms(false, terms);
                continue;
            }
            std::optional<SymbolId>& symbol = entry_symbols_[index(entry)];
            if (!symbol.has_value()) {
                symbol = derived_.emit(AffineBool::from_canonical_terms(false, terms),
                                       active_width_, lines);
            }
            condition ^= AffineBool::symbol(*symbol);
        }
        return condition;
    }

    // Restriction of a current-coordinate Pauli to the frame coordinates. Z
    // factors on dormant coordinates outside the frame act as the identity.
    [[nodiscard]] FramePauli frame_projection(const Pauli& body) const {
        assert(!first_x_at_or_above(body, frame_width_).has_value());
        const size_t words = (static_cast<size_t>(frame_width_) + 63) / 64;
        FramePauli pauli{{body.x().words.begin(), body.x().words.begin() + words},
                         {body.z().words.begin(), body.z().words.begin() + words}};
        if (frame_width_ % 64 != 0) {
            const uint64_t inside = (uint64_t{1} << (frame_width_ % 64)) - 1;
            pauli.x.back() &= inside;
            pauli.z.back() &= inside;
        }
        return pauli;
    }

    // Clears a current-coordinate Pauli on the coordinates from width on.
    static void restrict_below(Pauli& body, uint32_t width) {
        const auto clear = [&](std::span<uint64_t> words) {
            const size_t first = width / 64;
            if (first < words.size() && width % 64 != 0) {
                words[first] &= (uint64_t{1} << (width % 64)) - 1;
            }
            for (size_t word = (static_cast<size_t>(width) + 63) / 64; word < words.size();
                 ++word) {
                words[word] = 0;
            }
        };
        clear(body.mut_x().words);
        clear(body.mut_z().words);
    }

    // Forgets the known stabilizers that an action about this
    // current-coordinate Pauli can change. Products of two that anticommute
    // with it commute with it and stay known.
    void disturb(const Pauli& body) {
        if (known_.empty()) {
            return;
        }
        const Pauli axis = coordinates_.to_initial(body);
        known_.intersect(axis.x(), axis.z());
    }

    // Applies the quarter turn exp(-i pi/4 (-1)^s P) about a resolved Pauli,
    // whose physical mask scratch_ holds, to every shot. The turn in the
    // direction of the constant part of s is a basis change: the
    // coefficients, the frame, and the dormant |0> coordinates keep their
    // values in the rotated coordinates. The symbol parity of s reverses the
    // turn, which is the Pauli P on those shots.
    void apply_quarter_turn(const ResolvedPauli& resolved) {
        disturb(resolved.body);
        Pauli axis = resolved.body;
        axis.set_sign(resolved.sign.constant());
        Tableau turn(hir_.num_qubits);
        turn.prepend_pauli_rotation(axis.view(), false);
        coordinates_.change_basis(turn);
        coordinates_changed_ = true;
        if (!resolved.sign.terms().empty()) {
            symbolic_frame_.apply(scratch_.x(), scratch_.z(),
                                  AffineBool::from_canonical_terms(false, resolved.sign.terms()));
        }
    }

    // Records that the frame's state is an eigenstate of an unsigned
    // current-coordinate Pauli with the given eigenvalue bit.
    void learn(const Pauli& body, AffineBool eigenvalue) {
        known_.ensure_width(hir_.num_qubits);
        KnownStabilizerBasis::Row row{0, coordinates_.to_initial(body), std::move(eigenvalue)};
        size_t products = 0;
        known_.reduce(row, products);
        if (!KnownStabilizerBasis::identity_axis(row.axis)) {
            known_.insert_reduced(std::move(row));
        }
    }

    // The known stabilizers as physical Paulis with their eigenvalue bits.
    [[nodiscard]] std::vector<std::pair<Pauli, AffineBool>> known_stabilizers() const {
        std::vector<std::pair<Pauli, AffineBool>> stabilizers;
        stabilizers.reserve(known_.rows().size() + known_.unit_z_count());
        for (const KnownStabilizerBasis::Row& row : known_.rows()) {
            stabilizers.emplace_back(row.axis, row.sign);
        }
        for (uint32_t q = 0; known_.unit_z_count() != 0 && q < hir_.num_qubits; ++q) {
            const uint64_t bit = uint64_t{1} << (q % 64);
            if ((known_.unit_z_mask()[q / 64] & bit) != 0) {
                Pauli z(hir_.num_qubits);
                z.set_pauli(q, false, true);
                z.set_sign((known_.unit_z_sign()[q / 64] & bit) != 0);
                stabilizers.emplace_back(std::move(z), AffineBool());
            }
        }
        return stabilizers;
    }

    // Z on a dormant coordinate stabilizes the state, so a Z the symbolic
    // frame carries there does nothing. It would still enter the sign of every
    // rotation with X on that coordinate, and a region starting here would
    // turn it into a conditional Clifford on symbols that cannot matter, such
    // as the faults and outcomes of an earlier round that ended in resets.
    // Removes those terms before a region reads its entry signs, or, given a
    // current-coordinate Pauli, only where that Pauli has an X factor.
    void drop_inert_frame_terms(const Pauli* touched = nullptr) {
        const Tableau& generators = coordinates_.current_to_initial();
        for (uint32_t q = live_ ? frame_width_ : active_width_; q < hir_.num_qubits; ++q) {
            if (touched != nullptr && !touched->x().bit_get(q)) {
                continue;
            }
            const PauliStringView flip = generators.x_output(q);
            const AffineBool carried = symbolic_frame_.sign_for(flip.x(), flip.z());
            if (carried.constant() || !carried.terms().empty()) {
                const PauliStringView stabilizer = generators.z_output(q);
                symbolic_frame_.apply(stabilizer.x(), stabilizer.z(), carried);
            }
        }
    }

    // Hands the frame coordinates that known stabilizers fix back to the
    // static coordinates. Each stabilizer in turn becomes Z on the last frame
    // coordinate, the step that plans an active measurement, and the frame
    // ends one coordinate earlier. The eigenvalue bit of that Z moves into the
    // symbolic frame as a conditional X, which leaves the coordinate in |0>.
    // The X flips every later stabilizer with a Z factor on that coordinate,
    // so a stabilizer's bit takes the bits of the taken coordinates it has Z
    // on.
    //
    // The stabilizers are independent, commute, and act on the frame alone,
    // so as many of them as the frame has coordinates fix its whole state, and
    // the frame retires. Fewer fix part of it: a factory's ancillas after
    // their reset, say, while its output stays unmeasured. With
    // release_partial the plan then releases those coordinates one by one,
    // and a region that starts here finds them in |0> and can be reduced on
    // them. Called only between regions, and with release_partial only at the
    // start of one or before a conditioned gate.
    void settle_known_frame(std::span<const uint32_t> lines, bool release_partial) {
        assert(pending_.empty());
        if (!live_) {
            return;
        }
        const size_t fixed = known_.rows().size() + known_.unit_z_count();
        assert(fixed <= frame_width_);
        const bool retire = fixed == frame_width_;
        if (!retire && (!release_partial || known_.empty())) {
            return;
        }
        const auto stabilizers = known_stabilizers();
        const uint32_t original_width = frame_width_;
        // Eigenvalue bit of Z on each coordinate taken so far.
        std::vector<AffineBool> taken(original_width);
        for (const auto& [axis, eigenvalue] : stabilizers) {
            Pauli body = coordinates_.to_current(axis);
            AffineBool bit = eigenvalue ^ body.sign();
            body.set_sign(false);
            assert(!first_x_at_or_above(body, frame_width_).has_value());
            for (uint32_t q = frame_width_; q < original_width; ++q) {
                if (body.z().bit_get(q)) {
                    bit ^= taken[q];
                }
            }
            restrict_below(body, frame_width_);
            std::optional<uint32_t> pivot = last_x_below(body, frame_width_);
            if (!pivot.has_value()) {
                pivot = first_z_below(body, frame_width_);
            }
            assert(pivot.has_value() && "no stabilizer is a product of those taken");
            const uint32_t width = frame_width_;
            if (retire) {
                coordinates_.measure_active(body, width, *pivot);
            } else {
                FramePauli pauli = frame_projection(body);
                coordinates_.release_active(body, width, *pivot);
                // The released coordinate is dormant in every shot.
                const uint32_t active_after = std::min(active_width_, width - 1);
                append_action(
                    plan_,
                    PlannedAction{active_width_, active_after,
                                  ReleaseFrameCoordinate{std::move(pauli), *pivot, width}},
                    lines);
                active_width_ = active_after;
            }
            coordinates_changed_ = true;
            max_frame_width_ = std::max(max_frame_width_, width);
            frame_width_ = width - 1;
            const PauliStringView flip = coordinates_.current_to_initial().x_output(frame_width_);
            symbolic_frame_.apply(flip.x(), flip.z(), bit);
            taken[frame_width_] = std::move(bit);
        }
        known_.clear();
        if (retire) {
            assert(frame_width_ == 0);
            // No shot has an active coordinate left once every one is fixed.
            append_action(plan_, PlannedAction{active_width_, 0, RetireFrame{}}, lines);
            active_width_ = 0;
            live_ = false;
        }
    }

    // Coordinates that rotating about these physical Paulis in order would
    // promote, counted on a copy of the coordinate frame and no further than
    // `enough`. Coordinates from first_dormant on are dormant.
    [[nodiscard]] uint32_t count_promotions(
        std::span<const Pauli> axes, uint32_t first_dormant,
        uint32_t enough = std::numeric_limits<uint32_t>::max()) const {
        CoordinateFrame trial = coordinates_;
        uint32_t width = first_dormant;
        for (const Pauli& axis : axes) {
            if (width - first_dormant == enough) {
                break;
            }
            Pauli body = trial.to_current(axis);
            body.set_sign(false);
            if (const auto pivot = first_x_at_or_above(body, width)) {
                trial.promote_dormant(body, width, *pivot);
                ++width;
            }
        }
        return width - first_dormant;
    }

    // Tries to replace part of the pending region by its reduced T core,
    // Clifford correction, and conditional Cliffords, and returns the pending
    // rotations that consumed, in order. None leaves the plan unchanged.
    std::vector<size_t> lower_region() {
        // A region starts with every known stabilizer settled, and no
        // measurement adds one while it is held back.
        assert(known_.empty());
        const uint32_t n = hir_.num_qubits;
        // Coordinates below first_dormant hold the active state before a frame
        // starts and the frame afterwards. The rest are dormant |0>.
        const uint32_t first_dormant = live_ ? frame_width_ : active_width_;
        std::vector<phase_detail::AxisRotation> rotations;
        std::vector<Pauli> signed_axes;
        // The pending rotations this lowering considers.
        std::vector<size_t> members;
        rotations.reserve(pending_.size());
        signed_axes.reserve(pending_.size());
        members.reserve(pending_.size());
        for (size_t index = 0; index < pending_.size(); ++index) {
            const PendingRotation& rotation = pending_[index];
            Pauli axis = current_axis(rotation);
            // The frame's coordinates have no reference state shared by every
            // shot, so a rotation that touches them keeps its sign. The
            // rotations of a region commute, so the others, on coordinates
            // that are still |0>, can be reduced ahead of it.
            if (live_ && (last_x_below(axis, frame_width_).has_value() ||
                          first_z_below(axis, frame_width_).has_value())) {
                continue;
            }
            members.push_back(index);
            signed_axes.push_back(coordinates_.to_initial(axis));
            axis.set_sign(axis.sign() ^ reference_sign(rotation));
            rotations.push_back({std::move(axis), rotation.half_turns < 0});
        }
        if (rotations.empty()) {
            return {};
        }
        // The reference state is stabilized by Z on each dormant coordinate
        // and by nothing known on the others.
        KnownStabilizers dormant;
        for (uint32_t q = first_dormant; q < n; ++q) {
            Pauli z(n);
            z.set_pauli(q, false, true);
            dormant.insert(std::move(z));
        }
        phase_detail::WideBudget budget;
        const auto reduced = phase_detail::reduce_rotations(n, rotations, dormant,
                                                            phase_detail::kMaxParityAxes, budget);
        if (const auto* limit = std::get_if<phase_detail::ReductionLimit>(&reduced)) {
            // Unreduced, each rotation about a new axis promotes a coordinate
            // in every shot, also where a live frame leaves that to the
            // executor. A region that cannot fit a dense state this way fails
            // here, where the error can name the limit.
            const uint32_t room = kDenseActiveWidthLimit - (live_ ? 0 : active_width_);
            if (count_promotions(signed_axes, first_dormant, room) == room) {
                throw std::overflow_error(
                    "sampling planner active width would reach " +
                    std::to_string(kDenseActiveWidthLimit) + ", but the dense-state limit is " +
                    std::to_string(kDenseActiveWidthLimit) + "; " + describe(*limit, budget));
            }
            return {};
        }
        const auto* rewrite = &std::get<phase_detail::WideRewrite>(reduced);
        if (rewrite->end == 0) {
            return {};
        }
        const auto member = [&](size_t i) -> const PendingRotation& {
            return pending_[members[i]];
        };

        // Physical Paulis stay valid across the coordinate changes below. A
        // phase exp(-i pi c P / 8) is split into c = t + clifford.
        struct Phase {
            Pauli axis;
            uint8_t t;         // 0, 1 for T, or 7 for T_DAG
            uint8_t clifford;  // 0, 2, 4, or 6
        };
        std::vector<Phase> phases;
        std::vector<Pauli> core_axes;
        phases.reserve(rewrite->phases.size());
        for (const auto& [axis, coefficient] : rewrite->phases) {
            const uint8_t t = (coefficient & 1) == 0 ? 0 : coefficient >= 5 ? 7 : 1;
            phases.push_back(
                {coordinates_.to_initial(axis), t, static_cast<uint8_t>((coefficient - t) & 7)});
            if (t != 0) {
                core_axes.push_back(phases.back().axis);
            }
        }
        const uint32_t core_promotions = count_promotions(core_axes, first_dormant);
        const uint32_t signed_promotions =
            count_promotions(std::span(signed_axes).first(rewrite->end), first_dormant);
        if (core_promotions >= signed_promotions ||
            (!live_ && active_width_ + core_promotions >= kDenseActiveWidthLimit)) {
            return {};
        }

        std::vector<uint32_t> region_lines;
        if (plan_.source_map.has_value()) {
            for (size_t i = 0; i < rewrite->end; ++i) {
                const auto lines = source_lines(member(i).operation);
                region_lines.insert(region_lines.end(), lines.begin(), lines.end());
            }
            std::ranges::sort(region_lines);
            const auto duplicates = std::ranges::unique(region_lines);
            region_lines.erase(duplicates.begin(), duplicates.end());
        }

        // T core with reference signs: ordinary static actions before a frame
        // starts, frame rotations with a fixed sign once one is live.
        for (const Phase& phase : phases) {
            if (phase.t == 0) {
                continue;
            }
            emit(coordinates_.to_current(phase.axis), AffineBool(), phase.t == 7 ? -0.25 : 0.25,
                 region_lines);
        }

        // Clifford correction. Its rotations commute, so one basis change
        // applies them all: the coefficients, the frame, and the dormant |0>
        // coordinates keep their values in the rotated coordinates.
        Tableau correction(n);
        bool has_correction = false;
        for (const Phase& phase : phases) {
            if (phase.clifford == 0) {
                continue;
            }
            const Pauli axis = coordinates_.to_current(phase.axis);
            if (phase.clifford == 4) {
                correction.prepend_pauli(axis.view());
            } else {
                correction.prepend_pauli_rotation(axis.view(), phase.clifford == 6);
            }
            has_correction = true;
        }
        if (has_correction) {
            coordinates_.change_basis(correction);
            coordinates_changed_ = true;
        }

        // Give each sign-dependent axis an X generator inside the frame. A new
        // frame starts on the active coordinates; either way it grows by one
        // dormant coordinate per independent axis outside it.
        std::vector<AffineBool> conditions;
        conditions.reserve(rewrite->end);
        for (size_t i = 0; i < rewrite->end; ++i) {
            conditions.push_back(sign_condition(member(i), source_lines(member(i).operation)));
        }
        if (!live_) {
            frame_width_ = active_width_;
        }
        for (size_t i = 0; i < rewrite->end; ++i) {
            if (conditions[i].terms().empty()) {
                continue;
            }
            Pauli body = current_axis(member(i));
            body.set_sign(false);
            if (const auto pivot = first_x_at_or_above(body, frame_width_)) {
                coordinates_.promote_dormant(body, frame_width_, *pivot);
                coordinates_changed_ = true;
                ++frame_width_;
            }
        }
        // The sign flips commute, so those about one frame Pauli under one
        // condition compose first: quarter turns add modulo four.
        struct Turn {
            FramePauli pauli;
            AffineBool condition;
            Pauli body;
            std::vector<size_t> rotations;
            uint8_t quarter_turns = 0;
        };
        std::vector<Turn> turns;
        std::map<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>, std::vector<size_t>>
            turns_about;
        for (size_t i = 0; i < rewrite->end; ++i) {
            const PendingRotation& rotation = member(i);
            if (conditions[i].terms().empty()) {
                continue;
            }
            Pauli body = current_axis(rotation);
            FramePauli pauli = frame_projection(body);
            if (pauli.is_identity()) {
                // A stabilizer of the reference state only contributes a phase.
                continue;
            }
            // With reference sign c and angle direction d, the sign flip
            // leaves exp(+i pi/4 d (-1)^c P) about the physical Pauli P: a
            // SQRT or a SQRT_DAG, one or three quarter turns.
            const bool negative = (rotation.half_turns < 0) != reference_sign(rotation);
            const uint8_t quarter_turns = negative != body.sign() ? 1 : 3;
            std::vector<size_t>& same_pauli = turns_about[{pauli.x, pauli.z}];
            const auto found = std::ranges::find_if(
                same_pauli, [&](size_t turn) { return turns[turn].condition == conditions[i]; });
            if (found != same_pauli.end()) {
                Turn& turn = turns[*found];
                turn.quarter_turns = (turn.quarter_turns + quarter_turns) & 3;
                turn.rotations.push_back(i);
                continue;
            }
            same_pauli.push_back(turns.size());
            turns.push_back(
                {std::move(pauli), std::move(conditions[i]), std::move(body), {i}, quarter_turns});
        }
        for (Turn& turn : turns) {
            if (turn.quarter_turns == 0) {
                continue;
            }
            if (turn.quarter_turns == 2) {
                // The Pauli itself, on the shots where the condition holds.
                // It commutes with the rest of the region, so the symbolic
                // frame takes it here, with entry signs written out in the
                // symbols the frame tracks.
                AffineBool condition = full_sign(member(turn.rotations.front()));
                condition ^= condition.constant();
                symbolic_frame_.apply(coordinates_.to_initial(turn.body), condition);
                continue;
            }
            std::vector<uint32_t> lines;
            if (plan_.source_map.has_value()) {
                for (size_t i : turn.rotations) {
                    const auto added = source_lines(member(i).operation);
                    lines.insert(lines.end(), added.begin(), added.end());
                }
                std::ranges::sort(lines);
                const auto duplicates = std::ranges::unique(lines);
                lines.erase(duplicates.begin(), duplicates.end());
            }
            append_action(plan_,
                          PlannedAction{active_width_, active_width_,
                                        ApplyConditionalClifford{std::move(turn.pauli),
                                                                 turn.quarter_turns == 1
                                                                     ? CliffordRotation::SQRT
                                                                     : CliffordRotation::SQRT_DAG,
                                                                 std::move(turn.condition)}},
                          lines);
            live_ = true;
        }
        if (!live_) {
            frame_width_ = 0;
        }
        members.resize(rewrite->end);
        return members;
    }

    const HirModule& hir_;
    SamplingPlan& plan_;
    uint32_t& active_width_;
    CoordinateFrame& coordinates_;
    SymbolicPauliFrame& symbolic_frame_;
    // The symbolic frames range over the symbols the HIR defines.
    uint32_t num_hir_symbols_;
    DerivedSymbolEmitter& derived_;
    // Dense copies of HIR Paulis: the rotation being added, and any other.
    DensePauliScratch added_;
    DensePauliScratch scratch_;

    // The held-back region.
    std::vector<PendingRotation> pending_;
    std::optional<SymbolicPauliFrame> updates_;
    std::vector<EntryRow> entry_rows_;
    std::vector<AffineBool> entry_signs_;
    std::vector<std::optional<SymbolId>> entry_symbols_;

    // Stabilizers of the live frame's state that hold in every shot, as
    // physical Paulis with symbolic eigenvalue bits.
    KnownStabilizerBasis known_;

    uint32_t frame_width_ = 0;
    // Widest frame the plan has used, across retirements.
    uint32_t max_frame_width_ = 0;
    bool live_ = false;
    bool coordinates_changed_ = false;
};

}  // namespace

std::string_view runtime_frame_unsupported_reason(const HirModule& hir) noexcept {
    if (!hir.instrument_sites.empty()) {
        return "a runtime Clifford frame does not support transition instruments";
    }
    return {};
}

SamplingPlan plan_sampling(const HirModule& hir, SamplingPlanOptions options) {
    if (options.postselection_mask.empty()) {
        options.postselection_mask = hir.postselection.mask;
    }
    if (options.expected_detectors.empty()) {
        options.expected_detectors = hir.postselection.expected_detectors;
    }
    if (options.expected_observables.empty()) {
        options.expected_observables = hir.postselection.expected_observables;
    }
    const auto validate_assumptions = [&](std::span<const uint8_t> assumed_mask,
                                          std::span<const uint8_t> assumed_expected) {
        if (assumed_mask.empty()) {
            return;
        }
        for (uint32_t d = 0; d < hir.num_detectors; ++d) {
            if (!option_bit(assumed_mask, d)) {
                continue;
            }
            if (!option_bit(options.postselection_mask, d)) {
                throw std::invalid_argument(
                    "sampling planner postselection_mask omits detectors assumed by HIR");
            }
            if (option_bit(assumed_expected, d) != option_bit(options.expected_detectors, d)) {
                throw std::invalid_argument(
                    "sampling planner expected_detectors conflicts with postselected HIR");
            }
        }
    };
    validate_assumptions(hir.postselection.assumed_mask,
                         hir.postselection.assumed_expected_detectors);
    validate_assumptions(hir.postselection.mask, hir.postselection.expected_detectors);

    NoiseSigns noise_signs(hir);
    // Dense copy of the HIR mask being planned, for the coordinate and
    // symbolic frames.
    DensePauliScratch dense((hir.num_qubits + 63) / 64);

    SamplingPlan plan;
    plan.num_qubits = hir.num_qubits;
    plan.num_visible_records = hir.num_measurements;
    plan.num_hidden_records = hir.num_hidden_measurements;
    plan.num_detectors = hir.num_detectors;
    plan.num_observables = hir.num_observables;
    plan.num_exp_vals = hir.num_exp_vals;
    if (options.retain_source_map) {
        if (hir.source_map.size() != hir.ops.size()) {
            throw std::invalid_argument(
                "sampling source provenance requires a complete HIR source map");
        }
        plan.source_map.emplace();
        plan.source_map->reserve(hir.ops.size() + hir.instrument_sites.size() +
                                 hir.num_observables);
    }

    // The packed symbolic frame needs its row count up front. Count only;
    // operations and their Paulis are consumed directly from HIR below.
    const PlanningRequirements requirements = inspect_planning_requirements(hir, noise_signs);
    plan.symbols.reserve(requirements.symbol_count);
    const std::vector<uint32_t> control_table_max_entries = initialize_site_metadata(hir, plan);
    if (requirements.supports_final_state_queries) {
        plan.final_tableau = hir.final_tableau;
    }
    CoordinateFrame coordinates(hir.num_qubits);
    SymbolicPauliFrame symbolic_frame(hir.num_qubits, requirements.symbol_count);
    DerivedSymbolEmitter derived(plan, requirements.symbol_count);
    std::vector<PlanningRecord> records(static_cast<size_t>(hir.num_measurements) +
                                        hir.num_hidden_measurements);
    std::vector<PendingObservable> observables(hir.num_observables);
    // Values of records that READOUT_NOISE overwrote after an observable read
    // them, by record and generation.
    std::map<std::pair<uint32_t, uint32_t>, AffineBool> overwritten_records;
    std::vector<const AffineBool*> parity_values;

    auto require_record = [&](RecordSlot record, size_t operation_index) -> const AffineBool& {
        const uint32_t record_index = index(record);
        if (record_index >= records.size() || !records[record_index].value.has_value()) {
            throw std::invalid_argument("sampling planner operation " +
                                        std::to_string(operation_index) + " reads record " +
                                        std::to_string(record_index) + " before assignment");
        }
        return *records[record_index].value;
    };

    // Whether a later operation reads this record over HIR symbols.
    const auto keeps_expanded = [&](RecordSlot record) {
        const uint32_t record_index = index(record);
        return record_index < requirements.expanded_record_last_use.size() &&
               requirements.expanded_record_last_use[record_index].has_value();
    };

    auto require_expanded = [&](RecordSlot record, size_t operation_index) -> const PackedParity& {
        (void)require_record(record, operation_index);
        const PlanningRecord& planned = records[index(record)];
        if (!planned.expanded.has_value()) {
            throw std::logic_error("sampling planner record prepass missed a reader of record " +
                                   std::to_string(index(record)));
        }
        return *planned.expanded;
    };

    // Frees a record's value over HIR symbols once its last reader has run.
    // A few freed parities are kept so the next long record reuses a buffer.
    constexpr size_t kMaxSpareParities = 64;
    std::vector<PackedParity> spare_parities;
    auto release_expanded = [&](RecordSlot record, size_t operation_index) {
        std::optional<PackedParity>& expanded = records[index(record)].expanded;
        if (requirements.expanded_record_last_use[index(record)] == operation_index &&
            expanded.has_value()) {
            if (spare_parities.size() < kMaxSpareParities) {
                spare_parities.push_back(std::move(*expanded));
            }
            expanded.reset();
        }
    };

    auto assign_record = [&](RecordSlot record, AffineBool value,
                             std::optional<PackedParity> expanded, size_t operation_index) {
        const uint32_t record_index = index(record);
        if (record_index >= records.size()) {
            throw std::invalid_argument("sampling planner operation " +
                                        std::to_string(operation_index) + " writes record " +
                                        std::to_string(record_index) + " out of range");
        }
        records[record_index].value = std::move(value);
        records[record_index].expanded = std::move(expanded);
    };

    auto record_parity = [&](const std::vector<uint32_t>& target_records,
                             size_t operation_index) -> AffineBool {
        parity_values.clear();
        parity_values.reserve(target_records.size());
        for (uint32_t record : target_records) {
            parity_values.push_back(&require_record(RecordSlot{record}, operation_index));
        }
        return AffineBool::xor_all(parity_values);
    };

    uint32_t active_width = plan.initial_active_width;
    std::optional<FrameRegions> regions;
    if (options.runtime_frame && runtime_frame_unsupported_reason(hir).empty()) {
        regions.emplace(hir, plan, active_width, coordinates, symbolic_frame,
                        requirements.symbol_count, derived);
    }
    // The symbolic frame takes every Pauli correction that depends on the shot.
    const auto apply_frame_pauli = [&](MaskView x, MaskView z, const auto& condition) {
        symbolic_frame.apply(x, z, condition);
        if (regions) {
            regions->note_frame_update(x, z, condition);
        }
    };
    PackedParity sign;
    uint32_t detector_index = 0;
    uint32_t next_noise_site = 0;
    uint32_t next_instrument_site = 0;
    bool supports_final_state_queries = true;
    bool final_coordinates_changed = false;
    for (size_t i = 0; i < hir.ops.size(); ++i) {
        const HeisenbergOp& op = hir.ops[i];
        const std::span<const uint32_t> source_lines =
            plan.source_map.has_value() ? source_lines_for(hir, i) : std::span<const uint32_t>{};
        supports_final_state_queries &= operation_supports_final_state_queries(op.op_type());
        derived.set_enabled(!requirements.last_instrument_op.has_value() ||
                            i > *requirements.last_instrument_op);
        switch (op.op_type()) {
            case OpType::T_GATE: {
                const double half_turns = op.is_dagger() ? -0.25 : 0.25;
                if (regions) {
                    regions->add_t_gate(i, half_turns, noise_signs.sign_for(i, next_noise_site));
                    break;
                }
                dense.load(hir.mask_view(op));
                final_coordinates_changed |= process_rotation(
                    dense.x(), dense.z(), half_turns, noise_signs.sign_for(i, next_noise_site),
                    plan, active_width, coordinates, symbolic_frame, derived, source_lines);
                break;
            }
            case OpType::PHASE_ROTATION: {
                if (const auto quarter = regions ? quarter_turn(op.alpha()) : std::nullopt) {
                    regions->add_t_gate(i, *quarter, noise_signs.sign_for(i, next_noise_site));
                    break;
                }
                dense.load(hir.mask_view(op));
                if (regions && regions->begin_operation(source_lines)) {
                    ResolvedPauli resolved = resolve_pauli(dense.x(), dense.z(),
                                                           noise_signs.sign_for(i, next_noise_site),
                                                           coordinates, symbolic_frame);
                    resolved.sign = derived.shorten(dense.x(), dense.z(), std::move(resolved.sign),
                                                    active_width, source_lines);
                    regions->rotate(std::move(resolved), op.alpha(), source_lines);
                    break;
                }
                final_coordinates_changed |= process_rotation(
                    dense.x(), dense.z(), op.alpha(), noise_signs.sign_for(i, next_noise_site),
                    plan, active_width, coordinates, symbolic_frame, derived, source_lines);
                break;
            }
            case OpType::MEASURE: {
                const RecordSlot record{static_cast<uint32_t>(op.meas_record_idx())};
                const SymbolId branch = reserve_symbol(plan);
                dense.load(hir.mask_view(op));
                const bool live_frame = regions && regions->begin_operation(source_lines);
                // The sign stays packed: after many rounds on unreset qubits
                // it holds every earlier fault and outcome.
                symbolic_frame.read_sign(dense.x(), dense.z(), sign);
                sign ^= noise_signs.sign_for(i, next_noise_site);
                Pauli body = coordinates.to_current(dense.x(), dense.z());
                sign ^= body.sign();
                body.set_sign(false);
                const ResolvedPauli resolved{
                    std::move(body),
                    derived.shorten(dense.x(), dense.z(), sign, active_width, source_lines)};
                AffineBool outcome =
                    live_frame ? regions->measure(resolved, record, branch, source_lines)
                               : process_measurement(resolved, record, branch, plan, active_width,
                                                     coordinates, symbolic_frame, source_lines);
                std::optional<PackedParity> expanded;
                if (keeps_expanded(record)) {
                    // The outcome is the written sign, plus the branch symbol
                    // when the measurement is random.
                    sign ^= outcome ^ resolved.sign;
                    if (spare_parities.empty()) {
                        expanded = sign;
                    } else {
                        expanded = std::move(spare_parities.back());
                        spare_parities.pop_back();
                        expanded->assign(sign);
                    }
                }
                assign_record(record, std::move(outcome), std::move(expanded), i);
                break;
            }
            case OpType::CONDITIONAL_PAULI: {
                const RecordSlot controller{static_cast<uint32_t>(op.controlling_meas())};
                dense.load(hir.mask_view(op));
                apply_frame_pauli(dense.x(), dense.z(), require_expanded(controller, i));
                release_expanded(controller, i);
                break;
            }
            case OpType::CONDITIONAL_CLIFFORD: {
                if (!regions) {
                    const std::string_view unsupported =
                        options.runtime_frame ? runtime_frame_unsupported_reason(hir) : "";
                    throw std::invalid_argument(
                        "a conditioned gate other than a Pauli needs a runtime Clifford frame" +
                        (unsupported.empty() ? "; compile with runtime_frame=True or "
                                               "runtime_frame=\"auto\""
                                             : ", but " + std::string(unsupported)));
                }
                const RecordSlot controller{static_cast<uint32_t>(op.controlling_meas())};
                AffineBool condition = require_expanded(controller, i).to_affine();
                release_expanded(controller, i);
                if (condition == AffineBool(false)) {
                    break;
                }
                regions->begin_operation(source_lines);
                regions->conditional_quarter_turn(i, std::move(condition), source_lines);
                break;
            }
            case OpType::CONDITIONAL_ROTATION: {
                if (!regions) {
                    const std::string_view unsupported =
                        options.runtime_frame ? runtime_frame_unsupported_reason(hir) : "";
                    throw std::invalid_argument(
                        "a conditioned gate other than a Pauli needs a runtime Clifford frame" +
                        (unsupported.empty() ? "; compile with runtime_frame=True or "
                                               "runtime_frame=\"auto\""
                                             : ", but " + std::string(unsupported)));
                }
                const RecordSlot controller{static_cast<uint32_t>(op.controlling_meas())};
                AffineBool condition =
                    require_expanded(controller, i).to_affine() ^ op.is_inverted();
                release_expanded(controller, i);
                if (condition == AffineBool(false)) {
                    break;
                }
                const double alpha = hir.conditional_rotation_angle(op);
                if (condition == AffineBool(true)) {
                    const double rem = std::remainder(alpha, 2.0);
                    if (rem == 0.25 || rem == -0.25) {
                        regions->add_t_gate(i, rem, noise_signs.sign_for(i, next_noise_site));
                        break;
                    }
                }
                regions->begin_operation(source_lines);
                regions->conditional_rotation(i, alpha, std::move(condition), source_lines);
                break;
            }
            case OpType::RECORD_PARITY: {
                const RecordSlot record{static_cast<uint32_t>(op.meas_record_idx())};
                const uint32_t targets_index = op.parity_target_list_idx();
                if (targets_index >= hir.parity_targets.size()) {
                    throw std::invalid_argument("sampling planner parity record is out of range");
                }
                const std::vector<uint32_t>& targets = hir.parity_targets[targets_index];
                AffineBool value = record_parity(targets, i) ^ op.is_inverted();
                // Inputs written as a full parity and as its name do not cancel
                // each other, so the parity over HIR symbols can be the shorter
                // of the two.
                PackedParity expanded;
                expanded ^= op.is_inverted();
                for (uint32_t target : targets) {
                    expanded ^= require_expanded(RecordSlot{target}, i);
                }
                for (uint32_t target : targets) {
                    release_expanded(RecordSlot{target}, i);
                }
                if (expanded.num_terms() < value.terms().size()) {
                    value = expanded.to_affine();
                }
                if (derived.enabled() && value.terms().size() > kMaxInlineRecordTerms) {
                    const bool constant = value.constant();
                    const SymbolId symbol =
                        derived.emit(AffineBool::from_canonical_terms(false, value.terms()),
                                     active_width, source_lines);
                    value = AffineBool::symbol(symbol) ^ constant;
                }
                append_action(
                    plan, PlannedAction{active_width, active_width, RecordClassical{value, record}},
                    source_lines);
                assign_record(record, std::move(value),
                              keeps_expanded(record)
                                  ? std::optional<PackedParity>(std::move(expanded))
                                  : std::nullopt,
                              i);
                break;
            }
            case OpType::RECORD_TABLE: {
                const uint32_t call_idx = op.table_call_idx();
                assert(call_idx < hir.table_calls.size());
                const ControlTableCall& call = hir.table_calls[call_idx];
                if (call.table_idx >= hir.control_tables.size() ||
                    call.first_meas_record != op.table_first_meas_record()) {
                    throw std::invalid_argument(
                        "sampling planner control table call metadata is inconsistent");
                }
                const ControlTable& table = hir.control_tables[call.table_idx];
                if (call.input_records.size() != table.num_inputs) {
                    throw std::invalid_argument(
                        "sampling planner control table call input count disagrees with table");
                }
                if (static_cast<uint32_t>(std::bit_width(
                        control_table_max_entries[call.table_idx])) > call.num_outputs) {
                    throw std::invalid_argument(
                        "sampling planner control table entry exceeds output bit count");
                }
                std::vector<AffineBool> inputs;
                inputs.reserve(call.input_records.size());
                for (size_t k = 0; k < call.input_records.size(); ++k) {
                    const bool invert = ((call.invert_mask >> k) & 1U) != 0;
                    inputs.push_back(require_record(RecordSlot{call.input_records[k]}, i) ^ invert);
                }
                std::vector<SymbolId> outputs;
                std::vector<RecordSlot> table_records;
                outputs.reserve(call.num_outputs);
                table_records.reserve(call.num_outputs);
                for (uint8_t j = 0; j < call.num_outputs; ++j) {
                    const SymbolId symbol = reserve_symbol(plan);
                    define_symbol(plan, symbol, SymbolKind::ControlTable);
                    const RecordSlot record{call.first_meas_record + j};
                    assign_record(record, AffineBool::symbol(symbol),
                                  keeps_expanded(record)
                                      ? std::optional<PackedParity>(AffineBool::symbol(symbol))
                                      : std::nullopt,
                                  i);
                    outputs.push_back(symbol);
                    table_records.push_back(record);
                }
                append_action(plan,
                              PlannedAction{active_width, active_width,
                                            LookupControlTable{
                                                ControlTableId{call.table_idx}, std::move(inputs),
                                                std::move(outputs), std::move(table_records)}},
                              source_lines);
                break;
            }
            case OpType::NOISE: {
                const uint32_t site_index = static_cast<uint32_t>(op.noise_site_idx());
                assert(site_index == next_noise_site && site_index < hir.noise_sites.size());
                ++next_noise_site;
                const NoiseSite& hir_site = hir.noise_sites[site_index];
                noise_signs.check_symbols(site_index, plan.symbols.size());
                PresampledNoiseSite& plan_site = plan.presampled_noise_sites[site_index];
                plan_site.outcomes.reserve(hir_site.channels.size());
                for (const NoiseChannel& channel : hir_site.channels) {
                    if (channel.prob == 0.0) {
                        continue;
                    }
                    const SymbolId symbol{static_cast<uint32_t>(plan.symbols.size())};
                    plan.symbols.push_back(SymbolKind::Presampled);
                    plan_site.outcomes.push_back(PresampledNoiseOutcome{symbol, channel.prob});
                    dense.load(hir.noise_channel_masks.at(channel.mask));
                    apply_frame_pauli(dense.x(), dense.z(), AffineBool::symbol(symbol));
                }
                break;
            }
            case OpType::READOUT_NOISE: {
                const uint32_t entry_index = static_cast<uint32_t>(op.readout_noise_idx());
                if (entry_index >= hir.readout_noise.size()) {
                    throw std::invalid_argument("sampling planner readout entry is out of range");
                }
                const ReadoutNoiseEntry& entry = hir.readout_noise[entry_index];
                const RecordSlot record{entry.meas_idx};
                const SymbolId flip = reserve_symbol(plan);
                const AffineBool source = require_record(record, i);
                if (entry.prob_zero_to_one == 0.0 && entry.prob_one_to_zero == 0.0) {
                    break;
                }
                define_symbol(plan, flip, SymbolKind::Readout);
                append_action(
                    plan,
                    PlannedAction{active_width, active_width,
                                  ApplyReadoutNoise{flip, source, record, entry.prob_zero_to_one,
                                                    entry.prob_one_to_zero, entry_index}},
                    source_lines);
                PlanningRecord& updated = records[index(record)];
                if (updated.snapshot_taken) {
                    overwritten_records.try_emplace({index(record), updated.generation}, source);
                    updated.snapshot_taken = false;
                }
                updated.value = source ^ AffineBool::symbol(flip);
                if (updated.expanded.has_value()) {
                    *updated.expanded ^= AffineBool::symbol(flip);
                }
                ++updated.generation;
                break;
            }
            case OpType::INSTRUMENT: {
                const uint32_t site_index = static_cast<uint32_t>(op.instrument_site_idx());
                if (site_index >= hir.instrument_sites.size() ||
                    site_index != next_instrument_site) {
                    throw std::invalid_argument(
                        "sampling planner instrument site is out of range or circuit order");
                }
                const InstrumentSite& site = hir.instrument_sites[site_index];
                if (site.destination_flip_mask == kNoMask) {
                    throw std::invalid_argument(
                        "sampling planner instrument omits its destination flip");
                }
                process_instrument(hir, op, next_noise_site, plan, active_width, coordinates,
                                   symbolic_frame, dense, source_lines);
                ++next_instrument_site;
                break;
            }
            case OpType::DETECTOR: {
                const uint32_t targets_index = static_cast<uint32_t>(op.detector_idx());
                if (targets_index >= hir.detector_targets.size() ||
                    detector_index >= hir.num_detectors) {
                    throw std::invalid_argument("sampling planner detector is out of range");
                }
                const std::vector<uint32_t>& targets = hir.detector_targets[targets_index];
                for (uint32_t record : targets) {
                    (void)require_record(RecordSlot{record}, i);
                }
                const bool expected = option_bit(options.expected_detectors, detector_index);
                const bool postselected = option_bit(options.postselection_mask, detector_index);
                append_action(
                    plan,
                    PlannedAction{active_width, active_width,
                                  WriteDetector{make_record_parity(targets, expected),
                                                DetectorSlot{detector_index}, postselected}},
                    source_lines);
                ++detector_index;
                break;
            }
            case OpType::OBSERVABLE: {
                const uint32_t targets_index = op.observable_target_list_idx();
                const uint32_t observable_index = static_cast<uint32_t>(op.observable_idx());
                if (targets_index >= hir.observable_targets.size() ||
                    observable_index >= hir.num_observables) {
                    throw std::invalid_argument("sampling planner observable is out of range");
                }
                PendingObservable& pending = observables[observable_index];
                for (uint32_t record : hir.observable_targets[targets_index]) {
                    (void)require_record(RecordSlot{record}, i);
                    records[record].snapshot_taken = true;
                    pending.record_snapshots.push_back({record, records[record].generation});
                }
                if (plan.source_map.has_value()) {
                    pending.source_lines.insert(pending.source_lines.end(), source_lines.begin(),
                                                source_lines.end());
                }
                break;
            }
            case OpType::EXP_VAL: {
                const uint32_t exp_val_index = static_cast<uint32_t>(op.exp_val_idx());
                if (exp_val_index >= hir.num_exp_vals) {
                    throw std::invalid_argument(
                        "sampling planner expectation slot is out of range");
                }
                const ExpValSlot slot{exp_val_index};
                dense.load(hir.mask_view(op));
                const bool live_frame = regions && regions->begin_operation(source_lines);
                ResolvedPauli resolved =
                    resolve_pauli(dense.x(), dense.z(), noise_signs.sign_for(i, next_noise_site),
                                  coordinates, symbolic_frame);
                // X support on a dormant coordinate makes the expectation zero
                // and leaves the sign unused.
                if (!first_x_at_or_above(resolved.body,
                                         live_frame ? regions->frame_width() : active_width)
                         .has_value()) {
                    resolved.sign = derived.shorten(dense.x(), dense.z(), std::move(resolved.sign),
                                                    active_width, source_lines);
                }
                if (live_frame) {
                    regions->write_expectation(std::move(resolved), slot, source_lines);
                    break;
                }
                const bool is_zero = first_x_at_or_above(resolved.body, active_width).has_value();
                append_action(
                    plan,
                    PlannedAction{active_width, active_width,
                                  WriteExpectationValue{
                                      is_zero ? std::nullopt
                                              : std::optional<ActiveExpectation>{ActiveExpectation{
                                                    active_projection(resolved.body, active_width),
                                                    std::move(resolved.sign)}},
                                      slot}},
                    source_lines);
                break;
            }
            case OpType::NUM_OP_TYPES:
                throw std::invalid_argument("sampling planner does not support HIR operation " +
                                            op_type_to_str(op.op_type()) + " at index " +
                                            std::to_string(i));
        }
    }

    if (regions) {
        regions->flush();
        final_coordinates_changed |= regions->coordinates_changed();
    }

    if (plan.symbols.size() != requirements.symbol_count) {
        throw std::logic_error("sampling planner symbol prepass disagrees with HIR lowering");
    }
    plan.symbols.resize(static_cast<size_t>(requirements.symbol_count) + derived.count(),
                        SymbolKind::Derived);
    if (regions) {
        regions->finish();
    }
    if (supports_final_state_queries != requirements.supports_final_state_queries) {
        throw std::logic_error("sampling planner final-state prepass disagrees with HIR lowering");
    }
    if (detector_index != hir.num_detectors) {
        throw std::invalid_argument("sampling planner detector count is inconsistent with HIR");
    }
    if (next_noise_site != hir.noise_sites.size()) {
        throw std::invalid_argument("sampling planner noise-site table is inconsistent with HIR");
    }
    if (next_instrument_site != hir.instrument_sites.size()) {
        throw std::invalid_argument(
            "sampling planner instrument-site table is inconsistent with HIR");
    }
    for (uint32_t observable = 0; observable < observables.size(); ++observable) {
        PendingObservable& pending = observables[observable];
        const bool expected = option_bit(options.expected_observables, observable);
        canonicalize_record_snapshots(pending.record_snapshots);
        const bool records_are_current =
            std::ranges::all_of(pending.record_snapshots, [&](const auto& reference) {
                return reference.generation == records[reference.record].generation;
            });
        ObservableValue outcome;
        if (records_are_current) {
            std::vector<uint32_t> snapshot_records;
            snapshot_records.reserve(pending.record_snapshots.size());
            for (const ObservableRecordReference& reference : pending.record_snapshots) {
                snapshot_records.push_back(reference.record);
            }
            outcome = make_record_parity(snapshot_records, expected);
        } else {
            parity_values.clear();
            parity_values.reserve(pending.record_snapshots.size());
            for (const ObservableRecordReference& reference : pending.record_snapshots) {
                const PlanningRecord& current = records[reference.record];
                parity_values.push_back(
                    reference.generation == current.generation
                        ? &*current.value
                        : &overwritten_records.at({reference.record, reference.generation}));
            }
            outcome = AffineBool::xor_all(parity_values, expected);
        }
        const std::span<const uint32_t> source_lines =
            plan.source_map.has_value() ? std::span<const uint32_t>(pending.source_lines)
                                        : std::span<const uint32_t>{};
        append_action(
            plan,
            PlannedAction{active_width, active_width,
                          WriteObservable{std::move(outcome), ObservableSlot{observable}}},
            source_lines);
    }

    if (plan.final_tableau.has_value() && final_coordinates_changed) {
        const Tableau& coordinates_to_physical = coordinates.current_to_initial();
        plan.final_tableau = coordinates_to_physical.then(*plan.final_tableau);
    }

    // CPU and HIP executable construction validate both compiler-produced and
    // externally assembled plans before execution. Repeating that full scan
    // here makes the normal compile path validate the same plan twice.
    return plan;
}

}  // namespace clifft::sampling
