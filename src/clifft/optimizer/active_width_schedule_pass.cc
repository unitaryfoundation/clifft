#include "clifft/optimizer/active_width_schedule_pass.h"

#include "clifft/optimizer/active_width_analysis.h"
#include "clifft/optimizer/schedule_dependence.h"
#include "clifft/util/numeric.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace clifft {

namespace {

// Search branches only on ready operations that increase active width.
// Closure eagerly runs the remaining ready ops in original-index order.
// A conditioned Clifford can change which rotations expand, so this greedy
// step can miss a better order. Speculative steps apply each turn immediately
// so undo needs only the subspace and frame count. The final comparison uses
// the full width analysis for both orders.

// Swept executions control beam narrowing; exceeding either the swept-op budget
// or the classification-probe backstop switches remaining search to greedy mode.
struct SearchWork {
    std::optional<double> limit;
    size_t swept_ops = 0;
    size_t probes = 0;
    size_t probe_limit = std::numeric_limits<size_t>::max();
    // Hints are rechecked against each current basis, so speculative branches
    // can share them without copying or undoing them with the search state.
    std::vector<uint32_t> anticommuting_rows;

    [[nodiscard]] bool greedy() const {
        return (limit && static_cast<double>(swept_ops) > *limit) || probes >= probe_limit;
    }
    [[nodiscard]] bool narrow() const {
        return (limit && static_cast<double>(swept_ops) > 0.5 * *limit) || probes >= probe_limit;
    }
};

// Offsets into a shared undo log avoid allocating a successor list per step.
struct UndoStep {
    uint32_t op = 0;
    uint32_t newly_ready_count = 0;
};

// Tracks executed and ready ops for speculative execute/undo steps. Bitsets
// avoid per-update allocations; scan hints skip prefixes already known to be empty.
//
// Within a closure sweep, a rotation anticommuting with S stays expanding
// while S only grows. Frame activations also depend on the frame count.
class SearchFrontier {
  public:
    explicit SearchFrontier(const detail::ScheduleDependence& dependence);

    [[nodiscard]] bool is_ready(uint32_t op) const {
        return (ready_bits_[op / 64] & (uint64_t{1} << (op % 64))) != 0;
    }
    [[nodiscard]] uint32_t num_ops() const {
        return static_cast<uint32_t>(remaining_preds_.size());
    }

    // Returns the first ready op, or num_ops(), and caches the scan position.
    [[nodiscard]] uint32_t lowest_ready() const;

    [[nodiscard]] bool has_single_ready() const;

    // Cached expansion results are valid only within the current closure sweep.
    void reset_expanding_memo();
    void note_expanding(uint32_t op);

    // First ready op not already known to expand, or nullopt if none remains.
    [[nodiscard]] std::optional<uint32_t> first_candidate();

    [[nodiscard]] const std::vector<uint64_t>& executed_bits() const { return executed_; }
    [[nodiscard]] const std::vector<uint64_t>& ready_bits() const { return ready_bits_; }
    [[nodiscard]] size_t executed_count() const { return executed_count_; }

    // Append newly ready successors to the shared log and return their count
    // so undo() can reverse this step without a separate allocation.
    uint32_t execute(uint32_t op, std::vector<uint32_t>& newly_ready_log);

    // Reverses exactly an execute() call that appended `newly_ready_count`
    // entries to the end of `newly_ready_log`, popping them back off.
    void undo(uint32_t op, uint32_t newly_ready_count, std::vector<uint32_t>& newly_ready_log);

  private:
    void mark_ready(uint32_t op);
    void mark_not_ready(uint32_t op);

    const detail::ScheduleDependence* dependence_;
    std::vector<uint64_t> executed_;
    std::vector<uint32_t> remaining_preds_;
    std::vector<uint64_t> ready_bits_;
    mutable uint32_t lowest_ready_hint_ = 0;
    size_t executed_count_ = 0;
    std::vector<uint64_t> known_expanding_bits_;
    uint32_t expanding_begin_ = 0;
    uint32_t expanding_end_ = 0;
    uint32_t candidate_hint_ = 0;
};

void bitset_set(std::vector<uint64_t>& bits, uint32_t index) {
    bits[index / 64] |= (uint64_t{1} << (index % 64));
}

void bitset_clear(std::vector<uint64_t>& bits, uint32_t index) {
    bits[index / 64] &= ~(uint64_t{1} << (index % 64));
}

SearchFrontier::SearchFrontier(const detail::ScheduleDependence& dependence)
    : dependence_(&dependence),
      executed_((dependence.num_ops() + 63) / 64, 0),
      remaining_preds_(dependence.num_ops()),
      ready_bits_((dependence.num_ops() + 63) / 64, 0),
      known_expanding_bits_((dependence.num_ops() + 63) / 64, 0),
      expanding_begin_(static_cast<uint32_t>(known_expanding_bits_.size())) {
    for (uint32_t op = 0; op < dependence.num_ops(); ++op) {
        remaining_preds_[op] = static_cast<uint32_t>(dependence.predecessors(op).size());
        if (remaining_preds_[op] == 0) {
            mark_ready(op);
        }
    }
}

void SearchFrontier::mark_ready(uint32_t op) {
    bitset_set(ready_bits_, op);
    lowest_ready_hint_ = std::min(lowest_ready_hint_, op);
    candidate_hint_ = std::min(candidate_hint_, op);
}

void SearchFrontier::mark_not_ready(uint32_t op) {
    bitset_clear(ready_bits_, op);
    // Keep hints as lower bounds; defer finding the next ready bit until queried.
    if (op == lowest_ready_hint_) {
        ++lowest_ready_hint_;
    }
    if (op == candidate_hint_) {
        ++candidate_hint_;
    }
}

uint32_t SearchFrontier::lowest_ready() const {
    lowest_ready_hint_ =
        std::min(num_ops(), lowest_bit_at_or_above(MaskView{ready_bits_}, lowest_ready_hint_));
    assert((lowest_ready_hint_ == num_ops() || is_ready(lowest_ready_hint_)) &&
           "lowest_ready() must return num_ops() or an actually ready op");
    return lowest_ready_hint_;
}

bool SearchFrontier::has_single_ready() const {
    const uint32_t first = lowest_ready();
    if (first == num_ops() || !std::has_single_bit(ready_bits_[first / 64])) {
        return false;
    }
    // Stop on a second nonempty word instead of allocating a ready-op snapshot.
    for (size_t word = first / 64 + 1; word < ready_bits_.size(); ++word) {
        if (ready_bits_[word] != 0) {
            return false;
        }
    }
    return true;
}

void SearchFrontier::reset_expanding_memo() {
    if (expanding_begin_ < expanding_end_) {
        std::fill(known_expanding_bits_.begin() + expanding_begin_,
                  known_expanding_bits_.begin() + expanding_end_, uint64_t{0});
        expanding_begin_ = static_cast<uint32_t>(known_expanding_bits_.size());
        expanding_end_ = 0;
    }
    // Every candidate is ready, so the ready hint is also a candidate lower bound.
    candidate_hint_ = lowest_ready_hint_;
}

void SearchFrontier::note_expanding(uint32_t op) {
    const uint32_t word = op / 64;
    known_expanding_bits_[word] |= (uint64_t{1} << (op % 64));
    expanding_begin_ = std::min(expanding_begin_, word);
    expanding_end_ = std::max(expanding_end_, word + 1);
    if (op == candidate_hint_) {
        ++candidate_hint_;
    }
}

std::optional<uint32_t> SearchFrontier::first_candidate() {
    uint32_t word = candidate_hint_ / 64;
    if (word >= ready_bits_.size()) {
        candidate_hint_ = num_ops();
        return std::nullopt;
    }
    uint64_t pending = (ready_bits_[word] & ~known_expanding_bits_[word]) &
                       (~uint64_t{0} << (candidate_hint_ % 64));
    while (pending == 0) {
        ++word;
        if (word >= ready_bits_.size()) {
            candidate_hint_ = num_ops();
            return std::nullopt;
        }
        pending = ready_bits_[word] & ~known_expanding_bits_[word];
    }
    candidate_hint_ = 64 * word + static_cast<uint32_t>(std::countr_zero(pending));
    return candidate_hint_;
}

uint32_t SearchFrontier::execute(uint32_t op, std::vector<uint32_t>& newly_ready_log) {
    assert(is_ready(op) && "execute() called on a non-ready op");
    mark_not_ready(op);
    bitset_set(executed_, op);
    ++executed_count_;

    uint32_t count = 0;
    for (uint32_t succ : dependence_->successors(op)) {
        if (--remaining_preds_[succ] == 0) {
            mark_ready(succ);
            newly_ready_log.push_back(succ);
            ++count;
        }
    }
    return count;
}

void SearchFrontier::undo(uint32_t op, uint32_t newly_ready_count,
                          std::vector<uint32_t>& newly_ready_log) {
    for (uint32_t succ : dependence_->successors(op)) {
        ++remaining_preds_[succ];
    }

    assert(newly_ready_log.size() >= newly_ready_count &&
           "undo() asked to reverse more newly-ready entries than the log holds");
    for (uint32_t i = 0; i < newly_ready_count; ++i) {
        mark_not_ready(newly_ready_log.back());
        newly_ready_log.pop_back();
    }

    bitset_clear(executed_, op);
    --executed_count_;
    // Restoring an earlier op may lower both scan hints.
    mark_ready(op);
}

void undo_all(SearchFrontier& frontier, const std::vector<UndoStep>& log,
              std::vector<uint32_t>& newly_ready_log) {
    for (auto it = log.rbegin(); it != log.rend(); ++it) {
        frontier.undo(it->op, it->newly_ready_count, newly_ready_log);
    }
}

// Lowest-index ready op that is not expanding, or nullopt when every
// currently ready op is expanding.
std::optional<uint32_t> find_ready_non_expanding(const HirModule& hir, SearchFrontier& frontier,
                                                 const DormantSubspace& subspace,
                                                 SearchWork& work) {
    // The bitset scan skips ops whose expansion verdict is still valid.
    while (const std::optional<uint32_t> op = frontier.first_candidate()) {
        ++work.probes;
        if (detail::is_expanding(hir, hir.ops[*op], subspace, work.anticommuting_rows[*op])) {
            frontier.note_expanding(*op);
            continue;
        }
        return op;
    }
    return std::nullopt;
}

// Log executions for speculative undo. Recheck expansions when a measurement
// replaces a generator or the number of dormant frame coordinates changes.
void run_closure(const HirModule& hir, SearchFrontier& frontier, DormantSubspace& subspace,
                 std::vector<uint32_t>& order, std::vector<UndoStep>& log,
                 std::vector<uint32_t>& newly_ready_log, SearchWork& work, uint32_t& peak,
                 double& dense_work, DormantSubspace::UndoLog* subspace_undo = nullptr) {
    frontier.reset_expanding_memo();
    while (const std::optional<uint32_t> op =
               find_ready_non_expanding(hir, frontier, subspace, work)) {
        const uint32_t newly_ready_count = frontier.execute(*op, newly_ready_log);
        log.push_back(UndoStep{*op, newly_ready_count});
        order.push_back(*op);
        ++work.swept_ops;
        const uint32_t frame_before = subspace.frame_coordinates();
        const WidthTransition transition =
            detail::apply_non_expanding(hir, hir.ops[*op], subspace, subspace_undo);
        assert(!transition.expands() &&
               "find_ready_non_expanding chose an op classify_and_apply treats as expanding");
        if (transition.effect == WidthEffect::MeasureDormantRandom ||
            subspace.frame_coordinates() != frame_before) {
            frontier.reset_expanding_memo();
        }
        peak = std::max(peak, transition.after);
        dense_work +=
            detail::dense_work_contribution(transition.effect, transition.before, transition.after);
    }
}

// A partial schedule after closure, with accumulated costs and replay state.
// WorkingSubspace holds the one dense dormant subspace that scoring and
// replay operate on; a state keeps a snapshot of its own only while the
// search holds several states.

struct BeamState {
    explicit BeamState(SearchFrontier frontier_in) : frontier(std::move(frontier_in)) {}

    SearchFrontier frontier;
    // Empty while the working subspace is the only copy of this state's.
    std::optional<DormantSubspace::Snapshot> subspace;
    // Distinguishes states so the working subspace knows which one it holds.
    uint64_t id = 0;
    uint32_t peak = 0;
    double dense_work = 0.0;
    std::vector<uint32_t> order;
};

// The dense dormant subspace shared by every beam state. A dense subspace
// costs O(num_qubits^2) bits, so the search keeps one and moves it between
// states instead of giving each state its own. A lone state needs no
// snapshot: the working subspace is its subspace, so a search that keeps one
// state never snapshots or restores.
class WorkingSubspace {
  public:
    explicit WorkingSubspace(uint32_t num_qubits) : subspace_(num_qubits) {}

    // The dense subspace before any state exists: the span of Z on every qubit.
    DormantSubspace& initial() {
        assert(next_id_ == 1 && "the working subspace already holds a beam state");
        return subspace_;
    }

    // Make the dense subspace equal to the state's, then return it. The
    // caller must either leave it unchanged or call adopt() afterwards.
    DormantSubspace& load(const BeamState& state) {
        if (loaded_ != state.id) {
            assert(state.subspace.has_value() && "a state left without a snapshot was evicted");
            subspace_.restore(*state.subspace);
            loaded_ = state.id;
        }
        return subspace_;
    }

    // Make the dense subspace, as left by the caller, the state's subspace.
    // Any earlier snapshot of the state is stale and is dropped.
    void adopt(BeamState& state) {
        state.id = next_id_++;
        state.subspace.reset();
        loaded_ = state.id;
    }

    // Give the state a snapshot so the dense subspace can move to another
    // state and come back.
    void save(BeamState& state) {
        if (!state.subspace.has_value()) {
            assert(loaded_ == state.id && "only the loaded state can lack a snapshot");
            state.subspace = subspace_.snapshot();
        }
    }

  private:
    DormantSubspace subspace_;
    // Beam states take ids from one upward; zero matches no state.
    uint64_t loaded_ = 0;
    uint64_t next_id_ = 1;
};

BeamState make_initial_beam_state(const HirModule& hir,
                                  const detail::ScheduleDependence& dependence,
                                  WorkingSubspace& working, SearchWork& work) {
    BeamState state{SearchFrontier(dependence)};
    std::vector<UndoStep> discarded_log;
    std::vector<uint32_t> discarded_newly_ready;
    run_closure(hir, state.frontier, working.initial(), state.order, discarded_log,
                discarded_newly_ready, work, state.peak, state.dense_work);
    working.adopt(state);
    return state;
}

// Scoring mutates and undoes the frontier, so iterate a snapshot. Original-index
// order makes exploration reproducible even when the budget ends mid-search.
std::vector<uint32_t> ready_ops_snapshot(const SearchFrontier& frontier) {
    std::vector<uint32_t> ready;
    const uint32_t start = frontier.lowest_ready();
    if (start < frontier.num_ops()) {
        for_each_set_bit(MaskView{frontier.ready_bits()}, start / 64,
                         static_cast<uint32_t>(frontier.ready_bits().size()),
                         [&](uint32_t op) { ready.push_back(op); });
    }
    return ready;
}

// With no dormant frame coordinates, each ready expansion defines a nonzero
// linear form on S by commutation. Choosing one restricts S to its kernel.
// Over GF(2) only the same nonzero form vanishes on that kernel. A unique
// fingerprint thus proves every other ready op still expands. Collisions
// leave the decision to the usual closure sweep.
std::vector<uint8_t> unique_expansions(const HirModule& hir, const DormantSubspace& subspace,
                                       std::span<const uint32_t> ready) {
    std::vector<uint8_t> unique(ready.size());
    if (ready.size() < 2 || subspace.frame_coordinates() != 0) {
        return unique;
    }

    std::vector<std::pair<uint64_t, size_t>> keys;
    keys.reserve(ready.size());
    for (size_t i = 0; i < ready.size(); ++i) {
        const auto axis = hir.mask_view(hir.ops[ready[i]]);
        keys.emplace_back(subspace.commutation_fingerprint(axis), i);
    }
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto [key, index] = keys[i];
        unique[index] = (i == 0 || key != keys[i - 1].first) &&
                        (i + 1 == keys.size() || key != keys[i + 1].first);
    }
    return unique;
}

// A prospective child, scored before cloning the parent's frontier and prefix.
// The executed bitset supports deduplication; ops contains the expansion and closure.
struct ScoredCandidate {
    uint32_t parent_index = 0;
    std::vector<uint32_t> ops;
    std::vector<uint64_t> executed_bits;
    uint32_t width_after_closure = 0;
    uint32_t peak = 0;
    double dense_work = 0.0;
    uint32_t first_op = 0;
};

// A closed parent has only expanding ready ops; no second classification is
// needed. Mutate and roll back both its frontier and subspace so discarded
// candidates never copy either structure. Stop comparing alternatives at the
// swept-op threshold.
std::vector<ScoredCandidate> score_candidates(const HirModule& hir, BeamState& parent,
                                              uint32_t parent_index, WorkingSubspace& working,
                                              SearchWork& work) {
    std::vector<ScoredCandidate> scored;
    DormantSubspace& subspace = working.load(parent);
    DormantSubspace::UndoLog subspace_undo;
    std::vector<UndoStep> log;
    std::vector<uint32_t> newly_ready_log;

    const auto ready = ready_ops_snapshot(parent.frontier);
    std::vector<uint8_t> unique;
    for (size_t i = 0; i < ready.size(); ++i) {
        const uint32_t op = ready[i];
        subspace_undo.clear();
        log.clear();
        newly_ready_log.clear();

        log.push_back(UndoStep{op, parent.frontier.execute(op, newly_ready_log)});
        ++work.swept_ops;
        ScoredCandidate candidate;
        candidate.parent_index = parent_index;
        candidate.first_op = op;
        candidate.ops.push_back(op);

        // If every choice releases a successor, no sweep can be skipped.
        // Compute the fingerprints only when needed, in the parent's basis.
        if (newly_ready_log.empty() && unique.empty()) {
            unique = unique_expansions(hir, subspace, ready);
        }
        const WidthTransition first_transition =
            classify_and_apply(hir, hir.ops[op], subspace, &subspace_undo);
        assert(first_transition.expands() &&
               "score_candidates chose a ready op is_expanding did not classify as expanding");
        candidate.peak = std::max(parent.peak, first_transition.after);
        candidate.dense_work =
            parent.dense_work + detail::dense_work_contribution(first_transition.effect,
                                                                first_transition.before,
                                                                first_transition.after);

        if (newly_ready_log.empty() && unique[i]) {
            // Charge the same probes so the search budget expires at the same point.
            work.probes += ready.size() - 1;
        } else {
            run_closure(hir, parent.frontier, subspace, candidate.ops, log, newly_ready_log, work,
                        candidate.peak, candidate.dense_work, &subspace_undo);
        }

        candidate.width_after_closure = subspace.active_width();
        candidate.executed_bits = parent.frontier.executed_bits();

        subspace.rollback(subspace_undo);
        undo_all(parent.frontier, log, newly_ready_log);
        scored.push_back(std::move(candidate));

        if (work.greedy()) {
            break;
        }
    }
    return scored;
}

// Replay only surviving candidates. Scoring and replay accumulate identical
// transitions in identical order, so even floating-point costs agree exactly.
// Charge replay to the swept-op budget as well as speculative execution.
BeamState materialize_candidate(const HirModule& hir, std::vector<BeamState>& beam,
                                const ScoredCandidate& candidate, bool steal_parent,
                                bool keep_snapshot, WorkingSubspace& working, SearchWork& work) {
    DormantSubspace& subspace = working.load(beam[candidate.parent_index]);
    BeamState state =
        steal_parent ? std::move(beam[candidate.parent_index]) : beam[candidate.parent_index];
    state.order.reserve(state.order.size() + candidate.ops.size());

    // Reuse one log buffer even though replay never needs to undo its entries.
    std::vector<uint32_t> discarded_newly_ready;
    for (uint32_t op : candidate.ops) {
        state.frontier.execute(op, discarded_newly_ready);
        const WidthTransition transition = classify_and_apply(hir, hir.ops[op], subspace);
        state.peak = std::max(state.peak, transition.after);
        state.dense_work +=
            detail::dense_work_contribution(transition.effect, transition.before, transition.after);
        state.order.push_back(op);
        ++work.swept_ops;
    }
    working.adopt(state);
    if (keep_snapshot) {
        working.save(state);
    }

    assert(subspace.active_width() == candidate.width_after_closure &&
           "materialize_candidate's replay disagrees with score_candidates' speculative width");
    assert(state.peak == candidate.peak &&
           "materialize_candidate's replay disagrees with score_candidates' speculative peak");
    assert(
        state.dense_work == candidate.dense_work &&
        "materialize_candidate's replay disagrees with score_candidates' speculative dense work");

    return state;
}

// Break equal-cost ties by the full order for deterministic selection.
bool completed_beats(const BeamState& candidate, const BeamState& incumbent) {
    if (candidate.peak != incumbent.peak) {
        return candidate.peak < incumbent.peak;
    }
    if (candidate.dense_work != incumbent.dense_work) {
        return candidate.dense_work < incumbent.dense_work;
    }
    return candidate.order < incumbent.order;
}

// Compare complete prospective orders to resolve equal-cost duplicates
// independently of which parent generated them.
bool prospective_order_less(const std::vector<BeamState>& beam, const ScoredCandidate& a,
                            const ScoredCandidate& b) {
    const std::vector<uint32_t>& a_parent = beam[a.parent_index].order;
    const std::vector<uint32_t>& b_parent = beam[b.parent_index].order;
    const size_t a_len = a_parent.size() + a.ops.size();
    const size_t b_len = b_parent.size() + b.ops.size();
    for (size_t i = 0; i < a_len && i < b_len; ++i) {
        const uint32_t a_val = i < a_parent.size() ? a_parent[i] : a.ops[i - a_parent.size()];
        const uint32_t b_val = i < b_parent.size() ? b_parent[i] : b.ops[i - b_parent.size()];
        if (a_val != b_val) {
            return a_val < b_val;
        }
    }
    return a_len < b_len;
}

// Strict Pareto dominance: no worse on either cost and better on at least one.
bool dominates(const ScoredCandidate& dominator, const ScoredCandidate& dominated) {
    const bool no_worse =
        dominator.peak <= dominated.peak && dominator.dense_work <= dominated.dense_work;
    const bool strictly_better =
        dominator.peak < dominated.peak || dominator.dense_work < dominated.dense_work;
    return no_worse && strictly_better;
}

// Keep the Pareto front within one executed-set group, with a canonical order
// for equal costs. Groups are small enough for pairwise comparisons.
void append_pareto_front(const std::vector<BeamState>& beam,
                         std::vector<ScoredCandidate>& generation, size_t begin, size_t end,
                         std::vector<ScoredCandidate>& deduped) {
    std::vector<size_t> representatives;
    for (size_t i = begin; i < end; ++i) {
        bool collapsed = false;
        for (size_t& rep : representatives) {
            if (generation[rep].peak == generation[i].peak &&
                generation[rep].dense_work == generation[i].dense_work) {
                if (prospective_order_less(beam, generation[i], generation[rep])) {
                    rep = i;
                }
                collapsed = true;
                break;
            }
        }
        if (!collapsed) {
            representatives.push_back(i);
        }
    }

    for (size_t rep : representatives) {
        bool is_dominated = false;
        for (size_t other : representatives) {
            if (other != rep && dominates(generation[other], generation[rep])) {
                is_dominated = true;
                break;
            }
        }
        if (!is_dominated) {
            deduped.push_back(std::move(generation[rep]));
        }
    }
}

// Narrow the beam at half the swept-op budget and choose the lowest ready
// expansion after the full swept-op budget or classification-probe backstop.
// Closure always runs to completion so every returned order is legal.
std::vector<uint32_t> run_beam_search(const HirModule& hir,
                                      const detail::ScheduleDependence& dependence,
                                      uint32_t beam_width, SearchWork& work) {
    WorkingSubspace working(hir.num_qubits);
    std::vector<BeamState> beam;
    beam.push_back(make_initial_beam_state(hir, dependence, working, work));

    std::optional<BeamState> best;
    while (!beam.empty()) {
        // Avoid speculation when the choice is fixed. Before a finite budget
        // is exhausted, retain replay accounting so narrowing happens at the same point.
        if (beam.size() == 1 && beam.front().frontier.lowest_ready() < dependence.num_ops() &&
            (work.greedy() || (!work.limit && beam.front().frontier.has_single_ready()))) {
            BeamState& state = beam.front();
            DormantSubspace& subspace = working.load(state);
            const uint32_t op = state.frontier.lowest_ready();
            std::vector<uint32_t> newly_ready;
            state.frontier.execute(op, newly_ready);
            state.order.push_back(op);
            ++work.swept_ops;
            const WidthTransition transition = classify_and_apply(hir, hir.ops[op], subspace);
            state.peak = std::max(state.peak, transition.after);
            state.dense_work += detail::dense_work_contribution(
                transition.effect, transition.before, transition.after);
            std::vector<UndoStep> log;
            run_closure(hir, state.frontier, subspace, state.order, log, newly_ready, work,
                        state.peak, state.dense_work);
            working.adopt(state);
            continue;
        }

        std::vector<ScoredCandidate> generation;
        std::vector<bool> parent_has_candidates(beam.size(), false);
        for (uint32_t i = 0; i < beam.size(); ++i) {
            if (i > 0 && work.narrow()) {
                // Remove unscored parents so they cannot be mistaken for completed states.
                beam.erase(beam.begin() + i, beam.end());
                parent_has_candidates.resize(beam.size());
                break;
            }
            std::vector<ScoredCandidate> scored = score_candidates(hir, beam[i], i, working, work);
            if (!scored.empty()) {
                parent_has_candidates[i] = true;
                for (ScoredCandidate& candidate : scored) {
                    generation.push_back(std::move(candidate));
                }
            }
        }

        for (uint32_t i = 0; i < beam.size(); ++i) {
            if (parent_has_candidates[i]) {
                continue;
            }
            // In a DAG, an unfinished closed state must have a ready expansion.
            assert(beam[i].frontier.executed_count() == dependence.num_ops() &&
                   "a closed beam state with no ready expanding op must have executed every op");
            if (!best || completed_beats(beam[i], *best)) {
                best = std::move(beam[i]);
            }
        }

        if (generation.empty()) {
            break;
        }

        // Independent updates commute on S, but the same executed set can leave
        // different numbers of dormant frame coordinates. Group by current width
        // as well so only candidates with the same suffix costs compete.
        const auto key = [](const ScoredCandidate& candidate) {
            return std::tie(candidate.width_after_closure, candidate.executed_bits);
        };
        std::ranges::sort(generation, {}, key);
        std::vector<ScoredCandidate> deduped;
        for (size_t group_begin = 0; group_begin < generation.size();) {
            size_t group_end = group_begin + 1;
            while (group_end < generation.size() &&
                   key(generation[group_end]) == key(generation[group_begin])) {
                ++group_end;
            }
            append_pareto_front(beam, generation, group_begin, group_end, deduped);
            group_begin = group_end;
        }

        // Prefer lower peak and current width, then longer closures as a
        // heuristic for progress toward finishing the remaining operations.
        std::ranges::sort(deduped, [](const ScoredCandidate& a, const ScoredCandidate& b) {
            if (a.peak != b.peak) {
                return a.peak < b.peak;
            }
            if (a.width_after_closure != b.width_after_closure) {
                return a.width_after_closure < b.width_after_closure;
            }
            if (a.ops.size() != b.ops.size()) {
                return a.ops.size() > b.ops.size();  // -swept_count ascending.
            }
            if (a.first_op != b.first_op) {
                return a.first_op < b.first_op;
            }
            // Each parent contributes one candidate per first_op, so its
            // deterministic rank completes the ordering without a prefix scan.
            return a.parent_index < b.parent_index;
        });

        const size_t width = work.narrow() ? 1 : beam_width;
        const size_t take = std::min<size_t>(deduped.size(), width);
        std::vector<uint32_t> parent_uses(beam.size(), 0);
        for (size_t i = 0; i < take; ++i) {
            ++parent_uses[deduped[i].parent_index];
        }
        // Several survivors share the working subspace, so each needs a
        // snapshot, as does every parent a replay returns to. A lone
        // survivor keeps the working subspace as its own.
        const bool keep_snapshots = take > 1;
        if (keep_snapshots) {
            for (size_t i = 0; i < beam.size(); ++i) {
                if (parent_uses[i] != 0) {
                    working.save(beam[i]);
                }
            }
        }
        std::vector<BeamState> next_beam;
        next_beam.reserve(take);
        for (size_t i = 0; i < take; ++i) {
            const bool steal_parent = (--parent_uses[deduped[i].parent_index] == 0);
            next_beam.push_back(materialize_candidate(hir, beam, deduped[i], steal_parent,
                                                      keep_snapshots, working, work));
        }
        beam = std::move(next_beam);
    }

    assert(best.has_value() &&
           "beam_width >= 1 (the constructor rejects 0) guarantees at least one completed state");
    return std::move(best->order);
}

// ---------------------------------------------------------------------------
// Neutral-rotation sinking: a rightward bubble per RotationNeutral op.
// ---------------------------------------------------------------------------

// Sink neutral rotations across independent, non-expanding ops, which cannot
// increase the width they run at. Stabilizer rotations need no action or sinking.
// For adjacent ops in a legal order, any dependency has a direct edge in
// ScheduleDependence, so marking the rotation's incident vertices once lets the
// scan test adjacency in O(1) without repeated CSR lookups.
void sink_neutral_rotations(const HirModule& hir, const detail::ScheduleDependence& dependence,
                            std::vector<uint32_t>& order) {
    // A conditioned Clifford can turn a neutral rotation into an expansion
    // by adding a dormant frame coordinate. Stop at either kind of growth.
    constexpr uint32_t kStop = ~uint32_t{0};
    std::vector<uint32_t> to_sink;
    std::vector<uint32_t> blocked_stamp(hir.ops.size(), 0);
    std::vector<uint32_t> position(hir.ops.size());
    {
        DormantSubspace subspace(hir.num_qubits);
        for (size_t i = 0; i < order.size(); ++i) {
            const uint32_t op = order[i];
            position[op] = static_cast<uint32_t>(i);
            const WidthTransition step = classify_and_apply(hir, hir.ops[op], subspace);
            if (step.expands() || step.effect == WidthEffect::ConditionalClifford) {
                blocked_stamp[op] = kStop;
            } else if (step.effect == WidthEffect::RotationNeutral) {
                to_sink.push_back(op);
            }
        }
    }
    if (to_sink.empty()) {
        return;
    }
    assert(to_sink.size() < kStop);

    for (size_t s = 0; s < to_sink.size(); ++s) {
        const uint32_t op = to_sink[s];
        const auto stamp = static_cast<uint32_t>(s + 1);
        for (uint32_t pred : dependence.predecessors(op)) {
            if (blocked_stamp[pred] != kStop) {
                blocked_stamp[pred] = stamp;
            }
        }
        for (uint32_t succ : dependence.successors(op)) {
            if (blocked_stamp[succ] != kStop) {
                blocked_stamp[succ] = stamp;
            }
        }

        const size_t start = position[op];
        size_t dest = start;
        while (dest + 1 < order.size() && blocked_stamp[order[dest + 1]] < stamp) {
            ++dest;
        }
        if (dest > start) {
            std::move(order.begin() + static_cast<std::ptrdiff_t>(start + 1),
                      order.begin() + static_cast<std::ptrdiff_t>(dest + 1),
                      order.begin() + static_cast<std::ptrdiff_t>(start));
            order[dest] = op;
            if (s + 1 < to_sink.size()) {
                for (size_t pos = start; pos <= dest; ++pos) {
                    position[order[pos]] = static_cast<uint32_t>(pos);
                }
            }
        }
    }
}

// Only rotations offer a choice of expansion: an expanding instrument is a
// barrier and is always the sole ready op.
bool has_rotation_op(const HirModule& hir) {
    return std::ranges::any_of(hir.ops, [](const HeisenbergOp& op) {
        return op.is_rotation() || op.op_type() == OpType::CONDITIONAL_ROTATION;
    });
}

}  // namespace

ActiveWidthSchedulePass::ActiveWidthSchedulePass(ActiveWidthScheduleOptions options)
    : options_(options) {
    if (options_.beam_width == 0) {
        throw std::invalid_argument("ActiveWidthSchedulePass: beam_width must be positive");
    }
    if (options_.search_budget && !is_finite_non_negative(*options_.search_budget)) {
        throw std::invalid_argument(
            "ActiveWidthSchedulePass: search_budget must be a finite, non-negative value");
    }
}

void ActiveWidthSchedulePass::run(HirModule& hir) {
    swept_ops_ = 0;
    classification_probes_ = 0;

    const ActiveWidthCost incumbent = summarize_active_width(hir);
    incumbent_peak_ = incumbent.peak_width;
    incumbent_dense_work_ = incumbent.dense_work;

    // Avoid graph construction when no rotation can benefit from scheduling.
    if (incumbent_peak_ == 0 || !has_rotation_op(hir)) {
        result_peak_ = incumbent_peak_;
        result_dense_work_ = incumbent_dense_work_;
        applied_ = false;
        return;
    }

    detail::ScheduleDependenceOptions dependence_options;
    dependence_options.noise_transparent = options_.noise_transparent;
    const detail::ScheduleDependence dependence =
        detail::ScheduleDependence::build(hir, dependence_options);

    SearchWork work{
        .limit = std::nullopt,
        .anticommuting_rows = std::vector<uint32_t>(hir.ops.size(), hir.num_qubits),
    };
    if (options_.search_budget) {
        // Bound speculative search linearly in operation count on large inputs
        // while keeping a small-circuit floor and a probe backstop (~1 s worst case).
        constexpr double kMinSearchBudget = 65536.0;
        constexpr size_t kMaxClassificationProbes = 40000000;
        work.limit = std::min(*options_.search_budget * static_cast<double>(hir.ops.size()),
                              std::max(kMinSearchBudget, static_cast<double>(hir.ops.size())));
        work.probe_limit = kMaxClassificationProbes;
    }
    std::vector<uint32_t> order = run_beam_search(hir, dependence, options_.beam_width, work);
    swept_ops_ = work.swept_ops;
    classification_probes_ = work.probes;

    if (options_.sink_neutral_rotations) {
        sink_neutral_rotations(hir, dependence, order);
    }

    const ActiveWidthCost candidate = summarize_active_width(hir, order);

    const bool allow_equal = incumbent_peak_ >= options_.min_equal_width;
    const bool better = (candidate.peak_width < incumbent_peak_) ||
                        (allow_equal && candidate.peak_width == incumbent_peak_ &&
                         candidate.dense_work < incumbent_dense_work_);

    if (better) {
        detail::apply_schedule(hir, dependence, order);
        result_peak_ = candidate.peak_width;
        result_dense_work_ = candidate.dense_work;
        applied_ = true;
    } else {
        result_peak_ = incumbent_peak_;
        result_dense_work_ = incumbent_dense_work_;
        applied_ = false;
    }
}

}  // namespace clifft
