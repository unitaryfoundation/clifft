#include "clifft/optimizer/commutation.h"

namespace clifft {

namespace {

/// Visits every classical measurement record index written by `op`.
template <typename Callback>
void for_each_written_meas_idx(const HeisenbergOp& op, const HirModule& hir, Callback&& callback) {
    if (op.op_type() == OpType::MEASURE || op.op_type() == OpType::RECORD_PARITY) {
        callback(static_cast<uint32_t>(op.meas_record_idx()));
        return;
    }
    if (op.op_type() == OpType::RECORD_TABLE) {
        const uint32_t first = op.table_first_meas_record();
        const uint32_t count = op.table_num_outputs();
        for (uint32_t offset = 0; offset < count; ++offset) {
            callback(first + offset);
        }
        return;
    }
    if (op.op_type() == OpType::READOUT_NOISE) {
        callback(hir.readout_noise[static_cast<uint32_t>(op.readout_noise_idx())].meas_idx);
    }
}

/// Returns true if the operation accesses (reads or writes) the given
/// classical measurement index.
bool accesses_classical_index(const HeisenbergOp& op, uint32_t target_idx, const HirModule& hir) {
    bool found = false;
    for_each_classical_record(op, hir, [&](uint32_t idx) { found |= (idx == target_idx); });
    return found;
}

/// Check Pauli commutativity between an op's masks and a noise site's channels.
bool anti_commutes_with_noise(PauliMaskView axis, const NoiseSite& site, const HirModule& hir) {
    for (const auto& ch : site.channels) {
        if (anti_commute(axis, hir.noise_channel_masks.at(ch.mask))) {
            return true;
        }
    }
    return false;
}

/// Check Pauli anti-commutativity between any channel pair of two noise sites.
bool noise_sites_anti_commute(const NoiseSite& a, const NoiseSite& b, const HirModule& hir) {
    for (const auto& ch_a : a.channels) {
        auto va = hir.noise_channel_masks.at(ch_a.mask);
        for (const auto& ch_b : b.channels) {
            if (anti_commute(va, hir.noise_channel_masks.at(ch_b.mask))) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

bool can_swap(const HeisenbergOp& left, const HeisenbergOp& right, const HirModule& hir) {
    auto lt = left.op_type();
    auto rt = right.op_type();

    // Precise classical dataflow barrier: prevent swapping if one op writes
    // to a classical measurement index that the other accesses.
    bool classical_hazard = false;
    for_each_written_meas_idx(left, hir, [&](uint32_t written) {
        classical_hazard |= accesses_classical_index(right, written, hir);
    });
    if (classical_hazard) {
        return false;
    }
    for_each_written_meas_idx(right, hir, [&](uint32_t written) {
        classical_hazard |= accesses_classical_index(left, written, hir);
    });
    if (classical_hazard) {
        return false;
    }

    // EXP_VAL is a positional probe: the user expects the expectation value
    // at an exact circuit point. Never reorder anything across it.
    // INSTRUMENT is a positional barrier for a stronger reason: a trap at
    // the site defines the remaining work as "the circuit's operations
    // after it", and re-entry requires prefix compilation to be a function
    // of the prefix alone. CONDITIONAL_CLIFFORD and CONDITIONAL_ROTATION are
    // barriers so that the plan applies each conditioned gate where the circuit
    // does. All four carry Pauli masks, so without these clauses the symplectic
    // test below would let commuting ops cross.
    if (is_positional_barrier(lt) || is_positional_barrier(rt)) {
        return false;
    }

    // DETECTOR, OBSERVABLE, READOUT_NOISE, RECORD_PARITY, and RECORD_TABLE have
    // no quantum Pauli footprint (they only read and write classical data), so
    // they commute with everything that passes the classical/PRNG checks above.
    // They carry no mask, so this comes before any mask is read.
    const auto is_classical = [](OpType type) {
        return type == OpType::DETECTOR || type == OpType::OBSERVABLE ||
               type == OpType::READOUT_NOISE || type == OpType::RECORD_PARITY ||
               type == OpType::RECORD_TABLE;
    };
    if (is_classical(lt) || is_classical(rt)) {
        return true;
    }

    // Quantum commutativity via symplectic inner product.
    // Both ops carry inline Pauli masks:
    bool left_is_noise = (lt == OpType::NOISE);
    bool right_is_noise = (rt == OpType::NOISE);

    // NOISE ops carry zero inline Pauli masks; the actual channel content
    // lives in the NoiseSite side-table. Two NOISE ops must be checked
    // via noise_sites_anti_commute (channel-vs-channel), not via inline masks.
    if (left_is_noise && right_is_noise) {
        auto li = static_cast<uint32_t>(left.noise_site_idx());
        auto ri = static_cast<uint32_t>(right.noise_site_idx());
        return !noise_sites_anti_commute(hir.noise_sites[li], hir.noise_sites[ri], hir);
    }

    if (left_is_noise) {
        auto li = static_cast<uint32_t>(left.noise_site_idx());
        return !anti_commutes_with_noise(hir.mask_view(right), hir.noise_sites[li], hir);
    }

    if (right_is_noise) {
        auto ri = static_cast<uint32_t>(right.noise_site_idx());
        return !anti_commutes_with_noise(hir.mask_view(left), hir.noise_sites[ri], hir);
    }

    // Standard Pauli anti-commutation check
    return !anti_commute(hir.mask_view(left), hir.mask_view(right));
}

}  // namespace clifft
