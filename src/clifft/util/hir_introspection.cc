#include "clifft/util/hir_introspection.h"

#include <bit>
#include <sstream>

namespace clifft {

std::string format_pauli_mask(PauliMaskView mask) {
    if (mask.is_identity())
        return mask.sign() ? "-I" : "+I";

    std::string result = mask.sign() ? "-" : "+";
    bool first = true;
    for (const PauliWord& word : mask) {
        for (uint64_t support = word.x | word.z; support != 0; support &= support - 1) {
            const auto offset = static_cast<uint32_t>(std::countr_zero(support));
            const uint64_t bit = uint64_t{1} << offset;
            const std::string qubit = std::to_string(word.index * 64 + offset);
            if (!first)
                result += "*";
            if ((word.x & bit) != 0 && (word.z & bit) != 0)
                result += "Y" + qubit;
            else if ((word.x & bit) != 0)
                result += "X" + qubit;
            else
                result += "Z" + qubit;
            first = false;
        }
    }
    return result;
}

std::string op_type_to_str(OpType type) {
    switch (type) {
        case OpType::T_GATE:
            return "T_GATE";
        case OpType::MEASURE:
            return "MEASURE";
        case OpType::CONDITIONAL_PAULI:
            return "CONDITIONAL_PAULI";
        case OpType::NOISE:
            return "NOISE";
        case OpType::READOUT_NOISE:
            return "READOUT_NOISE";
        case OpType::PHASE_ROTATION:
            return "PHASE_ROTATION";
        case OpType::DETECTOR:
            return "DETECTOR";
        case OpType::OBSERVABLE:
            return "OBSERVABLE";
        case OpType::EXP_VAL:
            return "EXP_VAL";
        case OpType::INSTRUMENT:
            return "INSTRUMENT";
        case OpType::CONDITIONAL_CLIFFORD:
            return "CONDITIONAL_CLIFFORD";
        case OpType::RECORD_PARITY:
            return "RECORD_PARITY";
        case OpType::RECORD_TABLE:
            return "RECORD_TABLE";
        case OpType::CONDITIONAL_ROTATION:
            return "CONDITIONAL_ROTATION";
        default:
            return "UNKNOWN";
    }
}

std::string format_hir_op(const HeisenbergOp& op, std::optional<PauliMaskView> mask,
                          const HirModule* hir) {
    std::ostringstream ss;
    switch (op.op_type()) {
        case OpType::T_GATE:
            ss << (op.is_dagger() ? "T_DAG " : "T ") << format_pauli_mask(*mask);
            break;
        case OpType::MEASURE:
            ss << "MEASURE " << format_pauli_mask(*mask) << " -> rec["
               << static_cast<uint32_t>(op.meas_record_idx()) << "]";
            if (op.is_hidden())
                ss << " (hidden)";
            break;
        case OpType::CONDITIONAL_PAULI:
            ss << "IF rec[" << static_cast<uint32_t>(op.controlling_meas()) << "] THEN "
               << format_pauli_mask(*mask);
            break;
        case OpType::NOISE:
            ss << "NOISE site=" << static_cast<uint32_t>(op.noise_site_idx());
            break;
        case OpType::READOUT_NOISE:
            ss << "READOUT_NOISE entry=" << static_cast<uint32_t>(op.readout_noise_idx());
            break;
        case OpType::DETECTOR:
            ss << "DETECTOR target_list=" << static_cast<uint32_t>(op.detector_idx());
            break;
        case OpType::OBSERVABLE:
            ss << "OBSERVABLE index=" << static_cast<uint32_t>(op.observable_idx())
               << " target_list=" << op.observable_target_list_idx();
            break;
        case OpType::PHASE_ROTATION:
            ss << "PHASE_ROTATION " << format_pauli_mask(*mask) << " alpha=" << op.alpha();
            break;
        case OpType::EXP_VAL:
            ss << "EXP_VAL " << format_pauli_mask(*mask) << " -> exp["
               << static_cast<uint32_t>(op.exp_val_idx()) << "]";
            break;
        case OpType::INSTRUMENT:
            ss << "INSTRUMENT " << format_pauli_mask(*mask)
               << " site=" << static_cast<uint32_t>(op.instrument_site_idx());
            break;
        case OpType::CONDITIONAL_CLIFFORD:
            ss << "CSPP rec[" << static_cast<uint32_t>(op.controlling_meas()) << "] "
               << format_pauli_mask(*mask);
            break;
        case OpType::CONDITIONAL_ROTATION:
            ss << "CR_PAULI " << (op.is_inverted() ? "!" : "") << "rec["
               << static_cast<uint32_t>(op.controlling_meas()) << "] " << format_pauli_mask(*mask);
            if (hir != nullptr &&
                op.conditional_rotation_angle_idx() < hir->conditional_rotation_angles.size()) {
                ss << " alpha=" << hir->conditional_rotation_angle(op);
            } else {
                ss << " angle_idx=" << op.conditional_rotation_angle_idx();
            }
            break;
        case OpType::RECORD_PARITY:
            ss << "RECORD_PARITY target_list=" << op.parity_target_list_idx()
               << (op.is_inverted() ? " (inverted)" : "") << " -> rec["
               << static_cast<uint32_t>(op.meas_record_idx()) << "]";
            break;
        case OpType::RECORD_TABLE: {
            const uint32_t first = op.table_first_meas_record();
            const uint32_t count = op.table_num_outputs();
            ss << "RECORD_TABLE call=" << op.table_call_idx() << " -> rec[" << first;
            if (count > 1) {
                ss << ".." << (first + count - 1);
            }
            ss << "]";
            break;
        }
        case OpType::NUM_OP_TYPES:
            break;
    }
    return ss.str();
}

}  // namespace clifft
