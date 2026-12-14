#include "clifft/circuit/parser.h"

#include "clifft/tableau/quarter_turns.h"
#include "clifft/tableau/tableau.h"
#include "clifft/util/config.h"
#include "clifft/util/numeric.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <fast_float/fast_float.h>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace clifft {

namespace {

// Alternate gate names (Stim compatibility, shorthand, Z-basis synonyms).
// Only aliases live here; canonical names come from kGateTraitsData in gate_data.h.
constexpr std::pair<std::string_view, GateType> kGateAliases[] = {
    {"CNOT", GateType::CX},
    {"H_XZ", GateType::H},
    {"E", GateType::CORRELATED_ERROR},
    {"MRZ", GateType::MR},
    {"MZ", GateType::M},
    {"RXX", GateType::R_XX},
    {"RYY", GateType::R_YY},
    {"RZ", GateType::R},
    {"RZZ", GateType::R_ZZ},
    {"SQRT_Z", GateType::S},
    {"SQRT_Z_DAG", GateType::S_DAG},
    {"SWAPCZ", GateType::CZSWAP},
    {"U", GateType::U3},
    {"ZCX", GateType::CX},
    {"ZCY", GateType::CY},
    {"ZCZ", GateType::CZ},
};

// Look up a gate name, checking aliases first then canonical names from gate_data.h.
constexpr GateType find_gate(std::string_view name) {
    for (const auto& [alias, type] : kGateAliases) {
        if (alias == name)
            return type;
    }
    for (size_t i = 0; i < static_cast<size_t>(GateType::UNKNOWN); ++i) {
        if (detail::kGateTraitsData[i].name == name) {
            return static_cast<GateType>(i);
        }
    }
    return GateType::UNKNOWN;
}

// A name made of C and a unitary gate name is that gate applied in the shots
// where a measurement record is 1: CS is a conditioned S, CT a conditioned T,
// and CR_Z a conditioned R_Z. Returns the base gate, or UNKNOWN otherwise.
constexpr GateType conditioned_unitary(std::string_view name) {
    if (name.size() < 2 || name.front() != 'C') {
        return GateType::UNKNOWN;
    }
    const GateType base = find_gate(name.substr(1));
    return is_unitary(base) && !is_identity_noop(base) ? base : GateType::UNKNOWN;
}

// Expected argument count for a parameterized rotation gate, or 0 otherwise.
constexpr size_t unitary_gate_arg_count(GateType gate) {
    switch (gate) {
        case GateType::R_X:
        case GateType::R_Y:
        case GateType::R_Z:
        case GateType::R_XX:
        case GateType::R_YY:
        case GateType::R_ZZ:
        case GateType::R_PAULI:
            return 1;
        case GateType::U3:
            return 3;
        default:
            return 0;
    }
}

void validate_rotation_args(std::string_view name, size_t expected, size_t actual,
                            uint32_t line_num) {
    if (actual == expected) {
        return;
    }
    if (expected == 1) {
        throw ParseError(std::string(name) + " requires exactly 1 argument (alpha)", line_num);
    }
    if (expected == 3) {
        throw ParseError(std::string(name) + " requires exactly 3 arguments (theta, phi, lambda)",
                         line_num);
    }
    throw ParseError(std::string(name) + " takes no arguments", line_num);
}

bool is_rec_token(std::string_view token) {
    if (token.starts_with('!')) {
        token.remove_prefix(1);
    }
    return token.starts_with("rec[");
}

// Coordinate annotations to silently discard (no AST nodes emitted).
bool is_discarded_annotation(std::string_view name) {
    return name == "QUBIT_COORDS" || name == "SHIFT_COORDS";
}

[[noreturn]] void throw_invalid_target_modifiers(std::string_view target,
                                                 std::string_view gate_name, uint32_t line_num) {
    throw ParseError("Target " + std::string(target) + " has invalid modifiers for gate type '" +
                         std::string(gate_name) + "'",
                     line_num);
}

[[noreturn]] void throw_qubit_control(std::string_view gate_name, uint32_t line_num) {
    throw ParseError("Gate " + std::string(gate_name) +
                         " takes a measurement record as the first target of each group; a "
                         "qubit control is not supported",
                     line_num);
}

std::string_view target_token_at(std::string_view targets, size_t pos) {
    const size_t end = targets.find_first_of("* \t\r\n", pos);
    return targets.substr(pos, end == std::string_view::npos ? end : end - pos);
}

// Trim whitespace from both ends.
std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

bool is_explicit_nonfinite_literal(std::string_view token) {
    if (!token.empty() && (token.front() == '+' || token.front() == '-')) {
        token.remove_prefix(1);
    }
    if (token.size() < 3) {
        return false;
    }
    const auto ascii_lower = [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    };
    const std::array<char, 3> prefix{ascii_lower(token[0]), ascii_lower(token[1]),
                                     ascii_lower(token[2])};
    return prefix == std::array<char, 3>{'n', 'a', 'n'} ||
           prefix == std::array<char, 3>{'i', 'n', 'f'};
}

}  // namespace

// Tags are trimmed as they are parsed, and a '#' starts a comment that
// is stripped before tag parsing. A key with leading/trailing whitespace
// or a '#' could never be written as a LEVEL_TRANSITION[key] tag and
// reach the model unchanged.
bool is_representable_tag(std::string_view tag) {
    if (tag.empty()) {
        return false;
    }
    if (std::isspace(static_cast<unsigned char>(tag.front())) ||
        std::isspace(static_cast<unsigned char>(tag.back()))) {
        return false;
    }
    return tag.find_first_of("]#\n") == std::string_view::npos;
}

namespace {

bool parse_int(std::string_view s, int& out) {
    auto result = std::from_chars(s.data(), s.data() + s.size(), out);
    return result.ec == std::errc{} && result.ptr == s.data() + s.size();
}

bool parse_uint(std::string_view s, uint32_t& out) {
    auto result = std::from_chars(s.data(), s.data() + s.size(), out);
    return result.ec == std::errc{} && result.ptr == s.data() + s.size();
}

// Returns the next whitespace-delimited token and advances `s` past it.
std::string_view next_token(std::string_view& s) {
    auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string_view::npos) {
        s = {};
        return {};
    }
    s.remove_prefix(start);
    auto end = s.find_first_of(" \t\r\n");
    std::string_view tok = s.substr(0, end);
    if (end != std::string_view::npos) {
        s.remove_prefix(end);
    } else {
        s = {};
    }
    return tok;
}

bool is_gate_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

class Parser {
  public:
    explicit Parser(std::string_view text, size_t max_ops) : text_(text), max_ops_(max_ops) {}

    Circuit parse() {
        Circuit circuit;
        uint32_t line_num = 0;

        // Fast path: pure ASCII needs no comment or line tracking. Only scan
        // comments when a non-ASCII byte is present anywhere in the input.
        const auto is_non_ascii = [](char c) { return static_cast<unsigned char>(c) > 127; };
        if (std::any_of(text_.begin(), text_.end(), is_non_ascii)) {
            uint32_t scan_line = 1;
            bool in_comment = false;
            for (char c : text_) {
                if (c == '\n') {
                    in_comment = false;
                    ++scan_line;
                } else if (in_comment) {
                    continue;
                } else if (c == '#') {
                    in_comment = true;
                } else if (is_non_ascii(c)) {
                    throw ParseError("Non-ASCII/Unicode character outside a comment", scan_line);
                }
            }
        }

        std::string_view remaining = text_;
        parse_block(remaining, line_num, circuit, 0);

        return circuit;
    }

    // Advances `remaining` and `line_num` as text is consumed.
    void parse_block(std::string_view& remaining, uint32_t& line_num, Circuit& circuit,
                     uint32_t depth) {
        while (!remaining.empty()) {
            line_num++;
            size_t end_of_line = remaining.find('\n');
            std::string_view line;

            if (end_of_line == std::string_view::npos) {
                line = remaining;
                remaining = {};
            } else {
                line = remaining.substr(0, end_of_line);
                remaining.remove_prefix(end_of_line + 1);
            }

            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1);
            }

            parse_line(line, line_num, circuit, remaining, depth);

            if (circuit.nodes.size() > max_ops_) {
                throw ParseError("Circuit exceeds maximum unrolled operations limit", line_num);
            }
        }
    }

  private:
    static constexpr uint32_t kMaxRecursionDepth = 100;
    std::string_view text_;
    size_t max_ops_;
    bool previous_correlated_error_link_ = false;
    std::unordered_set<std::string> defined_control_tables_;

    void parse_line(std::string_view line, uint32_t& line_num, Circuit& circuit,
                    std::string_view& remaining, uint32_t depth) {
        auto comment_pos = line.find('#');
        if (comment_pos != std::string_view::npos) {
            line = line.substr(0, comment_pos);
        }

        line = trim(line);
        if (line.empty()) {
            return;
        }

        // Stray closing braces without REPEAT are an error.
        if (line == "}") {
            throw ParseError("Unexpected closing brace '}'", line_num);
        }

        // Handle REPEAT N { ... } blocks.
        if (line.starts_with("REPEAT") && (line.size() == 6 || !is_gate_char(line[6]))) {
            previous_correlated_error_link_ = false;
            parse_repeat(line, line_num, circuit, remaining, depth);
            previous_correlated_error_link_ = false;
            return;
        }

        size_t name_end = 0;
        while (name_end < line.size() && is_gate_char(line[name_end])) {
            name_end++;
        }

        if (name_end == 0) {
            throw ParseError("Expected gate name", line_num);
        }

        std::string_view gate_name = line.substr(0, name_end);
        std::string_view rest = trim(line.substr(name_end));

        // Parse an optional bracket tag: NAME[tag](args) targets.
        std::string tag;
        if (!rest.empty() && rest[0] == '[') {
            auto close_bracket = rest.find(']');
            if (close_bracket == std::string_view::npos) {
                throw ParseError("Unclosed tag bracket", line_num);
            }
            tag = std::string(trim(rest.substr(1, close_bracket - 1)));
            if (tag.empty()) {
                throw ParseError("Empty tag", line_num);
            }
            rest = trim(rest.substr(close_bracket + 1));
        }
        // Restricted here, before the discarded-annotation and parser-rewrite
        // paths return, so no instruction can silently drop a tag.
        if (!tag.empty() && gate_name != "LEVEL_TRANSITION" && gate_name != "CONTROL_TABLE" &&
            gate_name != "MCONTROL") {
            throw ParseError(
                "Tags are only supported on LEVEL_TRANSITION, CONTROL_TABLE, and MCONTROL",
                line_num);
        }

        if (gate_name == "CONTROL_TABLE") {
            previous_correlated_error_link_ = false;
            parse_control_table(std::move(tag), rest, line_num, circuit);
            return;
        }
        if (gate_name == "MCONTROL") {
            previous_correlated_error_link_ = false;
            parse_mcontrol(std::move(tag), rest, line_num, circuit);
            return;
        }

        // Parse optional parenthesized arguments (comma-separated floats).
        std::vector<double> args;
        if (!rest.empty() && rest[0] == '(') {
            auto close_paren = rest.find(')');
            if (close_paren == std::string_view::npos) {
                throw ParseError("Unclosed parenthesis", line_num);
            }
            std::string_view args_str = trim(rest.substr(1, close_paren - 1));
            while (!args_str.empty()) {
                auto comma_pos = args_str.find(',');
                std::string_view token = trim(
                    comma_pos == std::string_view::npos ? args_str : args_str.substr(0, comma_pos));
                if (!token.empty()) {
                    // fast_float materializes these from nonfinite constants, whose behavior is
                    // undefined under the Release build's -ffast-math assumptions.
                    if (is_explicit_nonfinite_literal(token)) {
                        throw ParseError("Invalid gate argument: " + std::string(token), line_num);
                    }
                    double val = 0.0;
                    auto result =
                        fast_float::from_chars(token.data(), token.data() + token.size(), val);
                    if (result.ec != std::errc{} || result.ptr != token.data() + token.size()) {
                        throw ParseError("Invalid gate argument: " + std::string(token), line_num);
                    }
                    args.push_back(val);
                }
                if (comma_pos == std::string_view::npos) {
                    break;
                }
                args_str = trim(args_str.substr(comma_pos + 1));
            }
            rest = trim(rest.substr(close_paren + 1));
        }
        double arg = args.empty() ? 0.0 : args[0];

        // Silently discard coordinate annotations (no AST nodes emitted).
        if (is_discarded_annotation(gate_name)) {
            previous_correlated_error_link_ = false;
            return;
        }

        // Look up gate type.
        GateType gate = find_gate(gate_name);
        // An alias such as CNOT conditions what its gate's own name does.
        const GateType conditioned =
            conditioned_unitary(gate == GateType::UNKNOWN ? gate_name : clifft::gate_name(gate));
        if (gate == GateType::UNKNOWN && conditioned == GateType::UNKNOWN) {
            throw ParseError("Unknown gate: " + std::string(gate_name), line_num);
        }

        if (gate == GateType::ELSE_CORRELATED_ERROR && !previous_correlated_error_link_) {
            throw ParseError(
                "ELSE_CORRELATED_ERROR must immediately follow CORRELATED_ERROR or "
                "ELSE_CORRELATED_ERROR",
                line_num);
        }
        previous_correlated_error_link_ =
            gate == GateType::CORRELATED_ERROR || gate == GateType::ELSE_CORRELATED_ERROR;

        // A name made of C and a unitary gate is lowered here: a record in
        // the control slot conditions the gate, and a qubit there selects CH,
        // CCX, or CCZ, which are rewritten, so the AST never contains their
        // nodes. CX, CY, and CZ on qubits alone are ordinary gates below.
        if (conditioned != GateType::UNKNOWN &&
            (!is_clifford(gate) || rest.find("rec[") != std::string_view::npos)) {
            validate_rotation_args(gate_name, unitary_gate_arg_count(conditioned), args.size(),
                                   line_num);
            parse_conditioned_gate(gate_name, gate, conditioned, args, rest, line_num, circuit);
            return;
        }

        // Validate argument counts for multi-probability channels.
        if (gate == GateType::PAULI_CHANNEL_1 && args.size() != 3) {
            throw ParseError("PAULI_CHANNEL_1 requires exactly 3 arguments", line_num);
        }
        if (gate == GateType::PAULI_CHANNEL_2 && args.size() != 15) {
            throw ParseError("PAULI_CHANNEL_2 requires exactly 15 arguments", line_num);
        }
        if (gate == GateType::PAULI_CHANNEL_3 && args.size() != 63) {
            throw ParseError("PAULI_CHANNEL_3 requires exactly 63 arguments", line_num);
        }
        if (gate == GateType::PAULI_CHANNEL_1 || gate == GateType::PAULI_CHANNEL_2 ||
            gate == GateType::PAULI_CHANNEL_3) {
            const std::string name{clifft::gate_name(gate)};
            double total = 0.0;
            for (const double probability : args) {
                if (!is_probability(probability)) {
                    throw ParseError(name + " probabilities must be finite and lie in [0, 1]",
                                     line_num);
                }
                total += probability;
            }
            if (total > 1.0) {
                throw ParseError(name + " probabilities must sum to at most 1", line_num);
            }
        }
        if (is_physical_measurement(gate) || gate == GateType::MPAD) {
            const std::string name{clifft::gate_name(gate)};
            if (args.size() > 1) {
                throw ParseError(name + " takes zero or one probability argument", line_num);
            }
            if (!args.empty() && !is_probability(args[0])) {
                throw ParseError(name + " probability must be finite and lie in [0, 1]", line_num);
            }
        }
        if (gate == GateType::X_ERROR || gate == GateType::Y_ERROR || gate == GateType::Z_ERROR ||
            gate == GateType::DEPOLARIZE1 || gate == GateType::DEPOLARIZE2 ||
            gate == GateType::DEPOLARIZE3 || gate == GateType::CORRELATED_ERROR ||
            gate == GateType::ELSE_CORRELATED_ERROR) {
            const std::string name{clifft::gate_name(gate)};
            if (args.size() != 1) {
                throw ParseError(name + " requires exactly 1 probability argument", line_num);
            }
            if (!is_probability(args[0])) {
                throw ParseError(name + " probability must be finite and lie in [0, 1]", line_num);
            }
        }

        // Validate argument counts for parameterized rotations.
        if (const size_t expected = unitary_gate_arg_count(gate); expected != 0) {
            validate_rotation_args(clifft::gate_name(gate), expected, args.size(), line_num);
        }
        if (gate == GateType::EXP_VAL && !args.empty()) {
            throw ParseError("EXP_VAL takes no arguments", line_num);
        }
        if ((gate == GateType::SPP || gate == GateType::SPP_DAG || gate == GateType::TPP ||
             gate == GateType::TPP_DAG) &&
            !args.empty()) {
            throw ParseError(std::string(clifft::gate_name(gate)) + " takes no arguments",
                             line_num);
        }
        if (gate == GateType::LEVEL_TRANSITION) {
            if (tag.empty()) {
                throw ParseError(
                    "LEVEL_TRANSITION requires a [tag] naming a transition in the model", line_num);
            }
            if (!args.empty()) {
                throw ParseError("LEVEL_TRANSITION takes no arguments (the tag names the matrix)",
                                 line_num);
            }
        }
        if (is_noncomputational_interaction(gate)) {
            const std::string name{clifft::gate_name(gate)};
            const size_t count = gate == GateType::LEAKAGE_INTERACTION ? 4 : 3;
            if (args.size() != count) {
                throw ParseError(name + " requires " + std::to_string(count) + " arguments",
                                 line_num);
            }
            for (const double probability : args) {
                if (!is_probability(probability)) {
                    throw ParseError(name + " probabilities must be finite and lie in [0, 1]",
                                     line_num);
                }
            }
            if (args[0] + args[1] + args[2] > 1.0) {
                throw ParseError(name + " Pauli probabilities must sum to at most 1", line_num);
            }
        }
        if (is_inline_noncomputational_annotation(gate)) {
            const std::string name{clifft::gate_name(gate)};
            if (args.size() != 1) {
                throw ParseError(name + " requires exactly 1 argument (the probability)", line_num);
            }
            if (!is_probability(args[0])) {
                throw ParseError(name + " probability must be finite and lie in [0, 1]", line_num);
            }
        }
        if ((is_noncomputational_herald(gate) || gate == GateType::MPARITY) && !args.empty()) {
            throw ParseError(std::string(clifft::gate_name(gate)) +
                                 " takes no arguments; use READOUT_NOISE on its record bit",
                             line_num);
        }
        if (gate == GateType::READOUT_NOISE) {
            if (args.size() != 1 && args.size() != 2) {
                throw ParseError(
                    "READOUT_NOISE requires 1 argument (symmetric flip probability) or 2 "
                    "arguments (0->1, 1->0 flip probabilities)",
                    line_num);
            }
            for (const double probability : args) {
                if (!is_probability(probability)) {
                    throw ParseError("READOUT_NOISE probabilities must be finite and lie in [0, 1]",
                                     line_num);
                }
            }
        }

        // Parse based on gate type.
        switch (gate) {
            case GateType::MPP:
                parse_mpp(rest, line_num, circuit, arg);
                break;
            case GateType::SPP:
            case GateType::SPP_DAG:
            case GateType::TPP:
            case GateType::TPP_DAG:
                parse_pauli_product_phases(gate, rest, line_num, circuit);
                break;
            case GateType::EXP_VAL:
                parse_exp_val(rest, line_num, circuit);
                break;
            case GateType::R_PAULI:
                parse_r_pauli(rest, line_num, circuit, args);
                break;
            case GateType::CORRELATED_ERROR:
            case GateType::ELSE_CORRELATED_ERROR:
                parse_correlated_error(gate, rest, line_num, circuit, args);
                break;
            case GateType::DETECTOR:
                parse_detector(rest, line_num, circuit);
                break;
            case GateType::MPARITY:
                parse_mparity(rest, line_num, circuit);
                break;
            case GateType::OBSERVABLE_INCLUDE:
                parse_observable_include(rest, line_num, circuit, arg);
                break;
            case GateType::TICK:
                if (!rest.empty()) {
                    throw ParseError("TICK takes no targets", line_num);
                }
                circuit.nodes.push_back({GateType::TICK, {}, args, line_num});
                break;
            default:
                parse_standard_gate(gate, rest, line_num, circuit, arg, args, tag);
                break;
        }
    }

    void append_rewrite_single(GateType gate, uint32_t qubit, uint32_t line_num, Circuit& circuit,
                               std::vector<double> args = {}) {
        AstNode node{gate, {Target::qubit(qubit)}, std::move(args), line_num};
        update_circuit_stats(node, circuit);
        circuit.nodes.push_back(std::move(node));
    }

    void append_rewrite_pair(GateType gate, uint32_t q0, uint32_t q1, uint32_t line_num,
                             Circuit& circuit) {
        AstNode node{gate, {Target::qubit(q0), Target::qubit(q1)}, {}, line_num};
        update_circuit_stats(node, circuit);
        circuit.nodes.push_back(std::move(node));
    }

    void append_ccz_decomposition(uint32_t a, uint32_t b, uint32_t c, uint32_t line_num,
                                  Circuit& circuit) {
        // Phase polynomial:
        // 4abc = a + b + c - (a^b) - (a^c) - (b^c) + (a^b^c).
        append_rewrite_single(GateType::T, a, line_num, circuit);
        append_rewrite_single(GateType::T, b, line_num, circuit);
        append_rewrite_single(GateType::T, c, line_num, circuit);
        append_rewrite_pair(GateType::CX, a, b, line_num, circuit);
        append_rewrite_single(GateType::T_DAG, b, line_num, circuit);
        append_rewrite_pair(GateType::CX, a, b, line_num, circuit);
        append_rewrite_pair(GateType::CX, a, c, line_num, circuit);
        append_rewrite_single(GateType::T_DAG, c, line_num, circuit);
        append_rewrite_pair(GateType::CX, b, c, line_num, circuit);
        append_rewrite_single(GateType::T, c, line_num, circuit);
        append_rewrite_pair(GateType::CX, a, c, line_num, circuit);
        append_rewrite_single(GateType::T_DAG, c, line_num, circuit);
        append_rewrite_pair(GateType::CX, b, c, line_num, circuit);
    }

    // Appends one group of a gate whose control is a qubit: CX, CY, and CZ as
    // themselves, CH, CCX, and CCZ through their rewrites.
    void append_qubit_controlled(std::string_view gate_name, GateType gate,
                                 std::span<const uint32_t> qubits, uint32_t line_num,
                                 Circuit& circuit) {
        for (size_t i = 0; i < qubits.size(); ++i) {
            if (std::find(qubits.begin(), qubits.begin() + i, qubits[i]) != qubits.begin() + i) {
                throw ParseError(
                    "Gate " + std::string(gate_name) + " requires distinct qubit targets",
                    line_num);
            }
        }
        switch (gate) {
            case GateType::CX:
            case GateType::CY:
            case GateType::CZ:
                append_rewrite_pair(gate, qubits[0], qubits[1], line_num, circuit);
                break;
            case GateType::CH:
                append_rewrite_single(GateType::R_Y, qubits[1], line_num, circuit, {0.25});
                append_rewrite_pair(GateType::CX, qubits[0], qubits[1], line_num, circuit);
                append_rewrite_single(GateType::R_Y, qubits[1], line_num, circuit, {-0.25});
                break;
            case GateType::CCX:
                append_rewrite_single(GateType::H, qubits[2], line_num, circuit);
                append_ccz_decomposition(qubits[0], qubits[1], qubits[2], line_num, circuit);
                append_rewrite_single(GateType::H, qubits[2], line_num, circuit);
                break;
            case GateType::CCZ:
                append_ccz_decomposition(qubits[0], qubits[1], qubits[2], line_num, circuit);
                break;
            default:
                throw_qubit_control(gate_name, line_num);
        }
    }

    // A classical condition cannot enter a tableau, so a conditioned Clifford
    // becomes controlled quarter turns (CSPP or CSPP_DAG) and Pauli feedback.
    // For an inverted control on a gate with quarter turns, apply the gate
    // unconditionally and undo it when the record is 1. For Pauli feedback,
    // keep the inversion on the record so physical gate hooks never see an
    // unconditional Pauli.
    void append_conditioned_clifford(GateType base, Target control,
                                     std::span<const uint32_t> qubits, uint32_t line_num,
                                     Circuit& circuit) {
        if (control.is_inverted() && !quarter_turn_decomposition(base).turns.empty()) {
            std::vector<Target> targets;
            for (uint32_t qubit : qubits) {
                targets.push_back(Target::qubit(qubit));
            }
            AstNode node{base, std::move(targets), {}, line_num};
            update_circuit_stats(node, circuit);
            circuit.nodes.push_back(std::move(node));
            base = Tableau::inverse_named_gate(base);
            control = Target::rec(control.value());
        }
        const QuarterTurnDecomposition& decomposition = quarter_turn_decomposition(base);
        const auto pauli_flag = [](LocalPauli pauli, size_t i) {
            const bool x = ((pauli.x >> i) & 1) != 0;
            const bool z = ((pauli.z >> i) & 1) != 0;
            return x && z ? Target::kPauliY : x ? Target::kPauliX : z ? Target::kPauliZ : 0;
        };
        for (const QuarterTurn& turn : decomposition.turns) {
            AstNode node{
                turn.dagger ? GateType::CSPP_DAG : GateType::CSPP, {control}, {}, line_num};
            for (size_t i = 0; i < qubits.size(); ++i) {
                if (const uint32_t flag = pauli_flag(turn.axis, i); flag != 0) {
                    node.targets.push_back(Target::pauli(qubits[i], flag));
                }
            }
            update_circuit_stats(node, circuit);
            circuit.nodes.push_back(std::move(node));
        }
        for (size_t i = 0; i < qubits.size(); ++i) {
            const uint32_t flag = pauli_flag(decomposition.pauli, i);
            if (flag == 0) {
                continue;
            }
            const GateType feedback = flag == Target::kPauliX   ? GateType::CX
                                      : flag == Target::kPauliY ? GateType::CY
                                                                : GateType::CZ;
            AstNode node{feedback, {control, Target::qubit(qubits[i])}, {}, line_num};
            update_circuit_stats(node, circuit);
            circuit.nodes.push_back(std::move(node));
        }
    }

    // Appends the non-Clifford gate `base` on `qubits` under a record control
    // as CR_PAULI nodes (and conditioned CX for CCH). The inversion stays on
    // CR_PAULI so shots that skip the rotation do not promote a coordinate.
    void append_conditioned_non_clifford(GateType base, Target control,
                                         std::span<const uint32_t> qubits,
                                         std::span<const double> args, uint32_t line_num,
                                         Circuit& circuit) {
        const auto emit = [&](std::initializer_list<Target> paulis, double alpha) {
            AstNode node{GateType::CR_PAULI, {control}, {alpha}, line_num};
            node.targets.insert(node.targets.end(), paulis.begin(), paulis.end());
            update_circuit_stats(node, circuit);
            circuit.nodes.push_back(std::move(node));
        };
        switch (base) {
            case GateType::T:
                emit({Target::pauli(qubits[0], Target::kPauliZ)}, 0.25);
                break;
            case GateType::T_DAG:
                emit({Target::pauli(qubits[0], Target::kPauliZ)}, -0.25);
                break;
            case GateType::R_X:
                emit({Target::pauli(qubits[0], Target::kPauliX)}, args[0]);
                break;
            case GateType::R_Y:
                emit({Target::pauli(qubits[0], Target::kPauliY)}, args[0]);
                break;
            case GateType::R_Z:
                emit({Target::pauli(qubits[0], Target::kPauliZ)}, args[0]);
                break;
            case GateType::U3:
                emit({Target::pauli(qubits[0], Target::kPauliZ)}, args[2]);
                emit({Target::pauli(qubits[0], Target::kPauliY)}, args[0]);
                emit({Target::pauli(qubits[0], Target::kPauliZ)}, args[1]);
                break;
            case GateType::R_XX:
                emit({Target::pauli(qubits[0], Target::kPauliX),
                      Target::pauli(qubits[1], Target::kPauliX)},
                     args[0]);
                break;
            case GateType::R_YY:
                emit({Target::pauli(qubits[0], Target::kPauliY),
                      Target::pauli(qubits[1], Target::kPauliY)},
                     args[0]);
                break;
            case GateType::R_ZZ:
                emit({Target::pauli(qubits[0], Target::kPauliZ),
                      Target::pauli(qubits[1], Target::kPauliZ)},
                     args[0]);
                break;
            case GateType::CH:
                // CH(a, b) = CX(a, b) * exp(+i pi/8 Z_a Y_b) * exp(-i pi/8 Y_b).
                emit({Target::pauli(qubits[1], Target::kPauliY)}, 0.25);
                emit({Target::pauli(qubits[0], Target::kPauliZ),
                      Target::pauli(qubits[1], Target::kPauliY)},
                     -0.25);
                append_conditioned_clifford(GateType::CX, control, qubits, line_num, circuit);
                break;
            case GateType::CCZ:
            case GateType::CCX: {
                // CCZ phase polynomial on Z_a, Z_b, Z_c; CCX conjugates c by H (Z_c -> X_c).
                const Target za = Target::pauli(qubits[0], Target::kPauliZ);
                const Target zb = Target::pauli(qubits[1], Target::kPauliZ);
                const Target pc = Target::pauli(
                    qubits[2], base == GateType::CCX ? Target::kPauliX : Target::kPauliZ);
                emit({za}, 0.25);
                emit({zb}, 0.25);
                emit({pc}, 0.25);
                emit({za, zb}, -0.25);
                emit({za, pc}, -0.25);
                emit({zb, pc}, -0.25);
                emit({za, zb, pc}, 0.25);
                break;
            }
            default:
                throw ParseError("Unsupported conditioned gate: " + std::string(gate_name(base)),
                                 line_num);
        }
    }

    // Parses an instruction named C plus the unitary gate `base`. Its targets
    // come in groups of a control followed by the targets of `base`. A record
    // control conditions `base`. A qubit control is accepted for the gates
    // that have one (`gate`), which keep their meaning.
    void parse_conditioned_gate(std::string_view gate_name, GateType gate, GateType base,
                                std::span<const double> args, std::string_view targets_str,
                                uint32_t line_num, Circuit& circuit) {
        const std::string name{gate_name};
        std::vector<std::string_view> tokens;
        while (true) {
            const std::string_view token = next_token(targets_str);
            if (token.empty()) {
                break;
            }
            if (tokens.size() >= kMaxTargetsPerInstruction) {
                throw ParseError(
                    "Too many targets (limit: " + std::to_string(kMaxTargetsPerInstruction) + ")",
                    line_num);
            }
            tokens.push_back(token);
        }
        const bool product = gate_arity(base) == GateArity::MULTI;
        const size_t group = product || gate_arity(base) == GateArity::SINGLE ? 2
                             : gate_arity(base) == GateArity::PAIR            ? 3
                                                                              : 4;
        if (tokens.empty() || tokens.size() % group != 0) {
            const char* group_word = group == 2 ? "pairs" : group == 3 ? "triples" : "quadruples";
            throw ParseError("Gate " + name + " requires " + group_word + " of targets", line_num);
        }

        for (size_t begin = 0; begin < tokens.size(); begin += group) {
            if (product) {
                if (!is_rec_token(tokens[begin])) {
                    throw_qubit_control(name, line_num);
                }
                const Target control = parse_target(tokens[begin], line_num, circuit);
                if (!is_clifford(base)) {
                    const double alpha = base == GateType::TPP       ? 0.25
                                         : base == GateType::TPP_DAG ? -0.25
                                                                     : args[0];
                    std::vector<Target> paulis = parse_pauli_product(
                        tokens[begin + 1], GateType::CR_PAULI, line_num, circuit);
                    AstNode node{GateType::CR_PAULI, {control}, {alpha}, line_num};
                    node.targets.insert(node.targets.end(), paulis.begin(), paulis.end());
                    circuit.nodes.push_back(std::move(node));
                    continue;
                }
                const GateType phase = base == GateType::SPP ? GateType::CSPP : GateType::CSPP_DAG;
                std::vector<Target> paulis =
                    parse_pauli_product(tokens[begin + 1], phase, line_num, circuit);
                // Under an inverted control: the phase gate itself, then its
                // inverse under the plain control.
                GateType conditioned = phase;
                if (control.is_inverted()) {
                    circuit.nodes.push_back({base, paulis, {}, line_num});
                    conditioned = phase == GateType::CSPP ? GateType::CSPP_DAG : GateType::CSPP;
                }
                AstNode node{conditioned, {Target::rec(control.value())}, {}, line_num};
                node.targets.insert(node.targets.end(), paulis.begin(), paulis.end());
                circuit.nodes.push_back(std::move(node));
                continue;
            }

            std::vector<Target> targets;
            for (size_t i = begin; i < begin + group; ++i) {
                targets.push_back(parse_target(tokens[i], line_num, circuit));
            }
            // CZ is symmetric, so its record may come second. Two records
            // contribute only an unobservable branch phase.
            if (gate == GateType::CZ && targets[1].is_rec()) {
                if (targets[0].is_rec()) {
                    if (targets[0].value() == targets[1].value()) {
                        throw ParseError("Gate CZ requires distinct record targets", line_num);
                    }
                    continue;
                }
                std::swap(targets[0], targets[1]);
                std::swap(tokens[begin], tokens[begin + 1]);
            }
            std::vector<uint32_t> qubits;
            for (size_t i = 1; i < targets.size(); ++i) {
                if (targets[i].is_rec()) {
                    throw ParseError("Gate " + name +
                                         " takes one measurement record, as the first target of "
                                         "each group",
                                     line_num);
                }
                if (targets[i].is_inverted()) {
                    throw_invalid_target_modifiers(tokens[begin + i], name, line_num);
                }
                qubits.push_back(targets[i].value());
            }
            if (!targets[0].is_rec()) {
                if (targets[0].is_inverted()) {
                    throw_invalid_target_modifiers(tokens[begin], name, line_num);
                }
                qubits.insert(qubits.begin(), targets[0].value());
                append_qubit_controlled(name, gate, qubits, line_num, circuit);
                continue;
            }
            for (size_t i = 0; i < qubits.size(); ++i) {
                if (std::find(qubits.begin(), qubits.begin() + i, qubits[i]) !=
                    qubits.begin() + i) {
                    throw ParseError("Gate " + name + " requires distinct qubit targets", line_num);
                }
            }
            if (is_clifford(base)) {
                append_conditioned_clifford(base, targets[0], qubits, line_num, circuit);
            } else {
                append_conditioned_non_clifford(base, targets[0], qubits, args, line_num, circuit);
            }
        }
    }

    // Parse REPEAT N { ... } block via text-level unrolling.
    void parse_repeat(std::string_view line, uint32_t& line_num, Circuit& circuit,
                      std::string_view& remaining, uint32_t depth) {
        if (depth >= kMaxRecursionDepth) {
            throw ParseError("Max recursion depth exceeded", line_num);
        }
        // Parse the repetition count from the REPEAT line.
        std::string_view after_keyword = trim(line.substr(6));

        // Find the opening brace - it may be on this line.
        auto brace_pos = after_keyword.find('{');
        std::string_view count_str;
        if (brace_pos != std::string_view::npos) {
            count_str = trim(after_keyword.substr(0, brace_pos));
        } else {
            count_str = after_keyword;
        }

        uint32_t repeat_count = 0;
        if (count_str.empty() || !parse_uint(count_str, repeat_count)) {
            throw ParseError("REPEAT requires a positive integer count", line_num);
        }
        if (repeat_count == 0) {
            throw ParseError("REPEAT count must be positive", line_num);
        }

        // Locate the opening brace. It might be on this line or on a subsequent line.
        bool found_open_brace = (brace_pos != std::string_view::npos);
        if (!found_open_brace) {
            // Scan remaining for the opening brace, skipping comments.
            bool scan_comment = false;
            bool found = false;
            size_t scan = 0;
            while (scan < remaining.size()) {
                char c = remaining[scan];
                if (scan_comment) {
                    if (c == '\n') {
                        scan_comment = false;
                        line_num++;
                    }
                } else if (c == '#') {
                    scan_comment = true;
                } else if (c == '{') {
                    found = true;
                    break;
                } else if (c == '\n') {
                    line_num++;
                }
                scan++;
            }
            if (!found) {
                throw ParseError("REPEAT block missing opening brace '{'", line_num);
            }
            remaining.remove_prefix(scan + 1);
        } else {
            // If there's content after the '{' on the same line, allow comments.
            std::string_view after_brace = trim(after_keyword.substr(brace_pos + 1));
            if (!after_brace.empty() && after_brace[0] != '#') {
                // Body must start on the next line after the opening brace.
                throw ParseError("REPEAT body must start on the line after the opening brace",
                                 line_num);
            }
        }

        // Scan remaining for the matching closing brace, tracking brace depth.
        // Skip characters inside comments (# to end of line).
        int brace_depth = 1;
        size_t body_start = 0;
        size_t scan_pos = 0;
        bool in_comment = false;
        while (scan_pos < remaining.size()) {
            char c = remaining[scan_pos];
            if (in_comment) {
                if (c == '\n')
                    in_comment = false;
            } else if (c == '#') {
                in_comment = true;
            } else if (c == '{') {
                brace_depth++;
            } else if (c == '}') {
                brace_depth--;
                if (brace_depth == 0) {
                    break;
                }
            }
            scan_pos++;
        }

        if (brace_depth != 0) {
            throw ParseError("REPEAT block missing closing brace '}'", line_num);
        }

        // Extract the body (text between braces).
        std::string_view body = remaining.substr(body_start, scan_pos);

        // Advance remaining past the closing brace.
        remaining.remove_prefix(scan_pos + 1);

        // Count lines in the body for accurate line numbering during replay.
        uint32_t body_lines = 0;
        for (char c : body) {
            if (c == '\n')
                body_lines++;
        }

        // Skip empty bodies to avoid spinning on e.g. REPEAT 4000000000 {}
        bool body_has_content = false;
        {
            bool in_cmt = false;
            for (char c : body) {
                if (in_cmt) {
                    if (c == '\n')
                        in_cmt = false;
                } else if (c == '#') {
                    in_cmt = true;
                } else if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    body_has_content = true;
                    break;
                }
            }
        }

        // Text-level replay: parse the body N times.
        uint32_t base_line = line_num;
        for (uint32_t i = 0; i < repeat_count && body_has_content; i++) {
            // Each iteration re-parses from the body text, but line numbers
            // reflect the original source location for error reporting.
            line_num = base_line;
            std::string_view body_remaining = body;
            parse_block(body_remaining, line_num, circuit, depth + 1);

            // Enforce safety limit after each iteration.
            if (circuit.nodes.size() > max_ops_) {
                throw ParseError("Circuit exceeds maximum unrolled operations limit", line_num);
            }
        }

        // Advance line_num past the closing brace line.
        line_num = base_line + body_lines;
    }

    // Parse a standard gate with qubit targets (possibly with rec references).
    void parse_standard_gate(GateType gate, std::string_view targets_str, uint32_t line_num,
                             Circuit& circuit, double arg, const std::vector<double>& args,
                             const std::string& tag = {}) {
        // Resets (R, RX) don't accept noise arguments.
        if (is_reset(gate) && arg != 0.0) {
            throw ParseError("Reset gates do not accept arguments", line_num);
        }

        std::vector<Target> targets;
        GateArity arity = gate_arity(gate);
        const bool accepts_measurement_modifiers =
            is_physical_measurement(gate) || gate == GateType::MPAD;

        // Tokenize targets.
        std::string_view remaining = targets_str;
        while (true) {
            std::string_view token = next_token(remaining);
            if (token.empty())
                break;

            if (targets.size() >= kMaxTargetsPerInstruction) {
                throw ParseError(
                    "Too many targets (limit: " + std::to_string(kMaxTargetsPerInstruction) + ")",
                    line_num);
            }

            const bool inverted = token.front() == '!';
            const bool is_rec = is_rec_token(token);

            if (gate == GateType::READOUT_NOISE && !is_rec) {
                throw ParseError("READOUT_NOISE targets must be rec references", line_num);
            }
            if (gate == GateType::READOUT_NOISE && inverted) {
                throw ParseError(
                    "READOUT_NOISE targets do not support inversion; swap the two flip "
                    "probabilities instead",
                    line_num);
            }
            if (!accepts_measurement_modifiers && inverted) {
                throw_invalid_target_modifiers(token, clifft::gate_name(gate), line_num);
            }

            if (is_rec && gate != GateType::READOUT_NOISE) {
                throw ParseError(
                    "Gate " + std::string(gate_name(gate)) + " does not accept rec targets",
                    line_num);
            }
            Target target = parse_target(token, line_num, circuit);
            targets.push_back(target);
        }

        if (targets.empty() && arity != GateArity::ANNOTATION) {
            throw ParseError("Gate " + std::string(gate_name(gate)) + " requires targets",
                             line_num);
        }

        // MPAD targets must be classical boolean literals (0 or 1), not rec references.
        if (gate == GateType::MPAD) {
            for (Target t : targets) {
                if (t.is_rec() || t.value() > 1) {
                    throw ParseError("MPAD targets must be 0 or 1", line_num);
                }
            }
        }

        // Identity no-ops: validate syntax and update num_qubits, but never emit AST nodes.
        if (is_identity_noop(gate)) {
            if (arity == GateArity::PAIR && targets.size() % 2 != 0) {
                throw ParseError(
                    "Gate " + std::string(gate_name(gate)) + " requires pairs of targets",
                    line_num);
            }
            for (Target t : targets) {
                if (!t.is_rec()) {
                    circuit.num_qubits = std::max(circuit.num_qubits, t.value() + 1);
                }
            }
            return;
        }

        switch (arity) {
            case GateArity::SINGLE:
                // One AstNode per target.
                for (Target t : targets) {
                    // Physical readouts and MPAD accept inline symmetric record noise.
                    bool is_noisy_meas = accepts_measurement_modifiers && arg > 0.0;

                    // Pass args through directly; zero-arg gates get an empty vector.
                    std::vector<double> node_args = args;
                    if (is_noisy_meas && !node_args.empty()) {
                        node_args[0] = 0.0;
                    }

                    AstNode node{gate, {t}, std::move(node_args), line_num};
                    node.tag = tag;
                    update_circuit_stats(node, circuit);
                    circuit.nodes.push_back(std::move(node));

                    if (is_noisy_meas) {
                        // Emit READOUT_NOISE targeting the just-created measurement.
                        uint32_t meas_idx = circuit.num_measurements - 1;
                        circuit.nodes.push_back(
                            {GateType::READOUT_NOISE, {Target::rec(meas_idx)}, {arg}, line_num});
                    }
                }
                break;

            case GateArity::PAIR:
                // Targets consumed in pairs.
                if (targets.size() % 2 != 0) {
                    throw ParseError(
                        "Gate " + std::string(gate_name(gate)) + " requires pairs of targets",
                        line_num);
                }

                // Check before parity measurements desugar into Pauli products.
                if (is_unitary(gate) || is_noise_gate(gate) || is_physical_measurement(gate)) {
                    for (size_t i = 0; i < targets.size(); i += 2) {
                        if (targets[i].value() == targets[i + 1].value()) {
                            throw ParseError("Gate " + std::string(gate_name(gate)) +
                                                 " requires distinct qubit targets",
                                             line_num);
                        }
                    }
                }

                // MXX/MYY/MZZ: desugar into MPP with Pauli-tagged targets.
                if (gate == GateType::MXX || gate == GateType::MYY || gate == GateType::MZZ) {
                    uint32_t pauli_flag = (gate == GateType::MXX)   ? Target::kPauliX
                                          : (gate == GateType::MYY) ? Target::kPauliY
                                                                    : Target::kPauliZ;
                    for (size_t i = 0; i < targets.size(); i += 2) {
                        Target t0 = targets[i];
                        Target t1 = targets[i + 1];
                        // Build Pauli-tagged targets, preserving inversion flags.
                        Target p0 = Target::pauli(t0.value(), pauli_flag);
                        Target p1 = Target::pauli(t1.value(), pauli_flag);
                        if (t0.is_inverted())
                            p0 = p0.inverted();
                        if (t1.is_inverted())
                            p1 = p1.inverted();

                        // Update qubit tracking.
                        circuit.num_qubits = std::max(circuit.num_qubits, t0.value() + 1);
                        circuit.num_qubits = std::max(circuit.num_qubits, t1.value() + 1);

                        bool is_noisy_meas = arg > 0.0;
                        circuit.nodes.push_back({GateType::MPP,
                                                 {p0, p1},
                                                 is_noisy_meas ? std::vector<double>{} : args,
                                                 line_num});
                        circuit.num_measurements++;

                        if (is_noisy_meas) {
                            uint32_t meas_idx = circuit.num_measurements - 1;
                            circuit.nodes.push_back({GateType::READOUT_NOISE,
                                                     {Target::rec(meas_idx)},
                                                     {arg},
                                                     line_num});
                        }
                    }
                    break;
                }

                for (size_t i = 0; i < targets.size(); i += 2) {
                    Target t0 = targets[i];
                    Target t1 = targets[i + 1];

                    if (is_noncomputational_interaction(gate) &&
                        (t0.has_pauli() || t1.has_pauli() || t0.value() == t1.value())) {
                        throw ParseError("Interaction requires distinct plain qubit targets",
                                         line_num);
                    }
                    AstNode node{gate, {t0, t1}, args, line_num};
                    update_circuit_stats(node, circuit);
                    circuit.nodes.push_back(std::move(node));
                }
                break;

            case GateArity::TRIPLE:
                if (targets.size() % 3 != 0) {
                    throw ParseError(
                        "Gate " + std::string(gate_name(gate)) + " requires triples of targets",
                        line_num);
                }
                for (size_t i = 0; i < targets.size(); i += 3) {
                    if (targets[i].value() == targets[i + 1].value() ||
                        targets[i].value() == targets[i + 2].value() ||
                        targets[i + 1].value() == targets[i + 2].value()) {
                        throw ParseError("Gate " + std::string(gate_name(gate)) +
                                             " requires distinct qubit targets",
                                         line_num);
                    }
                    AstNode node{
                        gate, {targets[i], targets[i + 1], targets[i + 2]}, args, line_num};
                    update_circuit_stats(node, circuit);
                    circuit.nodes.push_back(std::move(node));
                }
                break;

            case GateArity::ANNOTATION:
                circuit.nodes.push_back({gate, targets, args, line_num});
                break;

            case GateArity::MULTI:
                // Should be handled by parse_mpp.
                throw ParseError("Internal error: MULTI arity in parse_standard_gate", line_num);
        }
    }

    // Parse a single target token.
    Target parse_target(std::string_view token, uint32_t line_num, Circuit& circuit) {
        bool inverted = false;
        std::string_view s = token;

        // Check for inversion flag.
        if (!s.empty() && s[0] == '!') {
            inverted = true;
            s.remove_prefix(1);
        }

        // Check for rec[-k] reference.
        if (s.starts_with("rec[")) {
            auto close_bracket = s.find(']');
            if (close_bracket == std::string_view::npos) {
                throw ParseError("Unclosed bracket in rec reference", line_num);
            }

            // Ensure ] is at the end (no trailing characters).
            if (close_bracket + 1 != s.size()) {
                throw ParseError("Trailing characters after rec reference: " + std::string(token),
                                 line_num);
            }

            std::string_view offset_str = s.substr(4, close_bracket - 4);
            int offset;
            if (!parse_int(offset_str, offset)) {
                throw ParseError("Invalid rec offset: " + std::string(offset_str), line_num);
            }

            // rec[-k] means k measurements back from current visible count.
            if (offset >= 0) {
                throw ParseError("rec offset must be negative", line_num);
            }

            // Calculate measurement index
            int meas_count = static_cast<int>(circuit.num_measurements);
            int meas_index = meas_count + offset;
            if (meas_index < 0) {
                throw ParseError("rec reference out of bounds: rec[" + std::to_string(offset) + "]",
                                 line_num);
            }

            // Validate that the index fits in 28-bit value mask.
            if (static_cast<uint32_t>(meas_index) >= (1u << 28)) {
                throw ParseError("Measurement index too large (must be < 2^28)", line_num);
            }

            Target result = Target::rec(static_cast<uint32_t>(meas_index));
            return inverted ? result.inverted() : result;
        }

        // Plain qubit index.
        uint32_t qubit;
        if (!parse_uint(s, qubit)) {
            throw ParseError("Invalid target: " + std::string(token), line_num);
        }

        // Validate that the qubit index fits within the 28-bit encoding mask.
        if (qubit >= (1u << 28)) {
            throw ParseError("Qubit index too large (must be < 2^28): " + std::string(token),
                             line_num);
        }

        Target result = Target::qubit(qubit);
        return inverted ? result.inverted() : result;
    }

    std::vector<Target> parse_pauli_product(std::string_view product_str, GateType gate,
                                            uint32_t line_num, Circuit& circuit) {
        std::vector<Target> pauli_targets;
        std::unordered_set<uint32_t> seen_qubits;
        const std::string_view gate_name = clifft::gate_name(gate);

        size_t pos = 0;
        while (pos < product_str.size()) {
            if (product_str[pos] == '*') {
                if (pos == 0 || pos + 1 >= product_str.size() || product_str[pos + 1] == '*') {
                    throw ParseError(
                        "Malformed Pauli product in " + std::string(gate_name) + ": misplaced '*'",
                        line_num);
                }
                pos++;
                continue;
            }

            bool inverted = false;
            if (product_str[pos] == '!') {
                const bool supports_inversion =
                    is_physical_measurement(gate) || gate == GateType::SPP ||
                    gate == GateType::SPP_DAG || gate == GateType::TPP ||
                    gate == GateType::TPP_DAG || gate == GateType::R_PAULI ||
                    is_conditioned_phase_gate(gate);
                if (!supports_inversion) {
                    throw_invalid_target_modifiers(target_token_at(product_str, pos), gate_name,
                                                   line_num);
                }
                inverted = true;
                pos++;
                if (pos >= product_str.size() || product_str[pos] == '*') {
                    throw ParseError("Expected Pauli target after '!'", line_num);
                }
            }

            char pauli_char = product_str[pos];
            uint32_t pauli_flag;
            switch (pauli_char) {
                case 'X':
                    pauli_flag = Target::kPauliX;
                    break;
                case 'Y':
                    pauli_flag = Target::kPauliY;
                    break;
                case 'Z':
                    pauli_flag = Target::kPauliZ;
                    break;
                default:
                    throw ParseError("Invalid Pauli in " + std::string(gate_name) + ": " +
                                         std::string(1, pauli_char),
                                     line_num);
            }
            pos++;

            size_t num_start = pos;
            while (pos < product_str.size() &&
                   std::isdigit(static_cast<unsigned char>(product_str[pos]))) {
                pos++;
            }

            if (num_start == pos) {
                std::string msg = "Expected qubit index after Pauli letter";
                if (gate == GateType::R_PAULI) {
                    msg += " in R_PAULI";
                }
                throw ParseError(msg, line_num);
            }

            uint32_t qubit;
            if (!parse_uint(std::string_view(product_str).substr(num_start, pos - num_start),
                            qubit)) {
                throw ParseError("Invalid qubit index in " + std::string(gate_name), line_num);
            }

            if (qubit >= (1u << 28)) {
                throw ParseError("Qubit index too large (must be < 2^28)", line_num);
            }

            if (!seen_qubits.insert(qubit).second) {
                throw ParseError("Duplicate qubit in " + std::string(gate_name) + " product",
                                 line_num);
            }

            if (pauli_targets.size() >= kMaxTargetsPerInstruction) {
                if (gate == GateType::R_PAULI) {
                    throw ParseError("Too many Pauli terms in R_PAULI product", line_num);
                }
                throw ParseError("Too many Pauli terms in product (limit: " +
                                     std::to_string(kMaxTargetsPerInstruction) + ")",
                                 line_num);
            }

            Target target = Target::pauli(qubit, pauli_flag);
            if (inverted) {
                target = target.inverted();
            }
            pauli_targets.push_back(target);
            circuit.num_qubits = std::max(circuit.num_qubits, qubit + 1);
        }

        if (pauli_targets.empty()) {
            throw ParseError("Empty Pauli product in " + std::string(gate_name), line_num);
        }

        return pauli_targets;
    }

    std::vector<std::vector<Target>> parse_pauli_products(std::string_view targets_str,
                                                          GateType gate, uint32_t line_num,
                                                          Circuit& circuit) {
        std::vector<std::vector<Target>> products;
        std::string_view remaining = targets_str;
        const std::string_view gate_name = clifft::gate_name(gate);

        while (true) {
            std::string_view product_str = next_token(remaining);
            if (product_str.empty())
                break;

            if (products.size() >= kMaxTargetsPerInstruction) {
                throw ParseError("Too many " + std::string(gate_name) + " products (limit: " +
                                     std::to_string(kMaxTargetsPerInstruction) + ")",
                                 line_num);
            }

            products.push_back(parse_pauli_product(product_str, gate, line_num, circuit));
        }

        if (products.empty()) {
            throw ParseError(std::string(gate_name) + " requires at least one Pauli product",
                             line_num);
        }

        return products;
    }

    void parse_pauli_product_phases(GateType gate, std::string_view targets_str, uint32_t line_num,
                                    Circuit& circuit) {
        auto products = parse_pauli_products(targets_str, gate, line_num, circuit);
        for (auto& pauli_targets : products) {
            circuit.nodes.push_back({gate, std::move(pauli_targets), {}, line_num});
        }
    }

    std::vector<Target> parse_correlated_pauli_targets(std::string_view targets_str,
                                                       std::string_view gate_name,
                                                       uint32_t line_num, Circuit& circuit) {
        struct FoldedTerm {
            uint32_t qubit;
            uint8_t xz_bits;
        };

        std::vector<FoldedTerm> terms;
        std::unordered_map<uint32_t, size_t> term_index;

        size_t pos = 0;
        while (pos < targets_str.size()) {
            while (pos < targets_str.size() &&
                   std::isspace(static_cast<unsigned char>(targets_str[pos]))) {
                ++pos;
            }
            while (pos < targets_str.size() && targets_str[pos] == '*') {
                ++pos;
                while (pos < targets_str.size() &&
                       std::isspace(static_cast<unsigned char>(targets_str[pos]))) {
                    ++pos;
                }
            }
            if (pos >= targets_str.size()) {
                break;
            }

            if (targets_str[pos] == '!') {
                throw_invalid_target_modifiers(target_token_at(targets_str, pos), gate_name,
                                               line_num);
            }

            char pauli_char = targets_str[pos];
            uint8_t xz_bits;
            switch (pauli_char) {
                case 'X':
                    xz_bits = 1;
                    break;
                case 'Y':
                    xz_bits = 3;
                    break;
                case 'Z':
                    xz_bits = 2;
                    break;
                default:
                    throw ParseError(
                        "Gate " + std::string(gate_name) + " only accepts Pauli targets", line_num);
            }
            ++pos;

            size_t num_start = pos;
            while (pos < targets_str.size() &&
                   std::isdigit(static_cast<unsigned char>(targets_str[pos]))) {
                ++pos;
            }
            if (num_start == pos) {
                throw ParseError(
                    "Expected qubit index after Pauli letter in " + std::string(gate_name),
                    line_num);
            }

            uint32_t qubit;
            if (!parse_uint(targets_str.substr(num_start, pos - num_start), qubit)) {
                throw ParseError("Invalid qubit index in " + std::string(gate_name), line_num);
            }
            if (qubit >= (1u << 28)) {
                throw ParseError("Qubit index too large (must be < 2^28)", line_num);
            }

            if (pos < targets_str.size() &&
                !std::isspace(static_cast<unsigned char>(targets_str[pos])) &&
                targets_str[pos] != '*') {
                throw ParseError("Targets in " + std::string(gate_name) +
                                     " must be separated by whitespace or '*'",
                                 line_num);
            }

            auto [it, inserted] = term_index.emplace(qubit, terms.size());
            if (inserted) {
                if (terms.size() >= kMaxTargetsPerInstruction) {
                    throw ParseError(
                        "Too many Pauli terms in " + std::string(gate_name) + " product", line_num);
                }
                terms.push_back({qubit, 0});
            }
            FoldedTerm& term = terms[it->second];
            term.xz_bits ^= xz_bits;
            circuit.num_qubits = std::max(circuit.num_qubits, qubit + 1);
        }

        std::vector<Target> targets;
        targets.reserve(terms.size());
        for (const auto& term : terms) {
            uint32_t pauli_flag;
            switch (term.xz_bits) {
                case 1:
                    pauli_flag = Target::kPauliX;
                    break;
                case 2:
                    pauli_flag = Target::kPauliZ;
                    break;
                case 3:
                    pauli_flag = Target::kPauliY;
                    break;
                default:
                    continue;
            }

            Target target = Target::pauli(term.qubit, pauli_flag);
            targets.push_back(target);
        }

        return targets;
    }

    void parse_correlated_error(GateType gate, std::string_view targets_str, uint32_t line_num,
                                Circuit& circuit, const std::vector<double>& args) {
        auto targets =
            parse_correlated_pauli_targets(targets_str, clifft::gate_name(gate), line_num, circuit);
        circuit.nodes.push_back({gate, std::move(targets), args, line_num});
    }

    // Parse MPP instruction with multiple Pauli products.
    void parse_mpp(std::string_view targets_str, uint32_t line_num, Circuit& circuit, double arg) {
        auto products = parse_pauli_products(targets_str, GateType::MPP, line_num, circuit);
        for (auto& pauli_targets : products) {
            // Decompose noisy MPP: MPP(p) -> MPP + READOUT_NOISE
            bool is_noisy_meas = arg > 0.0;

            // Emit one AstNode per product.
            // MPP is a visible measurement.
            AstNode node{GateType::MPP, std::move(pauli_targets), {}, line_num};
            circuit.num_measurements++;
            circuit.nodes.push_back(std::move(node));

            if (is_noisy_meas) {
                uint32_t meas_idx = circuit.num_measurements - 1;
                circuit.nodes.push_back(
                    {GateType::READOUT_NOISE, {Target::rec(meas_idx)}, {arg}, line_num});
            }
        }
    }

    // Parse EXP_VAL instruction with multiple Pauli products.
    // Same Pauli product syntax as MPP but no noise argument.
    // Increments num_exp_vals (not num_measurements).
    void parse_exp_val(std::string_view targets_str, uint32_t line_num, Circuit& circuit) {
        auto products = parse_pauli_products(targets_str, GateType::EXP_VAL, line_num, circuit);
        for (auto& pauli_targets : products) {
            // Emit one AstNode per product.
            AstNode node{GateType::EXP_VAL, std::move(pauli_targets), {}, line_num};
            circuit.num_exp_vals++;
            circuit.nodes.push_back(std::move(node));
        }
    }

    // Parse R_PAULI instruction: R_PAULI(alpha) X0*Y1*Z2
    // Exactly one Pauli product with the rotation angle from args[0].
    void parse_r_pauli(std::string_view targets_str, uint32_t line_num, Circuit& circuit,
                       const std::vector<double>& args) {
        std::string_view product_str = next_token(targets_str);
        if (product_str.empty()) {
            throw ParseError("R_PAULI requires a Pauli product (e.g. X0*Y1*Z2)", line_num);
        }

        // Check no extra tokens.
        std::string_view extra = next_token(targets_str);
        if (!extra.empty()) {
            throw ParseError("R_PAULI takes exactly one Pauli product", line_num);
        }

        auto pauli_targets = parse_pauli_product(product_str, GateType::R_PAULI, line_num, circuit);

        circuit.nodes.push_back({GateType::R_PAULI, std::move(pauli_targets), args, line_num});
    }

    // Parse MPARITY: the parity of its rec[-k] targets becomes one new record.
    // A `!` on a target inverts that bit.
    void parse_mparity(std::string_view targets_str, uint32_t line_num, Circuit& circuit) {
        std::vector<Target> targets;
        while (true) {
            const std::string_view token = next_token(targets_str);
            if (token.empty()) {
                break;
            }
            if (targets.size() >= kMaxTargetsPerInstruction) {
                throw ParseError("Too many MPARITY targets (limit: " +
                                     std::to_string(kMaxTargetsPerInstruction) + ")",
                                 line_num);
            }
            if (!is_rec_token(token)) {
                throw ParseError("MPARITY targets must be rec[-k] references", line_num);
            }
            targets.push_back(parse_target(token, line_num, circuit));
        }
        if (targets.empty()) {
            throw ParseError("Gate MPARITY requires targets", line_num);
        }
        circuit.nodes.push_back({GateType::MPARITY, std::move(targets), {}, line_num});
        circuit.num_measurements++;
    }

    // Parse CONTROL_TABLE[name](e_0, ..., e_{2^n - 1}) with 1 <= n <= 16.
    void parse_control_table(std::string tag, std::string_view rest, uint32_t line_num,
                             Circuit& circuit) {
        if (tag.empty()) {
            throw ParseError("CONTROL_TABLE requires a [name] tag", line_num);
        }
        if (!defined_control_tables_.insert(tag).second) {
            throw ParseError("Duplicate CONTROL_TABLE name: " + tag, line_num);
        }
        if (rest.empty() || rest.front() != '(') {
            throw ParseError("CONTROL_TABLE requires parenthesized integer entries", line_num);
        }
        const size_t close_paren = rest.find(')');
        if (close_paren == std::string_view::npos) {
            throw ParseError("Unclosed parenthesis", line_num);
        }
        const std::string_view after_paren = trim(rest.substr(close_paren + 1));
        if (!after_paren.empty()) {
            throw ParseError("CONTROL_TABLE takes no targets", line_num);
        }

        std::string_view entries_str = trim(rest.substr(1, close_paren - 1));
        if (entries_str.empty()) {
            throw ParseError("CONTROL_TABLE requires 2^n entries with 1 <= n <= 16", line_num);
        }

        std::vector<double> entries;
        while (true) {
            const size_t comma_pos = entries_str.find(',');
            const std::string_view token =
                trim(comma_pos == std::string_view::npos ? entries_str
                                                         : entries_str.substr(0, comma_pos));
            if (token.empty()) {
                throw ParseError("Invalid CONTROL_TABLE entry", line_num);
            }
            if (entries.size() >= kMaxControlTableEntries) {
                throw ParseError("CONTROL_TABLE requires 2^n entries with 1 <= n <= 16", line_num);
            }
            uint32_t entry = 0;
            const auto parsed = std::from_chars(token.data(), token.data() + token.size(), entry);
            if (parsed.ec == std::errc::result_out_of_range) {
                throw ParseError("CONTROL_TABLE entry exceeds 32-bit unsigned integer range: " +
                                     std::string(token),
                                 line_num);
            }
            if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size()) {
                throw ParseError("Invalid CONTROL_TABLE entry: " + std::string(token), line_num);
            }
            entries.push_back(static_cast<double>(entry));
            if (comma_pos == std::string_view::npos) {
                break;
            }
            entries_str = trim(entries_str.substr(comma_pos + 1));
        }

        if (entries.size() < 2 || !std::has_single_bit(entries.size())) {
            throw ParseError("CONTROL_TABLE requires 2^n entries with 1 <= n <= 16", line_num);
        }
        circuit.nodes.push_back(
            {GateType::CONTROL_TABLE, {}, std::move(entries), line_num, std::move(tag)});
    }

    // Parse MCONTROL[name](m) inputs (or MCONTROL[name] inputs, defaulting to m = 1).
    void parse_mcontrol(std::string tag, std::string_view rest, uint32_t line_num,
                        Circuit& circuit) {
        if (tag.empty()) {
            throw ParseError("MCONTROL requires a [name] tag", line_num);
        }

        uint32_t num_outputs = 1;
        std::vector<double> args;
        if (!rest.empty() && rest.front() == '(') {
            const size_t close_paren = rest.find(')');
            if (close_paren == std::string_view::npos) {
                throw ParseError("Unclosed parenthesis", line_num);
            }
            const std::string_view arg_str = trim(rest.substr(1, close_paren - 1));
            uint32_t parsed_outputs = 0;
            const auto parsed =
                std::from_chars(arg_str.data(), arg_str.data() + arg_str.size(), parsed_outputs);
            if (arg_str.empty() || parsed.ec != std::errc{} ||
                parsed.ptr != arg_str.data() + arg_str.size() || parsed_outputs < 1 ||
                parsed_outputs > kMaxControlTableOutputs) {
                throw ParseError("MCONTROL output bit count must be an integer in [1, 32]",
                                 line_num);
            }
            num_outputs = parsed_outputs;
            args.push_back(static_cast<double>(num_outputs));
            rest = trim(rest.substr(close_paren + 1));
        }

        std::vector<Target> targets;
        while (true) {
            const std::string_view token = next_token(rest);
            if (token.empty()) {
                break;
            }
            if (!is_rec_token(token)) {
                throw ParseError("MCONTROL targets must be rec[-k] references", line_num);
            }
            if (targets.size() >= kMaxControlTableInputs) {
                throw ParseError("MCONTROL accepts at most 16 input record targets", line_num);
            }
            targets.push_back(parse_target(token, line_num, circuit));
        }
        if (targets.empty()) {
            throw ParseError("Gate MCONTROL requires targets", line_num);
        }
        if (uint64_t{circuit.num_measurements} + num_outputs >
            std::numeric_limits<uint32_t>::max()) {
            throw ParseError("Measurement record count overflow", line_num);
        }

        circuit.nodes.push_back(
            {GateType::MCONTROL, std::move(targets), std::move(args), line_num, std::move(tag)});
        circuit.num_measurements += num_outputs;
    }

    // Parse DETECTOR with rec[-k] targets.
    void parse_detector(std::string_view targets_str, uint32_t line_num, Circuit& circuit) {
        std::vector<Target> targets;
        std::string_view remaining = targets_str;

        while (true) {
            std::string_view token = next_token(remaining);
            if (token.empty())
                break;

            if (targets.size() >= kMaxTargetsPerInstruction) {
                throw ParseError("Too many DETECTOR targets (limit: " +
                                     std::to_string(kMaxTargetsPerInstruction) + ")",
                                 line_num);
            }

            // DETECTOR only accepts rec[-k] targets.
            if (!token.starts_with("rec[")) {
                throw ParseError("DETECTOR targets must be rec[-k] references", line_num);
            }

            Target target = parse_target(token, line_num, circuit);
            targets.push_back(target);
        }

        circuit.nodes.push_back({GateType::DETECTOR, std::move(targets), {}, line_num});
        circuit.num_detectors++;
    }

    // Parse OBSERVABLE_INCLUDE with observable index and rec[-k] targets.
    void parse_observable_include(std::string_view targets_str, uint32_t line_num, Circuit& circuit,
                                  double arg) {
        std::vector<Target> targets;
        std::string_view remaining = targets_str;

        while (true) {
            std::string_view token = next_token(remaining);
            if (token.empty())
                break;

            if (targets.size() >= kMaxTargetsPerInstruction) {
                throw ParseError("Too many OBSERVABLE_INCLUDE targets (limit: " +
                                     std::to_string(kMaxTargetsPerInstruction) + ")",
                                 line_num);
            }

            // OBSERVABLE_INCLUDE only accepts rec[-k] targets.
            if (!token.starts_with("rec[")) {
                throw ParseError("OBSERVABLE_INCLUDE targets must be rec[-k] references", line_num);
            }

            Target target = parse_target(token, line_num, circuit);
            targets.push_back(target);
        }

        // Observable index is stored in arg. Validate it's a non-negative integer.
        if (arg < 0.0) {
            throw ParseError("OBSERVABLE_INCLUDE index must be non-negative", line_num);
        }
        auto obs_idx = static_cast<uint32_t>(arg);
        if (static_cast<double>(obs_idx) != arg) {
            throw ParseError("OBSERVABLE_INCLUDE index must be an integer", line_num);
        }
        circuit.num_observables = std::max(circuit.num_observables, obs_idx + 1);

        circuit.nodes.push_back(
            {GateType::OBSERVABLE_INCLUDE, std::move(targets), {arg}, line_num});
    }

    // Update circuit statistics after adding a node.
    void update_circuit_stats(const AstNode& node, Circuit& circuit) {
        // MPAD targets are classical boolean literals, not qubit indices.
        if (node.gate != GateType::MPAD) {
            for (Target t : node.targets) {
                if (!t.is_rec()) {
                    uint32_t q = t.value();
                    circuit.num_qubits = std::max(circuit.num_qubits, q + 1);
                }
            }
        }

        // Padding and status probes occupy record slots just like physical readouts.
        if (is_measurement(node.gate)) {
            circuit.num_measurements++;
        }
    }
};

}  // namespace

GateType parse_gate_name(std::string_view name) {
    return find_gate(name);
}

Circuit parse(std::string_view text) {
    return parse(text, kMaxUnrolledOps);
}

Circuit parse(std::string_view text, size_t max_ops) {
    Parser parser(text, max_ops);
    return parser.parse();
}

Circuit parse_file(const std::string& path) {
    return parse_file(path, kMaxUnrolledOps);
}

Circuit parse_file(const std::string& path, size_t max_ops) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    auto size = file.tellg();
    if (size < 0) {
        throw std::runtime_error("Error determining file size: " + path);
    }

    constexpr std::streamsize kMaxFileSize = 1024LL * 1024LL * 1024LL;
    if (size > kMaxFileSize) {
        throw std::runtime_error("Circuit file exceeds 1GB memory limit (" + std::to_string(size) +
                                 " bytes).");
    }
    file.seekg(0, std::ios::beg);

    auto buf_size = static_cast<size_t>(size);
    auto buffer = std::make_unique<char[]>(buf_size);
    if (!file.read(buffer.get(), size)) {
        throw std::runtime_error("Error reading file: " + path);
    }
    return parse(std::string_view(buffer.get(), buf_size), max_ops);
}

}  // namespace clifft
