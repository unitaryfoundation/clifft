// Exact small-circuit checks for runtime Clifford frames and for T regions
// whose rotation signs depend on the shot. A Pauli fault, a readout flip on
// feedback, or a random stabilizer outcome that crosses a T-family rotation
// changes the trajectory by a Clifford:
// exp(-i pi/8 (-1)^t P) = exp(+i pi/4 t P) exp(-i pi/8 P). Each case compares
// the complete joint distribution of a sampling plan against an independent
// dense calculation.

#include "clifft/circuit/parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/sampling/batch/executor.h"
#include "clifft/sampling/early_postselection.h"
#include "clifft/sampling/executable_plan.h"
#include "clifft/sampling/executor.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sampler.h"
#include "clifft/sampling/sharing_executor.h"
#include "clifft/sampling/state_queries.h"
#include "clifft/util/numeric.h"
#include "clifft/util/xoshiro.h"

#include "dense_circuit_oracle.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <complex>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace clifft::test {
namespace {

using sampling::AffineBool;
using sampling::FramePauli;
using sampling::PlannedAction;
using sampling::RecordSlot;
using sampling::SamplingPlan;
using sampling::SymbolId;
using sampling::SymbolKind;

// One step of a small program written directly on frame coordinates. A
// rotation applies exp(-i * pi * half_turns * P / 2). Its parity is the XOR of
// the listed earlier records and noise bits: a Clifford angle with a parity is
// applied only when the parity is one, and any other angle is negated by it.
struct FrameStep {
    enum class Kind : uint8_t { Rotation, Measurement };

    Kind kind = Kind::Rotation;
    uint64_t x = 0;
    uint64_t z = 0;
    double half_turns = 0.0;
    std::vector<uint32_t> records{};
    std::vector<uint32_t> noise{};

    [[nodiscard]] bool has_parity() const { return !records.empty() || !noise.empty(); }
};

struct FrameProgram {
    uint32_t num_qubits = 0;
    // Each noise bit is an independent Bernoulli variable with this probability.
    std::vector<double> noise_probabilities{};
    std::vector<FrameStep> steps{};
};

FrameStep rotate(uint64_t x, uint64_t z, double half_turns, std::vector<uint32_t> records = {},
                 std::vector<uint32_t> noise = {}) {
    return {FrameStep::Kind::Rotation, x, z, half_turns, std::move(records), std::move(noise)};
}

FrameStep measure(uint64_t x, uint64_t z) {
    return {FrameStep::Kind::Measurement, x, z, 0.0, {}, {}};
}

// Lowers a program to a plan whose frame covers every coordinate from the
// first action, so all quantum work goes through frame actions.
SamplingPlan build_frame_plan(const FrameProgram& program) {
    SamplingPlan plan;
    plan.num_qubits = program.num_qubits;
    plan.frame_width = program.num_qubits;
    for (double probability : program.noise_probabilities) {
        const SymbolId symbol{static_cast<uint32_t>(plan.symbols.size())};
        plan.symbols.push_back(SymbolKind::Presampled);
        plan.presampled_noise_sites.push_back({probability, {{symbol, probability}}});
    }
    std::vector<AffineBool> record_values;
    uint32_t width = 0;
    for (const FrameStep& step : program.steps) {
        AffineBool parity;
        for (uint32_t record : step.records) {
            parity ^= record_values.at(record);
        }
        for (uint32_t bit : step.noise) {
            parity ^= AffineBool::symbol(SymbolId{bit});
        }
        FramePauli pauli{{step.x}, {step.z}};
        if (step.kind == FrameStep::Kind::Measurement) {
            const SymbolId branch{static_cast<uint32_t>(plan.symbols.size())};
            plan.symbols.push_back(SymbolKind::Branch);
            const RecordSlot record{static_cast<uint32_t>(record_values.size())};
            record_values.push_back(AffineBool::symbol(branch));
            plan.actions.push_back({width, width,
                                    sampling::MeasureFramePauli{std::move(pauli), branch,
                                                                record_values.back(), record}});
        } else if (const auto clifford = classify_clifford_rotation(step.half_turns)) {
            if (*clifford == CliffordRotation::IDENTITY) {
                continue;
            }
            plan.actions.push_back(
                {width, width,
                 sampling::ApplyConditionalClifford{
                     std::move(pauli), *clifford, step.has_parity() ? parity : AffineBool(true)}});
        } else {
            const uint32_t after = std::min(width + 1, program.num_qubits);
            plan.actions.push_back(
                {width, after,
                 sampling::RotateFramePauli{std::move(pauli), step.half_turns, std::move(parity)}});
            width = after;
        }
    }
    plan.num_visible_records = static_cast<uint32_t>(record_values.size());
    plan.peak_active_width = width;
    return plan;
}

// The same plan after `width` promotions and `width` measurements with fixed
// outcomes. They draw nothing from the RNG and leave |0...0>, but raise the
// storage allocated at construction to the width the frame later needs.
SamplingPlan with_storage_from_the_start(const SamplingPlan& lazy, uint32_t width) {
    SamplingPlan eager = lazy;
    eager.num_hidden_records = width;
    eager.peak_active_width = width;
    std::vector<PlannedAction> prefix;
    for (uint32_t active = 0; active < width; ++active) {
        prefix.push_back({active, active + 1, sampling::PromoteDormantRotation{0.0, AffineBool{}}});
    }
    for (uint32_t active = width; active > 0; --active) {
        const SymbolId branch{static_cast<uint32_t>(eager.symbols.size())};
        eager.symbols.push_back(SymbolKind::Branch);
        prefix.push_back({active, active - 1,
                          sampling::MeasureActivePauli{
                              sampling::ActivePauli{0, 1}, 0, branch, AffineBool::symbol(branch),
                              RecordSlot{lazy.num_visible_records + active - 1}}});
    }
    eager.actions.insert(eager.actions.begin(), prefix.begin(), prefix.end());
    return eager;
}

// Evaluates the same program with a 2^n statevector, branching on each
// measurement and summing over the noise bits.
ExactPlanDistribution dense_frame_distribution(const FrameProgram& program) {
    using namespace detail_dense_oracle;
    uint32_t num_records = 0;
    for (const FrameStep& step : program.steps) {
        num_records += step.kind == FrameStep::Kind::Measurement;
    }
    ExactPlanDistribution distribution;
    distribution.num_visible_records = num_records;
    const size_t num_noise = program.noise_probabilities.size();
    for (size_t noise = 0; noise < (size_t{1} << num_noise); ++noise) {
        double weight = 1.0;
        for (size_t bit = 0; bit < num_noise; ++bit) {
            const double p = program.noise_probabilities[bit];
            weight *= ((noise >> bit) & 1) != 0 ? p : 1.0 - p;
        }
        TrajectoryBranch initial;
        initial.psi.assign(size_t{1} << program.num_qubits, {0.0, 0.0});
        initial.psi[0] = {1.0, 0.0};
        initial.probability = weight;
        initial.records.assign(num_records, 0);
        std::vector<TrajectoryBranch> branches{std::move(initial)};
        for (const FrameStep& step : program.steps) {
            const PauliSpec spec{step.x, step.z, false};
            if (step.kind == FrameStep::Kind::Measurement) {
                std::vector<TrajectoryBranch> next;
                for (const TrajectoryBranch& branch : branches) {
                    branch_projective_measurement(branch, program.num_qubits, spec, true, false,
                                                  nullptr, next, 1e-18,
                                                  distribution.omitted_probability_bound);
                }
                branches = std::move(next);
                continue;
            }
            const bool is_clifford = classify_clifford_rotation(step.half_turns).has_value();
            for (TrajectoryBranch& branch : branches) {
                bool parity = false;
                for (uint32_t record : step.records) {
                    parity ^= branch.records.at(record) != 0;
                }
                for (uint32_t bit : step.noise) {
                    parity ^= ((noise >> bit) & 1) != 0;
                }
                if (is_clifford && step.has_parity() && !parity) {
                    continue;
                }
                apply_pauli_rotation(branch.psi, program.num_qubits, spec,
                                     !is_clifford && parity ? -step.half_turns : step.half_turns);
            }
        }
        for (const TrajectoryBranch& branch : branches) {
            uint64_t bits = 0;
            for (uint32_t record = 0; record < num_records; ++record) {
                bits |= uint64_t{branch.records[record]} << record;
            }
            distribution.kept_outcomes.push_back({{bits, 0, 0, {}}, branch.probability});
        }
    }
    canonicalize_outcome_entries(distribution.kept_outcomes);
    return distribution;
}

void check_frame_program(const FrameProgram& program) {
    const SamplingPlan plan = build_frame_plan(program);
    require_distributions_equal(dense_frame_distribution(program),
                                compute_exact_plan_distribution(plan));
}

constexpr uint64_t kQ0 = 1;
constexpr uint64_t kQ1 = 2;

// CX with control c and target t, up to a global phase, as three commuting
// Clifford rotations.
void append_cx(std::vector<FrameStep>& steps, uint64_t control, uint64_t target) {
    steps.push_back(rotate(0, control, 0.5));
    steps.push_back(rotate(target, 0, 0.5));
    steps.push_back(rotate(target, control, 1.5));
}

// Gate teleportation of T onto exp(-i pi theta Y / 2)|0>: entangle with the
// magic state T|+>, measure it, and apply S when the outcome is one. Undoing T
// and the preparation then returns the data qubit to |0> on every shot.
FrameProgram t_teleportation(double theta, bool apply_correction) {
    FrameProgram program;
    program.num_qubits = 2;
    auto& steps = program.steps;
    steps.push_back(rotate(kQ0, kQ0, theta));
    steps.push_back(rotate(kQ1, kQ1, 0.5));
    steps.push_back(rotate(0, kQ1, 0.25));
    append_cx(steps, kQ0, kQ1);
    steps.push_back(measure(0, kQ1));
    if (apply_correction) {
        steps.push_back(rotate(0, kQ0, 0.5, {0}));
    }
    steps.push_back(rotate(0, kQ0, -0.25));
    steps.push_back(rotate(kQ0, kQ0, -theta));
    steps.push_back(measure(0, kQ0));
    return program;
}

FrameProgram random_frame_program(Xoshiro256PlusPlus& rng) {
    const auto below = [&](uint32_t bound) {
        return static_cast<uint32_t>(rng.next_double() * bound);
    };
    FrameProgram program;
    program.num_qubits = 1 + below(4);
    program.noise_probabilities.assign(below(3), 0.0);
    for (double& probability : program.noise_probabilities) {
        probability = 0.1 + 0.5 * rng.next_double();
    }
    const uint64_t mask = (uint64_t{1} << program.num_qubits) - 1;
    const uint32_t num_steps = 6 + below(14);
    uint32_t num_records = 0;
    for (uint32_t i = 0; i < num_steps; ++i) {
        uint64_t x = 0;
        uint64_t z = 0;
        while ((x | z) == 0) {
            x = below(16) & mask;
            z = below(16) & mask;
        }
        if (num_records < 7 && below(4) == 0) {
            program.steps.push_back(measure(x, z));
            ++num_records;
            continue;
        }
        constexpr double kAngles[] = {0.5, 1.0, 1.5, 0.5, 1.5, 0.25, -0.25, 0.137};
        FrameStep step = rotate(x, z, kAngles[below(8)]);
        if (below(2) == 0) {
            if (num_records != 0 && below(2) == 0) {
                step.records.push_back(below(num_records));
            }
            if (!program.noise_probabilities.empty() && (step.records.empty() || below(2) == 0)) {
                step.noise.push_back(
                    below(static_cast<uint32_t>(program.noise_probabilities.size())));
            }
        }
        program.steps.push_back(std::move(step));
    }
    return program;
}

struct SignedRegionCase {
    std::string name;
    std::string source;
    // One flag per detector; nonzero entries are postselected.
    std::vector<uint8_t> postselection_mask{};
};

std::vector<SignedRegionCase> signed_region_cases() {
    return {
        // On two pairs the frame Paulis X_a*X_b and Y_a*Y_b are measured as
        // Z0*Z1 and Y0*X2*Y1*X3. Their product is -Z_a*Z_b, so the stabilizers
        // that retire the frame carry a negative sign, which the X checks then
        // read back.
        {"checks whose product is negative fix a frame",
         "H 0 1\nCX 0 2\nCX 1 3\nX_ERROR(0.3) 0\nX_ERROR(0.2) 1\nT 0 1\nT_DAG 2 3\n"
         "MPP Z0*Z1\nMPP Y0*X2*Y1*X3\nMPP X0*X2*X1*X3\nM 0 1 2 3\n"},
        // The same with a third pair. Measuring X on one of its qubits replaces
        // a stabilizer outside the frame before that pair's check completes
        // the frame, and the negative stabilizer must come through it.
        {"a negative stabilizer is kept across a measurement outside the frame",
         "H 0 1 4\nCX 0 2\nCX 1 3\nCX 4 5\nX_ERROR(0.3) 0\nX_ERROR(0.2) 1\nX_ERROR(0.25) 4\n"
         "T 0 1 4\nT_DAG 2 3 5\nMPP Z0*Z1\nMPP Y0*X2*Y1*X3\nMX 4\nMPP X4*X5\n"
         "MPP X0*X2*X1*X3\nM 0 1 2 3 4 5\n"},
        // The two checks fix both of those coordinates with a negative product
        // while a third pair keeps the frame live. The T gate starts a region,
        // where the plan releases the two coordinates; the X check then reads
        // them as static coordinates.
        {"released coordinates carry a negative stabilizer",
         "H 0 1 4\nCX 0 2\nCX 1 3\nCX 4 5\nX_ERROR(0.3) 0\nX_ERROR(0.2) 1\nX_ERROR(0.25) 4\n"
         "T 0 1 4\nT_DAG 2 3 5\nMPP Z0*Z1\nMPP Y0*X2*Y1*X3\nT 4\n"
         "MPP X0*X2*X1*X3\nM 0 1 2 3 4 5\n"},
        // Measuring qubit 0 fixes its coordinate while the pair keeps the
        // frame live, and the next region releases it. A T pair about Y on
        // that qubit then cancels and disturbs nothing, so a stabilizer the
        // plan still held after the release would be released a second time
        // where the last T on qubit 0 starts a region.
        {"a released stabilizer is forgotten",
         "H 4\nCX 4 5\nX_ERROR(0.3) 4\nT 4\nT_DAG 5\nH 0\nT 0\nH 0\nM 0\n"
         "S_DAG 0\nH 0\nT 0\nT_DAG 0\nH 0\nS 0\nH 0\nT 0\nH 0\nM 0\nMPP X4*X5\nM 4 5\n"},
        // The check of the first pair is known until the T gate rotates about
        // an axis that anticommutes with it. The second check must not then
        // count as fixing the whole frame: the first check, repeated, has a
        // random outcome again.
        {"a rotation between two checks disturbs the first",
         "H 0 2\nCX 0 1\nCX 2 3\nX_ERROR(0.3) 0\nX_ERROR(0.2) 2\nT 0 2\nT_DAG 1 3\n"
         "MPP X0*X1\nT 0\nMPP X2*X3\nMPP X0*X1\nM 0 1 2 3\n"},
        // The same with a rotation that is no T gate and so joins no region.
        {"a phase rotation between two checks disturbs the first",
         "H 0 2\nCX 0 1\nCX 2 3\nX_ERROR(0.3) 0\nX_ERROR(0.2) 2\nT 0 2\nT_DAG 1 3\n"
         "MPP X0*X1\nR_Z(0.3) 0\nMPP X2*X3\nMPP X0*X1\nM 0 1 2 3\n"},
        // The same, where a measurement that reaches an idle qubit outside the
        // frame anticommutes with the first check.
        {"a check through an idle qubit disturbs an earlier one",
         "H 0 2\nCX 0 1\nCX 2 3\nX_ERROR(0.3) 0\nX_ERROR(0.2) 2\nT 0 2\nT_DAG 1 3\n"
         "MPP X0*X1\nMPP Z0*X4\nMPP X2*X3\nM 0 1 2 3 4\n"},
        {"bit and phase faults before a CCZ",
         "H 0 1 2\n"
         "X_ERROR(0.1) 0\n"
         "Z_ERROR(0.2) 1\n"
         "CCZ 0 1 2\n"
         "H 0 1 2\n"
         "M 0 1 2\n"},
        {"faults between overlapping CCZ gates and a T layer",
         "H 0 1 2 3\n"
         "CCZ 0 1 2\n"
         "DEPOLARIZE1(0.06) 1\n"
         "CCZ 1 2 3\n"
         "X_ERROR(0.1) 3\n"
         "T 0 1 2 3\n"
         "H 0 1 2 3\n"
         "M 0 1 2 3\n"},
        // Z0*Z1 stabilizes the reference state, so T 0 and T_DAG 1 cancel
        // there. The fault flips that stabilizer and leaves a Clifford.
        {"fault turns a cancelling T pair into a Clifford",
         "H 0\n"
         "CX 0 1\n"
         "X_ERROR(0.3) 0\n"
         "T 0\n"
         "T_DAG 1\n"
         "MPP X0*X1\n"
         "MPP Y0*X1\n"
         "M 0 1\n"},
        // The reference rotations merge into S. A fault between them flips the
        // second sign, so they cancel instead.
        {"fault between two T gates on one axis",
         "H 0\n"
         "T 0\n"
         "X_ERROR(0.25) 0\n"
         "T 0\n"
         "H 0\n"
         "M 0\n"},
        {"random stabilizer outcome without feedback",
         "H 0 1\n"
         "MPP Z0*Z1\n"
         "T 0\n"
         "T_DAG 1\n"
         "H 0 1\n"
         "M 0 1\n"},
        {"readout flip on Pauli feedback",
         "H 0 2\n"
         "CX 0 1\n"
         "M 1\n"
         "READOUT_NOISE(0.2, 0.3) rec[-1]\n"
         "CX rec[-1] 0\n"
         "TPP Z0*Z2\n"
         "T_DAG 2\n"
         "H 2\n"
         "M 2 0\n"},
        // Qubit 3 never enters the region, X0*X4 joins a region qubit to an
        // outside one, and the repeated Z0*Z1 is fixed by its first outcome.
        {"measurements inside and outside the region",
         "H 0 1 2 3 4\n"
         "X_ERROR(0.15) 1\n"
         "CCZ 0 1 2\n"
         "M 3\n"
         "MPP X0*X4\n"
         "MPP Z0*Z1\n"
         "MX 2\n"
         "MPP Z0*Z1\n"
         "M 0 1 4\n"},
        {"second region after measurement and reset",
         "H 0 1 2\n"
         "X_ERROR(0.1) 0\n"
         "CCZ 0 1 2\n"
         "MX 0 1 2\n"
         "R 0 1 2\n"
         "H 0 1 2\n"
         "Z_ERROR(0.1) 1\n"
         "CCZ 0 1 2\n"
         "H 0 1 2\n"
         "M 0 1 2\n"},
        // Without the fault the CCZ and both T gates act trivially. With it
        // the CCZ leaves CZ on qubits 1 and 2, and the T gates after the
        // Hadamards are no longer Clifford.
        {"non-commuting second region on live coordinates",
         "H 1 2\n"
         "X_ERROR(0.3) 0\n"
         "CCZ 0 1 2\n"
         "H 1 2\n"
         "T 1 2\n"
         "H 1 2\n"
         "M 0 1 2\n"},
        {"region entered with an active coordinate",
         "H 0 1\n"
         "T 0\n"
         "H 0\n"
         "X_ERROR(0.2) 1\n"
         "CX 1 0\n"
         "T 0 1\n"
         "TPP Z0*Z1\n"
         "H 0 1\n"
         "M 0 1\n"},
        {"mixed-basis axes with a two-qubit fault",
         "H 0 1 2\n"
         "S 1\n"
         "DEPOLARIZE2(0.3) 0 1\n"
         "TPP X0*Y1\n"
         "TPP_DAG X0*Y1*Z2\n"
         "T_DAG 2\n"
         "Y_ERROR(0.1) 2\n"
         "TPP Z2\n"
         "M 0\n"
         "MX 1 2\n"},
        {"correlated fault across two regions",
         "H 0 1 2 3\n"
         "E(0.2) X0 Z2\n"
         "ELSE_CORRELATED_ERROR(0.3) Y1 X3\n"
         "CCZ 0 1 2\n"
         "T 3\n"
         "H 0 1 2 3\n"
         "M 0 1 2 3\n"},
        // The Bell pair's T and T_DAG cancel on the reference state, while the
        // T on qubit 2 does not, so the region keeps one T and one frame-only
        // coordinate.
        {"cancelling pair beside an irreducible T",
         "H 0 2\n"
         "CX 0 1\n"
         "X_ERROR(0.2) 0\n"
         "Z_ERROR(0.3) 2\n"
         "T 0\n"
         "T_DAG 1\n"
         "T 2\n"
         "X_ERROR(0.1) 2\n"
         "MPP X0*X1*X2\n"
         "MPP Y0*X1\n"
         "MX 2\n"
         "M 0 1\n"},
        // Four T rotations on a GHZ state leave S on the reference state.
        {"GHZ state with a Clifford remainder",
         "H 0\n"
         "CX 0 1 0 2 0 3\n"
         "DEPOLARIZE1(0.15) 1\n"
         "X_ERROR(0.2) 3\n"
         "T 0 1\n"
         "T_DAG 2\n"
         "T 3\n"
         "MPP X0*X1*X2*X3\n"
         "MPP Y0*X1*X2*X3\n"
         "M 0 1 2 3\n"},
        // Qubit 3 is untouched until its T, which then adds a coordinate to
        // the live frame. Qubit 1 is rotated again in a different basis.
        {"rotations after the frame is live",
         "H 0 3\n"
         "CX 0 1\n"
         "X_ERROR(0.25) 1\n"
         "T 0\n"
         "T_DAG 1\n"
         "H 1\n"
         "T 1 3\n"
         "R_Z(0.3) 0\n"
         "CX 3 0\n"
         "H 0 1\n"
         "M 0 1\n"
         "MX 3\n"},
        {"feedback from a frame measurement",
         "H 0 2\n"
         "CX 0 1\n"
         "X_ERROR(0.3) 0\n"
         "T 0\n"
         "T_DAG 1\n"
         "MX 0\n"
         "CZ rec[-1] 1\n"
         "CX rec[-1] 2\n"
         "T 2\n"
         "MX 1 2\n"
         "DETECTOR rec[-2] rec[-3]\n"},
        // Qubits 2 and 3 are untouched while the first pair's frame is live,
        // so their region is reduced as well and adds no active coordinate.
        {"second factory on fresh qubits",
         "H 0 2\n"
         "CX 0 1 2 3\n"
         "X_ERROR(0.3) 0\n"
         "T 0\n"
         "T_DAG 1\n"
         "MPP X0*X1\n"
         "X_ERROR(0.2) 2\n"
         "T 2\n"
         "T_DAG 3\n"
         "MPP X2*X3\n"
         "MPP Y2*X3\n"
         "M 0 1 2 3\n"},
        // The second factory keeps one T on qubit 4 and folds two T gates on
        // qubit 5 into S, both while the first factory's frame is live.
        {"second factory with a T core and a Clifford remainder",
         "H 0 2 4 5\n"
         "CX 0 1 2 3\n"
         "X_ERROR(0.3) 0\n"
         "T 0\n"
         "T_DAG 1\n"
         "MPP Y0*X1\n"
         "X_ERROR(0.2) 3\n"
         "T 2\n"
         "T_DAG 3\n"
         "T 4\n"
         "T 5\n"
         "X_ERROR(0.25) 5\n"
         "T 5\n"
         "H 5\n"
         "MPP X2*X3*X4\n"
         "M 5\n"
         "MX 4\n"
         "M 0 2\n"},
        // The record is always one, so the feedback X is part of the reference
        // trajectory: it makes Z1 = -Z2 there, and the two T gates cancel.
        {"feedback from a record that is always one",
         "X 0\n"
         "M 0\n"
         "H 1\n"
         "CX 1 2\n"
         "CX rec[-1] 1\n"
         "X_ERROR(0.3) 2\n"
         "T 1 2\n"
         "MPP X1*X2\n"
         "MPP Y1*X2\n"
         "M 1 2\n"},
        {"postselected detector after a signed region",
         "H 0 1 2\n"
         "X_ERROR(0.2) 0\n"
         "DEPOLARIZE1(0.1) 2\n"
         "CCZ 0 1 2\n"
         "H 0 1 2\n"
         "M 0 1 2\n"
         "DETECTOR rec[-1] rec[-2]\n"
         "DETECTOR rec[-3]\n"
         "OBSERVABLE_INCLUDE(0) rec[-1] rec[-3]\n",
         {1, 0}},
        {"expectation probes before during and after a live frame",
         "H 0 2 3\n"
         "CX 0 1\n"
         "T 2\n"
         "EXP_VAL X2 Z3 X3\n"
         "X_ERROR(0.3) 0\n"
         "X_ERROR(0.2) 3\n"
         "T 0\n"
         "T_DAG 1\n"
         "EXP_VAL X0*X1 Y0*X1 Z0 X2 Z3 X3\n"
         "R_Z(0.3) 0\n"
         "EXP_VAL X0*X1 Y0*X1 Z0*Z1\n"
         "M 0 1\n"
         "MX 2 3\n"
         "EXP_VAL Z0*Z1 X2 X3\n"},
        {"expectation probes preserve known stabilizers across release and retirement",
         "H 0 2\n"
         "CX 0 1 2 3\n"
         "X_ERROR(0.3) 0\n"
         "X_ERROR(0.2) 2\n"
         "T 0 2\n"
         "T_DAG 1 3\n"
         "MPP X0*X1\n"
         "EXP_VAL Z0 X0*X1 Y2*X3\n"
         "CX 1 4\n"
         "X_ERROR(0.25) 1\n"
         "T 1\n"
         "T_DAG 4\n"
         "EXP_VAL X0*X4 Z1*Z4\n"
         "MPP X2*X3\n"
         "MPP X0*X4\n"
         "EXP_VAL X2*X3 X0*X4 Z0\n"
         "M 0 1 2 3 4\n"},
    };
}

}  // namespace

TEST_CASE("Signed T regions match the dense oracle", "[runtime_frame][sampling]") {
    for (const SignedRegionCase& test : signed_region_cases()) {
        DYNAMIC_SECTION(test.name) {
            const Circuit circuit = clifft::parse(test.source);
            const sampling::SamplingPlanOptions options{.postselection_mask =
                                                            test.postselection_mask};
            const ExactPlanDistribution expected =
                compute_dense_circuit_distribution(circuit, options);
            for (const bool optimized : {false, true}) {
                CAPTURE(optimized);
                HirModule hir = clifft::trace(circuit);
                if (optimized) {
                    auto passes = default_hir_pass_manager();
                    passes.run(hir);
                }
                for (const bool runtime_frame : {false, true}) {
                    CAPTURE(runtime_frame);
                    sampling::SamplingPlanOptions planned = options;
                    planned.runtime_frame = runtime_frame;
                    require_distributions_equal(expected,
                                                compute_exact_hir_distribution(hir, planned));
                }
            }
        }
    }
}

TEST_CASE("Frame planning replaces signed promotions with conditional Cliffords",
          "[runtime_frame][sampling]") {
    struct Expected {
        std::string source;
        uint32_t static_peak;
        uint32_t frame_peak;
        uint32_t frame_width;
        size_t conditional_cliffords;
    };
    const std::vector<Expected> cases = {
        // The reference rotations cancel, so no coordinate becomes active.
        {"H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nM 0 1\n", 1, 0, 1, 1},
        // One T survives; the Bell pair contributes a frame-only coordinate.
        {"H 0 2\nCX 0 1\nX_ERROR(0.2) 0\nZ_ERROR(0.3) 2\nT 0\nT_DAG 1\nT 2\nM 0 1 2\n", 2, 1, 2, 1},
        // Both sign flips come from one fault, but they rotate about different axes.
        {"H 0 1\nCX 0 2 1 3\nE(0.2) X0 X1\nT 0\nT_DAG 2\nT 1\nT_DAG 3\nM 0 1 2 3\n", 2, 0, 2, 2},
    };
    for (const Expected& test : cases) {
        CAPTURE(test.source);
        const HirModule hir = clifft::trace(clifft::parse(test.source));
        const SamplingPlan fixed = sampling::plan_sampling(hir);
        const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
        REQUIRE(fixed.frame_width == 0);
        REQUIRE(fixed.peak_active_width == test.static_peak);
        REQUIRE(frame.peak_active_width == test.frame_peak);
        REQUIRE(frame.frame_width == test.frame_width);
        REQUIRE(static_cast<size_t>(std::ranges::count_if(frame.actions, [](const auto& planned) {
                    return std::holds_alternative<sampling::ApplyConditionalClifford>(
                        planned.action);
                })) == test.conditional_cliffords);
    }
}

TEST_CASE("Sign flips about one Pauli under one condition compose", "[runtime_frame][sampling]") {
    // On a Bell pair Z0 and Z1 are the same frame Pauli. A cancelling pair of
    // T gates opens the region, and a fault on qubit 0 then flips the sign of
    // every later T gate on that qubit. Each flipped sign leaves a quarter
    // turn, and quarter turns under one condition add: two make a Pauli for
    // the symbolic frame and four make nothing.
    struct Expected {
        const char* rotations;
        size_t conditional_cliffords;
    };
    const Expected cases[] = {
        {"T 0\nT_DAG 1\n", 1},
        {"T 0\nT 0\n", 0},
        {"T 0\nT 0\nT 0\nT_DAG 1\n", 1},
        {"T 0\nT 0\nT 0\nT 0\n", 0},
        {"T 0\nT_DAG 0\n", 0},
        {"T_DAG 0\nT_DAG 0\nT 1\nT 1\n", 0},
        // An X gate adds a constant to every later sign. The half turn two
        // T gates then leave applies on the fault alone.
        {"X 0\nT 0\nT 0\n", 0},
        {"X 0\nT 0\nT 0\nT 0\nT_DAG 1\n", 1},
        // A second fault between the gates gives them different conditions.
        {"T 0\nX_ERROR(0.2) 0\nT 0\n", 2},
        {"T 0\nT 0\nX_ERROR(0.2) 1\nT 0\nT 1\n", 2},
    };
    for (const Expected& test : cases) {
        CAPTURE(test.rotations);
        const Circuit circuit =
            clifft::parse(std::string("H 0\nCX 0 1\nT 0\nT_DAG 1\nX_ERROR(0.3) 0\n") +
                          test.rotations + "MPP Y0*X1\nMPP X0*X1\nM 0 1\n");
        const SamplingPlan frame =
            sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
        REQUIRE(static_cast<size_t>(std::ranges::count_if(frame.actions, [](const auto& planned) {
                    return std::holds_alternative<sampling::ApplyConditionalClifford>(
                        planned.action);
                })) == test.conditional_cliffords);
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(frame));
    }

    // Twenty-two faults before the region give its signs a long entry sign,
    // which conditional Cliffords name with a derived symbol. They act on one
    // qubit of the pair, so the two T gates there compose into a Pauli that
    // the symbolic frame takes under the written-out sign.
    std::string source = "H 0\nCX 0 1\n";
    for (uint32_t i = 0; i < 22; ++i) {
        source += "X_ERROR(0.05) 0\n";
    }
    source += "T 0\nT 0\nT 1\nT 1\nMPP Y0*X1\nMPP X0*X1\nM 0 1\n";
    const HirModule hir = clifft::trace(clifft::parse(source));
    const SamplingPlan fixed = sampling::plan_sampling(hir);
    const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
    REQUIRE(fixed.peak_active_width == 1);
    REQUIRE(frame.peak_active_width == 0);
    REQUIRE(std::ranges::none_of(frame.actions, [](const PlannedAction& planned) {
        return std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
    }));
    Xoshiro256PlusPlus rng(0x2B);
    check_exact_equivalent(fixed, frame, rng, 96);
}

TEST_CASE("Quarter-turn phase rotations join a signed region", "[runtime_frame][sampling]") {
    const std::string before = "H 0 2\nCX 0 1\nX_ERROR(0.2) 0\nZ_ERROR(0.3) 2\n";
    const std::string after = "H 0 1 2\nM 0 1 2\n";
    const auto named = clifft::parse(before + "T 0\nT_DAG 1\nTPP Z1*Z2\n" + after);
    const auto expected = compute_dense_circuit_distribution(named);
    const std::vector<std::string> spellings = {
        "R_Z(0.25) 0\nR_Z(-0.25) 1\nR_ZZ(0.25) 1 2\n",
        "R_Z(2.25) 0\nR_Z(1.75) 1\nR_PAULI(-3.75) Z1*Z2\n",
        "R_Z(0.2500000000009) 0\nR_Z(-0.2499999999991) 1\nR_ZZ(2.2500000000009) 1 2\n",
    };
    for (bool frame : {false, true}) {
        const SamplingPlan t_gates =
            sampling::plan_sampling(clifft::trace(named), {.runtime_frame = frame});
        CHECK((t_gates.frame_width != 0) == frame);
        for (const std::string& rotations : spellings) {
            CAPTURE(frame, rotations);
            const auto hir = clifft::trace(clifft::parse(before + rotations + after));
            REQUIRE(hir.num_t_gates() == 3);
            const auto plan = sampling::plan_sampling(hir, {.runtime_frame = frame});
            REQUIRE(plan.inspect() == t_gates.inspect());
            require_distributions_equal(expected, compute_exact_plan_distribution(plan));
        }
    }
}

TEST_CASE("Frame planning reduces a later region on fresh coordinates",
          "[runtime_frame][sampling]") {
    const auto count = [](const SamplingPlan& plan, auto matches) {
        return std::ranges::count_if(plan.actions, matches);
    };
    const auto is_conditional = [](const PlannedAction& planned) {
        return std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
    };
    const auto is_frame_rotation = [](const PlannedAction& planned) {
        return std::holds_alternative<sampling::RotateFramePauli>(planned.action);
    };
    const std::string first = "H 0 2\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nMPP X0*X1\n";

    // Qubits 2 and 3 are outside the live frame: the pair cancels again.
    const SamplingPlan fresh = sampling::plan_sampling(
        clifft::trace(clifft::parse(first + "CX 2 3\nX_ERROR(0.2) 2\nT 2\nT_DAG 3\nM 0 1 2 3\n")),
        {.runtime_frame = true});
    REQUIRE(fresh.peak_active_width == 0);
    REQUIRE(count(fresh, is_conditional) == 2);
    REQUIRE(count(fresh, is_frame_rotation) == 0);

    // A second pair that no measurement resolves keeps the frame live. The
    // check of the first pair fixes its frame coordinate, which the plan
    // releases where the next region starts.
    const std::string two_pairs =
        "H 0 2 4\nCX 0 1\nCX 4 5\nX_ERROR(0.3) 0 4\n"
        "T 0 4\nT_DAG 1 5\nMPP X0*X1\n";
    const auto is_release = [](const PlannedAction& planned) {
        return std::holds_alternative<sampling::ReleaseFrameCoordinate>(planned.action);
    };
    struct Later {
        const char* entangle;
        std::ptrdiff_t conditionals;
        std::ptrdiff_t frame_rotations;
        uint32_t peak;
    };
    // Entangled with qubit 1 of the checked pair, the later pair is on
    // released coordinates and cancels as a fresh one does. Entangled with
    // qubit 5 of the other pair, it touches the live coordinate and keeps its
    // signed rotations.
    for (const Later& later : {Later{"CX 1 2\n", 3, 0, 0}, Later{"CX 5 2\n", 2, 2, 2}}) {
        CAPTURE(later.entangle);
        const Circuit circuit = clifft::parse(
            two_pairs + later.entangle + "CX 2 3\nX_ERROR(0.2) 2\nT 2\nT_DAG 3\nM 0 1 2 3 4 5\n");
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
        REQUIRE(count(plan, is_release) == 1);
        REQUIRE(count(plan, is_conditional) == later.conditionals);
        REQUIRE(count(plan, is_frame_rotation) == later.frame_rotations);
        REQUIRE(plan.peak_active_width == later.peak);
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(plan));
    }
}

TEST_CASE("Frame planning retires a frame once measurements fix its state",
          "[runtime_frame][sampling]") {
    const auto count = [](const SamplingPlan& plan, auto matches) {
        return std::ranges::count_if(plan.actions, matches);
    };
    const auto holds = [&]<typename Action>(const SamplingPlan& plan) {
        return count(plan, [](const PlannedAction& planned) {
            return std::holds_alternative<Action>(planned.action);
        });
    };
    // The check of the first pair fixes the only frame coordinate, so the
    // frame ends before the second pair, which reuses qubit 1 and is reduced
    // from the reference state again.
    const std::string pair = "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nMPP X0*X1\n";
    const SamplingPlan reused = sampling::plan_sampling(
        clifft::trace(clifft::parse(pair + "H 2\nCX 1 2\nCX 2 3\nX_ERROR(0.2) 2\nT 2\nT_DAG 3\n"
                                           "M 0 1 2 3\n")),
        {.runtime_frame = true});
    REQUIRE(reused.peak_active_width == 0);
    REQUIRE(holds.operator()<sampling::ApplyConditionalClifford>(reused) == 2);
    REQUIRE(holds.operator()<sampling::RotateFramePauli>(reused) == 0);
    const auto index_of = [&](auto matches, int occurrence) {
        auto it = reused.actions.begin();
        for (int found = 0;; ++it) {
            it = std::find_if(it, reused.actions.end(), matches);
            REQUIRE(it != reused.actions.end());
            if (++found == occurrence) {
                return it - reused.actions.begin();
            }
        }
    };
    const auto first_retirement = index_of(
        [](const PlannedAction& planned) {
            return std::holds_alternative<sampling::RetireFrame>(planned.action);
        },
        1);
    const auto second_clifford = index_of(
        [](const PlannedAction& planned) {
            return std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
        },
        2);
    REQUIRE(first_retirement < second_clifford);

    // Three rounds on the same two qubits, each ending in a reset: the frame
    // is retired before every later round.
    std::string rounds;
    for (int round = 0; round < 3; ++round) {
        rounds += "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nCX 0 1\nH 0\nMR 0 1\n";
    }
    const SamplingPlan repeated =
        sampling::plan_sampling(clifft::trace(clifft::parse(rounds)), {.runtime_frame = true});
    REQUIRE(repeated.peak_active_width == 0);
    REQUIRE(repeated.frame_width == 1);
    REQUIRE(holds.operator()<sampling::RetireFrame>(repeated) >= 2);
    REQUIRE(holds.operator()<sampling::ApplyConditionalClifford>(repeated) == 3);
    // A round's correction reads its own fault and nothing an earlier round
    // left in the Pauli frame.
    for (const PlannedAction& planned : repeated.actions) {
        if (const auto* turn = std::get_if<sampling::ApplyConditionalClifford>(&planned.action)) {
            REQUIRE(turn->condition.terms().size() == 1);
        }
    }
    REQUIRE(holds.operator()<sampling::RotateFramePauli>(repeated) == 0);
    // The ordinary plan needs an active qubit in each round.
    REQUIRE(sampling::plan_sampling(clifft::trace(clifft::parse(rounds))).peak_active_width == 1);

    // A measurement that reaches an idle qubit outside the frame anticommutes
    // with the first pair's check. The static frame absorbs it without
    // changing the frame's state, so that check stays known, the second one
    // completes the frame, and the later T gates on the first pair are reduced.
    const Circuit through_idle = clifft::parse(
        "H 0 2\nCX 0 1\nCX 2 3\nX_ERROR(0.3) 0\nX_ERROR(0.2) 2\nT 0 2\n"
        "T_DAG 1 3\nMPP X0*X1\nMPP Z0*X4\nMPP X2*X3\n"
        "T 0\nT_DAG 1\nM 0 1 2 3 4\n");
    const SamplingPlan carried =
        sampling::plan_sampling(clifft::trace(through_idle), {.runtime_frame = true});
    REQUIRE(holds.operator()<sampling::RetireFrame>(carried) >= 1);
    REQUIRE(holds.operator()<sampling::RotateFramePauli>(carried) == 0);
    require_distributions_equal(compute_dense_circuit_distribution(through_idle),
                                compute_exact_plan_distribution(carried));

    // Static work after a retirement counts toward the coefficient storage an
    // executor allocates: the frame leaves none, and three plain T gates then
    // need three active qubits.
    const Circuit widening = clifft::parse(pair + "MR 0 1\nH 0 1 2\nT 0 1 2\nH 0 1 2\nM 0 1 2\n");
    const SamplingPlan wider =
        sampling::plan_sampling(clifft::trace(widening), {.runtime_frame = true});
    REQUIRE(holds.operator()<sampling::RetireFrame>(wider) >= 1);
    REQUIRE(wider.peak_active_width == 3);
    REQUIRE(sampling::ExecutablePlan(wider).initial_capacity_width() == 3);
    require_distributions_equal(compute_dense_circuit_distribution(widening),
                                compute_exact_plan_distribution(wider));
}

TEST_CASE("A live frame reduces the fresh rotations of a region", "[runtime_frame][sampling]") {
    // The first pair starts a frame. After a basis change, T gates on its two
    // qubits share a commuting region with a second signed pair. One of the
    // two acts on the frame's coordinate and keeps its sign. The rest of the
    // region is on coordinates that are still |0> and is reduced as before:
    // the second pair cancels into one conditional Clifford.
    const Circuit circuit = clifft::parse(
        "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nH 0 1\n"
        "H 2\nCX 2 3\nX_ERROR(0.2) 2\nT 0 1 2\nT_DAG 3\n"
        "MPP X2*X3\nH 0 1\nM 0 1 2 3\n");
    const SamplingPlan frame =
        sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
    const auto count = [&]<typename Action>() {
        return std::ranges::count_if(frame.actions, [](const PlannedAction& planned) {
            return std::holds_alternative<Action>(planned.action);
        });
    };
    REQUIRE(count.operator()<sampling::ApplyConditionalClifford>() == 2);
    REQUIRE(count.operator()<sampling::RotateFramePauli>() == 2);
    REQUIRE(frame.peak_active_width == 2);
    require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                compute_exact_plan_distribution(frame));
}

TEST_CASE("Long entry signs are defined once and shared", "[runtime_frame][sampling]") {
    // Twenty-two faults flip the stabilizer of each Bell pair before the
    // region. Every pair gets one derived symbol for that history instead of
    // repeating it in every condition, and the two product rotations reuse
    // both.
    std::string source = "H 0 2\nCX 0 1\nCX 2 3\n";
    for (const char* qubit : {"0", "2"}) {
        for (uint32_t i = 0; i < 22; ++i) {
            source += std::string("X_ERROR(0.05) ") + qubit + "\n";
        }
    }
    source +=
        "T 0 2\nT_DAG 1 3\nX_ERROR(0.2) 2\nTPP Z0*Z2\nTPP_DAG Z1*Z3\n"
        "MPP X0*X1\nMPP X2*X3\nM 0 1 2 3\n";
    const HirModule hir = clifft::trace(clifft::parse(source));
    const SamplingPlan fixed = sampling::plan_sampling(hir);
    const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
    REQUIRE(frame.peak_active_width < fixed.peak_active_width);

    size_t definitions = 0;
    size_t conditionals = 0;
    for (const PlannedAction& planned : frame.actions) {
        definitions += std::holds_alternative<sampling::DefineSymbol>(planned.action);
        if (const auto* clifford =
                std::get_if<sampling::ApplyConditionalClifford>(&planned.action)) {
            ++conditionals;
            REQUIRE(clifford->condition.terms().size() <= 4);
        }
    }
    REQUIRE(definitions == 2);
    REQUIRE(conditionals == 4);

    Xoshiro256PlusPlus rng(0x1D);
    check_exact_equivalent(fixed, frame, rng, 96);
    // Count-only compaction must keep the shared definitions usable.
    const sampling::ExecutablePlan executable(frame);
    const sampling::ExecutablePlan compact = executable.compact_outputs({}, false, true);
    REQUIRE(compact.inspect().find("DEFINE_SYMBOL") != std::string::npos);
}

TEST_CASE("Frame planning reduces a region without sign flips and adds no frame",
          "[runtime_frame][sampling]") {
    // Nothing flips a sign here, so the cancelling pair needs neither an
    // active coordinate nor conditional Cliffords.
    const Circuit circuit = clifft::parse("H 0\nCX 0 1\nT 0\nT_DAG 1\nMPP X0*X1\nM 0 1\n");
    const HirModule hir = clifft::trace(circuit);
    const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
    REQUIRE(sampling::plan_sampling(hir).peak_active_width == 1);
    REQUIRE(frame.peak_active_width == 0);
    REQUIRE(frame.frame_width == 0);
    require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                compute_exact_plan_distribution(frame));
}

TEST_CASE("Frame planning keeps the final state when a region reduces to a Clifford",
          "[runtime_frame][sampling]") {
    // Without noise no sign varies, so a region is replaced by its reduced T
    // core and a Clifford correction on the static coordinates. The final
    // tableau has to follow that correction.
    struct Case {
        const char* text;
        uint32_t ordinary_width;
        uint32_t frame_width;
    };
    for (const Case& c : {Case{"H 0\nT 0\nT 0\n", 1, 0}, Case{"H 0\nT 0\nT 0\nH 0\n", 1, 0},
                          Case{"H 0\nCX 0 1\nT 0\nT 1\nH 1\n", 1, 0},
                          Case{"H 0 1\nCX 0 1\nT 0\nT 1\nT 0\nH 0\n", 2, 1},
                          Case{"H 0 1 2\nT 0\nT 1\nT 0\nT 1\nT 2\nCZ 0 2\nH 1\n", 3, 1}}) {
        CAPTURE(c.text);
        const HirModule hir = clifft::trace(clifft::parse(c.text));
        const SamplingPlan ordinary = sampling::plan_sampling(hir);
        const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
        REQUIRE(ordinary.peak_active_width == c.ordinary_width);
        REQUIRE(frame.peak_active_width == c.frame_width);
        REQUIRE(frame.frame_width == 0);
        const auto expected = sampling::get_statevector(sampling::ExecutablePlan(ordinary));
        const auto actual = sampling::get_statevector(sampling::ExecutablePlan(frame));
        REQUIRE(expected.size() == actual.size());
        std::complex<double> overlap = 0.0;
        for (size_t i = 0; i < expected.size(); ++i) {
            overlap += std::conj(expected[i]) * actual[i];
        }
        // Statevectors are defined up to a global phase.
        REQUIRE_THAT(std::abs(overlap), Catch::Matchers::WithinAbs(1.0, 1e-12));
    }
}

TEST_CASE("Frame planning keeps the static plan when it cannot help", "[runtime_frame][sampling]") {
    const std::vector<std::string> sources = {
        // The reference CCZ already needs every coordinate.
        "H 0 1 2\nX_ERROR(0.1) 0\nCCZ 0 1 2\nH 0 1 2\nM 0 1 2\n",
        "H 0 1 2\nX_ERROR(0.1) 0\nCCZ 0 1 2\nEXP_VAL X0\nH 0 1 2\nM 0 1 2\n",
    };
    Xoshiro256PlusPlus rng(0x2F);
    for (const std::string& source : sources) {
        CAPTURE(source);
        const HirModule hir = clifft::trace(clifft::parse(source));
        const SamplingPlan fixed = sampling::plan_sampling(hir);
        const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
        REQUIRE(frame.frame_width == 0);
        REQUIRE(frame.peak_active_width == fixed.peak_active_width);
        // The actions match. Their signs may be shorter: the X error on |+>
        // does nothing, and the frame planner leaves it out.
        REQUIRE(frame.actions.size() == fixed.actions.size());
        for (size_t i = 0; i < frame.actions.size(); ++i) {
            REQUIRE(frame.actions[i].action.index() == fixed.actions[i].action.index());
        }
        check_exact_equivalent(fixed, frame, rng, 64);
    }
}

// A stabilizer-state preparation, then layers of commuting diagonal T
// rotations with faults between them, separated by basis changes. The result
// ends with a measurement of every qubit when measure_all is set.
std::string random_signed_region_source(Xoshiro256PlusPlus& rng, uint32_t num_qubits,
                                        bool measure_all = true) {
    const auto below = [&](uint32_t bound) { return static_cast<uint32_t>(rng() % bound); };
    const auto qubit = [&] { return std::to_string(below(num_qubits)); };
    const auto pair = [&] {
        const uint32_t a = below(num_qubits);
        const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
        return std::to_string(a) + " " + std::to_string(b);
    };
    std::string source;
    uint32_t faults = 0;
    const auto fault = [&] {
        if (faults == 5 || below(2) == 0) {
            return;
        }
        ++faults;
        source += std::string(below(2) == 0 ? "X_ERROR" : "Z_ERROR") + "(0.2) " + qubit() + "\n";
    };
    const auto cliffords = [&](uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            switch (below(3)) {
                case 0:
                    source += "H " + qubit() + "\n";
                    break;
                case 1:
                    source += "S " + qubit() + "\n";
                    break;
                default:
                    source += "CX " + pair() + "\n";
                    break;
            }
        }
    };
    for (uint32_t q = 0; q < num_qubits; ++q) {
        if (below(2) == 0) {
            source += "H " + std::to_string(q) + "\n";
        }
    }
    cliffords(2 * num_qubits);
    const uint32_t layers = 1 + below(2);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const uint32_t rotations = 2 + below(2 * num_qubits);
        for (uint32_t i = 0; i < rotations; ++i) {
            fault();
            switch (below(4)) {
                case 0:
                    source += "T " + qubit() + "\n";
                    break;
                case 1:
                    source += "T_DAG " + qubit() + "\n";
                    break;
                case 2: {
                    const uint32_t a = below(num_qubits);
                    const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
                    source += std::string(below(2) == 0 ? "TPP" : "TPP_DAG") + " Z" +
                              std::to_string(a) + "*Z" + std::to_string(b) + "\n";
                    break;
                }
                default:
                    source += "CCZ " + std::to_string(below(num_qubits)) + " " +
                              std::to_string((below(num_qubits))) + " " + qubit() + "\n";
                    break;
            }
        }
        if (below(3) == 0) {
            source += "MPP Z" + std::to_string(below(num_qubits)) + "\n";
        }
        cliffords(1 + below(num_qubits));
    }
    for (uint32_t q = 0; measure_all && q < num_qubits; ++q) {
        source += std::string(below(2) == 0 ? "M " : "MX ") + std::to_string(q) + "\n";
    }
    return source;
}

// The generator can repeat a CCZ target, which the parser rejects.
Circuit parse_random_signed_region(Xoshiro256PlusPlus& rng, uint32_t num_qubits, bool measure_all,
                                   const std::function<std::string()>& suffix,
                                   std::string& source) {
    while (true) {
        source = random_signed_region_source(rng, num_qubits, measure_all) + suffix();
        try {
            return clifft::parse(source);
        } catch (const ParseError&) {}
    }
}

// Rounds of a signed T layer and measurements on the same qubits. A round
// measures a random choice of single qubits, some with a reset, and Pauli
// products, some of them through one further idle qubit, so its frame ends
// with all, some, or none of its state fixed.
std::string random_measured_rounds_source(Xoshiro256PlusPlus& rng, uint32_t num_qubits) {
    const auto below = [&](uint32_t bound) { return static_cast<uint32_t>(rng() % bound); };
    const auto qubit = [&] { return std::to_string(below(num_qubits)); };
    const auto pair = [&](const char* separator) {
        const uint32_t a = below(num_qubits);
        const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
        return std::pair{std::to_string(a) + separator, std::to_string(b)};
    };
    // The dense oracle branches on every record.
    constexpr uint32_t kMaxRecords = 9;
    std::string source;
    uint32_t faults = 0;
    uint32_t records = 0;
    const auto cliffords = [&](uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            switch (below(3)) {
                case 0:
                    source += "H " + qubit() + "\n";
                    break;
                case 1:
                    source += "S " + qubit() + "\n";
                    break;
                default: {
                    const auto [a, b] = pair(" ");
                    source += "CX " + a + b + "\n";
                    break;
                }
            }
        }
    };
    const uint32_t rounds = 2 + below(2);
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t q = 0; q < num_qubits; ++q) {
            if (below(2) == 0) {
                source += "H " + std::to_string(q) + "\n";
            }
        }
        cliffords(num_qubits);
        const uint32_t rotations = 2 + below(num_qubits + 1);
        for (uint32_t i = 0; i < rotations; ++i) {
            // Faults follow a round's first rotation, where fewer of them
            // act on a stabilizer of the state and change nothing. Two a
            // round leave some for every round.
            if (i > 0 && faults < 2 * (round + 1)) {
                ++faults;
                source +=
                    std::string(below(2) == 0 ? "X_ERROR" : "Z_ERROR") + "(0.2) " + qubit() + "\n";
            }
            switch (below(3)) {
                case 0:
                    source += "T " + qubit() + "\n";
                    break;
                case 1:
                    source += "T_DAG " + qubit() + "\n";
                    break;
                default: {
                    const auto [a, b] = pair("*Z");
                    source += std::string(below(2) == 0 ? "TPP" : "TPP_DAG") + " Z" + a + b + "\n";
                    break;
                }
            }
        }
        cliffords(below(num_qubits));
        // Half the rounds end by measuring and resetting every qubit.
        if (below(2) == 0) {
            for (uint32_t q = 0; q < num_qubits && records < kMaxRecords; ++q, ++records) {
                source += "MR " + std::to_string(q) + "\n";
            }
            continue;
        }
        const uint32_t measurements = 1 + below(num_qubits + 1);
        for (uint32_t i = 0; i < measurements && records < kMaxRecords; ++i, ++records) {
            constexpr char kPaulis[] = {'X', 'Y', 'Z'};
            switch (below(6)) {
                case 0:
                    source += "M " + qubit() + "\n";
                    break;
                case 1:
                    source += "MX " + qubit() + "\n";
                    break;
                case 2:
                case 3:
                    source += "MR " + qubit() + "\n";
                    break;
                case 4: {
                    const uint32_t a = below(num_qubits);
                    const uint32_t b = (a + 1 + below(num_qubits - 1)) % num_qubits;
                    source += std::string("MPP ") + kPaulis[below(3)] + std::to_string(a) + "*" +
                              kPaulis[below(3)] + std::to_string(b) + "\n";
                    break;
                }
                default:
                    // Through the idle qubit, which no rotation touches.
                    source += std::string("MPP ") + kPaulis[below(3)] + qubit() + "*" +
                              kPaulis[below(2)] + std::to_string(num_qubits) + "\n";
                    break;
            }
        }
    }
    return source;
}

TEST_CASE("Random measured rounds match the dense oracle on a runtime frame",
          "[runtime_frame][sampling]") {
    Xoshiro256PlusPlus rng(0x706A);
    uint32_t retired = 0;
    uint32_t restarted = 0;
    uint32_t continued = 0;
    for (uint32_t trial = 0; trial < 300; ++trial) {
        const std::string source = random_measured_rounds_source(rng, 2 + trial % 3);
        CAPTURE(trial, source);
        const Circuit circuit = clifft::parse(source);
        const SamplingPlan frame =
            sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
        // A plan restarts when a conditional Clifford follows a retirement, and
        // continues when a frame rotation shows a later region met a live frame.
        bool seen_retirement = false;
        bool restarts = false;
        bool continues = false;
        for (const PlannedAction& planned : frame.actions) {
            seen_retirement |= std::holds_alternative<sampling::RetireFrame>(planned.action);
            restarts |= seen_retirement &&
                        std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
            continues |= std::holds_alternative<sampling::RotateFramePauli>(planned.action);
        }
        retired += seen_retirement;
        restarted += restarts;
        continued += continues;
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(frame));
    }
    // The generator must reach each outcome often enough to test it.
    CAPTURE(retired, restarted, continued);
    REQUIRE(retired >= 30);
    REQUIRE(restarted >= 10);
    REQUIRE(continued >= 10);
}

// Rounds of signed T gates on a data qubit, which is measured only at the end,
// and on factory qubits, some of which every round measures and resets. A
// frame then keeps part of its state while the rest is fixed. Most rounds
// leave the data qubit unentangled with the factory, so that their T gates
// meet released coordinates.
std::string random_partial_rounds_source(Xoshiro256PlusPlus& rng, uint32_t num_qubits) {
    const auto below = [&](uint32_t bound) { return static_cast<uint32_t>(rng() % bound); };
    const uint32_t factory_qubits = num_qubits - 1;
    const auto factory = [&] { return std::to_string(1 + below(factory_qubits)); };
    // The dense oracle branches on every record.
    constexpr uint32_t kMaxRecords = 9;
    std::string source = "H 0\n";
    uint32_t faults = 0;
    uint32_t records = 0;
    const uint32_t rounds = 2 + below(2);
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t q = 1; q < num_qubits; ++q) {
            if (below(3) != 0) {
                source += "H " + std::to_string(q) + "\n";
            }
        }
        for (uint32_t i = 0; i + 1 < factory_qubits; ++i) {
            const uint32_t a = 1 + below(factory_qubits);
            const uint32_t b = 1 + (a + below(factory_qubits - 1)) % factory_qubits;
            source += "CX " + std::to_string(a) + " " + std::to_string(b) + "\n";
        }
        if (below(3) == 0) {
            source += "CX 0 " + factory() + "\n";
        }
        const uint32_t rotations = 2 + below(num_qubits);
        for (uint32_t i = 0; i < rotations; ++i) {
            const std::string target = below(4) == 0 ? "0" : factory();
            const auto fault = [&] {
                if (faults < 2 * (round + 1)) {
                    ++faults;
                    source += std::string(below(2) == 0 ? "X_ERROR" : "Z_ERROR") + "(0.2) " +
                              target + "\n";
                }
            };
            if (below(3) != 0) {
                // Two T gates with a fault between them: the pair is a
                // Clifford unless the fault flips one sign, which a frame
                // applies as a conditional Clifford.
                source += "T " + target + "\n";
                fault();
                source += "T " + target + "\n";
            } else {
                fault();
                source += std::string(below(2) == 0 ? "T " : "T_DAG ") + target + "\n";
            }
        }
        if (round + 1 == rounds) {
            for (uint32_t q = 0; q < num_qubits && records < kMaxRecords; ++q, ++records) {
                source += std::string(below(2) == 0 ? "M " : "MX ") + std::to_string(q) + "\n";
            }
            break;
        }
        // A check of two factory qubits leaves a stabilizer on more than one
        // frame coordinate.
        if (below(2) == 0 && records < kMaxRecords) {
            const uint32_t a = 1 + below(factory_qubits);
            const uint32_t b = 1 + (a + below(factory_qubits - 1)) % factory_qubits;
            source += std::string("MPP ") + (below(2) == 0 ? "X" : "Z") + std::to_string(a) + "*" +
                      (below(2) == 0 ? "X" : "Z") + std::to_string(b) + "\n";
            ++records;
        }
        const uint32_t forced = 1 + below(factory_qubits);
        for (uint32_t q = 1; q < num_qubits && records < kMaxRecords; ++q) {
            if (q == forced || below(3) != 0) {
                source += std::string(below(3) == 0 ? "MRX " : "MR ") + std::to_string(q) + "\n";
                ++records;
            }
        }
    }
    return source;
}

TEST_CASE("Random rounds that fix part of a frame match the dense oracle",
          "[runtime_frame][sampling]") {
    Xoshiro256PlusPlus rng(0x706B);
    uint32_t released = 0;
    uint32_t reduced_after = 0;
    uint32_t continued = 0;
    for (uint32_t trial = 0; trial < 200; ++trial) {
        const std::string source = random_partial_rounds_source(rng, 3 + trial % 3);
        CAPTURE(trial, source);
        const Circuit circuit = clifft::parse(source);
        const SamplingPlan frame =
            sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
        // A plan reduces a region on released coordinates when a conditional
        // Clifford follows a release, and the frame continues through one when
        // a frame rotation does.
        bool seen_release = false;
        bool reduces = false;
        bool continues = false;
        for (const PlannedAction& planned : frame.actions) {
            seen_release |=
                std::holds_alternative<sampling::ReleaseFrameCoordinate>(planned.action);
            reduces |= seen_release &&
                       std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
            continues |=
                seen_release && std::holds_alternative<sampling::RotateFramePauli>(planned.action);
        }
        released += seen_release;
        reduced_after += reduces;
        continued += continues;
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(frame));
    }
    // The generator must reach each outcome often enough to test it.
    CAPTURE(released, reduced_after, continued);
    REQUIRE(released >= 30);
    REQUIRE(reduced_after >= 8);
    REQUIRE(continued >= 30);
}

TEST_CASE("Random signed regions match the dense oracle on a runtime frame",
          "[runtime_frame][sampling]") {
    Xoshiro256PlusPlus rng(0x704F);
    uint32_t frame_plans = 0;
    uint32_t narrower_plans = 0;
    for (uint32_t trial = 0; trial < 400; ++trial) {
        std::string source;
        const Circuit circuit = parse_random_signed_region(
            rng, 2 + trial % 4, true, [] { return std::string(); }, source);
        CAPTURE(trial, source);
        const HirModule hir = clifft::trace(circuit);
        const SamplingPlan fixed = sampling::plan_sampling(hir);
        const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
        frame_plans += frame.frame_width != 0;
        narrower_plans += frame.peak_active_width < fixed.peak_active_width;
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(frame));
    }
    // The generator must reach the lowering often enough to test it.
    REQUIRE(frame_plans >= 60);
    REQUIRE(narrower_plans >= 30);
}

TEST_CASE("Operations after a signed region agree between static and frame plans",
          "[runtime_frame][sampling]") {
    // The suffix mixes rotations, resets, readout noise, and feedback, so
    // these run while a frame is live on wider registers than the dense
    // oracle supports.
    Xoshiro256PlusPlus rng(0x704A);
    uint32_t frame_plans = 0;
    for (uint32_t trial = 0; trial < 250; ++trial) {
        const uint32_t num_qubits = 3 + trial % 6;
        std::string source;
        const Circuit circuit = parse_random_signed_region(
            rng, num_qubits, false,
            [&] { return generate_noisy_source(rng, num_qubits, 8 + trial % 12); }, source);
        CAPTURE(trial, source);
        const HirModule hir = clifft::trace(circuit);
        // Exhaustive replay enumerates every record and readout flip.
        if (hir.num_measurements > 10 ||
            hir.num_measurements + hir.num_hidden_measurements + hir.readout_noise.size() > 13) {
            continue;
        }
        const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
        frame_plans += frame.frame_width != 0;
        check_exact_equivalent(sampling::plan_sampling(hir), frame, rng);
    }
    REQUIRE(frame_plans >= 40);
}

TEST_CASE("Frame plan teleports T with a record-conditioned S", "[runtime_frame][sampling]") {
    for (const double theta : {0.5, 0.3}) {
        CAPTURE(theta);
        const FrameProgram corrected = t_teleportation(theta, true);
        check_frame_program(corrected);
        const ExactPlanDistribution law =
            compute_exact_plan_distribution(build_frame_plan(corrected));
        // The magic-state outcome is unbiased and the data qubit always returns to |0>.
        REQUIRE(law.kept_outcomes.size() == 2);
        for (uint64_t outcome : {0, 1}) {
            REQUIRE(law.kept_outcomes[outcome].outcome.visible_records == outcome);
            REQUIRE_THAT(law.kept_outcomes[outcome].probability,
                         Catch::Matchers::WithinAbs(0.5, 1e-12));
        }

        // Without the correction the outcome-one branch keeps a leftover S_DAG.
        const FrameProgram uncorrected = t_teleportation(theta, false);
        check_frame_program(uncorrected);
        REQUIRE(
            compute_exact_plan_distribution(build_frame_plan(uncorrected)).kept_outcomes.size() ==
            3);
    }
}

TEST_CASE("Conditional Clifford equals a sign flip on a T rotation", "[runtime_frame][sampling]") {
    // exp(-i pi/8 (-1)^t P) = exp(+i pi/4 t P) exp(-i pi/8 P) for a noise bit t.
    const uint64_t x = 0b011;
    const uint64_t z = 0b110;
    FrameProgram prefix;
    prefix.num_qubits = 3;
    prefix.noise_probabilities = {0.3};
    prefix.steps = {rotate(0b001, 0b001, 0.5), rotate(0b010, 0b010, 0.2),
                    rotate(0b100, 0b001, 0.5)};
    const std::vector<FrameStep> suffix = {rotate(0b111, 0, 0.4), measure(0b001, 0),
                                           measure(0b010, 0b100), measure(0, 0b010)};

    FrameProgram flipped = prefix;
    flipped.steps.push_back(rotate(x, z, 0.25, {}, {0}));
    FrameProgram split = prefix;
    split.steps.push_back(rotate(x, z, 0.25));
    split.steps.push_back(rotate(x, z, 1.5, {}, {0}));
    for (FrameProgram* program : {&flipped, &split}) {
        program->steps.insert(program->steps.end(), suffix.begin(), suffix.end());
        check_frame_program(*program);
    }
    require_distributions_equal(compute_exact_plan_distribution(build_frame_plan(flipped)),
                                compute_exact_plan_distribution(build_frame_plan(split)));
}

TEST_CASE("Leading commuting conditional Cliffords skip the frame map",
          "[runtime_frame][sampling]") {
    // X0*X1 and Z0*Z1 commute, so the frame still fixes both. Z0 anticommutes
    // with X0*X1, which ends the run for it and for everything after it.
    FrameProgram program;
    program.num_qubits = 3;
    program.noise_probabilities = {0.3, 0.4};
    program.steps = {rotate(0b011, 0, 0.5, {}, {0}),
                     rotate(0, 0b011, 1.5, {}, {1}),
                     rotate(0b100, 0b100, 1.0, {}, {0, 1}),
                     rotate(0, 0b001, 0.5, {}, {0}),
                     rotate(0b011, 0, 1.5, {}, {1}),
                     measure(0b001, 0b010),
                     rotate(0b100, 0, 0.5, {}, {0}),
                     measure(0b010, 0b001),
                     measure(0b100, 0)};
    check_frame_program(program);

    const sampling::ExecutablePlan executable(build_frame_plan(program));
    const auto uses_support = [&](size_t action) {
        return executable.inspect_action(action).find("kernel=support") != std::string::npos;
    };
    REQUIRE(uses_support(0));
    REQUIRE(uses_support(1));
    REQUIRE(uses_support(2));
    // Only the first Pauli comes before any Z factor.
    const auto adds_x_words_only = [&](size_t action) {
        return executable.inspect_action(action).find("kernel=support_x") != std::string::npos;
    };
    REQUIRE(adds_x_words_only(0));
    REQUIRE_FALSE(adds_x_words_only(1));
    REQUIRE_FALSE(adds_x_words_only(2));
    REQUIRE_FALSE(uses_support(3));
    REQUIRE_FALSE(uses_support(4));
    REQUIRE_FALSE(uses_support(6));

    // Two products of X lead, so both only add X words. Y0*Y1 commutes with
    // them and leaves images of Z that are no longer Z times X factors, so
    // the same two products after it take the general support kernel.
    FrameProgram latched;
    latched.num_qubits = 3;
    latched.noise_probabilities = {0.3, 0.4, 0.2};
    latched.steps = {rotate(0b011, 0, 0.5, {}, {0}),
                     rotate(0b100, 0, 1.5, {}, {1}),
                     rotate(0b011, 0b011, 0.5, {}, {2}),
                     rotate(0b011, 0, 1.5, {}, {1}),
                     rotate(0b100, 0, 0.5, {}, {0, 2}),
                     measure(0b001, 0b010),
                     measure(0b010, 0b001),
                     measure(0b100, 0)};
    check_frame_program(latched);
    const sampling::ExecutablePlan latched_plan(build_frame_plan(latched));
    const auto kernel = [&](size_t action) {
        const std::string text = latched_plan.inspect_action(action);
        const size_t at = text.find("kernel=");
        REQUIRE(at != std::string::npos);
        return text.substr(at + 7, text.find(' ', at) - at - 7);
    };
    REQUIRE(kernel(0) == "support_x");
    REQUIRE(kernel(1) == "support_x");
    REQUIRE(kernel(2) == "support");
    REQUIRE(kernel(3) == "support");
    REQUIRE(kernel(4) == "support");
}

TEST_CASE("Rotations about X products from the identity only add X words",
          "[runtime_frame][sampling]") {
    // A frame over 70 coordinates, so rows span two words. Random products of
    // X commute, and from the identity each one's image is itself.
    constexpr uint32_t kCoordinates = 70;
    Xoshiro256PlusPlus rng(0x5EED);
    for (uint32_t trial = 0; trial < 20; ++trial) {
        CAPTURE(trial);
        sampling::OnlineFrame general(kCoordinates);
        sampling::OnlineFrame x_only(kCoordinates);
        for (uint32_t step = 0; step < 40; ++step) {
            PauliString pauli(kCoordinates);
            const uint32_t factors = 1 + static_cast<uint32_t>(rng() % 6);
            for (uint32_t i = 0; i < factors; ++i) {
                pauli.set_pauli(static_cast<uint32_t>(rng() % kCoordinates), true, false);
            }
            constexpr CliffordRotation kRotations[] = {
                CliffordRotation::SQRT, CliffordRotation::PAULI, CliffordRotation::SQRT_DAG};
            const CliffordRotation rotation = kRotations[rng() % 3];
            general.rotate_clifford(pauli.view(), rotation);
            x_only.rotate_fixed_x_clifford(pauli.x(), rotation);
        }
        for (uint32_t row = 0; row < 2 * kCoordinates; ++row) {
            CAPTURE(row);
            REQUIRE(PauliString(x_only.row(row)) == PauliString(general.row(row)));
        }
    }
}

TEST_CASE("Random frame programs match dense evolution", "[runtime_frame][sampling]") {
    Xoshiro256PlusPlus rng(20261113);
    for (uint32_t trial = 0; trial < 300; ++trial) {
        CAPTURE(trial);
        check_frame_program(random_frame_program(rng));
    }
}

TEST_CASE("Growing coefficient storage does not change a seeded frame shot",
          "[runtime_frame][sampling]") {
    FrameProgram program;
    program.num_qubits = 3;
    program.steps = {
        rotate(0b001, 0, 0.137),     rotate(0b010, 0, 0.3),  rotate(0b110, 0b001, 0.25),
        measure(0b011, 0b100),       rotate(0b100, 0, 0.21), measure(0b100, 0b100),
        rotate(0b001, 0b010, 0.137), measure(0, 0b001),      measure(0b010, 0)};
    const SamplingPlan lazy = build_frame_plan(program);
    const sampling::ExecutablePlan lazy_executable(lazy);
    const sampling::ExecutablePlan eager_executable(with_storage_from_the_start(lazy, 3));
    REQUIRE(lazy_executable.initial_capacity_width() == 0);
    REQUIRE(eager_executable.initial_capacity_width() == 3);
    sampling::Executor lazy_executor(lazy_executable, 99);
    sampling::Executor eager_executor(eager_executable, 99);
    REQUIRE(lazy_executor.state().max_active_width() == 0);
    bool saw_one = false;
    for (uint32_t shot = 0; shot < 200; ++shot) {
        CAPTURE(shot);
        lazy_executor.run_frame_shot();
        eager_executor.run_frame_shot();
        REQUIRE(
            std::ranges::equal(lazy_executor.visible_records(), eager_executor.visible_records()));
        saw_one |= std::ranges::count(lazy_executor.visible_records(), uint8_t{1}) != 0;
    }
    REQUIRE(saw_one);
    REQUIRE(lazy_executor.state().max_active_width() > 0);
    REQUIRE(eager_executor.state().max_active_width() == 3);
}

TEST_CASE("A frame shot repeated after storage growth counts its dust clamps once",
          "[runtime_frame][sampling]") {
    // Qubit 0 is measured with a branch of dust probability while one
    // coefficient is active. The frame on the two Bell pairs later promotes
    // two coordinates, so the first shot outgrows its storage and runs again.
    const Circuit circuit = clifft::parse(
        "H 0\nR_Z(0.0000000001) 0\nH 0\nM 0\n"
        "H 1 3\nCX 1 2 3 4\nX_ERROR(0.25) 1 3\nT 1 3\nT_DAG 2 4\n"
        "H 1 3\nT 1 3\nM 1 2 3 4\n");
    const SamplingPlan plan =
        sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
    REQUIRE(plan.frame_width >= 2);
    const sampling::ExecutablePlan executable(plan);
    REQUIRE(executable.initial_capacity_width() == 1);
    sampling::Executor executor(executable, 7);
    REQUIRE(executor.state().max_active_width() == 1);
    for (uint64_t shot = 1; shot <= 4; ++shot) {
        CAPTURE(shot);
        executor.run_frame_shot();
        REQUIRE(executor.state().max_active_width() == 2);
        REQUIRE(executor.dust_clamps() == shot);
    }
}

TEST_CASE("A T gate that anticommutes with the held-back region starts a new one",
          "[runtime_frame][sampling]") {
    // The rotations about X3 and X0 are held back together. The T gate about
    // Z0 anticommutes with the second of them, so the region ends there and a
    // new one starts, which the signed pair on qubits 1 and 2 then joins and
    // is reduced in. Left in the first region, the pair would be applied one
    // rotation at a time and need an active qubit of its own.
    const auto circuit = clifft::parse(
        "H 1\nCX 1 2\nX_ERROR(0.3) 1\n"
        "H 3\nT 3\nH 3\n"
        "H 0\nT 0\nH 0\n"
        "T 0\n"
        "T 1\nT_DAG 2\n"
        "MPP X1*X2\nM 0 3\n");
    const SamplingPlan fixed = sampling::plan_sampling(clifft::trace(circuit));
    const SamplingPlan frame =
        sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
    REQUIRE(fixed.peak_active_width == 3);
    REQUIRE(frame.peak_active_width == 2);
    REQUIRE(std::ranges::count_if(frame.actions, [](const PlannedAction& planned) {
                return std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
            }) == 1);
}

TEST_CASE("A frame over more than 64 coordinates follows the fault of every pair",
          "[runtime_frame][sampling]") {
    // Seventy signed pairs give the frame one coordinate each, so six of them
    // lie in the second word of its Pauli masks. A pair's check reads one in
    // half of the shots where its fault fired and never otherwise. Before the
    // single checks, pair i and pair i + 35 are checked together, and for the
    // last six of those the measured Pauli spans both words. The joint outcome
    // is the parity of the two single ones in every shot. The fault
    // probabilities repeat every nine pairs, so pairs that are checked
    // together, neighbors, and pairs 64 apart all differ, and a sign that
    // reaches the wrong pair shows in its rate.
    constexpr uint32_t kPairs = 70;
    constexpr uint32_t kJoint = kPairs / 2;
    constexpr uint32_t kShots = 8000;
    const auto fault = [](uint32_t pair) { return 0.1 + 0.08 * (pair % 9); };
    const auto product = [](uint32_t pair) {
        return "X" + std::to_string(pair) + "*X" + std::to_string(pair + kPairs);
    };
    std::string prepare;
    std::string rotate;
    std::string joint;
    std::string single;
    for (uint32_t pair = 0; pair < kPairs; ++pair) {
        const std::string a = std::to_string(pair);
        const std::string b = std::to_string(pair + kPairs);
        prepare += "H " + a + "\nCX " + a + " " + b + "\nX_ERROR(" + std::to_string(fault(pair)) +
                   ") " + a + "\n";
        rotate += "T " + a + "\nT_DAG " + b + "\n";
        if (pair < kJoint) {
            joint += "MPP " + product(pair) + "*" + product(pair + kJoint) + "\n";
        }
        single += "MPP " + product(pair) + "\n";
    }
    const SamplingPlan plan = sampling::plan_sampling(
        clifft::trace(clifft::parse(prepare + rotate + joint + single)), {.runtime_frame = true});
    REQUIRE(plan.frame_width > 64);
    REQUIRE(plan.peak_active_width == 0);

    const sampling::ExecutablePlan executable(plan);
    sampling::Executor executor(executable, 709);
    std::vector<uint32_t> joint_ones(kJoint, 0);
    std::vector<uint32_t> single_ones(kPairs, 0);
    for (uint32_t shot = 0; shot < kShots; ++shot) {
        executor.run_frame_shot();
        const auto records = executor.visible_records();
        for (uint32_t pair = 0; pair < kPairs; ++pair) {
            single_ones[pair] += records[kJoint + pair];
        }
        for (uint32_t pair = 0; pair < kJoint; ++pair) {
            joint_ones[pair] += records[pair];
            REQUIRE(records[pair] == (records[kJoint + pair] ^ records[kJoint + pair + kJoint]));
        }
    }
    const auto check_rate = [&](uint32_t ones, double expected) {
        const double sigma = std::sqrt(expected * (1.0 - expected) / kShots);
        REQUIRE(std::abs(double(ones) / kShots - expected) <= 6.0 * sigma);
    };
    for (uint32_t pair = 0; pair < kPairs; ++pair) {
        CAPTURE(pair);
        check_rate(single_ones[pair], 0.5 * fault(pair));
    }
    for (uint32_t pair = 0; pair < kJoint; ++pair) {
        CAPTURE(pair);
        const double first = 0.5 * fault(pair);
        const double second = 0.5 * fault(pair + kJoint);
        check_rate(joint_ones[pair], first + second - 2.0 * first * second);
    }
}

TEST_CASE("A T region with more axes than two mask words reduces on a frame",
          "[runtime_frame][sampling]") {
    // The T and T_DAG of a pair cancel on its Bell state, and every pair adds
    // an independent axis to the one region, so its parities need more than
    // two mask words. A certain X error flips one sign on three of the pairs,
    // one per mask word. The check of such a pair reads one in half of the
    // shots, and every other check reads zero in every shot.
    constexpr uint32_t kPairs = 130;
    constexpr std::array<uint32_t, 3> kFaulty{5, 70, 129};
    constexpr uint32_t kShots = 400;
    const auto faulty = [&](uint32_t pair) { return std::ranges::count(kFaulty, pair) != 0; };
    std::string prepare;
    std::string rotate;
    std::string check;
    for (uint32_t pair = 0; pair < kPairs; ++pair) {
        const std::string a = std::to_string(pair);
        const std::string b = std::to_string(pair + kPairs);
        prepare += "H " + a + "\nCX " + a + " " + b + "\n";
        if (faulty(pair)) {
            prepare += "X_ERROR(1) " + a + "\n";
        }
        rotate += "T " + a + "\nT_DAG " + b + "\n";
        check += "MPP X" + a + "*X" + b + "\n";
    }
    const HirModule hir = clifft::trace(clifft::parse(prepare + rotate + check));
    REQUIRE_THROWS_AS(sampling::plan_sampling(hir), std::overflow_error);
    const SamplingPlan plan = sampling::plan_sampling(hir, {.runtime_frame = true});
    REQUIRE(plan.peak_active_width == 0);
    REQUIRE(plan.frame_width == kFaulty.size());

    const sampling::ExecutablePlan executable(plan);
    sampling::Executor executor(executable, 780);
    std::array<uint32_t, kFaulty.size()> ones{};
    for (uint32_t shot = 0; shot < kShots; ++shot) {
        executor.run_frame_shot();
        const auto records = executor.visible_records();
        for (uint32_t pair = 0; pair < kPairs; ++pair) {
            if (!faulty(pair)) {
                REQUIRE(records[pair] == 0);
            }
        }
        for (size_t i = 0; i < kFaulty.size(); ++i) {
            ones[i] += records[kFaulty[i]];
        }
    }
    const double sigma = std::sqrt(0.25 / kShots);
    for (uint32_t count : ones) {
        REQUIRE(std::abs(double(count) / kShots - 0.5) <= 6.0 * sigma);
    }
}

TEST_CASE("Sampled frame plans follow their exact distribution", "[runtime_frame][sampling]") {
    Xoshiro256PlusPlus rng(704);
    constexpr uint32_t kShots = 8000;
    for (uint32_t trial = 0; trial < 8; ++trial) {
        CAPTURE(trial);
        const SamplingPlan plan = build_frame_plan(random_frame_program(rng));
        const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
        std::map<uint64_t, double> expected;
        for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
            expected[entry.outcome.visible_records] = entry.probability;
        }

        const sampling::ExecutablePlan executable(plan);
        sampling::Executor executor(executable, 1000 + trial);
        std::map<uint64_t, uint32_t> counts;
        for (uint32_t shot = 0; shot < kShots; ++shot) {
            executor.run_frame_shot();
            uint64_t bits = 0;
            for (size_t record = 0; record < executor.visible_records().size(); ++record) {
                bits |= uint64_t{executor.visible_records()[record]} << record;
            }
            ++counts[bits];
        }
        for (const auto& [bits, count] : counts) {
            CAPTURE(bits);
            REQUIRE(expected.contains(bits));
        }
        for (const auto& [bits, probability] : expected) {
            CAPTURE(bits, probability);
            const double observed = counts.contains(bits) ? double(counts[bits]) / kShots : 0.0;
            const double sigma = std::sqrt(probability * (1.0 - probability) / kShots);
            REQUIRE(std::abs(observed - probability) <= 6.0 * sigma + 1e-9);
        }
    }
}

// Programs that start with conditional Cliffords the frame fixes, which
// shared execution handles apart from the general case.
std::vector<FrameProgram> leading_clifford_programs() {
    std::vector<FrameProgram> programs(4);
    // X0, Z1 and Y2 commute, so the frame fixes all three and each one negates
    // the rows that anticommute with it. Z0 and Z2 then read their noise bits.
    // Z1 only adds a phase to |0>, so the X1 measurements after the quarter
    // turn about Y1 must not depend on its bit.
    programs[0].num_qubits = 3;
    programs[0].noise_probabilities = {0.3, 0.6, 0.2};
    programs[0].steps = {rotate(0b001, 0, 1.0, {}, {0}),
                         rotate(0, 0b010, 1.0, {}, {1}),
                         rotate(0b100, 0b100, 1.0, {}, {2}),
                         measure(0, 0b001),
                         measure(0, 0b100),
                         rotate(0b010, 0b010, 0.5),
                         measure(0b010, 0),
                         measure(0b010, 0)};
    // Two commuting quarter turns, then a Pauli and turns the frame no longer fixes.
    programs[1].num_qubits = 3;
    programs[1].noise_probabilities = {0.3, 0.4};
    programs[1].steps = {rotate(0b011, 0, 0.5, {}, {0}),
                         rotate(0, 0b011, 1.5, {}, {1}),
                         rotate(0b100, 0b100, 1.0, {}, {0, 1}),
                         rotate(0, 0b001, 0.5, {}, {0}),
                         rotate(0b011, 0, 1.5, {}, {1}),
                         measure(0b001, 0b010),
                         rotate(0b100, 0, 0.5, {}, {0}),
                         measure(0b010, 0b001),
                         measure(0b100, 0)};
    // A run of six commuting quarter turns about X-type Paulis. Four noise
    // bits choose which of them fire, so a batch holds many sets; X2 fires in
    // every shot, so no shot keeps the tableau the run started from. The T
    // rotation and the measurements then act through each set's tableau.
    programs[2].num_qubits = 4;
    programs[2].noise_probabilities = {0.3, 0.45, 0.2, 0.5};
    programs[2].steps = {rotate(0b0001, 0, 0.5, {}, {0}),
                         rotate(0b0010, 0, 1.5, {}, {1}),
                         rotate(0b0011, 0, 0.5, {}, {2}),
                         rotate(0b1100, 0, 1.5, {}, {3}),
                         rotate(0b0100, 0, 0.5),
                         rotate(0b1000, 0, 0.5, {}, {0, 1}),
                         rotate(0, 0b0101, 0.25),
                         measure(0b0001, 0b0001),
                         measure(0, 0b0010),
                         measure(0b0100, 0b0100),
                         measure(0, 0b1000),
                         measure(0b0011, 0b1100)};
    // A run of 70 commuting quarter turns, so the set a shot fires takes two
    // words. Eight noise bits fire them in groups. The first 66 turns act
    // about distinct X products. The last four repeat an earlier axis under
    // another noise bit: two repeat a turn of the second word and two a turn
    // of the first.
    programs[3].num_qubits = 7;
    programs[3].noise_probabilities.assign(8, 0.3);
    for (uint32_t turn = 0; turn < 70; ++turn) {
        const uint32_t repeated = turn < 66 ? turn : turn < 68 ? turn - 2 : turn - 62;
        programs[3].steps.push_back(
            rotate(repeated + 1, 0, turn % 2 == 0 ? 0.5 : 1.5, {}, {turn % 8}));
    }
    programs[3].steps.push_back(rotate(0, 0b0000001, 0.25));
    for (uint32_t q = 0; q < programs[3].num_qubits; ++q) {
        programs[3].steps.push_back(measure(0, uint64_t{1} << q));
    }
    return programs;
}

// Visible records of one finished shared batch, one bit pattern per shot.
std::vector<uint64_t> shared_record_patterns(const sampling::SharingExecutor& executor,
                                             uint32_t num_records) {
    std::vector<uint64_t> patterns(executor.surviving_shots());
    for (uint32_t lane = 0; lane < patterns.size(); ++lane) {
        for (uint32_t record = 0; record < num_records; ++record) {
            patterns[lane] |= uint64_t{executor.measurement(lane, record)} << record;
        }
    }
    return patterns;
}

TEST_CASE("Shared frame execution follows the exact distribution", "[runtime_frame][sampling]") {
    constexpr uint32_t kCapacity = 500;
    constexpr uint32_t kBatches = 16;
    constexpr uint32_t kShots = kCapacity * kBatches;
    uint64_t splits = 0;
    uint32_t shared_batches = 0;
    uint32_t peak_groups = 0;
    uint64_t seed = 2000;
    const auto check_plan = [&](const SamplingPlan& plan) {
        const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
        std::map<uint64_t, double> expected;
        for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
            expected[entry.outcome.visible_records] = entry.probability;
        }

        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        sampling::SharingExecutor executor(executable, noise, checks, kCapacity, 1, true, nullptr,
                                           sampling::kDefaultSharedWorkerStateBudget,
                                           sampling::BatchOutputMode::Rows);
        const SeedRoot root = seed_root_from_seed(seed++);
        std::map<uint64_t, uint32_t> counts;
        for (uint32_t batch = 0; batch < kBatches; ++batch) {
            executor.run_batch(root, batch * kCapacity, kCapacity);
            REQUIRE(executor.surviving_shots() == kCapacity);
            splits += executor.num_splits();
            shared_batches += executor.peak_groups() < kCapacity;
            peak_groups = std::max(peak_groups, executor.peak_groups());
            for (uint64_t bits : shared_record_patterns(executor, plan.num_visible_records)) {
                ++counts[bits];
            }
        }
        for (const auto& [bits, count] : counts) {
            CAPTURE(bits);
            REQUIRE(expected.contains(bits));
        }
        for (const auto& [bits, probability] : expected) {
            CAPTURE(bits, probability);
            const double observed = counts.contains(bits) ? double(counts[bits]) / kShots : 0.0;
            const double sigma = std::sqrt(probability * (1.0 - probability) / kShots);
            REQUIRE(std::abs(observed - probability) <= 6.0 * sigma + 1e-9);
        }
    };
    const auto check = [&](const FrameProgram& program) { check_plan(build_frame_plan(program)); };

    SECTION("leading conditional Cliffords") {
        for (const FrameProgram& program : leading_clifford_programs()) {
            check(program);
        }
        REQUIRE(splits > 0);
    }
    SECTION("leading run split by a classical action") {
        // The frame still fixes the quarter turns after the symbol definition,
        // so they form a second run, which starts from the tableaus the first
        // one left: shots that fire the same turns in it but came from
        // different tableaus must stay apart.
        SamplingPlan plan = build_frame_plan(leading_clifford_programs()[2]);
        const SymbolId derived{static_cast<uint32_t>(plan.symbols.size())};
        plan.symbols.push_back(SymbolKind::Derived);
        plan.actions.insert(
            plan.actions.begin() + 3,
            {0, 0, sampling::DefineSymbol{derived, AffineBool::symbol(SymbolId{0})}});
        check_plan(plan);
        REQUIRE(splits > 0);
    }
    SECTION("turns about one Pauli in a run") {
        // The run turns about X0 four times under different noise bits, both
        // ways, and about X1 twice. A shot is left with one turn about each
        // Pauli or none, and with the Pauli itself wherever two turns added
        // to a half turn, so two tableaus differ only by which single turns
        // they took: four at most, where the sets of fired turns number 64.
        // Measuring Y first tells the two quarter turns apart, and measuring
        // Z first tells no turn from the Pauli.
        for (bool y_first : {true, false}) {
            FrameProgram program;
            program.num_qubits = 2;
            program.noise_probabilities = {0.3, 0.4, 0.5, 0.35, 0.45, 0.25};
            program.steps = {rotate(0b01, 0, 0.5, {}, {0}), rotate(0b10, 0, 0.5, {}, {4}),
                             rotate(0b01, 0, 0.5, {}, {1}), rotate(0b01, 0, 1.5, {}, {2}),
                             rotate(0b10, 0, 1.5, {}, {5}), rotate(0b01, 0, 0.5, {}, {3})};
            for (uint64_t qubit : {uint64_t{0b01}, uint64_t{0b10}}) {
                program.steps.push_back(measure(y_first ? qubit : 0, qubit));
                program.steps.push_back(measure(y_first ? 0 : qubit, qubit));
            }
            check(program);
        }
        REQUIRE(peak_groups > 1);
        REQUIRE(peak_groups <= 4);
    }
    SECTION("turns about one Pauli with Z factors in a run") {
        // Three quarter turns about Y0 under different noise bits. A shot
        // that fires all three is left with one turn and the Pauli Y0, which
        // negates the image of X0 as well as that of Z0: it reads X0 as one,
        // where a shot that fires a single turn reads zero.
        FrameProgram thrice;
        thrice.num_qubits = 2;
        thrice.noise_probabilities = {0.3, 0.4, 0.5};
        thrice.steps = {rotate(0b01, 0b01, 0.5, {}, {0}), rotate(0b01, 0b01, 0.5, {}, {1}),
                        rotate(0b01, 0b01, 0.5, {}, {2}), measure(0b01, 0), measure(0, 0b01)};
        check(thrice);
        // X0*X1 and Y0*Y1 commute, so the frame fixes all four turns. The
        // second turn about X0*X1 follows a Pauli with Z factors and joins the
        // first, which the X-only kernel applies before the turn about Y0*Y1.
        for (bool y_first : {true, false}) {
            FrameProgram program;
            program.num_qubits = 2;
            program.noise_probabilities = {0.3, 0.4, 0.5, 0.35};
            program.steps = {rotate(0b11, 0, 0.5, {}, {0}), rotate(0b11, 0b11, 0.5, {}, {1}),
                             rotate(0b11, 0b11, 0.5, {}, {2}), rotate(0b11, 0, 1.5, {}, {3})};
            for (uint64_t qubit : {uint64_t{0b01}, uint64_t{0b10}}) {
                program.steps.push_back(measure(y_first ? qubit : 0, qubit));
                program.steps.push_back(measure(y_first ? 0 : qubit, qubit));
            }
            check(program);
        }
        REQUIRE(peak_groups > 1);
    }
    SECTION("releasing a stabilizer on two coordinates") {
        // Coordinate b is the frame's last, and the stabilizer on a and b is
        // released with either as pivot, which leaves the other in place a.
        //
        // Released Za*Zb: the outcome of Xa*Xb on |0...0> is a fair coin,
        // which leaves a sign on a row of Xa or of Xb, whichever the frame
        // localized, and Za*Zb is then a stabilizer. The release multiplies
        // the X row of the coordinate that stays by the pivot's, so its X is
        // the old Xa*Xb, and measuring it repeats the first record.
        //
        // Released Xa*Xb: Xa, Za*Zb and Xa*Xb in turn are three fair coins and
        // leave both products known. The release multiplies the Z row of the
        // coordinate that stays by the pivot's, so its Z is the old Za*Zb,
        // and measuring it repeats the second record.
        //
        // A Pauli applied first, Z of the pivot before a released Za*Zb and X
        // of it before a released Xa*Xb, changes no outcome above but signs
        // the row of the pivot that decides which other row signs a release
        // flips.
        //
        // The wider frames put the two coordinates in different words of a
        // tableau row and of a shot's row signs, or both past the first word.
        struct Placement {
            uint32_t width;
            uint32_t a;
        };
        for (const Placement& where : {Placement{2, 0}, Placement{65, 63}, Placement{70, 64}}) {
            const uint32_t b = where.width - 1;
            for (const uint32_t variant : {0U, 1U, 2U, 3U}) {
                const bool release_x = (variant & 1) != 0;
                const bool signed_pivot = (variant & 2) != 0;
                for (uint32_t pivot : {where.a, b}) {
                    CAPTURE(where.width, where.a, release_x, signed_pivot, pivot);
                    const auto pauli = [&](bool x_type,
                                           std::initializer_list<uint32_t> coordinates) {
                        const size_t words = (size_t{where.width} + 63) / 64;
                        FramePauli product{std::vector<uint64_t>(words),
                                           std::vector<uint64_t>(words)};
                        for (uint32_t q : coordinates) {
                            (x_type ? product.x : product.z)[q / 64] |= uint64_t{1} << (q % 64);
                        }
                        return product;
                    };
                    SamplingPlan plan;
                    plan.num_qubits = where.width;
                    plan.frame_width = where.width;
                    const auto measure_pauli = [&](FramePauli product) {
                        const SymbolId branch{static_cast<uint32_t>(plan.symbols.size())};
                        plan.symbols.push_back(SymbolKind::Branch);
                        plan.actions.push_back(
                            {0, 0,
                             sampling::MeasureFramePauli{std::move(product), branch,
                                                         AffineBool::symbol(branch),
                                                         RecordSlot{index(branch)}}});
                    };
                    if (signed_pivot) {
                        plan.actions.push_back({0, 0,
                                                sampling::ApplyConditionalClifford{
                                                    pauli(release_x, {pivot}),
                                                    CliffordRotation::PAULI, AffineBool(true)}});
                    }
                    if (release_x) {
                        measure_pauli(pauli(true, {where.a}));
                        measure_pauli(pauli(false, {where.a, b}));
                    }
                    measure_pauli(pauli(true, {where.a, b}));
                    if (!release_x) {
                        measure_pauli(pauli(false, {where.a, b}));
                    }
                    plan.actions.push_back(
                        {0, 0,
                         sampling::ReleaseFrameCoordinate{pauli(release_x, {where.a, b}), pivot,
                                                          where.width}});
                    measure_pauli(pauli(!release_x, {where.a}));
                    plan.num_visible_records = static_cast<uint32_t>(plan.symbols.size());
                    const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
                    REQUIRE(exact.kept_outcomes.size() == (release_x ? 8 : 2));
                    for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
                        const uint64_t records = entry.outcome.visible_records;
                        const auto record = [&](uint32_t slot) { return (records >> slot) & 1; };
                        if (release_x) {
                            REQUIRE(record(3) == record(1));
                        } else {
                            REQUIRE((records == 0b000 || records == 0b101));
                        }
                    }
                    check_plan(plan);
                }
            }
        }
    }
    SECTION("a release ends the quarter turns the frame fixes") {
        // Coordinate 1 takes a quarter turn about X where the fault fires.
        // Coordinate 0 is untouched, so Z on it is a stabilizer; releasing it
        // moves coordinate 1 into its place. The opposite turn about X on that
        // place undoes the first, and Z there reads zero. The second turn
        // must map through the frame: the release changed what X0 means.
        SamplingPlan plan;
        plan.num_qubits = 2;
        plan.frame_width = 2;
        plan.num_visible_records = 1;
        const SymbolId fault{0};
        const SymbolId branch{1};
        plan.symbols = {SymbolKind::Presampled, SymbolKind::Branch};
        plan.presampled_noise_sites.push_back({0.5, {{fault, 0.5}}});
        plan.actions = {
            {0, 0,
             sampling::ApplyConditionalClifford{FramePauli{{0b10}, {0}}, CliffordRotation::SQRT,
                                                AffineBool::symbol(fault)}},
            {0, 0, sampling::ReleaseFrameCoordinate{FramePauli{{0}, {0b01}}, 0, 2}},
            {0, 0,
             sampling::ApplyConditionalClifford{FramePauli{{0b01}, {0}}, CliffordRotation::SQRT_DAG,
                                                AffineBool::symbol(fault)}},
            {0, 0,
             sampling::MeasureFramePauli{FramePauli{{0}, {0b01}}, branch,
                                         AffineBool::symbol(branch), RecordSlot{0}}},
        };
        const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
        REQUIRE(exact.kept_outcomes.size() == 1);
        REQUIRE(exact.kept_outcomes.front().outcome.visible_records == 0);
        check_plan(plan);
    }
    SECTION("record-conditioned correction") {
        check(t_teleportation(0.3, true));
        check(t_teleportation(0.3, false));
    }
    SECTION("random programs") {
        Xoshiro256PlusPlus rng(705);
        for (uint32_t trial = 0; trial < 24; ++trial) {
            CAPTURE(trial);
            check(random_frame_program(rng));
        }
        REQUIRE(splits > 0);
        REQUIRE(shared_batches > 0);
    }
}

TEST_CASE("Shared frame groups give every shot the result of its own frame",
          "[runtime_frame][sampling]") {
    // A shot's draws do not depend on its group, so sharing a tableau and a
    // state must reproduce the run where every shot keeps its own.
    Xoshiro256PlusPlus rng(7051);
    constexpr uint32_t kCapacity = 193;
    uint64_t boundaries = 0;
    uint64_t splits = 0;
    uint64_t merges = 0;
    uint32_t shared_batches = 0;
    uint32_t rejecting_batches = 0;
    bool saw_one = false;
    std::vector<FrameProgram> programs = leading_clifford_programs();
    while (programs.size() < 60) {
        programs.push_back(random_frame_program(rng));
    }
    // Every program also runs with its first record postselected, so shots
    // drop out while their groups hold tableaus.
    for (uint32_t trial = 0; trial < 2 * programs.size(); ++trial) {
        CAPTURE(trial);
        const bool postselect = trial >= programs.size();
        SamplingPlan plan = build_frame_plan(programs[trial % programs.size()]);
        if (postselect) {
            const auto first = std::ranges::find_if(plan.actions, [](const auto& planned) {
                return std::holds_alternative<sampling::MeasureFramePauli>(planned.action);
            });
            if (first == plan.actions.end()) {
                continue;
            }
            const uint32_t width = first->active_after;
            plan.num_detectors = 1;
            plan.actions.insert(
                first + 1, {width, width,
                            sampling::WriteDetector{sampling::RecordParity{false, {RecordSlot{0}}},
                                                    sampling::DetectorSlot{0}, true}});
        }
        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        const auto make = [&](uint32_t initial_states, bool share) {
            return sampling::SharingExecutor(
                executable, noise, checks, kCapacity, initial_states, share, nullptr,
                sampling::kDefaultSharedWorkerStateBudget, sampling::BatchOutputMode::Rows);
        };
        sampling::SharingExecutor growing = make(1, true);
        sampling::SharingExecutor reserved = make(kCapacity, true);
        sampling::SharingExecutor independent = make(kCapacity, false);
        for (uint32_t shots : {kCapacity, 1u, 64u, 65u}) {
            CAPTURE(shots);
            const SeedRoot root = seed_root_from_seed(3000 + trial);
            growing.run_batch(root, 11, shots);
            reserved.run_batch(root, 11, shots);
            independent.run_batch(root, 11, shots);
            boundaries += growing.storage_boundaries();
            splits += growing.num_splits();
            merges += growing.num_merges();
            shared_batches += shots == kCapacity && growing.peak_groups() < shots;
            REQUIRE(independent.peak_groups() == shots);
            REQUIRE(independent.num_merges() == 0);
            const auto expected = shared_record_patterns(independent, plan.num_visible_records);
            REQUIRE((postselect || expected.size() == shots));
            rejecting_batches += expected.size() != 0 && expected.size() < shots;
            REQUIRE(shared_record_patterns(growing, plan.num_visible_records) == expected);
            REQUIRE(shared_record_patterns(reserved, plan.num_visible_records) == expected);
            saw_one |= std::ranges::any_of(expected, [](uint64_t bits) { return bits != 0; });
        }
    }
    REQUIRE(boundaries > 0);
    REQUIRE(splits > 0);
    REQUIRE(merges > 0);
    REQUIRE(shared_batches > 0);
    REQUIRE(rejecting_batches > 0);
    REQUIRE(saw_one);
}

TEST_CASE("Frame conditions and signs count toward trajectory divergence",
          "[runtime_frame][sampling]") {
    // Two noise bits decide a conditional Clifford and the sign of a rotation;
    // the third is unused. The record of the first measurement decides a later
    // conditional Clifford.
    FrameProgram program;
    program.num_qubits = 2;
    program.noise_probabilities = {0.125, 0.25, 0.5};
    program.steps = {rotate(0b01, 0, 0.5, {}, {0}),
                     rotate(0, 0b10, 0.25, {}, {1}),
                     measure(0b01, 0),
                     rotate(0, 0b01, 1.5, {0}),
                     rotate(0b10, 0, 0.25),
                     measure(0, 0b10),
                     measure(0, 0b01)};
    const sampling::ExecutablePlan plan(build_frame_plan(program));
    const auto& divergence = plan.trajectory_divergence();
    REQUIRE(std::abs(divergence.expected_sign_faults - 0.375) < 1e-12);
    REQUIRE(divergence.mid_circuit_active_measurements == 1);
    REQUIRE(divergence.sign_dormant_measurements == 0);
}

TEST_CASE("Shared frame execution retires and restarts a frame", "[runtime_frame][sampling]") {
    // Three rounds on the same qubits. Each has a signed pair for the frame
    // and one T gate that needs coefficients, and ends by measuring and
    // resetting every qubit, which lets the plan retire the frame.
    std::string source;
    for (int round = 0; round < 3; ++round) {
        source += "H 0 2\nCX 0 1\nX_ERROR(0.3) 0\nT 0 2\nT_DAG 1\nCX 0 1\nH 0 2\nMR 0 1 2\n";
    }
    const SamplingPlan plan =
        sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
    const auto count = [&](auto matches) { return std::ranges::count_if(plan.actions, matches); };
    REQUIRE(count([](const PlannedAction& planned) {
                return std::holds_alternative<sampling::RetireFrame>(planned.action);
            }) >= 2);
    REQUIRE(plan.peak_active_width == 1);

    const sampling::ExecutablePlan executable(plan);
    // After a retirement the frame is the identity again, so the next round's
    // conditional Cliffords take the kernel for Paulis the frame fixes.
    const std::string listing = executable.inspect();
    size_t fixed_cliffords = 0;
    for (size_t at = listing.find("kernel=support"); at != std::string::npos;
         at = listing.find("kernel=support", at + 1)) {
        ++fixed_cliffords;
    }
    REQUIRE(fixed_cliffords == static_cast<size_t>(count([](const PlannedAction& planned) {
                return std::holds_alternative<sampling::ApplyConditionalClifford>(planned.action);
            })));

    const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
    std::map<uint64_t, double> expected;
    for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
        expected[entry.outcome.visible_records] = entry.probability;
    }
    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    const sampling::EarlyPostselection checks(executable);
    constexpr uint32_t kCapacity = 500;
    constexpr uint32_t kBatches = 16;
    const auto make = [&](bool share) {
        return sampling::SharingExecutor(executable, noise, checks, kCapacity, 1, share, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
    };
    sampling::SharingExecutor shared = make(true);
    sampling::SharingExecutor independent = make(false);
    const SeedRoot root = seed_root_from_seed(77);
    std::map<uint64_t, uint32_t> counts;
    uint64_t merges = 0;
    for (uint32_t batch = 0; batch < kBatches; ++batch) {
        shared.run_batch(root, batch * kCapacity, kCapacity);
        independent.run_batch(root, batch * kCapacity, kCapacity);
        merges += shared.num_merges();
        REQUIRE(independent.num_merges() == 0);
        const auto patterns = shared_record_patterns(shared, plan.num_visible_records);
        REQUIRE(patterns == shared_record_patterns(independent, plan.num_visible_records));
        for (uint64_t bits : patterns) {
            ++counts[bits];
        }
    }
    // Every round starts again from one group.
    REQUIRE(merges > 0);
    REQUIRE(shared.peak_groups() < kCapacity);
    for (const auto& [bits, count_of] : counts) {
        CAPTURE(bits);
        REQUIRE(expected.contains(bits));
    }
    constexpr double kShots = kCapacity * kBatches;
    for (const auto& [bits, probability] : expected) {
        CAPTURE(bits, probability);
        const double observed = counts.contains(bits) ? counts[bits] / kShots : 0.0;
        const double sigma = std::sqrt(probability * (1.0 - probability) / kShots);
        REQUIRE(std::abs(observed - probability) <= 6.0 * sigma + 1e-9);
    }
}

TEST_CASE("Shared frame execution releases part of a frame", "[runtime_frame][sampling]") {
    // A signed pair on qubits 4 and 5 is checked only at the end, so its frame
    // coordinate stays live. Three rounds then run a signed pair on qubits 0
    // and 1 and measure and reset both, which fixes that pair's coordinate.
    // The plan releases it where the next round starts, and that round is
    // reduced on it again.
    std::string source = "H 4\nCX 4 5\nX_ERROR(0.3) 4\nT 4\nT_DAG 5\n";
    for (int round = 0; round < 3; ++round) {
        source += "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nCX 0 1\nH 0\nMR 0 1\n";
    }
    source += "MPP X4*X5\nM 4 5\n";
    const SamplingPlan plan =
        sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
    const auto count = [&]<typename Action>() {
        return std::ranges::count_if(plan.actions, [](const PlannedAction& planned) {
            return std::holds_alternative<Action>(planned.action);
        });
    };
    REQUIRE(count.operator()<sampling::ReleaseFrameCoordinate>() == 2);
    REQUIRE(count.operator()<sampling::ApplyConditionalClifford>() == 4);
    REQUIRE(count.operator()<sampling::RotateFramePauli>() == 0);
    REQUIRE(plan.peak_active_width == 0);
    // The frame never covers more than the two pairs.
    REQUIRE(plan.frame_width == 2);

    const ExactPlanDistribution exact = compute_exact_plan_distribution(plan);
    std::map<uint64_t, double> expected;
    for (const ExactOutcomeEntry& entry : exact.kept_outcomes) {
        expected[entry.outcome.visible_records] = entry.probability;
    }
    const sampling::ExecutablePlan executable(plan);
    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    const sampling::EarlyPostselection checks(executable);
    constexpr uint32_t kCapacity = 500;
    constexpr uint32_t kBatches = 16;
    const auto make = [&](bool share) {
        return sampling::SharingExecutor(executable, noise, checks, kCapacity, 1, share, nullptr,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
    };
    sampling::SharingExecutor shared = make(true);
    sampling::SharingExecutor independent = make(false);
    const SeedRoot root = seed_root_from_seed(78);
    std::map<uint64_t, uint32_t> counts;
    uint64_t merges = 0;
    uint32_t peak_groups = 0;
    for (uint32_t batch = 0; batch < kBatches; ++batch) {
        shared.run_batch(root, batch * kCapacity, kCapacity);
        independent.run_batch(root, batch * kCapacity, kCapacity);
        merges += shared.num_merges();
        peak_groups = std::max(peak_groups, shared.peak_groups());
        REQUIRE(independent.num_merges() == 0);
        const auto patterns = shared_record_patterns(shared, plan.num_visible_records);
        REQUIRE(patterns == shared_record_patterns(independent, plan.num_visible_records));
        for (uint64_t bits : patterns) {
            ++counts[bits];
        }
    }
    // The shots a round's fault separated share a tableau again once its
    // coordinate is released: two frames for the live pair, times two for the
    // round in progress.
    REQUIRE(merges > 0);
    REQUIRE(peak_groups <= 4);
    for (const auto& [bits, count_of] : counts) {
        CAPTURE(bits);
        REQUIRE(expected.contains(bits));
    }
    constexpr double kShots = kCapacity * kBatches;
    for (const auto& [bits, probability] : expected) {
        CAPTURE(bits, probability);
        const double observed = counts.contains(bits) ? counts[bits] / kShots : 0.0;
        const double sigma = std::sqrt(probability * (1.0 - probability) / kShots);
        REQUIRE(std::abs(observed - probability) <= 6.0 * sigma + 1e-9);
    }
}

TEST_CASE("Shared frame execution follows random rounds that release coordinates",
          "[runtime_frame][sampling]") {
    // Random rounds beside a data qubit that stays unmeasured. Their plans
    // release coordinates while some groups hold coefficients, share tableaus,
    // or carry row signs from random measurements. Shared execution is
    // compared with independent shots bit for bit, in batches of a few lanes,
    // where the table of equal tableaus is small, and of many; and the samples
    // are compared with the exact plan distribution.
    Xoshiro256PlusPlus rng(0x706C);
    constexpr uint32_t kPlans = 16;
    uint32_t plans = 0;
    uint64_t merges = 0;
    for (uint32_t trial = 0; plans < kPlans; ++trial) {
        REQUIRE(trial < 400);
        const std::string source = random_partial_rounds_source(rng, 3 + trial % 3);
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
        if (std::ranges::none_of(plan.actions, [](const PlannedAction& planned) {
                return std::holds_alternative<sampling::ReleaseFrameCoordinate>(planned.action);
            })) {
            continue;
        }
        ++plans;
        CAPTURE(trial, source);
        std::map<uint64_t, double> expected;
        for (const ExactOutcomeEntry& entry : compute_exact_plan_distribution(plan).kept_outcomes) {
            expected[entry.outcome.visible_records] = entry.probability;
        }
        const sampling::ExecutablePlan executable(plan);
        const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection checks(executable);
        const SeedRoot root = seed_root_from_seed(3000 + trial);
        struct Run {
            uint32_t capacity;
            uint32_t batches;
        };
        std::map<uint64_t, uint32_t> counts;
        constexpr Run kMany{500, 12};
        for (const Run& run : {Run{4, 150}, kMany}) {
            const auto make = [&](bool share) {
                return sampling::SharingExecutor(executable, noise, checks, run.capacity, 1, share,
                                                 nullptr, sampling::kDefaultSharedWorkerStateBudget,
                                                 sampling::BatchOutputMode::Rows);
            };
            sampling::SharingExecutor shared = make(true);
            sampling::SharingExecutor independent = make(false);
            for (uint32_t batch = 0; batch < run.batches; ++batch) {
                shared.run_batch(root, batch * run.capacity, run.capacity);
                independent.run_batch(root, batch * run.capacity, run.capacity);
                merges += shared.num_merges();
                const auto patterns = shared_record_patterns(shared, plan.num_visible_records);
                REQUIRE(patterns == shared_record_patterns(independent, plan.num_visible_records));
                if (run.capacity == kMany.capacity) {
                    for (uint64_t bits : patterns) {
                        ++counts[bits];
                    }
                }
            }
        }
        // Outcomes too rare to compare one by one are compared together.
        constexpr double kShots = kMany.capacity * kMany.batches;
        double rare_probability = 0.0;
        uint32_t rare_count = 0;
        for (const auto& [bits, count_of] : counts) {
            CAPTURE(bits);
            REQUIRE(expected.contains(bits));
        }
        const auto require_close = [&](double probability, uint32_t count_of) {
            const double sigma = std::sqrt(probability * (1.0 - probability) / kShots);
            REQUIRE(std::abs(count_of / kShots - probability) <= 6.0 * sigma + 1e-9);
        };
        for (const auto& [bits, probability] : expected) {
            CAPTURE(bits, probability);
            const uint32_t count_of = counts.contains(bits) ? counts[bits] : 0;
            if (probability * kShots < 10.0) {
                rare_probability += probability;
                rare_count += count_of;
            } else {
                require_close(probability, count_of);
            }
        }
        require_close(rare_probability, rare_count);
    }
    REQUIRE(merges > 0);
}

TEST_CASE("Frame validation rejects a width that misses a second coefficient direction",
          "[runtime_frame][sampling]") {
    FrameProgram program;
    program.num_qubits = 2;
    SamplingPlan plan;
    SECTION("an X product release transfers the pivot direction") {
        program.steps = {rotate(1, 0, 0.25), measure(3, 0), rotate(2, 0, 0.25)};
        plan = build_frame_plan(program);
        plan.actions.insert(plan.actions.begin() + 2,
                            {1, 1, sampling::ReleaseFrameCoordinate{FramePauli{{3}, {0}}, 0, 2}});
    }
    SECTION("a noncommuting quarter turn changes the next rotation axis") {
        program.steps = {rotate(1, 0, 0.25), rotate(2, 1, 0.5), rotate(1, 0, 0.25)};
        plan = build_frame_plan(program);
    }
    const sampling::ExecutablePlan executable(plan);
    sampling::Executor scalar(executable, 342);
    scalar.run_frame_shot();
    REQUIRE(scalar.state().max_active_width() == 2);
    plan.actions.back().active_after = 1;
    plan.peak_active_width = 1;
    REQUIRE_THROWS_AS(plan.validate(), std::invalid_argument);
}

TEST_CASE("The planned frame width bounds random shots through X product releases",
          "[runtime_frame][sampling]") {
    Xoshiro256PlusPlus rng(0x790);
    uint32_t tighter = 0;
    uint32_t product_releases = 0;
    for (uint32_t trial = 0; trial < 80; ++trial) {
        constexpr uint32_t data = 6;
        std::string source = "H 0 1 2 3 4 5 6\nM 6\n";
        for (uint32_t q = 0; q < data; ++q) {
            source += "CS rec[-1] " + std::to_string(q) + "\n";
        }
        // All six coordinates enter the frame, but these rotations reuse a
        // random subset of their X directions. Counting one promotion per
        // rotation reaches six in the first round.
        const uint32_t used = 2 + rng() % (data - 1);
        for (uint32_t round = 0; round < 3; ++round) {
            for (uint32_t i = 0; i < data; ++i) {
                const uint32_t a = rng() % used;
                const uint32_t b = (a + 1 + rng() % (used - 1)) % used;
                const std::string parity =
                    "CX " + std::to_string(a) + " " + std::to_string(b) + "\n";
                source += parity + "CT rec[-1] " + std::to_string(b) + "\n" + parity;
            }
            const uint32_t a = rng() % data;
            const uint32_t b = (a + 1 + rng() % (data - 1)) % data;
            source += "MPP Z" + std::to_string(a) + "*Z" + std::to_string(b) + "\n";
        }
        CAPTURE(trial, source);
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
        REQUIRE(plan.frame_width == data);
        tighter += plan.peak_active_width < data;
        for (const auto& planned : plan.actions) {
            const auto* release = std::get_if<sampling::ReleaseFrameCoordinate>(&planned.action);
            product_releases += release && clifft::MaskView{release->pauli.x}.popcount() > 1;
        }
        const sampling::ExecutablePlan executable(plan);
        sampling::Executor scalar(executable, rng());
        for (uint32_t shot = 0; shot < 64; ++shot) {
            scalar.run_frame_shot();
            REQUIRE(scalar.state().max_active_width() <= plan.peak_active_width);
        }
    }
    REQUIRE(tighter > 0);
    REQUIRE(product_releases > 0);
}

TEST_CASE("Shared frame states are allocated for the width bound of the plan",
          "[runtime_frame][sampling]") {
    // One fault decides whether ten qubits each add an active coordinate, so a
    // few shots need wide states. Four more faults split groups without
    // widening them. Record 0 is the control, which is one where the fault
    // that widens fired.
    constexpr uint32_t kWide = 10;
    std::string source;
    for (uint32_t pair = 0; pair < 4; ++pair) {
        const std::string a = std::to_string(12 + 2 * pair);
        const std::string b = std::to_string(13 + 2 * pair);
        source += "H " + a + "\nCX " + a + " " + b + "\nX_ERROR(0.5) " + a + "\nT " + a +
                  "\nT_DAG " + b + "\n";
    }
    std::string targets;
    for (uint32_t q = 0; q < kWide; ++q) {
        targets += " " + std::to_string(q);
        source += "CX 10 " + std::to_string(q) + "\n";
    }
    source = "H" + targets + "\nT" + targets + "\nX_ERROR(0.05) 10\n" + source + "T" + targets +
             "\nH_YZ" + targets + "\nT" + targets +
             "\nM 10\nMPP X12*X13\nMPP X14*X15\n"
             "MPP X16*X17\nMPP X18*X19\nM" +
             targets + "\n";
    const SamplingPlan plan =
        sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
    const sampling::ExecutablePlan executable(plan);
    REQUIRE(executable.initial_capacity_width() == 0);
    REQUIRE(executable.peak_active_width() == kWide);
    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    const sampling::EarlyPostselection checks(executable);
    constexpr uint32_t kLanes = 4;
    const uint64_t at_bound = sampling::SharingExecutor::group_storage_bytes(executable, kWide);
    const auto make = [&](uint64_t budget) {
        return sampling::SharingExecutor(executable, noise, checks, kLanes, 1, true, nullptr,
                                         budget, sampling::BatchOutputMode::Rows);
    };
    const auto is_wide = [](uint64_t bits) { return (bits & 1) != 0; };
    const auto rows = [&](const sampling::SharingExecutor& executor) {
        return shared_record_patterns(executor, plan.num_visible_records);
    };
    const SeedRoot root = seed_root_from_seed(91);

    // The states start without coefficients, but a state is counted at the
    // bound, so less than one of those holds nothing.
    REQUIRE_THROWS_AS(make(at_bound - 1), std::invalid_argument);

    // With a state at the bound for every lane, a batch runs whatever it
    // draws. A wide shot spreads the states out inside the storage they have,
    // so once the pool holds a state per lane no batch allocates again, and
    // the next batch packs them for the starting width. An executor that ran
    // other batches before returns the rows of a new one.
    sampling::SharingExecutor roomy = make(kLanes * at_bound);
    uint32_t wide_batches = 0;
    uint64_t full_pool_bytes = 0;
    for (uint32_t batch = 0; batch < 300; ++batch) {
        CAPTURE(batch);
        roomy.run_batch(root, batch * kLanes, kLanes);
        const auto expected = rows(roomy);
        const bool wide = std::ranges::any_of(expected, is_wide);
        wide_batches += wide;
        REQUIRE(roomy.state_layout_width() == (wide ? kWide : 0));
        if (roomy.state_capacity() == kLanes) {
            if (full_pool_bytes == 0) {
                full_pool_bytes = roomy.state_pool_bytes();
            }
            REQUIRE(roomy.state_pool_bytes() == full_pool_bytes);
        }
        sampling::SharingExecutor fresh = make(kLanes * at_bound);
        fresh.run_batch(root, batch * kLanes, kLanes);
        REQUIRE(rows(fresh) == expected);
    }
    REQUIRE(wide_batches > 10);
    REQUIRE(full_pool_bytes != 0);

    // Without the pairs a batch stays one group until the fault splits it at
    // the rotation that also widens, and the wide states split again when
    // they are measured. The pool then grows by a chunk while its states are
    // laid out wide. An executor that held a state per lane from the start
    // never grows and returns the same rows.
    {
        std::string fan_out;
        for (uint32_t q = 0; q < kWide; ++q) {
            fan_out += "CX 10 " + std::to_string(q) + "\n";
        }
        const SamplingPlan late_plan = sampling::plan_sampling(
            clifft::trace(clifft::parse("H" + targets + "\nT" + targets + "\nX_ERROR(0.4) 10\n" +
                                        fan_out + "T" + targets + "\nH_YZ" + targets + "\nT" +
                                        targets + "\nM 10\nM" + targets + "\n")),
            {.runtime_frame = true});
        const sampling::ExecutablePlan late(late_plan);
        REQUIRE(late.initial_capacity_width() == 0);
        const sampling::PreparedBatchNoise late_noise(late, sampling::BatchNoiseMode::Dense);
        const sampling::EarlyPostselection late_checks(late);
        const auto with_states = [&](uint32_t initial_states) {
            return sampling::SharingExecutor(late, late_noise, late_checks, kLanes, initial_states,
                                             true, nullptr, kLanes * at_bound,
                                             sampling::BatchOutputMode::Rows);
        };
        sampling::SharingExecutor reserved = with_states(kLanes);
        uint32_t grown_wide = 0;
        for (uint32_t batch = 0; batch < 100; ++batch) {
            CAPTURE(batch);
            sampling::SharingExecutor growing = with_states(1);
            growing.run_batch(root, batch * kLanes, kLanes);
            reserved.run_batch(root, batch * kLanes, kLanes);
            REQUIRE(reserved.storage_boundaries() == reserved.state_layout_width());
            REQUIRE(shared_record_patterns(growing, late_plan.num_visible_records) ==
                    shared_record_patterns(reserved, late_plan.num_visible_records));
            grown_wide += growing.state_layout_width() == kWide && growing.state_capacity() > 2;
        }
        REQUIRE(grown_wide > 10);
    }

    // With two states, a batch of two lanes runs and a batch of four, whose
    // lanes could each need a state, reports the budget. An executor that ran
    // other batches does both exactly where a new one does.
    sampling::SharingExecutor carried = make(2 * at_bound);
    uint32_t refused = 0;
    uint32_t ran = 0;
    for (uint32_t batch = 0; batch < 300; ++batch) {
        CAPTURE(batch);
        const uint32_t lanes = batch % 2 == 0 ? 2 : kLanes;
        const auto fits = [&](sampling::SharingExecutor& executor) {
            try {
                executor.run_batch(root, batch * kLanes, lanes);
            } catch (const std::runtime_error&) {
                return false;
            }
            return true;
        };
        sampling::SharingExecutor fresh = make(2 * at_bound);
        const bool fresh_fits = fits(fresh);
        REQUIRE(fits(carried) == fresh_fits);
        if (fresh_fits) {
            REQUIRE(rows(carried) == rows(fresh));
            ++ran;
        } else {
            ++refused;
        }
    }
    REQUIRE(refused > 0);
    REQUIRE(ran > 0);
}

TEST_CASE("Output compaction keeps its work estimate across retired frames",
          "[runtime_frame][sampling]") {
    // Each round promotes qubit 2 on a frame that the round's measurements
    // then retire, so no round is wider than the first.
    constexpr uint32_t kRounds = 70;
    std::string text;
    for (uint32_t round = 0; round < kRounds; ++round) {
        text +=
            "H 0 2\nCX 0 1\nX_ERROR(0.2) 0\nT 0 2\nT_DAG 1\nCX 0 1\nH 0 2\nMR 0 1 2\n"
            "DETECTOR rec[-3]\n";
    }
    const SamplingPlan plan =
        sampling::plan_sampling(clifft::trace(clifft::parse(text)), {.runtime_frame = true});
    REQUIRE(plan.peak_active_width == 1);
    REQUIRE(std::ranges::count_if(plan.actions, [](const PlannedAction& planned) {
                return std::holds_alternative<sampling::RetireFrame>(planned.action);
            }) >= std::ptrdiff_t{kRounds} - 1);
    const sampling::ExecutablePlan executable(plan);
    for (const sampling::SamplingOutputs outputs :
         {sampling::SamplingOutputs{sampling::RecordOutputs::Syndromes},
          sampling::SamplingOutputs{sampling::RecordOutputs::None}}) {
        const sampling::ExecutablePlan compact = executable.compact_outputs(outputs, false, true);
        for (const sampling::BatchOutputMode mode :
             {sampling::BatchOutputMode::Rows, sampling::BatchOutputMode::AggregateSurvivors}) {
            // Dropping outputs removes work and adds none.
            REQUIRE(compact.estimated_batch_lane_work(mode) <=
                    executable.estimated_batch_lane_work(mode));
        }
    }
}

TEST_CASE("Groups of a sharing key stay apart through a frame", "[runtime_frame][sampling]") {
    // A sharing key groups shots by the noise that decides static rotation
    // signs, here the fault between the two T gates on qubit 2. Those
    // rotations follow a frame that measures its last active qubit and then
    // retires, the two places where groups without a key merge. Without the
    // fault no rotation sign varies, the key separates nothing, and the groups
    // merge as they do without a key. The third circuit ends before its frame
    // retires: its groups split at the first of two active qubits and merge
    // at the second. In the last one the sign comes from a frame measurement:
    // its outcome applies an X between two rotations, which then cancel.
    struct Case {
        const char* source;
        // Whether noise, or any symbol, decides a static rotation sign.
        bool noise_signed;
        bool separates;
        bool retires;
    };
    const Case c = GENERATE(
        Case{"H 0 4\nCX 0 1\nX_ERROR(0.3) 0\nT 0 4\nT_DAG 1\nCX 0 1\nH 0 4\nMR 0 1 4\n"
             "H 2\nT 2\nH 2\nX_ERROR(0.3) 2\nT 2\nH 2\nM 2\n",
             true, true, true},
        Case{"H 0 4\nCX 0 1\nX_ERROR(0.3) 0\nT 0 4\nT_DAG 1\nCX 0 1\nH 0 4\nMR 0 1 4\n"
             "H 2\nT 2\nH 2\nT 2\nH 2\nM 2\n",
             false, false, true},
        Case{"H 0 4 5\nCX 0 1\nX_ERROR(0.3) 0\nT 0 4 5\nT_DAG 1\nCX 0 1\nH 0 4 5\nM 4 5 0\n", false,
             false, false},
        // The check of the first pair lets the plan release its coordinate
        // before the third pair, a third place where groups can merge.
        Case{"H 0 4\nCX 0 1\nCX 4 5\nX_ERROR(0.3) 0 4\nT 0 4\nT_DAG 1 5\nMPP X0*X1\n"
             "CX 1 6\nCX 6 7\nX_ERROR(0.2) 6\nT 6\nT_DAG 7\nM 0 1 4 5 6 7\n"
             "H 2\nT 2\nH 2\nX_ERROR(0.3) 2\nT 2\nH 2\nM 2\n",
             true, true, true},
        Case{"H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nMPP X0*X1\n"
             "H 2\nR_Z(0.2) 2\nCX rec[-1] 2\nR_Z(0.2) 2\nH 2\nM 2\n",
             false, true, true});
    CAPTURE(c.source);
    const SamplingPlan plan =
        sampling::plan_sampling(clifft::trace(clifft::parse(c.source)), {.runtime_frame = true});
    const auto holds = [&]<typename Action>() {
        return std::ranges::any_of(plan.actions, [](const PlannedAction& planned) {
            return std::holds_alternative<Action>(planned.action);
        });
    };
    REQUIRE(holds.operator()<sampling::RetireFrame>() == c.retires);
    REQUIRE(holds.operator()<sampling::MeasureFramePauli>());
    REQUIRE(holds.operator()<sampling::RotateActivePauli>() == c.retires);

    const sampling::ExecutablePlan executable(plan);
    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    const sampling::EarlyPostselection checks(executable);
    const sampling::SharingKey key(executable);
    REQUIRE((key.num_bits() != 0) == c.noise_signed);
    REQUIRE(key.separates_groups() == c.separates);
    REQUIRE(sampling::SharingKey::would_separate_groups(executable) == c.separates);
    constexpr uint32_t kCapacity = 300;
    const auto make = [&](bool share, const sampling::SharingKey* grouping) {
        return sampling::SharingExecutor(executable, noise, checks, kCapacity, 1, share, grouping,
                                         sampling::kDefaultSharedWorkerStateBudget,
                                         sampling::BatchOutputMode::Rows);
    };
    sampling::SharingExecutor keyed = make(true, &key);
    sampling::SharingExecutor merging = make(true, nullptr);
    sampling::SharingExecutor independent = make(false, nullptr);
    uint64_t merges = 0;
    bool saw_one = false;
    for (uint32_t batch = 0; batch < 8; ++batch) {
        const SeedRoot root = seed_root_from_seed(900 + batch);
        keyed.run_batch(root, 0, kCapacity);
        merging.run_batch(root, 0, kCapacity);
        independent.run_batch(root, 0, kCapacity);
        REQUIRE(keyed.num_merges() == (c.separates ? 0 : merging.num_merges()));
        merges += merging.num_merges();
        const auto expected = shared_record_patterns(independent, plan.num_visible_records);
        REQUIRE(shared_record_patterns(keyed, plan.num_visible_records) == expected);
        REQUIRE(shared_record_patterns(merging, plan.num_visible_records) == expected);
        saw_one |= std::ranges::any_of(expected, [](uint64_t bits) { return bits != 0; });
    }
    REQUIRE(merges > 0);
    REQUIRE(saw_one);
}

TEST_CASE("Shared frame budgets count the tableau of every group", "[runtime_frame][sampling]") {
    // No rotation needs an active coordinate, so a group holds a one-amplitude
    // state and its tableau.
    FrameProgram program;
    program.num_qubits = 3;
    program.noise_probabilities = {0.3};
    program.steps = {rotate(0b001, 0, 0.5, {}, {0}), measure(0, 0b001), measure(0b010, 0)};
    const sampling::ExecutablePlan executable(build_frame_plan(program));
    REQUIRE(executable.peak_active_width() == 0);
    const uint64_t group_bytes = sampling::SharingExecutor::group_storage_bytes(executable, 0);
    REQUIRE(group_bytes > sampling::State::storage_bytes(0));

    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    REQUIRE(sampling::max_safe_shared_capacity(executable, noise, nullptr, 100 * group_bytes) ==
            100);
    const sampling::EarlyPostselection checks(executable);
    const auto make = [&](uint32_t lanes, uint64_t budget) {
        return sampling::SharingExecutor(executable, noise, checks, lanes, 1, false, nullptr,
                                         budget, sampling::BatchOutputMode::Rows);
    };
    REQUIRE_THROWS_AS(make(3, group_bytes - 1), std::invalid_argument);
    // Without sharing every shot needs its own group, and the third does not fit.
    sampling::SharingExecutor tight = make(3, 2 * group_bytes);
    tight.run_batch(seed_root_from_seed(1), 0, 2);
    REQUIRE(tight.surviving_shots() == 2);
    // The pool's size, which bounds the workers kept between calls, includes
    // the tableaus. Enough groups make them outweigh the page that holds the
    // coefficients.
    constexpr uint32_t kGroups = 64;
    sampling::SharingExecutor roomy = make(kGroups, kGroups * group_bytes);
    roomy.run_batch(seed_root_from_seed(1), 0, kGroups);
    REQUIRE(roomy.state_capacity() == kGroups);
    const uint64_t tableau_bytes = group_bytes - sampling::State::storage_bytes(0);
    REQUIRE(roomy.state_pool_bytes() >= kGroups * (tableau_bytes + sampling::State::slot_bytes(0)));
    REQUIRE_THROWS_AS(tight.run_batch(seed_root_from_seed(1), 0, 3), std::runtime_error);
}

TEST_CASE("Fixed-fault sampling on a frame plan follows the static plan",
          "[runtime_frame][sampling]") {
    // Faults before the T region decide its rotation signs, and readout
    // faults flip the reported records.
    const std::string body =
        "H 0 2\n"
        "CX 0 1\n"
        "X_ERROR(0.2) 0\n"
        "Z_ERROR(0.3) 2\n"
        "DEPOLARIZE1(0.1) 1\n"
        "T 0\nT_DAG 1\nT 2\n"
        "H 0 1 2\n"
        "M(0.05) 0 1 2\n";
    constexpr uint32_t kShots = 40000;
    // Two-sample bound at six standard deviations for a count out of kShots.
    const auto require_close = [&](uint64_t a, uint64_t b) {
        const double pooled = static_cast<double>(a + b) / (2.0 * kShots);
        const double sigma = std::sqrt(2.0 * pooled * (1.0 - pooled) / kShots);
        REQUIRE(std::abs(static_cast<double>(a) - static_cast<double>(b)) / kShots <=
                6.0 * sigma + 1e-12);
    };

    SECTION("record rows") {
        const HirModule hir = clifft::trace(clifft::parse(body));
        const SamplingPlan frame_plan = sampling::plan_sampling(hir, {.runtime_frame = true});
        REQUIRE(frame_plan.frame_width != 0);
        const sampling::ExecutablePlan fixed(sampling::plan_sampling(hir));
        const sampling::ExecutablePlan frame(frame_plan);
        for (uint32_t k = 0; k <= 3; ++k) {
            CAPTURE(k);
            const auto histogram = [&](const sampling::ExecutablePlan& plan, uint64_t seed) {
                const sampling::SamplingResult result = sampling::sample_k(plan, kShots, k, seed);
                std::array<uint64_t, 8> counts{};
                for (uint32_t shot = 0; shot < kShots; ++shot) {
                    const size_t row = size_t{3} * shot;
                    ++counts[result.measurements[row] | (result.measurements[row + 1] << 1) |
                             (result.measurements[row + 2] << 2)];
                }
                return counts;
            };
            const auto expected = histogram(fixed, 705 + k);
            const auto actual = histogram(frame, 805 + k);
            for (size_t pattern = 0; pattern < expected.size(); ++pattern) {
                CAPTURE(pattern);
                require_close(expected[pattern], actual[pattern]);
            }
        }
    }

    SECTION("survivor counts") {
        const HirModule hir = clifft::trace(
            clifft::parse(body + "DETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-3]\n"));
        const std::vector<uint8_t> mask = {1};
        const SamplingPlan frame_plan =
            sampling::plan_sampling(hir, {.postselection_mask = mask, .runtime_frame = true});
        REQUIRE(frame_plan.frame_width != 0);
        const sampling::ExecutablePlan fixed(
            sampling::plan_sampling(hir, {.postselection_mask = mask}));
        const sampling::ExecutablePlan frame(frame_plan);
        for (uint32_t k = 0; k <= 3; ++k) {
            CAPTURE(k);
            const auto expected = sampling::sample_k_survivors(fixed, kShots, k, 905 + k);
            const auto actual = sampling::sample_k_survivors(frame, kShots, k, 1005 + k);
            require_close(expected.passed_shots, actual.passed_shots);
            require_close(expected.observable_ones.at(0), actual.observable_ones.at(0));
        }
    }
}

// Rotations that promote three coordinates one at a time, each with a noise
// bit in its sign, so a shot that starts without storage grows it three times.
FrameProgram growing_frame_program(std::vector<double> noise_probabilities) {
    FrameProgram program;
    program.num_qubits = 3;
    program.noise_probabilities = std::move(noise_probabilities);
    program.steps = {rotate(0b001, 0, 0.137, {}, {0}),
                     rotate(0b010, 0, 0.3, {}, {1}),
                     rotate(0b110, 0b001, 0.25, {}, {2}),
                     measure(0b011, 0b100),
                     rotate(0b100, 0, 0.21, {}, {3}),
                     measure(0b100, 0b100),
                     rotate(0b001, 0b010, 0.137, {}, {0, 1}),
                     measure(0, 0b001),
                     measure(0b010, 0)};
    return program;
}

TEST_CASE("Growing coefficient storage does not change a frame shot with external inputs",
          "[runtime_frame][sampling]") {
    // The driver of a fixed leakage or loss program chooses the noise bits of
    // a shot and hands them to the executor. A shot that outgrows its storage
    // runs again and has to read the same bits.
    const SamplingPlan lazy = build_frame_plan(growing_frame_program(std::vector<double>(4, 0.2)));
    const sampling::ExecutablePlan lazy_executable(lazy);
    const sampling::ExecutablePlan eager_executable(with_storage_from_the_start(lazy, 3));
    REQUIRE(lazy_executable.initial_capacity_width() == 0);
    REQUIRE(eager_executable.initial_capacity_width() == 3);
    REQUIRE(lazy_executable.num_presampled_symbols() == 4);
    REQUIRE(lazy_executable.num_readout_noise_sites() == 0);

    bool saw_one = false;
    bool noise_changed_a_record = false;
    for (uint8_t bits = 0; bits < 16; ++bits) {
        const std::array<uint8_t, 4> noise{
            static_cast<uint8_t>(bits & 1), static_cast<uint8_t>((bits >> 1) & 1),
            static_cast<uint8_t>((bits >> 2) & 1), static_cast<uint8_t>((bits >> 3) & 1)};
        for (uint64_t seed = 0; seed < 8; ++seed) {
            CAPTURE(int{bits}, seed);
            // New executors, so the first one grows its storage in this shot.
            sampling::Executor grown(lazy_executable, seed);
            sampling::Executor eager(eager_executable, seed);
            sampling::Executor quiet(eager_executable, seed);
            grown.run_frame_shot(noise, {});
            eager.run_frame_shot(noise, {});
            quiet.run_frame_shot(std::array<uint8_t, 4>{}, {});
            REQUIRE(std::ranges::equal(grown.visible_records(), eager.visible_records()));
            saw_one |= std::ranges::count(grown.visible_records(), uint8_t{1}) != 0;
            noise_changed_a_record |=
                !std::ranges::equal(eager.visible_records(), quiet.visible_records());
        }
    }
    REQUIRE(saw_one);
    REQUIRE(noise_changed_a_record);
}

TEST_CASE("Growing coefficient storage does not change a seeded fixed-fault frame shot",
          "[runtime_frame][sampling]") {
    // The faults a shot selects decide its rotation signs. Equal
    // probabilities select sites from a shuffled pool and unequal ones from a
    // table.
    for (const std::vector<double>& probabilities :
         {std::vector<double>(4, 0.2), std::vector<double>{0.2, 0.3, 0.1, 0.25}}) {
        const SamplingPlan lazy = build_frame_plan(growing_frame_program(probabilities));
        const sampling::ExecutablePlan lazy_executable(lazy);
        const sampling::ExecutablePlan eager_executable(with_storage_from_the_start(lazy, 3));
        REQUIRE(lazy_executable.initial_capacity_width() == 0);
        REQUIRE(eager_executable.initial_capacity_width() == 3);

        // Each call starts new executors, so each one repeats the shots that
        // first reach a wider state.
        constexpr uint32_t kShots = 8;
        const size_t stride = lazy.num_visible_records;
        bool saw_one = false;
        for (uint32_t k = 0; k <= 3; ++k) {
            for (uint64_t seed = 0; seed < 40; ++seed) {
                CAPTURE(probabilities, k, seed);
                const sampling::SamplingResult grown =
                    sampling::sample_k(lazy_executable, kShots, k, seed);
                const sampling::SamplingResult eager =
                    sampling::sample_k(eager_executable, kShots, k, seed);
                REQUIRE(grown.measurements.size() == kShots * stride);
                REQUIRE(std::ranges::equal(grown.measurements, eager.measurements));
                saw_one |= std::ranges::count(grown.measurements, uint8_t{1}) != 0;
            }
        }
        REQUIRE(saw_one);
    }
}

TEST_CASE("Packed execution rejects a frame plan before sizing its storage",
          "[runtime_frame][sampling]") {
    // One rotation per coordinate raises the width bound to 40, far past what
    // 256 packed lanes could allocate.
    FrameProgram program;
    program.num_qubits = 40;
    for (uint32_t q = 0; q < program.num_qubits; ++q) {
        program.steps.push_back(rotate(uint64_t{1} << q, 0, 0.137));
    }
    const sampling::ExecutablePlan plan(build_frame_plan(program));
    REQUIRE(plan.initial_capacity_width() == 0);
    REQUIRE(plan.peak_active_width() == 40);
    REQUIRE_THROWS_AS(sampling::BatchExecutor(plan, 256), std::invalid_argument);
}

TEST_CASE("Shared frame probes read different row signs within one group",
          "[runtime_frame][sampling]") {
    // The first noise bit flips Z0 through the frame. The second flips the
    // probe's symbolic sign. Rotating about X1 gives <Z1> = cos(pi / 4).
    FrameProgram program{2, {0.5, 0.5}, {rotate(1, 0, 1.0, {}, {0}), rotate(2, 0, 0.25)}};
    SamplingPlan plan = build_frame_plan(program);
    const auto flip = AffineBool::symbol(SymbolId{0});
    const auto sign = AffineBool::symbol(SymbolId{1});
    plan.num_exp_vals = 1;
    plan.num_visible_records = 1;
    plan.actions.push_back({1, 1,
                            sampling::WriteFrameExpectationValue{FramePauli{{0}, {3}}, sign,
                                                                 sampling::ExpValSlot{0}}});
    plan.actions.push_back({1, 1, sampling::RecordClassical{flip ^ sign, RecordSlot{0}}});

    const sampling::ExecutablePlan executable(plan);
    const sampling::PreparedBatchNoise noise(executable, sampling::BatchNoiseMode::Dense);
    const sampling::EarlyPostselection checks(executable);
    constexpr uint32_t kShots = 129;
    sampling::SharingExecutor shared(executable, noise, checks, kShots, 1, true, nullptr,
                                     sampling::kDefaultSharedWorkerStateBudget,
                                     sampling::BatchOutputMode::Rows);
    shared.run_batch(seed_root_from_seed(42), 0, kShots);
    REQUIRE(shared.num_splits() == 0);
    REQUIRE(shared.peak_groups() == 1);
    uint32_t negative = 0;
    for (uint32_t lane = 0; lane < kShots; ++lane) {
        const bool flipped = shared.measurement(lane, 0);
        negative += flipped;
        REQUIRE_THAT(shared.exp_val(lane, 0),
                     Catch::Matchers::WithinAbs((flipped ? -1 : 1) / std::sqrt(2.0), 1e-12));
    }
    REQUIRE(negative > 0);
    REQUIRE(negative < kShots);
}

TEST_CASE("Expectation probes plan compact and sample across runtime frame lifecycles",
          "[runtime_frame][sampling]") {
    // Qubit 5 stays outside the frame: Z5 has X support in its current H-basis
    // coordinate (exact zero) while X5 is dormant Z there (sign-only +/-1).
    // Measuring X0*X1 fixes the first Bell pair without retiring the second;
    // the non-destructive Z0 probe must leave that stabilizer intact so the T
    // region on qubit 1 releases it before probing X0*X4, and measuring X2*X3
    // and X0*X4 retires the whole frame before the final probes.
    const std::string source =
        "H 0 2 5\n"
        "CX 0 1 2 3\n"
        "X_ERROR(0.3) 0\n"
        "X_ERROR(0.2) 2\n"
        "Z_ERROR(0.25) 5\n"
        "T 0 2\n"
        "T_DAG 1 3\n"
        "EXP_VAL Z5 X5 X0*X1 Z0\n"
        "MPP X0*X1\n"
        "EXP_VAL Z0\n"
        "CX 1 4\n"
        "X_ERROR(0.15) 1\n"
        "T 1\n"
        "T_DAG 4\n"
        "EXP_VAL X0*X4\n"
        "MPP X2*X3\n"
        "MPP X0*X4\n"
        "EXP_VAL X2*X3\n"
        "R_Z(0.3) 0\n"
        "EXP_VAL Z0\n"
        "M 0 1 2 4 5\n"
        "DETECTOR rec[-6]\n";
    const Circuit circuit = clifft::parse(source);
    const HirModule hir = clifft::trace(circuit);
    const SamplingPlan fixed = sampling::plan_sampling(hir);
    const SamplingPlan frame = sampling::plan_sampling(hir, {.runtime_frame = true});
    REQUIRE(frame.peak_active_width < fixed.peak_active_width);
    REQUIRE(frame.num_exp_vals == 8);
    REQUIRE(std::ranges::count_if(frame.actions, [](const PlannedAction& planned) {
                return std::holds_alternative<sampling::WriteFrameExpectationValue>(planned.action);
            }) >= 3);
    REQUIRE(std::ranges::count_if(frame.actions, [](const PlannedAction& planned) {
                return std::holds_alternative<sampling::ReleaseFrameCoordinate>(planned.action);
            }) == 1);
    REQUIRE(std::ranges::count_if(frame.actions, [](const PlannedAction& planned) {
                return std::holds_alternative<sampling::RetireFrame>(planned.action);
            }) == 1);
    require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                compute_exact_plan_distribution(frame));

    const sampling::ExecutablePlan executable(frame);
    REQUIRE(executable.inspect().find("FRAME_EXPECTATION ") != std::string::npos);

    for (const sampling::RecordOutputs omitted :
         {sampling::RecordOutputs::Measurements, sampling::RecordOutputs::Syndromes,
          sampling::RecordOutputs::None}) {
        const sampling::ExecutablePlan compact =
            executable.compact_outputs(sampling::SamplingOutputs{omitted}, false, true);
        REQUIRE(compact.num_exp_vals() == 0);
        REQUIRE(compact.inspect().find("EXPECTATION") == std::string::npos);
    }

    // Also check a frame rotation that promotes past initial_capacity_width
    // after an earlier frame expectation has already written its slot.
    const SamplingPlan growing = sampling::plan_sampling(
        clifft::trace(
            clifft::parse("H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nEXP_VAL X0*X1 Y0*X1\n"
                          "R_Z(0.37) 0\nEXP_VAL X0*X1 Z0\nM 0 1\n")),
        {.runtime_frame = true});
    const sampling::ExecutablePlan growing_exec(growing);
    const sampling::ExecutablePlan fixed_growing(sampling::plan_sampling(clifft::trace(
        clifft::parse("H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nEXP_VAL X0*X1 Y0*X1\n"
                      "R_Z(0.37) 0\nEXP_VAL X0*X1 Z0\nM 0 1\n"))));
    REQUIRE(growing_exec.initial_capacity_width() == 0);
    REQUIRE(growing_exec.peak_active_width() == 1);

    constexpr uint32_t kShots = 8000;
    const sampling::SamplingResult a = sampling::sample(fixed_growing, kShots, uint64_t{17});
    const sampling::SamplingResult b = sampling::sample(growing_exec, kShots, uint64_t{19});
    REQUIRE(b.exp_vals.size() == size_t{kShots} * 4);
    for (uint32_t col = 0; col < 4; ++col) {
        double sum_a = 0.0;
        double sum_b = 0.0;
        for (uint32_t shot = 0; shot < kShots; ++shot) {
            sum_a += a.exp_vals[size_t{shot} * 4 + col];
            sum_b += b.exp_vals[size_t{shot} * 4 + col];
        }
        CHECK_THAT(sum_b / kShots, Catch::Matchers::WithinAbs(sum_a / kShots, 0.05));
    }

    const sampling::SamplingResult k0_fixed = sampling::sample_k(fixed_growing, 64, 0, uint64_t{3});
    const sampling::SamplingResult k0_frame = sampling::sample_k(growing_exec, 64, 0, uint64_t{4});
    for (uint32_t col = 0; col < 4; ++col) {
        CHECK_THAT(k0_frame.exp_vals[col],
                   Catch::Matchers::WithinAbs(k0_fixed.exp_vals[col], 1e-12));
    }
}

TEST_CASE("T regions reduce across commuting conditioned Cliffords", "[runtime_frame][sampling]") {
    const auto count_rotations = [](const SamplingPlan& plan) {
        return static_cast<size_t>(std::ranges::count_if(plan.actions, [](const PlannedAction& a) {
            return std::holds_alternative<sampling::PromoteDormantRotation>(a.action) ||
                   std::holds_alternative<sampling::RotateActivePauli>(a.action) ||
                   std::holds_alternative<sampling::RotateFramePauli>(a.action);
        }));
    };

    const std::string interleaved = "H 0 5\nMX 1\nT 5\nCS rec[-1] 0\nT_DAG 5\nH 5\nM 0 5\n";
    const std::string reordered = "H 0 5\nMX 1\nT 5\nT_DAG 5\nCS rec[-1] 0\nH 5\nM 0 5\n";
    const Circuit interleaved_circuit = clifft::parse(interleaved);
    const Circuit reordered_circuit = clifft::parse(reordered);
    const SamplingPlan interleaved_plan =
        sampling::plan_sampling(clifft::trace(interleaved_circuit), {.runtime_frame = true});
    const SamplingPlan reordered_plan =
        sampling::plan_sampling(clifft::trace(reordered_circuit), {.runtime_frame = true});
    REQUIRE(interleaved_plan.peak_active_width == 0);
    REQUIRE(reordered_plan.peak_active_width == 0);
    REQUIRE(count_rotations(interleaved_plan) == 0);
    REQUIRE(count_rotations(reordered_plan) == 0);
    require_distributions_equal(compute_dense_circuit_distribution(interleaved_circuit),
                                compute_exact_plan_distribution(interleaved_plan));
    require_distributions_equal(compute_exact_plan_distribution(reordered_plan),
                                compute_exact_plan_distribution(interleaved_plan));

    struct ReductionCase {
        std::string name;
        std::string source;
        uint32_t expected_peak;
        size_t expected_rotations;
        bool expect_frame;
    };
    const std::vector<ReductionCase> cases = {
        // Same-qubit CS commutes with T/T_DAG, so the pair cancels before CS runs.
        {"same-qubit commuting CS", "H 0\nMX 1\nT 0\nCS rec[-1] 0\nT_DAG 0\nH 0\nM 0\n", 0, 0,
         true},
        // Multi-turn CH lowers to a quarter turn plus a trailing conditional Pauli
        // that anticommutes with the turn; both defer behind the T pair.
        {"disjoint multi-turn CH", "H 0 5\nMX 1\nT 5\nCH rec[-1] 0\nT_DAG 5\nH 5\nM 0 5\n", 0, 0,
         true},
        {"disjoint two-qubit CCX", "H 0 2 5\nMX 1\nT 5\nCCX rec[-1] 0 2\nT_DAG 5\nH 5\nM 0 2 5\n",
         0, 0, true},
        // Commuting multi-qubit CSPP defers; anticommuting CH on the T qubit flushes.
        {"commuting CSPP", "H 0 5\nMX 1\nT 5\nCSPP rec[-1] X0*Z5\nT_DAG 5\nH 5\nM 0 5\n", 0, 0,
         true},
        {"anticommuting CH flushes", "H 0 5\nMX 1\nT 5\nCH rec[-1] 5\nT_DAG 5\nH 5\nM 0 5\n", 1, 2,
         true},
        {"overlapping CH still lets a disjoint dependent T cancel",
         "H 2 5\nMX 1\nT 2\nT 5\nCH rec[-1] 2\nT_DAG 5\nH 2 5\nM 2 5\n", 1, 1, true},
        {"T anticommuting with a deferred CS flushes",
         "H 0 5\nMX 1\nT 5\nCS rec[-1] 0\nH 0\nT 0\nT_DAG 5\nH 5\nMX 0\nM 5\n", 2, 3, true},
        {"independent T behind a deferred gate keeps its partner in the next region",
         "H 0 1 2\nMX 3\nT 0\nCSPP rec[-1] Z2*Z3\nT 1\nT 3\nT_DAG 1\nH 0 1 3\nM 0 1 3\n", 2, 2,
         true},
        {"cancelling prefix stays separate from a third T that pairs later",
         "H 0 1\nMX 2\nT 0\nT_DAG 0\nCS_DAG rec[-1] 1\nT_DAG 0\nT_DAG 1\nT_DAG 0\nH 0 1\nM 0 1\n",
         1, 1, true},
        {"dependent T crosses when the prefix axis carries a dormant Z",
         "H 0 2\nCX 2 3\nMX 1\nT 3\nCS rec[-1] 0\nT_DAG 2\nH 2\nM 0 2 3\n", 0, 0, true},
        {"noisy equal-width prefix still reduces via boundary split",
         "H 0 1\nMX 2\nT 0\nX_ERROR(0.2) 0\nT_DAG 0\nT 0\nT_DAG 0\nCS rec[-1] 1\nT 0\nH 0\nM 0 1\n",
         1, 1, true},
        {"inert noise before an independent post-CS T stays stripped",
         "H 2\nH 1\nMY 3\nH 1\nCS_DAG rec[-1] 3\nTPP Y0*Z3\nT 0\nY_ERROR(0.15) 2\nCS !rec[-1] 1\n"
         "T_DAG 0\nT_DAG 2\nT_DAG 2\nM 0 1 2 3\n",
         2, 3, true},
        {"commuting CS then anticommuting CH flushes",
         "H 0 5\nMX 1\nT 5\nCS rec[-1] 0\nCH rec[-1] 5\nT_DAG 5\nH 5\nM 0 5\n", 2, 2, true},
        // Noise after the deferred CS must stay after CS (not be stripped as inert
        // before CS or flip CS's sign), while T 5 and T_DAG 5 still cancel.
        {"post-CS noise on the CS qubit stays after CS",
         "H 0 5\nMX 1\nT 5\nCS rec[-1] 0\nX_ERROR(0.35) 0\nT_DAG 5\nH 5\nMY 0\nM 5\n", 0, 0, true},
        // Noise after same-qubit CS flips T_DAG's sign into a conditional Clifford
        // while keeping active width 0 and leaving the post-CS fault after CS.
        {"same-qubit post-CS noise before T_DAG",
         "H 0\nMX 1\nT 0\nCS rec[-1] 0\nX_ERROR(0.35) 0\nT_DAG 0\nH 0\nMY 0\n", 0, 0, true},
        // Pre-CS and post-CS noise plus conditional Pauli feedback across a
        // cancelling Bell-pair T region.
        {"pre-CS and post-CS faults with Pauli feedback across a Bell T pair",
         "H 0 2\nCX 2 3\nMX 1\nT 2\nX_ERROR(0.25) 0\nX_ERROR(0.2) 2\nCS rec[-1] 0\n"
         "X_ERROR(0.3) 0\nCX rec[-1] 2\nT_DAG 3\nMY 0\nM 2 3\n",
         0, 0, true},
        // Constant-true control absorbs CS into the static frame with no runtime frame.
        {"constant-true CS defers without starting a frame",
         "X 1\nM 1\nH 0 5\nT 5\nCS rec[-1] 0\nX_ERROR(0.3) 0\nT_DAG 5\nH 5\nMY 0\nM 5\n", 0, 0,
         false},
        // Live frame already active before the T region.
        {"commuting CS during an already-live frame",
         "H 0 2 5\nMX 1\nCS rec[-1] 2\nT 5\nCS rec[-1] 0\nX_ERROR(0.3) 0\nT_DAG 5\nH 5\nMY 0\n"
         "M 2 5\n",
         0, 0, true},
    };

    for (const ReductionCase& test : cases) {
        DYNAMIC_SECTION(test.name) {
            const Circuit circuit = clifft::parse(test.source);
            const HirModule hir = clifft::trace(circuit);
            const SamplingPlan plan =
                sampling::plan_sampling(hir, {.retain_source_map = true, .runtime_frame = true});
            REQUIRE(plan.peak_active_width == test.expected_peak);
            REQUIRE(count_rotations(plan) == test.expected_rotations);
            REQUIRE((plan.frame_width != 0) == test.expect_frame);
            REQUIRE(plan.source_map.has_value());
            REQUIRE(plan.source_map->size() == plan.actions.size());
            // Validate ExecutablePlan construction as well as exact distribution.
            const sampling::ExecutablePlan executable(plan);
            REQUIRE(executable.peak_active_width() == test.expected_peak);
            require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                        compute_exact_plan_distribution(plan));
        }
    }

    SECTION("wide independent T layer behind a deferred CS stays cancellable") {
        std::string source = "MX 62\nH 0 1";
        for (uint32_t q = 2; q < 62; ++q) {
            source += " " + std::to_string(q);
        }
        source += "\nT 0\nCS rec[-1] 1\nT";
        for (uint32_t q = 2; q < 62; ++q) {
            source += " " + std::to_string(q);
        }
        source += "\nH 1\nT 1\nT_DAG";
        for (uint32_t q = 2; q < 62; ++q) {
            source += " " + std::to_string(q);
        }
        source += "\nM 1\n";
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
        REQUIRE(plan.peak_active_width == 2);
        REQUIRE(count_rotations(plan) == 2);
    }

    SECTION("wide cancelling prefix does not pull a later T layer across a conflicting CS") {
        constexpr uint32_t kData = 59;
        std::string q_list;
        for (uint32_t q = 2; q < kData + 2; ++q) {
            q_list += " " + std::to_string(q);
        }
        const std::string ctrl = std::to_string(kData + 2);
        // Two T layers on Q reduce to S before CS; the third T layer on Q must
        // stay open after CS so it cancels with T_DAG(Q) across H 1; T 1.
        const std::string source = "MX " + ctrl + "\nH" + q_list + "\nT" + q_list + "\nT" + q_list +
                                   "\nCS rec[-1] 1\nT" + q_list + "\nH 1\nT 1\nT_DAG" + q_list +
                                   "\nM 1\n";
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
        REQUIRE(plan.peak_active_width == 1);
        REQUIRE(count_rotations(plan) == 1);

        // Even when a separate T 0 cancels across CS, merging Q's third layer
        // would widen the core past the prefix's width-1 core, so it splits.
        const std::string hybrid = "MX " + ctrl + "\nH 0" + q_list + "\nT 0\nT" + q_list + "\nT" +
                                   q_list + "\nCS rec[-1] 1\nT_DAG 0\nT" + q_list +
                                   "\nH 1\nT 1\nT_DAG" + q_list + "\nM 0 1\n";
        const SamplingPlan hybrid_plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(hybrid)), {.runtime_frame = true});
        REQUIRE(hybrid_plan.peak_active_width == 2);
        REQUIRE(count_rotations(hybrid_plan) <= 3);
    }

    SECTION("repeated declining regions across conditioned Cliffords replay in one pass") {
        const std::string source =
            "H 0\nT 0\nMX 2\nX_ERROR(0.1) 0\nREPEAT 1024 {\n  T 0\n  CS rec[-1] 1\n}\nM 0\n";
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
        REQUIRE(plan.peak_active_width == 1);
        REQUIRE(count_rotations(plan) == 1025);
    }

    SECTION("independent cancelling halves across a CS do not exceed the axis limit") {
        constexpr uint32_t kData = 2049;
        std::string source = "MX " + std::to_string(kData) + "\nH";
        for (uint32_t q = 0; q < kData; ++q) {
            source += " " + std::to_string(q);
        }
        source += "\n";
        for (uint32_t q = 0; q < 1024; ++q) {
            source += "T " + std::to_string(q) + "\nT_DAG " + std::to_string(q) + "\n";
        }
        source += "CS rec[-1] 0\n";
        for (uint32_t q = 1024; q < kData; ++q) {
            source += "T " + std::to_string(q) + "\nT_DAG " + std::to_string(q) + "\n";
        }
        source += "M 0\n";
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(clifft::parse(source)), {.runtime_frame = true});
        REQUIRE(plan.peak_active_width == 0);
        REQUIRE(count_rotations(plan) == 0);
    }

    SECTION("equal-width merged prefix retains cancellations with and without noise") {
        for (bool noisy : {false, true}) {
            CAPTURE(noisy);
            std::string source = "MX 8\nH 0 1 2 3 4 5 6 7\n";
            for (int r = 0; r < 15; ++r) {
                if (noisy && r == 3) {
                    source += "X_ERROR(0.1) 0\n";
                }
                source += "T 0 1 2 3 4 5 6 7\nT_DAG 0 1 2 3 4 5 6 7\n";
            }
            source += "CS rec[-1] 0\nT 0 1 2 3 4 5 6 7\nH 0 1 2 3 4 5 6 7\nM 0 1 2 3 4 5 6 7\n";
            const SamplingPlan plan = sampling::plan_sampling(clifft::trace(clifft::parse(source)),
                                                              {.runtime_frame = true});
            REQUIRE(plan.peak_active_width == 8);
            REQUIRE(count_rotations(plan) == 8);
            if (!noisy) {
                const sampling::ExecutablePlan executable(plan);
                REQUIRE(executable.num_actions() <= 18);
            }
        }
    }

    SECTION("inert Z noise before an independent post-CS rotation keeps zero sign") {
        const SamplingPlan plan = sampling::plan_sampling(
            clifft::trace(clifft::parse(
                "H 0 5\nMX 1\nT 5\nCS rec[-1] 0\nZ_ERROR(0.1) 7\nH 7\nT 7\nM 0 5 7\n")),
            {.runtime_frame = true});
        for (const PlannedAction& planned : plan.actions) {
            if (const auto* promote =
                    std::get_if<sampling::PromoteDormantRotation>(&planned.action)) {
                REQUIRE(promote->sign.terms().empty());
            } else if (const auto* rot = std::get_if<sampling::RotateFramePauli>(&planned.action)) {
                REQUIRE(rot->sign.terms().empty());
            }
        }
    }

    // Randomized check interleaving T gates, conditioned Cliffords, Pauli
    // feedback, and Pauli noise against the dense oracle.
    Xoshiro256PlusPlus rng(0x5EED1234ULL);
    const auto below = [&](uint32_t bound) {
        return static_cast<uint32_t>(rng.next_double() * bound);
    };
    const char* clifford_gates[] = {"CS", "CS_DAG", "CH", "CSQRT_X"};
    const char* noise_gates[] = {"X_ERROR(0.25)", "Z_ERROR(0.25)"};
    for (uint32_t trial = 0; trial < 40; ++trial) {
        std::string source = "H 0 1 2 3\nCX 1 2\nM 0\n";
        uint32_t num_noise = 0;
        const uint32_t steps = 8 + below(8);
        for (uint32_t s = 0; s < steps; ++s) {
            const uint32_t q = 1 + below(3);
            const uint32_t kind = below(6);
            if (kind <= 2) {
                source += (below(2) == 0 ? "T " : "T_DAG ") + std::to_string(q) + "\n";
            } else if (kind == 3) {
                source += std::string(clifford_gates[below(4)]) +
                          (below(2) == 0 ? " rec[-1] " : " !rec[-1] ") + std::to_string(q) + "\n";
            } else if (kind == 4) {
                source += std::string(below(2) == 0 ? "CX rec[-1] " : "CZ rec[-1] ") +
                          std::to_string(q) + "\n";
            } else if (num_noise < 3) {
                source += std::string(noise_gates[below(2)]) + " " + std::to_string(q) + "\n";
                ++num_noise;
            }
        }
        source += "H 1 2 3\nM 1 2 3\n";
        CAPTURE(trial, source);
        const Circuit circuit = clifft::parse(source);
        const SamplingPlan plan =
            sampling::plan_sampling(clifft::trace(circuit), {.runtime_frame = true});
        require_distributions_equal(compute_dense_circuit_distribution(circuit),
                                    compute_exact_plan_distribution(plan));
    }
}

}  // namespace clifft::test
