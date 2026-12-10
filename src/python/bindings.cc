#include "clifft/api/program.h"
#include "clifft/api/reference_syndrome.h"
#include "clifft/api/sampler.h"
#include "clifft/api/sampling_preparation.h"
#include "clifft/circuit/circuit.h"
#include "clifft/circuit/gate_data.h"
#include "clifft/circuit/parser.h"
#include "clifft/circuit/qasm2_parser.h"
#include "clifft/frontend/frontend.h"
#include "clifft/noncomp/fixed.h"
#include "clifft/noncomp/level.h"
#include "clifft/noncomp/model.h"
#include "clifft/noncomp/policy.h"
#include "clifft/noncomp/program.h"
#include "clifft/noncomp/sample.h"
#include "clifft/optimizer/active_width_analysis.h"
#include "clifft/optimizer/active_width_schedule_pass.h"
#include "clifft/optimizer/drop_non_unitary_pass.h"
#include "clifft/optimizer/hir_pass_manager.h"
#include "clifft/optimizer/pass_factory.h"
#include "clifft/optimizer/pass_registry.h"
#include "clifft/optimizer/peephole.h"
#include "clifft/optimizer/phase_polynomial_pass.h"
#include "clifft/optimizer/remove_noise_pass.h"
#include "clifft/optimizer/rotation_simplification_pass.h"
#include "clifft/optimizer/statevector_squeeze_pass.h"
#include "clifft/sampling/executor.h"
#include "clifft/sampling/planner.h"
#include "clifft/sampling/sampler.h"
#include "clifft/sampling/state_queries.h"
#include "clifft/util/config.h"
#include "clifft/util/hir_introspection.h"
#include "clifft/util/numeric.h"
#include "clifft/util/runtime_isa.h"
#include "clifft/util/version.h"

#include <array>
#include <cassert>
#include <limits>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <span>
#include <stdexcept>
#include <tuple>
#include <variant>

namespace nb = nanobind;

namespace {

using ThreadOption = std::variant<int64_t, std::string>;
using BatchOption = ThreadOption;
using RecordOption = std::variant<bool, std::string>;
using BoolOrAutoOption = RecordOption;
using NoisePreparationOption = std::variant<clifft::sampling::BatchNoiseMode, std::string>;
using ExecutionOption = std::variant<std::string, clifft::sampling::SamplingExecution>;

clifft::sampling::SamplingOutputs parse_record_option(const RecordOption& option,
                                                      bool bit_packed = false) {
    using clifft::sampling::RecordOutputs;
    if (const auto* keep = std::get_if<bool>(&option)) {
        return {*keep ? RecordOutputs::All : RecordOutputs::None, bit_packed};
    }
    const auto& name = std::get<std::string>(option);
    if (name == "all") {
        return {RecordOutputs::All, bit_packed};
    }
    if (name == "syndromes") {
        return {RecordOutputs::Syndromes, bit_packed};
    }
    if (name == "measurements") {
        return {RecordOutputs::Measurements, bit_packed};
    }
    throw std::invalid_argument(
        "keep_records must be a bool, 'all', 'syndromes', or 'measurements'");
}

RecordOption resolved_record_option(clifft::sampling::RecordOutputs records) {
    using clifft::sampling::RecordOutputs;
    switch (records) {
        case RecordOutputs::None:
            return false;
        case RecordOutputs::All:
            return std::string{"all"};
        case RecordOutputs::Syndromes:
            return std::string{"syndromes"};
        case RecordOutputs::Measurements:
            return std::string{"measurements"};
    }
    return false;
}

const char* sampling_executor_name(clifft::sampling::SamplingExecutor executor) {
    switch (executor) {
        case clifft::sampling::SamplingExecutor::Scalar:
            return "scalar";
        case clifft::sampling::SamplingExecutor::Packed:
            return "packed";
        case clifft::sampling::SamplingExecutor::Shared:
            return "shared";
    }
    return "unknown";
}

std::optional<bool> parse_bool_or_auto_option(const BoolOrAutoOption& option, const char* field) {
    if (const auto* value = std::get_if<bool>(&option)) {
        return *value;
    }
    if (std::get<std::string>(option) == "auto") {
        return std::nullopt;
    }
    throw std::invalid_argument(std::string(field) + " must be a bool or 'auto'");
}

// Inspection view of an immutable executable. Python bindings keep the owning
// Program alive while the view refers to its plan and selection diagnostics.
struct PyPlanView {
    const clifft::sampling::ExecutablePlan* plan;
    bool reconstruction_selected;
    std::string fallback_reason;
};

std::optional<uint32_t> parse_positive_uint32_option(
    const ThreadOption& option, const char* field,
    const char* choices = "a positive integer or 'auto'") {
    if (const auto* name = std::get_if<std::string>(&option)) {
        if (*name == "auto") {
            return std::nullopt;
        }
        throw std::invalid_argument(std::string(field) + " must be " + choices);
    }
    const int64_t count = std::get<int64_t>(option);
    if (count <= 0 || static_cast<uint64_t>(count) > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument(std::string(field) + " must be " + choices);
    }
    return static_cast<uint32_t>(count);
}

uint32_t parse_thread_option(const ThreadOption& option) {
    // The C++ scheduling API predates this parser and uses zero as its
    // internal request for automatic hardware concurrency.
    return parse_positive_uint32_option(option, "threads").value_or(0);
}

struct ParsedBatchOption {
    std::optional<uint32_t> batch_size;
    std::optional<double> tuning_budget_seconds;
};

ParsedBatchOption parse_batch_option(const BatchOption& option, std::optional<double> budget) {
    if (const auto* name = std::get_if<std::string>(&option); name != nullptr && *name == "tune") {
        const double seconds = budget.value_or(clifft::sampling::kDefaultBatchTuningBudgetSeconds);
        if (!clifft::is_finite_non_negative(seconds)) {
            throw std::invalid_argument("tuning_budget_seconds must be finite and non-negative");
        }
        return {std::nullopt, seconds};
    }
    if (budget.has_value()) {
        throw std::invalid_argument("tuning_budget_seconds requires batch_size='tune'");
    }
    return {
        parse_positive_uint32_option(option, "batch_size", "a positive integer, 'auto', or 'tune'"),
        std::nullopt};
}

// The standard samplers calibrate through execution='tune'.
std::optional<uint32_t> parse_batch_size(const BatchOption& option) {
    if (const auto* name = std::get_if<std::string>(&option); name != nullptr && *name == "tune") {
        throw std::invalid_argument(
            "batch_size='tune' is no longer accepted; pass execution='tune' instead");
    }
    return parse_positive_uint32_option(option, "batch_size", "a positive integer or 'auto'");
}

void warn_if_batch_tuning_inconclusive(
    const std::optional<clifft::sampling::BatchTuningReport>& report) {
    if (report.has_value() && report->stop_reason == "output_budget") {
        if (PyErr_WarnEx(PyExc_RuntimeWarning,
                         "Batch tuning cannot fit a baseline probe within the output memory "
                         "budget; using auto.",
                         1) < 0) {
            throw nb::python_error();
        }
    }
    if (report.has_value() && !report->sufficient_measurements &&
        (report->stop_reason == "budget_exhausted" ||
         report->stop_reason == "insufficient_measurements")) {
        if (PyErr_WarnEx(PyExc_RuntimeWarning,
                         "Insufficient timing data to compare configurations; using auto. "
                         "Increase tuning_budget_seconds to allow more calibration.",
                         1) < 0) {
            throw nb::python_error();
        }
    }
}

std::optional<clifft::sampling::ThreadLayout> parse_thread_layout(
    const std::optional<std::tuple<int64_t, int64_t>>& option,
    std::optional<int64_t> min_active_width) {
    if (!option.has_value()) {
        if (min_active_width.has_value()) {
            throw std::invalid_argument(
                "intra_shot_min_active_width requires an explicit thread_layout");
        }
        return std::nullopt;
    }
    const auto [shot_workers, intra_shot_workers] = *option;
    if (shot_workers <= 0 || intra_shot_workers <= 0 ||
        static_cast<uint64_t>(shot_workers) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(intra_shot_workers) > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("thread_layout must contain two positive worker counts");
    }
    if (min_active_width.has_value() &&
        (*min_active_width < 0 ||
         static_cast<uint64_t>(*min_active_width) > std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument("intra_shot_min_active_width must be non-negative");
    }
    return clifft::sampling::ThreadLayout{
        .shot_workers = static_cast<uint32_t>(shot_workers),
        .intra_shot_workers = static_cast<uint32_t>(intra_shot_workers),
        .intra_shot_min_active_width = min_active_width.has_value()
                                           ? static_cast<uint32_t>(*min_active_width)
                                           : clifft::kDefaultIntraShotMinActiveWidth};
}

clifft::SamplingOptions parse_sampling_options(
    const ThreadOption& thread_option,
    const std::optional<std::tuple<int64_t, int64_t>>& thread_layout_option,
    std::optional<int64_t> intra_shot_min_active_width, const BatchOption& batch_option,
    std::optional<double> tuning_budget_seconds, const BoolOrAutoOption& sharing_option,
    const BoolOrAutoOption& group_by_noise_option,
    const NoisePreparationOption& noise_preparation_option, int64_t max_worker_state_bytes,
    const ExecutionOption& execution) {
    const uint32_t threads = parse_thread_option(thread_option);
    if (max_worker_state_bytes <= 0) {
        throw std::invalid_argument("max_worker_state_bytes must be positive");
    }
    const auto batch_size = parse_batch_size(batch_option);
    if (const auto* recorded = std::get_if<clifft::sampling::SamplingExecution>(&execution)) {
        // A recorded execution carries every setting below, so naming one of
        // them as well would leave two answers.
        const auto is_auto = [](const auto& option) {
            const auto* name = std::get_if<std::string>(&option);
            return name != nullptr && *name == "auto";
        };
        auto options = clifft::replay_options(*recorded);
        const auto state_bytes = static_cast<uint64_t>(max_worker_state_bytes);
        const bool default_state_bytes =
            state_bytes == clifft::sampling::kDefaultSharedWorkerStateBudget;
        if (thread_layout_option || tuning_budget_seconds || batch_size ||
            !is_auto(sharing_option) || !is_auto(group_by_noise_option) ||
            !is_auto(noise_preparation_option) ||
            (recorded->max_worker_state_bytes && !default_state_bytes &&
             state_bytes != *recorded->max_worker_state_bytes)) {
            throw std::invalid_argument(
                "a recorded execution replaces thread_layout, batch_size, tuning_budget_seconds, "
                "sharing, group_by_noise, noise_preparation, and max_worker_state_bytes; leave "
                "them at their defaults");
        }
        // An execution that kept no shared states records no bound for them.
        if (!recorded->max_worker_state_bytes) {
            options.max_worker_state_bytes = state_bytes;
        }
        options.threads = threads;
        std::optional<std::tuple<int64_t, int64_t>> workers;
        if (options.thread_layout) {
            workers.emplace(options.thread_layout->shot_workers,
                            options.thread_layout->intra_shot_workers);
        }
        options.thread_layout = parse_thread_layout(workers, intra_shot_min_active_width);
        return options;
    }
    const auto& mode = std::get<std::string>(execution);
    if (mode != "auto" && mode != "tune") {
        throw std::invalid_argument("execution must be 'auto', 'tune', or a SamplingExecution");
    }
    if (mode == "auto" && tuning_budget_seconds) {
        throw std::invalid_argument("tuning_budget_seconds requires execution='tune'");
    }
    std::optional<double> tuning_budget;
    if (mode == "tune") {
        tuning_budget =
            tuning_budget_seconds.value_or(clifft::sampling::kDefaultBatchTuningBudgetSeconds);
    }
    const auto thread_layout =
        parse_thread_layout(thread_layout_option, intra_shot_min_active_width);
    const auto sharing = parse_bool_or_auto_option(sharing_option, "sharing");
    const auto group_by_noise = parse_bool_or_auto_option(group_by_noise_option, "group_by_noise");
    std::optional<clifft::sampling::BatchNoiseMode> noise_preparation;
    if (const auto* mode =
            std::get_if<clifft::sampling::BatchNoiseMode>(&noise_preparation_option)) {
        noise_preparation = *mode;
    } else if (std::get<std::string>(noise_preparation_option) != "auto") {
        throw std::invalid_argument("noise_preparation must be a NoisePreparation or 'auto'");
    }
    return {
        .threads = threads,
        .thread_layout = thread_layout,
        .batch_size = batch_size,
        .tuning_budget_seconds = tuning_budget,
        .sharing = sharing,
        .group_by_noise = group_by_noise,
        .noise_preparation = noise_preparation,
        .max_worker_state_bytes = static_cast<uint64_t>(max_worker_state_bytes),
    };
}

// Fixed-fault sampling takes the thread and batch controls alone, and runs on
// the scalar and packed executors only.
clifft::SamplingOptions parse_fixed_fault_options(
    const ThreadOption& thread_option,
    const std::optional<std::tuple<int64_t, int64_t>>& thread_layout_option,
    std::optional<int64_t> intra_shot_min_active_width, const BatchOption& batch_option,
    std::optional<double> tuning_budget_seconds, const ExecutionOption& execution) {
    const BoolOrAutoOption automatic{std::string{"auto"}};
    auto options = parse_sampling_options(
        thread_option, thread_layout_option, intra_shot_min_active_width, batch_option,
        tuning_budget_seconds, automatic, automatic, NoisePreparationOption{std::string{"auto"}},
        static_cast<int64_t>(clifft::sampling::kDefaultSharedWorkerStateBudget), execution);
    if (options.sharing == true) {
        throw std::invalid_argument("fixed-fault sampling cannot repeat a shared execution");
    }
    return options;
}

// Zero-copy transfer: move a std::vector into a numpy array via capsule ownership.
// Uses unique_ptr for exception safety: if capsule construction throws,
// the vector is automatically freed. Ownership transfers to the capsule
// via release() only after the capsule is successfully constructed.
template <typename T>
nb::ndarray<nb::numpy, T, nb::c_contig> vec_to_numpy(std::vector<T> vec,
                                                     std::initializer_list<size_t> shape) {
    auto owner_ptr = std::make_unique<std::vector<T>>(std::move(vec));
    T* data = owner_ptr->data();
    nb::capsule owner(owner_ptr.release(),
                      [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T, nb::c_contig>(data, shape, owner);
}

struct PreparedCircuit {
    clifft::HirModule hir;
    bool unoptimized = false;
};

PreparedCircuit prepare_circuit_for_lowering(
    const clifft::Circuit& circuit, std::span<const uint8_t> postselection_mask,
    bool normalize_syndromes, clifft::HirPassManager* hir_passes,
    std::vector<uint8_t>& expected_detectors, std::vector<uint8_t>& expected_observables,
    bool allow_reconstruction = false, bool runtime_frame = false) {
    if (normalize_syndromes && (!expected_detectors.empty() || !expected_observables.empty())) {
        throw std::invalid_argument(
            "Cannot provide expected parities when normalize_syndromes=True");
    }
    if (hir_passes != nullptr && !hir_passes->preserves_sampling_distribution()) {
        throw std::invalid_argument(
            "hir_passes contains a pass that changes the sampling distribution; "
            "compile() runs optimization passes only. Run the pass on the traced HIR "
            "and call lower() instead");
    }
    clifft::HirModule hir = clifft::trace(circuit);
    const clifft::Circuit* reconstruction_source = allow_reconstruction ? &circuit : nullptr;
    const bool has_postselection =
        std::ranges::any_of(postselection_mask, [](uint8_t flag) { return flag != 0; });
    const bool reference_before_passes = normalize_syndromes && has_postselection;
    if (reference_before_passes) {
        // hir is still the untouched trace of circuit, so a frame reference
        // can plan from it without re-tracing.
        auto reference = clifft::compute_reference_syndrome(hir, reconstruction_source, {},
                                                            runtime_frame, nullptr);
        expected_detectors = std::move(reference.detectors);
        expected_observables = std::move(reference.observables);
    }
    hir.postselection.mask.assign(postselection_mask.begin(), postselection_mask.end());
    hir.postselection.expected_detectors = expected_detectors;
    hir.postselection.expected_observables = expected_observables;
    // Only a frame plan applies a conditioned gate other than a Pauli, so
    // compile() builds no ordinary plan for hir_passes to optimize.
    const bool frame_plan_only = runtime_frame && hir.has_conditioned_gate();
    const bool passes_ran = hir_passes != nullptr && !frame_plan_only;
    if (passes_ran) {
        hir_passes->run(hir);
    }
    if (normalize_syndromes && !reference_before_passes) {
        // Re-trace from circuit for a frame reference only if HIR passes
        // modified hir; otherwise hir is already the untouched trace.
        const clifft::Circuit* frame_source = runtime_frame && passes_ran ? &circuit : nullptr;
        auto reference = clifft::compute_reference_syndrome(hir, reconstruction_source, {},
                                                            runtime_frame, frame_source);
        expected_detectors = std::move(reference.detectors);
        expected_observables = std::move(reference.observables);
        hir.postselection.expected_detectors = expected_detectors;
        hir.postselection.expected_observables = expected_observables;
    }
    return {std::move(hir), !passes_ran};
}

clifft::HirModule prepare_hir_for_lowering(const std::string& stim_text,
                                           std::span<const uint8_t> postselection_mask,
                                           bool normalize_syndromes,
                                           clifft::HirPassManager* hir_passes,
                                           std::vector<uint8_t>& expected_detectors,
                                           std::vector<uint8_t>& expected_observables) {
    return prepare_circuit_for_lowering(clifft::parse(stim_text), postselection_mask,
                                        normalize_syndromes, hir_passes, expected_detectors,
                                        expected_observables)
        .hir;
}

// Lower-case names for active_width_trace()'s per-op 'effects' list. Python
// tooling consumes these as plain strings rather than an enum, so this
// mapping -- not clifft::WidthEffect's own C++ identifiers -- is what that
// output format actually commits to.
const char* width_effect_to_str(clifft::WidthEffect effect) {
    switch (effect) {
        case clifft::WidthEffect::None:
            return "none";
        case clifft::WidthEffect::RotationStabilizer:
            return "rotation_stabilizer";
        case clifft::WidthEffect::RotationNeutral:
            return "rotation_neutral";
        case clifft::WidthEffect::RotationPromote:
            return "rotation_promote";
        case clifft::WidthEffect::MeasureClassical:
            return "measure_classical";
        case clifft::WidthEffect::MeasureDormantRandom:
            return "measure_dormant_random";
        case clifft::WidthEffect::MeasureActive:
            return "measure_active";
        case clifft::WidthEffect::InstrumentClassical:
            return "instrument_classical";
        case clifft::WidthEffect::InstrumentActive:
            return "instrument_active";
        case clifft::WidthEffect::InstrumentActivate:
            return "instrument_activate";
        case clifft::WidthEffect::InstrumentDormantTrap:
            return "instrument_dormant_trap";
        case clifft::WidthEffect::ConditionalClifford:
            return "conditional_clifford";
    }
    return "unknown";
}

// All retained arrays own their native vectors; omitted arrays retain the
// circuit's declared column width and zero-column outputs retain the row count.
template <typename Result>
nb::object sampling_result_to_python(Result result, const clifft::Program& program, size_t rows,
                                     clifft::sampling::SamplingOutputs outputs) {
    warn_if_batch_tuning_inconclusive(result.batch_tuning);
    const auto bits = [&](std::vector<uint8_t> values, size_t columns, bool retained) {
        return vec_to_numpy(std::move(values),
                            {retained || columns == 0 ? rows : 0, outputs.stride(columns)});
    };
    auto measurements =
        bits(std::move(result.measurements), program.num_visible_records(), outputs.measurements());
    auto detectors =
        bits(std::move(result.detectors), program.num_detectors(), outputs.syndromes());
    auto observables =
        bits(std::move(result.observables), program.num_observables(), outputs.syndromes());
    auto expectations = vec_to_numpy(
        std::move(result.exp_vals),
        {outputs.expectations() || program.num_exp_vals() == 0 ? rows : 0, program.num_exp_vals()});
    nb::object total = nb::none(), passed = nb::none(), errors = nb::none(), ones = nb::none();
    if constexpr (std::is_same_v<Result, clifft::sampling::SamplingSurvivorResult>) {
        total = nb::cast(result.total_shots);
        passed = nb::cast(result.passed_shots);
        errors = nb::cast(result.logical_errors);
        const size_t columns = result.observable_ones.size();
        ones = nb::cast(vec_to_numpy(std::move(result.observable_ones), {columns}));
    }
    return nb::module_::import_("clifft._sample_result")
        .attr("SampleResult")(measurements, detectors, observables, total, passed, errors, ones,
                              expectations, nb::cast(std::move(result.batch_tuning)),
                              nb::arg("retained_shots") = rows,
                              nb::arg("bit_packed") = outputs.bit_packed,
                              nb::arg("execution") = nb::cast(result.execution));
}

}  // namespace

nb::tuple noncomp_sample_to_python(clifft::NonComputationalSample r, uint32_t shots,
                                   bool require_final_status = true) {
    assert((!require_final_status ||
            r.final_status.size() == static_cast<size_t>(shots) * r.num_qubits) &&
           "the public sampler requires a full final-status array");
    // These values match Python's QubitStatus enum, including the distinct
    // leaked substates.
    std::vector<uint8_t> status(r.final_status.size());
    for (size_t i = 0; i < r.final_status.size(); ++i) {
        status[i] = static_cast<uint8_t>(r.final_status[i]);
    }
    auto meas = vec_to_numpy(std::move(r.measurements), {shots, r.num_measurements});
    auto det = vec_to_numpy(std::move(r.detectors), {shots, r.num_detectors});
    auto obs = vec_to_numpy(std::move(r.observables), {shots, r.num_observables});
    nb::object fs = nb::none();
    if (require_final_status || !status.empty()) {
        fs = nb::cast(vec_to_numpy(std::move(status), {shots, r.num_qubits}));
    }
    auto her = vec_to_numpy(std::move(r.heralds), {shots, r.num_measurements});
    return nb::make_tuple(meas, det, obs, fs, her, r.num_qubits, r.num_measurements,
                          r.num_detectors, r.num_observables);
}

// Noncomputational (leakage/loss) bindings. Raw spec-builder + sampler entry
// points; the ergonomic surface (Model, Classifier, sample) lives in the
// clifft.noncomp Python wrapper. The model is an opaque handle.
void register_noncomp(nb::module_& m) {
    nb::class_<clifft::NonComputationalModel>(m, "_NonComputationalModel");

    nb::class_<clifft::NonComputationalProgram>(m, "_NonComputationalProgram")
        .def_prop_ro("strategy",
                     [](const clifft::NonComputationalProgram& program) {
                         return clifft::noncomputational_execution_name(program.strategy());
                     })
        .def("explain", &clifft::NonComputationalProgram::explain)
        .def(
            "sample",
            [](const clifft::NonComputationalProgram& program, uint32_t shots,
               std::optional<uint64_t> seed, const ThreadOption& threads,
               const BatchOption& batch_size, bool collect_stats,
               std::optional<double> tuning_budget_seconds) {
                const uint32_t thread_count = parse_thread_option(threads);
                const auto [capacity, tuning_budget] =
                    parse_batch_option(batch_size, tuning_budget_seconds);
                clifft::NonComputationalSample result;
                {
                    nb::gil_scoped_release release;
                    result = program.sample(shots, seed, thread_count, capacity, collect_stats,
                                            tuning_budget);
                }
                warn_if_batch_tuning_inconclusive(result.batch_tuning);
                nb::object tuning = nb::cast(std::move(result.batch_tuning));
                nb::object report = nb::none();
                if (result.stats) {
                    const auto& stats = *result.stats;
                    nb::dict fields;
                    fields["strategy"] =
                        clifft::noncomputational_execution_name(program.strategy());
                    fields["fallback_reason"] =
                        program.rejection()
                            ? nb::cast(clifft::fixed_rejection_name(program.rejection()->reason))
                            : nb::none();
                    fields["preparation_compilations"] = stats.preparation_compilations;
                    fields["initial_compilations"] = stats.initial_compilations;
                    fields["continuation_compilations"] = stats.continuation_compilations;
                    fields["fixed_shots"] = stats.fixed_shots;
                    fields["trajectory_shots"] = stats.trajectory_shots;
                    fields["online_shots"] = stats.online_shots;
                    fields["online_state_growths"] = stats.online_state_growths;
                    fields["scalar_shots"] = stats.scalar_shots;
                    fields["packed_shots"] = stats.packed_shots;
                    fields["packed_classical_shots"] = stats.packed_classical_shots;
                    fields["packed_batches"] = stats.packed_batches;
                    fields["batch_size"] = stats.batch_size;
                    fields["workers"] = stats.workers;
                    fields["packed_worker_bytes"] = stats.packed_worker_bytes;
                    fields["peak_active_width"] = stats.peak_active_width;
                    fields["preparation_seconds"] = stats.preparation_seconds;
                    fields["sampling_seconds"] = stats.sampling_seconds;
                    report = std::move(fields);
                }
                return nb::make_tuple(noncomp_sample_to_python(std::move(result), shots,
                                                               program.returns_final_status()),
                                      report, tuning);
            },
            nb::arg("shots"), nb::arg("seed") = nb::none(),
            nb::arg("threads") = ThreadOption{int64_t{1}}, nb::kw_only(),
            nb::arg("batch_size") = BatchOption{std::string{"auto"}},
            nb::arg("collect_stats") = false, nb::arg("tuning_budget_seconds") = nb::none());
    m.def(
        "_compile_noncomputational",
        [](const clifft::Circuit& circuit, const clifft::NonComputationalModel& model,
           bool final_status, const std::string& execution,
           std::optional<uint32_t> max_active_width) {
            clifft::NonComputationalExecution strategy;
            if (execution == "auto") {
                strategy = clifft::NonComputationalExecution::Auto;
            } else if (execution == "fixed") {
                strategy = clifft::NonComputationalExecution::Fixed;
            } else if (execution == "trajectory") {
                strategy = clifft::NonComputationalExecution::Trajectory;
            } else if (execution == "online") {
                strategy = clifft::NonComputationalExecution::Online;
            } else {
                throw std::invalid_argument(
                    "execution must be 'auto', 'fixed', 'trajectory', or 'online'");
            }
            nb::gil_scoped_release release;
            return clifft::NonComputationalProgram(
                circuit, model, strategy,
                {.final_status = final_status, .max_active_width = max_active_width});
        },
        nb::arg("circuit"), nb::arg("model"), nb::arg("final_status") = false,
        nb::arg("execution") = "auto", nb::arg("max_active_width") = nb::none());

    // Internal entry point for distributional validation and benchmarks. The
    // direct fixed binding also exposes compiler-internal metrics.
    nb::class_<clifft::FixedNonComputationalProgram>(m, "_FixedNonComputationalProgram")
        .def(
            "sample",
            [](const clifft::FixedNonComputationalProgram& program, uint32_t shots,
               std::optional<uint64_t> seed, uint32_t threads, const BatchOption& batch_size) {
                const auto capacity = parse_positive_uint32_option(batch_size, "batch_size");
                clifft::FixedNonComputationalResult result;
                {
                    nb::gil_scoped_release release;
                    result = program.sample(shots, seed, threads, capacity);
                }
                const auto& metrics = result.metrics;
                nb::dict stats;
                stats["batch_size"] = metrics.batch_size;
                stats["workers"] = metrics.workers;
                stats["scalar_shots"] = metrics.scalar_shots;
                stats["packed_shots"] = metrics.packed_shots;
                stats["packed_classical_shots"] = metrics.packed_classical_shots;
                stats["packed_batches"] = metrics.packed_batches;
                stats["packed_worker_bytes"] = metrics.packed_worker_bytes;
                return nb::make_tuple(noncomp_sample_to_python(std::move(result.output), shots,
                                                               program.returns_final_status()),
                                      stats);
            },
            nb::arg("shots"), nb::arg("seed") = nb::none(), nb::arg("threads") = 1, nb::kw_only(),
            nb::arg("batch_size") = BatchOption{std::string{"auto"}})
        .def_prop_ro("metrics", [](const clifft::FixedNonComputationalProgram& program) {
            const auto& metrics = program.metrics();
            nb::dict result;
            result["preparation_compilations"] = metrics.preparation_compilations;
            result["peak_active_width"] = metrics.peak_active_width;
            result["quantum_noise_inputs"] = metrics.quantum_noise_inputs;
            result["readout_inputs"] = metrics.readout_inputs;
            result["packed_noise_carriers"] = metrics.packed_noise_carriers;
            result["classical_workspace_bytes"] = metrics.classical_workspace_bytes;
            return result;
        });
    m.def(
        "_prepare_noncomputational_fixed",
        [](const clifft::Circuit& circuit, const clifft::NonComputationalModel& model,
           bool final_status, std::optional<uint32_t> max_active_width,
           bool runtime_frame) -> nb::object {
            auto result = [&] {
                nb::gil_scoped_release release;
                return clifft::prepare_fixed_noncomputational(
                    clifft::PreparedNonComputationalRequest(circuit, model,
                                                            {.final_status = final_status,
                                                             .max_active_width = max_active_width,
                                                             .runtime_frame = runtime_frame}));
            }();
            if (auto* program = std::get_if<clifft::FixedNonComputationalProgram>(&result)) {
                return nb::cast(std::move(*program));
            }
            return nb::none();
        },
        nb::arg("circuit"), nb::arg("model"), nb::arg("final_status") = false,
        nb::arg("max_active_width") = nb::none(), nb::arg("runtime_frame") = false);

    m.def(
        "_build_noncomp_model",
        [](std::vector<double> initial_state,
           std::map<std::string, std::vector<std::vector<double>>> transitions,
           std::optional<std::vector<std::vector<double>>> classifier_matrix,
           bool reset_restores_lost, const std::string& damping,
           const std::map<std::string, std::vector<double>>& gate_partner_effects,
           const std::vector<std::tuple<std::string, uint32_t, std::string, std::vector<double>>>&
               interactions) {
            clifft::NonComputationalPolicy policy;
            policy.reset_restores_lost = reset_restores_lost;
            if (damping == "exact") {
                policy.damping = clifft::DampingPolicy::Exact;
            } else if (damping == "neglect") {
                policy.damping = clifft::DampingPolicy::Neglect;
            } else {
                throw std::invalid_argument(
                    "noncomp model: damping must be 'exact' or 'neglect', got '" + damping + "'");
            }

            const auto effect_from_values = [](const std::vector<double>& values) {
                if (values.size() != 4) {
                    throw std::invalid_argument(
                        "partner effect requires three Pauli probabilities and a spreading "
                        "probability");
                }
                return clifft::PartnerEffect{{values[0], values[1], values[2]}, values[3]};
            };
            clifft::GatePartnerEffects defaults;
            for (const auto& [name, values] : gate_partner_effects) {
                const auto status = clifft::parse_interaction_source(name);
                auto& effect =
                    status == clifft::InteractionSource::Leaked ? defaults.leaked : defaults.lost;
                effect = effect_from_values(values);
            }
            std::vector<clifft::InteractionRule> rules;
            for (const auto& [gate, operand, status, values] : interactions) {
                rules.push_back({gate, operand, clifft::parse_interaction_source(status),
                                 effect_from_values(values)});
            }
            return clifft::NonComputationalModel::from_spec(std::move(initial_state), transitions,
                                                            std::move(classifier_matrix), policy,
                                                            std::move(defaults), rules);
        },
        nb::arg("initial_state"), nb::arg("transitions"), nb::arg("classifier_matrix") = nb::none(),
        nb::arg("reset_restores_lost") = false, nb::arg("damping") = "exact",
        nb::arg("gate_partner_effects") = std::map<std::string, std::vector<double>>{},
        nb::arg("interactions") =
            std::vector<std::tuple<std::string, uint32_t, std::string, std::vector<double>>>{},
        "Build the built-in five-level NonComputationalModel from raw matrices. See "
        "clifft.noncomp.Model.");

    m.def(
        "_sample_noncomputational",
        [](const clifft::Circuit& circuit, const clifft::NonComputationalModel& model,
           uint32_t shots, std::optional<uint64_t> seed, std::optional<uint32_t> max_active_width,
           const ThreadOption& threads) {
            const uint32_t thread_count = parse_thread_option(threads);
            clifft::NonComputationalSample r;
            {
                nb::gil_scoped_release release;
                r = clifft::sample_noncomputational(circuit, model, shots, seed, max_active_width,
                                                    thread_count);
            }
            return noncomp_sample_to_python(std::move(r), shots);
        },
        nb::arg("circuit"), nb::arg("model"), nb::arg("shots"), nb::arg("seed") = nb::none(),
        nb::arg("max_active_width") = nb::none(), nb::arg("threads") = ThreadOption{int64_t{1}},
        "Sample a noncomputational model with Clifft's sampler.");
}

NB_MODULE(_clifft_core, m) {
    nb::class_<clifft::sampling::BatchTuningTrial>(
        m, "BatchTuningTrial",
        "Timing for one batch-size candidate. The first probe is recorded as warmup; "
        "its throughput is used when no subsequent measurement is available.")
        .def_ro("sharing", &clifft::sampling::BatchTuningTrial::sharing)
        .def_ro("batch_size", &clifft::sampling::BatchTuningTrial::batch_size)
        .def_ro("shot_workers", &clifft::sampling::BatchTuningTrial::shot_workers)
        .def_ro("noise_preparation", &clifft::sampling::BatchTuningTrial::noise_preparation,
                "Noise preparation of a packed or shared candidate, or None.")
        .def_ro("group_by_noise", &clifft::sampling::BatchTuningTrial::group_by_noise)
        .def_ro("warmup_shots", &clifft::sampling::BatchTuningTrial::warmup_shots)
        .def_ro("shots", &clifft::sampling::BatchTuningTrial::shots)
        .def_ro("setup_seconds", &clifft::sampling::BatchTuningTrial::setup_seconds)
        .def_ro("warmup_seconds", &clifft::sampling::BatchTuningTrial::warmup_seconds)
        .def_ro("elapsed_seconds", &clifft::sampling::BatchTuningTrial::elapsed_seconds)
        .def_prop_ro("used_warmup", &clifft::sampling::BatchTuningTrial::used_warmup,
                     "Whether throughput comes from the first probe only.")
        .def_prop_ro("shots_per_second", &clifft::sampling::BatchTuningTrial::shots_per_second,
                     "Attempted-shot throughput of the fastest timed probe, or zero without "
                     "timing data.")
        .def("__repr__", [](const clifft::sampling::BatchTuningTrial& trial) {
            return "BatchTuningTrial(sharing=" + std::string(trial.sharing ? "True" : "False") +
                   ", batch_size=" + std::to_string(trial.batch_size) +
                   ", shot_workers=" + std::to_string(trial.shot_workers) +
                   ", shots_per_second=" + std::to_string(trial.shots_per_second()) +
                   ", used_warmup=" + (trial.used_warmup() ? "True" : "False") + ")";
        });
    nb::class_<clifft::sampling::BatchTuningReport>(
        m, "BatchTuningReport",
        "Calibration outcome and reusable batch size. sufficient_measurements says whether "
        "the automatic choice and an alternative were compared; stop_reason records why "
        "calibration ended, including budget exhaustion even when falling back to auto.")
        .def_ro("sharing", &clifft::sampling::BatchTuningReport::sharing)
        .def_ro("batch_size", &clifft::sampling::BatchTuningReport::batch_size)
        .def_ro("baseline_batch_size", &clifft::sampling::BatchTuningReport::baseline_batch_size)
        .def_ro("shot_workers", &clifft::sampling::BatchTuningReport::shot_workers)
        .def_ro("intra_shot_workers", &clifft::sampling::BatchTuningReport::intra_shot_workers)
        .def_ro("noise_preparation", &clifft::sampling::BatchTuningReport::noise_preparation,
                "Noise preparation of the selected configuration, or None.")
        .def_ro("group_by_noise", &clifft::sampling::BatchTuningReport::group_by_noise)
        .def_ro("trial_shots", &clifft::sampling::BatchTuningReport::trial_shots)
        .def_ro("elapsed_seconds", &clifft::sampling::BatchTuningReport::elapsed_seconds)
        .def_ro("sufficient_measurements",
                &clifft::sampling::BatchTuningReport::sufficient_measurements)
        .def_ro("stop_reason", &clifft::sampling::BatchTuningReport::stop_reason)
        .def_ro("trials", &clifft::sampling::BatchTuningReport::trials)
        .def("__repr__", [](const clifft::sampling::BatchTuningReport& report) {
            return "BatchTuningReport(sharing=" + std::string(report.sharing ? "True" : "False") +
                   ", batch_size=" + std::to_string(report.batch_size) +
                   ", baseline_batch_size=" + std::to_string(report.baseline_batch_size) +
                   ", elapsed_seconds=" + std::to_string(report.elapsed_seconds) +
                   ", sufficient_measurements=" +
                   (report.sufficient_measurements ? "True" : "False") + ", stop_reason='" +
                   report.stop_reason + "')";
        });

    nb::enum_<clifft::sampling::BatchNoiseMode>(
        m, "NoisePreparation",
        "Classical noise preparation strategy for packed and shared batch execution.")
        .value("DENSE", clifft::sampling::BatchNoiseMode::Dense,
               "Initialize packed noise columns and propagate them through the dense "
               "expression schedule.")
        .value("SPARSE", clifft::sampling::BatchNoiseMode::Sparse,
               "Apply direct sparse updates in the original noise-event order.")
        .value("SITE_SPARSE", clifft::sampling::BatchNoiseMode::SiteSparse,
               "Sample independent noise sites across shots and update affected "
               "expressions directly.")
        .value("SITE_ROWS", clifft::sampling::BatchNoiseMode::SiteRows,
               "Accumulate per-shot fault effects contiguously before transposing into "
               "packed columns.");

    nb::class_<clifft::sampling::SamplingExecution>(
        m, "SamplingExecution",
        "Read-only summary of the effective CPU execution settings for one sampling call.")
        .def_prop_ro(
            "executor",
            [](const clifft::sampling::SamplingExecution& execution) {
                return std::string(sampling_executor_name(execution.executor));
            },
            nb::sig("def executor(self) -> typing.Literal['scalar', 'packed', 'shared']"),
            "Effective CPU executor mode: 'scalar', 'packed', or 'shared'.")
        .def_ro("sharing", &clifft::sampling::SamplingExecution::sharing,
                "Whether the shared execution path ran, including width-zero plans that use "
                "packed classical batches.")
        .def_ro("batch_size", &clifft::sampling::SamplingExecution::batch_size,
                "Effective lane capacity per batch, or 1 for scalar execution.")
        .def_ro("shot_workers", &clifft::sampling::SamplingExecution::shot_workers,
                "Active cross-shot worker count, or 0 when shots is zero.")
        .def_ro("intra_shot_workers", &clifft::sampling::SamplingExecution::intra_shot_workers,
                "Active intra-shot worker count per shot.")
        .def_prop_ro(
            "keep_records",
            [](const clifft::sampling::SamplingExecution& execution) {
                return resolved_record_option(execution.outputs.records);
            },
            nb::sig("def keep_records(self) -> "
                    "typing.Literal[False, 'all', 'syndromes', 'measurements']"),
            "Resolved output record selection: False, 'all', 'syndromes', or 'measurements'.")
        .def_prop_ro(
            "bit_packed",
            [](const clifft::sampling::SamplingExecution& execution) {
                return execution.outputs.bit_packed;
            },
            "Whether retained uint8 rows use little-endian b8 packing.")
        .def_ro("noise_preparation", &clifft::sampling::SamplingExecution::noise_preparation,
                "Classical noise preparation mode for packed or shared batches, or None for "
                "scalar execution.")
        .def_ro("group_by_noise", &clifft::sampling::SamplingExecution::group_by_noise,
                "Whether shared execution partitioned surviving shots upfront by noise sign "
                "effects.")
        .def_ro("max_worker_state_bytes",
                &clifft::sampling::SamplingExecution::max_worker_state_bytes,
                "Per-worker shared quantum state budget in bytes when executor is 'shared', "
                "otherwise None.")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def("__repr__", [](const clifft::sampling::SamplingExecution& execution) {
            const auto keep_repr =
                nb::repr(nb::cast(resolved_record_option(execution.outputs.records)));
            const auto noise_repr = nb::repr(nb::cast(execution.noise_preparation));
            const auto budget_repr = nb::repr(nb::cast(execution.max_worker_state_bytes));
            return std::string("SamplingExecution(executor='") +
                   sampling_executor_name(execution.executor) +
                   "', sharing=" + (execution.sharing ? "True" : "False") +
                   ", batch_size=" + std::to_string(execution.batch_size) +
                   ", shot_workers=" + std::to_string(execution.shot_workers) +
                   ", intra_shot_workers=" + std::to_string(execution.intra_shot_workers) +
                   ", keep_records=" + keep_repr.c_str() +
                   ", bit_packed=" + (execution.outputs.bit_packed ? "True" : "False") +
                   ", noise_preparation=" + noise_repr.c_str() +
                   ", group_by_noise=" + (execution.group_by_noise ? "True" : "False") +
                   ", max_worker_state_bytes=" + budget_repr.c_str() + ")";
        });

    m.doc() = "Clifft core C++ extension module";

    nb::exception<clifft::ParseError>(m, "ParseError");

    m.def("version", []() { return clifft::kVersion; }, "Return the Clifft version string");
    m.def(
        "runtime_isa",
        []() { return clifft::internal::runtime_isa_name(clifft::internal::runtime_isa()); },
        "Return the resolved kernel ISA: 'scalar', 'neon', 'avx2', 'avx512', or a 'trap:...' "
        "value when CLIFFT_FORCE_ISA requests an unavailable backend");

    register_noncomp(m);

    // Sentinel-based enum counts for defensive binding tests.
    // If a new enum value is added in C++ but not bound in Python,
    // the test_introspection.py tripwire will catch it.
    m.def("_num_optypes", []() { return static_cast<int>(clifft::OpType::NUM_OP_TYPES); });
    m.def("_num_gate_types", []() {
        return static_cast<int>(sizeof(clifft::detail::kGateTraitsData) /
                                sizeof(clifft::detail::kGateTraitsData[0]));
    });
    // Tests use metadata to detect missing cases while keeping their behavior oracles explicit.
    m.def("_gate_metadata", []() {
        nb::dict metadata;
        for (const auto& traits : clifft::detail::kGateTraitsData) {
            nb::dict entry;
            switch (traits.arity) {
                case clifft::GateArity::SINGLE:
                    entry["arity"] = "single";
                    break;
                case clifft::GateArity::PAIR:
                    entry["arity"] = "pair";
                    break;
                case clifft::GateArity::TRIPLE:
                    entry["arity"] = "triple";
                    break;
                case clifft::GateArity::MULTI:
                    entry["arity"] = "multi";
                    break;
                case clifft::GateArity::ANNOTATION:
                    entry["arity"] = "annotation";
                    break;
            }
            entry["unitary"] = traits.unitary;
            entry["noise"] = traits.noise;
            entry["physical_measurement"] = traits.physical_measurement;
            entry["identity_noop"] = traits.identity_noop;
            metadata[nb::str(traits.name.data(), traits.name.size())] = entry;
        }
        return metadata;
    });

    nb::enum_<clifft::GateType>(m, "GateType", "Quantum gate types")
        // Single-qubit Cliffords
        .value("H", clifft::GateType::H)
        .value("S", clifft::GateType::S)
        .value("S_DAG", clifft::GateType::S_DAG)
        .value("X", clifft::GateType::X)
        .value("Y", clifft::GateType::Y)
        .value("Z", clifft::GateType::Z)
        .value("SQRT_X", clifft::GateType::SQRT_X)
        .value("SQRT_X_DAG", clifft::GateType::SQRT_X_DAG)
        .value("SQRT_Y", clifft::GateType::SQRT_Y)
        .value("SQRT_Y_DAG", clifft::GateType::SQRT_Y_DAG)
        .value("H_XY", clifft::GateType::H_XY)
        .value("H_YZ", clifft::GateType::H_YZ)
        .value("H_NXY", clifft::GateType::H_NXY)
        .value("H_NXZ", clifft::GateType::H_NXZ)
        .value("H_NYZ", clifft::GateType::H_NYZ)
        .value("C_XYZ", clifft::GateType::C_XYZ)
        .value("C_ZYX", clifft::GateType::C_ZYX)
        .value("C_NXYZ", clifft::GateType::C_NXYZ)
        .value("C_NZYX", clifft::GateType::C_NZYX)
        .value("C_XNYZ", clifft::GateType::C_XNYZ)
        .value("C_XYNZ", clifft::GateType::C_XYNZ)
        .value("C_ZNYX", clifft::GateType::C_ZNYX)
        .value("C_ZYNX", clifft::GateType::C_ZYNX)
        .value("SPP", clifft::GateType::SPP)
        .value("SPP_DAG", clifft::GateType::SPP_DAG)
        // Non-Clifford
        .value("T", clifft::GateType::T)
        .value("T_DAG", clifft::GateType::T_DAG)
        .value("TPP", clifft::GateType::TPP)
        .value("TPP_DAG", clifft::GateType::TPP_DAG)
        // Parameterized rotations
        .value("R_X", clifft::GateType::R_X)
        .value("R_Y", clifft::GateType::R_Y)
        .value("R_Z", clifft::GateType::R_Z)
        .value("U3", clifft::GateType::U3)
        .value("R_XX", clifft::GateType::R_XX)
        .value("R_YY", clifft::GateType::R_YY)
        .value("R_ZZ", clifft::GateType::R_ZZ)
        .value("R_PAULI", clifft::GateType::R_PAULI)
        // Two-qubit Cliffords
        .value("CX", clifft::GateType::CX)
        .value("CY", clifft::GateType::CY)
        .value("CZ", clifft::GateType::CZ)
        .value("SWAP", clifft::GateType::SWAP)
        .value("ISWAP", clifft::GateType::ISWAP)
        .value("ISWAP_DAG", clifft::GateType::ISWAP_DAG)
        .value("SQRT_XX", clifft::GateType::SQRT_XX)
        .value("SQRT_XX_DAG", clifft::GateType::SQRT_XX_DAG)
        .value("SQRT_YY", clifft::GateType::SQRT_YY)
        .value("SQRT_YY_DAG", clifft::GateType::SQRT_YY_DAG)
        .value("SQRT_ZZ", clifft::GateType::SQRT_ZZ)
        .value("SQRT_ZZ_DAG", clifft::GateType::SQRT_ZZ_DAG)
        .value("CXSWAP", clifft::GateType::CXSWAP)
        .value("CZSWAP", clifft::GateType::CZSWAP)
        .value("SWAPCX", clifft::GateType::SWAPCX)
        .value("XCX", clifft::GateType::XCX)
        .value("XCY", clifft::GateType::XCY)
        .value("XCZ", clifft::GateType::XCZ)
        .value("YCX", clifft::GateType::YCX)
        .value("YCY", clifft::GateType::YCY)
        .value("YCZ", clifft::GateType::YCZ)
        // Measurements
        .value("M", clifft::GateType::M)
        .value("MX", clifft::GateType::MX)
        .value("MY", clifft::GateType::MY)
        .value("MR", clifft::GateType::MR)
        .value("MRX", clifft::GateType::MRX)
        .value("MRY", clifft::GateType::MRY)
        .value("MPP", clifft::GateType::MPP)
        .value("MXX", clifft::GateType::MXX)
        .value("MYY", clifft::GateType::MYY)
        .value("MZZ", clifft::GateType::MZZ)
        // Resets
        .value("R", clifft::GateType::R)
        .value("RX", clifft::GateType::RX)
        .value("RY", clifft::GateType::RY)
        // Padding
        .value("MPAD", clifft::GateType::MPAD)
        // Identity no-ops
        .value("I", clifft::GateType::I)
        .value("II", clifft::GateType::II)
        .value("I_ERROR", clifft::GateType::I_ERROR)
        .value("II_ERROR", clifft::GateType::II_ERROR)
        // Noise
        .value("X_ERROR", clifft::GateType::X_ERROR)
        .value("Y_ERROR", clifft::GateType::Y_ERROR)
        .value("Z_ERROR", clifft::GateType::Z_ERROR)
        .value("DEPOLARIZE1", clifft::GateType::DEPOLARIZE1)
        .value("DEPOLARIZE2", clifft::GateType::DEPOLARIZE2)
        .value("DEPOLARIZE3", clifft::GateType::DEPOLARIZE3)
        .value("PAULI_CHANNEL_1", clifft::GateType::PAULI_CHANNEL_1)
        .value("PAULI_CHANNEL_2", clifft::GateType::PAULI_CHANNEL_2)
        .value("PAULI_CHANNEL_3", clifft::GateType::PAULI_CHANNEL_3)
        .value("CORRELATED_ERROR", clifft::GateType::CORRELATED_ERROR)
        .value("ELSE_CORRELATED_ERROR", clifft::GateType::ELSE_CORRELATED_ERROR)
        .value("READOUT_NOISE", clifft::GateType::READOUT_NOISE)
        // Annotations
        .value("DETECTOR", clifft::GateType::DETECTOR)
        .value("OBSERVABLE_INCLUDE", clifft::GateType::OBSERVABLE_INCLUDE)
        .value("TICK", clifft::GateType::TICK)
        // Noncomputational trajectory annotations
        .value("LEVEL_TRANSITION", clifft::GateType::LEVEL_TRANSITION)
        .value("LEAKAGE", clifft::GateType::LEAKAGE)
        .value("LOSS", clifft::GateType::LOSS)
        .value("LEAKAGE_INTERACTION", clifft::GateType::LEAKAGE_INTERACTION)
        .value("LOSS_INTERACTION", clifft::GateType::LOSS_INTERACTION)
        .value("HERALD_LEAKAGE_EVENT", clifft::GateType::HERALD_LEAKAGE_EVENT)
        .value("HERALD_LOSS_EVENT", clifft::GateType::HERALD_LOSS_EVENT)
        // Simulation-only probes
        .value("EXP_VAL", clifft::GateType::EXP_VAL)
        // Parse-time rewrites: no AST nodes carry these types
        .value("CH", clifft::GateType::CH)
        .value("CCX", clifft::GateType::CCX)
        .value("CCZ", clifft::GateType::CCZ)
        // Record-conditioned Pauli-product phase and rotation gates
        .value("CSPP", clifft::GateType::CSPP)
        .value("CSPP_DAG", clifft::GateType::CSPP_DAG)
        .value("CR_PAULI", clifft::GateType::CR_PAULI)
        // Computed record bits
        .value("MPARITY", clifft::GateType::MPARITY)
        .value("CONTROL_TABLE", clifft::GateType::CONTROL_TABLE)
        .value("MCONTROL", clifft::GateType::MCONTROL)
        // Sentinel for unknown/unsupported gates
        .value("UNKNOWN", clifft::GateType::UNKNOWN);

    nb::class_<clifft::Target>(m, "Target", "Encoded quantum target")
        .def_prop_ro("value", [](const clifft::Target& t) { return t.value(); })
        .def_prop_ro("is_rec", [](const clifft::Target& t) { return t.is_rec(); })
        .def_prop_ro("is_inverted", [](const clifft::Target& t) { return t.is_inverted(); })
        .def_prop_ro("has_pauli", [](const clifft::Target& t) { return t.has_pauli(); })
        .def_prop_ro("pauli", [](const clifft::Target& t) { return t.pauli(); })
        .def_prop_ro("pauli_char",
                     [](const clifft::Target& t) { return std::string(1, t.pauli_char()); })
        .def("__repr__", [](const clifft::Target& t) {
            std::string result;
            if (t.is_inverted())
                result += "!";
            if (t.is_rec()) {
                result += "rec[" + std::to_string(t.value()) + "]";
            } else if (t.has_pauli()) {
                result += t.pauli_char();
                result += std::to_string(t.value());
            } else {
                result += std::to_string(t.value());
            }
            return result;
        });

    nb::class_<clifft::AstNode>(m, "AstNode", "A single circuit operation")
        .def_ro("gate", &clifft::AstNode::gate)
        .def_ro("targets", &clifft::AstNode::targets)
        .def_ro("tag", &clifft::AstNode::tag)
        .def_prop_ro("arg",
                     [](const clifft::AstNode& n) { return n.args.empty() ? 0.0 : n.args[0]; })
        .def_ro("args", &clifft::AstNode::args)
        .def_ro("source_line", &clifft::AstNode::source_line)
        .def("__repr__", [](const clifft::AstNode& n) {
            std::string result = std::string(clifft::gate_name(n.gate));
            for (const auto& t : n.targets) {
                result += " ";
                if (t.is_inverted())
                    result += "!";
                if (t.is_rec()) {
                    result += "rec[" + std::to_string(t.value()) + "]";
                } else if (t.has_pauli()) {
                    result += t.pauli_char();
                    result += std::to_string(t.value());
                } else {
                    result += std::to_string(t.value());
                }
            }
            return result;
        });

    nb::class_<clifft::Circuit>(m, "Circuit", "A parsed quantum circuit")
        .def_ro("nodes", &clifft::Circuit::nodes)
        .def_ro("num_qubits", &clifft::Circuit::num_qubits)
        .def_ro("num_measurements", &clifft::Circuit::num_measurements)
        .def("__len__", [](const clifft::Circuit& c) { return c.nodes.size(); })
        .def("__repr__", [](const clifft::Circuit& c) {
            return "Circuit(" + std::to_string(c.nodes.size()) + " ops, " +
                   std::to_string(c.num_qubits) + " qubits, " + std::to_string(c.num_measurements) +
                   " measurements)";
        });

    nb::class_<clifft::Qasm2Import>(
        m, "Qasm2Import",
        "A natively parsed unitary OpenQASM 2 circuit and its source phase correction")
        .def_ro("circuit", &clifft::Qasm2Import::circuit)
        .def_ro("global_phase_half_turns", &clifft::Qasm2Import::global_phase_half_turns,
                "Source phase correction t representing exp(i * pi * t).")
        .def_prop_ro(
            "num_qubits",
            [](const clifft::Qasm2Import& imported) { return imported.circuit.num_qubits; })
        .def("__len__",
             [](const clifft::Qasm2Import& imported) { return imported.circuit.nodes.size(); })
        .def("__repr__", [](const clifft::Qasm2Import& imported) {
            return "Qasm2Import(" + std::to_string(imported.circuit.nodes.size()) + " ops, " +
                   std::to_string(imported.circuit.num_qubits) +
                   " qubits, phase_half_turns=" + std::to_string(imported.global_phase_half_turns) +
                   ")";
        });

    m.def(
        "parse",
        [](std::string_view text) {
            nb::gil_scoped_release release;
            return clifft::parse(text);
        },
        nb::arg("text"), "Parse a quantum circuit from a string.");
    m.def(
        "parse",
        [](std::string_view text, size_t max_ops) {
            nb::gil_scoped_release release;
            return clifft::parse(text, max_ops);
        },
        nb::arg("text"), nb::arg("max_ops"),
        "Parse a quantum circuit from a string with an explicit AST node limit.");
    m.def(
        "parse_file",
        [](const std::string& path) {
            nb::gil_scoped_release release;
            return clifft::parse_file(path);
        },
        nb::arg("path"), "Parse a quantum circuit from a file.");
    m.def(
        "parse_file",
        [](const std::string& path, size_t max_ops) {
            nb::gil_scoped_release release;
            return clifft::parse_file(path, max_ops);
        },
        nb::arg("path"), nb::arg("max_ops"),
        "Parse a quantum circuit from a file with an explicit AST node limit.");
    m.def(
        "parse_qasm2",
        [](std::string_view text) {
            nb::gil_scoped_release release;
            return clifft::parse_qasm2(text);
        },
        nb::arg("text"), "Parse and lower a unitary OpenQASM 2 circuit.");
    m.def(
        "parse_qasm2",
        [](std::string_view text, size_t max_ops) {
            nb::gil_scoped_release release;
            return clifft::parse_qasm2(text, max_ops);
        },
        nb::arg("text"), nb::arg("max_ops"),
        "Parse and lower a unitary OpenQASM 2 circuit with an explicit AST node limit.");
    m.def(
        "parse_qasm2_file",
        [](const std::string& path) {
            nb::gil_scoped_release release;
            return clifft::parse_qasm2_file(path);
        },
        nb::arg("path"), "Parse and lower a unitary OpenQASM 2 circuit file.");
    m.def(
        "parse_qasm2_file",
        [](const std::string& path, size_t max_ops) {
            nb::gil_scoped_release release;
            return clifft::parse_qasm2_file(path, max_ops);
        },
        nb::arg("path"), nb::arg("max_ops"),
        "Parse and lower a unitary OpenQASM 2 file with an explicit AST node limit.");

    nb::enum_<clifft::OpType>(m, "OpType", "Heisenberg IR operation types")
        .value("T_GATE", clifft::OpType::T_GATE)
        .value("MEASURE", clifft::OpType::MEASURE)
        .value("CONDITIONAL_PAULI", clifft::OpType::CONDITIONAL_PAULI)
        .value("NOISE", clifft::OpType::NOISE)
        .value("READOUT_NOISE", clifft::OpType::READOUT_NOISE)
        .value("PHASE_ROTATION", clifft::OpType::PHASE_ROTATION)
        .value("DETECTOR", clifft::OpType::DETECTOR)
        .value("OBSERVABLE", clifft::OpType::OBSERVABLE)
        .value("EXP_VAL", clifft::OpType::EXP_VAL)
        .value("INSTRUMENT", clifft::OpType::INSTRUMENT)
        .value("CONDITIONAL_CLIFFORD", clifft::OpType::CONDITIONAL_CLIFFORD)
        .value("RECORD_PARITY", clifft::OpType::RECORD_PARITY)
        .value("RECORD_TABLE", clifft::OpType::RECORD_TABLE)
        .value("CONDITIONAL_ROTATION", clifft::OpType::CONDITIONAL_ROTATION);

    // Python view of a HeisenbergOp paired with the HirModule that owns its
    // mask data. Holds an nb::object ref to the module so the Python
    // wrapper keeps it alive: any wrapper handed out by __getitem__ or
    // __iter__ stays valid until the wrapper itself is collected.
    struct PyHeisenbergOp {
        const clifft::HeisenbergOp* op;
        const clifft::HirModule* hir;
        nb::object module_owner;
    };

    nb::class_<PyHeisenbergOp>(m, "HeisenbergOp",
                               "A single abstract operation in the Heisenberg IR")
        .def_prop_ro("op_type", [](const PyHeisenbergOp& w) { return w.op->op_type(); })
        .def_prop_ro("is_dagger", [](const PyHeisenbergOp& w) { return w.op->is_dagger(); })
        .def_prop_ro("is_hidden", [](const PyHeisenbergOp& w) { return w.op->is_hidden(); })
        .def_prop_ro(
            "sign",
            [](const PyHeisenbergOp& w) { return w.op->has_mask() ? w.hir->sign(*w.op) : false; })
        .def_prop_ro("pauli_string",
                     [](const PyHeisenbergOp& w) {
                         return w.op->has_mask()
                                    ? clifft::format_pauli_mask(w.hir->mask_view(*w.op))
                                    : std::string("+I");
                     })
        .def(
            "as_dict",
            [](const PyHeisenbergOp& w) {
                const auto& op = *w.op;
                nb::dict d;
                d["op_type"] = clifft::op_type_to_str(op.op_type());
                d["pauli_string"] = op.has_mask() ? clifft::format_pauli_mask(w.hir->mask_view(op))
                                                  : std::string("+I");
                d["is_dagger"] = op.is_dagger();
                d["is_hidden"] = op.is_hidden();
                d["sign"] = op.has_mask() ? w.hir->sign(op) : false;

                switch (op.op_type()) {
                    case clifft::OpType::MEASURE:
                        d["meas_record_idx"] = static_cast<uint32_t>(op.meas_record_idx());
                        break;
                    case clifft::OpType::CONDITIONAL_PAULI:
                    case clifft::OpType::CONDITIONAL_CLIFFORD:
                        d["controlling_meas"] = static_cast<uint32_t>(op.controlling_meas());
                        break;
                    case clifft::OpType::CONDITIONAL_ROTATION:
                        d["controlling_meas"] = static_cast<uint32_t>(op.controlling_meas());
                        d["is_inverted"] = op.is_inverted();
                        if (op.conditional_rotation_angle_idx() <
                            w.hir->conditional_rotation_angles.size()) {
                            d["alpha"] = w.hir->conditional_rotation_angle(op);
                        }
                        break;
                    case clifft::OpType::RECORD_PARITY:
                        d["meas_record_idx"] = static_cast<uint32_t>(op.meas_record_idx());
                        d["parity_target_list_idx"] = op.parity_target_list_idx();
                        d["is_inverted"] = op.is_inverted();
                        break;
                    case clifft::OpType::RECORD_TABLE: {
                        const uint32_t call_idx = op.table_call_idx();
                        d["first_meas_record"] = op.table_first_meas_record();
                        d["num_outputs"] = static_cast<uint32_t>(op.table_num_outputs());
                        d["table_call_idx"] = call_idx;
                        if (call_idx < w.hir->table_calls.size()) {
                            const uint32_t table_idx = w.hir->table_calls[call_idx].table_idx;
                            if (table_idx < w.hir->control_tables.size()) {
                                d["table_name"] = w.hir->control_tables[table_idx].name;
                            }
                        }
                        break;
                    }
                    case clifft::OpType::NOISE:
                        d["noise_site_idx"] = static_cast<uint32_t>(op.noise_site_idx());
                        break;
                    case clifft::OpType::READOUT_NOISE:
                        d["readout_noise_idx"] = static_cast<uint32_t>(op.readout_noise_idx());
                        break;
                    case clifft::OpType::DETECTOR:
                        d["detector_idx"] = static_cast<uint32_t>(op.detector_idx());
                        break;
                    case clifft::OpType::OBSERVABLE:
                        d["observable_idx"] = static_cast<uint32_t>(op.observable_idx());
                        d["observable_target_list_idx"] = op.observable_target_list_idx();
                        break;
                    case clifft::OpType::PHASE_ROTATION:
                        d["alpha"] = op.alpha();
                        break;
                    case clifft::OpType::EXP_VAL:
                        d["exp_val_idx"] = static_cast<uint32_t>(op.exp_val_idx());
                        break;
                    default:
                        break;
                }
                return d;
            },
            "Return a JSON-friendly dictionary representation.")
        .def("__str__",
             [](const PyHeisenbergOp& w) {
                 auto mask =
                     w.op->has_mask() ? std::optional{w.hir->mask_view(*w.op)} : std::nullopt;
                 return clifft::format_hir_op(*w.op, mask, w.hir);
             })
        .def("__repr__", [](const PyHeisenbergOp& w) {
            auto mask = w.op->has_mask() ? std::optional{w.hir->mask_view(*w.op)} : std::nullopt;
            return "<HeisenbergOp: " + clifft::format_hir_op(*w.op, mask, w.hir) + ">";
        });

    nb::class_<clifft::HirModule>(m, "HirModule", "Heisenberg Intermediate Representation")
        .def_prop_ro("num_ops", [](const clifft::HirModule& h) { return h.num_ops(); })
        .def_prop_ro("num_t_gates", [](const clifft::HirModule& h) { return h.num_t_gates(); })
        .def_prop_ro("num_qubits", [](const clifft::HirModule& h) { return h.num_qubits; })
        .def_prop_ro("num_measurements",
                     [](const clifft::HirModule& h) { return h.num_measurements; })
        .def_prop_ro("num_detectors", [](const clifft::HirModule& h) { return h.num_detectors; })
        .def_prop_ro("num_observables",
                     [](const clifft::HirModule& h) { return h.num_observables; })
        .def_prop_ro("num_exp_vals", [](const clifft::HirModule& h) { return h.num_exp_vals; })
        .def_prop_rw(
            "postselection_mask", [](const clifft::HirModule& h) { return h.postselection.mask; },
            [](clifft::HirModule& h, std::vector<uint8_t> v) {
                h.postselection.mask = std::move(v);
            },
            "Optional list of uint8 flags, one per detector, marking postselected detectors.")
        .def_prop_rw(
            "expected_detectors",
            [](const clifft::HirModule& h) { return h.postselection.expected_detectors; },
            [](clifft::HirModule& h, std::vector<uint8_t> v) {
                h.postselection.expected_detectors = std::move(v);
            },
            "Optional noiseless reference parities for detectors.")
        .def_prop_rw(
            "expected_observables",
            [](const clifft::HirModule& h) { return h.postselection.expected_observables; },
            [](clifft::HirModule& h, std::vector<uint8_t> v) {
                h.postselection.expected_observables = std::move(v);
            },
            "Optional noiseless reference parities for observables.")
        .def_prop_ro(
            "source_map",
            [](const clifft::HirModule& h) {
                nb::list outer;
                for (const auto& lines : h.source_map)
                    outer.append(nb::cast(lines));
                return outer;
            },
            "Source line mapping parallel to ops (list of list of uint32).")
        .def(
            "__len__", [](const clifft::HirModule& h) { return h.ops.size(); },
            "Return the number of HIR operations.")
        .def(
            "__getitem__",
            [](nb::handle self, int64_t idx) {
                const auto& h = nb::cast<const clifft::HirModule&>(self);
                int64_t size = static_cast<int64_t>(h.ops.size());
                if (idx < 0)
                    idx += size;
                if (idx < 0 || idx >= size)
                    throw nb::index_error();
                return PyHeisenbergOp{&h.ops[static_cast<size_t>(idx)], &h, nb::borrow(self)};
            },
            "Return the HIR operation at the given index.")
        .def("__iter__",
             [](nb::handle self) {
                 const auto& h = nb::cast<const clifft::HirModule&>(self);
                 nb::list items;
                 for (const auto& op : h.ops)
                     items.append(nb::cast(PyHeisenbergOp{&op, &h, nb::borrow(self)}));
                 return items.attr("__iter__")();
             })
        .def(
            "as_dict",
            [](nb::handle self) {
                const auto& h = nb::cast<const clifft::HirModule&>(self);
                nb::dict d;
                d["num_qubits"] = h.num_qubits;
                d["num_measurements"] = h.num_measurements;
                d["num_detectors"] = h.num_detectors;
                d["num_observables"] = h.num_observables;
                nb::list ops;
                for (const auto& op : h.ops) {
                    PyHeisenbergOp w{&op, &h, nb::borrow(self)};
                    ops.append(nb::cast(w).attr("as_dict")());
                }
                d["ops"] = ops;
                return d;
            },
            "Return a JSON-friendly dictionary representation.")
        .def("__str__",
             [](const clifft::HirModule& h) {
                 std::ostringstream ss;
                 for (size_t i = 0; i < h.ops.size(); ++i) {
                     const auto& op = h.ops[i];
                     auto mask = op.has_mask() ? std::optional{h.mask_view(op)} : std::nullopt;
                     ss << i << ": " << clifft::format_hir_op(op, mask, &h) << "\n";
                 }
                 return ss.str();
             })
        .def("__repr__", [](const clifft::HirModule& h) {
            return "HirModule(" + std::to_string(h.num_ops()) + " ops, " +
                   std::to_string(h.num_t_gates()) + " T-gates, " + std::to_string(h.num_qubits) +
                   " qubits)";
        });

    m.def(
        "trace",
        [](const clifft::Circuit& circuit, std::vector<uint8_t> postselection_mask,
           std::vector<uint8_t> expected_detectors, std::vector<uint8_t> expected_observables,
           bool normalize_syndromes, bool runtime_frame) {
            nb::gil_scoped_release release;
            if (normalize_syndromes &&
                (!expected_detectors.empty() || !expected_observables.empty())) {
                throw std::invalid_argument(
                    "Cannot provide expected parities when normalize_syndromes=True");
            }
            clifft::HirModule hir = clifft::trace(circuit);
            if (normalize_syndromes) {
                auto reference =
                    clifft::compute_reference_syndrome(hir, nullptr, {}, runtime_frame);
                expected_detectors = std::move(reference.detectors);
                expected_observables = std::move(reference.observables);
            }
            hir.postselection.mask = std::move(postselection_mask);
            hir.postselection.expected_detectors = std::move(expected_detectors);
            hir.postselection.expected_observables = std::move(expected_observables);
            return hir;
        },
        nb::arg("circuit"), nb::arg("postselection_mask") = std::vector<uint8_t>{},
        nb::arg("expected_detectors") = std::vector<uint8_t>{},
        nb::arg("expected_observables") = std::vector<uint8_t>{},
        nb::arg("normalize_syndromes") = false, nb::kw_only(), nb::arg("runtime_frame") = false,
        "Trace a parsed circuit through the Clifford front-end to produce the "
        "Heisenberg IR. For ordinary and conditioned Pauli rotations, trace() "
        "rounds angles within 1e-12 half-turns of a Clifford angle or a T angle "
        "to that exact angle. The T angles are +0.25 (T) and -0.25 (T_DAG) and "
        "repeat every two half-turns. Optional postselection_mask, "
        "expected_detectors, expected_observables, and normalize_syndromes "
        "settings are recorded on the returned HirModule for HIR optimization "
        "passes and lower(). Pass runtime_frame=True when normalize_syndromes=True "
        "needs a runtime Clifford frame for its noiseless reference shot (required "
        "for non-Pauli conditioned gates).");

    nb::class_<clifft::HirPass>(m, "HirPass", "Abstract base class for HIR optimization passes.");

    nb::class_<clifft::PeepholeFusionPass, clifft::HirPass>(
        m, "PeepholeFusionPass",
        "Symplectic peephole optimization: cancels and fuses T/T-dag gates, "
        "canonicalizes rotations within 1e-12 half-turns, and removes terminal "
        "phases consumed by same-axis measurements.")
        .def(nb::init<>())
        .def_prop_ro("cancellations", &clifft::PeepholeFusionPass::cancellations)
        .def_prop_ro("fusions", &clifft::PeepholeFusionPass::fusions)
        .def("__repr__", [](const clifft::PeepholeFusionPass& p) {
            return "PeepholeFusionPass(cancellations=" + std::to_string(p.cancellations()) +
                   ", fusions=" + std::to_string(p.fusions()) + ")";
        });

    nb::class_<clifft::PhasePolynomialPass, clifft::HirPass>(
        m, "PhasePolynomialPass",
        "Reduce commuting T rotations using fixed constraints from the all-zero input, "
        "measurements, and feedback. "
        "Run after peephole fusion and before squeezing or scheduling.")
        .def(
            "__init__",
            [](clifft::PhasePolynomialPass* self, int64_t max_variables, int64_t max_wide_work,
               int64_t max_wide_terms) {
                if (max_variables < 0 || max_variables > 128) {
                    throw std::invalid_argument("max_variables must be between zero and 128");
                }
                if (max_wide_work < 0 || max_wide_terms < 0) {
                    throw std::invalid_argument("wide phase budgets must be nonnegative");
                }
                new (self) clifft::PhasePolynomialPass({static_cast<uint32_t>(max_variables),
                                                        static_cast<size_t>(max_wide_work),
                                                        static_cast<size_t>(max_wide_terms)});
            },
            nb::arg("max_variables") = int64_t{128}, nb::kw_only(),
            nb::arg("max_wide_work") = int64_t{50000000},
            nb::arg("max_wide_terms") = int64_t{200000})
        .def_prop_ro("wide_attempts", &clifft::PhasePolynomialPass::wide_attempts)
        .def_prop_ro("wide_rewrites", &clifft::PhasePolynomialPass::wide_rewrites)
        .def_prop_ro("wide_work", &clifft::PhasePolynomialPass::wide_work)
        .def_prop_ro("wide_budget_exhausted", &clifft::PhasePolynomialPass::wide_budget_exhausted)
        .def_prop_ro("blocks_reduced", &clifft::PhasePolynomialPass::blocks_reduced)
        .def_prop_ro("pauli_pullbacks", &clifft::PhasePolynomialPass::pauli_pullbacks)
        .def_prop_ro("input_t_count", &clifft::PhasePolynomialPass::input_t_count)
        .def_prop_ro("output_t_count", &clifft::PhasePolynomialPass::output_t_count)
        .def_prop_ro("applied", &clifft::PhasePolynomialPass::applied)
        .def("__repr__", [](const clifft::PhasePolynomialPass& p) {
            return "PhasePolynomialPass(input_t_count=" + std::to_string(p.input_t_count()) +
                   ", output_t_count=" + std::to_string(p.output_t_count()) + ")";
        });

    nb::class_<clifft::RotationSimplificationPass, clifft::HirPass>(
        m, "RotationSimplificationPass",
        "Simplify Pauli rotations using outcome-independent stabilizer constraints. "
        "Run after PhasePolynomialPass and before squeezing or scheduling.")
        .def(
            "__init__",
            [](clifft::RotationSimplificationPass* self, int64_t max_region_ops,
               int64_t max_region_passes) {
                if (max_region_ops < 0 || max_region_ops > 4096) {
                    throw std::invalid_argument("max_region_ops must be between zero and 4096");
                }
                if (max_region_passes < 1 || max_region_passes > 64) {
                    throw std::invalid_argument("max_region_passes must be between one and 64");
                }
                new (self)
                    clifft::RotationSimplificationPass({static_cast<uint32_t>(max_region_ops),
                                                        static_cast<uint32_t>(max_region_passes)});
            },
            nb::arg("max_region_ops") = int64_t{256}, nb::arg("max_region_passes") = int64_t{8})
        .def_prop_ro("regions_examined", &clifft::RotationSimplificationPass::regions_examined)
        .def_prop_ro("regions_reduced", &clifft::RotationSimplificationPass::regions_reduced)
        .def_prop_ro("regions_capped", &clifft::RotationSimplificationPass::regions_capped)
        .def_prop_ro("rotations_removed", &clifft::RotationSimplificationPass::rotations_removed)
        .def_prop_ro("applied", &clifft::RotationSimplificationPass::applied);

    nb::class_<clifft::StatevectorSqueezePass, clifft::HirPass>(
        m, "StatevectorSqueezePass",
        "Bidirectional bubble sort: moves measurements leftward and\n"
        "non-Clifford gates rightward to minimize peak active width.")
        .def(nb::init<>());

    nb::class_<clifft::ActiveWidthSchedulePass, clifft::HirPass>(
        m, "ActiveWidthSchedulePass",
        "State-aware beam search over the schedule-dependence trace class that\n"
        "reduces peak active width, then a dense-work estimate at width >=\n"
        "min_equal_width. Included in the default pipeline after\n"
        "StatevectorSqueezePass.")
        .def(
            "__init__",
            [](clifft::ActiveWidthSchedulePass* self, bool noise_transparent, uint32_t beam_width,
               std::optional<double> search_budget, bool sink_neutral_rotations,
               uint32_t min_equal_width) {
                // The C++ constructor validates options; nanobind translates failures to
                // ValueError.
                clifft::ActiveWidthScheduleOptions options;
                options.noise_transparent = noise_transparent;
                options.beam_width = beam_width;
                options.search_budget = search_budget;
                options.sink_neutral_rotations = sink_neutral_rotations;
                options.min_equal_width = min_equal_width;
                new (self) clifft::ActiveWidthSchedulePass(options);
            },
            nb::arg("noise_transparent") = true, nb::arg("beam_width") = uint32_t{8},
            nb::arg("search_budget").none() = clifft::ActiveWidthScheduleOptions{}.search_budget,
            nb::arg("sink_neutral_rotations") = true,
            nb::arg("min_equal_width") = clifft::ActiveWidthScheduleOptions{}.min_equal_width)
        .def_prop_ro("incumbent_peak", &clifft::ActiveWidthSchedulePass::incumbent_peak)
        .def_prop_ro("result_peak", &clifft::ActiveWidthSchedulePass::result_peak)
        .def_prop_ro("incumbent_dense_work", &clifft::ActiveWidthSchedulePass::incumbent_dense_work)
        .def_prop_ro("result_dense_work", &clifft::ActiveWidthSchedulePass::result_dense_work)
        .def_prop_ro("applied", &clifft::ActiveWidthSchedulePass::applied)
        .def_prop_ro("swept_ops", &clifft::ActiveWidthSchedulePass::swept_ops)
        .def_prop_ro("classification_probes",
                     &clifft::ActiveWidthSchedulePass::classification_probes)
        .def("__repr__", [](const clifft::ActiveWidthSchedulePass& p) {
            return "ActiveWidthSchedulePass(incumbent_peak=" + std::to_string(p.incumbent_peak()) +
                   ", result_peak=" + std::to_string(p.result_peak()) +
                   ", applied=" + (p.applied() ? "True" : "False") + ")";
        });

    nb::class_<clifft::RemoveNoisePass, clifft::HirPass>(
        m, "RemoveNoisePass",
        "Strips all stochastic noise and readout noise ops from the HIR.\n"
        "Not included in the default pass list and not accepted by compile():\n"
        "run it on the traced HIR and call lower(). Used internally by\n"
        "compute_reference_syndrome() for noiseless reference shots.")
        .def(nb::init<>());

    nb::class_<clifft::DropNonUnitaryPass, clifft::HirPass>(
        m, "DropNonUnitaryPass",
        "Drops non-evolution HIR ops so the remaining program is a unitary skeleton.\n"
        "Not included in the default pass list, not semantics-preserving, and not\n"
        "accepted by compile(): run it on the traced HIR and call lower().")
        .def(nb::init<>());

    m.def(
        "compute_reference_syndrome",
        [](const clifft::HirModule& hir, bool runtime_frame) {
            clifft::ReferenceSyndrome ref;
            {
                nb::gil_scoped_release release;
                ref = clifft::compute_reference_syndrome(hir, nullptr, {}, runtime_frame);
            }
            nb::dict d;
            d["detectors"] = nb::cast(std::move(ref.detectors));
            d["observables"] = nb::cast(std::move(ref.observables));
            return d;
        },
        nb::arg("hir"), nb::kw_only(), nb::arg("runtime_frame") = false,
        "Compute noiseless reference syndrome for an HirModule.\n\n"
        "Removes stochastic and readout noise and samples one shot at seed 0.\n"
        "Does not check determinism; coherent rotations remain. For coherent\n"
        "errors, pass the intended ideal circuit's HIR instead. Pass\n"
        "runtime_frame=True to allow a runtime Clifford frame for the reference\n"
        "shot (required for non-Pauli conditioned gates).\n"
        "Returns a dict with 'detectors' and 'observables' lists.");

    nb::class_<clifft::HirPassManager>(m, "HirPassManager",
                                       "Runs a sequence of optimization passes over an HirModule.")
        .def(nb::init<>())
        .def(
            "add",
            [](clifft::HirPassManager& pm, clifft::HirPass& hir_pass) { pm.add_pass(hir_pass); },
            nb::arg("hir_pass"), nb::keep_alive<1, 2>(),
            "Add an optimization pass. Passes run in the order added.")
        .def(
            "run", [](clifft::HirPassManager& pm, clifft::HirModule& hir) { pm.run(hir); },
            nb::arg("hir"), "Run all passes on the HIR module in sequence.");

    m.def(
        "default_hir_pass_manager",
        [](nb::sequence overrides, bool runtime_frame) {
            if (nb::len(overrides) == 0) {
                return nb::cast(
                    clifft::default_hir_pass_manager(/*include_schedule=*/true, runtime_frame),
                    nb::rv_policy::move);
            }
            const auto enabled = [runtime_frame](const clifft::PassInfo& info) {
                return info.default_enabled &&
                       (!runtime_frame || clifft::is_runtime_frame_compatible(info));
            };
            std::array<nb::object, clifft::kNumRegisteredPasses> replacements;
            const auto module = nb::module_::import_("clifft._clifft_core");
            for (nb::handle pass : overrides) {
                if (!nb::isinstance<clifft::HirPass>(pass)) {
                    throw nb::type_error("overrides must contain HIR pass instances");
                }
                bool matched = false;
                for (size_t i = 0; i < clifft::kNumRegisteredPasses; ++i) {
                    const auto& info = clifft::kRegisteredPasses[i];
                    if (!nb::isinstance(pass, module.attr(info.name.data()))) {
                        continue;
                    }
                    if (!enabled(info)) {
                        throw std::invalid_argument(
                            std::string(info.name) +
                            (runtime_frame && info.default_enabled
                                 ? " is not in the runtime-frame default HIR pipeline"
                                 : " is not a default HIR pass"));
                    }
                    if (replacements[i].is_valid()) {
                        throw std::invalid_argument("Duplicate override for " +
                                                    std::string(info.name));
                    }
                    replacements[i] = nb::borrow(pass);
                    matched = true;
                    break;
                }
                if (!matched) {
                    throw std::invalid_argument("Override is not a registered default HIR pass");
                }
            }
            auto result = nb::cast(clifft::HirPassManager{}, nb::rv_policy::move);
            auto& manager = nb::cast<clifft::HirPassManager&>(result);
            for (size_t i = 0; i < clifft::kNumRegisteredPasses; ++i) {
                const auto& info = clifft::kRegisteredPasses[i];
                if (replacements[i].is_valid()) {
                    // add() retains each pass even if the caller clears the overrides list.
                    result.attr("add")(replacements[i]);
                } else if (enabled(info)) {
                    manager.add_pass(info.make());
                }
            }
            return result;
        },
        nb::kw_only(), nb::arg("overrides") = nb::tuple(), nb::arg("runtime_frame") = false,
        nb::sig("def default_hir_pass_manager(*, overrides: collections.abc.Sequence[HirPass] = "
                "(), runtime_frame: bool = False) -> HirPassManager"),
        "Return the default pipeline, replacing selected passes in their original slots.\n\n"
        "Pass runtime_frame=True to omit passes that reorder measurements across\n"
        "commuting T regions, matching staged runtime Clifford-frame lowering.\n"
        "Overrides must be instances of distinct pass types enabled in the selected\n"
        "pipeline. The manager retains these instances; their statistics remain\n"
        "available after a run.");

    m.def(
        "active_width_trace",
        [](const clifft::HirModule& hir) {
            clifft::ActiveWidthTrace trace;
            {
                nb::gil_scoped_release release;
                trace = clifft::analyze_active_width(hir);
            }
            nb::list widths;
            nb::list effects;
            for (const clifft::WidthTransition& transition : trace.transitions) {
                widths.append(transition.after);
                effects.append(width_effect_to_str(transition.effect));
            }
            nb::dict d;
            d["initial"] = trace.initial_width;
            d["peak"] = trace.peak_width;
            d["final"] = trace.final_width;
            d["widths"] = widths;
            d["effects"] = effects;
            return d;
        },
        nb::arg("hir"),
        "Structural active-width trace of an HIR module, without lowering it "
        "to an executable program.\n\n"
        "Returns a dict with 'initial', 'peak', and 'final' width, plus "
        "per-op 'widths' (the width after each op) and 'effects' (a "
        "lower-case effect name per op).");

    nb::class_<PyPlanView>(
        m, "PlanView",
        "Read-only metrics and inspection for one compiled executable.\n\n"
        "Obtained from Program.sampling_plan() or Program.original_plan. The view keeps "
        "its Program alive. Pass the Program to sampling and exact-query functions.")
        .def_prop_ro(
            "peak_active_width", [](const PyPlanView& v) { return v.plan->peak_active_width(); },
            "Largest active width reached by this executable. With a runtime Clifford frame "
            "this is an upper bound; shots can stay narrower.")
        .def_prop_ro(
            "uses_runtime_frame", [](const PyPlanView& v) { return v.plan->uses_runtime_frame(); },
            "Whether this executable keeps a runtime Clifford frame.")
        .def_prop_ro(
            "num_actions", [](const PyPlanView& v) { return v.plan->num_actions(); },
            "Number of actions in this executable.")
        .def_ro("reconstruction_selected", &PyPlanView::reconstruction_selected,
                "Whether this view describes a reconstructed executable.")
        .def_ro("fallback_reason", &PyPlanView::fallback_reason,
                "Why sampling uses the original executable. Empty when reconstruction is "
                "selected or the original_plan view is requested explicitly.")
        .def(
            "inspect", [](const PyPlanView& v) { return v.plan->inspect(); },
            "Diagnostic text for this executable. The format is intended for human inspection.")
        .def(
            "inspect_action",
            [](const PyPlanView& v, size_t action) { return v.plan->inspect_action(action); },
            nb::arg("action"), "Diagnostic text for one action in this executable.")
        .def("__repr__", [](const PyPlanView& v) {
            return "PlanView(" + std::to_string(v.plan->num_actions()) +
                   " actions, peak_active_width=" + std::to_string(v.plan->peak_active_width()) +
                   ")";
        });

    nb::class_<clifft::Program>(
        m, "Program",
        "A reusable compiled program.\n\n"
        "peak_active_width, num_actions, and inspection describe full-output sampling, "
        "as used by sample() by default. Use sampling_plan(keep_records=...) for selective "
        "or survivor sampling and original_plan for exact queries and fixed-fault sampling. "
        "Circuit counts "
        "and noise-site probabilities retain their original meanings.")
        .def_prop_ro(
            "peak_active_width",
            [](const clifft::Program& p) { return p.sampling_plan(true).peak_active_width(); },
            "Largest active width reached by the full-output sampling executable.")
        .def_prop_ro(
            "peak_rank",
            [](const clifft::Program& p) {
                if (PyErr_WarnEx(PyExc_DeprecationWarning,
                                 "Program.peak_rank is deprecated; use peak_active_width", 1) < 0) {
                    throw nb::python_error();
                }
                return p.sampling_plan(true).peak_active_width();
            },
            "Deprecated alias for peak_active_width.")
        .def_prop_ro("num_qubits", [](const clifft::Program& p) { return p.num_qubits(); })
        .def_prop_ro("num_measurements",
                     [](const clifft::Program& p) { return p.num_visible_records(); })
        .def_prop_ro(
            "num_hidden_measurements",
            [](const clifft::Program& p) { return p.num_hidden_records(); },
            "Hidden measurement count in the original executable used by replay.")
        .def_prop_ro("num_detectors", [](const clifft::Program& p) { return p.num_detectors(); })
        .def_prop_ro("num_observables",
                     [](const clifft::Program& p) { return p.num_observables(); })
        .def_prop_ro("num_exp_vals", [](const clifft::Program& p) { return p.num_exp_vals(); })
        .def_prop_ro("has_postselection",
                     [](const clifft::Program& p) { return p.has_postselection(); })
        .def_prop_ro(
            "runtime_frame_fallback_reason",
            [](const clifft::Program& p) { return p.runtime_frame_fallback_reason(); },
            "Why the original plan keeps no runtime Clifford frame. Empty when it keeps one.")
        .def_prop_ro(
            "num_actions",
            [](const clifft::Program& p) { return p.sampling_plan(true).num_actions(); },
            "Number of actions in the full-output sampling executable.")
        .def_prop_ro(
            "noise_site_probabilities",
            [](const clifft::Program& p) {
                auto probabilities = p.original().noise_site_probabilities();
                const size_t size = probabilities.size();
                return vec_to_numpy(std::move(probabilities), {size});
            },
            nb::rv_policy::move,
            "Per-site total fault probabilities in the original executable: quantum noise sites "
            "followed by readout noise.")
        .def(
            "inspect", [](const clifft::Program& p) { return p.sampling_plan(true).inspect(); },
            "Diagnostic text for the full-output sampling executable.\n\n"
            "The format is intended for human inspection. Use sampling_plan(keep_records=...) "
            "to inspect selective or survivor sampling, or original_plan for exact queries and "
            "fixed-fault sampling.")
        .def(
            "inspect_action",
            [](const clifft::Program& p, size_t action) {
                return p.sampling_plan(true).inspect_action(action);
            },
            nb::arg("action"),
            "Diagnostic text for one action in the full-output sampling executable.")
        .def_prop_ro(
            "original_plan",
            [](const clifft::Program& p) { return PyPlanView{&p.original(), false, {}}; },
            nb::keep_alive<0, 1>(),
            "Read-only view of the original executable used by exact queries, replay, "
            "and fixed-fault sampling. Raises OverflowError if the original plan was too wide.")
        .def(
            "sampling_plan",
            [](const clifft::Program& p, const RecordOption& option) {
                const bool keep_records = parse_record_option(option).measurements();
                return PyPlanView{&p.sampling_plan(keep_records),
                                  p.uses_reconstruction(keep_records),
                                  p.reconstruction_fallback_reason(keep_records)};
            },
            nb::kw_only(), nb::arg("keep_records"), nb::keep_alive<0, 1>(),
            nb::sig("def sampling_plan(self, *, keep_records: bool | "
                    "typing.Literal['all', 'syndromes', 'measurements']) -> clifft.PlanView"),
            "Return a read-only view of the compiled plan selected for ordinary CPU sampling.\n\n"
            "Compilation selects the executable for each output mode. Raises OverflowError "
            "if no plan fits the requested mode. The view reports the compiled action count "
            "before output preparation removes unused actions.\n\n"
            "Args:\n"
            "    keep_records: Required output choice. Match the sampling call's keep_records "
            "argument (True by default for sample(), False for sample_survivors()).\n\n"
            "Returns:\n"
            "    A PlanView with metrics, inspection methods, and reconstruction diagnostics.")
        .def("__repr__", [](const clifft::Program& p) {
            if (!p.has_sampling_plan(true)) {
                const auto& syndromes = p.sampling_plan(false);
                return "Program(" + std::to_string(syndromes.num_actions()) +
                       " survivor actions, survivor_peak_active_width=" +
                       std::to_string(syndromes.peak_active_width()) + ", " +
                       std::to_string(p.num_visible_records()) +
                       " measurements, records_plan=unavailable, original_plan=unavailable)";
            }
            const auto& records = p.sampling_plan(true);
            std::string text =
                "Program(" + std::to_string(records.num_actions()) +
                " actions, peak_active_width=" + std::to_string(records.peak_active_width()) +
                ", " + std::to_string(p.num_visible_records()) + " measurements";
            if (!p.has_original()) {
                text += ", original_plan=unavailable";
            } else if (p.original().peak_active_width() != records.peak_active_width()) {
                text += ", original_peak_active_width=" +
                        std::to_string(p.original().peak_active_width());
            }
            if (!p.has_sampling_plan(false)) {
                text += ", survivor_plan=unavailable";
            } else if (p.sampling_plan(false).peak_active_width() != records.peak_active_width()) {
                text += ", survivor_peak_active_width=" +
                        std::to_string(p.sampling_plan(false).peak_active_width());
            }
            return text + ")";
        });

    m.def(
        "lower",
        [](const clifft::HirModule& hir, std::optional<std::vector<uint8_t>> postselection_mask,
           std::optional<std::vector<uint8_t>> expected_detectors,
           std::optional<std::vector<uint8_t>> expected_observables, bool runtime_frame) {
            nb::gil_scoped_release release;
            static constexpr uint8_t kZeroFlag = 0;
            auto to_span = [&](const std::optional<std::vector<uint8_t>>& opt) {
                if (!opt.has_value()) {
                    return std::span<const uint8_t>{};
                }
                if (opt->empty()) {
                    return std::span<const uint8_t>(&kZeroFlag, 1);
                }
                return std::span<const uint8_t>(*opt);
            };
            clifft::sampling::ExecutablePlan plan(clifft::sampling::plan_sampling(
                hir, {.postselection_mask = to_span(postselection_mask),
                      .expected_detectors = to_span(expected_detectors),
                      .expected_observables = to_span(expected_observables),
                      .runtime_frame = runtime_frame}));
            if (!runtime_frame) {
                return clifft::Program(std::move(plan));
            }
            const std::string_view unsupported =
                clifft::sampling::runtime_frame_unsupported_reason(hir);
            return clifft::Program(
                std::move(plan),
                std::string(unsupported.empty()
                                ? "no T region or conditioned gate needs a runtime Clifford frame"
                                : unsupported));
        },
        nb::arg("hir"), nb::arg("postselection_mask") = nb::none(),
        nb::arg("expected_detectors") = nb::none(), nb::arg("expected_observables") = nb::none(),
        nb::kw_only(), nb::arg("runtime_frame") = false,
        "Lower a Heisenberg IR module to an executable sampling program.\n\n"
        "Args:\n"
        "    hir: The Heisenberg IR module to lower.\n"
        "    postselection_mask: Optional list of uint8 flags, one per detector.\n"
        "        Defaults to hir.postselection_mask when None.\n"
        "    expected_detectors: Optional noiseless reference parities for detectors.\n"
        "        Defaults to hir.expected_detectors when None.\n"
        "    expected_observables: Optional noiseless reference parities for observables.\n"
        "        Defaults to hir.expected_observables when None.\n"
        "    runtime_frame: If True, plan shot-dependent T regions and conditioned\n"
        "        Clifford gates on a runtime Clifford frame (required for non-Pauli\n"
        "        conditioned gates). When the resulting plan does not use a runtime\n"
        "        frame, program.runtime_frame_fallback_reason explains why.\n");

    m.def(
        "_prepare_hir_for_lowering",
        [](const std::string& stim_text, std::vector<uint8_t> expected_detectors,
           std::vector<uint8_t> expected_observables, bool normalize_syndromes,
           clifft::HirPassManager* hir_passes, std::vector<uint8_t> postselection_mask) {
            clifft::HirModule hir;
            {
                nb::gil_scoped_release release;
                hir =
                    prepare_hir_for_lowering(stim_text, postselection_mask, normalize_syndromes,
                                             hir_passes, expected_detectors, expected_observables);
            }
            return nb::make_tuple(std::move(hir), std::move(expected_detectors),
                                  std::move(expected_observables));
        },
        nb::arg("stim_text"), nb::arg("expected_detectors") = std::vector<uint8_t>{},
        nb::arg("expected_observables") = std::vector<uint8_t>{},
        nb::arg("normalize_syndromes") = false, nb::arg("hir_passes") = nb::none(),
        nb::arg("postselection_mask") = std::vector<uint8_t>{});

    m.def(
        "compile",
        [](const std::string& stim_text, std::vector<uint8_t> postselection_mask,
           std::vector<uint8_t> expected_detectors, std::vector<uint8_t> expected_observables,
           bool normalize_syndromes, clifft::HirPassManager* hir_passes,
           const BoolOrAutoOption& reconstruction_option, const std::string& input_format,
           const BoolOrAutoOption& runtime_frame_option) {
            const auto reconstruction =
                parse_bool_or_auto_option(reconstruction_option, "reconstruction");
            const auto runtime_frame =
                parse_bool_or_auto_option(runtime_frame_option, "runtime_frame");
            if (input_format != "stim" && input_format != "qasm2") {
                throw std::invalid_argument("input_format must be 'stim' or 'qasm2'");
            }
            nb::gil_scoped_release release;
            const auto circuit = input_format == "stim" ? clifft::parse(stim_text)
                                                        : clifft::parse_qasm2(stim_text).circuit;
            const auto prepared = prepare_circuit_for_lowering(
                circuit, postselection_mask, normalize_syndromes, hir_passes, expected_detectors,
                expected_observables, reconstruction != false, runtime_frame != false);
            return clifft::Program::compile(circuit, prepared.hir, reconstruction, {},
                                            runtime_frame, prepared.unoptimized);
        },
        nb::arg("stim_text"), nb::arg("postselection_mask") = std::vector<uint8_t>{},
        nb::arg("expected_detectors") = std::vector<uint8_t>{},
        nb::arg("expected_observables") = std::vector<uint8_t>{},
        nb::arg("normalize_syndromes") = false, nb::arg("hir_passes") = nb::none(), nb::kw_only(),
        nb::arg("reconstruction") = BoolOrAutoOption(std::string("auto")),
        nb::arg("input_format") = std::string("stim"),
        nb::arg("runtime_frame") = BoolOrAutoOption(false),
        "Compile a quantum circuit string to an executable program.\n\n"
        "Compilation plans optimized HIR and prepares it for Clifft's sampler.\n"
        "\n"
        "When normalize_syndromes=True, a noiseless reference shot is\n"
        "executed internally to extract expected detector and observable\n"
        "parities. Detectors and observables are then XOR-normalized so\n"
        "that 0 means 'matches noiseless reference' and 1 means 'error'.\n"
        "This does not check determinism; coherent error rotations remain.\n"
        "For coherent errors, supply expected parities from the ideal circuit.\n"
        "\n"
        "Args:\n"
        "    stim_text: Circuit in .stim or OpenQASM 2 format.\n"
        "    postselection_mask: Optional list of uint8 flags, one per detector.\n"
        "        Detectors where mask[i] != 0 become post-selection checks\n"
        "        that abort the shot early if their parity is non-zero.\n"
        "    expected_detectors: Optional noiseless reference parities for detectors.\n"
        "    expected_observables: Optional noiseless reference parities for observables.\n"
        "    normalize_syndromes: If True, auto-compute reference parities from a\n"
        "        noiseless reference shot (mutually exclusive with explicit parities).\n"
        "    hir_passes: Optional HirPassManager of optimization passes for the\n"
        "        ordinary plan. A pass that changes the sampling distribution\n"
        "        raises ValueError.\n"
        "    reconstruction: 'auto' (default), True, or False. 'auto' selects bounded\n"
        "        output-specific CPU sampling plans when they reduce active width or\n"
        "        estimated work without harming postselected rejection. True uses\n"
        "        the full reconstruction budget for strictly narrower plans; False\n"
        "        uses the original plan for all outputs.\n"
        "    input_format: 'stim' (default) or 'qasm2'.\n"
        "    runtime_frame: False (default), True, or 'auto'. Plans signed T\n"
        "        regions and conditioned gates on a runtime Clifford frame; see\n"
        "        clifft.compile().\n");

    m.def(
        "sample",
        [](const clifft::Program& owner, uint32_t shots, std::optional<uint64_t> seed,
           const ThreadOption& thread_option,
           const std::optional<std::tuple<int64_t, int64_t>>& thread_layout_option,
           std::optional<int64_t> intra_shot_min_active_width, const BatchOption& batch_option,
           std::optional<double> tuning_budget_seconds, const RecordOption& keep_records,
           bool bit_packed, const BoolOrAutoOption& sharing_option,
           const BoolOrAutoOption& group_by_noise_option,
           const NoisePreparationOption& noise_preparation_option, int64_t max_worker_state_bytes,
           const ExecutionOption& execution) {
            const auto outputs = parse_record_option(keep_records, bit_packed);
            if (!outputs.rows()) {
                throw std::invalid_argument("keep_records=False requires a survivor sampling API");
            }
            if (owner.has_postselection()) {
                const auto choice = nb::repr(nb::cast(keep_records));
                throw nb::value_error(
                    (std::string("sample() cannot be used with post-selected programs because it "
                                 "returns a fixed number of rows and cannot discard shots. "
                                 "Use sample_survivors(program, shots, keep_records=") +
                     choice.c_str() + ") instead.")
                        .c_str());
            }
            const auto options = parse_sampling_options(
                thread_option, thread_layout_option, intra_shot_min_active_width, batch_option,
                tuning_budget_seconds, sharing_option, group_by_noise_option,
                noise_preparation_option, max_worker_state_bytes, execution);
            clifft::sampling::SamplingResult result;
            {
                nb::gil_scoped_release release;
                result = clifft::sample(owner, shots, seed, outputs, options);
            }
            return sampling_result_to_python(std::move(result), owner, shots, outputs);
        },
        nb::arg("program"), nb::arg("shots"), nb::arg("seed") = nb::none(),
        nb::arg("threads") = int64_t{1}, nb::arg("thread_layout") = nb::none(),
        nb::arg("intra_shot_min_active_width") = nb::none(),
        nb::arg("batch_size") = BatchOption{std::string{"auto"}}, nb::kw_only(),
        nb::arg("tuning_budget_seconds") = nb::none(), nb::arg("keep_records") = RecordOption{true},
        nb::arg("bit_packed") = false, nb::arg("sharing") = BoolOrAutoOption{std::string{"auto"}},
        nb::arg("group_by_noise") = BoolOrAutoOption{std::string{"auto"}},
        nb::arg("noise_preparation").noconvert() = NoisePreparationOption{std::string{"auto"}},
        nb::arg("max_worker_state_bytes") = clifft::sampling::kDefaultSharedWorkerStateBudget,
        nb::arg("execution") = "auto",
        nb::sig("def sample(program: Program, shots: int, seed: int | None = None, "
                "threads: int | typing.Literal['auto'] = 1, "
                "thread_layout: tuple[int, int] | None = None, "
                "intra_shot_min_active_width: int | None = None, "
                "batch_size: int | typing.Literal['auto'] = 'auto', *, "
                "tuning_budget_seconds: float | None = None, "
                "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = True, "
                "bit_packed: bool = False, "
                "sharing: bool | typing.Literal['auto'] = 'auto', "
                "group_by_noise: bool | typing.Literal['auto'] = 'auto', "
                "noise_preparation: NoisePreparation | typing.Literal['auto'] = 'auto', "
                "max_worker_state_bytes: int = 67108864, "
                "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
                "clifft.SampleResult"),
        "Run a compiled program and return a SampleResult.\n\n"
        "Use program.sampling_plan(keep_records=keep_records) to inspect the selected "
        "compiled sampling variant and its active width. Output preparation can remove "
        "actions from that plan before execution.\n\n"
        "Raises ValueError for post-selected programs because fixed-row output\n"
        "cannot represent discarded shots. Use sample_survivors() instead.\n\n"
        "If seed is None (default), uses hardware entropy. threads is a positive\n"
        "total worker budget or 'auto' to use the implementation-reported hardware\n"
        "concurrency; it defaults to 1. Automatic scheduling uses either cross-shot\n"
        "or intra-shot workers. thread_layout=(shot_workers, intra_shot_workers)\n"
        "overrides that choice and ignores threads; intra-shot counts above 1\n"
        "require OpenMP support. intra_shot_min_active_width overrides the\n"
        "default threshold of 18 for an explicit layout. batch_size='auto'\n"
        "selects scalar, packed, or shared execution; 1 forces scalar execution.\n"
        "With sharing='auto' or False, a positive integer requests an ordinary packed\n"
        "lane-capacity limit (clamped to 2048); with sharing=True, it sets the shared\n"
        "batch capacity. Seeded results replay within one execution configuration, but\n"
        "individual rows may differ between scalar, packed, and shared modes or\n"
        "different capacities or noise preparations.\n\n"
        "With batch_size='auto', changing threads can change seeded results.\n\n"
        "sharing='auto' lets Clifft select execution, True requires supported shared\n"
        "execution (using packed classical batches on width-zero plans), and False\n"
        "disables sharing. group_by_noise=True partitions shots upfront by their effect\n"
        "on future rotation signs and requires sharing=True. noise_preparation accepts\n"
        "a NoisePreparation member or 'auto' when batching is active; on width-zero\n"
        "plans 'auto' selects it from the expected faults in one batch.\n"
        "max_worker_state_bytes (default 64 MiB) bounds each shared worker's quantum\n"
        "state pool (requiring room for at least two states on nonzero-width plans);\n"
        "exceeding it during a split raises RuntimeError. Effective settings are\n"
        "recorded on result.execution.\n\n"
        "execution='tune' times candidate configurations before running all requested "
        "shots with the fastest. It varies any of batch_size, sharing, group_by_noise, "
        "and noise_preparation left on 'auto' and keeps explicit overrides. "
        "tuning_budget_seconds is a soft calibration deadline, defaulting to 0.25 seconds. "
        "Trials are extra work and are excluded from returned rows and counts. The selected "
        "configuration and timings are in result.batch_tuning. Timing-based selection need "
        "not replay for a fixed seed.\n\n"
        "execution=result.execution runs with the CPU settings an earlier result recorded: "
        "its batch size, sharing, grouping, noise preparation, worker layout, and state "
        "budget. It repeats a calibrated call without calibrating again, and with the same "
        "program, shots, seed, and outputs it returns the same rows. threads is then "
        "ignored, and the settings it replaces must keep their defaults.\n\n"
        "keep_records=True or 'all' retains all outputs; 'syndromes' retains detectors "
        "and observables; 'measurements' retains measurements. False is rejected. "
        "bit_packed=True returns uint8 b8 rows with little-endian bits and zero padding. "
        "Omitted arrays have zero rows and preserve their declared column width.\n\n"
        "Returns a SampleResult with .measurements, .detectors, .observables attributes.\n"
        "Supports tuple unpacking: m, d, o = clifft.sample(prog, shots)");

    m.def(
        "sample_k",
        [](const clifft::Program& owner, uint32_t shots, uint32_t k, std::optional<uint64_t> seed,
           const ThreadOption& thread_option,
           const std::optional<std::tuple<int64_t, int64_t>>& thread_layout_option,
           std::optional<int64_t> intra_shot_min_active_width, const BatchOption& batch_option,
           std::optional<double> tuning_budget_seconds, const RecordOption& keep_records,
           bool bit_packed, const ExecutionOption& execution) {
            const auto outputs = parse_record_option(keep_records, bit_packed);
            if (!outputs.rows()) {
                throw std::invalid_argument("keep_records=False requires a survivor sampling API");
            }
            (void)owner.original();
            if (owner.has_postselection()) {
                const auto choice = nb::repr(nb::cast(keep_records));
                throw nb::value_error(
                    (std::string("sample_k() cannot be used with post-selected programs because it "
                                 "returns a fixed number of rows and cannot discard shots. "
                                 "Use sample_k_survivors(program, shots, k, keep_records=") +
                     choice.c_str() + ") instead.")
                        .c_str());
            }
            const auto options = parse_fixed_fault_options(
                thread_option, thread_layout_option, intra_shot_min_active_width, batch_option,
                tuning_budget_seconds, execution);
            clifft::sampling::SamplingResult result;
            {
                nb::gil_scoped_release release;
                result = clifft::sampling::sample_k(
                    owner
                        .sampling_preparation(outputs,
                                              {.early_postselection = false, .fixed_faults = true})
                        .plan(),
                    shots, k, seed, options.threads, options.thread_layout, options.batch_size,
                    options.tuning_budget_seconds, outputs);
            }
            return sampling_result_to_python(std::move(result), owner, shots, outputs);
        },
        nb::arg("program"), nb::arg("shots"), nb::arg("k"), nb::arg("seed") = nb::none(),
        nb::arg("threads") = int64_t{1}, nb::arg("thread_layout") = nb::none(),
        nb::arg("intra_shot_min_active_width") = nb::none(),
        nb::arg("batch_size") = BatchOption{std::string{"auto"}}, nb::kw_only(),
        nb::arg("tuning_budget_seconds") = nb::none(), nb::arg("keep_records") = RecordOption{true},
        nb::arg("bit_packed") = false, nb::arg("execution") = "auto",
        nb::sig("def sample_k(program: Program, shots: int, k: int, seed: int | None = None, "
                "threads: int | typing.Literal['auto'] = 1, "
                "thread_layout: tuple[int, int] | None = None, "
                "intra_shot_min_active_width: int | None = None, "
                "batch_size: int | typing.Literal['auto'] = 'auto', *, "
                "tuning_budget_seconds: float | None = None, "
                "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = True, "
                "bit_packed: bool = False, "
                "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
                "clifft.SampleResult"),
        "Sample with exactly k forced faults per shot (importance sampling).\n\n"
        "Sites are drawn from the exact conditional Poisson-Binomial\n"
        "distribution. Results are conditioned on K=k and must be combined\n"
        "across strata with P(K=k) weights for correct error rate estimation.\n"
        "Raises ValueError for post-selected programs because fixed-row output\n"
        "cannot represent discarded shots. Use sample_k_survivors() instead.\n\n"
        "For post-selected circuits, weight numerator and denominator\n"
        "separately via sample_k_survivors(): p_fail =\n"
        "sum(P(K=k)*errors_k/shots_k) / sum(P(K=k)*passed_k/shots_k).\n\n"
        "Raises ValueError if the k-fault stratum has zero probability mass\n"
        "(e.g. k exceeds the number of non-zero-probability sites).\n\n"
        "When all site probabilities are equal, an O(k) Fisher-Yates\n"
        "sampler is used automatically. threads is a positive total worker budget\n"
        "or 'auto' to use the implementation-reported hardware concurrency;\n"
        "it defaults to 1. thread_layout=(shot_workers, intra_shot_workers)\n"
        "overrides automatic scheduling. intra_shot_min_active_width overrides\n"
        "the default threshold of 18 for an explicit layout. batch_size='auto'\n"
        "uses the conservative plan policy; 1 forces scalar execution,\n"
        "and a positive integer requests a packed lane-capacity limit.\n\n"
        "With batch_size='auto', changing threads can change seeded results.\n\n"
        "execution='tune' times candidate batch sizes before running all requested shots "
        "with the fastest; an explicit batch_size skips calibration. "
        "tuning_budget_seconds is a soft calibration deadline, defaulting to 0.25 seconds. "
        "Trials are extra work and are excluded from returned rows and counts. "
        "The selected configuration and timings are in result.batch_tuning. "
        "Timing-based selection need not replay for a fixed seed. "
        "execution=result.execution runs with the batch size and worker layout an earlier "
        "result recorded; the settings it replaces must keep their defaults.\n\n"
        "keep_records=True or 'all' retains all outputs; 'syndromes' retains detectors "
        "and observables; 'measurements' retains measurements. False is rejected. "
        "bit_packed=True returns uint8 b8 rows with little-endian bits and zero padding. "
        "Omitted arrays have zero rows and preserve their declared column width.\n\n"
        "Returns a SampleResult with .measurements, .detectors, .observables attributes.\n"
        "Supports tuple unpacking: m, d, o = clifft.sample_k(prog, shots, k)");

    m.def(
        "sample_k_survivors",
        [](const clifft::Program& owner, uint32_t shots, uint32_t k, std::optional<uint64_t> seed,
           const RecordOption& keep_records, const ThreadOption& thread_option,
           const std::optional<std::tuple<int64_t, int64_t>>& thread_layout_option,
           std::optional<int64_t> intra_shot_min_active_width, const BatchOption& batch_option,
           std::optional<double> tuning_budget_seconds, bool bit_packed,
           const ExecutionOption& execution) {
            const auto outputs = parse_record_option(keep_records, bit_packed);
            (void)owner.original();
            const auto options = parse_fixed_fault_options(
                thread_option, thread_layout_option, intra_shot_min_active_width, batch_option,
                tuning_budget_seconds, execution);
            clifft::sampling::SamplingSurvivorResult result;
            {
                nb::gil_scoped_release release;
                const auto& preparation = owner.sampling_preparation(
                    outputs,
                    {.early_postselection = false, .fixed_faults = true, .survivor_counts = true});
                // A frame plan runs on the scalar executor, which samples its own noise.
                const auto* noise =
                    options.batch_size == 1 || shots == 0 || preparation.plan().uses_runtime_frame()
                        ? nullptr
                        : &preparation.noise(clifft::sampling::BatchNoiseMode::Dense);
                result = clifft::sampling::sample_k_survivors(
                    preparation.plan(), shots, k, seed, outputs, options.threads,
                    options.thread_layout, options.batch_size, options.tuning_budget_seconds,
                    noise);
            }
            const size_t rows = outputs.rows() ? result.passed_shots : 0;
            return sampling_result_to_python(std::move(result), owner, rows, outputs);
        },
        nb::arg("program"), nb::arg("shots"), nb::arg("k"), nb::arg("seed") = nb::none(),
        nb::arg("keep_records") = RecordOption{false}, nb::arg("threads") = int64_t{1},
        nb::arg("thread_layout") = nb::none(), nb::arg("intra_shot_min_active_width") = nb::none(),
        nb::arg("batch_size") = BatchOption{std::string{"auto"}}, nb::kw_only(),
        nb::arg("tuning_budget_seconds") = nb::none(), nb::arg("bit_packed") = false,
        nb::arg("execution") = "auto",
        nb::sig("def sample_k_survivors(program: Program, shots: int, k: int, "
                "seed: int | None = None, keep_records: bool | typing.Literal['all', 'syndromes', "
                "'measurements'] = False, "
                "threads: int | typing.Literal['auto'] = 1, "
                "thread_layout: tuple[int, int] | None = None, "
                "intra_shot_min_active_width: int | None = None, "
                "batch_size: int | typing.Literal['auto'] = 'auto', *, "
                "tuning_budget_seconds: float | None = None, bit_packed: bool = False, "
                "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
                "clifft.SampleResult"),
        "Sample survivors with exactly k forced faults per shot.\n\n"
        "Results are conditioned on K=k. To estimate the overall logical\n"
        "error rate across strata, weight numerator and denominator\n"
        "separately to account for k-dependent survival probability:\n"
        "  p_fail = sum(P(K=k)*logical_errors_k/shots_k)\n"
        "         / sum(P(K=k)*passed_k/shots_k)\n\n"
        "Raises ValueError if the k-fault stratum has zero probability mass.\n"
        "threads is a positive total worker budget or 'auto' to use the\n"
        "implementation-reported hardware concurrency; it defaults to 1.\n"
        "thread_layout=(shot_workers, intra_shot_workers) overrides automatic\n"
        "scheduling. intra_shot_min_active_width overrides the default threshold\n"
        "of 18 for an explicit layout. batch_size='auto' uses the conservative\n"
        "plan policy; 1 forces scalar execution, and a positive integer requests\n"
        "a packed lane-capacity limit.\n\n"
        "With batch_size='auto', changing threads can change seeded results.\n\n"
        "execution='tune' times candidate batch sizes before running all requested shots "
        "with the fastest; an explicit batch_size skips calibration. "
        "tuning_budget_seconds is a soft calibration deadline, defaulting to 0.25 seconds. "
        "Trials are extra work and are excluded from returned rows and counts. "
        "The selected configuration and timings are in result.batch_tuning. "
        "Timing-based selection need not replay for a fixed seed. "
        "execution=result.execution runs with the batch size and worker layout an earlier "
        "result recorded; the settings it replaces must keep their defaults.\n\n"
        "Returns a SampleResult. Survivor metadata is always populated via\n"
        ".total_shots, .passed_shots, .discards, .logical_errors, and\n"
        ".observable_ones. Per-shot record arrays\n"
        "(.measurements, .detectors, .observables, .exp_vals) are only\n"
        "selected by keep_records: True or 'all' retains all outputs; 'syndromes' "
        "retains detectors and observables; 'measurements' retains measurements; "
        "False retains no rows. EXP_VAL probes are retained only with all outputs. "
        "bit_packed=True stores uint8 arrays as little-endian b8 rows with zero padding. "
        "Omitted arrays have zero rows and preserve their declared column width.");

    m.def(
        "sample_survivors",
        [](const clifft::Program& owner, uint32_t shots, std::optional<uint64_t> seed,
           const RecordOption& keep_records, const ThreadOption& thread_option,
           const std::optional<std::tuple<int64_t, int64_t>>& thread_layout_option,
           std::optional<int64_t> intra_shot_min_active_width, const BatchOption& batch_option,
           std::optional<double> tuning_budget_seconds, bool bit_packed,
           const BoolOrAutoOption& sharing_option, const BoolOrAutoOption& group_by_noise_option,
           const NoisePreparationOption& noise_preparation_option, int64_t max_worker_state_bytes,
           const ExecutionOption& execution) {
            const auto outputs = parse_record_option(keep_records, bit_packed);
            const auto options = parse_sampling_options(
                thread_option, thread_layout_option, intra_shot_min_active_width, batch_option,
                tuning_budget_seconds, sharing_option, group_by_noise_option,
                noise_preparation_option, max_worker_state_bytes, execution);
            clifft::sampling::SamplingSurvivorResult result;
            {
                nb::gil_scoped_release release;
                result = clifft::sample_survivors(owner, shots, seed, outputs, options);
            }
            const size_t rows = outputs.rows() ? result.passed_shots : 0;
            return sampling_result_to_python(std::move(result), owner, rows, outputs);
        },
        nb::arg("program"), nb::arg("shots"), nb::arg("seed") = nb::none(),
        nb::arg("keep_records") = RecordOption{false}, nb::arg("threads") = int64_t{1},
        nb::arg("thread_layout") = nb::none(), nb::arg("intra_shot_min_active_width") = nb::none(),
        nb::arg("batch_size") = BatchOption{std::string{"auto"}}, nb::kw_only(),
        nb::arg("tuning_budget_seconds") = nb::none(), nb::arg("bit_packed") = false,
        nb::arg("sharing") = BoolOrAutoOption{std::string{"auto"}},
        nb::arg("group_by_noise") = BoolOrAutoOption{std::string{"auto"}},
        nb::arg("noise_preparation").noconvert() = NoisePreparationOption{std::string{"auto"}},
        nb::arg("max_worker_state_bytes") = clifft::sampling::kDefaultSharedWorkerStateBudget,
        nb::arg("execution") = "auto",
        nb::sig("def sample_survivors(program: Program, shots: int, seed: int | None = None, "
                "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = False, "
                "threads: int | typing.Literal['auto'] = 1, "
                "thread_layout: tuple[int, int] | None = None, "
                "intra_shot_min_active_width: int | None = None, "
                "batch_size: int | typing.Literal['auto'] = 'auto', *, "
                "tuning_budget_seconds: float | None = None, bit_packed: bool = False, "
                "sharing: bool | typing.Literal['auto'] = 'auto', "
                "group_by_noise: bool | typing.Literal['auto'] = 'auto', "
                "noise_preparation: NoisePreparation | typing.Literal['auto'] = 'auto', "
                "max_worker_state_bytes: int = 67108864, "
                "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
                "clifft.SampleResult"),
        "Sample shots and return results only for surviving (non-discarded) shots.\n\n"
        "Use program.sampling_plan(keep_records=keep_records) to inspect the selected "
        "compiled sampling variant and its active width. Output preparation can remove "
        "actions from that plan before execution. Match keep_records to this call "
        "(False by default).\n\n"
        "If seed is None (default), uses hardware entropy. threads is a positive\n"
        "total worker budget or 'auto' to use the implementation-reported hardware\n"
        "concurrency; it defaults to 1. thread_layout=(shot_workers,\n"
        "intra_shot_workers) overrides automatic scheduling.\n"
        "intra_shot_min_active_width overrides the default threshold of 18 for\n"
        "an explicit layout. batch_size='auto' selects scalar, packed, or shared execution;\n"
        "1 forces scalar execution. With sharing='auto' or False, a positive integer\n"
        "requests an ordinary packed lane-capacity limit (clamped to 2048); with\n"
        "sharing=True, it sets the shared batch capacity.\n\n"
        "With batch_size='auto', changing threads can change seeded results.\n\n"
        "sharing='auto' lets Clifft select execution, True requires supported shared\n"
        "execution (using packed classical batches on width-zero plans), and False\n"
        "disables sharing. group_by_noise=True partitions surviving shots upfront by\n"
        "their effect on future rotation signs and requires sharing=True.\n"
        "noise_preparation accepts a NoisePreparation member or 'auto' when batching\n"
        "is active; on width-zero plans 'auto' selects it from the expected faults in\n"
        "one batch. max_worker_state_bytes (default 64 MiB) bounds each\n"
        "shared worker's quantum state pool (requiring room for at least two states on\n"
        "nonzero-width plans); exceeding it during a split raises RuntimeError.\n"
        "Effective settings are recorded on result.execution.\n\n"
        "execution='tune' times candidate configurations before running all requested "
        "shots with the fastest. It varies any of batch_size, sharing, group_by_noise, "
        "and noise_preparation left on 'auto' and keeps explicit overrides. "
        "tuning_budget_seconds is a soft calibration deadline, defaulting to 0.25 seconds. "
        "Trials are extra work and are excluded from returned rows and counts. The selected "
        "configuration and timings are in result.batch_tuning. Timing-based selection need "
        "not replay for a fixed seed.\n\n"
        "execution=result.execution runs with the CPU settings an earlier result recorded: "
        "its batch size, sharing, grouping, noise preparation, worker layout, and state "
        "budget. It repeats a calibrated call without calibrating again, and with the same "
        "program, shots, seed, and outputs it returns the same rows. threads is then "
        "ignored, and the settings it replaces must keep their defaults.\n\n"
        "Returns a SampleResult. Survivor metadata is always populated via\n"
        ".total_shots, .passed_shots, .discards, .logical_errors, and\n"
        ".observable_ones. Per-shot record arrays\n"
        "(.measurements, .detectors, .observables, .exp_vals) are only\n"
        "selected by keep_records: True or 'all' retains all outputs; 'syndromes' "
        "retains detectors and observables; 'measurements' retains measurements; "
        "False retains no rows. EXP_VAL probes are retained only with all outputs. "
        "bit_packed=True stores uint8 arrays as little-endian b8 rows with zero padding. "
        "Omitted arrays have zero rows and preserve their declared column width.");

    m.def(
        "get_statevector",
        [](const clifft::Program& owner) {
            const auto& program = owner.original();
            std::vector<std::complex<double>> statevector;
            {
                nb::gil_scoped_release release;
                statevector = clifft::sampling::get_statevector(program);
            }
            const size_t size = statevector.size();
            return vec_to_numpy(std::move(statevector), {size});
        },
        nb::arg("program"),
        "Return a dense representative of a compiled pure-unitary program's final state.\n\n"
        "The result is normalized and defined only up to global phase. Relative amplitudes\n"
        "and phases are preserved, but the global phase may vary across equivalent source\n"
        "circuits, compiler pass configurations, or Clifft versions.");

    m.def(
        "_basis_probabilities_from_bitmasks",
        [](const clifft::Program& owner,
           nb::ndarray<nb::numpy, const uint64_t, nb::shape<-1, -1>, nb::c_contig> basis_masks) {
            const auto& program = owner.original();
            std::vector<double> probs;
            {
                nb::gil_scoped_release release;
                probs = clifft::sampling::basis_probabilities(
                    program, std::span<const uint64_t>(basis_masks.data(), basis_masks.size()),
                    basis_masks.shape(0), basis_masks.shape(1));
            }
            size_t n = probs.size();
            return vec_to_numpy(std::move(probs), {n});
        },
        nb::arg("program"), nb::arg("basis_masks"),
        "Internal helper for clifft.basis_probabilities().");

    m.def(
        "_record_probabilities_from_records",
        [](const clifft::Program& owner,
           nb::ndarray<nb::numpy, const uint8_t, nb::shape<-1, -1>, nb::c_contig> records) {
            const auto& program = owner.original();
            std::vector<double> log_probs;
            {
                nb::gil_scoped_release release;
                log_probs = clifft::sampling::record_log_probabilities(
                    program, std::span<const uint8_t>(records.data(), records.size()),
                    records.shape(0));
            }
            size_t n = log_probs.size();
            return vec_to_numpy(std::move(log_probs), {n});
        },
        nb::arg("program"), nb::arg("records"),
        "Internal helper for clifft.record_probabilities(). Returns log-probabilities; "
        "the Python wrapper exponentiates to linear unless return_log=True.");

    m.def(
        "_replay_record",
        [](const clifft::Program& owner, std::vector<nb::object> record_values) {
            const auto& program = owner.original();
            // Replay is conditional on presampled symbols and can stop at a
            // postselection boundary. Neither is a complete record oracle.
            if (program.num_presampled_symbols() != 0 || program.has_readout_noise() ||
                program.has_instruments() || program.has_postselection()) {
                throw std::invalid_argument(
                    "CPU reference replay requires a noiseless program without instruments "
                    "or postselection");
            }
            const size_t expected =
                static_cast<size_t>(program.num_visible_records()) + program.num_hidden_records();
            if (record_values.size() != expected) {
                throw std::invalid_argument(
                    "forced_records must supply one value per record, visible followed by "
                    "hidden; expected " +
                    std::to_string(expected) + ", got " + std::to_string(record_values.size()));
            }
            std::vector<uint8_t> forced_records;
            forced_records.reserve(expected);
            for (nb::handle value : record_values) {
                // Use the integer protocol so coercible strings and floats cannot become bits.
                nb::object index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
                if (!index.is_valid()) {
                    throw nb::python_error();
                }
                uint8_t bit;
                if (!nb::try_cast(index, bit) || bit > 1) {
                    throw std::invalid_argument("forced_records entries must be 0 or 1");
                }
                forced_records.push_back(bit);
            }
            clifft::sampling::ReplayResult result;
            {
                nb::gil_scoped_release release;
                clifft::sampling::Executor executor(program);
                result = program.uses_runtime_frame() ? executor.replay_frame_shot(forced_records)
                                                      : executor.replay_shot(forced_records);
            }
            nb::dict output;
            output["reachable"] = result.reachable;
            output["log_probability"] = result.log_probability;
            return output;
        },
        nb::arg("program"), nb::arg("forced_records"),
        "Private CPU reference for GPU conformance tests. Forces visible then hidden records; "
        "log_probability is meaningful only when reachable. Noise, instruments and "
        "postselection are unsupported.");
}
