"""Calibration is extra work before one complete production sampling call."""

import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import stim
from conftest import binomial_tolerance
from utils_conformance import assert_joint_distribution, unitary_reference

import clifft


@pytest.fixture(
    params=[
        ("sample", {}),
        ("sample_k", {"k": 1}),
        ("sample_survivors", {"keep_records": False}),
        ("sample_survivors", {"keep_records": True}),
        ("sample_k_survivors", {"k": 1, "keep_records": False}),
        ("sample_k_survivors", {"k": 1, "keep_records": True}),
    ],
    ids=[
        "rows",
        "fixed-fault-rows",
        "counts",
        "survivors",
        "fixed-fault-counts",
        "fixed-fault-survivors",
    ],
)
def sampling_call(request: pytest.FixtureRequest) -> Any:
    name, options = request.param
    survivor = "survivors" in name
    program = clifft.compile(
        "X_ERROR(0.25) 0 1\nH 2\nT 2\nH 2\nEXP_VAL Z2\nM 0 1 2\n"
        "DETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-2]",
        postselection_mask=[1] if survivor else None,
    )

    def call(shots: int, **kwargs: Any) -> clifft.SampleResult:
        return cast(clifft.SampleResult, getattr(clifft, name)(program, shots, **options, **kwargs))

    call.supports_sharing = "k" not in options  # type: ignore[attr-defined]
    return call


@pytest.mark.parametrize("threads", [1, 2])
def test_tuning_runs_requested_shots_and_reports_reusable_configuration(
    sampling_call: Any, threads: int
) -> None:
    shots = 4097
    result = sampling_call(
        shots, seed=82, threads=threads, execution="tune", tuning_budget_seconds=0.25
    )
    report = result.batch_tuning
    assert isinstance(report, clifft.BatchTuningReport)
    assert report.trial_shots > 0
    assert report.sufficient_measurements
    measured_sizes = {trial.batch_size for trial in report.trials if trial.shots_per_second > 0}
    assert report.baseline_batch_size in measured_sizes
    assert len(measured_sizes) >= 2
    assert report.sharing == result.execution.sharing
    assert report.batch_size in measured_sizes
    assert report.batch_size <= shots
    assert report.intra_shot_workers == 1
    assert 1 <= report.shot_workers <= threads
    assert report.noise_preparation == result.execution.noise_preparation
    assert report.group_by_noise == result.execution.group_by_noise
    assert report.elapsed_seconds >= 0
    assert report.trial_shots == sum(t.shots + t.warmup_shots for t in report.trials)
    for trial in report.trials:
        assert isinstance(trial, clifft.BatchTuningTrial)
        assert isinstance(trial.sharing, bool)
        assert (trial.noise_preparation is None) == (trial.batch_size == 1)
        assert not trial.group_by_noise or trial.sharing
        assert trial.shots_per_second >= 0
        assert trial.setup_seconds >= 0
        assert trial.warmup_seconds >= 0
        if trial.used_warmup:
            assert trial.shots == 0
            assert trial.shots_per_second == pytest.approx(
                trial.warmup_shots / trial.warmup_seconds
            )

    pinned = sampling_call(shots, seed=82, execution=result.execution)
    assert pinned.batch_tuning is None
    assert pinned.execution == result.execution
    for field in ("measurements", "detectors", "observables", "exp_vals", "observable_ones"):
        np.testing.assert_array_equal(getattr(result, field), getattr(pinned, field))
    for field in ("total_shots", "passed_shots", "discards", "logical_errors"):
        assert getattr(result, field) == getattr(pinned, field)
    if result.total_shots is None:
        assert result.measurements.shape == (shots, 3)
    else:
        assert result.total_shots == shots
        assert result.passed_shots + result.discards == shots


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("shots", [0, 1, 65, 4097])
def test_recorded_execution_repeats_an_automatic_call(
    sampling_call: Any, shots: int, threads: int
) -> None:
    first = sampling_call(shots, seed=84, threads=threads)
    again = sampling_call(shots, seed=84, execution=first.execution)
    assert again.execution == first.execution
    for field in ("measurements", "detectors", "observables", "exp_vals", "observable_ones"):
        np.testing.assert_array_equal(getattr(first, field), getattr(again, field))
    assert again.passed_shots == first.passed_shots
    # The recorded settings also run a call of another size.
    longer = sampling_call(2 * shots + 3, seed=84, execution=first.execution)
    assert longer.execution.sharing == first.execution.sharing
    assert longer.execution.batch_size <= max(first.execution.batch_size, 2)


@pytest.mark.parametrize(
    "control",
    [
        {"batch_size": 64},
        {"tuning_budget_seconds": 0.1},
        {"thread_layout": (1, 1)},
        {"sharing": False},
        {"group_by_noise": False},
        {"noise_preparation": clifft.NoisePreparation.SPARSE},
    ],
    ids=lambda control: next(iter(control)),
)
def test_recorded_execution_excludes_the_settings_it_replaces(control: dict[str, Any]) -> None:
    program = clifft.compile("H 0\nT 0\nH 0\nM 0")
    execution = clifft.sample(program, 128, seed=1).execution
    with pytest.raises(ValueError, match="execution replaces"):
        clifft.sample(program, 128, seed=1, execution=execution, **control)
    # threads names a budget for automatic selection and is ignored here.
    assert clifft.sample(program, 128, seed=1, threads=4, execution=execution).execution == (
        execution
    )


def test_recorded_execution_keeps_its_state_bound_and_rejects_fixed_fault_sharing() -> None:
    source = "H 0 1\nT 0 1\nDEPOLARIZE1(0.04) 0 1\nH 0 1\nM 0 1\nDETECTOR rec[-1]"
    program = clifft.compile(source, postselection_mask=[1])
    bound = 100 * 4096
    shared = clifft.sample_survivors(
        program, 1301, seed=25, sharing=True, group_by_noise=True, max_worker_state_bytes=bound
    )
    assert shared.execution.group_by_noise
    assert shared.execution.max_worker_state_bytes == bound
    again = clifft.sample_survivors(program, 1301, seed=25, execution=shared.execution)
    assert again.execution == shared.execution
    assert again.passed_shots == shared.passed_shots
    with pytest.raises(ValueError, match="execution replaces"):
        clifft.sample_survivors(
            program, 1301, execution=shared.execution, max_worker_state_bytes=2 * bound
        )
    with pytest.raises(ValueError, match="shared execution"):
        clifft.sample_k_survivors(program, 16, 1, execution=shared.execution)
    detectors = clifft.sample_detectors(clifft.compile(source), 513, seed=3)
    ordinary = clifft.sample(clifft.compile(source), 513, seed=3, keep_records="syndromes")
    np.testing.assert_array_equal(
        detectors,
        clifft.sample_detectors(clifft.compile(source), 513, seed=3, execution=ordinary.execution),
    )


@pytest.mark.parametrize("shots", [0, 1, 257])
def test_zero_budget_uses_automatic_policy_without_trials(sampling_call: Any, shots: int) -> None:
    tuned = sampling_call(shots, seed=83, execution="tune", tuning_budget_seconds=0)
    default = sampling_call(shots, seed=83)
    report = tuned.batch_tuning
    assert report.trials == []
    assert report.trial_shots == 0
    assert report.stop_reason == ("zero_shots" if shots == 0 else "zero_budget")
    np.testing.assert_array_equal(tuned.measurements, default.measurements)
    assert tuned.passed_shots == default.passed_shots


@pytest.mark.parametrize("budget", [-1, float("inf"), float("-inf"), float("nan")])
def test_invalid_budget_is_rejected_before_sampling(sampling_call: Any, budget: float) -> None:
    with pytest.raises(ValueError, match="tuning_budget_seconds"):
        sampling_call(0, execution="tune", tuning_budget_seconds=budget)


@pytest.mark.parametrize("batch_size", ["auto", 1, 64])
def test_budget_requires_calibration(sampling_call: Any, batch_size: str | int) -> None:
    with pytest.raises(ValueError, match="requires execution='tune'"):
        sampling_call(1, batch_size=batch_size, tuning_budget_seconds=0.1)


@pytest.mark.parametrize("batch_size", ["Tune", 0, -1])
def test_invalid_batch_size_is_rejected(sampling_call: Any, batch_size: str | int) -> None:
    with pytest.raises(ValueError, match="batch_size must be a positive integer or 'auto'"):
        sampling_call(1, batch_size=batch_size)


def test_batch_size_tune_names_its_replacement(sampling_call: Any) -> None:
    with pytest.raises(ValueError, match="pass execution='tune' instead"):
        sampling_call(65, batch_size="tune")


def test_unknown_execution_is_rejected(sampling_call: Any) -> None:
    with pytest.raises(ValueError, match="'auto', 'tune', or a SamplingExecution"):
        sampling_call(65, execution="fast")
    with pytest.raises(TypeError):
        sampling_call(65, execution=None)


def test_calibration_keeps_a_requested_batch_size(sampling_call: Any) -> None:
    shots = 4097
    for budget in (0.2, 0.8, 3.2):
        tuned = sampling_call(
            shots, seed=85, batch_size=64, execution="tune", tuning_budget_seconds=budget
        )
        if tuned.batch_tuning.stop_reason in ("completed", "single_candidate"):
            break
    report = tuned.batch_tuning
    assert report.batch_size == report.baseline_batch_size == tuned.execution.batch_size == 64
    assert all(trial.batch_size == 64 for trial in report.trials)
    if sampling_call.supports_sharing:
        # The noise preparation still varies at the requested capacity.
        assert report.stop_reason == "completed"
        assert len({trial.noise_preparation for trial in report.trials}) > 1
    else:
        # Fixed-fault sampling calibrates the batch size alone.
        assert report.stop_reason == "single_candidate"
        assert report.trials == []
    again = sampling_call(shots, seed=85, execution=tuned.execution)
    for field in ("measurements", "detectors", "observables", "exp_vals", "observable_ones"):
        np.testing.assert_array_equal(getattr(tuned, field), getattr(again, field))
    assert again.passed_shots == tuned.passed_shots


def test_calibration_skips_settings_that_do_not_fit_a_requested_capacity() -> None:
    # The bound holds eight states, so no other noise preparation can give
    # each of the 64 requested lanes its own.
    program = clifft.compile("H 0\nT 0\nH 0\nX_ERROR(0.01) 0\nM 0")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = clifft.sample(
            program,
            4096,
            seed=5,
            sharing=True,
            batch_size=64,
            max_worker_state_bytes=8 * 4096,
            execution="tune",
        )
    report = result.batch_tuning
    assert report.stop_reason == "single_candidate"
    assert [(trial.sharing, trial.batch_size) for trial in report.trials] == [(True, 64)]
    assert result.execution.batch_size == 64


def test_calibration_varies_noise_at_the_only_automatic_capacity() -> None:
    # The state bound leaves automatic sizing a single capacity of two lanes.
    program = clifft.compile(
        "H 0 1\nT 0 1\nDEPOLARIZE1(0.04) 0 1\nH 0 1\nM 0 1\nDETECTOR rec[-1]",
        postselection_mask=[1],
    )
    for budget in (0.2, 0.8, 3.2):
        tuned = clifft.sample_survivors(
            program,
            4096,
            seed=3,
            sharing=True,
            max_worker_state_bytes=8192,
            execution="tune",
            tuning_budget_seconds=budget,
        )
        if tuned.batch_tuning.stop_reason == "completed":
            break
    report = tuned.batch_tuning
    assert report.stop_reason == "completed"
    assert {trial.batch_size for trial in report.trials} == {2}
    assert len({trial.noise_preparation for trial in report.trials}) > 1


def test_calibration_leaves_out_a_noise_table_above_its_size_bound() -> None:
    # SITE_ROWS keeps one bit per expression register for every noise outcome,
    # which is under 1 MiB for 2,000 rounds and about 80 MiB for 26,000.
    def tried(rounds: int) -> set[Any]:
        program = clifft.compile("X_ERROR(0.01) 0\nMR 0\n" * rounds)
        for budget in (0.2, 0.8, 3.2):
            tuned = clifft.sample(
                program,
                64,
                seed=9,
                batch_size=64,
                sharing=False,
                execution="tune",
                tuning_budget_seconds=budget,
            )
            if tuned.batch_tuning.stop_reason == "completed":
                break
        assert tuned.batch_tuning.stop_reason == "completed"
        return {trial.noise_preparation for trial in tuned.batch_tuning.trials}

    sparse = {clifft.NoisePreparation.SPARSE, clifft.NoisePreparation.SITE_SPARSE}
    assert tried(2_000) >= sparse | {clifft.NoisePreparation.SITE_ROWS}
    large = tried(26_000)
    assert large >= sparse
    assert clifft.NoisePreparation.SITE_ROWS not in large


@pytest.mark.parametrize("sharing", ["auto", True, False])
def test_calibration_compares_executors_at_a_requested_batch_size(sharing: Any) -> None:
    program = clifft.compile(
        "H 0 1\nT 0 1\nDEPOLARIZE1(0.04) 0 1\nH 0 1\nM 0 1\nDETECTOR rec[-1]",
        postselection_mask=[1],
    )
    for budget in (0.2, 0.8, 3.2):
        tuned = clifft.sample_survivors(
            program,
            8192,
            seed=7,
            batch_size=256,
            sharing=sharing,
            execution="tune",
            tuning_budget_seconds=budget,
        )
        if tuned.batch_tuning.stop_reason == "completed":
            break
    report = tuned.batch_tuning
    assert report.stop_reason == "completed"
    assert tuned.execution.batch_size == 256
    assert {trial.batch_size for trial in report.trials} == {256}
    assert {trial.sharing for trial in report.trials} == (
        {True, False} if sharing == "auto" else {sharing}
    )


def test_insufficient_tuning_warns_and_still_returns_complete_results(sampling_call: Any) -> None:
    with pytest.warns(RuntimeWarning, match="using auto.*Increase tuning_budget_seconds"):
        result = sampling_call(65, seed=87, execution="tune", tuning_budget_seconds=1e-300)
    baseline = sampling_call(65, seed=87)
    report = result.batch_tuning
    assert not report.sufficient_measurements
    assert report.stop_reason == "budget_exhausted"
    assert report.batch_size == report.baseline_batch_size
    assert "sufficient_measurements=False" in repr(report)
    for field in ("measurements", "detectors", "observables", "exp_vals", "observable_ones"):
        np.testing.assert_array_equal(getattr(result, field), getattr(baseline, field))
    for field in ("total_shots", "passed_shots", "discards", "logical_errors"):
        assert getattr(result, field) == getattr(baseline, field)


def test_wide_circuit_skips_calibration_without_a_budget_warning() -> None:
    qubits = " ".join(map(str, range(14)))
    program = clifft.compile(f"H {qubits}\nT {qubits}\nM 0", hir_passes=None, reconstruction=False)
    assert program.peak_active_width == 14
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = clifft.sample(program, 65, execution="tune", sharing=False)
    report = result.batch_tuning
    assert report.stop_reason == "single_candidate"
    assert report.trial_shots == 0
    assert report.trials == []
    assert report.batch_size == 1
    assert result.measurements.shape == (65, 1)


def test_tuning_uses_default_budget_and_entropy() -> None:
    program = clifft.compile("X 0\nM 0")
    result = clifft.sample(program, 65, execution="tune")
    np.testing.assert_array_equal(result.measurements, np.ones((65, 1), dtype=np.uint8))
    assert result.batch_tuning.batch_size in {1, 64, 65}


def test_tuning_preserves_explicit_intra_shot_layout() -> None:
    program = clifft.compile("H 0\nT 0\nH 0\nM 0", hir_passes=None)
    try:
        result = clifft.sample(
            program,
            65,
            thread_layout=(1, 2),
            intra_shot_min_active_width=0,
            execution="tune",
            tuning_budget_seconds=0.01,
        )
    except ValueError as error:
        if str(error) == "thread_layout intra-shot workers require an OpenMP-enabled build":
            pytest.skip(str(error))
        raise
    report = result.batch_tuning
    assert report.batch_size == 1
    assert report.intra_shot_workers == 2
    assert report.stop_reason == "single_candidate"
    assert report.trial_shots == 0
    assert result.measurements.shape == (65, 1)


def test_tuned_sampling_matches_aer_joint_probabilities() -> None:
    source = "H 0 1\nT 0\nCX 0 1\nR_Y(0.17) 1\nH 0"
    expected = np.abs(unitary_reference(source)) ** 2
    result = clifft.sample(
        clifft.compile(source + "\nM 0 1"),
        20_000,
        seed=84,
        threads=2,
        execution="tune",
        tuning_budget_seconds=0.03,
    )
    assert_joint_distribution(result.measurements, expected)


def test_tuned_noise_matches_stim_joint_distribution() -> None:
    circuit = stim.Circuit("H 0\nCX 0 1\nX_ERROR(0.15) 1\nM 0 1")
    shots = 30_000
    reference = circuit.compile_sampler(seed=85).sample(shots).astype(np.uint8)
    outcomes = reference[:, 0] + 2 * reference[:, 1]
    expected = np.bincount(outcomes, minlength=4) / shots
    result = clifft.sample(
        clifft.compile(str(circuit)),
        shots,
        seed=86,
        threads=2,
        execution="tune",
        tuning_budget_seconds=0.03,
    )
    assert_joint_distribution(result.measurements, expected)


def test_shared_row_tuning_reports_when_the_baseline_exceeds_the_output_budget():
    program = clifft.compile(
        "H 0 1 2 3 4 5 6 7\nT 0 1 2 3 4 5 6 7\nM 0 1 2 3 4 5 6 7\n"
        "OBSERVABLE_INCLUDE(127) rec[-1]",
        hir_passes=None,
        reconstruction=False,
    )
    assert program.peak_active_width == 8
    with pytest.warns(RuntimeWarning):
        result = clifft.sample(
            program,
            65536,
            seed=42,
            threads=8,
            execution="tune",
            tuning_budget_seconds=0.1,
            sharing=True,
        )
    assert result.batch_tuning.stop_reason == "output_budget"
    assert result.batch_tuning.trial_shots == 0
    assert result.batch_tuning.batch_size == 8192
    assert result.batch_tuning.shot_workers == 8
    assert result.measurements.shape == (65536, 8)
    assert result.observables.shape == (65536, 128)

    # Automatic sharing can still try the smaller ordinary batches. Exhaust
    # the time budget before timing them to check the automatic fallback.
    with pytest.warns(RuntimeWarning):
        automatic = clifft.sample(
            program, 65536, seed=42, threads=8, execution="tune", tuning_budget_seconds=1e-12
        )
    report = automatic.batch_tuning
    assert report is not None
    assert report.stop_reason == "budget_exhausted"
    assert report.baseline_batch_size < result.batch_tuning.batch_size
    assert automatic.execution == result.execution


def test_auto_sharing_tuning_compares_ordinary_and_shared_candidates() -> None:
    source = (Path(__file__).parents[1] / "fixtures" / "msc_d3.stim").read_text()
    mask = [1] * clifft.trace(clifft.parse(source)).num_detectors
    program = clifft.compile(source, postselection_mask=mask)
    result = clifft.sample_survivors(
        program, 4096, seed=91, threads=1, execution="tune", tuning_budget_seconds=0.25
    )
    report = result.batch_tuning
    assert report is not None
    assert report.sufficient_measurements
    assert {trial.sharing for trial in report.trials} == {False, True}
    assert report.sharing == result.execution.sharing
    replay = clifft.sample_survivors(program, 4096, seed=91, execution=result.execution)
    assert replay.passed_shots == result.passed_shots
    assert replay.logical_errors == result.logical_errors
    np.testing.assert_array_equal(replay.observable_ones, result.observable_ones)


def _build_auto_sharing_tune_circuit(z0: bool, x1: bool, *, noisy: bool) -> str:
    lines = [
        "H 0 1",
        "R_Z(0.19) 0",
        "CX 0 1",
        "R_Z(0.27) 1",
        "H 1",
        "R_Z(0.15) 1",
        "CX 1 2",
    ]
    if noisy:
        lines += ["Z_ERROR(0.15) 0", "X_ERROR(0.25) 1"]
    else:
        if z0:
            lines.append("Z 0")
        if x1:
            lines.append("X 1")
    lines += ["CX 1 2", "H 0 1"]
    if noisy:
        lines += ["M 0 1 2", "DETECTOR rec[-1]", "OBSERVABLE_INCLUDE(0) rec[-3] rec[-2]"]
    return "\n".join(lines)


def test_auto_sharing_tuning_matches_exact_oracle() -> None:
    probs = np.zeros(8, dtype=np.float64)
    for b0, p0 in ((False, 0.85), (True, 0.15)):
        for b1, p1 in ((False, 0.75), (True, 0.25)):
            probs += (
                p0
                * p1
                * (
                    np.abs(unitary_reference(_build_auto_sharing_tune_circuit(b0, b1, noisy=False)))
                    ** 2
                )
            )

    idx = np.arange(8)
    keep_mask = ((idx >> 2) & 1) == 0
    obs0 = ((idx >> 0) & 1) ^ ((idx >> 1) & 1)
    p_pass = float(probs[keep_mask].sum())
    p_obs = float(probs[keep_mask & (obs0 == 1)].sum())

    shots = 16384
    program = clifft.compile(
        _build_auto_sharing_tune_circuit(False, False, noisy=True), postselection_mask=[1]
    )
    result = clifft.sample_survivors(
        program,
        shots,
        seed=97,
        threads=1,
        keep_records=True,
        execution="tune",
        tuning_budget_seconds=0.5,
    )
    report = result.batch_tuning
    assert report is not None
    assert report.sufficient_measurements
    assert {trial.sharing for trial in report.trials} == {False, True}
    assert result.execution is not None
    assert report.sharing == result.execution.sharing

    assert result.passed_shots is not None and result.logical_errors is not None
    assert result.observable_ones is not None
    assert abs(result.passed_shots / shots - p_pass) < binomial_tolerance(p_pass, shots) + 1e-14
    assert result.logical_errors == int(result.observable_ones[0])
    assert abs(result.observable_ones[0] / shots - p_obs) < binomial_tolerance(p_obs, shots) + 1e-14

    assert not result.detectors.any()
    np.testing.assert_array_equal(
        result.observables[:, 0], result.measurements[:, 0] ^ result.measurements[:, 1]
    )
    assert_joint_distribution(result.measurements, np.where(keep_mask, probs, 0.0) / p_pass)
