"""Tests for sampling programs planned with a runtime Clifford frame.

These tests compare programs compiled with ``runtime_frame=True`` with
ordinary ones and with Qiskit Aer through the public sampling functions, on
the scalar, packed and shared executors.
"""

from typing import Literal

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import pauli_error
from utils_qiskit import qiskit_statevector, stim_to_qiskit_noiseless

import clifft
from clifft._clifft_core import _replay_record

# A Bell pair whose T and T_DAG cancel unless the fault flips one sign.
SIGNED_PAIR = (
    "H 0\n"
    "CX 0 1\n"
    "X_ERROR(0.3) 0\n"
    "T 0\n"
    "T_DAG 1\n"
    "MPP X0*X1\n"
    "MPP Y0*X1\n"
    "M 0 1\n"
    "DETECTOR rec[-4]\n"
    "OBSERVABLE_INCLUDE(0) rec[-3]\n"
)

# The same structure where the sign comes from a random stabilizer outcome.
RANDOM_OUTCOME = "H 0 1\nMPP Z0*Z1\nT 0\nT_DAG 1\nH 0 1\nM 0 1\n"

# Each case prepares a stabilizer state, measures a Z-product parity whose
# outcome is random, and applies diagonal gates whose rotation signs depend on
# that outcome: (qubits, preparation, parity qubits, gates after the parity).
PARITY_CASES = {
    "t-pair": (2, "H 0 1", (0, 1), "T 0\nT_DAG 1\nH 0 1"),
    "rz-pair": (2, "H 0 1", (0, 1), "R_Z(0.25) 0\nR_Z(1.75) 1\nH 0 1"),
    "ccz": (3, "H 0 1 2", (0, 1), "CCZ 0 1 2\nH 0 1 2"),
    "ccz-and-t": (4, "H 0 1 2 3\nCX 2 3", (0, 1), "CCZ 0 1 2\nT 3\nH 0 1 2 3"),
}


def _programs(text: str, postselection_mask: list[int] | None = None) -> tuple:
    """The ordinary and the runtime-frame program of one unoptimized circuit."""
    ordinary, frame = (
        clifft.compile(
            text,
            postselection_mask=postselection_mask,
            hir_passes=None,
            reconstruction=False,
            runtime_frame=runtime_frame,
        )
        for runtime_frame in (False, True)
    )
    return ordinary, frame


def _postselected_pairs(active_qubits: int) -> str:
    """Eight signed pairs with one postselected check each.

    Every further qubit carries a T gate between Hadamards and needs an active
    coordinate outside the frame.
    """
    pairs = [(2 * p, 2 * p + 1) for p in range(8)]
    others = range(16, 16 + active_qubits)
    lines = [f"H {a}\nCX {a} {b}\nX_ERROR(0.05) {a}" for a, b in pairs]
    lines += [f"H {q}" for q in others]
    lines += [f"T {a}\nT_DAG {b}" for a, b in pairs]
    lines += [f"T {q}" for q in others]
    lines += [f"MPP X{a}*X{b}\nDETECTOR rec[-1]" for a, b in pairs]
    lines += [f"H {q}\nM {q}\nOBSERVABLE_INCLUDE(0) rec[-1]" for q in others]
    return "\n".join(lines) + "\n"


def _signed_pairs(pairs: int, plain: int, probability: float = 0.05) -> str:
    """Signed pairs, each with one check, and plain qubits with a T gate.

    A pair needs an active qubit in the ordinary plan and none on a runtime
    frame. A plain qubit needs one either way.
    """
    wires = [(2 * p, 2 * p + 1) for p in range(pairs)]
    others = range(2 * pairs, 2 * pairs + plain)
    lines = [f"H {a}\nCX {a} {b}\nX_ERROR({probability}) {a}" for a, b in wires]
    lines += [f"H {q}" for q in others]
    lines += [f"T {a}\nT_DAG {b}" for a, b in wires]
    lines += [f"T {q}" for q in others]
    lines += [f"MPP X{a}*X{b}\nDETECTOR rec[-1]" for a, b in wires]
    lines += [f"H {q}\nM {q}" for q in others]
    return "\n".join(lines) + "\n"


def _pattern_counts(rows: np.ndarray) -> np.ndarray:
    weights = 1 << np.arange(rows.shape[1])
    return np.bincount(rows @ weights, minlength=1 << rows.shape[1])


def _assert_same_distribution(a: np.ndarray, b: np.ndarray) -> None:
    """Two-sample check at six standard deviations for every outcome pattern."""
    counts_a = _pattern_counts(a)
    counts_b = _pattern_counts(b)
    shots = a.shape[0]
    assert b.shape[0] == shots
    pooled = (counts_a + counts_b) / (2 * shots)
    sigma = np.sqrt(2 * pooled * (1 - pooled) / shots)
    assert np.all(np.abs(counts_a - counts_b) / shots <= 6 * sigma + 1e-12)


def _assert_same_survivor_counts(expected: object, actual: object, shots: int) -> None:
    """Two-sample check at six standard deviations for the survivor counts."""
    for attribute in ("passed_shots", "logical_errors"):
        a = getattr(expected, attribute)
        b = getattr(actual, attribute)
        pooled = (a + b) / (2 * shots)
        assert abs(a - b) / shots <= 6 * np.sqrt(2 * pooled * (1 - pooled) / shots)


@pytest.mark.parametrize("plain", [1, 2])
def test_reconstruction_finds_joint_measurements_for_the_requested_outputs(plain: int) -> None:
    # Each pair flips its detector only on a fault, then with probability 1/2.
    # The extra T gates affect measurement records alone.
    text = _signed_pairs(2, plain, probability=0.25)
    program = clifft.compile(text, runtime_frame="auto")
    syndromes = program.sampling_plan(keep_records="syndromes")
    records = program.sampling_plan(keep_records=True)
    assert not program.original_plan.uses_runtime_frame
    assert syndromes.reconstruction_selected and syndromes.uses_runtime_frame
    assert syndromes.peak_active_width == 0
    assert syndromes.selection_reason and not syndromes.fallback_reason
    assert records.uses_runtime_frame == (plain == 1)
    assert records.peak_active_width == 1
    if plain == 2:
        assert records.fallback_reason and not records.reconstruction_selected
        assert records.selection_reason == records.fallback_reason

    shots = 32_768
    result = clifft.sample(program, shots, keep_records="syndromes", seed=47, sharing=False)
    assert result.execution.executor == "packed"
    # The two independent errors give probabilities 7/8 and 1/8 for each bit.
    expected = np.array([49, 7, 7, 1]) / 64
    sigma = np.sqrt(expected * (1 - expected) / shots)
    assert np.all(np.abs(_pattern_counts(result.detectors) / shots - expected) < 6 * sigma)
    if plain == 1:
        full = clifft.sample(program, shots, keep_records=True, seed=47, sharing=False)
        assert full.execution.executor == "packed"
        # H T H followed by a Z measurement gives sin(pi/8)^2.
        p = np.sin(np.pi / 8) ** 2
        assert abs(full.measurements[:, -1].mean() - p) < 6 * np.sqrt(p * (1 - p) / shots)


def test_explicit_search_can_try_joint_readout_even_if_the_original_can_share() -> None:
    text = _signed_pairs(2, 1)
    auto = clifft.compile(text, hir_passes=None, runtime_frame="auto")
    static = auto.sampling_plan(keep_records=False)
    assert static.reconstruction_selected and not static.uses_runtime_frame
    for explicit in (
        clifft.compile(text, hir_passes=None, runtime_frame=True),
        clifft.compile(text, hir_passes=None, runtime_frame="auto", reconstruction=True),
    ):
        joint = explicit.sampling_plan(keep_records=False)
        assert joint.reconstruction_selected and joint.uses_runtime_frame
        assert joint.peak_active_width == 0 < static.peak_active_width


def test_frame_plan_needs_no_active_coordinate() -> None:
    fixed, frame = _programs(SIGNED_PAIR)
    assert fixed.peak_active_width == 1
    assert frame.peak_active_width == 0
    assert "FRAME_CLIFFORD" in frame.inspect()
    assert "FRAME_CLIFFORD" not in fixed.inspect()


@pytest.mark.parametrize("sharing", [False, True])
def test_sample_follows_the_ordinary_plan(sharing: bool) -> None:
    fixed, frame = _programs(SIGNED_PAIR)
    shots = 40_000
    expected = clifft.sample(fixed, shots, seed=11)
    actual = clifft.sample(frame, shots, seed=12, sharing=sharing)
    assert actual.execution.executor == ("shared" if sharing else "scalar")
    _assert_same_distribution(expected.measurements, actual.measurements)
    _assert_same_distribution(
        np.hstack([expected.detectors, expected.observables]),
        np.hstack([actual.detectors, actual.observables]),
    )


def test_sample_is_repeatable_and_a_packed_capacity_runs_scalar() -> None:
    _, frame = _programs(SIGNED_PAIR)
    first = clifft.sample(frame, 512, seed=5)
    again = clifft.sample(frame, 512, seed=5)
    np.testing.assert_array_equal(first.measurements, again.measurements)
    # A single turn does not qualify for joint readout.
    scalar = clifft.sample(frame, 512, seed=5, batch_size=1)
    batched = clifft.sample(frame, 512, seed=5, batch_size=64)
    assert batched.execution.executor == "scalar"
    np.testing.assert_array_equal(scalar.measurements, batched.measurements)
    with pytest.raises(ValueError, match="sharing=True"):
        clifft.sample(frame, 64, seed=5, noise_preparation=clifft.NoisePreparation.DENSE)


@pytest.mark.parametrize("keep_records", [False, True])
def test_sample_survivors_follows_the_ordinary_plan(keep_records: bool) -> None:
    fixed, frame = _programs(SIGNED_PAIR, postselection_mask=[1])
    shots = 40_000
    expected = clifft.sample_survivors(fixed, shots, seed=21, keep_records=keep_records)
    # The automatic choice shares a frame plan at this shot count.
    actual = clifft.sample_survivors(
        frame, shots, seed=22, keep_records=keep_records, sharing=False
    )
    assert actual.execution.executor == "scalar"
    _assert_same_survivor_counts(expected, actual, shots)
    if keep_records:
        assert actual.measurements.shape == (actual.passed_shots, 4)
        assert not actual.detectors.any()


def test_record_probabilities_match_the_ordinary_plan() -> None:
    fixed, frame = _programs(RANDOM_OUTCOME)
    assert frame.peak_active_width < fixed.peak_active_width
    records = [f"{value:03b}" for value in range(8)]
    expected = clifft.record_probabilities(fixed, records)
    actual = clifft.record_probabilities(frame, records)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert actual.sum() == pytest.approx(1.0)


def test_reference_replay_matches_record_probabilities() -> None:
    """The later T gates promote frame coordinates, so the replay grows storage."""
    fixed, frame = _programs("H 0 1\nMPP Z0*Z1\nT 0\nT_DAG 1\nH 0 1\nT 0\nT 1\nH 0 1\nM 0 1\n")
    assert frame.peak_active_width == fixed.peak_active_width == 2
    records = [f"{value:03b}" for value in range(8)]
    expected = clifft.record_probabilities(frame, records)
    for record, probability in zip(records, expected):
        replay = _replay_record(frame, [int(bit) for bit in record])
        actual = np.exp(replay["log_probability"]) if replay["reachable"] else 0.0
        assert actual == pytest.approx(probability, abs=1e-12)


@pytest.mark.parametrize(
    "num_qubits,preparation,parity,gates", PARITY_CASES.values(), ids=PARITY_CASES.keys()
)
def test_record_probabilities_match_qiskit(
    num_qubits: int, preparation: str, parity: tuple[int, ...], gates: str
) -> None:
    """Aer runs the same circuit with the parity copied onto an ancilla."""
    qubits = " ".join(map(str, range(num_qubits)))
    product = "*".join(f"Z{q}" for q in parity)
    fixed, frame = _programs(f"{preparation}\nMPP {product}\n{gates}\nM {qubits}")
    assert frame.peak_active_width < fixed.peak_active_width

    ancilla = num_qubits
    copies = " ".join(f"{q} {ancilla}" for q in parity)
    amplitudes = qiskit_statevector(
        stim_to_qiskit_noiseless(f"{preparation}\nCX {copies}\n{gates}")
    )
    # Record 0 is the parity outcome and record 1 + q is the final measurement
    # of qubit q. Aer's basis index holds qubit q in bit q and the ancilla on top.
    records = [
        str(index >> num_qubits) + "".join(str((index >> q) & 1) for q in range(num_qubits))
        for index in range(2 << num_qubits)
    ]
    expected = np.abs(amplitudes) ** 2
    np.testing.assert_allclose(clifft.record_probabilities(frame, records), expected, atol=1e-12)

    # Shared execution keeps the random parity outcome in each shot's sign bits.
    shots = 100_000
    rows = clifft.sample(frame, shots, seed=9, sharing=True).measurements
    weights = np.array([1 << num_qubits] + [1 << q for q in range(num_qubits)])
    frequencies = np.bincount(rows @ weights, minlength=2 << num_qubits) / shots
    sigma = np.sqrt(expected * (1 - expected) / shots)
    assert np.all(np.abs(frequencies - expected) <= 6 * sigma + 1e-12)


@pytest.mark.parametrize(
    "executor,controls",
    [("scalar", {"batch_size": 1}), ("packed", {"sharing": False}), ("shared", {"sharing": True})],
)
def test_noisy_region_matches_qiskit_density_matrix(executor: str, controls: dict) -> None:
    """A bit flip decides whether the CCZ acts as a CZ or as the identity."""
    preparation, gates, flip = "H 0 2\nCX 0 1", "CCZ 0 1 2\nH 0 1 2", 0.3
    fixed, frame = _programs(f"{preparation}\nX_ERROR({flip}) 1\n{gates}\nM 0 1 2")
    assert frame.peak_active_width < fixed.peak_active_width

    circuit = stim_to_qiskit_noiseless(preparation)
    circuit.append(pauli_error([("X", flip), ("I", 1 - flip)]), [1])
    circuit = circuit.compose(stim_to_qiskit_noiseless(gates))
    circuit.save_probabilities()
    result = AerSimulator(method="density_matrix").run(circuit, shots=1).result()
    expected = np.asarray(result.data()["probabilities"])

    shots = 200_000
    sample = clifft.sample(frame, shots, seed=7, **controls)
    assert sample.execution.executor == executor
    frequencies = _pattern_counts(sample.measurements) / shots
    sigma = np.sqrt(expected * (1 - expected) / shots)
    assert np.all(np.abs(frequencies - expected) <= 6 * sigma)


def test_calibration_tunes_the_shared_capacity_of_a_frame_plan() -> None:
    _, frame = _programs(SIGNED_PAIR, postselection_mask=[1])
    result = clifft.sample_survivors(
        frame, 4096, seed=5, execution="tune", tuning_budget_seconds=0.05
    )
    report = result.batch_tuning
    assert report.sharing is True
    assert result.execution.executor == "shared"
    repeated = clifft.sample_survivors(frame, 4096, seed=5, execution=result.execution)
    assert result.passed_shots == repeated.passed_shots


def test_calibration_drops_noise_groups_that_keep_frame_shots_apart() -> None:
    # Noise decides the sign of a plain rotation in every round, and a sharing
    # key keeps groups apart across frame retirements, so after 32 rounds
    # nearly every shot holds its own state.
    one_round = (
        "H 0 4\nCX 0 1\nX_ERROR(0.3) 0\nT 0 4\nT_DAG 1\nCX 0 1\nH 0 4\nMR 0 1 4\n"
        "H 2\nT 2\nH 2\nX_ERROR(0.3) 2\nT 2\nH 2\nMR 2\n"
    )
    _, frame = _programs(one_round * 32)
    shots = 4096
    # A grouped batch with more lanes than states runs out of them.
    with pytest.raises(RuntimeError, match="max_worker_state_bytes"):
        clifft.sample(
            frame,
            shots,
            seed=3,
            sharing=True,
            group_by_noise=True,
            batch_size=1024,
            max_worker_state_bytes=64 * 4096,
        )
    # Calibration times the grouped batch where every lane can hold a state,
    # so the trial is slow and loses instead of failing. The budget grows until
    # the capacities timed first leave the grouped trial a probe. One grouped
    # probe can outlast the budget, so the trials after it may go untimed.
    for budget in (0.2, 0.8, 3.2):
        tuned = clifft.sample(
            frame, shots, seed=4, sharing=True, execution="tune", tuning_budget_seconds=budget
        )
        report = tuned.batch_tuning
        grouped = [trial for trial in report.trials if trial.group_by_noise]
        if report.sufficient_measurements and any(trial.shots_per_second for trial in grouped):
            break
    assert report.sufficient_measurements
    (trial,) = grouped
    assert 0 < trial.shots_per_second < max(other.shots_per_second for other in report.trials)
    assert not tuned.execution.group_by_noise
    again = clifft.sample(frame, shots, seed=4, execution=tuned.execution)
    np.testing.assert_array_equal(tuned.measurements, again.measurements)


@pytest.mark.parametrize("active_qubits", [0, 1])
def test_automatic_selection_shares_postselected_frame_plans(active_qubits: int) -> None:
    _, frame = _programs(_postselected_pairs(active_qubits), postselection_mask=[1] * 8)
    assert frame.peak_active_width == active_qubits
    assert frame.original_plan.uses_runtime_frame
    automatic = clifft.sample_survivors(frame, 16384, seed=5, threads=1)
    assert automatic.execution.executor == "shared"
    requested = clifft.sample_survivors(frame, 16384, seed=5, threads=1, sharing=True)
    assert automatic.passed_shots == requested.passed_shots
    short = clifft.sample_survivors(frame, 63, seed=5, threads=1)
    assert short.execution.executor == "scalar"
    for controls in ({"sharing": False}, {"batch_size": 96}):
        packed = clifft.sample_survivors(frame, 16384, seed=5, threads=1, **controls)
        assert packed.execution.executor == "packed"
        assert not packed.execution.sharing
        assert packed.execution.batch_size == controls.get("batch_size", 2048)


def test_joint_frame_packed_tuning_limits_worker_storage() -> None:
    # Each observable needs a packed column even when we only return counts.
    text = _signed_pairs(2, 0) + "OBSERVABLE_INCLUDE(69999) rec[-1]\n"
    frame = clifft.compile(text, reconstruction=False, runtime_frame=True)
    result = clifft.sample_survivors(
        frame, 8192, seed=5, threads=16, sharing=False, execution="tune", tuning_budget_seconds=0.05
    )
    assert result.execution.executor == "packed"
    report = result.batch_tuning
    assert report.baseline_batch_size <= 512
    for setting in [result.execution, *report.trials]:
        columns = 70_000 * ((setting.batch_size + 63) // 64) * 8
        assert columns <= 8 * 1024**2
        assert columns * setting.shot_workers <= 64 * 1024**2


def test_joint_frame_validates_the_requested_packed_capacity() -> None:
    # 1536 lanes fit between the 1024 and 2048 lane automatic candidates.
    text = _signed_pairs(2, 0) + "OBSERVABLE_INCLUDE(249999) rec[-1]\n"
    frame = clifft.compile(text, reconstruction=False, runtime_frame=True)
    result = clifft.sample_survivors(frame, 2048, seed=5, sharing=False, batch_size=1536, threads=1)
    assert result.execution.batch_size == 1536
    with pytest.raises(ValueError, match="batch_size"):
        clifft.sample_survivors(frame, 2048, seed=5, sharing=False, batch_size=2048, threads=1)


def test_joint_frame_tuning_keeps_short_calls_scalar() -> None:
    _, frame = _programs(_postselected_pairs(1))
    short = clifft.sample(frame, 63, seed=1, execution="tune")
    assert short.execution.executor == "scalar"
    assert short.batch_tuning.baseline_batch_size == 1
    packed = clifft.sample(frame, 63, seed=1, batch_size=32)
    assert packed.execution.executor == "packed"


def test_joint_frame_tunes_packed_batches_and_replays_the_selected_settings() -> None:
    _, frame = _programs(_postselected_pairs(1), postselection_mask=[1] * 8)
    result = clifft.sample_survivors(
        frame, 4096, seed=5, sharing=False, execution="tune", tuning_budget_seconds=0.05
    )
    assert result.execution.executor == "packed"
    report = result.batch_tuning
    assert not report.sharing
    assert report.trials or report.stop_reason == "budget_exhausted"
    assert all(not trial.sharing for trial in report.trials)
    repeated = clifft.sample_survivors(frame, 4096, seed=5, execution=result.execution)
    assert repeated.passed_shots == result.passed_shots
    assert repeated.logical_errors == result.logical_errors


def test_automatic_selection_without_postselection_sizes_batches_by_divergence() -> None:
    # Rare faults leave most shots on one frame, so the batch shares it whole.
    rare = _signed_pairs(pairs=8, plain=1, probability=0.01)
    _, frame = _programs(rare)
    quiet = clifft.sample(frame, 4096, seed=1, threads=1)
    assert quiet.execution.executor == "shared"
    assert quiet.execution.batch_size == 4096
    # A fair coin per pair decides its signs. Keep all 13 pairs live at the
    # probe so that nearly every shot has its own frame.
    pairs = [(2 * p, 2 * p + 1) for p in range(13)]
    coins = "".join(f"H {a} {b}\nMPP Z{a}*Z{b}\n" for a, b in pairs)
    coins += "".join(f"T {a}\nT_DAG {b}\n" for a, b in pairs)
    coins += "EXP_VAL X0*X1\n"
    coins += "".join(f"H {a} {b}\nM {a} {b}\n" for a, b in pairs)
    _, frame = _programs(coins)
    assert frame.original_plan.uses_runtime_frame
    retained = clifft.sample(frame, 4096, seed=1, execution="tune")
    assert retained.execution.executor == "scalar"
    assert retained.batch_tuning.stop_reason == "single_candidate"
    omitted = clifft.sample(frame, 4096, seed=1, keep_records="measurements")
    assert omitted.execution.executor == "shared"
    assert omitted.execution.batch_size == 256
    assert omitted.exp_vals.shape == (0, 1)
    # Explicit sharing keeps the probe and the requested capacity.
    chosen = clifft.sample(frame, 4096, seed=1, threads=1, sharing=True, batch_size=1024)
    assert chosen.execution.executor == "shared"
    assert chosen.execution.batch_size == 1024
    assert chosen.exp_vals.shape == (4096, 1)


def _rounds(count: int, detector: bool = False) -> str:
    """Rounds of a signed pair and a plain T qubit that reset every qubit.

    With ``detector``, each round checks the pair, which a fault flips.
    """
    one_round = "H 0 2\nCX 0 1\nX_ERROR(0.3) 0\nT 0 2\nT_DAG 1\nCX 0 1\nH 0 2\nMR 0 1 2\n"
    if detector:
        one_round += "DETECTOR rec[-3]\n"
    return one_round * count


@pytest.mark.parametrize(
    "controls",
    [{}, {"sharing": False}, {"sharing": True}, {"sharing": True, "group_by_noise": True}],
    ids=["automatic", "scalar", "shared", "noise-groups"],
)
def test_repeated_rounds_retire_the_frame(controls: dict) -> None:
    ordinary, frame = _programs(_rounds(3))
    # Every round ends with its qubits reset, so the frame ends there and the
    # next round is reduced like the first.
    assert "FRAME_RETIREMENT" in frame.original_plan.inspect()
    assert "FRAME_ROTATION" not in frame.original_plan.inspect()
    assert frame.original_plan.peak_active_width == 1
    assert ordinary.original_plan.peak_active_width == 2
    shots = 60_000
    expected = clifft.sample(ordinary, shots, seed=11).measurements
    actual = clifft.sample(frame, shots, seed=12, **controls).measurements
    _assert_same_distribution(expected, actual)


def test_postselected_rounds_share_through_retirement() -> None:
    ordinary, frame = _programs(_rounds(3, detector=True), postselection_mask=[1, 1, 1])
    shots = 60_000
    expected = clifft.sample_survivors(ordinary, shots, seed=31, keep_records=True)
    actual = clifft.sample_survivors(frame, shots, seed=32, keep_records=True)
    assert actual.execution.executor == "shared"
    assert 0 < actual.passed_shots < shots
    _assert_same_survivor_counts(expected, actual, shots)
    _assert_same_distribution(
        expected.measurements[: min(expected.passed_shots, actual.passed_shots)],
        actual.measurements[: min(expected.passed_shots, actual.passed_shots)],
    )


def _rounds_beside_data(count: int) -> str:
    """Rounds of a signed pair that reset it, beside a pair checked only at the end."""
    data = "H 4\nCX 4 5\nX_ERROR(0.3) 4\nT 4\nT_DAG 5\n"
    one_round = "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nCX 0 1\nH 0\nMR 0 1\n"
    return data + one_round * count + "MPP X4*X5\nM 4 5\n"


@pytest.mark.parametrize(
    "controls",
    [{}, {"sharing": False}, {"sharing": True}, {"sharing": True, "group_by_noise": True}],
    ids=["automatic", "scalar", "shared", "noise-groups"],
)
def test_rounds_beside_unmeasured_data_release_frame_coordinates(controls: dict) -> None:
    ordinary, frame = _programs(_rounds_beside_data(3))
    # The unmeasured pair keeps the frame live. Each round's reset fixes that
    # round's coordinate, which the plan hands back before the next round, so
    # every round is reduced like the first.
    listing = frame.original_plan.inspect()
    assert listing.count("FRAME_RELEASE") == 2
    assert "FRAME_ROTATION" not in listing
    assert frame.original_plan.peak_active_width == 0
    assert ordinary.original_plan.peak_active_width == 2
    shots = 60_000
    expected = clifft.sample(ordinary, shots, seed=41).measurements
    actual = clifft.sample(frame, shots, seed=42, **controls).measurements
    _assert_same_distribution(expected, actual)


def test_runtime_frame_is_off_unless_requested() -> None:
    text = _signed_pairs(pairs=4, plain=0)
    default = clifft.compile(text)
    assert not default.original_plan.uses_runtime_frame
    assert default.runtime_frame_fallback_reason
    frame = clifft.compile(text, runtime_frame=True)
    assert frame.original_plan.uses_runtime_frame
    assert frame.runtime_frame_fallback_reason == ""
    assert frame.original_plan.peak_active_width == 0
    assert default.original_plan.peak_active_width > 0
    with pytest.raises(ValueError, match="runtime_frame"):
        clifft.compile(text, runtime_frame="always")  # type: ignore[arg-type]
    shots = 40_000
    expected = clifft.sample(default, shots, seed=3, keep_records="syndromes").detectors
    actual = clifft.sample(frame, shots, seed=4, keep_records="syndromes").detectors
    _assert_same_distribution(expected, actual)


def test_lower_plans_on_a_frame_on_request() -> None:
    hir = clifft.trace(clifft.parse(RANDOM_OUTCOME))
    ordinary = clifft.lower(hir)
    assert not ordinary.original_plan.uses_runtime_frame
    assert ordinary.runtime_frame_fallback_reason == "runtime_frame is disabled"

    frame = clifft.lower(hir, runtime_frame=True)
    assert frame.original_plan.uses_runtime_frame
    assert frame.runtime_frame_fallback_reason == ""
    compiled = clifft.compile(
        RANDOM_OUTCOME, hir_passes=None, reconstruction=False, runtime_frame=True
    )
    assert np.array_equal(
        clifft.sample(frame, 2000, seed=6).measurements,
        clifft.sample(compiled, 2000, seed=6).measurements,
    )

    # No sign varies here, so the plan is the ordinary one and says why.
    plain = clifft.trace(clifft.parse("H 0 1\nT 0 1\nCX 0 1\nT 1\nH 0 1\nM 0 1\n"))
    requested = clifft.lower(plain, runtime_frame=True)
    assert not requested.original_plan.uses_runtime_frame
    assert "needs a runtime Clifford frame" in requested.runtime_frame_fallback_reason
    assert requested.original_plan.inspect() == clifft.lower(plain).original_plan.inspect()


@pytest.mark.parametrize(
    ("text", "pass_type"),
    [
        (RANDOM_OUTCOME, None),
        (
            "H 0 1 2\nM 2\nMPP Z0*Z1\nT 0 2\nT_DAG 1\nCS rec[-1] 0\nR_Z(0.1) 2\nMX 0 1 2",
            clifft.PeepholeFusionPass,
        ),
        (
            "H 0 1 2\nM 2\nMPP Z0*Z1\nT 0 2\nT_DAG 1\nR_ZZ(0.1) 2 3\nMX 0 1 2",
            clifft.RotationSimplificationPass,
        ),
        (
            "H 0 1\nMPP Z0*Z1\nT 0\nT_DAG 1\nT 2\nCS rec[-1] 0\nMX 0 1",
            clifft.PhasePolynomialPass,
        ),
    ],
    ids=["default", "mixed-angle-fusion", "stabilizer-fusion", "early-frame"],
)
def test_lower_preserves_rewrites_that_increase_peak_width(
    text: str, pass_type: type[clifft.HirPass] | None
) -> None:
    hir = clifft.trace(clifft.parse(text))
    before = clifft.lower(hir, runtime_frame=True)
    assert before.original_plan.uses_runtime_frame
    assert before.peak_active_width == 0

    if pass_type is None:
        passes = clifft.default_hir_pass_manager()
    else:
        passes = clifft.HirPassManager()
        passes.add(pass_type())
    passes.run(hir)
    after = clifft.lower(hir, runtime_frame=True)
    assert after.peak_active_width == 1

    records = [f"{i:0{hir.num_measurements}b}" for i in range(1 << hir.num_measurements)]
    np.testing.assert_allclose(
        clifft.record_probabilities(after, records),
        clifft.record_probabilities(before, records),
        atol=1e-12,
    )


def test_lower_uses_explicit_cancellation_across_a_conditioned_gate() -> None:
    text = "H 0 1 2\nM 0\nT 1\nCS rec[-1] 2\nT_DAG 1\nMX 1 2"
    hir = clifft.trace(clifft.parse(text))
    before = clifft.lower(hir, runtime_frame=True)
    assert before.peak_active_width == 1
    fusion = clifft.PeepholeFusionPass()
    passes = clifft.default_hir_pass_manager(overrides=[fusion])
    passes.run(hir)
    assert fusion.cancellations == 1
    assert hir.num_t_gates == 0
    after = clifft.lower(hir, runtime_frame=True)
    assert after.peak_active_width == 0
    records = [f"{i:03b}" for i in range(8)]
    np.testing.assert_allclose(
        clifft.record_probabilities(after, records),
        clifft.record_probabilities(before, records),
        atol=1e-12,
    )


def test_runtime_frame_true_keeps_the_ordinary_plan_where_no_sign_varies() -> None:
    text = "H 0 1\nT 0 1\nCX 0 1\nT 1\nH 0 1\nM 0 1\n"
    ordinary = clifft.compile(text)
    frame = clifft.compile(text, runtime_frame=True)
    assert not frame.original_plan.uses_runtime_frame
    assert frame.runtime_frame_fallback_reason
    assert frame.original_plan.inspect() == ordinary.original_plan.inspect()


@pytest.mark.parametrize(
    ("pairs", "plain", "selected"),
    [(16, 0, True), (15, 0, False), (4, 12, True), (3, 13, False)],
    ids=["wide", "narrow", "four-fewer", "three-fewer"],
)
def test_automatic_runtime_frame_needs_a_wide_plan_and_a_clear_reduction(
    pairs: int, plain: int, selected: bool
) -> None:
    # Without passes the ordinary plan holds every pair and plain qubit at once.
    text = _signed_pairs(pairs, plain)
    ordinary = clifft.compile(text, hir_passes=None, reconstruction=False)
    assert ordinary.original_plan.peak_active_width == pairs + plain
    forced = clifft.compile(text, hir_passes=None, reconstruction=False, runtime_frame=True)
    assert forced.original_plan.peak_active_width == plain
    automatic = clifft.compile(text, hir_passes=None, reconstruction=False, runtime_frame="auto")
    assert automatic.original_plan.uses_runtime_frame is selected
    assert (automatic.runtime_frame_fallback_reason == "") is selected
    chosen = forced if selected else ordinary
    assert automatic.original_plan.inspect() == chosen.original_plan.inspect()


def test_runtime_frame_plans_a_circuit_too_wide_for_the_ordinary_plan() -> None:
    text = _signed_pairs(pairs=70, plain=0)
    with pytest.raises(OverflowError):
        clifft.compile(text, hir_passes=None, reconstruction=False)
    choices: tuple[bool | Literal["auto"], ...] = (True, "auto")
    for runtime_frame in choices:
        program = clifft.compile(
            text, hir_passes=None, reconstruction=False, runtime_frame=runtime_frame
        )
        assert program.original_plan.uses_runtime_frame
        assert program.original_plan.peak_active_width == 0
    result = clifft.sample(program, 256, seed=2, keep_records="syndromes")
    assert result.detectors.shape == (256, 70)


def test_joint_frame_recovers_cumulative_parities_across_words() -> None:
    # The CNOT chain records successive parities of 65 independent Y outcomes.
    # Each is fair without a fault and negative with a fault.
    wires = " ".join(map(str, range(65)))
    text = f"H {wires}\nT {wires}\nX_ERROR(0.5) {wires}\nT_DAG {wires}\nS_DAG {wires}\nH {wires}\n"
    text += "".join(f"CX {i} {i + 1}\n" for i in range(64))
    text += f"M {wires}\n" + "".join(f"DETECTOR rec[{-i}]\n" for i in range(65, 0, -1))
    program = clifft.compile(
        text,
        hir_passes=None,
        reconstruction=False,
        runtime_frame=True,
        postselection_mask=[1] + [0] * 64,
    )
    plan = program.sampling_plan(keep_records="syndromes")
    assert "joint_frame_xors=2080 " in plan.inspect()
    result = clifft.sample_survivors(
        program, 16385, seed=2, keep_records="syndromes", sharing=True, batch_size=513
    )
    assert result.execution.executor == "shared"
    assert result.passed_shots / 16385 == pytest.approx(0.25, abs=0.02)
    bits = result.detectors
    assert not bits[:, 0].any()
    np.testing.assert_allclose((bits[:, 1:] ^ bits[:, :-1]).mean(axis=0), 0.75, atol=0.04)


def test_joint_frame_measurements_preserve_parities_after_rejection() -> None:
    # Measure the product first so the shared executor eliminates a pivot
    # across two words and the planner derives the last pair's outcome.
    text = _signed_pairs(pairs=70, plain=0, probability=0.5)
    start = text.index("MPP")
    text = text[:start] + "MPP X0*X1*X138*X139\nDETECTOR rec[-1]\n" + text[start:]
    program = clifft.compile(
        text,
        hir_passes=None,
        reconstruction=False,
        runtime_frame=True,
        postselection_mask=[0] * 32 + [1] + [0] * 38,
    )
    plan = program.sampling_plan(keep_records="syndromes")
    assert "joint_frame_measurements=70" in plan.inspect()
    result = clifft.sample_survivors(
        program, 8193, seed=2, keep_records="syndromes", sharing=True, batch_size=513
    )
    assert result.execution.executor == "shared"
    assert 0 < result.passed_shots < 8193
    assert not result.detectors[:, 32].any()
    # Each unselected pair flips on half the shots with an X fault.
    rates = result.detectors.mean(axis=0)
    np.testing.assert_allclose(np.delete(rates, [0, 32]), 0.5 / 2, atol=0.04)
    product, first, last = result.detectors[:, [0, 1, 70]].T
    np.testing.assert_array_equal(product, first ^ last)


@pytest.mark.parametrize(
    ("text", "width"),
    [
        (_signed_pairs(pairs=4, plain=3), 1),
        ("H 0\nCX 0 1\nX_ERROR(0.05) 0\nT 0\nT_DAG 1\nMX 2\nH 3 4 5\nT 3 4 5\nMX 3 4 5\n", 1),
        ("H 0 2\nCX 0 1\nX_ERROR(0.05) 0\nT 0 2\nT_DAG 1\nMX 3\nH 4\nT 4\nMX 2 4\n", 1),
        # Measuring and releasing qubit 3 leaves qubit 4 active alongside 5 and 6.
        (
            "H 0\nCX 0 1\nX_ERROR(0.05) 0\nT 0\nT_DAG 1\nMX 2\n"
            "H 3 4\nT 3 4\nMX 3\nH 5 6\nT 5 6\nMPP X4*X5\nMX 6\n",
            2,
        ),
    ],
    ids=["entry", "live", "entry-and-live", "partial-release"],
)
def test_runtime_frame_falls_back_when_every_shot_needs_a_wider_state(
    text: str, width: int
) -> None:
    ordinary = clifft.compile(text, reconstruction=False)
    requested = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert ordinary.peak_active_width == requested.peak_active_width == width
    assert not requested.original_plan.uses_runtime_frame
    assert requested.runtime_frame_fallback_reason
    np.testing.assert_array_equal(
        clifft.sample(requested, 64, seed=42).measurements,
        clifft.sample(ordinary, 64, seed=42).measurements,
    )


def test_runtime_frame_reuses_a_measured_coordinate() -> None:
    # The signed pair keeps the frame live. Each later T is measured before
    # the next, so the frame only ever needs one active coordinate.
    text = "H 0 1\nMPP Z0*Z1\nT 0\nT_DAG 1\nMX 2\n"
    text += "".join(f"H {q}\nT {q}\nMX {q}\n" for q in range(3, 7))
    ordinary = clifft.compile(text, reconstruction=False)
    frame = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert frame.peak_active_width > ordinary.peak_active_width == 1
    assert frame.original_plan.uses_runtime_frame
    assert "FRAME_RELEASE" in frame.original_plan.inspect()


def test_runtime_frame_is_planned_before_the_passes() -> None:
    text = _signed_pairs(pairs=4, plain=1)
    frame = clifft.compile(text, reconstruction=False, runtime_frame=True)
    assert frame.original_plan.uses_runtime_frame
    unoptimized = clifft.compile(text, hir_passes=None, reconstruction=False, runtime_frame=True)
    assert frame.original_plan.inspect() == unoptimized.original_plan.inspect()
    # The passes reorder this circuit: the ordinary plans differ, the frame
    # plans do not.
    explicit = clifft.compile(
        text,
        hir_passes=clifft.default_hir_pass_manager(),
        reconstruction=False,
        runtime_frame=True,
    )
    assert explicit.original_plan.inspect() == frame.original_plan.inspect()
    assert (
        clifft.compile(text, reconstruction=False).original_plan.inspect()
        != clifft.compile(text, hir_passes=None, reconstruction=False).original_plan.inspect()
    )


def test_runtime_frame_keeps_normalized_syndromes() -> None:
    # The pair check reads one without noise; normalization makes that zero.
    text = "X 0\n" + _signed_pairs(pairs=3, plain=0, probability=0.02)
    frame = clifft.compile(text, normalize_syndromes=True, runtime_frame=True)
    assert frame.original_plan.uses_runtime_frame
    ordinary = clifft.compile(text, normalize_syndromes=True)
    shots = 20_000
    expected = clifft.sample(ordinary, shots, seed=8, keep_records="syndromes").detectors
    actual = clifft.sample(frame, shots, seed=9, keep_records="syndromes").detectors
    assert actual.mean() < 0.2
    _assert_same_distribution(expected, actual)


@pytest.mark.parametrize("active_qubits", [0, 1])
@pytest.mark.parametrize(
    "controls",
    [
        {},
        {"keep_records": True},
        {"group_by_noise": True},
        {"batch_size": 96},
        *({"noise_preparation": mode} for mode in clifft.NoisePreparation),
        {"execution": "tune", "tuning_budget_seconds": 0.05},
    ],
    ids=[
        "default",
        "rows",
        "noise-groups",
        "capacity",
        *(f"noise-{mode.name.lower()}" for mode in clifft.NoisePreparation),
        "tuned",
    ],
)
def test_shared_survivor_sampling_follows_the_ordinary_plan(
    active_qubits: int, controls: dict
) -> None:
    fixed, frame = _programs(_postselected_pairs(active_qubits), postselection_mask=[1] * 8)
    shots = 40_000
    expected = clifft.sample_survivors(fixed, shots, seed=51)
    actual = clifft.sample_survivors(frame, shots, seed=52, sharing=True, **controls)
    assert actual.execution.executor == "shared"
    assert actual.execution.sharing is True
    _assert_same_survivor_counts(expected, actual, shots)
    if active_qubits:
        assert actual.logical_errors > 0
    if controls.get("keep_records"):
        assert actual.measurements.shape == (actual.passed_shots, 8 + active_qubits)
        assert not actual.detectors.any()
    # A seeded call repeats with the settings it reports.
    again = clifft.sample_survivors(
        frame,
        shots,
        seed=52,
        keep_records=controls.get("keep_records", False),
        execution=actual.execution,
    )
    assert again.passed_shots == actual.passed_shots
    assert again.logical_errors == actual.logical_errors


@pytest.mark.parametrize("mode", list(clifft.NoisePreparation))
def test_joint_frame_preserves_rows_across_workers_and_sharing(
    mode: clifft.NoisePreparation,
) -> None:
    _, frame = _programs(_postselected_pairs(1), postselection_mask=[1] * 8)
    one, three = (
        clifft.sample_survivors(
            frame,
            4097,
            seed=9,
            sharing=sharing,
            batch_size=513,
            threads=threads,
            keep_records=True,
            noise_preparation=mode,
        )
        for threads, sharing in ((1, True), (3, False))
    )
    assert three.execution.executor == "packed"
    assert three.execution.noise_preparation == mode
    assert one.passed_shots == three.passed_shots
    np.testing.assert_array_equal(one.measurements, three.measurements)
    np.testing.assert_array_equal(one.observables, three.observables)


def test_shared_frame_sampling_needs_room_for_two_groups() -> None:
    # The frame needs no active coordinate, but each group still holds a tableau.
    _, frame = _programs(SIGNED_PAIR)
    assert frame.peak_active_width == 0
    with pytest.raises(ValueError, match="at least two shared states"):
        clifft.sample(frame, 64, seed=1, sharing=True, max_worker_state_bytes=4096)


@pytest.mark.parametrize("k", [0, 1])
def test_fixed_fault_sampling_follows_the_ordinary_plan(k: int) -> None:
    fixed, frame = _programs(SIGNED_PAIR)
    shots = 40_000
    expected = clifft.sample_k(fixed, shots, k, seed=31)
    actual = clifft.sample_k(frame, shots, k, seed=32)
    _assert_same_distribution(expected.measurements, actual.measurements)


@pytest.mark.parametrize("k", [0, 1])
def test_fixed_fault_survivor_sampling_follows_the_ordinary_plan(k: int) -> None:
    fixed, frame = _programs(SIGNED_PAIR, postselection_mask=[1])
    shots = 40_000
    expected = clifft.sample_k_survivors(fixed, shots, k, seed=41)
    actual = clifft.sample_k_survivors(frame, shots, k, seed=42)
    _assert_same_survivor_counts(expected, actual, shots)


def _parity_signed_pairs(pairs: int) -> str:
    """Random parities sign a T pair on each Bell pair; one padded record is checked."""
    qubits = " ".join(map(str, range(2 * pairs)))
    evens = " ".join(str(2 * p) for p in range(pairs))
    odds = " ".join(str(2 * p + 1) for p in range(pairs))
    parities = "".join(f"MPP Z{2 * p}*Z{2 * p + 1}\n" for p in range(pairs))
    return (
        f"H {qubits}\n{parities}T {evens}\nT_DAG {odds}\nH {qubits}\nM {qubits}\n"
        "MPAD 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    )


def test_normalized_reference_uses_the_frame_when_the_ordinary_plan_overflows() -> None:
    """With 65 pairs no dense state holds the ordinary plan."""
    text = _parity_signed_pairs(65)
    with pytest.raises(OverflowError):
        clifft.compile(text, normalize_syndromes=True, hir_passes=None, reconstruction=False)
    raw = clifft.compile(text, runtime_frame=True, hir_passes=None, reconstruction=False)
    normalized = clifft.compile(
        text, runtime_frame=True, normalize_syndromes=True, hir_passes=None, reconstruction=False
    )
    for program, expected in ((raw, 1), (normalized, 0)):
        result = clifft.sample(program, 64, seed=3)
        assert (result.detectors == expected).all()
        assert (result.observables == expected).all()


def _chained_pairs(pairs: int) -> str:
    text = "".join(
        f"H {2 * p} {2 * p + 1}\nMPP Z{2 * p}*Z{2 * p + 1}\nT {2 * p}\nT_DAG {2 * p + 1}\n"
        for p in range(pairs)
    )
    return text + "".join(f"CX {2 * p} {2 * p + 2}\n" for p in range(pairs - 1))


def test_runtime_frame_keeps_repeated_rotations_on_one_axis() -> None:
    pairs = 8
    text = _chained_pairs(pairs)
    text += "".join(f"MPP X{2 * p}*X{2 * p + 1}\n" for p in range(pairs))
    # One more rotation than pairs makes the frame's bound strictly larger,
    # even though only the first rotation brings in a fresh coordinate.
    text += "R_X(0.137) 0\n" * (pairs + 1) + "M 0\n"
    ordinary = clifft.compile(text, reconstruction=False)
    frame = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert frame.peak_active_width > ordinary.peak_active_width == pairs
    assert frame.original_plan.uses_runtime_frame
    record = ["0" * frame.num_measurements]
    np.testing.assert_allclose(
        clifft.record_probabilities(frame, record), clifft.record_probabilities(ordinary, record)
    )


@pytest.mark.parametrize("runtime_frame", [True, "auto"])
def test_normalized_reference_is_traced_from_the_circuit(
    runtime_frame: bool | Literal["auto"],
) -> None:
    """The default passes split the regions a frame reduces.

    Without reconstruction the reference of 65 chained pairs needs a frame,
    which the planner finds only in the circuit as written.
    """
    pairs = 65
    text = _chained_pairs(pairs)
    text += "".join(f"MPP X{2 * p}*X{2 * p + 1}\nDETECTOR rec[-1]\n" for p in range(pairs))
    program = clifft.compile(
        text, runtime_frame=runtime_frame, normalize_syndromes=True, reconstruction=False
    )
    assert program.peak_active_width == 0
    assert clifft.sample(program, 16, seed=3).detectors.shape == (16, pairs)


def _conditioned_chained_pairs(pairs: int) -> str:
    target = 2 * pairs
    text = _chained_pairs(pairs)
    text += "".join(f"MPP X{2 * p}*X{2 * p + 1}\nDETECTOR rec[-1]\n" for p in range(pairs))
    text += "R_X(0.137) 0\n" * pairs
    return text + f"M 0\nH {target}\nCS rec[-1] {target}\nMX {target}\n"


def test_required_frame_keeps_source_order_when_scheduling_raises_the_lower_bound() -> None:
    text = _conditioned_chained_pairs(30)
    hir = clifft.trace(clifft.parse(text))
    original = clifft.lower(hir, runtime_frame=True)
    clifft.default_hir_pass_manager().run(hir)
    optimized = clifft.lower(hir, runtime_frame=True)

    # Scheduling lowers the upper bound, but splits the signed pairs and
    # forces a wider dense state than the repeated rotations on one axis.
    assert optimized.peak_active_width < original.peak_active_width
    selected = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert selected.peak_active_width == original.peak_active_width


def test_conditioned_chained_pairs_keep_a_sampleable_order_for_normalization() -> None:
    pairs = 65
    text = _conditioned_chained_pairs(pairs)
    text += "X 131\nM(0.25) 131\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"

    # In source order the repeated rotations use a single axis. Scheduling
    # splits the signed T pairs and would allocate a wide state on the first shot.
    hir = clifft.trace(clifft.parse(text))
    original = clifft.lower(hir, runtime_frame=True)
    program = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert program.peak_active_width == original.peak_active_width
    raw = clifft.sample(program, 32, seed=42, threads=1, sharing=False)
    assert raw.observables.any() and not raw.observables.all()

    reference = clifft.compute_reference_syndrome(hir, runtime_frame=True)
    assert reference["detectors"][-1] == reference["observables"][0] == 1
    post = clifft.compile(
        text,
        runtime_frame="auto",
        reconstruction=False,
        normalize_syndromes=True,
        postselection_mask=[0] * pairs + [1],
    )
    survivors = clifft.sample_survivors(
        post, 32, keep_records=True, threads=1, sharing=False, seed=42
    )
    assert 0 < survivors.passed_shots < 32
    assert survivors.measurements[:, -1].all()
    assert not survivors.detectors[:, -1].any()
    assert not survivors.observables.any()


def test_reduced_plan_without_a_frame_keeps_the_statevector() -> None:
    """T T reduces to S with no frame action left, and the reduced plan is kept."""
    text = "H 0 1\nCX 0 1\nT 0\nT 0\nT_DAG 1\nH 1\n"
    ordinary, reduced = _programs(text)
    assert not reduced.original_plan.uses_runtime_frame
    assert reduced.peak_active_width < ordinary.peak_active_width
    expected = clifft.get_statevector(ordinary)
    actual = clifft.get_statevector(reduced)
    assert abs(np.vdot(expected, actual)) == pytest.approx(1.0, abs=1e-12)


def test_bit_packed_detectors_match_unpacked_rows_on_a_frame_plan() -> None:
    _, frame = _programs(SIGNED_PAIR)
    assert frame.original_plan.uses_runtime_frame
    rows = clifft.sample_detectors(frame, 4096, seed=8)
    packed = clifft.sample_detectors(frame, 4096, seed=8, bit_packed=True)
    unpacked = np.unpackbits(packed, axis=1, bitorder="little")[:, : rows.shape[1]]
    np.testing.assert_array_equal(unpacked.astype(bool), rows)
    assert rows.any()


@pytest.mark.parametrize("group_by_noise", [False, True])
def test_noise_groups_follow_a_frame_measurement_that_signs_a_later_rotation(
    group_by_noise: bool,
) -> None:
    """The parity outcome applies an X between two rotations, which then cancel."""
    text = (
        "H 0\nCX 0 1\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\nMPP X0*X1\n"
        "H 2\nR_Z(0.2) 2\nCX rec[-1] 2\nR_Z(0.2) 2\nH 2\nM 2\n"
    )
    _, frame = _programs(text)
    assert frame.original_plan.uses_runtime_frame
    result = clifft.sample(
        frame, 12_000, seed=1, sharing=True, batch_size=128, group_by_noise=group_by_noise
    )
    parity, last = result.measurements[:, 0], result.measurements[:, 1]
    assert parity.any() and last.any()
    assert not (parity & last).any()


def test_exp_val_probes_match_qiskit_and_ordinary_plan() -> None:
    """Expectation probes inside and after a signed T region match Aer and the static plan."""
    preparation = "H 0 2\nCX 0 1"
    flip = 0.3
    region = "T 0\nT_DAG 1\nT 2"
    later = "R_Z(0.35) 0"
    text = (
        f"{preparation}\n"
        f"X_ERROR({flip}) 0\n"
        f"{region}\n"
        f"EXP_VAL X0*X1 Y0*X1 X2 Z0\n"
        f"{later}\n"
        f"EXP_VAL X0*X1 Y0*X1 Z0*Z1\n"
        f"M 0 1 2\n"
        f"DETECTOR rec[-3] rec[-2]\n"
        f"OBSERVABLE_INCLUDE(0) rec[-1]\n"
    )
    fixed, frame = _programs(text)
    assert frame.original_plan.uses_runtime_frame
    assert "FRAME_EXPECTATION" in frame.original_plan.inspect()

    # Compute exact unconditional expectations at both probe sites with Qiskit Aer.
    qc_mid = stim_to_qiskit_noiseless(preparation)
    qc_mid.append(pauli_error([("X", flip), ("I", 1 - flip)]), [0])
    qc_mid = qc_mid.compose(stim_to_qiskit_noiseless(region))
    qc_end = qc_mid.compose(stim_to_qiskit_noiseless(later))
    qc_mid.save_density_matrix(label="mid")
    qc_end.save_density_matrix(label="end")
    sim = AerSimulator(method="density_matrix")
    rho_mid = np.asarray(sim.run(qc_mid, shots=1).result().data()["mid"])
    rho_end = np.asarray(sim.run(qc_end, shots=1).result().data()["end"])
    aer_means = np.array(
        [
            *(
                np.real(np.trace(rho_mid @ SparsePauliOp(op).to_matrix()))
                for op in ("IXX", "IXY", "XII", "IIZ")
            ),
            *(
                np.real(np.trace(rho_end @ SparsePauliOp(op).to_matrix()))
                for op in ("IXX", "IXY", "IZZ")
            ),
        ]
    )

    shots = 50_000
    expected = clifft.sample(fixed, shots, seed=61)
    actual = clifft.sample(frame, shots, seed=62, sharing=False)
    assert actual.execution.executor == "scalar"
    assert actual.exp_vals.shape == (shots, 7)
    np.testing.assert_allclose(actual.exp_vals.mean(axis=0), aer_means, atol=0.025)
    np.testing.assert_allclose(
        actual.exp_vals.mean(axis=0), expected.exp_vals.mean(axis=0), atol=0.025
    )

    # Postselected survivor rows and fixed-fault sampling preserve frame expectations.
    fixed_post, frame_post = _programs(text, postselection_mask=[1])
    surv_expected = clifft.sample_survivors(fixed_post, shots, seed=63, keep_records=True)
    surv_actual = clifft.sample_survivors(
        frame_post, shots, seed=64, keep_records=True, sharing=False
    )
    assert surv_actual.execution.executor == "scalar"
    assert surv_actual.exp_vals.shape == (surv_actual.passed_shots, 7)
    np.testing.assert_allclose(
        surv_actual.exp_vals.mean(axis=0), surv_expected.exp_vals.mean(axis=0), atol=0.035
    )

    for k in (0, 1):
        k_expected = clifft.sample_k(fixed, 12_000, k, seed=70 + k)
        k_actual = clifft.sample_k(frame, 12_000, k, seed=80 + k)
        np.testing.assert_allclose(
            k_actual.exp_vals.mean(axis=0), k_expected.exp_vals.mean(axis=0), atol=0.035
        )


@pytest.mark.parametrize(
    "controls", [{"threads": 2}, {"sharing": True, "batch_size": 65}], ids=["auto", "fixed"]
)
def test_shared_frame_probe_rows_follow_their_shots(controls: dict) -> None:
    # The final Bell parity identifies the X fault, and MX reads the independent
    # sign on qubit 2. These two bits determine every probe on the same shot.
    text = (
        "H 3\nT 3\nEXP_VAL X3\n"
        "H 0 2\nCX 0 1\nZ_ERROR(0.4) 2\nX_ERROR(0.3) 0\nT 0\nT_DAG 1\n"
        "EXP_VAL X0*X1 Z0 Z2\nR_Z(0.37) 0\nEXP_VAL X0*X1 X2\n"
        "M 0 1\nDETECTOR rec[-1]\nMX 2\nEXP_VAL Z0*Z1\n"
    )
    fixed, frame = _programs(text)
    _, frame_post = _programs(text, postselection_mask=[1])
    assert "FRAME_EXPECTATION" in frame.original_plan.inspect()

    shots = 1025
    reference = clifft.sample(fixed, shots, seed=1, batch_size=1)
    shared = clifft.sample(frame, shots, seed=2, **controls)
    survivors = clifft.sample_survivors(frame_post, shots, seed=3, keep_records=True, **controls)
    assert shared.execution.executor == survivors.execution.executor == "shared"
    assert 0 < survivors.passed_shots < shots
    assert not survivors.detectors.any()
    cosine, sine = np.cos(0.37 * np.pi), np.sin(0.37 * np.pi)
    for result in (reference, shared, survivors):
        m0, m1, mx = result.measurements.T
        fault = (m0 ^ m1).astype(bool)
        np.testing.assert_array_equal(np.unique(fault), [False, True])
        np.testing.assert_array_equal(np.unique(mx), [0, 1])
        expected = np.column_stack(
            (
                np.full(len(mx), 2**-0.5),
                ~fault,
                np.zeros(len(mx)),
                np.zeros(len(mx)),
                np.where(fault, -sine, cosine),
                np.where(mx, -1.0, 1.0),
                np.where(fault, -1.0, 1.0),
            )
        )
        np.testing.assert_allclose(result.exp_vals, expected, atol=1e-12)

    # Omitting the probes preserves the seeded records and survivor counts.
    for records in ("measurements", "syndromes"):
        selective = clifft.sample(frame, shots, seed=2, keep_records=records, **controls)
        assert selective.execution.executor == "shared"
        assert selective.exp_vals.shape == (0, frame.num_exp_vals)
        if records == "measurements":
            np.testing.assert_array_equal(selective.measurements, shared.measurements)
        else:
            np.testing.assert_array_equal(selective.detectors, shared.detectors)
    counts = clifft.sample_survivors(frame_post, shots, seed=3, **controls)
    assert counts.execution.executor == "shared"
    assert counts.passed_shots == survivors.passed_shots


@pytest.mark.parametrize("probability, executor", [(0.01, "shared"), (0.02, "scalar")])
def test_wide_circuit_with_exp_val_runs_on_runtime_frame(probability: float, executor: str) -> None:
    # The 70 independent errors give 0.7 or 1.4 expected sign faults per shot.
    wires = [(2 * p, 2 * p + 1) for p in range(70)]
    lines = [f"H {a}\nCX {a} {b}\nX_ERROR({probability}) {a}" for a, b in wires]
    lines += [f"T {a}\nT_DAG {b}" for a, b in wires]
    lines.append("EXP_VAL X0*X1 Y0*X1 Z0")
    lines += [f"MPP X{a}*X{b}\nDETECTOR rec[-1]" for a, b in wires]
    lines.append("EXP_VAL X0*X1")
    text = "\n".join(lines) + "\n"
    with pytest.raises(OverflowError):
        clifft.compile(text, hir_passes=None, reconstruction=False)
    choices: tuple[bool | Literal["auto"], ...] = (True, "auto")
    for runtime_frame in choices:
        program = clifft.compile(
            text, hir_passes=None, reconstruction=False, runtime_frame=runtime_frame
        )
        assert program.original_plan.uses_runtime_frame
        assert program.peak_active_width == 0
        assert "FRAME_EXPECTATION" in program.original_plan.inspect()
    shots = 1024
    result = clifft.sample(program, shots, seed=5, threads=1)
    assert result.execution.executor == executor
    # Both plans fit a full shared batch when the caller selects sharing.
    shared = clifft.sample(program, shots, seed=5, threads=1, sharing=True)
    assert shared.execution.batch_size == shots
    if result.execution.sharing:
        np.testing.assert_array_equal(result.exp_vals, shared.exp_vals)
    assert result.exp_vals.shape == (shots, 4)
    # Inside the live frame each shot has either X0*X1 = +1 or Y0*X1 = +/-1,
    # Z0 vanishes, and after the MPP check X0*X1 matches the pair's detector.
    np.testing.assert_array_equal(np.unique(np.abs(result.exp_vals[:, 1]) > 0.5), [False, True])
    np.testing.assert_array_equal(np.unique(result.detectors[:, 0]), [0, 1])
    np.testing.assert_allclose(
        result.exp_vals[:, 0] ** 2 + result.exp_vals[:, 1] ** 2, 1.0, atol=1e-12
    )
    np.testing.assert_allclose(result.exp_vals[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        result.exp_vals[:, 3], np.where(result.detectors[:, 0], -1.0, 1.0), atol=1e-12
    )


@pytest.mark.parametrize(
    "controls, width, executor", [(6, 12, "shared"), (10, 12, "scalar"), (12, 4, "shared")]
)
def test_frame_expectations_share_wide_states_only_with_enough_reuse(
    controls: int, width: int, executor: str
) -> None:
    # Each random control can double the number of states before the T gates.
    # At width 12 the worker budget fits fewer than 1024 states for 2048 shots.
    coins = " ".join(map(str, range(controls)))
    targets = " ".join(map(str, range(2 * controls, 2 * controls + width)))
    text = f"MX {coins}\n"
    text += "".join(f"CH rec[{i - controls}] {controls + i}\n" for i in range(controls))
    text += f"H {targets}\nT {targets}\nEXP_VAL X{2 * controls}\nMX {targets}\n"
    program = clifft.compile(text, runtime_frame="auto")
    assert program.original_plan.uses_runtime_frame
    assert program.peak_active_width == width
    result = clifft.sample(program, 2048, seed=7)
    assert result.execution.executor == executor
    np.testing.assert_allclose(result.exp_vals[:, 0], 2**-0.5, atol=1e-12)


def test_automatic_frame_probe_calibration_replays_the_selected_rows() -> None:
    program = clifft.compile("MX 0\nCH rec[-1] 1\nT 1\nEXP_VAL X1\nM 1", runtime_frame=True)
    tuned = clifft.sample(program, 4096, seed=6, execution="tune")
    assert tuned.execution.executor == "shared"
    assert tuned.batch_tuning.trials
    assert all(trial.sharing for trial in tuned.batch_tuning.trials)
    replay = clifft.sample(program, 4096, seed=6, execution=tuned.execution)
    np.testing.assert_array_equal(replay.measurements, tuned.measurements)
    np.testing.assert_array_equal(replay.exp_vals, tuned.exp_vals)
    np.testing.assert_allclose(tuned.exp_vals[:, 0], tuned.measurements[:, 0] * 2**-0.5, atol=1e-12)
