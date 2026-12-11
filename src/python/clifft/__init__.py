"""Clifft.

A fast exact simulator for near-Clifford quantum circuits. Clifft accepts
Stim-format circuits with non-Clifford extensions and compiles them into a
symbolic-coordinate sampling plan whose cost scales with the active-state
dimension rather than the full Hilbert space. If the active width is `k`, this
dimension is `2^k`.
"""

# ruff: noqa: E402
from __future__ import annotations

import importlib
from collections.abc import Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, cast, overload

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import clifft.experimental as experimental

from clifft._build_config import CPU_BASELINE
from clifft._cpu_check import ensure_supported_cpu

ensure_supported_cpu(CPU_BASELINE)


from clifft import noncomp
from clifft._clifft_core import (
    ActiveWidthSchedulePass,
    AstNode,
    BatchTuningReport,
    BatchTuningTrial,
    Circuit,
    DropNonUnitaryPass,
    GateType,
    HeisenbergOp,
    HirModule,
    HirPass,
    HirPassManager,
    NoisePreparation,
    OpType,
    ParseError,
    PeepholeFusionPass,
    PhasePolynomialPass,
    PlanView,
    Program,
    Qasm2Import,
    RemoveNoisePass,
    RotationSimplificationPass,
    SamplingExecution,
    StatevectorSqueezePass,
    Target,
    _basis_probabilities_from_bitmasks,
    _record_probabilities_from_records,
    active_width_trace,
    compute_reference_syndrome,
    default_hir_pass_manager,
    get_statevector,
    lower,
    parse,
    parse_file,
    parse_qasm2,
    parse_qasm2_file,
    runtime_isa,
    sample,
    sample_k,
    sample_k_survivors,
    sample_survivors,
    trace,
    version,
)
from clifft._clifft_core import (
    _prepare_hir_for_lowering as _prepare_hir_for_lowering,
)
from clifft._clifft_core import (
    compile as _compile_core,
)
from clifft._sample_result import SampleResult

BasisBitstrings: TypeAlias = str | Sequence[str] | npt.NDArray[np.bool_] | npt.NDArray[np.uint8]
MeasurementRecords: TypeAlias = str | Sequence[str] | npt.NDArray[np.bool_] | npt.NDArray[np.uint8]


@overload
def sample_detectors(
    program: Program,
    shots: int,
    seed: int | None = None,
    threads: int | Literal["auto"] = 1,
    thread_layout: tuple[int, int] | None = None,
    intra_shot_min_active_width: int | None = None,
    batch_size: int | Literal["auto"] = "auto",
    *,
    separate_observables: Literal[False] = False,
    bit_packed: Literal[False] = False,
    tuning_budget_seconds: float | None = None,
    sharing: bool | Literal["auto"] = "auto",
    group_by_noise: bool | Literal["auto"] = "auto",
    noise_preparation: NoisePreparation | Literal["auto"] = "auto",
    max_worker_state_bytes: int = 67108864,
    execution: SamplingExecution | Literal["auto", "tune"] = "auto",
) -> npt.NDArray[np.bool_]: ...


@overload
def sample_detectors(
    program: Program,
    shots: int,
    seed: int | None = None,
    threads: int | Literal["auto"] = 1,
    thread_layout: tuple[int, int] | None = None,
    intra_shot_min_active_width: int | None = None,
    batch_size: int | Literal["auto"] = "auto",
    *,
    separate_observables: Literal[True],
    bit_packed: Literal[False] = False,
    tuning_budget_seconds: float | None = None,
    sharing: bool | Literal["auto"] = "auto",
    group_by_noise: bool | Literal["auto"] = "auto",
    noise_preparation: NoisePreparation | Literal["auto"] = "auto",
    max_worker_state_bytes: int = 67108864,
    execution: SamplingExecution | Literal["auto", "tune"] = "auto",
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]: ...


@overload
def sample_detectors(
    program: Program,
    shots: int,
    seed: int | None = None,
    threads: int | Literal["auto"] = 1,
    thread_layout: tuple[int, int] | None = None,
    intra_shot_min_active_width: int | None = None,
    batch_size: int | Literal["auto"] = "auto",
    *,
    separate_observables: Literal[False] = False,
    bit_packed: Literal[True],
    tuning_budget_seconds: float | None = None,
    sharing: bool | Literal["auto"] = "auto",
    group_by_noise: bool | Literal["auto"] = "auto",
    noise_preparation: NoisePreparation | Literal["auto"] = "auto",
    max_worker_state_bytes: int = 67108864,
    execution: SamplingExecution | Literal["auto", "tune"] = "auto",
) -> npt.NDArray[np.uint8]: ...


@overload
def sample_detectors(
    program: Program,
    shots: int,
    seed: int | None = None,
    threads: int | Literal["auto"] = 1,
    thread_layout: tuple[int, int] | None = None,
    intra_shot_min_active_width: int | None = None,
    batch_size: int | Literal["auto"] = "auto",
    *,
    separate_observables: Literal[True],
    bit_packed: Literal[True],
    tuning_budget_seconds: float | None = None,
    sharing: bool | Literal["auto"] = "auto",
    group_by_noise: bool | Literal["auto"] = "auto",
    noise_preparation: NoisePreparation | Literal["auto"] = "auto",
    max_worker_state_bytes: int = 67108864,
    execution: SamplingExecution | Literal["auto", "tune"] = "auto",
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]: ...


@overload
def sample_detectors(
    program: Program,
    shots: int,
    seed: int | None = None,
    threads: int | Literal["auto"] = 1,
    thread_layout: tuple[int, int] | None = None,
    intra_shot_min_active_width: int | None = None,
    batch_size: int | Literal["auto"] = "auto",
    *,
    separate_observables: bool = False,
    bit_packed: bool = False,
    tuning_budget_seconds: float | None = None,
    sharing: bool | Literal["auto"] = "auto",
    group_by_noise: bool | Literal["auto"] = "auto",
    noise_preparation: NoisePreparation | Literal["auto"] = "auto",
    max_worker_state_bytes: int = 67108864,
    execution: SamplingExecution | Literal["auto", "tune"] = "auto",
) -> (
    npt.NDArray[np.bool_]
    | npt.NDArray[np.uint8]
    | tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]
    | tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]
): ...


def sample_detectors(
    program: Program,
    shots: int,
    seed: int | None = None,
    threads: int | Literal["auto"] = 1,
    thread_layout: tuple[int, int] | None = None,
    intra_shot_min_active_width: int | None = None,
    batch_size: int | Literal["auto"] = "auto",
    *,
    separate_observables: bool = False,
    bit_packed: bool = False,
    tuning_budget_seconds: float | None = None,
    sharing: bool | Literal["auto"] = "auto",
    group_by_noise: bool | Literal["auto"] = "auto",
    noise_preparation: NoisePreparation | Literal["auto"] = "auto",
    max_worker_state_bytes: int = 67108864,
    execution: SamplingExecution | Literal["auto", "tune"] = "auto",
) -> (
    npt.NDArray[np.bool_]
    | npt.NDArray[np.uint8]
    | tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]
    | tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]
):
    """Sample detector events for decoding without retaining measurement rows.

    Return a boolean detector array, or ``(detectors, observables)`` when
    ``separate_observables=True``. With ``bit_packed=True``, return uint8 arrays
    with eight columns per byte, least-significant bit first, and zero padding.
    Arrays share the sampling result's storage. Values follow the program's
    ``normalize_syndromes``, ``expected_detectors``, and ``expected_observables``
    compilation settings; by default they are raw parities, not reference-normalized
    detection events. Other options, including ``sharing``, ``group_by_noise``,
    ``noise_preparation``, ``max_worker_state_bytes``, and ``execution``, follow
    ``sample``.
    For postselected programs, use ``sample_survivors(..., keep_records="syndromes")``.
    """
    result: SampleResult = sample(
        program,
        shots,
        seed=seed,
        threads=threads,
        thread_layout=thread_layout,
        intra_shot_min_active_width=intra_shot_min_active_width,
        batch_size=batch_size,
        tuning_budget_seconds=tuning_budget_seconds,
        keep_records="syndromes",
        bit_packed=bit_packed,
        sharing=sharing,
        group_by_noise=group_by_noise,
        noise_preparation=noise_preparation,
        max_worker_state_bytes=max_worker_state_bytes,
        execution=execution,
    )
    if bit_packed:
        if separate_observables:
            return result.detectors, result.observables
        return result.detectors
    detectors = result.detectors.view(np.bool_)
    if separate_observables:
        return detectors, result.observables.view(np.bool_)
    return detectors


class _MeasurementProgram(Protocol):
    @property
    def num_measurements(self) -> int: ...


def _basis_masks_from_bitstrings(
    program: Program,
    bitstrings: BasisBitstrings,
    bit_order: str,
) -> npt.NDArray[np.uint64]:
    if bit_order not in ("big", "little"):
        raise ValueError("bit_order must be 'big' or 'little'")

    num_qubits = program.num_qubits
    word_count = (num_qubits + 63) // 64

    def set_bit(masks: npt.NDArray[np.uint64], row: int, qubit: int) -> None:
        masks[row, qubit // 64] |= np.uint64(1 << (qubit % 64))

    def fill_string_mask(masks: npt.NDArray[np.uint64], bitstring: str, row: int) -> None:
        if len(bitstring) != num_qubits:
            raise ValueError(
                f"bitstring at index {row} has length {len(bitstring)}, expected {num_qubits}"
            )
        for col, char in enumerate(bitstring):
            if char == "1":
                qubit = col if bit_order == "big" else num_qubits - 1 - col
                set_bit(masks, row, qubit)
            elif char != "0":
                raise ValueError(
                    f"bitstring at index {row} contains {char!r}; expected only '0' and '1'"
                )

    if isinstance(bitstrings, str):
        masks = np.zeros((1, word_count), dtype=np.uint64)
        fill_string_mask(masks, bitstrings, 0)
        return masks

    if isinstance(bitstrings, np.ndarray):
        bit_array = bitstrings
    elif isinstance(bitstrings, Sequence):
        if all(isinstance(bitstring, str) for bitstring in bitstrings):
            masks = np.zeros((len(bitstrings), word_count), dtype=np.uint64)
            for row, bitstring in enumerate(bitstrings):
                fill_string_mask(masks, bitstring, row)
            return masks
        raise TypeError("bitstrings must be strings or a 2D bool/uint8 NumPy array")
    else:
        raise TypeError("bitstrings must be strings or a 2D bool/uint8 NumPy array")

    if bit_array.ndim != 2:
        raise ValueError("bitstrings array must be 2D with shape (num_bitstrings, num_qubits)")
    if bit_array.shape[1] != num_qubits:
        raise ValueError(
            f"bitstrings array has {bit_array.shape[1]} columns, expected {num_qubits}"
        )
    if bit_array.dtype not in (np.dtype("bool"), np.dtype("uint8")):
        raise TypeError("bitstrings array dtype must be bool or uint8")
    if bit_array.dtype == np.dtype("uint8") and np.any((bit_array != 0) & (bit_array != 1)):
        raise ValueError("uint8 bitstrings array must contain only 0 and 1")

    qubit_order_bits = bit_array if bit_order == "big" else bit_array[:, ::-1]
    packed_bytes = np.packbits(qubit_order_bits, axis=1, bitorder="little")
    padded_bytes = word_count * 8
    if packed_bytes.shape[1] != padded_bytes:
        word_aligned = np.zeros((bit_array.shape[0], padded_bytes), dtype=np.uint8)
        word_aligned[:, : packed_bytes.shape[1]] = packed_bytes
        packed_bytes = word_aligned
    # Native little-endian uint64 layout matches Clifft's supported CPU targets
    # and the C++ mask representation.
    return np.ascontiguousarray(
        packed_bytes.view(np.uint64).reshape(bit_array.shape[0], word_count)
    )


def basis_probabilities(
    program: Program,
    bitstrings: BasisBitstrings,
    *,
    bit_order: str = "big",
    return_log: bool = False,
) -> npt.NDArray[np.float64]:
    """Exact Born probabilities of computational-basis bitstrings.

    Requires a unitary program (no measurements, feedback, noise, detectors,
    observables, or post-selection). For circuits with measurements, use
    :func:`record_probabilities` instead.

    ``bit_order="big"`` maps the first character or array column to qubit 0.
    ``bit_order="little"`` maps the last character or array column to qubit 0.

    Pass ``return_log=True`` to get natural-log probabilities. Zero
    probabilities map to ``-inf`` in log output.
    """
    # Report an unavailable original plan before validating the bitstrings.
    _ = program.original_plan
    probs = cast(
        npt.NDArray[np.float64],
        _basis_probabilities_from_bitmasks(
            program, _basis_masks_from_bitstrings(program, bitstrings, bit_order)
        ),
    )
    if return_log:
        # TODO: move logspace accumulation into the C++ amplitude walk so
        # very-rare-bitstring queries don't lose precision through the
        # linear->log conversion. Current path is symmetric with
        # record_probabilities() at the API surface but does not give the
        # precision benefit; that benefit only kicks in once the underlying
        # |amplitude|^2 sum is itself tracked in logspace.
        with np.errstate(divide="ignore"):
            return np.log(probs)
    return probs


def _records_from_outcomes(
    program: _MeasurementProgram,
    records: MeasurementRecords,
) -> npt.NDArray[np.uint8]:
    """Convert string or array measurement records into a 2D uint8 array.

    The output has shape ``(num_records, program.num_measurements)`` and
    contains only 0/1 entries. Each row is a single measurement record in
    record-position order (matching ``sample().measurements``).
    """
    num_meas = program.num_measurements

    def fill_string_record(out: npt.NDArray[np.uint8], record: str, row: int) -> None:
        if len(record) != num_meas:
            raise ValueError(f"record at index {row} has length {len(record)}, expected {num_meas}")
        for col, char in enumerate(record):
            if char == "0":
                out[row, col] = 0
            elif char == "1":
                out[row, col] = 1
            else:
                raise ValueError(
                    f"record at index {row} contains {char!r}; expected only '0' and '1'"
                )

    if isinstance(records, str):
        out = np.zeros((1, num_meas), dtype=np.uint8)
        fill_string_record(out, records, 0)
        return out

    if isinstance(records, np.ndarray):
        bit_array = records
    elif isinstance(records, Sequence):
        if all(isinstance(record, str) for record in records):
            out = np.zeros((len(records), num_meas), dtype=np.uint8)
            for row, record in enumerate(records):
                fill_string_record(out, record, row)
            return out
        raise TypeError("records must be strings or a 2D bool/uint8 NumPy array")
    else:
        raise TypeError("records must be strings or a 2D bool/uint8 NumPy array")

    if bit_array.ndim != 2:
        raise ValueError("records array must be 2D with shape (num_records, num_measurements)")
    if bit_array.shape[1] != num_meas:
        raise ValueError(f"records array has {bit_array.shape[1]} columns, expected {num_meas}")
    if bit_array.dtype not in (np.dtype("bool"), np.dtype("uint8")):
        raise TypeError("records array dtype must be bool or uint8")
    if bit_array.dtype == np.dtype("uint8") and np.any((bit_array != 0) & (bit_array != 1)):
        raise ValueError("uint8 records array must contain only 0 and 1")
    return np.ascontiguousarray(bit_array.astype(np.uint8, copy=False))


def record_probabilities(
    program: Program,
    records: MeasurementRecords,
    *,
    return_log: bool = False,
) -> npt.NDArray[np.float64]:
    """Exact joint probabilities of measurement records under ``sample()``.

    Requires at least one measurement. For a purely unitary program with no
    measurements, use :func:`basis_probabilities` instead.

    ``records`` is one of: a single record string (e.g. ``"010"``), a
    sequence of record strings, or a 2D ``bool`` / ``uint8`` array of
    shape ``(num_records, program.num_measurements)``. Each record is
    interpreted in measurement order -- position ``i`` is the i-th entry
    sample().measurements would emit.

    Records the program cannot emit are reported as ``0.0`` (or ``-inf``
    when ``return_log=True``). For deep circuits whose probabilities
    underflow float64, pass ``return_log=True`` so the log-domain values
    survive.
    """
    # Report an unavailable original plan before validating the records.
    _ = program.original_plan
    # Reject zero-measurement programs up front so a user who passes a real
    # record string against a unitary program gets the right hint rather
    # than the wrapper's record-length mismatch error.
    if program.num_measurements == 0:
        raise ValueError(
            "record_probabilities() requires a program with at least one "
            "measurement; use clifft.basis_probabilities() for unitary circuits."
        )
    record_array = _records_from_outcomes(program, records)
    log_probs = cast(
        npt.NDArray[np.float64],
        _record_probabilities_from_records(program, record_array),
    )
    # C++ marks unreachable records with the finite sentinel
    # numpy.finfo(float64).min (-DBL_MAX). Translate it back to the
    # Pythonic -inf for log output, and rely on the natural underflow
    # to 0.0 under np.exp for the linear case.
    if return_log:
        return np.where(log_probs == np.finfo(np.float64).min, -np.inf, log_probs)
    return np.exp(log_probs)


class _DefaultPasses:
    """Sentinel marker for compile()'s default optimization passes."""


_DEFAULT_PASSES = _DefaultPasses()


def compile(
    stim_text: str,
    postselection_mask: list[int] | None = None,
    expected_detectors: list[int] | None = None,
    expected_observables: list[int] | None = None,
    normalize_syndromes: bool = False,
    hir_passes: HirPassManager | None | _DefaultPasses = _DEFAULT_PASSES,
    input_format: Literal["stim", "qasm2"] = "stim",
    *,
    reconstruction: bool | Literal["auto"] = "auto",
    runtime_frame: bool | Literal["auto"] = False,
) -> Program:
    """Compile a quantum circuit string to an executable sampling program.

    Ordinary compilation runs parse -> trace -> [HIR optimize], then plans and
    prepares the result as a reusable sampling program.

    When ``normalize_syndromes=True``, a noiseless reference shot is
    executed internally to extract expected detector and observable
    parities. Detectors and observables are then XOR-normalized so
    that 0 means 'matches noiseless reference' and 1 means 'error'.

    Reference sampling removes stochastic and readout noise without checking
    determinism. Coherent error rotations remain; for these errors, supply
    expected parities from the intended ideal circuit instead.

    Args:
        stim_text: Circuit text in the format selected by ``input_format``.
        postselection_mask: Optional list of uint8 flags, one per detector.
            Detectors where mask[i] != 0 become post-selection checks
            that abort the shot early if their parity is non-zero.
        expected_detectors: Optional noiseless reference parities for detectors.
        expected_observables: Optional noiseless reference parities for observables.
        normalize_syndromes: If True, auto-compute reference parities from a
            noiseless reference shot (mutually exclusive with explicit parities).
        hir_passes: HirPassManager of optimization passes for the ordinary
            (sequential) plan. Defaults to ``default_hir_pass_manager()``. Pass
            ``None`` to skip. Runtime-frame and reconstructed plans start from
            the source circuit and manage their own optimization, so
            ``hir_passes`` is skipped when no ordinary plan is built (for
            example, circuits with non-Pauli conditioned gates). Passes that
            change the sampling distribution (such as ``RemoveNoisePass`` or
            ``DropNonUnitaryPass``) raise ``ValueError``; run them on the
            traced HIR and call ``lower()`` instead.
        input_format: ``"stim"`` for Clifft's Stim-compatible syntax or
            ``"qasm2"`` for the supported unitary OpenQASM 2 subset.
        reconstruction: By default, ``"auto"`` selects bounded output-specific
            CPU sampling plans when they reduce active width or estimated work
            without harming postselected rejection. Pass ``True`` to use the
            full reconstruction budget for strictly narrower plans, or ``False``
            to use the original plan for all outputs. Inspect each plan with
            ``program.sampling_plan(keep_records=...)``. If the original plan
            is too wide, sampling can still use a reconstructed plan. State
            queries, exact probabilities, replay, and fixed-fault sampling
            then raise ``OverflowError``.
        runtime_frame: Noise and random measurement outcomes can flip the
            signs of T-like rotations, and the original plan then keeps one
            active qubit for every rotation whose sign varies. ``True``
            instead tracks those sign flips in a Clifford frame that each
            shot updates as it runs, which keeps such a region at the active
            width of its noiseless circuit. This helps wide noisy magic-state
            factories and costs time on circuits that are already narrow.
            ``True`` keeps the ordinary plan if the compiler can prove that
            the frame needs a wider dense state. A larger upper bound alone
            still allows the frame.
            ``"auto"`` plans both ways and keeps the frame when the ordinary
            original plan is too wide for a dense state, or is at least 16
            wide and the frame lowers the active-width bound by 4 or more.
            ``False`` (default) never uses it. Non-Pauli conditioned gates
            (such as ``CS rec[-1] 0`` or ``CT rec[-1] 0``) require a runtime
            frame: ``True`` and ``"auto"`` always select the frame plan, while
            ``False`` raises ``ValueError``. The frame plan replaces the
            original plan, so ``program.original_plan.uses_runtime_frame``
            reports the choice and ``program.runtime_frame_fallback_reason``
            explains a plan without one. The frame is planned from the circuit
            before ``hir_passes`` run; with a non-Pauli conditioned gate no
            ordinary plan is built, so ``hir_passes`` is skipped.
            A frame plan's ``peak_active_width`` is an upper bound. It runs on
            the scalar and shared CPU executors and does not support
            instruments or the GPU backends.
    """
    if isinstance(hir_passes, _DefaultPasses):
        hir_passes = default_hir_pass_manager()
    return _compile_core(
        stim_text,
        postselection_mask if postselection_mask is not None else [],
        expected_detectors if expected_detectors is not None else [],
        expected_observables if expected_observables is not None else [],
        normalize_syndromes,
        hir_passes,
        reconstruction=reconstruction,
        input_format=input_format,
        runtime_frame=runtime_frame,
    )


__all__ = [
    "ActiveWidthSchedulePass",
    "AstNode",
    "BasisBitstrings",
    "BatchTuningReport",
    "BatchTuningTrial",
    "Circuit",
    "DropNonUnitaryPass",
    "GateType",
    "HeisenbergOp",
    "HirModule",
    "HirPass",
    "HirPassManager",
    "MeasurementRecords",
    "NoisePreparation",
    "OpType",
    "ParseError",
    "PeepholeFusionPass",
    "PhasePolynomialPass",
    "PlanView",
    "Program",
    "Qasm2Import",
    "RemoveNoisePass",
    "RotationSimplificationPass",
    "SampleResult",
    "SamplingExecution",
    "StatevectorSqueezePass",
    "Target",
    "active_width_trace",
    "basis_probabilities",
    "compile",
    "compute_reference_syndrome",
    "default_hir_pass_manager",
    "experimental",
    "get_statevector",
    "lower",
    "noncomp",
    "parse",
    "parse_file",
    "parse_qasm2",
    "parse_qasm2_file",
    "record_probabilities",
    "runtime_isa",
    "sample",
    "sample_k",
    "sample_k_survivors",
    "sample_survivors",
    "sample_detectors",
    "trace",
    "version",
]

__version__ = version()


def __getattr__(name: str) -> ModuleType:
    if name == "experimental":
        module = importlib.import_module("clifft.experimental")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
