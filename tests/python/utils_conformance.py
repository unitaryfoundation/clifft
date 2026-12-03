"""Shared compiler configurations and independent sampling assertions."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from importlib import import_module
from itertools import product
from types import ModuleType
from typing import Any, Literal, NoReturn

import numpy as np
import numpy.typing as npt
import pytest

import clifft


@dataclass(frozen=True)
class CompilerProfile:
    name: str
    make_passes: Callable[[], Any]

    def compile(self, source: str) -> Any:
        # Pass instances may carry mutable state; never cache a pass manager.
        return clifft.compile(source, hir_passes=self.make_passes(), reconstruction=False)


def fusion_squeeze_passes() -> clifft.HirPassManager:
    manager = clifft.HirPassManager()
    manager.add(clifft.PeepholeFusionPass())
    manager.add(clifft.StatevectorSqueezePass())
    return manager


def active_width_passes(
    schedule_pass: clifft.ActiveWidthSchedulePass | None = None,
) -> clifft.HirPassManager:
    manager = fusion_squeeze_passes()
    manager.add(schedule_pass if schedule_pass is not None else clifft.ActiveWidthSchedulePass())
    return manager


def default_scheduled_passes() -> clifft.HirPassManager:
    manager = clifft.default_hir_pass_manager()
    manager.add(clifft.ActiveWidthSchedulePass())
    return manager


UNOPTIMIZED = CompilerProfile("unoptimized", lambda: None)
FUSION_SQUEEZE = CompilerProfile("fusion-squeeze", fusion_squeeze_passes)
DEFAULT = CompilerProfile("default", lambda: clifft.default_hir_pass_manager())
ACTIVE_WIDTH = CompilerProfile("active-width", lambda: active_width_passes())
DEFAULT_SCHEDULED = CompilerProfile("default-scheduled", default_scheduled_passes)
COMPILER_PROFILES = (UNOPTIMIZED, DEFAULT, FUSION_SQUEEZE, DEFAULT_SCHEDULED)


def skip_unavailable_thread_layout(error: ValueError, layout: tuple[int, int]) -> NoReturn:
    if (
        layout[1] > 1
        and str(error) == "thread_layout intra-shot workers require an OpenMP-enabled build"
    ):
        pytest.skip("Clifft was built without OpenMP")
    if min(layout) > 1 and str(error) == "hybrid thread_layout requires OMP_PROC_BIND=false":
        pytest.skip("Hybrid sampling requires OMP_PROC_BIND=false")
    raise error


@dataclass(frozen=True)
class CpuSamplingMode:
    name: str
    batch_size: int | str
    threads: int = 1
    thread_layout: tuple[int, int] | None = None
    intra_shot_min_active_width: int | None = None
    execution: str = "auto"
    tuning_budget_seconds: float | None = None

    @staticmethod
    def compile(source: str, **kwargs: Any) -> Any:
        # Exercise each executor on the plan requested by the conformance case.
        kwargs.setdefault("reconstruction", False)
        return clifft.compile(source, **kwargs)

    def sample(self, program: Any, shots: int, seed: int | None = None) -> Any:
        try:
            return clifft.sample(
                program,
                shots,
                seed=seed,
                threads=self.threads,
                batch_size=self.batch_size,
                execution=self.execution,
                tuning_budget_seconds=self.tuning_budget_seconds,
                thread_layout=self.thread_layout,
                intra_shot_min_active_width=self.intra_shot_min_active_width,
            )
        except ValueError as error:
            if self.thread_layout is not None:
                skip_unavailable_thread_layout(error, self.thread_layout)
            raise

    def sample_survivors(
        self, program: Any, shots: int, *, seed: int | None = None, keep_records: bool = False
    ) -> Any:
        try:
            return clifft.sample_survivors(
                program,
                shots,
                seed=seed,
                keep_records=keep_records,
                threads=self.threads,
                batch_size=self.batch_size,
                execution=self.execution,
                tuning_budget_seconds=self.tuning_budget_seconds,
                thread_layout=self.thread_layout,
                intra_shot_min_active_width=self.intra_shot_min_active_width,
            )
        except ValueError as error:
            if self.thread_layout is not None:
                skip_unavailable_thread_layout(error, self.thread_layout)
            raise

    def sample_k(self, program: Any, shots: int, k: int, seed: int | None = None) -> Any:
        try:
            return clifft.sample_k(
                program,
                shots,
                k=k,
                seed=seed,
                threads=self.threads,
                batch_size=self.batch_size,
                execution=self.execution,
                tuning_budget_seconds=self.tuning_budget_seconds,
                thread_layout=self.thread_layout,
                intra_shot_min_active_width=self.intra_shot_min_active_width,
            )
        except ValueError as error:
            if self.thread_layout is not None:
                skip_unavailable_thread_layout(error, self.thread_layout)
            raise

    def sample_k_survivors(
        self,
        program: Any,
        shots: int,
        k: int,
        *,
        seed: int | None = None,
        keep_records: bool = False,
    ) -> Any:
        try:
            return clifft.sample_k_survivors(
                program,
                shots,
                k=k,
                seed=seed,
                keep_records=keep_records,
                threads=self.threads,
                batch_size=self.batch_size,
                execution=self.execution,
                tuning_budget_seconds=self.tuning_budget_seconds,
                thread_layout=self.thread_layout,
                intra_shot_min_active_width=self.intra_shot_min_active_width,
            )
        except ValueError as error:
            if self.thread_layout is not None:
                skip_unavailable_thread_layout(error, self.thread_layout)
            raise


CPU_SAMPLING_MODES = (
    CpuSamplingMode("single-shot", 1),
    CpuSamplingMode("packed-65", 65),
    CpuSamplingMode("automatic", "auto"),
    CpuSamplingMode("single-shot-2-workers", 1, threads=2),
    CpuSamplingMode("packed-65-2-workers", 65, threads=2),
    CpuSamplingMode("intra-shot-2-workers", 1, thread_layout=(1, 2), intra_shot_min_active_width=3),
    CpuSamplingMode("hybrid-2x2-workers", 1, thread_layout=(2, 2), intra_shot_min_active_width=3),
)

# Semantic tests opt into calibration separately: retuning can select a different
# configuration and therefore different seeded rows on the next call.
CPU_TUNING_MODES = (
    CpuSamplingMode("tuned", "auto", execution="tune", tuning_budget_seconds=0.05),
    CpuSamplingMode(
        "tuned-2-workers", "auto", threads=2, execution="tune", tuning_budget_seconds=0.05
    ),
)


@dataclass(frozen=True)
class NoncompSamplingMode:
    """Run shared computational circuits through an explicitly selected backend."""

    name: str
    execution: Literal["fixed", "trajectory", "online"]
    batch_size: int = 1
    threads: int = 1

    def compile(self, source: str, *, max_active_width: int | None = None) -> Any:
        return clifft.noncomp.compile(
            source,
            clifft.noncomp.Model(),
            execution=self.execution,
            final_status=True,
            max_active_width=max_active_width,
        )

    def sample(self, program: Any, shots: int, seed: int | None = None) -> Any:
        assert program.strategy == self.execution
        result = program.sample(
            shots, seed=seed, batch_size=self.batch_size, threads=self.threads, collect_stats=True
        )
        stats = result.stats
        assert stats is not None and stats.strategy == self.execution
        assert stats.fallback_reason is None
        work_items = (shots + self.batch_size - 1) // self.batch_size
        assert stats.workers == min(self.threads, work_items)
        assert getattr(stats, f"{self.execution}_shots") == shots
        assert stats.scalar_shots == (shots if self.batch_size == 1 else 0)
        assert stats.packed_shots == (shots if self.batch_size > 1 else 0)
        if self.batch_size > 1:
            assert stats.batch_size == self.batch_size
            assert stats.packed_batches == (shots + self.batch_size - 1) // self.batch_size
        if self.execution == "online":
            assert stats.initial_compilations == stats.continuation_compilations == 0
        # This adapter uses an empty physical model: every carrier remains
        # computational, and every retained herald must report ordinary readout.
        assert result.final_status.shape == (shots, result.num_qubits)
        np.testing.assert_array_equal(result.final_status, clifft.noncomp.QubitStatus.COMPUTATIONAL)
        assert result.heralds.shape == result.measurements.shape
        np.testing.assert_array_equal(result.heralds, 0)
        return result


# Worker and batch choices cover distinct paths without crossing every axis.
NONCOMP_SAMPLING_MODES = (
    NoncompSamplingMode("fixed-scalar", "fixed"),
    NoncompSamplingMode("fixed-packed-65-2-workers", "fixed", batch_size=65, threads=2),
    NoncompSamplingMode("trajectory", "trajectory"),
    NoncompSamplingMode("online-2-workers", "online", threads=2),
)


@dataclass(frozen=True)
class GpuSamplingProgram:
    sampler: Any

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sampler.program, name)


@dataclass(frozen=True)
class GpuSamplingMode:
    name: str
    backend: Literal["hip", "cuda"]
    tier: Literal["auto", "block_shared", "block_global"] = "auto"
    precision: Literal["fp64", "fp32"] = "fp64"

    @property
    def api(self) -> ModuleType:
        return import_module(f"clifft.experimental.{self.backend}")

    def require_available(self) -> None:
        if not self.api.is_available():
            pytest.skip(self.api.backend_info())

    def compile(self, source: str, **kwargs: Any) -> GpuSamplingProgram:
        program = self.api.compile(source, **kwargs)
        # Keep workspace bounded and reuse it across calls on this program.
        sampler = self.api.Sampler(
            program, precision=self.precision, tier=self.tier, max_batch_shots=65
        )
        assert sampler.precision == self.precision and (
            self.tier == "auto" or sampler.tier == self.tier
        ), (
            f"{self.backend}: requested precision={self.precision}, tier={self.tier}; "
            f"got precision={sampler.precision}, tier={sampler.tier}"
        )
        return GpuSamplingProgram(sampler)

    def sample(self, program: GpuSamplingProgram, shots: int, seed: int | None = None) -> Any:
        return program.sampler.sample(shots, seed=seed)

    def sample_survivors(
        self,
        program: GpuSamplingProgram,
        shots: int,
        *,
        seed: int | None = None,
        keep_records: bool = False,
    ) -> Any:
        return program.sampler.sample_survivors(shots, seed=seed, keep_records=keep_records)


GPU_SAMPLING_MODES = (
    GpuSamplingMode("hip-fp64", "hip"),
    GpuSamplingMode("cuda-fp64", "cuda"),
    GpuSamplingMode("hip-fp32", "hip", precision="fp32"),
    GpuSamplingMode("cuda-fp32", "cuda", precision="fp32"),
)
_GPU_COOPERATIVE_TIERS: tuple[Literal["block_shared", "block_global"], ...] = (
    "block_shared",
    "block_global",
)
GPU_COOPERATIVE_SAMPLING_MODES = tuple(
    replace(mode, name=f"{mode.name}-{tier.replace('_', '-')}", tier=tier)
    for mode in GPU_SAMPLING_MODES
    for tier in _GPU_COOPERATIVE_TIERS
)
# Selected active-state tests opt into forced tiers without multiplying the whole suite.
SAMPLING_MODES_WITH_GPU_TIERS = (
    CPU_SAMPLING_MODES + GPU_SAMPLING_MODES + GPU_COOPERATIVE_SAMPLING_MODES
)
SamplingMode = CpuSamplingMode | GpuSamplingMode


def expectation_atol(mode: SamplingMode, *, fp64: float) -> float:
    """Numerical error budget for small-circuit probes, separate from shot noise."""
    # FP32 state updates accumulate rounding before the FP64 expectation reduction.
    if isinstance(mode, GpuSamplingMode) and mode.precision == "fp32":
        return max(fp64, 2e-5)
    return fp64


# Two full packed-65 batches plus a tail allow both workers to receive work.
SMALL_CIRCUIT_SHOTS = 2 * 65 + 1


@lru_cache(maxsize=256)
def unitary_reference(source: str) -> npt.NDArray[np.complex128]:
    """Calculate once per source per worker, independently of compiler profiles."""
    # Loading Aer before Clifft can change OpenMP initialization on macOS.
    # CPU sampling fixtures need no reference simulator at import time.
    from utils_qiskit import qiskit_statevector, stim_to_qiskit_noiseless

    state = qiskit_statevector(stim_to_qiskit_noiseless(source))
    state.setflags(write=False)
    return state


CATEGORICAL_NOISE_SOURCE = (
    "H 0\nCX 0 1\nPAULI_CHANNEL_1(0.1, 0.15, 0.25) 0\n"
    "E(0.2) X1 X2\nELSE_CORRELATED_ERROR(0.5) Z0 X2\n"
    "CX 0 1\nH 0\nM(0.125) 0\nM 1 2\nCX rec[-3] 3\nM 3\n"
    "DETECTOR rec[-4] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-3]"
)


def categorical_noise_reference(
    pauli_weights: tuple[Fraction, ...] = (
        Fraction(1, 2),
        Fraction(1, 10),
        Fraction(3, 20),
        Fraction(1, 4),
    ),
) -> npt.NDArray[np.float64]:
    """Enumerate P(K, record) for a Bell decoder, correlated chain and readout.

    The decoder maps I/X/Y/Z on the first Bell qubit to (z, x) =
    00/01/11/10. The second site applies X1 X2 with probability 1/5,
    Z0 X2 with probability (1 - 1/5)/2, or neither. Readout flips z
    with probability 1/8; feedback copies that reported bit to qubit 3.
    All 24 configurations are included using rational arithmetic: omitted
    mass is exactly zero, independently of production noise-site extraction.
    """
    joint = np.full((4, 16), Fraction(0), dtype=object)
    for pauli, correlated, readout in product(range(4), range(3), range(2)):
        weight = (
            pauli_weights[pauli]
            * (Fraction(2, 5), Fraction(1, 5), Fraction(2, 5))[correlated]
            * (Fraction(7, 8), Fraction(1, 8))[readout]
        )
        record = (0, 2, 3, 1)[pauli] ^ (0, 6, 5)[correlated] ^ readout
        record |= (record & 1) << 3
        k = (pauli != 0) + (correlated != 0) + readout
        joint[k, record] += weight
    assert joint.sum() == 1
    return np.asarray(joint, dtype=np.float64)


def assert_joint_distribution(measurements: npt.NDArray[np.uint8], expected: npt.ArrayLike) -> None:
    """Compare a small complete record histogram, with a family-wise error bound."""
    probabilities = np.asarray(expected, dtype=np.float64)
    assert measurements.ndim == 2 and 0 < measurements.shape[0]
    shots, width = measurements.shape
    assert width <= 10, "joint enumeration is deliberately bounded to small records"
    assert np.all((measurements == 0) | (measurements == 1))
    assert probabilities.shape == (1 << width,)
    assert np.all(np.isfinite(probabilities)) and np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(), 1, atol=1e-12, rtol=0)

    keys = measurements.astype(np.int64) @ (1 << np.arange(width))
    counts = np.bincount(keys, minlength=len(probabilities))
    frequencies = counts / shots
    # Bernstein's bound, unioned over all bins, keeps the test meaningful
    # without a normal approximation for rare outcomes. The 1e-7 budget is
    # per comparison, not per bin; exact zero has a stricter check below.
    log_bound = np.log(2 * len(probabilities) / 1e-7)
    variance = probabilities * np.maximum(1 - probabilities, 0)
    tolerance = np.sqrt(2 * variance * log_bound / shots) + 2 * log_bound / (3 * shots)
    np.testing.assert_array_equal(counts[probabilities == 0], 0)
    assert np.all(np.abs(frequencies - probabilities) <= tolerance), (
        f"Joint distribution differs: expected={probabilities}, "
        f"observed={frequencies}, tolerance={tolerance}"
    )


def unpack_bits(packed: npt.NDArray[np.uint8], columns: int) -> npt.NDArray[np.uint8]:
    """Unpack little-endian bit-packed rows to `columns` binary uint8 columns."""
    assert columns >= 0
    if columns == 0:
        return np.empty((packed.shape[0], 0), dtype=np.uint8)
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :columns]


def assert_two_sample_close(
    counts_a: npt.ArrayLike,
    shots_a: int,
    counts_b: npt.ArrayLike,
    shots_b: int,
    *,
    sigma: float = 7.0,
    floor_counts: float = 12.0,
) -> None:
    """Compare Bernoulli event counts from two independent shot budgets."""
    assert shots_a > 0 and shots_b > 0
    a = np.asarray(counts_a, dtype=np.float64)
    b = np.asarray(counts_b, dtype=np.float64)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.all((a >= 0) & (a <= shots_a)) and np.all((b >= 0) & (b <= shots_b))
    p_a = a / shots_a
    p_b = b / shots_b
    pooled = (a + b) / (shots_a + shots_b)
    se = np.sqrt(pooled * np.maximum(1.0 - pooled, 0.0) * (1.0 / shots_a + 1.0 / shots_b))
    tol = sigma * se + floor_counts / min(shots_a, shots_b)
    assert np.all(
        np.abs(p_a - p_b) <= tol
    ), f"Two-sample rates differ: p_a={p_a}, p_b={p_b}, tol={tol}"
