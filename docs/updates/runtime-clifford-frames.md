# Runtime Clifford Frames and Feed-Forward (v0.15.0)

**Release date:** December 15, 2026 <!-- TODO: update date to final v0.15.0 release date -->

Clifft 0.15.0 introduces an opt-in **runtime Clifford frame** (`runtime_frame="auto"`
or `True` in `clifft.compile()`). That single mechanism unlocks two capabilities:

1. **Narrower active states on noisy $T$ regions:** circuits where noise breaks
   static $T$-gate cancellation can stay tractable without blowing up the dense
   active state.
2. **Classical feed-forward and in-circuit decoding:** you can write conditional
   Clifford and non-Clifford corrections (`CS`, `CR_Z`, and friends) alongside
   multi-measurement parity and decoder lookups (`MPARITY`, `CONTROL_TABLE`,
   `MCONTROL`) in one circuit.

This release also adds reusable CPU execution calibration (`execution="tune"`
and `execution=result.execution`) and broader trajectory sharing on ordinary
plans. Equally important, v0.15.0 sets up the next step in v0.16.0:
consolidating Clifft's optimization, reconstruction, and frame-based planning
paths into one automatic flow so users get strong sampling performance without
picking representations by hand.

## Smaller active states on noisy T regions

In Clifft's default compiled mode, all Clifford structure is folded offline so
each shot evolves only a $2^k$-amplitude active state. That breaks down when
noise or random measurement outcomes flip the signs of commuting $T$ gates: two
rotations that cancel in a noiseless circuit may cancel on only some shots, and
keeping every sign-varying rotation forces the static planner to widen the dense
state.

A runtime Clifford frame separates those sign changes from the dense active
state. The compiler reduces commuting $T$ regions (up to 2,048 independent
axes) with fixed signs and emits conditional Clifford updates on a compact
per-shot frame that tracks which signs flipped. When measurements or resets
fix part of the frame, Clifft retires or releases those coordinates so repeated
factory rounds do not accumulate width.

```python
import clifft

circuit = """
H 0
CX 0 1
X_ERROR(0.1) 0
T 0
T_DAG 1
MPP X0*X1
DETECTOR rec[-1]
"""
ordinary = clifft.compile(circuit)
frame = clifft.compile(circuit, runtime_frame=True)

assert ordinary.original_plan.peak_active_width == 1
assert frame.original_plan.uses_runtime_frame
assert frame.original_plan.peak_active_width == 0
```

Runtime-frame plans run on both the scalar and shared CPU executors and support
fixed-fault sampling, exact record probabilities, and `EXP_VAL` probes. Inspect
`program.original_plan.uses_runtime_frame` and
`program.runtime_frame_fallback_reason` to see what the compiler chose. See
[Runtime Clifford frame for noisy T regions](../guide/compilation.md#runtime-clifford-frame-for-noisy-t-regions)
and the [Runtime Clifford Frames theory guide](../theory/runtime-clifford-frame.md)
for details and limits.

## Conditioned gates and in-circuit decoding

The same runtime frame makes non-Pauli classical feed-forward natural to
simulate. Using `C`-prefixed gate syntax inspired by
[Magna](../acknowledgments.md#magna), you can write a teleported $T$ gate and
its conditional $S$ correction directly in a Stim-format circuit:

```python
import clifft

teleport = """
H 0 1
T 0
CX 1 0
M 0
CS rec[-1] 1
"""
program = clifft.compile(teleport, runtime_frame="auto")
assert program.original_plan.uses_runtime_frame
assert program.original_plan.peak_active_width == 1
```

Conditioned Clifford gates update the per-shot frame without promoting dense
coordinates; conditioned non-Clifford gates promote a coordinate only on shots
where the condition fires. When a correction depends on multiple measurements,
combine them inside the circuit with `MPARITY` or a syndrome lookup table
(`CONTROL_TABLE` / `MCONTROL`). The compiler also commutes rotations across
conditioned gates and reschedules independent teleportations to reuse active
qubits.

Follow the new
[T Gate Teleportation with Classical Feed-Forward](../guide/t-gate-teleportation.md)
tutorial for an end-to-end walkthrough—from two-qubit teleportation verified
with `EXP_VAL` probes to a `[[7, 1, 3]]` Steane-code logical $T$ gate with
in-circuit syndrome decoding under readout noise. See
[Conditioned Gates](../reference/gates.md#conditioned-gates) for the full
syntax.

## Reusable CPU calibration and broader sharing

For repeated CPU sampling runs on the same circuit, v0.15.0 replaces
`batch_size="tune"` with `execution="tune"`. Calibration now compares noise
preparation and grouping alongside batching and sharing, and returns a reusable
`result.execution` configuration:

```python
import clifft

program = clifft.compile("H 0\nT 0\nH 0\nM 0")
tuned = clifft.sample(
    program, shots=10_000, seed=42, execution="tune", tuning_budget_seconds=0.05
)
reused = clifft.sample(program, shots=10_000, seed=43, execution=tuned.execution)
assert reused.execution == tuned.execution
```

Separately, ordinary plans now absorb symbolic dormant-coordinate promotion
signs directly into the Pauli frame, cutting shared-trajectory group splits and
enabling automatic sharing on wider circuits without extra configuration. See
[Budgeted calibration](../guide/cpu-execution.md#budgeted-calibration) and the
[release notes](https://github.com/unitaryfoundation/clifft/blob/main/CHANGELOG.md)
for the three v0.15.0 breaking changes (`execution="tune"`, `compile()` pass
restrictions, and near-$T$ angle canonicalization).

## Release benchmark results

<!-- TODO: add reviewed v0.15.0rc1 benchmark summary, figures, and Performance guide link once RC1 benchmarks finish -->

*Pending reviewed `v0.15.0rc1` benchmark results.*

## Looking ahead to v0.16.0

In v0.15.0, `runtime_frame=False` remains the default. Over the last few
releases, Clifft has added several strong planning and execution tools—local
optimization and scheduling, global sampling reconstruction, runtime Clifford
frames, and shared CPU execution—that currently sit in partially separate
flows. Those flows interact: a local rewrite that narrows an ordinary plan can
split a commuting $T$ region that a runtime frame needs, and the best plan can
depend on whether you ask for full measurements, syndromes, or survivor counts.

In v0.16.0, we plan to consolidate these planning, optimization, and execution
decisions behind automatic plan selection—making `runtime_frame="auto"` part of
the default `clifft.compile()` path so Clifft chooses the right formulation,
state representation, and executor for your requested outputs automatically.
You can follow and weigh in on the design in
[Discussion #823](https://github.com/unitaryfoundation/clifft/discussions/823).
