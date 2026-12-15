# Runtime Clifford Frames and Feed-Forward (v0.15.0)

**Release date:** December 15, 2026 <!-- TODO: update date to final v0.15.0 release date -->

When you teleport a $T$ gate, a measurement tells you whether to apply an
$S$ correction. Clifft 0.15.0 extends classical feed-forward beyond Pauli
corrections to every non-identity unitary gate Clifft supports. You can now
decode a noisy logical measurement and apply the correction in one circuit.

The same opt-in **runtime Clifford frame** that tracks the conditional $S$
gate can also shrink the active state in noisy circuits. A Pauli fault can
turn a $T$ rotation into $T^\dagger$, so here too the two branches differ
by a Clifford gate.

For repeated CPU sampling jobs, you can also calibrate once and reuse the
settings. More circuits now benefit from shared trajectory execution by
default.

## Smaller active states on noisy T regions

Clifft stores $2^k$ amplitudes for an active width of $k$ qubits. Two $T$
rotations that cancel in a noiseless circuit can cost an extra active qubit
if a fault flips the sign of one rotation on some shots. Across a whole
layer of a magic-state factory, those extra qubits can make simulation
prohibitively expensive.

Since $T^\dagger = S^\dagger T$, Clifft can simplify commuting $T$ rotations
at compile time with their signs fixed, then track an $S^\dagger$ correction
on the shots where a $T$ becomes $T^\dagger$. The runtime Clifford frame
stores these corrections separately from the dense active state. Clifft
can reduce regions with up to 2,048 independent rotation axes this way.
Measurements and resets can free those coordinates for the next round.

Consider a Bell pair. The phases from `T 0` and `T_DAG 1` cancel on both
$|00\rangle$ and $|11\rangle$. An $X$ error on qubit 0 changes those
components to $|10\rangle$ and $|01\rangle$, so the gates now leave a
relative phase of $\pi/2$.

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

The ordinary plan reserves one active qubit for the shots with an error.
The frame absorbs the remaining Clifford phase, so the peak active width
drops to **zero**. We use `runtime_frame=True` here because `"auto"` keeps the
ordinary plan on this tiny circuit, where updating a frame can cost more
than it saves.

Runtime-frame plans run on both the scalar and shared CPU executors and support
fixed-fault sampling, exact record probabilities, and `EXP_VAL` probes. Inspect
`program.original_plan.uses_runtime_frame` and
`program.runtime_frame_fallback_reason` to see what the compiler chose. See
[Runtime Clifford frame for noisy T regions](../guide/compilation.md#runtime-clifford-frame-for-noisy-t-regions)
and the [Runtime Clifford Frames theory guide](../theory/runtime-clifford-frame.md)
for details and limits.

## Conditioned gates and in-circuit decoding

In $T$-gate teleportation, the circuit itself specifies the correction.
Measuring qubit 0 leaves the data on qubit 1 with $T$ applied for outcome
0 or $T^\dagger$ for outcome 1. Because $S T^\dagger = T$, applying $S$
only on outcome 1 gives the same $T$ gate on both branches.

Clifft's `C`-prefixed [conditioned gates](../reference/gates.md#conditioned-gates)
follow the syntax of [Magna](../acknowledgments.md#magna). Here
`CS rec[-1] 1` applies $S$ to qubit 1 when the latest measurement is 1.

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

For non-Pauli corrections such as `CS` or `CR_Z`, set `runtime_frame="auto"`
or `True` in `clifft.compile()`. Both enable frame planning at any width for
these gates. A conditioned Clifford updates the frame without adding an
active qubit. A conditioned non-Clifford rotation can increase the active
width only on shots where the condition holds.

The compiler can also reschedule independent teleportations. One of our
[test circuits](https://github.com/unitaryfoundation/clifft/blob/13d0c24bd47895fc6e397f051d7f1c05b34170b2/tests/python/test_conditioned_gates.py#L571-L596)
prepares 60 magic states before measuring any of them. By consuming each
state before preparing the next, Clifft simulates **60 noiseless $T$
teleportations with just one active qubit**.

What if the correction depends on several noisy measurements? You can
compute their parity with `MPARITY` or use `CONTROL_TABLE` and `MCONTROL` to
look up a decoded result. These [computed record bits](../reference/gates.md#computed-record-bits)
and Pauli feedback both work with the default `runtime_frame=False`.

The [T Gate Teleportation tutorial](../guide/t-gate-teleportation.md)
extends the two-qubit example to a logical $T$ gate in the Steane code.
A single readout error flips the raw parity, but the decoder corrects any
single error. When each of the seven readout bits flips independently with
probability 1%, decoding reduces the
[probability of a wrong correction](../guide/t-gate-teleportation.md#comparing-failure-rates-under-independent-readout-noise)
**from 6.59% to 0.20%**.

## Reusable CPU calibration and broader sharing

If you sample the same circuit repeatedly, you can now pay the cost of
calibration just once. Use `execution="tune"` in place of `batch_size="tune"`
on the first call, then pass the chosen settings to later calls. Calibration
now compares noise preparation and grouping alongside batching and sharing.

```python
import clifft

program = clifft.compile("H 0\nT 0\nH 0\nM 0")
tuned = clifft.sample(
    program, shots=10_000, seed=42, execution="tune", tuning_budget_seconds=0.05
)
reused = clifft.sample(program, shots=10_000, seed=43, execution=tuned.execution)
assert reused.execution == tuned.execution
```

More shots can now share the work of evolving the active state. When a qubit
becomes active, Clifft can track sign differences between shots in the Pauli
frame and keep those shots together. This lets Clifft automatically use
[shared trajectory execution](../guide/cpu-execution.md#shared-trajectory-execution)
on wider circuits even with runtime Clifford frames disabled. See
[Budgeted calibration](../guide/cpu-execution.md#budgeted-calibration) and the
[release notes](https://github.com/unitaryfoundation/clifft/blob/main/CHANGELOG.md)
for the three v0.15.0 breaking changes (`execution="tune"`, `compile()` pass
restrictions, and near-$T$ angle canonicalization).

## Release benchmark results

<!-- TODO: add reviewed v0.15.0rc1 benchmark summary, figures, and Performance guide link once RC1 benchmarks finish -->

*Pending reviewed `v0.15.0rc1` benchmark results.*

## Looking ahead to v0.16.0

The best plan can depend on whether you need full measurement records,
syndromes, or just a survivor count. In v0.16.0 we plan to make frame
selection automatic by default so Clifft can weigh the cost of per-shot
frame updates against the savings for the outputs you request.
