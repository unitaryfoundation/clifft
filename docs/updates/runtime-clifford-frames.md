# Runtime Clifford Frames and Feed-Forward (v0.15.0)

**Release date:** December 15, 2026

Clifft 0.15.0 introduces an opt-in **runtime Clifford frame**
(`runtime_frame="auto"` or `True` in `clifft.compile()`), extends classical
feed-forward beyond Pauli corrections to every non-identity unitary gate Clifft
supports, and adds in-circuit decoding of measurement outcomes.

The runtime Clifford frame connects the release's two headline features through
one identity: flipping the sign of a $T$ rotation differs from the unflipped
branch by a Clifford gate ($T^\dagger = S^\dagger T$). Whether that sign change
comes from a Pauli fault breaking $T$-gate cancellation or from a teleportation
measurement requesting a conditional $S$ correction, Clifft can track it on a
compact per-shot Clifford frame instead of widening the dense active state.

This release also adds reusable CPU execution calibration (`execution="tune"`
and `execution=result.execution`) and broader trajectory sharing on ordinary
plans.

## Smaller active states on noisy T regions

In Clifft's default compiled mode, all Clifford structure is folded offline so
each shot evolves only a $2^k$-amplitude active state. Noise or random
measurement outcomes can disrupt that model: two commuting $T$ rotations that
cancel in a noiseless circuit may cancel on only some shots once a fault flips
one sign, forcing the static planner to keep an extra active qubit. Across a
layer of a noisy magic-state factory, those extra qubits can make dense
simulation intractable.

Because $T^\dagger = S^\dagger T$, the compiler can reduce commuting $T$
regions (up to 2,048 independent axes) with fixed signs and defer the
shot-dependent Clifford corrections to a runtime Clifford frame. Measurements
and resets retire or release fixed frame coordinates so repeated factory rounds
do not accumulate width.

On the noisy Bell pair below, `T 0` and `T_DAG 1` cancel on $|00\rangle$ and
$|11\rangle$, but an `X_ERROR` on qubit 0 flips the relative phase into a
Clifford correction:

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

The ordinary plan reserves one active qubit for the faulty shots, whereas the
runtime frame absorbs the Clifford phase and drops peak active width from 1 to
0. We pass `runtime_frame=True` here because `"auto"` keeps the ordinary plan
on a tiny circuit where per-shot frame updates cost more than a 1-qubit active
state.

Runtime-frame plans run on both the scalar and shared CPU executors and support
fixed-fault sampling, exact record probabilities, and `EXP_VAL` probes. Inspect
`program.original_plan.uses_runtime_frame` and
`program.runtime_frame_fallback_reason` to see what the compiler chose. See
[Runtime Clifford frame for noisy T regions](../guide/compilation.md#runtime-clifford-frame-for-noisy-t-regions)
and the [Runtime Clifford Frames theory guide](../theory/runtime-clifford-frame.md)
for details and limits.

## Conditioned gates and in-circuit decoding

Clifft already supported Pauli feed-forward via `CX` and `CZ`. Version 0.15.0
adds `CY` and inverted controls (`!rec[-1]`), extends `C`-prefixed
[conditioned gates](../reference/gates.md#conditioned-gates) (with syntax
inspired by [Magna](../acknowledgments.md#magna)) to every supported
non-identity unitary gate, and adds
[computed record bits](../reference/gates.md#computed-record-bits) (`MPARITY`,
`CONTROL_TABLE`, `MCONTROL`) for corrections that depend on multiple
measurements.

Pauli feedback and computed record bits work with the default
`runtime_frame=False`. Non-Pauli corrections such as `CS` or `CR_Z` require
`runtime_frame="auto"` or `True` in `clifft.compile()`, both of which enable
frame planning at any width for these gates:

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

In this two-qubit $T$-gate teleportation circuit, measuring qubit 0 leaves
qubit 1 with $T$ or $T^\dagger$, and `CS rec[-1] 1` restores $T$ on the
$m = 1$ branch since $S T^\dagger = T$. Conditioned Clifford gates update the
frame without promoting dense coordinates; conditioned non-Clifford gates
promote a coordinate only on shots where the condition fires.

The compiler also commutes rotations across conditioned gates and reschedules
independent teleportations to reuse active qubits—simulating **60 layered
noiseless $T$ teleportations at peak active width 1**. For logical circuits
with noisy measurements, follow the new
[T Gate Teleportation tutorial](../guide/t-gate-teleportation.md): lifting
teleportation to the `[[7, 1, 3]]` Steane code and replacing raw parity
(`MPARITY`) with an in-circuit syndrome lookup decoder (`CONTROL_TABLE` /
`MCONTROL`) drops the
[wrong-correction probability](../guide/t-gate-teleportation.md#comparing-failure-rates-under-independent-readout-noise)
at 1% independent readout noise from **6.59% to 0.20%**.

## Reusable CPU calibration and broader sharing

For repeated CPU sampling runs on the same circuit, v0.15.0 replaces
`batch_size="tune"` with `execution="tune"`. Calibration now compares noise
preparation and grouping alongside batching and sharing, and returns a reusable
`result.execution` configuration so you pay the calibration cost once:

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
enabling automatic
[shared trajectory execution](../guide/cpu-execution.md#shared-trajectory-execution)
on wider circuits even with `runtime_frame=False`. See
[Budgeted calibration](../guide/cpu-execution.md#budgeted-calibration) and the
[release notes](https://github.com/unitaryfoundation/clifft/blob/main/CHANGELOG.md)
for the three v0.15.0 breaking changes (`execution="tune"`, `compile()` pass
restrictions, and near-$T$ angle canonicalization).

## Release benchmark results

![Clifft v0.15 throughput ratios over v0.14 across packed samples, survivor records, and survivor counts on one and eight cores side by side: major speedups on BT27 (31.3x / 19.5x), BT81 (3.06x / 2.57x), fold-transversal (+20% to +43%), and cultivation d=3 (+14% to +23%), with most other pairs within 2% and a regression on Draper adder (-18.6% / -8.4%)](../assets/updates/v015-vs-v014-light.png#only-light)
![Clifft v0.15 throughput ratios over v0.14 across packed samples, survivor records, and survivor counts on one and eight cores side by side: major speedups on BT27 (31.3x / 19.5x), BT81 (3.06x / 2.57x), fold-transversal (+20% to +43%), and cultivation d=3 (+14% to +23%), with most other pairs within 2% and a regression on Draper adder (-18.6% / -8.4%)](../assets/updates/v015-vs-v014-dark.png#only-dark)

On the AWS `m7a.4xlarge` CPU release suite using Clifft's default settings
(`runtime_frame=False`, `execution="auto"`), v0.15.0 stays within ±2% of v0.14
on 41 of 76 matched circuit, output-mode, and core pairs while delivering
notable ordinary-plan sharing gains:

- **Code-switching (`BT27`, `BT81`):** **31.3x** (1 core) and **19.5x** (8
  cores) on `BT27`, and **3.06x** / **2.57x** on `BT81` packed samples.
- **Fold-transversal and `d=3` cultivation:** **20%–43%** faster on
  `Fold-transversal d=3`, **24%–29%** faster on postselected `Fold-transversal
  d=5`, and **14%–23%** faster on `Cultivation d=3`.
- **Known regression (`Draper adder m16`):** packed-record throughput dropped
  **18.6%** on one core and **8.4%** on eight cores due to code-placement
  sensitivity in the packed row writer loop.
- **Peer comparisons across three output modes:** Clifft leads Tsim 1.1.0 on
  **16/16** eight-core packed-sample circuits (**13/16** on one core), **9/10**
  survivor-record circuits, and **10/10** survivor-count circuits, and leads
  SymFT 2026.10.8 on **7/7** survivor-count circuits. xtim 4.4.0 expanded its
  supported circuits and leads on the cultivation-injection, pure surface-code,
  and `Fold-transversal d=5` workloads it supports.

Explore the updated interactive throughput chart (now including **Survivor
records** alongside **Packed samples** and **Survivor counts**) in the
[Performance guide](../guide/performance.md).

## Looking ahead to v0.16.0

In v0.15.0, `runtime_frame=False` remains the default. Over recent releases,
Clifft has accumulated several strong planning and execution mechanisms—local
optimization and scheduling, global sampling reconstruction, runtime Clifford
frames, and shared CPU execution—that currently live in related but partially
separate flows. Those flows interact: a local rewrite that narrows an ordinary
plan can split a commuting $T$ region that a runtime frame needs, and the best
plan can depend on whether you request full measurement records, syndromes, or
survivor counts.

In v0.16.0, we plan to consolidate these optimization, planning, and execution
flows behind automatic plan selection—making `runtime_frame="auto"` part of the
default `clifft.compile()` path so Clifft chooses the right strategy for your
requested outputs automatically, without manual tuning.
