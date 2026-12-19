# Optimization for Simulation

Clifft compiles a circuit once so that repeated sampling does less work. Its
default optimization passes rewrite the simulator's internal representation
while preserving joint measurement-record distributions. Extra compilation
effort can therefore pay off over many shots.

## Cost Model

Clifft stores non-Clifford interference in a dense array of $2^k$ amplitudes,
where **active width** $k$ counts active stabilizer coordinates, not physical
qubits. Clifford structure stays outside this array; measurements can shrink it.
See the [state factorization](overview.md#stabilizer-coordinates-and-active-width) for
the underlying representation.

Peak width sets the exponential coefficient-storage cost, $O(2^{k_{\max}})$.
Sampling work also depends on how many operations process a large active array.
A useful structural estimate is

$$
W = \sum_{a \in \mathcal{A}_{\mathrm{dense}}} 2^{k(a)},
$$

where $\mathcal{A}_{\mathrm{dense}}$ contains operations that process the dense
state, and $k(a)$ is the width of the array they process. This is a cost proxy;
actual runtime also depends on kernels, memory traffic, and classical work.

Clifft reduces this cost by finding equivalent circuits that require less
simulation work. For example, consider this three-qubit circuit, starting from
$|000\rangle$. In Clifft's Stim-like syntax, rotation angles are in half-turns:

```text
R_XX(0.125) 0 1
R_XX(0.25) 1 2
R_XX(0.125) 0 1
MPP Z1*Z2 Z2
```

[Open this circuit in the explorer]({{ playground_url }}?code=EofQGmAUAMB0CMAmArASgATXfAUKCMsKG86ie4UcSam2OAsgApPoBa8AVG4u%2BUA).
To reproduce the stages below, use **Passes** to disable all passes, enable
only `PeepholeFusionPass`, then also enable `StatevectorSqueezePass`.

![Active-width curves for a three-qubit circuit. Fusion removes an operation at width two, reducing estimated work from 16 to 12. Squeezing reduces peak width from two to one and estimated work to 8.](../assets/theory/optimization-profile-light.svg#only-light)
![Active-width curves for a three-qubit circuit. Fusion removes an operation at width two, reducing estimated work from 16 to 12. Squeezing reduces peak width from two to one and estimated work to 8.](../assets/theory/optimization-profile-dark.svg#only-dark)

All three rotations use only $X$ axes, so they commute. The first and third
therefore fuse into one `R_XX(0.25) 0 1`, removing work without changing peak
width. The $Z_1Z_2$ measurement also commutes with the $X_1X_2$ rotation:
the anticommutation signs on qubits 1 and 2 cancel. Moving this measurement
before that rotation then reduces the peak.

The curves use operation order within each rewritten circuit; they are not
timing measurements. Here rotations process the width after the operation,
and active measurements process the width before collapse.

## What the Passes Do

In practice, Clifft works like a compiler: a sequence of passes rewrites the
circuit to reduce simulation cost, with each pass targeting different
opportunities.

| Pass family | How it reduces simulation cost |
|---|---|
| Peephole fusion | Combine or cancel compatible rotations and remove phases consumed by measurements. |
| Phase-polynomial and rotation simplification | Use algebra and known state constraints to remove non-Clifford work. |
| Statevector squeezing | Move measurements earlier and expanding rotations later where dependencies allow, shortening active lifetimes. |
| Active-width scheduling | Search legal operation orders, preferring lower peak width, then lower estimated dense work. |

These HIR rewrites run after Clifford tracing and before active-coordinate
planning. They complement the planner's coordinate choices and the executable
builder's kernel fusion; see [Software Architecture](architecture.md).
The [pass reference](../reference/passes.md) lists defaults, configuration,
search budgets, and restrictions for continuation-based sampling. Larger
search budgets trade compilation time for opportunities to reduce sampling
cost, without guaranteeing an optimal result.

## Closed-Output Global Reconstruction

Local HIR passes preserve the sequential structure of the traced circuit. When
only the classical output distribution is needed, `clifft.compile()` (with its
default `reconstruction="auto"`, or explicit `reconstruction=True`) can
reformulate the entire sampling problem to reduce the number of active
coordinates that must stay entangled at once.

The reconstruction compiler splits a circuit at its last non-Clifford operation.
In the prefix, it defers measurements onto fresh record ancillas and moves
discarded reset states onto environment wires, while eliding Pauli faults on
qubits discarded before any measurement. Clifford-angle rotations are absorbed
directly into the dilated Clifford frame, and each remaining non-Clifford
Pauli-product rotation (including Euler-decomposed single-qubit gates) is
replaced with a Clifford ancilla gadget whose postselected $|0\rangle$
projection has state-independent norm $1/\sqrt{2}$ for every real angle.
Dressing those rotation axes with causal input stabilizers lets the gadget
projections fold back into the initial stabilizer state over only the wires
coupled to gadget constraints. Any trailing pure-Clifford escape or memory
suffix is then evolved in a stabilizer frame without allocating dilation wires:
anticommuting syndrome checks draw classical fair coins, stabilized checks
evaluate deterministically, and logical readouts collapse directly onto the
folded prefix coordinates. A linear $X$-support basis then eliminates
coordinates fixed in $|0\rangle$.

Starting from the requested measurements, the scheduler works backwards.
It keeps a rotation if its Pauli axis anticommutes with a retained measurement
or a later retained rotation. Each discarded rotation commutes past every
later retained operation and leaves the joint outcome probabilities unchanged,
even when noise changes its sign.

With `runtime_frame=True` or `"auto"`, the compiler can check a commuting
$T$ layer for
[joint final measurements](runtime-clifford-frame.md#joint-final-measurements)
before scheduling splits the layer. Changing a rotation's sign changes its
coefficient by an even number of $T$ gates, so the non-Clifford part has
the same binary signature for every fault pattern. If the remaining core
has at most one independent axis and the reduction removes at least one
axis, the planner tries the layer intact. Measurements that commute with
the entire layer can run first. The executable must still certify joint
readout and fit the width budget. Otherwise the static scheduler finds
commuting hidden measurements and orders the operations to reduce peak
active width.

This formulation and scheduling approach were informed by
[Tsim's reconstruction work](https://github.com/QuEraComputing/tsim/pull/203).

Throughout dilation and folding, Pauli and symmetric readout noise are tracked
through affine parity masks over categorical noise variables. Before lowering
to HIR, independent noise channels whose parity images have identical support
are convolved into single channels, reducing the number of classical noise
symbols while preserving the exact joint distribution over all retained
outputs. Each nonidentity outcome contributes one symbol to every fault
parity it flips. For example, if one error flips both a postselected
detector and a logical observable, sampling them independently would change
the logical error rate among accepted shots. The planner reads these parities
as classical records, so the quantum register only needs the reconstructed
qubits.

Because a detector may read a measurement record before a subsequent
`READOUT_NOISE` instruction flips that record, detector and observable parity
rows are tracked alongside measurement records rather than recomputed from final
records alone. Lowering copies the reference parities and postselection mask
from the original pipeline and emits standard HIR operations for the existing
planner and executor.

Compilation keeps up to two reconstructed plans, one retaining all
measurement records, detectors, and observables, and one retaining only
detectors and observables. Calls retaining measurements select the first;
syndrome and count-only calls select the second. Output preparation removes
unrequested rows and evaluations from the selected candidate.

A schedule that ties the original peak width can still become narrower
during HIR optimization. With `reconstruction="auto"`, even a tie after
optimization can be worthwhile if the reconstructed plan takes less work
to sample. For a runtime Clifford frame, the peak width is only an upper
bound, so a narrower static plan may still need more memory on most shots.
See [Global reconstruction for sampling](../guide/compilation.md#global-reconstruction-for-sampling)
for how to choose and inspect plans.

If the original plan is too wide, Clifft optimizes each candidate within
its resource bounds and keeps each one that fits. With
`normalize_syndromes=True`, it also tries a narrower detector plan when a
noiseless reference shot would need a large dense state.

Dilation and scheduling precede the width check, so unsuccessful attempts
can still be expensive. Resource bounds cap circuit size, prefix dilation
qubits, noise channels, scheduling work, and lowered frame memory.
Unsupported features such as `EXP_VAL` probes or asymmetric readout noise
leave sampling on the original plan when available.

`clifft.compile()` rejects passes that change the sampling distribution
because reconstructed candidates start from the source circuit. To apply
such passes, use [staged compilation](../guide/compilation.md#optimize-the-hir).

## Stabilizer-Based Simplification

Starting from the all-zero input state, Clifft tracks stabilizers that
constrain the reachable states. These constraints let `PhasePolynomialPass`
and `RotationSimplificationPass` replace rotations with simpler operations
that have the same action on those states. Measurement and feedback can
restore constraints lost to earlier non-Clifford gates. With postselection,
the compiler can also use constraints that hold on surviving shots.

### Recovering Fixed Constraints

`SymbolicStabilizers` tracks Pauli operators whose eigenvalues are known either
as fixed signs or as expressions in measurement outcomes. Each sign is
`(-1)^s`, where `s` is a constant XOR a set of Boolean symbols. The symbols
represent physical measurement outcomes and readout-error flips; the analysis
assumes no probability distribution or independence for them.

For example, measuring `Z` with outcome `m` establishes eigenvalue `(-1)^m`.
Applying `X` when `m = 1` flips that sign again, leaving `m XOR m = 0` and a
fixed `+Z` constraint. If feedback instead uses a corrupted record `m XOR e`,
the remaining sign is `e`, so the same fixed constraint cannot be inferred.

Products of stabilizers can also have fixed signs when their generators do
not. If `Z0` and `Z1` both have eigenvalue `(-1)^m`, their product `Z0*Z1`
has eigenvalue `+1`. The analysis finds such combinations by eliminating the
Boolean symbols while preserving Pauli multiplication phases. It exposes the
result through `KnownStabilizers`, which stores only fixed-sign constraints.

### Simplifying Rotations

Fixed constraints can identify rotation axes with the same action on the
reachable states. The rotation-simplification pass uses these relations to
merge or cancel rotations, including rotations with arbitrary angles.

The phase-polynomial pass collects commuting T rotations and expresses their
combined phase using Boolean eigenvalue coordinates for independent Pauli axes.
Cancellations in the phase polynomial modulo eight can reveal a smaller
non-Clifford core. The pass then synthesizes T rotations for
that core and retains the exact Clifford correction. Subsequent squeezing can
reduce active execution width further, using the final measurements as well
as the preparation.

Collecting a larger complete region can expose cancellations that smaller
regions miss. The pass keeps each XOR parity as one term, even when a rotation
acts on many axes. The wide search can also try coordinates derived from the
final Clifford tableau, since coordinate choice affects synthesis. It retains
a candidate only when the rewrite meets the T-count and active-width cost
guards. The number of variables needed to analyze a region can therefore be
larger than either its synthesized core or its final execution width.

Merlin's [phase-polynomial treatment of measured QEC circuits](https://arxiv.org/abs/2610.06811)
motivated the investigation of recovered constraints and complete phase regions.
Clifft uses its own static constraint analysis and
[TOHPE synthesis](../acknowledgments.md#tohpe). See the
[Merlin acknowledgment](../acknowledgments.md#merlin) for the design influence
and reused validation circuits.

A pair of opposite rotations still cancels if a fault flips both signs.
If it flips only one, the cancellation holds on some shots and fails on
others. [Runtime Clifford Frames](runtime-clifford-frame.md) shows how
Clifft splits commuting $T$ rotations into a fixed-sign core and per-shot
Clifford corrections.

### Conservative Analysis and Bounded Search

For Pauli noise, the forward analysis retains constraints that commute
with every possible fault. A product of stabilizers can survive a shared
fault even when its individual factors change sign. Instruments clear
the known stabilizers.

Detector postselection can fix the outcome of a measurement on surviving
shots. For example, if acceptance requires $m_0 = 0$ and
$m_0 \oplus m_1 = 1$, then $m_1 = 1$ on every survivor. `SymbolicStabilizers`
infers these values by solving detector parities with one unknown record
at a time. It excludes detectors whose records have readout noise, since
the recorded bit may then differ from the physical measurement outcome.

Both passes can use the resulting stabilizer after the measurement.
`PhasePolynomialPass` also looks ahead a bounded distance for measurements
whose projectors commute back to the start of a region. When intervening
operations and expectation-value probes allow it, the pass can use the
accepted eigenspace to simplify rotations before the measurement.

The analysis bounds symbolic expressions, retained records, and elimination
work. Reaching a limit can lose a constraint and miss an optimization;
later measurements can still recover useful constraints. The exact constraints
required to justify a selected rewrite are retained separately from these
inference limits. Wide-search exhaustion preserves a completed valid candidate
or falls back to ordinary smaller regions.

Unresolved symbolic signs do not produce per-history specialization. Analysis
symbols stay inside the compiler, and runtime sampling uses its own planned
coordinates and symbols. For defaults, opt-in controls, and numerical limits,
see [Optimization Passes](../reference/passes.md).
