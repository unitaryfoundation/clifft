# Software Architecture

Clifft's compiled modes separate circuit analysis from repeated execution. On
the default static path, compilation does all tableau, coordinate, and
dependency work once, and sampling executes a fixed symbolic-coordinate program
using preallocated state. When compiled with a
[runtime Clifford frame](runtime-clifford-frame.md), the planner isolates a
bounded subset of $r$ coordinates whose per-shot Clifford tableau updates run
alongside the static plan.

The main pipeline is:

```text
Circuit -> HIR -> optimized HIR -> SamplingPlan -> ExecutablePlan -> Executor -> results
```

These boundaries have different responsibilities:

| Stage | Decides or owns | Deliberately excludes |
|---|---|---|
| HIR | Circuit operations expressed in the Heisenberg frame | Active-coordinate and kernel choices |
| `SamplingPlan` | Symbols, affine dependencies, active-coordinate and bounded runtime-frame actions, width transitions, and outputs | CPU instruction-set selection, descriptor layout, and target-specific fusion |
| `ExecutablePlan` | Immutable descriptors, dependency tables, fused actions, and kernels prepared for one execution target | Per-shot state and runtime topology analysis |
| `Program` | Original CPU executable (static or runtime-frame) and optional reconstructed sampling plans with and without measurement records | Per-shot state and runtime compilation |
| `Executor` | Mutable coefficients, optional bounded frame tableau, symbols, expression registers, records, outputs, scratch space, and RNG state | Full-circuit tableau evolution, static coordinate planning, and dependency discovery |

The [Theoretical Overview](overview.md) explains the state factorization and
symbolic-coordinate method. This page focuses on how the implementation
prepares and executes that model.

The original Clifft preprint documents the earlier localized-Pauli SVM. See
[Symbolic Sampling in Clifft](../updates/symbolic-sampling.md) for how the
implementation moved from that design to the pipeline described here.

## Repository Layout

| Directory | Role |
|---|---|
| `src/clifft/circuit/` | Circuit AST, parser, and target encoding |
| `src/clifft/frontend/` | Clifford tracing and Heisenberg IR construction |
| `src/clifft/optimizer/` | HIR optimization passes |
| `src/clifft/api/` | Program ownership, sampling-plan selection, and exact queries |
| `src/clifft/sampling/` | Semantic planning, executable preparation, shot execution, and kernels |
| `src/clifft/noncomp/` | Leakage/loss fixed, trajectory, and online execution |
| `src/python/` | Python API via nanobind |
| `src/wasm/` | Browser bindings for compilation, inspection, and sampling |

## Compilation Stages

### Clifford Trace and HIR Optimization

The front end uses Clifft's native tableau implementation to absorb Clifford
gates and express the remaining rotations, measurements, noise, feedback, and
outputs in the Heisenberg frame. HIR passes then simplify this representation
using Pauli algebra and dataflow. Neither stage fixes a sampling data layout.

The phase-polynomial and rotation-simplification passes recover stabilizer
constraints through measurement and feedback, then use only fixed-sign
constraints to justify static rewrites shared by all shots. This analysis stays
local to compilation; it adds no conditional execution or runtime analysis.
See [Optimization for Simulation](stabilizer-optimization.md) for the principles
and [Optimization Passes](../reference/passes.md) for configuration and limits.

### Semantic Planning

The planner chooses active stabilizer coordinates, resolves basis changes,
maps Pauli operations into those coordinates, and derives the affine Boolean
expressions needed for branch-dependent signs. The resulting `SamplingPlan`
is a target-independent description of the work common to every shot.

Keeping this boundary semantic matters. The CPU executor and the experimental
HIP and CUDA backends share the same coordinate choices and output definitions
without sharing action layouts, kernel selectors, or fusion policy.

### Executable Preparation

The current executable-plan builder lowers a validated `SamplingPlan` for the
host CPU. It transposes affine dependencies for incremental evaluation,
combines supported adjacent rotations, and converts semantic actions into
compact fixed descriptors. On supported x86 builds, it also selects the
scalar, AVX2, or AVX-512 executor backend once for the plan.

The action's kernel tag describes a prepared operation shape, such as a
diagonal or lane-paired rotation. It does not independently select an ISA.
This keeps target selection consistent across the whole executor.

`ExecutablePlan` is immutable after construction, and its builder is discarded
once the prepared descriptors are finalized.

The experimental HIP and CUDA backends start from the same `SamplingPlan`
boundary but prepare a backend-private GPU executable and device workspace.
Their packed actions and launch controls are not part of the stable CPU API;
see [HIP Backend](../development/hip-backend.md) and
[CUDA Backend](../development/cuda-backend.md).

!!! important "Planning boundary"
    Static compiled executors and their kernels do not evolve tableaus,
    localize Paulis, analyze commutation, choose coordinates, or discover
    symbolic dependencies; those decisions belong to compilation and executable
    preparation. Runtime Clifford frames are explicitly isolated to two modes:
    a compiler-bounded [runtime Clifford frame](runtime-clifford-frame.md)
    acting only on $r$ selected coordinates (with per-action work independent
    of the total qubit count $n$), and `clifft.noncomp`
    [`execution="online"`](#online-noncomputational-execution) for
    leakage/loss models whose gate topology changes per shot.

## Execution and Memory

An `Executor` combines an `ExecutablePlan` with the mutable state of one shot.
The sampling drivers reset and reuse it across shots, while collecting records,
detectors, observables, expectation values, or survivor statistics.

For a static plan, the executor allocates its coefficient array for the plan's
maximum active width. For a runtime-frame plan, `peak_active_width` is an upper
bound across shots, so the scalar executor starts at the plan's initial
active-width capacity and grows coefficient storage only at explicit activation
boundaries when a shot promotes beyond that capacity. Record storage, symbol
values, expression accumulators, optional frame-tableau storage, and scratch
buffers are prepared before ordinary dispatch. Ordinary actions and kernels are
allocation-free and exception-free; construction validates external and
compiler-produced inputs, while Debug assertions protect internal hot-path
invariants.

The coefficient array contains $2^k$ complex amplitudes for the current active
coordinates, not one amplitude per physical-qubit basis state. Clifford
structure outside that active space remains encoded by the prepared coordinate
description (and, on frame plans, by the bounded $2r$-row frame tableau).

In shared-trajectory execution, each shot keeps its own
packed classical values while shots on identical quantum branches share a
single coefficient state. This resembles copy-on-write:
equivalent shots evolve one coefficient vector together, and splitting a group
copies that vector so the resulting groups can evolve independently. Prepared
rotation signs and measurement outcomes determine group splitting. Optional
upfront grouping separates shots by their effects on future rotation signs,
which can split groups earlier.
Dormant measurements and sparse symmetric readout use packed random draws.
Active measurements and all other readout keep per-shot RNG streams.

On runtime-frame plans, shared-trajectory execution also shares frame tableaus
across shots in a group. Because Clifford conjugation updates depend only on
row Pauli bodies and not on row signs, each shot keeps one packed sign bit per
tableau row and groups split tableaus only where a conditional quarter turn or
measurement diverges. Shared workers reserve slot capacity up to the plan's
active-width bound while leaving untouched amplitudes uninitialized until a
group widens into them.

Plan preparation also extracts **entrance checks**: noise-only necessary
conditions evaluated before quantum evolution. Eliminating unknown measurement
variables from selected detector equations can expose these conditions; for
example, `m XOR n0 = 0` and `m XOR n1 = 0` imply `n0 XOR n1 = 0`.
Preparation preserves expected detector parities and record snapshots: a later
asymmetric readout update cannot change an earlier detector's value. Passing the
entrance checks does not guarantee acceptance: the original selected detector
checks still decide it. Each runs after its last contributing record write,
allowing rejected shots to skip later evolution. On first use, a `Program`
builds the requested-output plan, noise metadata, entrance checks, and any
grouping key, and shares them, immutable, across concurrent calls.
Native sampling selects execution from the program and call arguments before
requesting preparation. Workers hold all mutable state and are created on the
threads that run them. Completed survivor batches retain only their accepted
rows; collection joins batches in shot order after dispatch. The plan-only
WebAssembly sampler remains separate from native shared orchestration.

Before an action's possible splits can exceed a worker's allocated states,
dispatch suspends at an explicit storage-growth boundary. The worker grows its
state pool within its own byte budget, then resumes the prepared action
with sampled noise, branches, coefficients, and RNG position intact. The budget
check uses a conservative bound on possible splits, so it may raise before the
actual number of states needed is known.

Noncomputational trajectories use a separate execution path; compiled CPU
sampling does not support leakage or loss instrument continuations. In that path, an
instrument may stop at an explicit boundary, prepare a trajectory-specific
suffix, grow reusable storage if necessary, and resume without losing live
coefficients, records, symbols, or RNG position. See
[Noncomputational States](noncomputational.md) and the
[leakage and loss interface](../guide/leakage-and-loss.md#compiling-and-execution).

## Online Noncomputational Execution

Most Clifft execution modes resolve the static Clifford frame ahead of time,
and compiled [runtime Clifford frames](runtime-clifford-frame.md) restrict
per-shot tableau updates to a compiler-bounded $r$-coordinate subspace inside a
fixed circuit topology. In some noncomputational simulations, leakage or loss
changes downstream operations themselves: for example, a two-qubit gate is
skipped when one target is lost. Trajectory execution recompiles the remaining
circuit to account for these changes. When many sites can leak or be lost,
recompilation can dominate sampling time. Users can instead select
`execution="online"`, which updates a full $n$-qubit Clifford frame during
sampling and handles topology changes as they occur. See
[Online execution](../guide/leakage-and-loss.md#online-execution) for usage and
performance tradeoffs.

## Execution Targets

Architecture-specific kernels live in separate translation units compiled
with their required flags. Portable code contains no SIMD types and retains
the scalar reference path. Supported x86 builds can therefore select explicit
AVX2 or AVX-512 kernels without allowing those instructions to leak into
fallback execution on other CPUs. Apple arm64 builds use NEON kernels. Linux
arm64, Windows, and WebAssembly builds use the scalar backend.

The online noncomputational backend currently uses the portable scalar dense
kernels on all platforms.

WebAssembly follows the same HIR, `SamplingPlan`, and `ExecutablePlan`
boundaries. The playground can inspect the semantic and prepared plans, while
browser sampling consumes the prepared scalar executable.

## Python Bindings

`clifft.compile()` returns a `Program` owning the original `ExecutablePlan`
when it fits. When `runtime_frame=True` or `runtime_frame="auto"` selects a
runtime-frame plan, that plan replaces the original executable so sampling,
exact queries, replay, and fixed-fault sampling all run through it, and
reconstruction compares against its active-width bound.
`clifft.sample()`, survivor sampling, fixed-fault sampling, and exact queries
all consume that same `Program` type. One compiled program can be reused for
many calls and shot counts.

With `reconstruction="auto"` (the default) or `reconstruction=True`, a
`Program` can own separate plans for sampling with and without measurement
records. Ordinary and survivor sampling select the plan for `keep_records`. Output preparation then removes unneeded storage
and evaluations. See [Global reconstruction for sampling](../guide/compilation.md#global-reconstruction-for-sampling)
for plan selection and the dense-state limit.

Because the reconstructed plans preserve only the classical output distribution
and postselection acceptance probability, state and exact-probability queries,
replay, and fixed-fault sampling require the original plan, exposed through
`program.original_plan`. `Program.peak_active_width`, `num_actions`, and
inspection describe the full-output sampling plan (an upper bound when the
selected plan uses a runtime Clifford frame).
`program.sampling_plan(keep_records=...)` returns a read-only `PlanView` with
metrics, inspection, `uses_runtime_frame`, and reconstruction diagnostics for
the chosen output mode, while `program.runtime_frame_fallback_reason` reports
why a requested frame plan was not used.
Views retain the owning program and refer to its immutable executables. Circuit
counts and noise-site probabilities continue to describe the original program.
Experimental GPU and WebAssembly paths prepare a single executable.

`clifft.get_statevector(program)` expands an eligible pure-state program into
the full physical-qubit statevector for debugging and validation. The result is
normalized and defined only up to global phase. Its
final coordinate metadata is not read during ordinary sampling.

See [Compiling Circuits](../guide/compilation.md) and
[Simulation](../guide/simulation.md) for API examples.
