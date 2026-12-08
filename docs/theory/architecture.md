# Software Architecture

Read the [Theoretical Overview](overview.md) first for Clifft's state
factorization and stabilizer-coordinate model; this page describes how the
compiler and execution backends prepare and run that model.

Clifft separates circuit analysis from repeated shot execution. On the default
static path, compilation performs all tableau, coordinate, and sign-dependency
work once, and each shot executes a fixed sequence of prepared actions on
preallocated state. When compiled with a
[runtime Clifford frame](runtime-clifford-frame.md), the planner isolates a
bounded subset of $r$ coordinates whose per-shot Clifford tableau updates run
alongside the static plan.

![Clifft compilation and execution pipeline from circuit input through Heisenberg IR, SamplingPlan, and immutable ExecutablePlan (compiled once per circuit) to reusable Executor state and sampled results.](../assets/theory/compiler-pipeline-light.svg#only-light)
![Clifft compilation and execution pipeline from circuit input through Heisenberg IR, SamplingPlan, and immutable ExecutablePlan (compiled once per circuit) to reusable Executor state and sampled results.](../assets/theory/compiler-pipeline-dark.svg#only-dark)

Each stage owns a distinct representation boundary:

| Stage | Decides or owns | Deliberately excludes |
|---|---|---|
| HIR | Circuit operations expressed in the Heisenberg frame | Active-coordinate and kernel choices |
| `SamplingPlan` | Symbols, affine sign parities, active-coordinate and bounded runtime-frame actions, width transitions, and outputs | CPU instruction-set selection, descriptor layout, and target-specific fusion |
| `ExecutablePlan` | Immutable descriptors, dependency tables, fused actions, and kernels prepared for one execution target | Per-shot state and runtime topology analysis |
| `Program` | Original CPU executable (static or runtime-frame) and optional reconstructed sampling plans with and without measurement records | Per-shot state and runtime compilation |
| `Executor` | Mutable coefficients, optional bounded frame tableau, symbols, expression registers, records, outputs, scratch space, and RNG state | Full-circuit tableau evolution, static coordinate planning, and dependency discovery |

The original Clifft preprint documents the earlier localized-Pauli virtual
machine; see [Symbolic Sampling in Clifft](../updates/symbolic-sampling.md) for
how the implementation moved to the pipeline above.

## Compilation Stages

### Clifford Trace and HIR Optimization

The front end uses Clifft's native tableau implementation to absorb Clifford
gates and express the remaining rotations, measurements, noise, feedback, and
outputs in the Heisenberg frame. HIR passes then simplify this representation
using Pauli algebra and dataflow without fixing a runtime memory layout.

The phase-polynomial and rotation-simplification passes recover stabilizer
constraints through measurement and feedback, using fixed-sign constraints to
justify static rewrites shared by all shots. See
[Optimization for Simulation](stabilizer-optimization.md) for the rewrite model
and [Optimization Passes](../reference/passes.md) for configuration and limits.

### Semantic Planning

The planner selects active stabilizer coordinates, resolves basis changes, maps
Pauli operations into those coordinates, and derives the affine Boolean
expressions needed for branch-dependent signs. The resulting `SamplingPlan` is a
target-independent description of the work shared across shots.

Keeping this boundary semantic lets the CPU executors, WebAssembly, and the
experimental [HIP](../development/hip-backend.md) and
[CUDA](../development/cuda-backend.md) backends share coordinate choices and
output definitions without coupling their action layouts, kernel selectors, or
fusion policies.

### Executable Preparation

The CPU executable-plan builder lowers a validated `SamplingPlan` into an
immutable `ExecutablePlan` and discards temporary builder state. Preparation
transposes affine dependencies for incremental evaluation, fuses supported
adjacent rotations, converts semantic actions into compact descriptors, and
selects the scalar, AVX2, AVX-512, or NEON backend once for the plan rather than
per action.

!!! important "Planning boundary"
    Static compiled executors and their kernels do not evolve tableaus,
    localize Paulis, analyze commutation, choose coordinates, or discover
    symbolic dependencies; those decisions belong to compilation and executable
    preparation. Runtime tableau evolution is limited to two opt-in modes: a
    compiler-bounded [runtime Clifford frame](runtime-clifford-frame.md) on $r$
    selected coordinates (with per-action work independent of total qubit count
    $n$), and `clifft.noncomp`
    [`execution="online"`](#online-noncomputational-execution) for leakage and
    loss models whose gate topology changes per shot.

## Execution and Memory

### Per-Shot Storage

An `Executor` pairs an `ExecutablePlan` with the mutable state of one shot or
batch, resetting and reusing its buffers across shots while collecting records,
detectors, observables, expectation values, or survivor counts.

For a static plan, the executor allocates its $2^k$ complex coefficient buffer
for the plan's peak active width before entering hot dispatch. For a
runtime-frame plan, `peak_active_width` is an upper bound across shots, so the
scalar executor starts at the plan's initial active-width capacity and grows
coefficient storage only at explicit activation boundaries if a shot promotes
beyond that capacity. Record storage, symbol values, expression accumulators,
optional $2r$-row frame-tableau storage, and scratch buffers are likewise
preallocated. Ordinary dispatch and kernels remain allocation-free and
exception-free; inputs are validated during construction and planning, while
assertions guard hot-path preconditions.

Noncomputational trajectories use a separate path where a transition instrument
may stop at an explicit boundary, compile a trajectory-specific continuation,
grow reusable storage if needed, and resume with live amplitudes, records,
symbols, and RNG state intact; see [Noncomputational States](noncomputational.md)
and [Compiling and execution](../guide/leakage-and-loss.md#compiling-and-execution).

### Shared-Trajectory Execution

In shared-trajectory execution, each shot keeps packed classical values while
shots on identical quantum branches share one coefficient vector in copy-on-write
fashion: equivalent shots evolve together until a diverging rotation sign or
measurement splits the group and copies its state. Optional upfront grouping
separates shots early by their effects on future rotation signs. Dormant
measurements and sparse symmetric readout use packed random draws, while active
measurements and general readout keep per-shot RNG streams.

On runtime-frame plans, shared groups also share their unsigned frame tableau.
Because Clifford conjugation updates depend on row Pauli bodies rather than row
signs, each shot stores one packed sign bit per row and groups split tableaus
only where a conditional quarter turn or measurement diverges.

For a frame prefix of X products, the entry state and the non-Clifford
rotations supply the coefficient directions. Measuring an X product fixes its
value. Releasing its pivot replaces that coordinate by the other factors of the
product in the remaining directions. Their combined support bounds the width
needed by every shot. After an operation on a different axis, each subsequent
frame rotation can add one active coordinate.

Automatic shared execution budgets for a group per lane at this bound. Forced
sharing can also pack narrow groups into one bounded coefficient slab, with
space reserved separately for their tableaus. At a storage boundary the worker
checks the number of slots and the wider layout before resuming dispatch.

### Postselection Entrance Checks

During preparation, Clifft extracts noise-only **entrance checks** by
eliminating unknown measurement variables from postselected detector equations
(for example, `m XOR n0 = 0` and `m XOR n1 = 0` imply `n0 XOR n1 = 0`). Shots
failing an entrance check are rejected before quantum evolution, while the full
detector checks still run as soon as their last contributing record is written
so rejected shots skip later gates.

On first use, `Program` caches the prepared output plan, noise metadata,
entrance checks, and grouping key so concurrent calls share them immutably while
worker threads own all mutable execution buffers.

## Online Noncomputational Execution

Most execution modes resolve the static Clifford frame ahead of time, and
compiled [runtime Clifford frames](runtime-clifford-frame.md) restrict per-shot
tableau updates to a compiler-bounded $r$-coordinate subspace inside a fixed
circuit topology. When leakage or loss alters downstream gate topology—for
example, skipping a two-qubit gate when one target is lost—recompiling
trajectory continuations can dominate runtime at high loss rates. Selecting
`execution="online"` instead evolves a full $n$-qubit Clifford frame during
sampling to handle gate skips in place; see
[Online execution](../guide/leakage-and-loss.md#online-execution).

## Execution Targets

Architecture-specific SIMD kernels live in isolated translation units compiled
with their required instruction-set flags, while portable code retains the
scalar reference path without SIMD types. Supported x86 builds select scalar,
AVX2, or AVX-512 execution at runtime; Apple arm64 builds use NEON kernels; and
Linux arm64, Windows, WebAssembly, and the online noncomputational backend use
the scalar kernels. WebAssembly shares the same HIR, `SamplingPlan`, and
`ExecutablePlan` boundaries for browser inspection and sampling.

## Program and Plan Selection

`clifft.compile()` returns a reusable `Program` owning the compiled executables
for a circuit:

- **Original plan (`program.original_plan`):** Holds the static executable, or
  the runtime-frame executable when `runtime_frame=True` or
  `runtime_frame="auto"` selects one. Exact state and probability queries,
  replay, and fixed-fault sampling always run on this plan because they require
  full state or fault semantics.
- **Reconstructed sampling plans:** With `reconstruction="auto"` (default) or
  `reconstruction=True`, `Program` can also own separate closed-output plans for
  sampling with and without measurement records, selected via `keep_records` in
  `sample()` and survivor sampling; see
  [Global reconstruction for sampling](../guide/compilation.md#global-reconstruction-for-sampling).

`Program.peak_active_width`, `num_actions`, and inspection report the
full-output sampling plan (an upper bound when that plan uses a runtime Clifford
frame). `program.sampling_plan(keep_records=...)` returns a read-only `PlanView`
exposing metrics, inspection, `uses_runtime_frame`, and reconstruction
diagnostics for the selected output mode, while
`program.runtime_frame_fallback_reason` explains why a requested frame plan was
not used. `clifft.get_statevector(program)` uses retained final-coordinate
metadata—unread during ordinary sampling—to expand eligible pure-state programs
into a normalized $2^n$ statevector up to global phase. See
[Compiling Circuits](../guide/compilation.md) and
[Sampling and Results](../guide/simulation.md).

## Repository Layout

| Directory | Role |
|---|---|
| `src/clifft/circuit/` | Circuit AST, parser, and target encoding |
| `src/clifft/frontend/` | Clifford tracing and Heisenberg IR construction |
| `src/clifft/optimizer/` | HIR optimization passes |
| `src/clifft/api/` | `Program` ownership, plan selection, and exact queries |
| `src/clifft/sampling/` | Semantic planning, executable preparation, shot execution, and kernels |
| `src/clifft/noncomp/` | Leakage and loss fixed, trajectory, and online execution |
| `src/python/` | Python API bindings via nanobind |
| `src/wasm/` | Browser bindings for compilation, inspection, and sampling |
