# CPU Execution and Tuning

CPU settings control how sampling uses SIMD lanes, threads, and memory without
changing the sampled distribution.

## Automatic selection (default)

First choose the function that returns the result you need. The four standard
samplers share the same CPU controls:

- `clifft.sample()` and its decoder helper `clifft.sample_detectors()`
- `clifft.sample_survivors()`
- `clifft.sample_k()`
- `clifft.sample_k_survivors()`

For most workloads, leave `batch_size="auto"` and the expert layout controls
unset. Clifft uses one CPU thread by default; set `threads` to use more
workers:

```python
import clifft

program = clifft.compile("H 0\nT 0\nM 0")
result = clifft.sample(program, shots=10_000, seed=42, threads=4)
```

Clifft chooses whether that budget is better spent across shots or within a
wide shot. `sample()` and `sample_survivors()` can also share coefficient
evolution between shots that follow the same quantum trajectory. This is useful
for sufficiently large postselected workloads, circuits whose shots rarely
leave a common trajectory, and noiseless circuits with a shared unitary prefix.
Short calls and uncertain cases use ordinary scalar or packed execution.
Automatic selection uses ordinary execution for retained expectation-value rows.
On a runtime Clifford-frame plan, use `sharing=True` to evaluate each probe
once per shared state and apply each shot's sign.

Calls can run concurrently on the same `Program` and reuse its preparation.
For a fixed seed and execution configuration, results are independent of earlier
calls. [Benchmark before overriding](#benchmark-before-overriding) the defaults.

## Common controls

| Argument | Default | Meaning |
|---|---|---|
| `threads` | `1` | Total CPU worker budget; `"auto"` uses reported hardware concurrency. |
| `batch_size` | `"auto"` | Select the batch size automatically; `1` forces scalar execution, and another integer requests ordinary packed execution. |
| `execution` | `"auto"` | Keyword-only. `"tune"` [measures candidate configurations](#budgeted-calibration) before sampling, and the `result.execution` of an earlier call [runs with the same settings](#reusing-a-calibrated-configuration). |
| `tuning_budget_seconds` | `None` | Keyword-only soft calibration budget for `execution="tune"`; `None` uses 0.25 seconds. |
| `thread_layout` | `None` | Expert `(shot_workers, intra_shot_workers)` override. |
| `intra_shot_min_active_width` | `None` | Expert threshold for enabling an explicit intra-shot layout. |

The four standard sampling functions accept all six controls, and `sample()`,
`sample_detectors()`, and `sample_survivors()` also accept the keyword-only
[shared trajectory controls](#shared-trajectory-execution) (`sharing`,
`group_by_noise`, `noise_preparation`, and `max_worker_state_bytes`). For
leakage and loss,
`clifft.noncomp.sample()` and `NonComputationalProgram.sample()` accept
cross-shot `threads`, `batch_size`, and `tuning_budget_seconds`. Their
`execution` argument selects the leakage executor, so they calibrate batch
sizes with `batch_size="tune"`. Compile-once fixed execution supports batching
and batch-size tuning, whereas trajectory execution runs one shot at a time
(`batch_size=1`) and rejects `batch_size > 1` or `"tune"` (see
[Leakage and Loss](leakage-and-loss.md#compiling-and-execution)). Intra-shot
thread layouts are not supported by `clifft.noncomp`, and exact probability
queries and `get_statevector()` do not expose these sampling controls.

The execution mechanisms are:

- **Cross-shot workers** run different shots concurrently. Each owns an
  executor and mutable storage.
- **Intra-shot workers** use an OpenMP team within one wide shot. The team
  shares an executor.
- **Packed execution** represents several shots as SIMD lanes within one
  worker.
- **Shared execution** keeps per-shot classical data while reusing coefficient
  states across equivalent trajectories. The default state budget is 64 MiB per
  worker; classical storage and output rows are additional. Automatic and tuned
  capacities fit even when every shot needs its own state, and are capped at
  8192 lanes.

Packed and shared execution cannot be combined with intra-shot workers.

## Budgeted calibration

The default `execution="auto"` chooses a configuration from conservative
plan-only rules and may miss a faster one for your circuit. Set
`execution="tune"` to briefly measure candidates on your circuit, machine, and
call settings, then run all requested shots with the fastest one. Calibration
varies each of `batch_size`, `sharing`, `group_by_noise`, and
`noise_preparation` left on `"auto"` and keeps the values you set. It takes its
whole time budget, so it pays off on long sampling jobs and on repeated calls
that reuse its selection.

```python
import clifft

program = clifft.compile("H 0\nT 0\nH 0\nM 0")
result = clifft.sample(
    program,
    shots=100_000,
    threads=2,
    execution="tune",
    tuning_budget_seconds=0.1,
)
print(result.batch_tuning.batch_size)
```

### Reusing a calibrated configuration

Calibration costs its time budget on every `execution="tune"` call. A job that
samples in many calls should calibrate once and pass the first result's
`execution` to the rest:

<!--pytest-codeblocks:cont-->
```python
later = clifft.sample(program, shots=100_000, execution=result.execution)
assert later.execution == result.execution
```

`execution` carries the batch size, sharing, grouping, noise preparation,
worker layout, and state bound that `result.execution` recorded, so those
arguments must be left at their defaults and `threads` is ignored. Any result's
`execution` works, tuned or not. With the same program, shots, seed, and
`keep_records`, the call returns the same rows, which also makes this the way
to replay a calibrated run. An explicit `intra_shot_min_active_width` is not
recorded and must be passed again. Retune when the workload or machine
changes; selections are not cached on the program.

### What calibration measures

Calibration first sweeps batch capacities: ordinary scalar and packed
execution, and shared execution where the plan supports it. With
`sharing="auto"` it compares both. On a plan without coefficients the shared
candidates are packed batches of up to 8192 lanes with early postselection.
It then varies one setting of the fastest candidate at a time: `group_by_noise`
for a shared batch, then `noise_preparation` for a packed or shared batch.
`SITE_ROWS` keeps one bit per expression register for every noise outcome, and
that table stays with the `Program`, so calibration tries it only while the
table is under 64 MiB. Set `noise_preparation` to use a larger one.
Explicit settings are kept. A numeric `batch_size` replaces the capacity sweep
with that one capacity, timed in ordinary execution and, with `sharing="auto"`,
in shared execution where every lane can hold its own state. An explicit
`sharing`, `group_by_noise`, or `noise_preparation` is not varied.

Each candidate is timed until its rate stops rising, since new workers
take a few batches to warm up, and a candidate that settles under half the
rate of the current best after four timed probes stops there, which leaves more
of the budget for close candidates.
A candidate replaces the current best only when it measures more than 3%
faster, and the automatic choice, which is timed first, is timed once more
before another candidate replaces it. Calibration therefore keeps `auto`
unless an alternative is clearly ahead.

Ordinary workers are built on every call, so their setup counts against a
candidate over the requested shots. Shared workers stay with the `Program`
between calls, so shared candidates compare by warm throughput, and the
selected trial's workers serve the requested shots. Until the sweep ends, the
workers of the leading shared trial are held beside those of the trial being
timed, so calibration can use twice the shared state memory of one call.

`tuning_budget_seconds` defaults to 0.25 seconds. It is a **soft limit** on
calibration time: in-progress calibration trials can finish after the deadline
before the requested shots run. A trial runs at least one full batch on each
worker, so a circuit whose batches take longer than the budget overruns it by
about one such trial. Keep these points in mind:

- Calibration shots are extra and discarded; all requested shots still run.
  Trial results are excluded from the returned counts and estimates.
- Batch sizes that exceed the worker memory limits are excluded. If none fit,
  Clifft samples without batching and skips calibration.
- If timing data cannot support a useful comparison, Clifft uses `auto` and
  returns the samples with a `RuntimeWarning` suggesting a larger time budget.
  A budget overrun alone does not cause a warning.
- Shared calibration limits each probe's output size to 8 MiB. If a full batch
  per worker exceeds that limit at the automatic capacity, Clifft keeps `auto`
  and warns that calibration could not fit. Fewer workers or fewer retained
  record types can make calibration fit; a longer time budget does not help.

The selected configuration and timings are returned in `result.batch_tuning`,
and the resolved settings appear on `result.execution`. Set `sharing=True` or
`sharing=False` to calibrate within one executor.

??? note "Calibration report details"

    `result.batch_tuning` is a `BatchTuningReport`; it is `None` unless the
    call requested calibration.

    | Field | Meaning |
    |---|---|
    | `sharing` | Whether the winning configuration uses shared execution. |
    | `batch_size`, `baseline_batch_size` | Selected and automatic batch sizes; `1` means scalar. |
    | `shot_workers`, `intra_shot_workers` | Resolved worker layout. |
    | `noise_preparation`, `group_by_noise` | Selected noise preparation (`None` for scalar execution) and grouping. |
    | `elapsed_seconds` | Total calibration time, including setup and cleanup. |
    | `trial_shots` | Extra attempted shots, including warmup. |
    | `sufficient_measurements` | Whether the automatic choice and at least one alternative provided usable timings. False means the automatic choice was retained. |
    | `stop_reason` | Why calibration ended; see below. |
    | `trials` | A `BatchTuningTrial` for each candidate that was prepared. |

    `completed` means every eligible candidate provided usable timing data,
    even if the final trial crossed the soft deadline. `budget_exhausted`
    means time prevented measuring at least one candidate; a partial sweep
    can still provide sufficient measurements. `insufficient_measurements`
    means usable timing data was missing without a candidate being excluded
    for lack of time.

    `output_budget` means a shared baseline probe exceeded the output-size
    limit. No trials ran, and a `RuntimeWarning` explains the fallback.

    `zero_shots`, `zero_budget`, and `single_candidate` indicate that no
    calibration was needed or requested. These cases do not issue a warning.

    Each trial records `sharing`, `batch_size`, `shot_workers`,
    `noise_preparation`, `group_by_noise`, `setup_seconds`, `warmup_shots`,
    `warmup_seconds`, subsequent measured `shots` and `elapsed_seconds`, and
    `shots_per_second`, the rate of the fastest timed probe. Other processes
    can only slow a probe down, so the fastest one is the least disturbed.
    `used_warmup` indicates that throughput comes from the first probe alone;
    setup time is excluded.

## Shared trajectory execution

Many shots in a noisy or postselected circuit follow the same quantum
trajectory, and noiseless circuits with measurements share their unitary prefix
before branching. Shared execution reuses quantum state evolution across
equivalent shots while keeping per-shot classical records, and discards
postselected shots that fail noise-only entrance checks or completed detector
checks before later evolution.

`sample()`, `sample_detectors()`, and `sample_survivors()` select shared
execution automatically when `sharing="auto"` and `batch_size="auto"`
(independent of thread count) in four plan-driven cases—the first three apply
to nonzero-width static plans, and the fourth applies to runtime-frame plans
at any width:

- **Postselected plans** with at least 64 requested shots.
- **Noiseless unitary-prefix plans** of width at least 8 with at least 16
  requested shots, when measurement branches shrink monotonically after the
  unitary prefix.
- **Plans whose shots stay on few trajectories**, of width at least 3 with at
  least 64 requested shots. Shots leave a common trajectory when a non-Clifford
  rotation sign differs between them or a measurement of the active state
  gives them different outcomes. Three limits from the compiled plan bound
  this:
    - at most one expected noise fault or readout flip per shot that changes a
      later rotation sign;
    - at least 16 requested shots for every combination of random measurement
      outcomes outside the active state that change such a sign, so 4 of these
      measurements need 256 shots and 8 need 4096;
    - at most 12 measurements in total of that kind and of the active state
      before its last rotation.

    Noise that only flips measurement records does not count, so a circuit
    with many noise sites can still qualify. The shot count in the second
    limit is an estimate for the whole call: it is capped at 8192 and at the
    number of states `max_worker_state_bytes` holds, and it does not depend on
    the thread count, although each shot worker runs its own smaller batch.
- **Plans with a [runtime Clifford frame](compilation.md#runtime-clifford-frame-for-noisy-t-regions)**
  with at least 64 requested shots, at any width and with or without
  postselection. Their shots share frame updates as well as coefficients. At
  narrow to moderate active width, a shared batch outpaces or matches the scalar
  executor—the only other executor that runs a frame—even when every shot ends
  on a frame of its own; non-postselected plans where random conditions scatter
  shots across many wide states (`peak_active_width >= 10`) can run slower than
  scalar (`sharing=False`). The condition of each conditional Clifford or
  conditioned frame rotation counts as a rotation sign here. When a plan
  without postselection expects more than three sign faults per shot, or more
  than 12 measurements that decide signs by a fair coin, automatic batches hold
  256 shots so the frames walked by a batch fit in cache; postselected plans
  discard shots as they diverge and keep full batches.

The third case cannot tell whether a measurement of the active state is random.
Circuits with many of them before the last rotation therefore run ordinary
execution even when most outcomes are deterministic. A circuit within the limit
whose outcomes are random can run slower shared, most of all on a short call or
when the measurements all precede the non-Clifford work. Pass `sharing=True` to
share a circuit the rule declines, or `sharing=False` to keep ordinary
execution for one that qualifies.

For runtime-frame plans, `peak_active_width` is an upper bound that few shots
may reach. Shared execution reserves a state of that width for every group, as
it does for an ordinary plan, so a batch holds as many shots as
`max_worker_state_bytes` holds such states and cannot outgrow the budget. The
part of a state that no shot reaches is never touched. A plan with room for
fewer than two such states falls back to the scalar executor, which grows its
one state as a shot needs. Packed batch execution cannot run a frame, so a
numeric `batch_size` without `sharing=True` runs the scalar executor, and
`noise_preparation` requires `sharing=True`.

All four cases require `max_worker_state_bytes` to hold at least two shared states. On first
use, `Program` caches the requested output plan, noise metadata, entrance
checks, and any grouping key. Repeated calls on a `Program` with the same
execution settings reuse idle shared workers instead of reallocating their
buffers and state storage. Idle shared workers are capped at 512 MiB total
across all live `Program` instances: returning workers evicts the least
recently used idle workers from other programs, switching settings (batch size,
noise preparation, grouping, or state budget) replaces the program's cached
workers before allocating replacements, concurrent calls allocate extra workers
as needed, and dropping a `Program` releases its cached workers immediately.
Pass keyword overrides when benchmarking or pinning shared settings:

```python
import clifft

program = clifft.compile(
    "H 0 1\nT 0 1\nDEPOLARIZE1(0.001) 0 1\nH 0 1\nM 0 1\n"
    "DETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]",
    postselection_mask=[1],
    reconstruction=True,
)
result = clifft.sample_survivors(
    program,
    shots=100_000,
    seed=42,
    threads=2,
    batch_size=8192,
    sharing=True,
    group_by_noise=True,
    noise_preparation=clifft.NoisePreparation.SITE_ROWS,
)
print(result.passed_shots, result.execution.executor, result.execution.batch_size)
```

Use `sample_k()` or `sample_k_survivors()` for fixed-fault conditioning, and
`clifft.noncomp` for leakage and loss instruments. Retaining `EXP_VAL` probes
with `sharing=True` requires a runtime Clifford-frame plan. Shared execution
also requires a batch size greater than one and one intra-shot worker. Circuits
whose selected plan has zero active width and no runtime Clifford frame have no
quantum state to share; with `sharing=True`, they run on the packed classical
executor under the shared batching and noise policy
(`result.execution.executor == "packed"` and `result.execution.sharing is True`).

### Batch size and state memory

Because equivalent shots share quantum states, shared execution can run larger
classical batches than ordinary packed execution:

- **`batch_size`**: With `sharing="auto"` or `False`, a numeric `batch_size`
  keeps ordinary execution (clamped to 2048 lanes, or scalar at `1`). Pass
  `sharing=True` with a numeric `batch_size` to request an explicit shared
  batch capacity. With `batch_size="auto"`, shared execution chooses a capacity
  up to 8192 for the call, sized so every lane could split into its own quantum
  state within `max_worker_state_bytes`. Short calls get smaller batches so each
  requested worker receives one, down to 1024 lanes per worker; below that,
  fewer workers run fuller batches. `execution="tune"` measures candidate
  capacities up to that safe limit for the call. An explicit shared capacity can
  exceed the safe limit when you know trajectories share states.
- **`max_worker_state_bytes`** (default `64 MiB`): Memory limit per worker for
  quantum coefficient storage and measurement-collapse scratch, counting each
  state at page granularity (classical buffers, output rows, and compiled plans
  are separate; narrow states are packed into contiguous slabs so actual state
  memory can be lower than the limit). The limit applies per worker rather than
  across all threads, so active state storage can reach
  `max_worker_state_bytes * shot_workers` when every lane diverges; states grow
  at explicit suspension boundaries as trajectories split (and idle workers
  follow the 512 MiB process-wide retention limit described above). With
  `sharing=True` on nonzero-width plans, the budget must hold at least two
  states. Automatic and tuned capacities fit one state per lane within this
  budget. With a larger explicit capacity, Clifft checks a conservative bound
  on the states an action's possible splits could require; if that bound
  exceeds the budget, the call raises `RuntimeError` and leaves the `Program`
  reusable, even if the sampled outcomes would have needed fewer states. Reduce
  `batch_size` or raise `max_worker_state_bytes` before retrying.

The default budget holds 8192 states through active width 8, 2730 at width 10,
and 341 at width 13. For wider circuits, raise `max_worker_state_bytes` if the
additional per-worker memory is acceptable so automatic and tuned selection can
consider larger batches.

### Sharing and noise overrides

| Option | Default | Meaning and when to change |
|---|---|---|
| `sharing` | `"auto"` | `"auto"` lets Clifft choose; `True` requires shared execution (or packed classical batches at width zero); `False` keeps ordinary scalar or packed execution, such as when sparse postselection rejects few shots and most trajectories diverge. |
| `group_by_noise` | `"auto"` | `"auto"` resolves to `False`, and `execution="tune"` also times `True`. Set `True` (with `sharing=True`) to partition shots upfront by their effect on future rotation signs, avoiding per-rotation sign scans at the cost of earlier measurement splits. |
| `noise_preparation` | `"auto"` | `"auto"` uses `SITE_SPARSE` on the shared path, and chooses `SPARSE` or `SITE_SPARSE` on the ordinary packed path from [expected faults per batch](#automatic-noise-preparation); `execution="tune"` also times `SPARSE`, `SITE_SPARSE`, and `SITE_ROWS`. `SPARSE` shares `DENSE`'s random stream while skipping non-firing faults when few faults occur per batch; `SITE_ROWS` accumulates per-shot fault effects before transposing when individual faults touch many expressions. |
| `max_worker_state_bytes` | `67108864` | Per-worker quantum state pool limit (64 MiB) when `result.execution.executor == "shared"`. |

Inspection of the resolved choices is available on `result.execution`
(`SamplingExecution`), including `executor` (`"scalar"`, `"packed"`, or
`"shared"`), `sharing`, `batch_size`, `shot_workers`, `intra_shot_workers`,
resolved `keep_records` and `bit_packed`, `noise_preparation`, `group_by_noise`,
and `max_worker_state_bytes`.

## Power-user tuning

Use explicit settings only after benchmarking the same circuit, shot count,
sampling function, and output options you plan to run.

### Thread budgets and layouts

Pass a positive `threads` count to set the total worker budget, or
`threads="auto"` to use implementation-reported hardware concurrency. The
automatic scheduler chooses one layout:

- With at least as many shots as workers, use cross-shot workers.
- With fewer shots and a selected executable's peak active width of at least 18,
  an OpenMP-enabled build can spend the budget within shots.
- Otherwise use cross-shot workers bounded by the shot count.

Automatic scheduling does not create a hybrid layout. Builds without OpenMP
and noncomputational trajectories use cross-shot workers only. In containers
with CPU-affinity limits, prefer an explicit count if reported hardware
concurrency exceeds the process quota.

Set `thread_layout=(shot_workers, intra_shot_workers)` to override the
scheduler. The tuple replaces `threads`; keep its product within the CPUs
available to the process. An intra-shot count above one requires OpenMP.

```python
import clifft

program = clifft.compile("H 0\nT 0\nM 0")
result = clifft.sample(
    program,
    shots=8,
    thread_layout=(2, 4),
    intra_shot_min_active_width=17,
)
```

This layout runs two shots concurrently and gives each shot up to four OpenMP
workers after the active width reaches 17. Hybrid layouts require OpenMP
processor binding to be disabled; Clifft rejects one when `OMP_PROC_BIND` is
active.

### Packed batch sampling

When shared execution is not selected, `batch_size="auto"` considers packed execution only when:

- at least 64 shots were requested;
- peak active width and post-selection satisfy the policy below; and
- estimated packed work and memory stay within automatic budgets.

| Program | Automatic packed capacity limit |
| --- | --- |
| Width 0, or no postselection at width 1-4 | 2048 lanes |
| Postselected (with `sharing=False` or fixed faults), width 1-4 | 256 lanes |
| No early postselection, width 5-8 | Up to 1024, 512, 256, or 128 lanes respectively within the state and worker memory budgets |
| Early postselection at width 5 or above (with `sharing=False`), or width above 8 | Scalar |

An early postselection check can reject a shot before further coefficient work.
Checks after the last quantum action, including reconstructed detector checks,
do not impose that restriction. Width refers to the selected executable
plan; use `program.sampling_plan(keep_records=...)` to inspect its width.
Postselected plans of width 1-4 keep the 256-lane cap under ordinary packed
execution so rejected lanes carry less work. Width-zero plans have no
coefficient work and keep the 2048-lane cap; fixed-fault sampling keeps the
256-lane cap there.

For widths 6-8, capacities are also bounded by attempted shots per worker
when each requested worker has at least 64 shots. Shorter requests retain their
packed capacity and use fewer workers. Memory budgets can further reduce capacity
and concurrency. When early detectors reject most shots, ordinary packed
execution can be slower than shared or scalar execution.

Set `batch_size=1` to require scalar execution. A positive integer requests a
capacity of up to 2048 lanes, bounded by the shot count and safety limits:

```python
import clifft

program = clifft.compile("H 0\nT 0\nM 0")
scalar = clifft.sample(program, 100_000, seed=42, batch_size=1)
packed = clifft.sample(program, 100_000, seed=42, batch_size=1024)
```

An explicit capacity can help survivor sampling but should be measured against
scalar execution. Use an explicit cross-shot layout such as
`thread_layout=(4, 1)` when both worker count and packed capacity must be fixed.
Packed execution is unavailable for transition instruments, traps,
continuations, and WebAssembly.

#### Automatic noise preparation

On the ordinary packed path, `noise_preparation="auto"` chooses how faults are
drawn from the expected number of faults in one batch:

- **`SPARSE`** while a batch expects no more faults than the plan has noise
  sites. It draws once per fault, which suits low noise rates and short calls.
- **`SITE_SPARSE`** above that. It draws once per site in each batch and
  updates the affected expressions site by site.

The batch here is the smaller of the shot count and the capacity limit, so the
same program can use `SPARSE` for a short call and `SITE_SPARSE` for a long
one. Those two use different random streams. With a numeric `batch_size`,
`"auto"` uses `DENSE` in place of `SITE_SPARSE`; `SPARSE` and `DENSE` return
the same rows, so a numeric `batch_size` keeps seeded rows fixed. Circuits in
which one fault flips many later outcomes, such as long stretches without
resets, can run faster with an explicit `SITE_ROWS`.

### Reproducibility

With a fixed seed and the same program, shot count, and execution settings,
sampling repeats its results within the same build. Automatic batching considers
the thread budget, so changing `threads` or `thread_layout` can change batch
boundaries and sampled rows. With `threads="auto"`, the available worker count
can differ between machines, so the same seed need not produce the same rows.
With a numeric `batch_size`, changing only the number of cross-shot workers
preserves rows and survivor order within ordinary execution.

Untuned selection depends only on the program and call arguments, including the
requested outputs and worker layout. Cold, warm, and concurrent first use make
the same choices. For `sample()` and `sample_survivors()`, automatic calls can
select shared execution; pass `sharing=False` or an ordinary numeric
`batch_size` (with `sharing="auto"`) to select ordinary execution, or pass
`sharing=True` to pin shared execution.

Scalar, packed, and shared execution use separate random streams, and different
capacities or noise preparations can produce different rows (`SITE_SPARSE` and
`SITE_ROWS` share a random stream, and `DENSE` and `SPARSE` share a separate
random stream). Changing `keep_records` can also change individual seeded rows
while preserving the requested output distribution. `bit_packed` only changes
array storage and preserves the sampled bits. Keep the complete execution
configuration fixed when exact seeded replay is required.

Timing-based calibration can select a different configuration on repeated
calls, even with the same seed. To replay a calibrated run, pass
[`execution=result.execution`](#reusing-a-calibrated-configuration) instead of
requesting calibration again. Calibration uses separate random streams from
the requested shots. Omitting `seed` uses hardware entropy.

### Memory tradeoffs

Each cross-shot worker owns an executor. Dense coefficient and measurement
scratch storage uses roughly $24 \times 2^k$ bytes at peak active width $k$, in
addition to symbolic state, records, outputs, and metadata. Intra-shot workers
cooperate on one executor and do not replicate this storage.

Packed bit columns add $8 \times \lceil b / 64 \rceil$ bytes per column at lane
capacity $b$, and each packed worker owns a copy. Use fewer cross-shot workers
or a scalar capacity when memory is more constrained than CPU availability.

### OpenMP and process runtimes

Intra-shot execution requires an OpenMP-enabled build. Apple Clang users may
need Homebrew `libomp` when building from source. If OpenMP runtimes from
different scientific packages conflict, use separate processes.

On POSIX systems, create process workers before threaded Clifft sampling, or
use the `spawn` or `forkserver` start method. Forking after a threaded sample
and then requesting intra-shot threads in the child can hang in some runtimes.
See [Installation](../getting-started/installation.md#from-source) for build
guidance.

### Benchmark before overriding

Performance depends on the circuit, active width over time, shot count,
post-selection lifetime, outputs, CPU, and memory limits. Compare the defaults
with a small set of representative alternatives such as `batch_size=1`, `256`,
and `1024`, using your target thread count and output options.

Use `program.peak_active_width` as a first-order cost indicator for full-output
sampling. For survivor counts, use
`program.sampling_plan(keep_records=False).peak_active_width`; for fixed-fault
sampling, use `program.original_plan.peak_active_width`. See
[Inspect sampling cost](compilation.md#inspect-sampling-cost) for examples.
Peak width alone does not determine the best layout.

## Compile-time scheduling

The default compilation pipeline includes a bounded active-width scheduler to
reduce active state width. See
[Active-width scheduling](compilation.md#active-width-scheduling) for overrides,
playground controls, and disabling scheduling on short runs.
