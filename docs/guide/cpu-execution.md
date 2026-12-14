# CPU Execution and Tuning

CPU settings control how sampling uses SIMD lanes, threads, and memory without
changing the sampled distribution.

## Automatic selection (default)

Start with automatic execution. Clifft uses one CPU thread by default.
If you have more cores available, set `threads` to the number of workers
you want to use.

```python
import clifft

program = clifft.compile("H 0\nT 0\nM 0")
result = clifft.sample(program, shots=10_000, seed=42, threads=4)
```

Clifft can use those threads across shots or within one wide shot. Inspect
`result.execution` to see which settings the call used.

## Common controls

| Argument | Default | Meaning |
|---|---|---|
| `threads` | `1` | Total CPU worker budget; `"auto"` uses reported hardware concurrency. |
| `batch_size` | `"auto"` | Select the batch size automatically; `1` forces scalar execution, and another integer requests ordinary packed execution. |
| `execution` | `"auto"` | Keyword-only. `"tune"` [measures candidate configurations](#budgeted-calibration) before sampling, and the `result.execution` of an earlier call [runs with the same settings](#reusing-a-calibrated-configuration). |
| `tuning_budget_seconds` | `None` | Keyword-only soft calibration budget for `execution="tune"`; `None` uses 0.25 seconds. |
| `thread_layout` | `None` | Expert `(shot_workers, intra_shot_workers)` override. |
| `intra_shot_min_active_width` | `None` | Expert threshold for enabling an explicit intra-shot layout. |

`sample()`, its decoder helper `sample_detectors()`, `sample_survivors()`,
`sample_k()`, and `sample_k_survivors()` accept all six controls.
`sample()`, `sample_detectors()`, and `sample_survivors()` also accept the keyword-only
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

The default `execution="auto"` uses conservative plan-based heuristics and may
miss a faster configuration for your circuit. Set `execution="tune"` to briefly
measure candidate configurations for your circuit, machine, and call settings,
then run all requested shots with the fastest choice. Calibration varies any of
`batch_size`, `sharing`, `group_by_noise`, and `noise_preparation` left on
`"auto"` and keeps explicit overrides. Because calibration adds up to
`tuning_budget_seconds` of overhead, it pays off on longer sampling jobs and on
repeated calls that reuse its selection.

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

Calibration runs on every `execution="tune"` call. For repeated sampling with
the same workload, calibrate once and pass `result.execution` to later calls:

<!--pytest-codeblocks:cont-->
```python
later = clifft.sample(program, shots=100_000, execution=result.execution)
assert later.execution == result.execution
```

Passing a recorded `SamplingExecution` reuses its batch size, sharing,
grouping, noise preparation, worker layout, and state budget, so leave those
arguments at their defaults (`threads` is ignored). Any result's `execution`
works, tuned or not. With the same program, shots, seed, and `keep_records`, it
also reproduces the exact rows of a calibrated run. Pass
`intra_shot_min_active_width` again if you set one explicitly. Retune when the
workload or machine changes; selections are not cached on the program.

### Budget and limits

Calibration sweeps eligible batch capacities, then tries `group_by_noise` and
`noise_preparation` on the leading candidate. With `sharing="auto"`, static
plans compare ordinary and shared execution when both are supported. Runtime
frames keep the automatic executor choice. Clifft tunes shared settings when
sharing is selected and skips calibration for scalar frame execution.

A numeric `batch_size` skips the capacity sweep. Explicit `sharing`,
`group_by_noise`, and `noise_preparation` overrides stay fixed. Calibration
favors `"auto"` unless an alternative is measurably faster.

`tuning_budget_seconds` defaults to 0.25 seconds. It is a **soft limit** on
calibration time: in-progress trials can finish after the deadline before the
requested shots run, and each trial runs at least one full batch per worker, so
slow batches can overrun the budget. Keep these points in mind:

- Calibration shots are extra and discarded; all requested shots still run.
  Trial results are excluded from the returned counts and estimates.
- Batch sizes that exceed the worker memory limits are excluded. If none fit,
  Clifft samples without batching and skips calibration.
- Shared calibration can temporarily use up to twice the per-call shared state
  memory while comparing candidates. Calibration also skips `SITE_ROWS` when
  its preparation table would be large; pass
  `noise_preparation=clifft.NoisePreparation.SITE_ROWS` explicitly to force it.
- Calibration caps per-probe output memory, accounting for the requested
  `keep_records` and `bit_packed` settings. If a single baseline batch per
  worker exceeds that cap, Clifft keeps `"auto"` and warns
  (`stop_reason == "output_budget"`); fewer workers, narrower `keep_records`,
  or `bit_packed=True` can make calibration fit.
- If timing data cannot support a useful comparison, Clifft keeps `"auto"` and
  returns the samples with a `RuntimeWarning` suggesting a larger time budget.
  A budget overrun alone does not cause a warning.

The selected configuration and timings are returned in `result.batch_tuning`,
and the resolved settings appear on `result.execution`.

??? note "Calibration report details"

    `result.batch_tuning` is a `BatchTuningReport`; it is `None` unless the
    call requested calibration.

    | Field | Meaning |
    |---|---|
    | `sharing` | Whether the winning configuration uses shared execution. |
    | `batch_size`, `baseline_batch_size` | Selected and automatic batch sizes. `1` means scalar. |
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

    `output_budget` means the automatic executor's baseline probe exceeded the
    output limit. No trials ran, and a `RuntimeWarning` explains the fallback.

    `zero_shots`, `zero_budget`, and `single_candidate` indicate that no
    calibration was needed or requested. These cases do not issue a warning.

    Each trial records `sharing`, `batch_size`, `shot_workers`,
    `noise_preparation`, `group_by_noise`, `setup_seconds`, `warmup_shots`,
    `warmup_seconds`, subsequent measured `shots` and `elapsed_seconds`, and
    `shots_per_second` (the fastest timed probe rate). `used_warmup` indicates
    that throughput comes from the first probe alone; setup time is excluded.

## Shared trajectory execution

Many shots in a noisy or postselected circuit follow the same quantum
trajectory, and noiseless circuits with measurements share their unitary prefix
before branching. Shared execution reuses quantum state evolution across
equivalent shots while keeping per-shot classical records, and discards
postselected shots that fail noise-only entrance checks or completed detector
checks before later evolution.

`sample()`, `sample_detectors()`, and `sample_survivors()` select shared
execution automatically when `sharing="auto"` and `batch_size="auto"` (provided
`max_worker_state_bytes` holds at least two states and intra-shot threading is
not requested):

- **Postselected plans**, where early entrance and detector checks prune failed
  shots before later quantum evolution.
- **[Runtime Clifford-frame plans](compilation.md#runtime-clifford-frame-for-noisy-t-regions)**
  at any active width, sharing both frame-tableau and active-state updates
  (including calls that retain `EXP_VAL` outputs when trajectory branching stays
  bounded).
- **Wider noiseless unitary-prefix plans** whose active width shrinks as
  measurements proceed after the unitary prefix.
- **Noisy static plans with bounded trajectory branching**, where few expected
  faults or mid-circuit measurements flip later non-Clifford rotation signs.
  Noise that only flips measurement records does not split quantum trajectories,
  so circuits with many noise sites can still qualify.

Static plans do not use shared execution when `EXP_VAL` outputs are retained,
and static heuristics conservatively treat mid-circuit active measurements as
branching even when their outcomes are nearly deterministic. Check
`result.execution.executor` to see which mode ran: use `execution="tune"` or
`sharing=True` when you expect shots to share trajectories, or `sharing=False`
when most shots diverge into separate wide states.
[Benchmark overrides](#benchmark-before-overriding) with your target outputs and
shot count.

For runtime-frame plans, `peak_active_width` is an upper bound that few shots
may reach. Shared execution reserves group capacity for that bound within
`max_worker_state_bytes` (leaving untouched amplitudes uninitialized) and falls
back to scalar execution if fewer than two states fit, where the single state
grows only as needed. Because ordinary packed execution cannot run a runtime
frame, passing a numeric `batch_size` without `sharing=True` runs scalar
execution on a frame plan, and `noise_preparation` requires `sharing=True`.

On first use, `Program` caches output preparation, noise metadata, entrance
checks, and any grouping key. Repeated calls on a `Program` with matching
settings also reuse idle shared workers from a bounded process-wide cache,
releasing a program's cached workers when settings change or the `Program` is
dropped. Pass keyword overrides when benchmarking or pinning shared settings:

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
`clifft.noncomp` for leakage and loss instruments. Requesting `EXP_VAL` outputs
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
  state within `max_worker_state_bytes` and balanced across requested workers.
  `execution="tune"` measures candidate capacities up to that safe limit for
  the call. An explicit shared capacity can exceed the safe limit when you know
  trajectories share states.
- **`max_worker_state_bytes`** (default `64 MiB`): Memory limit per worker for
  quantum coefficient storage and measurement-collapse scratch, counting each
  state at page granularity (classical buffers, output rows, and compiled plans
  are separate; narrow states are packed into contiguous slabs so actual state
  memory can be lower than the limit). The limit applies per worker rather than
  across all threads, so active state storage can reach
  `max_worker_state_bytes * shot_workers` when every lane diverges; states grow
  at explicit suspension boundaries as trajectories split. With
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

When shared execution is not selected, `batch_size="auto"` uses SIMD-packed
batches (up to 2048 lanes) on narrow static plans within worker memory
budgets—through peak active width 8 without early postselection, or width 4
when postselected detectors can reject shots before later quantum work—and uses
scalar execution on wider plans. Width refers to the selected executable plan
(`program.sampling_plan(keep_records=...)`). When early detectors reject most
shots, ordinary packed execution carries rejected lanes until batch compaction
and can be slower than shared or scalar execution.

Set `batch_size=1` to require scalar execution. With `sharing="auto"` or
`False`, a positive integer requests an ordinary packed capacity of up to 2048
lanes, bounded by the shot count and the 64 MiB packed-state limit:

```python
import clifft

program = clifft.compile("H 0\nT 0\nM 0")
scalar = clifft.sample(program, 100_000, seed=42, batch_size=1)
packed = clifft.sample(program, 100_000, seed=42, batch_size=1024)
```

Use an explicit cross-shot layout such as `thread_layout=(4, 1)` when both
worker count and packed capacity must be fixed. Packed execution is unavailable
for runtime-frame plans, transition instruments, and WebAssembly.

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

Calls on the same `Program` can run concurrently and reuse its preparation.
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
sampling (`program.sampling_plan(keep_records=False).peak_active_width` for
survivor counts, or `program.original_plan.peak_active_width` for fixed-fault
sampling). See [Inspect sampling cost](compilation.md#inspect-sampling-cost) to
compare plans and
[Choosing width-reduction options](compilation.md#choosing-width-reduction-options)
to reduce active width at compile time. Peak width alone does not determine the
fastest CPU layout.
