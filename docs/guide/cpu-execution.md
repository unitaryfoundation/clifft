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
| `batch_size` | `"auto"` | Choose a batch size automatically, use `1` for scalar execution, or request a larger batch on supported plans. |
| `execution` | `"auto"` | Keyword-only. `"tune"` [measures candidate configurations](#budgeted-calibration) before sampling, and the `result.execution` of an earlier call [runs with the same settings](#reusing-a-calibrated-configuration). |
| `tuning_budget_seconds` | `None` | Keyword-only soft calibration budget for `execution="tune"`; `None` uses 0.25 seconds. |
| `thread_layout` | `None` | Expert `(shot_workers, intra_shot_workers)` override. |
| `intra_shot_min_active_width` | `None` | Expert threshold for enabling an explicit intra-shot layout. |

`sample()`, its decoder helper `sample_detectors()`, `sample_survivors()`,
`sample_k()`, and `sample_k_survivors()` accept all six controls.
`sample()`, `sample_detectors()`, and `sample_survivors()` also accept the keyword-only
[shared trajectory controls](#shared-trajectory-execution) (`sharing`,
`group_by_noise`, `noise_preparation`, and `max_worker_state_bytes`).

For [leakage and loss](leakage-and-loss.md#compiling-and-execution),
`execution` selects the simulation strategy. All strategies accept cross-shot
`threads`. Fixed execution also supports batching and uses `batch_size="tune"`
for calibration. Trajectory and online execution run one shot at a time.
Exact probability queries and `get_statevector()` do not expose these
sampling controls.

The execution mechanisms are:

- **Cross-shot workers** run different shots concurrently. Each owns an
  executor and mutable storage.
- **Intra-shot workers** use an OpenMP team within one wide shot. The team
  shares an executor.
- **Packed execution** represents several shots as SIMD lanes within one
  worker.
- **Shared execution** keeps per-shot classical data while reusing coefficient
  states across equivalent trajectories.

Packed and shared execution cannot be combined with intra-shot workers.

## Budgeted calibration

The default `execution="auto"` uses conservative plan-based heuristics and may
miss a faster configuration for your circuit. Set `execution="tune"` to briefly
measure candidate configurations for your circuit, machine, and call settings,
then run all requested shots with the fastest choice. Calibration varies any of
`batch_size`, `sharing`, `group_by_noise`, and `noise_preparation` left on
`"auto"` and keeps explicit overrides. Calibration adds overhead, so it pays
off most on longer sampling jobs and on repeated calls that reuse its selection.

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

A recorded `SamplingExecution` sets the batch size, sharing, grouping, noise
preparation, worker layout, and state budget. Leave those arguments at their
defaults (`threads` is ignored). With the same program, shots, seed, and
outputs, the call reproduces the calibrated rows. Pass
`intra_shot_min_active_width` again if you set it explicitly. Retune when the
workload or machine changes.

`sample_detectors()` returns arrays. To inspect or reuse its settings, call
`sample(..., keep_records="syndromes")` with the same options and pass
`result.execution` to subsequent `sample_detectors()` calls.

### Budget and limits

Clifft can compare ordinary and shared execution on static plans with
`sharing="auto"`. On runtime-frame plans, it tunes the selected shared or
packed executor and skips calibration for scalar execution. A numeric
`batch_size` fixes the requested capacity but still allows tuning other
settings left on `"auto"`.

`tuning_budget_seconds` defaults to 0.25 seconds. It is a **soft limit** on
calibration time: in-progress trials can finish after the deadline before the
requested shots run, and each trial runs at least one full batch per worker, so
slow batches can overrun the budget. Keep these points in mind:

- Calibration shots are extra and discarded. All requested shots still run.
- Automatic batch selection excludes capacities that exceed worker memory
  limits. If no batch fits, Clifft falls back to scalar execution. Explicit
  requests can raise an error instead (see [state memory](#batch-size-and-state-memory)).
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

When many shots follow the same quantum trajectory, Clifft can evolve the
state once for the whole group while keeping separate classical records.
For postselection, it can often discard shots before the next expensive
operation.

With `sharing="auto"` and `batch_size="auto"`, Clifft considers sharing for
`sample()`, `sample_detectors()`, and `sample_survivors()`. Short calls may
run faster on the scalar executor. Sharing is most useful for the following
workloads.

- **Postselected circuits** can reject many shots before the expensive part
  of the circuit.
- **[Runtime Clifford frames](compilation.md#runtime-clifford-frame-for-noisy-t-regions)**
  can share tableau updates even at zero active width. When retaining `EXP_VAL`
  outputs, Clifft favors sharing if it expects few distinct trajectories.
- **Noiseless circuits with a wide unitary prefix** can share the work of
  preparing the state before measurements begin to shrink it.
- **Circuits with little branching** can share most of the quantum evolution.
  A circuit can have many noise sites and still benefit if faults mainly flip
  output bits without changing later rotations.

On static plans, retaining `EXP_VAL` outputs rules out sharing. Clifft also
treats mid-circuit measurements of the active state as potential branches,
even if their outcomes are nearly deterministic. Try `sharing=True` if you
expect many shots to stay together, or `sharing=False` if they quickly diverge
into separate wide states. [Benchmark both](#benchmark-before-overriding)
with your target outputs and shot count.

On a runtime-frame plan, Clifft can
[sample commuting final measurements together](../theory/runtime-clifford-frame.md#joint-final-measurements)
even when different shots need different Clifford corrections. Intervening
rotations, expectation probes and explicit readout noise such as `MPP(0.01)`
can prevent joint sampling.

Look for `joint_frame_measurements` in the sampling plan's `inspect()` output.
On these plans, `sharing=False` can still batch independent shots. Set
`batch_size` above one to request packed execution and choose a noise method
if needed. Grouping by noise has no effect because each shot handles its
own sign. When most shots are rejected early or many measurements share
qubits, [benchmark](#benchmark-before-overriding) against `batch_size=1`,
which keeps scalar execution and its seeded rows. On other frame plans,
disabling sharing selects scalar execution and an explicit noise method
requires `sharing=True`.

Repeated calls with the same `Program` and settings can reuse preparation
work. Shared execution and packed joint measurements can also reuse idle
workers. To benchmark a specific configuration, pass the settings explicitly.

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

Shared execution requires a batch size greater than one and one intra-shot
worker. A static plan with zero active width has no quantum state to share.
With `sharing=True`, it runs packed classical batches under the shared
batching and noise policy (`result.execution.executor == "packed"` and
`result.execution.sharing is True`).

### Batch size and state memory

Because equivalent shots share quantum states, shared execution can run larger
classical batches than ordinary packed execution. With `batch_size="auto"`,
Clifft chooses a capacity of up to 8192 lanes. Automatic selection and
calibration leave room for every lane to split into its own state.
For wider circuits, increasing `max_worker_state_bytes` lets Clifft
consider larger batches.

`max_worker_state_bytes` (default 64 MiB) limits the quantum state pool of
each shared worker. Classical buffers, output rows, and compiled plans use
additional memory. If every lane diverges, the pools together can use up to
`max_worker_state_bytes * shot_workers` bytes.

Shared workers budget for each state's `peak_active_width`. On runtime-frame
plans this is an upper bound that few shots may reach. If fewer than two
states fit, `sharing="auto"` falls back to ordinary execution. Frame plans
can then use packed joint sampling or a single state per scalar worker.
Forcing `sharing=True` with too little space raises `ValueError`.

If you expect few distinct trajectories, you can request a larger capacity
with `sharing=True` and a numeric `batch_size`. Before splitting a group,
Clifft checks that the possible outcomes fit the pool. If they could exceed
the budget, the call raises `RuntimeError`. Reduce `batch_size` or raise
`max_worker_state_bytes` and retry with the same `Program`.

### Sharing and noise overrides

| Option | Default | Meaning and when to change |
|---|---|---|
| `sharing` | `"auto"` | `True` requires sharing on a supported plan. `False` keeps ordinary scalar or packed execution. |
| `group_by_noise` | `"auto"` | Set `True` with `sharing=True` to group shots upfront by their effect on future rotation signs. This can save repeated sign checks at the cost of earlier measurement splits. |
| `noise_preparation` | `"auto"` | Shared batches default to `SITE_SPARSE`. See [automatic noise preparation](#automatic-noise-preparation) for ordinary packed batches and when to try another method. |
| `max_worker_state_bytes` | `67108864` | [Quantum state pool limit](#batch-size-and-state-memory) per shared worker (64 MiB). |

Check `result.execution.executor` to see whether a call ran in `"scalar"`,
`"packed"`, or `"shared"` mode. The same
[execution summary](../reference/python-api.md#clifft.SamplingExecution)
reports the selected batch size, workers, outputs, and noise settings.

## Power-user tuning

Use explicit settings only after benchmarking the same circuit, shot count,
sampling function, and output options you plan to run.

### Thread budgets and layouts

Pass a positive `threads` count to set the total worker budget, or
`threads="auto"` to use implementation-reported hardware concurrency. The
automatic scheduler normally distributes shots across workers. If you have
fewer shots than workers and a wide active state, an OpenMP-enabled build
can use the workers within each shot instead.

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

When sharing is off, `batch_size="auto"` favors SIMD-packed batches for
large shot counts on narrow static plans. Short calls and wide states often
favor scalar execution. If early detectors reject most shots, packed batches
carry rejected lanes until compaction and can be slower than shared or scalar
execution.

Set `batch_size=1` to require scalar execution. For ordinary packed execution,
request a larger integer with `sharing=False`. Clifft caps the capacity at the
shot count or 2048 lanes, whichever is smaller. The call raises `ValueError`
if the resulting batch exceeds 64 MiB of coefficient storage per worker.
For packed joint frame measurements, the 64 MiB limit covers the entire
worker, including packed measurement, detector and observable columns.
A numeric batch size selects this packed policy with either `sharing=False`
or the default `sharing="auto"`.

```python
import clifft

program = clifft.compile("H 0\nT 0\nM 0")
scalar = clifft.sample(program, 100_000, seed=42, batch_size=1)
packed = clifft.sample(program, 100_000, seed=42, batch_size=1024, sharing=False)
```

Use an explicit cross-shot layout such as `thread_layout=(4, 1)` when both
worker count and packed capacity must be fixed. Runtime-frame plans need
joint final measurements to pack shots. Packed execution is unavailable for
transition instruments and WebAssembly.

#### Automatic noise preparation

Packed joint sampling defaults to `SITE_SPARSE`. On static plans with sharing
disabled, `noise_preparation="auto"` favors `SPARSE` when
few faults are expected per batch. For more frequent faults it uses
`SITE_SPARSE` with `batch_size="auto"` or `DENSE` with a numeric batch size.
`DENSE` and `SPARSE` produce the same seeded rows at a fixed capacity.
`SITE_SPARSE` uses a different random stream.

If a single fault can flip many later outcomes, as in long stretches without
resets, try `clifft.NoisePreparation.SITE_ROWS`. You can also let
`execution="tune"` compare noise preparation methods on your workload.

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
the same choices.

Changing the executor, capacity or noise preparation can change seeded rows.
Packed and shared joint sampling use the same random stream at a fixed
capacity and noise preparation. Across noise methods, `SITE_SPARSE` and
`SITE_ROWS` share a random stream, and `DENSE` and `SPARSE` share a separate
random stream. Changing `keep_records` can also change individual seeded rows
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
