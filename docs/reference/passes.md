# Optimization Passes

Clifft's public optimization passes operate on the Heisenberg IR before
active-coordinate planning and executable-plan preparation.

## Default Pipeline

The default HIR pipeline:

{% for p in default_hir_passes %}
1. **{{ p['name'] }}** -- {{ p['summary'] }}
{% endfor %}

These passes are complementary; the default manager runs them in the order shown.

Use `clifft.default_hir_pass_manager()` to get these defaults. To customize a
pass configuration while retaining the rest of the pipeline:

```python
import clifft

phase = clifft.PhasePolynomialPass(max_variables=64)
pm = clifft.default_hir_pass_manager(overrides=[phase])
program = clifft.compile("H 0\nT 0\nM 0", hir_passes=pm)
```

Each override replaces the corresponding pass in its original position,
regardless of the order of `overrides`. The manager retains the supplied
instances, so pass statistics such as `phase.output_t_count` remain accessible
when `compile()` builds an ordinary plan. Duplicate pass types and passes
outside the default pipeline raise `ValueError`.

For other pass choices or ordering, build a custom pipeline:

```python
import clifft

pm = clifft.HirPassManager()
pm.add(clifft.PeepholeFusionPass())
pm.add(clifft.PhasePolynomialPass())
pm.add(clifft.RotationSimplificationPass())
pm.add(clifft.StatevectorSqueezePass())
pm.add(clifft.ActiveWidthSchedulePass())
```

Supply the manager as `hir_passes=pm` to `clifft.compile()` to replace the
defaults on the ordinary (sequential) plan. Omit any pass you want to disable,
or use `hir_passes=None` to skip ordinary-plan HIR optimization. Runtime-frame
and reconstructed plans start from the source circuit and manage their own
optimization, so `compile()` skips `hir_passes` when no ordinary plan is built.

The width estimates used by individual passes do not account for the
reductions a runtime frame can make across a commuting $T$ region. In the
staged API, `clifft.lower(hir, runtime_frame=True, hir_passes=pm)` tries the
passes on a copy and keeps the plan with the lower peak active width,
preferring the optimized plan on a tie. See
[Plan and prepare execution](../guide/compilation.md#plan-and-prepare-execution)
for the planning cost and ordinary lowering options. Both entry points reject
passes that change what the circuit samples. Apply those directly with
`pm.run(hir)` before lowering, as shown in
[Optimize the HIR](../guide/compilation.md#optimize-the-hir).

Optimization passes end at the HIR boundary; `SamplingPlan` is not a second
public pass pipeline. See [Software Architecture](../theory/architecture.md)
for the private planning and executable-preparation stages that follow.

## Trajectory Safety Metadata

Some workflows require measurements to remain in their original order,
including hidden measurements introduced by the compiler. In particular,
`clifft.noncomp.sample` may force the result of a hidden trace-out measurement
when it resumes a trapped transition. Moving another measurement across that
collapse can change quantum correlations.

The noncomputational trajectory driver uses only passes that are enabled by
default and preserve both measurement-record order and instrument prefixes.
Its HIR pipeline uses `PeepholeFusionPass` but omits
`PhasePolynomialPass`, `RotationSimplificationPass`, `StatevectorSqueezePass`
and `ActiveWidthSchedulePass`.

Record-order preservation is necessary but does not by itself make a
continuation compatible with an already-running executor. Trajectory passes
must also opt in to instrument-prefix stability: changing the circuit after an
instrument may not change optimized output through that instrument. The
runtime checks each recompiled prefix before resuming. For this reason,
the noncomputational trajectory driver uses a fixed internal
pipeline and does not currently accept custom pass managers. See
[Leakage and Loss](../guide/leakage-and-loss.md#trajectory-continuations)
for how continuations are compiled and resumed.

## Constraints from Measurement and Feedback

`PhasePolynomialPass` and `RotationSimplificationPass` recover fixed-sign
stabilizer constraints through measurement and feedback, including after earlier
non-Clifford work. Constraints in `SymbolicStabilizers` must hold for every
trajectory and the noiseless reference; `PhasePolynomialPass` can additionally
recover region-entry constraints from postselected single-record detectors
without readout noise when their measurements commute back to the region entry.
See [Optimization for Simulation](../theory/stabilizer-optimization.md) for the
analysis and reduction principles.

These are static rewrites shared by all shots. Unresolved affine signs do not
produce conditional rewrites or per-history specialization. To disable recovered
constraint rewrites, omit both passes from a custom `HirPassManager`, or use
`hir_passes=None` to disable all HIR optimization. Equivalent plans preserve
output distributions but do not guarantee historical fixed-seed samples.

---

## HIR Passes

{% for p in hir_passes %}
### {{ p['name'] }}

| | |
|---|---|
| **Kind** | HIR (pre-lowering) |
| **Default** | {{ '✅ Enabled' if p['default_enabled'] else '❌ Disabled' }} |
| **Preserves measurement-record order** | {{ 'Yes' if p['preserves_record_order'] else 'No' }} |
| **Preserves instrument prefix** | {{ 'Yes' if p['preserves_instrument_prefix'] else 'No' }} |
| **Python** | `clifft.{{ p['python_name'] }}()` |

{{ p['detail'] }}

{% if p['name'] == 'PhasePolynomialPass' %}
Pauli measurements, expectation-value probes, and classically controlled gates
can move before a phase prefix only when their conjugated axes remain
Paulis and all required constraints survive. Pauli noise can cross only when
its nonzero-probability channels commute with that prefix and preserve those
constraints. Forward constraints must hold on every trajectory and the noiseless
reference, so even probability-one noise discards affected constraints;
postselected noiseless measurements additionally supply forward and commuting
lookahead constraints on surviving trajectories (stopping before probes affected
by the prefix). Instruments clear all constraints. Use this pass only on
complete circuits with an all-zero input; prior scheduling across noise causes
it to skip the circuit.

`max_variables` is a hard ceiling on independent phase variables analyzed
together (default `128`, range `0` to `128`; zero disables the pass). Circuits
can have more physical qubits than this limit. Regions of up to 64 variables
use one machine word. Larger regions can use two words when wide search is
enabled. If expansion fails, the pass can still rewrite a prefix of up to
32 variables.

Both widths keep each XOR parity as one term. A linear phase directly gives
the replacement rotations. For a nonlinear phase, TOHPE searches up to 128
odd parity columns. Larger tables, and wide searches that cannot afford
TOHPE, retain their projected columns. The wide search tries the collected
basis first. If its T count exceeds the core rank, a basis derived from the
final Clifford tableau can improve it. It considers the first wide boundary,
linear prefixes at intervening observers, and the complete region.
When a reduced region reaches the final observer, the pass can omit the
rotations left after that observer.

`max_wide_work` (default `50000000`) bounds deterministic work units shared by
all wide attempts and both basis candidates in one pass. The units include
polynomial updates, charged row operations, and an allowance for synthesis.
Work units are not a wall-clock limit; their cost depends on the polynomial.
`max_wide_terms` (default `200000`) bounds the number of distinct parities in
each wide phase table. Setting either budget to zero (or setting
`max_variables <= 64`) disables the two-word path.
At the variable or parity limit, the pass finishes the collected prefix with
the work still available. Later regions can use the remaining work budget.
If work runs out, the pass keeps its best completed rewrite or falls back
to smaller regions.

Larger complete regions can uncover additional reductions, at extra compilation
cost. The pass rejects rewrites that increase T count
or estimated peak active width. At unchanged width, estimated sampling work must not
increase either. Actual sampling speedups depend on the complete optimization
pipeline. Equivalent rewrites preserve sampling distributions but can change
samples for a fixed random seed.

After a run, `input_t_count`, `output_t_count`, `blocks_reduced` and
`pauli_pullbacks` describe the accepted rewrite; `applied` reports acceptance.
`wide_attempts`, `wide_rewrites`, `wide_work`, and `wide_budget_exhausted` report
the optional search, including rejected candidates; `wide_rewrites` counts only
accepted rewrites. All counters reset on each run.
{% endif %}

{% if p['name'] == 'RotationSimplificationPass' %}
Run this pass on complete circuits before squeezing or scheduling. It skips
circuits whose noise has already been rescheduled.

Stabilizer constraints must hold for every measurement outcome and noise
trajectory, including the noiseless reference. Every nonrotation operation ends
a region; instruments discard the known stabilizers and postselection adds none.

| Option | Default | Meaning |
|---|---|---|
| `max_region_ops` | `256` | Maximum rotations retained in a region; range `0` to `4096`. Zero disables the pass. |
| `max_region_passes` | `8` | Maximum local retries without adding new rotations; range `1` to `64`. |

Rewrites must not increase the estimated peak active width or sampling work.
Equivalent rewrites preserve output distributions but can change samples for a
fixed seed.

After a run, `regions_examined` and `regions_capped` describe the attempted search.
`regions_reduced`, `rotations_removed` and `applied` describe the accepted rewrite.
{% endif %}

{% if p['name'] == 'ActiveWidthSchedulePass' %}
See [Compiling Circuits](../guide/compilation.md#active-width-scheduling) for
how the default pipeline bounds this pass and how to override or disable it.

| Option | Default | Meaning |
|---|---|---|
| `beam_width` | `8` | Positive number of partial schedules to retain. Larger beams explore more alternatives but do not guarantee better results. |
| `search_budget` | `16.0` | Search executions per HIR operation, capped at `max(65536, num_ops)` on large circuits, before switching to greedy continuation. `0` requests greedy continuation after the initial sweep; `None` disables budget-driven narrowing and the probe backstop. |
| `noise_transparent` | `True` | Allow crossings of Pauli noise, with symbolic sign correction. |
| `sink_neutral_rotations` | `True` | Delay width-neutral rotations where legal to reduce dense work and expose fusion opportunities. |
| `min_equal_width` | `13` | Minimum incumbent peak width at which equal-width schedules are accepted for lower estimated dense work. `0` accepts equal-width improvements at any width. |

With a finite `search_budget`, the search narrows to one retained candidate at
half the execution budget and switches to greedy continuation after the full
budget or a fixed classification-probe backstop. Ongoing sweeps and replays
finish, so the thresholds can be exceeded. Budgets must be finite and
nonnegative, or `None`.

After a run, `incumbent_peak` and `result_peak` report peak active width before
and after scheduling. `incumbent_dense_work` and `result_dense_work` estimate
work by summing $2^w$ over operations touching the active array at width $w$.
The pass accepts a lower peak even if that work estimate rises; neither metric
measures elapsed time or guarantees a globally optimal schedule.

`applied` reports whether the order changed. `swept_ops` counts search
executions, including discarded candidates and replays; `classification_probes`
counts checks for expanding operations. These counters exclude graph
construction and final analysis. For per-operation widths, use
[`clifft.active_width_trace`](python-api.md#clifft.active_width_trace).

On circuits with [conditioned gates](gates.md#conditioned-gates), the scheduler
can move commuting measurements and unconditioned rotations around conditioned
gates. Conditioned gates keep their relative order, and each follows the
operation that produces its control record. The scheduler treats a rotation
that can activate a dormant coordinate in the
[runtime Clifford frame](../theory/runtime-clifford-frame.md) as a possible
width increase.

`active_width_trace` and the pass statistics bound the active width of the HIR
order. A conditioned Clifford costs no dense width, so the analysis can keep
using the stabilizers from before the gate while subsequent operations commute
with it. For example, the analysis bounds repeated T teleportation on one
Steane block at width 2, one coordinate for the data and one for the next
magic state.

The [runtime-frame planner](../theory/runtime-clifford-frame.md#limitations-and-tradeoffs)
bounds the lowered actions separately. A plan's `peak_active_width` can exceed
the trace's peak for the same order. Reordering can also lower the HIR peak
while raising the plan bound. Pass the unmodified HIR to
`clifft.lower(hir, runtime_frame=True, hir_passes=pm)` to
[compare both plans](../guide/compilation.md#plan-and-prepare-execution).
Running `pm.run(hir)` first overwrites the original order.
{% endif %}

{% endfor %}
