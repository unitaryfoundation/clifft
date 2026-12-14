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
pm.add(clifft.StatevectorSqueezePass())
```

Supply the manager as `hir_passes=pm` to `clifft.compile()` to replace the
defaults on the ordinary (sequential) plan. Omit any pass you want to disable,
or use `hir_passes=None` to skip ordinary-plan HIR optimization. Runtime-frame
and reconstructed plans start from the source circuit and manage their own
optimization, so `compile()` skips `hir_passes` when no ordinary plan is built.
`compile()` rejects passes that change the sampling distribution.

To choose the operation order or [change the circuit](../guide/compilation.md#optimize-the-hir),
run the manager on the traced HIR. `pm.run(hir)` updates it in place.
`clifft.lower()` plans that order without global reconstruction.

<!--pytest-codeblocks:cont-->

```python
hir = clifft.trace(clifft.parse("H 0 1 2\nM 0\nT 1\nCS rec[-1] 2\nT_DAG 1\nMX 1 2"))
pm.run(hir)
assert hir.num_t_gates == 0
program = clifft.lower(hir, runtime_frame=True)
```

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
default and preserve both measurement-record order and instrument prefixes (see
the per-pass tables below).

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
constraint rewrites on the ordinary plan, omit both passes from a custom
`HirPassManager` or use `hir_passes=None` to skip all HIR optimization on
that plan. Equivalent plans preserve output distributions but can change
samples for a fixed seed.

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
Run this pass on complete circuits initialized in $|0\rangle^{\otimes n}$ before
squeezing or scheduling; prior scheduling across noise causes it to skip the
circuit. Pauli measurements, expectation-value probes, and classically
controlled gates can move before a phase prefix only when their conjugated axes
remain Paulis and all required constraints survive. Pauli noise can cross only
when its nonzero-probability channels commute with that prefix and preserve
those constraints. Forward constraints must hold on every trajectory and the
noiseless reference, while postselected noiseless measurements can supply
additional constraints on surviving trajectories; instruments clear all
constraints. See
[Optimization for Simulation](../theory/stabilizer-optimization.md#simplifying-rotations)
for how phase-polynomial synthesis and wide-region basis selection work.

| Option | Default | Meaning |
|---|---|---|
| `max_variables` | `128` | Maximum independent phase variables analyzed together (range `0` to `128`; `0` disables the pass). Circuits can have more physical qubits than this limit. |
| `max_wide_work` | `50000000` | Deterministic work-unit budget shared across wide (>64-variable) region attempts in one pass (`0` or `max_variables <= 64` disables wide search). |
| `max_wide_terms` | `200000` | Maximum distinct XOR parities in a wide phase table (`0` disables wide search). |

When a region reaches a variable, parity, or work-unit cap, the pass finishes or
retains its best completed prefix rewrite and falls back to smaller regions if
needed. Larger regions can uncover cancellations across complete phase blocks at
extra compilation cost. The pass rejects rewrites that increase $T$ count or
estimated peak active width (or estimated sampling work at unchanged width).
Equivalent rewrites preserve sampling distributions while potentially changing
individual rows for a fixed seed.

After a run, `input_t_count`, `output_t_count`, `blocks_reduced`,
`pauli_pullbacks`, and `applied` describe the accepted rewrite. `wide_attempts`,
`wide_rewrites`, `wide_work`, and `wide_budget_exhausted` report wide-region
search activity (`wide_rewrites` counts accepted wide rewrites). All counters
reset on each run.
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
how to override or disable this pass in `clifft.compile()`.

| Option | Default | Meaning |
|---|---|---|
| `beam_width` | `8` | Positive number of partial schedules to retain. Larger beams explore more alternatives without guaranteeing a better schedule. |
| `search_budget` | `16.0` | Search executions per HIR operation (with a ceiling on large circuits) before switching to greedy continuation. `0` switches to greedy continuation after the initial sweep; `None` disables budget-driven narrowing and probe limits. |
| `noise_transparent` | `True` | Allow crossings of Pauli noise, with symbolic sign correction. |
| `sink_neutral_rotations` | `True` | Delay width-neutral rotations where legal to reduce dense work and expose fusion opportunities. |
| `min_equal_width` | `13` | Minimum incumbent peak width at which equal-width schedules are accepted for lower estimated dense work. `0` accepts equal-width improvements at any width. |

With a finite `search_budget`, the search narrows to one retained candidate at
half the budget and switches to greedy continuation once the execution or probe
limit is reached (ongoing sweeps finish first). Budgets must be finite and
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
gates while preserving the relative order of conditioned gates and keeping each
after its control record. Conditioned Cliffords add no dense width in
`active_width_trace` or pass statistics, whereas rotations that can activate a
dormant coordinate in the
[runtime Clifford frame](../theory/runtime-clifford-frame.md) count as possible
width increases. Because the
[runtime-frame planner](../theory/runtime-clifford-frame.md#limitations-and-tradeoffs)
bounds lowered frame actions separately, a lowered plan's `peak_active_width`
can exceed the HIR trace's peak; to
[compare orders](../guide/compilation.md#plan-and-prepare-execution), call
`clifft.lower(hir, runtime_frame=True)` before and after `pm.run(hir)`.
{% endif %}

{% endfor %}
