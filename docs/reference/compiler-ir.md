# Compiler IR Reference

This page documents two internal semantic representations used by the Clifft
compiler: the **Heisenberg IR** (HIR) produced by the front end and the
**Sampling Plan actions** produced by coordinate planning.

These names and text formats support inspection and debugging. They are not a
serialized program format, bytecode, or stable public ABI. User code should
compile circuits into a `Program` and use the public sampling and exact-query
APIs rather than depend on plan-action layout.

The same data powers the hover tooltips in the
[Playground]({{ playground_url }}).

!!! tip "Playground Tooltips"
    In the Playground, hover over any HIR keyword or plan-action name to see
    its description inline.

---

## HIR Operation Types

The Heisenberg IR is the intermediate representation produced by the front-end.
The front end absorbs unconditional Clifford gates into the offline Clifford
frame $U_C$. [Record-controlled gates](gates.md#conditioned-gates) remain
explicit in the HIR, alongside rotations, measurements, noise, and output
metadata.

{% for cat in hir_categories %}
### {{ cat }}

{% for op in hir_by_category[cat] %}
{% for display_name in op.get('display', [op['name']]) %}
#### `{{ display_name }}`
{% endfor %}

**{{ op['summary'] }}**

{{ op['detail'] }}

{% endfor %}
{% endfor %}

---

## Sampling Plan Actions

The planner compiles optimized HIR into a target-independent `SamplingPlan`: a
fixed sequence of semantic actions in which static Cliffords have been absorbed
and every stochastic event appears as a Boolean **symbol**. Plans compiled with
a [runtime Clifford frame](../theory/runtime-clifford-frame.md) also emit frame
actions over a bounded subset of coordinates (listed under
[Semantic action types](#semantic-action-types) below). The Playground's
Sampling Plan panel displays this representation. Before repeated sampling,
Clifft prepares a target-specific `ExecutablePlan` containing the compact
descriptors, dependency tables, fused actions, and kernel selections consumed by
the executor.

See [Software Architecture](../theory/architecture.md) for the responsibilities
of HIR, `SamplingPlan`, `ExecutablePlan`, and the executor.

### Reading a plan line

```
w1->0 MEASURE_ACTIVE Z0 pivot=0 branch=s3 outcome=s0^s1^s3 record=r0 passes=2
```

* **`w<k>` / `w<k>-><k'>`** — the active width before (and, when it changes,
  after) the action. The dense coefficient state holds $2^k$ amplitudes for
  the currently active stabilizer coordinates. Once a runtime Clifford frame is
  active, `w<k>` is an upper bound on the active width across shots.
* **Pauli products** such as `Z0` or `X0*Z1` are written over **stabilizer
  coordinates, not physical qubits**—specifically, active stabilizer
  coordinates on static actions, or frame coordinates on runtime-frame actions.
  The planner's coordinate frame tracks the mapping between physical qubits and
  those packed coordinates.
* **Affine expressions** such as `1^s0^s3` are XORs of Boolean symbols, with
  a leading `1` for the affine constant. Symbols are sampled noise outcomes,
  measurement branches, or derived parities. The Playground's compact view
  truncates long expressions and reports the omitted count as `...(+N)`.
* **Typed ids** name output slots: `r` measurement records, `d` detectors,
  `o` observables, `v` expectation values, and `s` symbols.
* **`passes=<n>`** estimates full traversals of the dense coefficient state
  before executable preparation combines or specializes operations. It is a
  diagnostic cost estimate, not an execution ABI or a guarantee of the final
  kernel count; actions without it require no dense-state traversal on their
  own.

### Semantic action types

{% for cat in plan_categories %}
#### {{ cat }}

{% for op in plan_by_category[cat] %}
##### `{{ op['name'] }}`

**{{ op['summary'] }}**

{{ op['detail'] }}

**Operands:** `{{ op['operands'] }}`

{% endfor %}
{% endfor %}
