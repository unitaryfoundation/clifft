# Supported Gates

Clifft parses [Stim circuit format](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md) and supports nearly all Stim gates, plus non-Clifford extensions.

## Pauli Gates

| Gate | Notes |
|------|-------|
| `X`  | Pauli X |
| `Y`  | Pauli Y |
| `Z`  | Pauli Z |

Clifft absorbs unconditional Pauli gates at compile time. For Pauli feedback
from a measurement record, see [Conditioned Gates](#conditioned-gates).

## Single-Qubit Clifford Gates

| Gate | Notes |
|------|-------|
| `H` | Hadamard (alias: `H_XZ`) |
| `S` | Phase gate (alias: `SQRT_Z`) |
| `S_DAG` | Inverse phase gate (alias: `SQRT_Z_DAG`) |
| `SQRT_X`, `SQRT_X_DAG` | Square root of X and inverse |
| `SQRT_Y`, `SQRT_Y_DAG` | Square root of Y and inverse |
| `H_XY`, `H_NXY` | Hadamard variants in X,Y plane |
| `H_YZ`, `H_NYZ` | Hadamard variants in Y,Z plane |
| `H_NXZ` | Hadamard variant swapping -X and +Z axes |
| `C_XYZ`, `C_ZYX`, `C_NXYZ`, `C_NZYX`, `C_XNYZ`, `C_XYNZ`, `C_ZNYX`, `C_ZYNX` | Period-3 Clifford rotations |

Unconditional single-qubit Cliffords update the Clifford frame $U_C$ at
compile time and have zero runtime cost. See [Conditioned Gates](#conditioned-gates)
for gates controlled by a measurement record.

## Pauli-Product Clifford Gates

| Gate | Syntax | Notes |
|------|--------|-------|
| `SPP` | `SPP X0*Y1*Z2` | Generalized `S` gate over a Pauli product |
| `SPP_DAG` | `SPP_DAG X0*Y1*Z2` | Inverse generalized `S` gate |

These gates accept the same product syntax as `MPP`, including multiple
whitespace-separated products in one instruction. Prefixing a Pauli term with
`!` negates the product and reverses the corresponding phase gate. A qubit may
appear only once in each product, which is stricter than Stim for some
syntactically valid Hermitian products.

The frontend absorbs `SPP` and `SPP_DAG` into the Clifford frame during
tracing, so they have no runtime cost. `SPP Z0` and `S 0` represent the same
projective Clifford operation.

## Non-Clifford Extensions

Clifft extends Stim with discrete and arbitrary-angle non-Clifford gates.
These operations can add active stabilizer coordinates and expand the active
statevector.

### T Gates

| Gate | Notes |
|------|-------|
| `T` | $\pi/8$ gate |
| `T_DAG` | Inverse $\pi/8$ gate |

### Pauli-Product Phase Gates

| Gate | Syntax | Notes |
|------|--------|-------|
| `TPP` | `TPP X0*Y1*Z2` | Generalized `T` gate over a Pauli product |
| `TPP_DAG` | `TPP_DAG X0*Y1*Z2` | Inverse generalized `T` gate |

These gates accept the same product syntax as `MPP`, including multiple
whitespace-separated products in one instruction. Prefixing a Pauli term with
`!` negates the product and reverses the corresponding phase gate. A qubit may
appear only once in each product, which is stricter than Stim for some
syntactically valid Hermitian products.

`TPP` and `TPP_DAG` emit one generalized T operation per product. `TPP Z0`
and `T 0` represent the same projective operation.

### Rewrite Gates

These gate names are accepted by the parser as fixed rewrite rules into
Clifft-native gates. They are rewritten during parsing and do not appear as
distinct frontend, planner, or executor gate types.

| Gate | Syntax | Notes |
|------|--------|-------|
| `CH` | `CH c t` | Controlled-Hadamard; rewritten to `R_Y(0.25) t; CX c t; R_Y(-0.25) t` |
| `CCZ` | `CCZ a b c` | Controlled-controlled-Z; rewritten to 7 `T`/`T_DAG` gates and 6 `CX` gates |
| `CCX` | `CCX a b t` | Toffoli gate; rewritten as `H t; CCZ a b t; H t` |

When the first target of a group is a measurement record (`rec[-k]`), `CH`,
`CCZ`, and `CCX` instead parse as
[conditioned gates](#conditioned-gates) (`H`, `CZ`, and `CX` conditioned on that
record); use `CCH`, `CCCZ`, and `CCCX` to condition `CH`, `CCZ`, and `CCX` on a
measurement record.

### Continuous Rotations

Clifft extends the Stim gate set with arbitrary-angle rotation gates. All angle
parameters are in **half-turns** (multiply by pi to get radians).

#### Single-Qubit Rotations

| Gate | Syntax | Notes |
|------|--------|-------|
| `R_X` | `R_X(alpha) target` | Rotation about X axis by `alpha * pi` radians |
| `R_Y` | `R_Y(alpha) target` | Rotation about Y axis by `alpha * pi` radians |
| `R_Z` | `R_Z(alpha) target` | Rotation about Z axis by `alpha * pi` radians |
| `U3`  | `U3(theta,phi,lambda) target` | General SU(2) gate = `R_Z(phi) R_Y(theta) R_Z(lambda)` |
| `U`   | `U(theta,phi,lambda) target` | Alias for `U3` |

Clifft rounds angles within `1e-12` half-turns of a multiple of `0.5` to that
exact Clifford rotation. It uses the same rounding rule around `0.25` (a T
rotation about the specified Pauli axis) and `-0.25` (its inverse). These angles
repeat every two half-turns. For example, `R_Z(1.75) 0` is equivalent to
`T_DAG 0` because `1.75` is one full turn past `-0.25`.

The same rounding applies to each angle in `U3` and to rotations controlled by
a measurement, for any `runtime_frame` setting. It removes small numerical
errors from circuit generation. It also removes an intentional overrotation
within the tolerance.

!!! note "Name conflicts with Stim"
    Clifft uses `R_X`, `R_Y`, `R_Z` (with underscores) to avoid collision with
    Stim's `RX` / `RY` reset-in-basis instructions.

#### Two-Qubit Pauli Rotations

| Gate | Syntax | Notes |
|------|--------|-------|
| `R_XX` | `R_XX(alpha) q0 q1` | `exp(-i * alpha * pi/2 * XX)` |
| `R_YY` | `R_YY(alpha) q0 q1` | `exp(-i * alpha * pi/2 * YY)` |
| `R_ZZ` | `R_ZZ(alpha) q0 q1` | `exp(-i * alpha * pi/2 * ZZ)` |

Duplicate target qubits (e.g. `R_XX(0.5) 3 3`) are rejected at parse time.

#### Multi-Qubit Pauli Rotation

| Gate | Syntax | Notes |
|------|--------|-------|
| `R_PAULI` | `R_PAULI(alpha) X0*Y1*Z2` | Arbitrary Pauli product rotation |

Each instruction accepts one Pauli product (e.g. `X0*Y1*Z2`). Prefixing a factor
with `!` negates it: `R_PAULI(0.3) !X0*Y1` is equivalent to
`R_PAULI(-0.3) X0*Y1`. An even number of inverted factors cancels the sign.

Two- and multi-qubit rotations follow the same rounding rule. For example,
`R_ZZ(0.5) 0 1` is equivalent to `SQRT_ZZ 0 1`, and `R_ZZ(1) 0 1` applies
`Z` to both qubits up to global phase. Clifft absorbs both Clifford rotations
into the Clifford frame during tracing. When the compiler combines rotations
about the same axis, it rounds their total angle using the same rule.

## Two-Qubit Clifford Gates

| Gate | Notes |
|------|-------|
| `CX` / `CNOT` / `ZCX` | Controlled-X |
| `CY` / `ZCY` | Controlled-Y |
| `CZ` / `ZCZ` | Controlled-Z |
| `SWAP` | Qubit swap |
| `ISWAP`, `ISWAP_DAG` | Imaginary swap and inverse |
| `CXSWAP`, `SWAPCX` | CX+SWAP composites |
| `CZSWAP` | CZ+SWAP composite (alias: `SWAPCZ`) |
| `SQRT_XX`, `SQRT_XX_DAG` | Square root of XX and inverse |
| `SQRT_YY`, `SQRT_YY_DAG` | Square root of YY and inverse |
| `SQRT_ZZ`, `SQRT_ZZ_DAG` | Square root of ZZ and inverse |
| `XCX`, `XCY`, `XCZ` | X-controlled gates |
| `YCX`, `YCY`, `YCZ` | Y-controlled gates |

Clifft also absorbs unconditional two-qubit Cliffords at compile time.

## Conditioned Gates

Protocols such as gate teleportation, teleported small-angle rotations, and
transversal corrections need to apply a unitary gate conditioned on an earlier
measurement outcome. Prefixing any non-identity unitary gate name (or alias)
with `C` and placing a measurement record first in each target group applies
that gate when the referenced record bit is 1:

| Gate | Syntax | Notes |
|------|--------|-------|
| `CX`, `CY`, `CZ` | `CX rec[-k] q` | Single-qubit Pauli feedback (`CNOT`, `ZCX`, `ZCY`, `ZCZ` aliases supported) |
| `CS`, `CS_DAG` | `CS rec[-k] q` | Conditioned `S` or `S_DAG` phase gate |
| `CH` | `CH rec[-k] q` | Conditioned Hadamard (`CSQRT_X_DAG` and all other single-qubit Cliffords follow this pattern) |
| `CCZ`, `CCX`, `CSWAP` | `CCZ rec[-k] q0 q1` | Conditioned two-qubit `CZ`, `CX`, or `SWAP` (all two-qubit Cliffords follow this pattern) |
| `CSPP`, `CSPP_DAG` | `CSPP rec[-k] P` | Conditioned Clifford Pauli-product phase gate (`P` uses `SPP` product syntax, e.g. `Z0*Z1*Z2`) |
| `CT`, `CT_DAG` | `CT rec[-k] q` | Conditioned `T` or `T_DAG` gate |
| `CTPP`, `CTPP_DAG` | `CTPP rec[-k] P` | Conditioned Pauli-product $\pi/8$ rotation (`P` uses `TPP` product syntax, e.g. `X0*!Y1`) |
| `CR_X`, `CR_Y`, `CR_Z` | `CR_Z(alpha) rec[-k] q` | Conditioned single-qubit rotation by `alpha * pi` radians |
| `CU3`, `CU` | `CU3(theta,phi,lambda) rec[-k] q` | Conditioned general `SU(2)` rotation |
| `CR_XX`, `CR_YY`, `CR_ZZ` | `CR_ZZ(alpha) rec[-k] q0 q1` | Conditioned two-qubit Ising rotation (`CRXX`, `CRYY`, `CRZZ` aliases supported) |
| `CR_PAULI` | `CR_PAULI(alpha) rec[-k] P` | Conditioned multi-qubit Pauli-product rotation (`P` uses `MPP` product syntax, e.g. `X0*Z1`) |
| `CCH`, `CCCZ`, `CCCX` | `CCCZ rec[-k] a b c` | Record-conditioned `CH` (triples `rec[-k] c t`), `CCZ`, or `CCX` (quadruples `rec[-k] a b c`) |

Target and control rules:

- **Supported base gates:** Every non-identity unitary gate in Clifft has a
  conditioned form: all single- and two-qubit Cliffords, `SPP`/`SPP_DAG`,
  `T`/`T_DAG`, `TPP`/`TPP_DAG`, continuous rotations (`R_X`, `R_Y`, `R_Z`,
  `U3`/`U`, `R_XX`/`RXX`, `R_YY`/`RYY`, `R_ZZ`/`RZZ`, `R_PAULI`), and rewrite
  gates (`CH`, `CCZ`, `CCX`). Identity gates (`I`, `II`, `I_ERROR`) have no
  conditioned form.
- **Target groups:** Each target group consists of one record target followed by
  the base gate's targets (`CR_PAULI` takes pairs `rec[-k] P` like `CSPP` and
  `CTPP`). Repeat the record to condition multiple operations on one line:
  `CT rec[-1] 0 rec[-1] 1` or `CR_Z(0.2) rec[-1] 0 !rec[-1] 1`.
- **Inverted controls:** `!rec[-k]` applies the gate when the record bit is 0.
- **Readout noise:** Conditions read the recorded measurement bit after any
  `READOUT_NOISE` applied to that record.
- **Single classical control:** A gate accepts one controlling record per group.
  To condition on the parity or a decoded function of multiple outcomes, compute
  record bits first with [`MPARITY` or `MCONTROL`](#computed-record-bits).
- **Qubit controls and `CZ` symmetry:** When the first target of a group is a
  qubit, only `CX`, `CY`, `CZ`, `CH`, `CCX`, and `CCZ` are valid (retaining their
  standard qubit-controlled definitions); instructions such as `CS 0 1`,
  `CT 0 1`, or `CR_Z(0.2) 0 1` are rejected. Prefix those rewrite gates again
  (`CCH rec[-k] c t`, `CCCX rec[-k] a b t`, `CCCZ rec[-k] a b c`) to condition
  them on a record. Because `CZ` is symmetric, `CZ q rec[-k]` is equivalent to
  `CZ rec[-k] q`, and `CZ rec[-a] rec[-b]` on distinct records is a no-op
  (contributing only an unobservable global phase on that classical branch).

Conditioned Pauli gates (`CX`, `CY`, `CZ` with a record control) compile as
symbolic Pauli feedback. For all other conditioned gates, enable
[runtime Clifford frame planning](../guide/compilation.md#conditioned-gates)
with `runtime_frame=True` or `runtime_frame="auto"`.

```
H 0 1
R_Z(0.15) 0         # prepare R_Z(theta)|+> resource state on qubit 0
CX 1 0
M 0                 # leaves R_Z(+theta) or R_Z(-theta) on qubit 1
CR_Z(0.30) rec[-1] 1  # R_Z(2*theta) correction when rec[-1] == 1
```

During parsing, conditioned Clifford gates lower into `CSPP`/`CSPP_DAG` quarter
turns and Pauli feedback under the same record (for example, `CS rec[-1] 0`
lowers to `CSPP rec[-1] Z0`, and `CH rec[-1] 0` lowers to `CSPP rec[-1] Y0`
followed by `CX rec[-1] 0`). Conditioned non-Clifford gates lower into
`CR_PAULI` rotations under the controlling record (plus `CCX` quarter turns for
`CCH`).

Conditioned rotations use the same [angle rounding rule](#continuous-rotations)
as ordinary rotations. For example, in `CR_Z(0.2500000000009) rec[-1] 0`,
the angle rounds to exactly `0.25` half-turns. If the last recorded bit is 1,
Clifft applies `T` to qubit 0. If the bit is 0, it skips the gate.

This `C`-prefixed syntax follows [Magna](../acknowledgments.md#magna). Upstream
Stim accepts `CX`, `CY`, and `CZ` with uninverted `rec[-k]` controls and rejects
all other conditioned forms, `MPARITY`, `CONTROL_TABLE`, and `MCONTROL` as
unknown instructions rather than silently ignoring them.

### Computed Record Bits

When a correction depends on multiple measurements—such as a logical readout
parity or a syndrome-decoded correction—`MPARITY` and `CONTROL_TABLE` /
`MCONTROL` derive new classical record bits from earlier `rec[-k]` entries.
The [T gate teleportation tutorial](../guide/t-gate-teleportation.md)
compares both approaches on a Steane block with a readout error.

`MPARITY` computes the XOR parity of the listed `rec[-k]` targets and appends
one bit to the measurement record:

```
M 7 8 9
MPARITY rec[-3] rec[-2] rec[-1]    # appends parity as a fourth record bit
CS rec[-1] 0                       # applies S when the parity is 1
```

For nonlinear classical functions such as small-code syndrome lookup tables,
`CONTROL_TABLE[name](e_0, ..., e_{2^n - 1})` defines a named table of $2^n$
unsigned 32-bit integer entries ($1 \le n \le 16$), and `MCONTROL[name](m)`
reads $n$ `rec[-k]` inputs and appends $m$ record bits ($1 \le m \le 32$; `(m)`
is optional and defaults to `1`):

```
CONTROL_TABLE[decode](0, 1, 1, 3, 2, 0, 2, 1)
M 7 8 9
MCONTROL[decode](2) rec[-3] rec[-2] rec[-1]
CS rec[-2] 0                       # most significant bit of the 2-bit entry
CX rec[-1] 1                       # least significant bit of the 2-bit entry
```

Table and lookup rules:

- **Big-endian bit order:** `MCONTROL` reads its $n$ input bits left to right as
  a binary index in $[0, 2^n - 1]$ (`rec[-3]` is the $2^{n-1}$ bit above) and
  appends the selected entry's $m$ bits most significant bit first, so the
  appended records read in record order equal the entry.
- **Definition and call validation:** Each `CONTROL_TABLE[name]` name must be
  defined once before its `MCONTROL[name]` calls; one table can be called
  multiple times, including inside `REPEAT` blocks. A call fails during tracing
  if `name` is unbound, if the target count differs from $n$, or if any entry in
  the table requires more than $m$ bits ($\ge 2^m$).
- **Inverted inputs and record behavior:** Prefixing an input target with `!`
  inverts that bit before computing the parity or table index. Computed bits
  increment `num_measurements`, appear in sampled measurement arrays, and can be
  referenced by `DETECTOR`, `OBSERVABLE_INCLUDE`, `READOUT_NOISE`, conditioned
  gates, or later `MPARITY` and `MCONTROL` instructions. In
  `record_probabilities()`, any bitstring that disagrees with a computed slot
  has probability zero. Neither `MPARITY` nor `MCONTROL` accepts an inline
  probability parameter; apply `READOUT_NOISE` to the resulting records if
  classical bit-flip noise is needed.

## Measurements and Resets

| Instruction | Notes |
|-------------|-------|
| `M` / `MZ` | Z-basis measurement |
| `MX` | X-basis measurement |
| `MY` | Y-basis measurement |
| `MR` / `MRZ` | Measure + reset (Z-basis) |
| `MRX` | Measure + reset (X-basis) |
| `MRY` | Measure + reset (Y-basis) |
| `R` / `RZ` | Reset to $\|0\rangle$ |
| `RX` | Reset to $\|+\rangle$ |
| `RY` | Reset to $\|{+i}\rangle$ |

## Multi-Qubit Measurements

| Instruction | Notes |
|-------------|-------|
| `MPP` | Multi-Pauli product measurement |
| `MXX` | Pair XX measurement (desugared to MPP) |
| `MYY` | Pair YY measurement (desugared to MPP) |
| `MZZ` | Pair ZZ measurement (desugared to MPP) |

## Noise Channels

| Instruction | Notes |
|-------------|-------|
| `DEPOLARIZE1(p)` | Single-qubit depolarizing noise |
| `DEPOLARIZE2(p)` | Two-qubit depolarizing noise |
| `DEPOLARIZE3(p)` | Three-qubit depolarizing noise over triples of targets |
| `X_ERROR(p)` | Single-qubit X error |
| `Y_ERROR(p)` | Single-qubit Y error |
| `Z_ERROR(p)` | Single-qubit Z error |
| `PAULI_CHANNEL_1(px,py,pz)` | General single-qubit Pauli channel |
| `PAULI_CHANNEL_2(...)` | General two-qubit Pauli channel (15 params) |
| `PAULI_CHANNEL_3(...)` | General three-qubit Pauli channel (63 params) |
| `CORRELATED_ERROR(p)` / `E(p)` | Correlated Pauli product error |
| `ELSE_CORRELATED_ERROR(p)` | Else-branch in a correlated-error chain |
| `READOUT_NOISE(p01[, p10])` | Classical bit-flip on a measurement record (`rec[-k]` targets) |

`READOUT_NOISE` flips already-recorded bits rather than acting on a qubit,
so its targets are measurement-record references. With one argument the
flip is symmetric; with two, a recorded 0 flips with probability `p01` and
a recorded 1 with probability `p10`. Record targets do not take the `!`
inversion marker — swap the two probabilities instead. Noisy measurements
(e.g., `M(0.01) 0`) are parser shorthand for a clean measurement followed
by `READOUT_NOISE(0.01) rec[-1]`.

`DEPOLARIZE3(p) a b c` applies one of the 63 non-identity Pauli products on
`a,b,c` with probability `p/63` each, and identity with probability `1-p`.
`PAULI_CHANNEL_3` uses the same lexicographic Pauli order as
`PAULI_CHANNEL_2`, extended to three qubits: `IIX`, `IIY`, `IIZ`, `IXI`,
`IXX`, ..., `ZZZ`.

`CORRELATED_ERROR(p) X0 Z1` applies the listed Pauli product with probability
`p`. Pauli terms may be whitespace-separated or combined with `*`; all Pauli
targets on the instruction form one product. Repeated terms on the same qubit
multiply modulo Pauli phase, so `E(1) X0 Z0` is equivalent to a Y error and
`E(1) X0 X0` is an identity event.

`ELSE_CORRELATED_ERROR(p)` must immediately follow `CORRELATED_ERROR` or another
`ELSE_CORRELATED_ERROR`. Its `p` is conditional on no earlier link in the chain
firing. Clifft lowers each contiguous chain to one noise site with absolute
channel probabilities.

### Leakage and Loss Annotations

| Instruction | Notes |
|-------------|-------|
| `LEAKAGE(p)` | Moves `g` to `leak_g` and `e` to `leak_e` with probability `p`; other levels are unchanged |
| `LOSS(p)` | Loses each target with probability `p`, from any occupied level |
| `LEAKAGE_INTERACTION(px, py, pz, p)` | Conditional Pauli noise followed by leakage with probability `p` on the computational partner of a leaked source |
| `LOSS_INTERACTION(px, py, pz)` | Conditional Pauli noise on the computational partner of a lost source |
| `LEVEL_TRANSITION[name]` | Fires the model's named transition matrix on each target |
| `HERALD_LEAKAGE_EVENT` | Records 1 for `leak_g` or `leak_e`, otherwise 0 |
| `HERALD_LOSS_EVENT` | Records 1 for `lost`, otherwise 0 |

These instructions are recognized only by the leakage/loss sampler — `clifft.compile()`
rejects them and points to `clifft.noncomp.sample()`. See the
[Leakage and Loss guide](../guide/leakage-and-loss.md).

Interaction annotations take ordered `source partner` pairs of distinct plain
qubit targets. All three or four arguments are required. The Pauli probabilities
are mutually exclusive, finite, nonnegative, and sum to at most one; spreading
has its own finite probability in `[0, 1]`. An unmet status condition makes the
annotation a no-op. Multiple pairs execute in written order. Interactions add
no record slots and apply Pauli noise before source-preserving leakage.

Model-generated interactions execute before a physical gate's automatic
level-transition hooks. Explicit interactions execute at their own expanded
circuit positions and compose with model-generated effects. See
[Partner Interactions](../guide/partner-interactions.md) for defaults,
overrides, examples, and the ordering nuance when mixing annotations and hooks.

Status heralds take no arguments and append one ordinary record bit per plain
qubit target without changing its quantum state or status. See
[nondestructive status checks](../guide/leakage-and-loss.md#nondestructive-status-checks)
for usage and readout noise.

## Identity Gates

| Gate | Notes |
|------|-------|
| `I` | Single-qubit identity (parsed but not emitted) |
| `II` | Two-qubit identity (parsed but not emitted) |
| `I_ERROR` | Single-qubit identity error (no-op) |
| `II_ERROR` | Two-qubit identity error (no-op) |

These are accepted for compatibility with Stim circuits but have no effect.

## Annotations and Control Flow

| Instruction | Notes |
|-------------|-------|
| `REPEAT N { ... }` | Loop (unrolled at parse time) |
| `DETECTOR` | QEC detector declaration |
| `OBSERVABLE_INCLUDE` | Observable accumulator over measurement records |
| `MPAD` | Measurement-record padding with literal 0/1 bits |
| `MPARITY` | [Computed parity bit](#computed-record-bits) over earlier `rec[-k]` entries |
| `CONTROL_TABLE` | Named $2^n$-entry integer [lookup table](#computed-record-bits) for `MCONTROL` |
| `MCONTROL` | [Computed lookup bits](#computed-record-bits) from a `CONTROL_TABLE` |
| `TICK` | Timing layer marker |
| `QUBIT_COORDS` | Coordinate annotation (discarded) |
| `SHIFT_COORDS` | Coordinate shift (discarded) |

`OBSERVABLE_INCLUDE` currently supports `rec[-k]` measurement-record targets.
Stim also permits Pauli-term targets on `OBSERVABLE_INCLUDE`, which Clifft does
not currently parse.

`MPAD(p)` is accepted; the optional probability noisily flips the padded
measurement-record bits.

## Expectation Value Probes

| Instruction | Syntax | Notes |
|-------------|--------|-------|
| `EXP_VAL` | `EXP_VAL X0*Y1*Z2` | Non-destructive expectation value probe |

`EXP_VAL` evaluates the expectation value of one or more Pauli products at the
exact point in the circuit where it appears. It uses the same Pauli product
syntax as `MPP` — multiple whitespace-separated products per instruction are
supported, each producing one `float64` result in `[-1, 1]`.

```
H 0
EXP_VAL X0          # single Pauli: <X> on qubit 0
EXP_VAL X0*Y1*Z2    # multi-qubit product
EXP_VAL X0*X1 Z0*Z1 # two products in one instruction
```

Results are available via `SampleResult.exp_vals` (shape `(shots, num_exp_vals)`).


## Not Yet Supported

| Gate | Category | Reason |
|------|----------|--------|
| `HERALDED_ERASE` | Noise | Heralded erasure not modeled |
| `HERALDED_PAULI_CHANNEL_1` | Noise | Heralded channel not modeled |
