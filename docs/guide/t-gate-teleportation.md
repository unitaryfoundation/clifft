# Tutorial: T Gate Teleportation with Classical Feed-Forward

Fault-tolerant quantum computers rely on error-correcting codes where logical
Clifford gates can often be applied qubit by qubit, while non-Clifford gates
such as $T$ cannot. To achieve universal computation, these architectures
prepare resource states called **magic states**—such as
$|T\rangle = T|+\rangle$, explored in the
[magic state cultivation tutorial](importance-sampling-tutorial.md)—and then
consume them to apply logical $T$ gates via **gate teleportation**.

Consuming a magic state requires **classical feed-forward**: measuring the
consumed ancilla tells the circuit whether the teleportation applied $T$ or
$T^\dagger$, and in the second case the circuit must conditionally apply an
$S$ gate. When the qubits are encoded in an error-correcting code, that
decision also has to survive noisy physical readouts by decoding the
measurement before applying the correction.

In this tutorial, you will:

- Build and compile a two-qubit $T$-gate teleportation circuit with a
  conditional `CS` gate and runtime Clifford frames.
- Check the post-measurement output state on both branches using `EXP_VAL`
  probes.
- Lift the protocol to two blocks of the `[[7, 1, 3]]` Steane code and trace
  how a single readout flip breaks raw parity feedback (`MPARITY`).
- Embed a syndrome lookup decoder inside the circuit (`CONTROL_TABLE`,
  `MCONTROL`) and compare failure rates under independent readout noise.

## Prerequisites

This tutorial requires only [Clifft](../getting-started/installation.md) and
NumPy:

<!--pytest.mark.skip-->
```bash
pip install clifft numpy
```

Run the Python blocks in order. All measurements, classical decoding, and
conditional corrections execute inside the compiled circuits.

## Physical T-gate teleportation

We begin on two physical qubits so the teleportation mechanism is clear before
we introduce an error-correcting code. Qubit `0` holds the magic state
$T|+\rangle$ and qubit `1` holds a data state $|\psi\rangle$. Applying a CNOT
**from the data qubit to the magic qubit** (`CX 1 0`) entangles the two as

$$
\mathrm{CX}_{1 \to 0}\bigl(T|+\rangle_0 |\psi\rangle_1\bigr)
= \frac{1}{\sqrt{2}}\bigl(|0\rangle_0 \, T|\psi\rangle_1 + e^{i\pi/4}|1\rangle_0 \, T^\dagger|\psi\rangle_1\bigr).
$$

Measuring qubit `0` in the $Z$ basis yields $m = 0$ or $m = 1$ with equal
probability:

- When $m = 0$, the data qubit already holds $T|\psi\rangle$.
- When $m = 1$, it holds $T^\dagger|\psi\rangle$ up to a global phase.

Because $S T^\dagger = T$, applying an $S$ gate to the data qubit whenever
$m = 1$ brings both branches to the same target state $T|\psi\rangle$. The
diagram below shows the full circuit for the input $|\psi\rangle = |+\rangle$.

![Qubit 1 controls a CNOT on qubit 0. The Z measurement of qubit 0 controls an S gate on qubit 1, leaving qubit 1 in T|+>.](images/t-gate-teleportation.svg)

In Clifft's circuit format, prefixing a unitary gate with `C` and placing a
measurement record before the target qubit defines a
[conditioned gate](../reference/gates.md#conditioned-gates). Here
`CS rec[-1] 1` reads the most recent measurement outcome and applies $S$ to
qubit `1` only when that bit is `1`.

```python
import clifft
import numpy as np

teleport = """
H 0 1
T 0
CX 1 0
M 0
"""
correction = "CS rec[-1] 1"
```

### Checking the output state in simulation

To verify that the correction works on both branches, we inspect the Bloch
vector of the data qubit for the input $|+\rangle$. On the Bloch sphere,
$T|+\rangle$ lies halfway between the positive $X$ and $Y$ axes, with
expectation values $\langle X \rangle = \langle Y \rangle = 1/\sqrt{2}$.
Because those two components already form a unit vector, they uniquely identify
the target state; for the uncorrected $m = 1$ branch $T^\dagger|+\rangle$, the
$Y$ component flips sign to $-1/\sqrt{2}$.

On hardware, we would have to estimate these expectations from repeated
projective measurements. In simulation,
[`EXP_VAL`](../reference/gates.md#expectation-value-probes) evaluates both
expectations on every shot without disturbing the state. Because `CS` is a
non-Pauli conditioned gate, we compile with `runtime_frame="auto"` to enable
[runtime Clifford frames](compilation.md#conditioned-gates).

<!--pytest-codeblocks:cont-->
```python
def run_physical(feedback):
    circuit = teleport + feedback + "\nEXP_VAL X1 Y1"
    program = clifft.compile(circuit, runtime_frame="auto")
    result = clifft.sample(program, shots=256, seed=42)
    m = result.measurements[:, 0]
    return result.exp_vals[m == 0], result.exp_vals[m == 1]

target = 1 / np.sqrt(2)
for feedback in ("", correction):
    m0, m1 = run_physical(feedback)
    print(feedback or "No correction", m0[0].round(3), m1[0].round(3))
    assert np.allclose(m0, [target, target])
    expected_y = target if feedback else -target
    assert np.allclose(m1, [target, expected_y])
```

Each pair gives $(\langle X\rangle, \langle Y\rangle)$ for the data qubit.

| Correction | $m=0$ | $m=1$ |
|---|---|---|
| None | (0.707, 0.707) | (0.707, -0.707) |
| `CS` | (0.707, 0.707) | (0.707, 0.707) |

Adding `CS rec[-1] 1` leaves the $m = 0$ branch untouched and rotates the
$m = 1$ branch into place, so every shot ends in $T|+\rangle$.
[Open this circuit in the Playground]({{ playground_url }}?code=BIAgDCCMBQAq7QMIA0oILIMQZRAJwFMBjAbQFpIBdKaAUWQAUB9ANQEEAZEZSEATRhA)
to inspect the runtime-frame HIR and toggle `CS rec[-1] 1` interactively.

## Teleporting a logical T gate

The two-qubit example above demonstrates $T$-gate teleportation on physical
qubits. In a fault-tolerant setting, both the magic state and the data qubit
are encoded in an error-correcting code, and the classical feed-forward
decision has to be computed from a block of physical measurements.

The **Steane code** is a `[[7, 1, 3]]` CSS code that encodes one logical qubit
into seven physical qubits and can correct any single-qubit error. It is a
convenient testbed for logical teleportation because every Clifford operation
we need is **transversal**, acting qubit by qubit across the code blocks. We
use qubits `0`–`6` for the encoded magic state and qubits `7`–`13` for the
encoded data qubit, so the logical CNOT becomes seven parallel `CX` gates
pairing each data qubit with its partner in the magic block (`CX 7 0 8 1 ...
13 6`).

<!--pytest-codeblocks:cont-->

???+ example "Encode both Steane blocks and apply the transversal CNOT"

    `encode(first)` maps the state on qubit `first` onto a seven-qubit Steane
    block with $Z$-stabilizer generators $Z_0 Z_1 Z_4 Z_5$, $Z_0 Z_2 Z_3 Z_5$,
    and $Z_3 Z_4 Z_5 Z_6$ (for `first = 0`). To isolate feed-forward readout
    errors, we prepare the physical states before encoding and treat state
    preparation and gates as noiseless.

    ```python
    def encode(first):
        a, b, c, d, e, f, g = range(first, first + 7)
        return f"""
        CX {a} {b} {a} {c}
        H {d} {e} {f}
        CX {e} {a} {e} {c} {e} {g}
        CX {f} {b} {f} {c} {f} {g}
        CX {d} {a} {d} {b} {d} {g}
        """

    blocks = f"""
    H 0
    T 0
    {encode(0)}
    H 7
    {encode(7)}
    CX 7 0 8 1 9 2 10 3 11 4 12 5 13 6
    """
    ```

Measuring the magic block in the $Z$ basis produces seven physical bits.
Because the logical $Z$ operator is $Z_L = Z^{\otimes 7}$, with perfect readout
the logical outcome $m$ is simply the **parity** (XOR) of those seven bits: we
skip the correction for an even number of ones and apply it for an odd number.

Two sign conventions matter when we translate the rest of the physical circuit
to the Steane code:

- **Correction.** Applying $S^\dagger$ to every qubit in a Steane block
  implements logical $S$ rather than $S^\dagger$. The computational basis
  states in $|0_L\rangle$ have Hamming weight 0 or 4 and acquire phase
  $(-i)^w = 1$, while those in $|1_L\rangle$ have weight 3 or 7 and acquire
  phase $(-i)^w = i$. We therefore apply `CS_DAG` to each of the seven data
  qubits.
- **Output check.** With $X_L = X^{\otimes 7}$ and $Z_L = Z^{\otimes 7}$, the
  logical $Y$ operator carries a minus sign: $Y_L = i X_L Z_L = -Y^{\otimes 7}$.
  We probe `Y7*Y8*Y9*Y10*Y11*Y12*Y13` in the circuit and negate that column in
  Python to recover $\langle Y_L \rangle$.

### Using raw parity as a baseline

As a first pass, [`MPARITY`](../reference/gates.md#computed-record-bits)
computes the XOR parity of the seven magic-block measurements and appends it to
the record as `rec[-1]`. Because each control in `CS_DAG` applies to one target
qubit, we repeat `rec[-1]` before each data qubit `7` through `13`.

To study readout noise cleanly, we give each of the seven magic-block readouts
a 1% chance of flipping (`M(0.01) 0 1 2 3 4 5 6`). Since these are the only
noise sites in the circuit, [`clifft.sample_k()`](importance-sampling.md) lets
us fix the exact number of readout flips $k$ in every shot. Starting with `k=0`
verifies that our encoded circuit reproduces the ideal two-qubit result:

<!--pytest-codeblocks:cont-->

=== "Python"

    ```python
    readout_error = 0.01

    def logical_teleportation(decoder, control):
        targets = " ".join(f"{control} {q}" for q in range(7, 14))
        circuit = f"""
        {blocks}
        M({readout_error}) 0 1 2 3 4 5 6
        {decoder}
        CS_DAG {targets}
        EXP_VAL X7*X8*X9*X10*X11*X12*X13 Y7*Y8*Y9*Y10*Y11*Y12*Y13
        """
        return clifft.compile(circuit, runtime_frame="auto")

    def logical_xy(result):
        x, minus_y = result.exp_vals.T
        return x, -minus_y

    readouts = "rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]"
    parity = logical_teleportation(f"MPARITY {readouts}", "rec[-1]")
    clean = clifft.sample_k(parity, shots=256, k=0, seed=42)
    np.testing.assert_allclose(logical_xy(clean), target)
    ```

=== "Generated circuit"

    ~~~stim
    H 0
    T 0
    CX 0 1 0 2
    H 3 4 5
    CX 4 0 4 2 4 6
    CX 5 1 5 2 5 6
    CX 3 0 3 1 3 6
    H 7
    CX 7 8 7 9
    H 10 11 12
    CX 11 7 11 9 11 13
    CX 12 8 12 9 12 13
    CX 10 7 10 8 10 13
    CX 7 0 8 1 9 2 10 3 11 4 12 5 13 6
    M(0.01) 0 1 2 3 4 5 6
    MPARITY rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
    CS_DAG rec[-1] 7 rec[-1] 8 rec[-1] 9 rec[-1] 10 rec[-1] 11 rec[-1] 12 rec[-1] 13
    EXP_VAL X7*X8*X9*X10*X11*X12*X13 Y7*Y8*Y9*Y10*Y11*Y12*Y13
    ~~~

With zero readout flips, both logical expectations equal $1/\sqrt{2}$ on every
shot, matching the physical $T|+\rangle$ state.

### Tracing a single readout flip

Now suppose a single measurement bit flips (`k=1`). For example, if the ideal
readout `0000000` suffers a flip on qubit `0` and reads `1000000`, the raw
parity changes from `0` to `1` and the circuit applies an unnecessary $S_L$.
Any single bit flip reverses the parity, causing the circuit to make the wrong
feed-forward choice on every single-fault shot.

The two possible mistakes flip the signs of different logical axes, which is
why we keep both probes:

| Parity | Mistake | Flips sign |
|---|---|---|
| $0 \to 1$ | Extra $S_L$ | $\langle X_L\rangle$ |
| $1 \to 0$ | Missing $S_L$ | $\langle Y_L\rangle$ |

Sampling at `k=1` confirms that every single-flip shot fails in one of these
two ways:

<!--pytest-codeblocks:cont-->
```python
flipped = clifft.sample_k(parity, shots=256, k=1, seed=43)
reported = flipped.measurements[:, 7]  # 7 readouts, then the parity bit
x, y = logical_xy(flipped)
np.testing.assert_array_equal(x < 0, reported == 1)
np.testing.assert_array_equal(y < 0, reported == 0)
```

## Decoding the readout inside the circuit

Raw parity fails because it ignores the redundancy built into the Steane code.
Every noiseless $Z$-basis readout `(a, b, c, d, e, f, g)` satisfies the three
$Z$-stabilizer parity checks of our encoder (`a ^ b ^ e ^ f`, `a ^ c ^ d ^ f`,
and `d ^ e ^ f ^ g`). Those three check bits form the **syndrome**: with
perfect readout it is `000`, while each of the seven possible single-bit flips
produces a distinct nonzero syndrome.

To fix single readout errors, we do not even need to identify which qubit
flipped—we only need to know whether a flip inverted the parity. Assuming at
most one flip, **reversing the raw parity whenever any check fails** recovers
the true logical measurement $m$. We write a small decoder that returns two
bits: the corrected decision followed by a flag indicating whether the syndrome
was nonzero.

<!--pytest-codeblocks:cont-->
```python
from itertools import product

def decode(bits):
    a, b, c, d, e, f, g = bits
    syndrome = (a ^ b ^ e ^ f, a ^ c ^ d ^ f, d ^ e ^ f ^ g)
    flag = int(any(syndrome))
    branch = (sum(bits) % 2) ^ flag
    return (branch << 1) | flag
```

Returning to our example `1000000`, the first two checks fail because both
include bit `a`. The syndrome is `110`, so `decode` flips the raw parity back
from `1` to `0` and sets the flag to `1`, returning binary `01`.

### Wiring the decoder into Clifft

`MPARITY` only computes XOR, whereas checking `any(syndrome)` requires an OR
across the check bits. To express that nonlinear logic inside the circuit, we
store the decoder's output for all $2^7 = 128$ possible seven-bit readouts in a
[`CONTROL_TABLE`](../reference/gates.md#computed-record-bits) and query it
during each shot with `MCONTROL`. `MCONTROL` treats the first listed readout as
the most significant bit, so `1000000` selects entry `64` and appends the two
result bits (`0` and `1`) to the measurement record.

<!--pytest-codeblocks:cont-->

=== "Python"

    ```python
    entries = ", ".join(str(decode(bits)) for bits in product((0, 1), repeat=7))
    lookup = f"""
    CONTROL_TABLE[steane]({entries})
    MCONTROL[steane](2) {readouts}
    DETECTOR rec[-1]
    """
    decoded = logical_teleportation(lookup, "rec[-2]")
    ```

=== "Generated circuit"

    ~~~stim
    H 0
    T 0
    CX 0 1 0 2
    H 3 4 5
    CX 4 0 4 2 4 6
    CX 5 1 5 2 5 6
    CX 3 0 3 1 3 6
    H 7
    CX 7 8 7 9
    H 10 11 12
    CX 11 7 11 9 11 13
    CX 12 8 12 9 12 13
    CX 10 7 10 8 10 13
    CX 7 0 8 1 9 2 10 3 11 4 12 5 13 6
    M(0.01) 0 1 2 3 4 5 6
    CONTROL_TABLE[steane](0, 1, 1, 3, 1, 3, 3, 1, 1, 3, 3, 1, 3, 1, 1, 0, 1, 3, 3, 1, 3, 1, 2, 3, 3, 2, 1, 3, 1, 3, 3, 1, 1, 3, 3, 1, 3, 2, 1, 3, 3, 1, 2, 3, 1, 3, 3, 1, 3, 1, 1, 0, 1, 3, 3, 1, 1, 3, 3, 1, 0, 1, 1, 3, 1, 3, 3, 2, 3, 1, 1, 3, 3, 1, 1, 3, 2, 3, 3, 1, 3, 1, 1, 3, 1, 0, 3, 1, 1, 3, 0, 1, 3, 1, 1, 3, 3, 1, 1, 3, 1, 3, 0, 1, 1, 0, 3, 1, 3, 1, 1, 3, 2, 3, 3, 1, 3, 1, 1, 3, 3, 1, 1, 3, 1, 3, 3, 2)
    MCONTROL[steane](2) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
    DETECTOR rec[-1]
    CS_DAG rec[-2] 7 rec[-2] 8 rec[-2] 9 rec[-2] 10 rec[-2] 11 rec[-2] 12 rec[-2] 13
    EXP_VAL X7*X8*X9*X10*X11*X12*X13 Y7*Y8*Y9*Y10*Y11*Y12*Y13
    ~~~

[Open the decoded Steane circuit in the Playground]({{ playground_url }}?code=BIAgDAUAKuEMIA1wgIzIEwVAZhAFhAFZ4kCx8R0KA2Eo1eqwkWxEXc3NXW0Adjp8QADhBCAnFlTkUaFJjayxqNOJWpsdeSNRU12lJsXkhKcqLMbByCyDVVLXNAW3NDLCAFkAFGAB0YCgAlMhoVLgEzKwA8gByUABK0QAyAPpQAIIAQskAogDaAM4ALgCmAIYAdqUAur4ANKiNKI3Yza0dTV1t7O29XS3gfT09g6ON6J09k93DnYNj850zi-2DM%2BP9m5uDYHNr%2B5t7A0tbE6erO8tT%2Bwunx1f9x6t3ZycHT327p4-TN7PvEZfH7LIJeOBxRIpIplKq1bzoEIAJ1KAGN8gBaPg1EAo9EY6g4vGYwhEtGYvBk-HYKmY9C0jEoGoQAAiuSguTgUGiCVx5MZzLgAGVUiyMgBxPn4%2BnKYkYmWiOUytRKnGWVXqDXaLWaXIIAAKqQAahlkiAEHwAFQIYTW8TWswOlAO9AO3AATSt7tt7vt7sd-ud-td-s0QA).

Here the decoded decision (`rec[-2]`) controls `CS_DAG`, while the syndrome
flag (`rec[-1]`) triggers a `DETECTOR` so we can observe how often the decoder
intervened. Unlike post-selection, we keep every shot—including those the
detector flags—because the decoder is correcting single-bit errors rather than
discarding them.

Checking `decoded` with `sample_k()` at `k=0` and `k=1` verifies that both
regimes recover the target logical state:

<!--pytest-codeblocks:cont-->
```python
shots = 256
for k in (0, 1):
    result = clifft.sample_k(decoded, shots=shots, k=k, seed=42 + k)
    assert np.all(result.detectors[:, 0] == k)
    np.testing.assert_allclose(logical_xy(result), target)
    print(f"k={k}  flagged shots = {result.detectors.sum()} / {shots}")
```

At `k=0`, the detector stays quiet on all 256 shots. At `k=1`, it fires on
every shot while $(\langle X_L \rangle, \langle Y_L \rangle)$ remains at
$(1/\sqrt{2}, 1/\sqrt{2})$. Two flips expose the distance-3 limit of this
decoder: they preserve the raw parity while producing a nonzero syndrome, so
the decoder reverses an already-correct decision.

## Comparing failure rates under independent readout noise

Finally, we switch from fixed fault counts (`sample_k()`) to full noisy
sampling with [`clifft.sample()`](simulation.md), where each of the seven
magic-block readouts flips independently with probability $p = 0.01$. Because
any wrong correction flips either $\langle X_L \rangle$ or $\langle Y_L \rangle$
negative, counting shots with `(x < 0) | (y < 0)` directly measures the failure
rate of each method.

<!--pytest-codeblocks:cont-->
```python
methods = [("Raw parity", parity), ("Decoded lookup", decoded)]
for name, program in methods:
    result = clifft.sample(program, shots=200_000, seed=42)
    x, y = logical_xy(result)
    wrong = (x < 0) | (y < 0)
    print(f"{name}: {wrong.mean():.2%}")
```

| Correction | Sampled | Exact |
|---|---:|---:|
| Raw parity | 6.63% | 6.59% |
| Decoded lookup | 0.21% | 0.20% |

At 1% independent readout error, decoding inside the circuit makes a wrong
correction **about 33 times less likely**. Raw parity fails on any odd number
of flips, so its failure rate scales as $7p$ for small $p$. Because the lookup
decoder corrects every single flip, pairs of flips dominate the remaining
failures, reducing the small-$p$ scaling to $\binom{7}{2}p^2 = 21p^2$.

<!--pytest-codeblocks:cont-->

??? example "Verify the exact failure probabilities"

    Because every noiseless readout has zero syndrome, only the flip pattern
    determines whether each method makes a mistake, so we can start from
    `0000000` and sum the probabilities of all 128 flip patterns that flip the
    chosen branch to `1`:

    ```python
    raw_rate = decoded_rate = 0.0
    for flips in product((0, 1), repeat=7):
        k = sum(flips)
        probability = readout_error**k * (1 - readout_error)**(7 - k)
        raw_rate += probability * (k % 2)
        decoded_rate += probability * (decode(flips) >> 1)

    print(f"Raw parity: {raw_rate:.2%}")
    print(f"Decoded lookup: {decoded_rate:.2%}")
    print(f"Reduction factor: {raw_rate / decoded_rate:.1f}")
    ```

## Further reading

- Xinlan Zhou, Debbie W. Leung, and Isaac L. Chuang,
  ["Methodology for quantum logic gate constructions"](https://arxiv.org/abs/quant-ph/0002039),
  *Phys. Rev. A* 62, 052316 (2000), on implementing gates by teleportation.
- Sergey Bravyi and Alexei Kitaev,
  ["Universal quantum computation with ideal Clifford gates and noisy ancillas"](https://arxiv.org/abs/quant-ph/0403025),
  *Phys. Rev. A* 71, 022316 (2005), on preparing and using magic states.
- Andrew M. Steane,
  ["Error Correcting Codes in Quantum Theory"](https://doi.org/10.1103/PhysRevLett.77.793),
  *Phys. Rev. Lett.* 77, 793 (1996), introducing the `[[7, 1, 3]]` Steane code.
