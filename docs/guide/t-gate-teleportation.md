# Tutorial: T Gate Teleportation with Classical Feed-Forward

Fault-tolerant quantum computers rely on error-correcting codes where Clifford
gates can be applied directly, often qubit-by-qubit, while non-Clifford gates
such as $T$ cannot. To achieve universal computation, these architectures
prepare special resource states called **magic states**—such as
$|T\rangle = T|+\rangle$—offline through protocols like magic state
distillation or [cultivation](importance-sampling-tutorial.md), and then
consume them to apply logical $T$ gates via **gate teleportation** (Zhou,
Leung, and Chuang,
["Methodology for quantum logic gate constructions"](https://arxiv.org/abs/quant-ph/0002039),
*Phys. Rev. A* 62, 052316, 2000; Bravyi and Kitaev,
["Universal quantum computation with ideal Clifford gates and noisy ancillas"](https://arxiv.org/abs/quant-ph/0403025),
*Phys. Rev. A* 71, 022316, 2005).

Preparing a magic state is only half of the workflow. Consuming one in a
computation requires **classical feed-forward**: measuring the ancilla tells
the circuit whether the teleportation applied $T$ or $T^\dagger$, and in the
second case the circuit must conditionally apply an $S$ gate to finish the
operation. When the qubits are encoded in an error-correcting code, that
decision also has to survive noisy physical readouts by decoding the
measurement before applying the correction.

In this tutorial, you will learn how to:

- Write and compile a circuit with measurement-controlled Clifford gates
  (`CS`, `CS_DAG`) using Clifft's runtime Clifford frames.
- Inspect the post-measurement quantum state in simulation with
  non-destructive Pauli expectation probes (`EXP_VAL`).
- Lift $T$-gate teleportation to two logical blocks of the `[[7, 1, 3]]`
  Steane code and see how a single readout flip breaks naive parity feedback
  (`MPARITY`).
- Embed a classical syndrome lookup decoder inside the circuit
  (`CONTROL_TABLE`, `MCONTROL`) and measure how much it lowers the failure rate
  under independent readout noise.

## Prerequisites

This tutorial only requires Clifft and NumPy:

<!--pytest.mark.skip-->
```bash
pip install clifft numpy
```

Run the Python blocks below in order. All measurements, classical decoding,
and conditional corrections execute inside the compiled Clifft circuits.

## Physical T-gate teleportation

We start on two physical qubits to see the teleportation identity before
introducing any error-correcting code. Qubit `0` holds the magic state
$T|+\rangle$, and qubit `1` holds a data state
$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$. Applying a CNOT from the
data qubit to the magic qubit (`CX 1 0`) entangles the two as

$$
\mathrm{CX}_{1 \to 0}\bigl(T|+\rangle_0 \otimes (\alpha|0\rangle_1 + \beta|1\rangle_1)\bigr)
= \frac{1}{\sqrt{2}}|0\rangle_0 \otimes \bigl(\alpha|0\rangle_1 + e^{i\pi/4}\beta|1\rangle_1\bigr)
+ \frac{1}{\sqrt{2}}|1\rangle_0 \otimes \bigl(e^{i\pi/4}\alpha|0\rangle_1 + \beta|1\rangle_1\bigr).
$$

Measuring qubit `0` in the $Z$ basis yields $m = 0$ or $m = 1$, each with
probability $1/2$:

- When $m = 0$, the data qubit is already in $T|\psi\rangle$.
- When $m = 1$, factoring out the global phase $e^{i\pi/4}$ leaves the data
  qubit in $T^\dagger|\psi\rangle$.

Because $S T^\dagger = T$, applying an $S$ gate to the data qubit whenever
$m = 1$ brings both measurement branches to the same target state
$T|\psi\rangle$.

![Qubit 1 controls a CNOT on qubit 0. The Z measurement of qubit 0 controls an S gate on qubit 1, leaving qubit 1 in T|+>.](images/t-gate-teleportation.svg)

In Clifft's circuit format, prefixing a unitary gate with `C` and placing a
measurement record before the target qubit defines a
[conditioned gate](../reference/gates.md#conditioned-gates). Here
`CS rec[-1] 1` reads the most recent measurement outcome and applies $S$ to
qubit `1` only when that bit is `1`. Taking $|\psi\rangle = |+\rangle$ as our
test input gives:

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

How should we verify that the correction worked on both branches? On the input
$|+\rangle$, the target state $T|+\rangle$ sits in the equatorial ($XY$) plane
of the Bloch sphere at $45^\circ$, with expectation values
$\langle X \rangle = 1/\sqrt{2}$ and $\langle Y \rangle = 1/\sqrt{2}$. The
uncorrected $m = 1$ branch $T^\dagger|+\rangle$ sits at $-45^\circ$: it has
the same $\langle X \rangle = 1/\sqrt{2}$, but the opposite
$\langle Y \rangle = -1/\sqrt{2}$.

On hardware, we would have to estimate those expectations from repeated
projective measurements. In simulation, Clifft lets us read the exact
per-shot expectation values directly without disturbing the state by placing an
[`EXP_VAL`](../reference/gates.md#expectation-value-probes) probe at the end of
the circuit. Because `CS` is a non-Pauli conditioned gate, we also pass
`runtime_frame="auto"` to `clifft.compile()` to enable
[runtime Clifford frames](compilation.md#conditioned-gates).

<!--pytest-codeblocks:cont-->
```python
def run_physical(feedback):
    circuit = teleport + feedback + "\nEXP_VAL X1 Y1"
    program = clifft.compile(circuit, runtime_frame="auto")
    return clifft.sample(program, shots=256, seed=42)

target = 1 / np.sqrt(2)

for label, feedback, expected_m1 in [
    ("Without CS", "", (target, -target)),
    ("With CS", correction, (target, target)),
]:
    result = run_physical(feedback)
    m = result.measurements[:, 0]
    for branch, expected in [(0, (target, target)), (1, expected_m1)]:
        branch_xy = result.exp_vals[m == branch]
        assert np.allclose(branch_xy, expected)
        ex, ey = branch_xy[0]
        print(f"{label:10s}  m={branch}: (<X>, <Y>) = ({ex:+.3f}, {ey:+.3f})")
```

| Circuit | $m = 0$: $(\langle X \rangle, \langle Y \rangle)$ | $m = 1$: $(\langle X \rangle, \langle Y \rangle)$ |
|---|---|---|
| Without correction | $(+0.707, +0.707)$ | $(+0.707, -0.707)$ |
| With `CS rec[-1] 1` | $(+0.707, +0.707)$ | $(+0.707, +0.707)$ |

Without the conditional $S$ gate, the $m = 1$ shots land on $T^\dagger|+\rangle$
with negative $\langle Y \rangle$. Adding `CS rec[-1] 1` brings every shot in
both branches to $T|+\rangle$.

## Lifting teleportation to the Steane code

The two-qubit example above shows $T$-gate teleportation on physical qubits. In
a fault-tolerant setting, both the magic state and the data qubit are encoded
in a quantum error-correcting code, and the classical feed-forward decision
must be computed from a block of physical measurements.

The **Steane code** (Andrew M. Steane,
["Error Correcting Codes in Quantum Theory"](https://doi.org/10.1103/PhysRevLett.77.793),
*Phys. Rev. Lett.* 77, 793, 1996) is a `[[7, 1, 3]]` CSS code built from the
classical `[7, 4, 3]` Hamming code. It encodes one logical qubit into seven
physical qubits and can correct any single-qubit error. It is a natural next
step for simulating teleportation because every Clifford operation in our
protocol is **transversal**—it acts independently on corresponding physical
qubits:

- **Qubit layout:** We use qubits `0`–`6` for the encoded magic state
  $T_L|+\rangle_L$ and qubits `7`–`13` for the encoded data state $|+\rangle_L$.
- **Logical CNOT:** Pair each data qubit with its partner in the magic block,
  applying `CX 7 0 8 1 ... 13 6`.
- **Logical $Z$ measurement:** With $Z_L = Z^{\otimes 7}$, measuring all seven
  qubits of the magic block in the $Z$ basis gives a seven-bit codeword whose
  overall parity (XOR) is the logical outcome $m$.
- **Logical $S$ correction:** Applying $S^\dagger$ to every qubit in a Steane
  block implements logical $S$ rather than $S^\dagger$. The computational basis
  states in $|0_L\rangle$ have Hamming weight 0 or 4 and acquire phase
  $(-i)^w = 1$, while those in $|1_L\rangle$ have weight 3 or 7 and acquire
  phase $(-i)^w = i$. We therefore apply `CS_DAG` to each of the seven data
  qubits.

<!--pytest-codeblocks:cont-->

???+ example "Encode both Steane blocks and apply the transversal CNOT"

    The encoder below maps the state on qubit `first` onto a seven-qubit Steane
    block with $Z$-stabilizer generators $Z_0 Z_1 Z_4 Z_5$, $Z_0 Z_2 Z_3 Z_5$,
    and $Z_3 Z_4 Z_5 Z_6$ (for `first = 0`). To keep our focus on feed-forward
    readout noise, we prepare the physical states before encoding and treat all
    state-preparation and gate operations as noiseless.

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

We verify the encoded data qubit with the same `EXP_VAL` probe used in the
physical example, now on the logical operators $X_L$ and $Y_L$. Since
$X_L = X^{\otimes 7}$ and $Z_L = Z^{\otimes 7}$, the logical $Y$ operator
carries a minus sign: $Y_L = i X_L Z_L = -Y^{\otimes 7}$. We probe
`Y7*Y8*Y9*Y10*Y11*Y12*Y13` in the circuit and negate that column in Python.

Next, we add a 1% independent bit-flip error to each of the seven magic-block
readouts (`M(0.01) 0 1 2 3 4 5 6`). These are the only noise sites in the
circuit. As a baseline decoder, [`MPARITY`](../reference/gates.md#computed-record-bits)
computes the raw XOR parity of the seven measurement bits and appends it as
`rec[-1]`. Because each control in `CS_DAG` applies to one target qubit, we
repeat `rec[-1]` before each data qubit `7` through `13`.

Rather than jumping straight to random noise, we first use
[`clifft.sample_k()`](importance-sampling.md), which fixes the exact number of
readout flips $k$ in every shot. Running at `k=0` confirms that our encoded
circuit reproduces the ideal physical result:

<!--pytest-codeblocks:cont-->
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
np.testing.assert_allclose(logical_xy(clean), 1 / np.sqrt(2))
```

With zero readout flips, every shot lands on
$(\langle X_L \rangle, \langle Y_L \rangle) = (1/\sqrt{2}, 1/\sqrt{2})$,
matching the physical $T|+\rangle$ state.

## Why raw parity fails under a single readout flip

What happens when a single measurement bit flips (`k=1`)? Because `MPARITY`
computes the unweighted XOR of all seven bits, any single flip toggles the
reported parity and causes the circuit to make the wrong feed-forward choice on
every single-fault shot.

The two possible mistakes show up on different Bloch axes, which is why we
probe both $X_L$ and $Y_L$:

| True logical $m$ | Reported parity | Effect on the data block |
|---|---|---|
| 0 | 1 | Extra $S_L$ turns $T_L|+\rangle_L$ into $S_L T_L|+\rangle_L$, flipping $\langle X_L \rangle$ to $-1/\sqrt{2}$. |
| 1 | 0 | Missing $S_L$ leaves $T_L^\dagger|+\rangle_L$, flipping $\langle Y_L \rangle$ to $-1/\sqrt{2}$. |

Sampling at `k=1` confirms that every single-flip shot fails in exactly one of
these two ways:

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
In the absence of errors, the seven $Z$-basis measurement bits
`(a, b, c, d, e, f, g)` form a codeword of the classical `[7, 4, 3]` Hamming
code, so the parities of our encoder's three $Z$-stabilizer generators
(`a ^ b ^ e ^ f`, `a ^ c ^ d ^ f`, and `d ^ e ^ f ^ g`) must all be `0`.

Those three check bits form the **syndrome**. Flipping any single readout bit
produces a unique nonzero syndrome (all seven nonzero 3-bit patterns appear).
Assuming at most one bit flipped, a nonzero syndrome tells us that a single
readout error occurred and therefore that the raw parity is inverted—so
flipping the parity whenever the syndrome is nonzero recovers the true logical
measurement $m$.

Because this rule depends nonlinearly on the seven measurement bits, `MPARITY`
cannot compute it. Instead, Clifft lets us embed a lookup table directly in the
circuit with [`CONTROL_TABLE` and `MCONTROL`](../reference/gates.md#computed-record-bits).
We precompute a table over all $2^7 = 128$ seven-bit readouts (ordered
most-significant bit first, matching measurement order). Each table entry
stores two bits:

- The high bit (`rec[-2]`) is the decoded correction branch.
- The low bit (`rec[-1]`) is a flag indicating whether the syndrome was
  nonzero.

We pass `rec[-2]` to `CS_DAG` and wire `rec[-1]` to a `DETECTOR` so we can
track how often the decoder intervened. Unlike post-selection, we keep every
shot—including those where the detector fires—because the decoder is correcting
single-bit errors rather than discarding them.

<!--pytest-codeblocks:cont-->
```python
from itertools import product

def decode(bits):
    a, b, c, d, e, f, g = bits
    syndrome = (a ^ b ^ e ^ f, a ^ c ^ d ^ f, d ^ e ^ f ^ g)
    flag = int(any(syndrome))
    branch = (sum(bits) % 2) ^ flag
    return (branch << 1) | flag

entries = ", ".join(str(decode(bits)) for bits in product((0, 1), repeat=7))
lookup = f"""
CONTROL_TABLE[steane]({entries})
MCONTROL[steane](2) {readouts}
DETECTOR rec[-1]
"""
decoded = logical_teleportation(lookup, "rec[-2]")
```

To trace one entry by hand, suppose the ideal codeword `0000000` suffers a flip
on qubit `0` and reads `1000000` (index `64`). Its raw parity is `1` and its
syndrome is `(1, 1, 0)`, so `decode` flips the parity back to `0` and sets the
flag to `1`, storing binary `01`. In the circuit, `rec[-2] = 0` skips the
unnecessary $S_L$ correction and `rec[-1] = 1` triggers the detector.

Running `sample_k()` at `k=0` and `k=1` confirms that the decoded circuit
recovers the target logical state in both regimes:

<!--pytest-codeblocks:cont-->
```python
shots = 256
for k in (0, 1):
    result = clifft.sample_k(decoded, shots=shots, k=k, seed=42 + k)
    assert np.all(result.detectors[:, 0] == k)
    np.testing.assert_allclose(logical_xy(result), 1 / np.sqrt(2))
    print(f"k={k}  flagged shots = {result.detectors.sum()} / {shots}")
```

At `k=0`, the detector stays quiet on all 256 shots. At `k=1`, it fires on all
256 shots while the logical expectations remain at
$(\langle X_L \rangle, \langle Y_L \rangle) = (1/\sqrt{2}, 1/\sqrt{2})$. The
distance-3 limit shows up at `k=2`: two bit flips leave the raw parity
unchanged but still produce a nonzero syndrome, causing this decoder to invert
an already-correct parity.

## Comparing failure rates under independent readout noise

Finally, we move from fixed fault counts (`sample_k()`) to full noisy sampling
with [`clifft.sample()`](simulation.md), where each of the seven magic-block
readouts flips independently with probability $p = 0.01$. Because any wrong
correction flips either $\langle X_L \rangle$ or $\langle Y_L \rangle$
negative, counting shots with `(x < 0) | (y < 0)` directly measures the logical
failure rate.

<!--pytest-codeblocks:cont-->
```python
methods = [("Raw parity", parity), ("Decoded lookup", decoded)]
for name, program in methods:
    result = clifft.sample(program, shots=200_000, seed=42)
    x, y = logical_xy(result)
    wrong = (x < 0) | (y < 0)
    print(f"{name}: {wrong.mean():.2%}")
```

| Correction | Sampled failure rate | Exact failure rate |
|---|---:|---:|
| Raw parity | 6.63% | 6.59% |
| Decoded lookup | 0.21% | 0.20% |

Under this readout-error model, decoding inside the circuit makes a wrong
correction **about 33 times less likely**. Raw parity fails on any odd number
of flips, so its failure rate scales as $7p$ at small $p$. Because the lookup
decoder corrects every single-bit flip, pairs of flips dominate the remaining
failures, reducing the small-$p$ scaling to $\binom{7}{2}p^2 = 21p^2$.

<!--pytest-codeblocks:cont-->

??? example "Verify the exact failure probabilities"

    Because every noiseless codeword has zero syndrome, flipping a subset of
    readouts changes the parity and syndrome by the parity and syndrome of the
    flip pattern alone. Starting from `0000000`, we can sum the probabilities
    of all 128 flip patterns that cause each method to choose the wrong branch:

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
