# Tutorial: T Gate Teleportation with Classical Feed-Forward

With a spare magic state, we can apply a $T$ gate to a data qubit using
only Clifford gates and a measurement. Half the time the circuit gives us
$T^\dagger$ instead. The measurement tells us when that happens, so we
can keep both outcomes by applying an $S$ gate on just the shots that
need it. This is **classical feed-forward**.

We'll first check that correction on two qubits. Then we'll teleport a
logical $T$ gate in the seven-qubit Steane code and see how a decoder can
recover the right correction even when one measurement bit flips.

Run the Python blocks in order with Clifft 0.15 or later and NumPy.
The measurements, decoding, and corrections all run inside the circuit.

## Teleport a T gate

Prepare the magic state $T|+\rangle$ on qubit 0 and the data state
$|+\rangle$ on qubit 1. The CNOT goes **from the data to the magic state**.
Measure qubit 0 in the $Z$ basis and call the result $m$.

![Qubit 1 controls a CNOT on qubit 0. The Z measurement of qubit 0 controls an S gate on qubit 1 before its Y measurement.](images/t-gate-teleportation.svg)

For any data input $|\psi\rangle$, the data qubit holds $T|\psi\rangle$
when $m=0$ and $T^\dagger|\psi\rangle$ when $m=1$, up to a global phase.
Since $S T^\dagger = T$, we can correct the second branch with a
[conditioned gate](../reference/gates.md#conditioned-gates).
`CS rec[-1] 1` reads the most recent measurement and applies $S$ to
qubit 1 only when that bit is 1.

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

## Check both measurement branches

How can we tell whether the correction worked? Measuring $X$ gives the
same statistics for $T|+\rangle$ and $T^\dagger|+\rangle$. Measuring $Y$
distinguishes them because the two states have opposite $Y$ expectations.

Enable [runtime Clifford frames](compilation.md#conditioned-gates) with
`runtime_frame="auto"` so Clifft can apply the conditional $S$ gate.
Use [exact record probabilities](strong-simulation.md#joint-probabilities-under-feedback)
to check all four records. The first bit is $m$ and the second is the
`MY` result, where 0 means $+Y$.

<!--pytest-codeblocks:cont-->
```python
def plus_y_by_branch(feedback):
    circuit = teleport + feedback + "\nMY 1"
    program = clifft.compile(circuit, runtime_frame="auto")
    joint = clifft.record_probabilities(program, ["00", "01", "10", "11"])
    joint = joint.reshape(2, 2)
    branch_probabilities = joint.sum(axis=1)
    np.testing.assert_allclose(branch_probabilities, [0.5, 0.5])
    return joint[:, 0] / branch_probabilities

uncorrected = plus_y_by_branch("")
corrected = plus_y_by_branch(correction)
print(uncorrected, corrected)

target = np.cos(np.pi / 8) ** 2
np.testing.assert_allclose(uncorrected, [target, 1 - target])
np.testing.assert_allclose(corrected, [target, target])
```

| Probability of measuring $+Y$ | $m=0$ | $m=1$ |
|---|---:|---:|
| Without the correction | 85.36% | 14.64% |
| With `CS rec[-1] 1` | 85.36% | 85.36% |

Both branches now agree with a direct $T$ gate on $|+\rangle$.
The probability of $+Y$ is $(1+1/\sqrt{2})/2 = \cos^2(\pi/8)$.

## Replace each qubit with a Steane block

Use qubits 0–6 for the magic state and 7–13 for the data. Each block
encodes one logical qubit. The logical CNOT is transversal, so each data
qubit controls a CNOT on its partner in the magic block, starting with
`CX 7 0`. The parity of the seven magic-state measurements gives the
logical measurement bit $m$.

<!--pytest-codeblocks:cont-->

???+ example "Prepare both blocks and apply the transversal CNOT"

    The encoder spreads the state of the first qubit over seven qubits.
    We prepare the magic state before encoding it. All preparation and
    gate operations in this example are ideal.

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

Two sign conventions matter for this encoding.

- **Correction.** Applying $S^\dagger$ to all seven data qubits implements
  logical $S$. The computational basis terms in $|0_L\rangle$ have weight
  0 or 4 and acquire phase 1. Those in $|1_L\rangle$ have weight 3 or 7
  and acquire phase $i$. We therefore use `CS_DAG` on each physical qubit.
- **Readout.** With $X_L=X^{\otimes 7}$ and $Z_L=Z^{\otimes 7}$, we have
  $Y_L=iX_L Z_L=-Y^{\otimes 7}$. We'll use
  [`EXP_VAL`](../reference/gates.md#expectation-value-probes) to compute
  $\langle X_L\rangle$ and $\langle Y_L\rangle$ on each shot without
  disturbing the state. We negate the second probe in Python.

Give each of the seven magic-state readouts a 1% chance of flipping.
These are the only noise sites. Use [`sample_k()`](importance-sampling.md)
to choose the exact number of flips in each shot. We'll start with
`k=0` to check the ideal case.

Each control in `CS_DAG` applies to one target. To correct the entire
block, repeat the same record before each of the seven qubit indices.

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

`MPARITY` appends one bit to the record. The same `rec[-1]` now controls
all seven corrections. With zero flips, both expectations equal
$1/\sqrt{2}$ on every shot, just as for the physical $T|+\rangle$.

## Flip one readout bit

One flip always reverses the parity. The two possible mistakes show up
on different axes, which is why we kept both probes.

| True $m$ | Reported parity | Result on the data |
|---|---|---|
| 0 | 1 | Extra $S$ gives $ST$, reversing the sign of $\langle X_L\rangle$. |
| 1 | 0 | Missing $S$ leaves $T^\dagger$, reversing the sign of $\langle Y_L\rangle$. |

<!--pytest-codeblocks:cont-->
```python
flipped = clifft.sample_k(parity, shots=256, k=1, seed=43)
reported = flipped.measurements[:, 7]  # 7 readouts, then the parity
x, y = logical_xy(flipped)
np.testing.assert_array_equal(x < 0, reported == 1)
np.testing.assert_array_equal(y < 0, reported == 0)
```

## Decode before applying the correction

For this encoder, three parity checks on the seven readouts should all
be zero. Their three-bit result is the **syndrome**. Each of the seven
possible single flips gives a distinct nonzero syndrome. If we assume
at most one flip, we can recover $m$ by reversing the raw parity whenever
a check fails.

Build a [lookup table](../reference/gates.md#computed-record-bits) for
all $2^7$ possible readouts. Give each entry two bits, the corrected
branch followed by a flag for a nonzero syndrome.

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

`MCONTROL` reads the seven bits in measurement order, most significant
bit first. It appends the decoded branch at `rec[-2]` and the flag at
`rec[-1]`.

For example, suppose `0000000` becomes `1000000`. The raw parity is 1
and the syndrome is `110`. Table entry 64 therefore returns `01`. The
first bit skips the unnecessary $S$ correction. The second bit fires the
detector. We keep every shot, including those the detector flags.
Discarding flagged shots would hide the cases where we need the decoder.

## Check the recovery

<!--pytest-codeblocks:cont-->
```python
shots = 256
for k in (0, 1):
    result = clifft.sample_k(decoded, shots=shots, k=k, seed=42 + k)
    assert np.all(result.detectors[:, 0] == k)
    np.testing.assert_allclose(logical_xy(result), 1 / np.sqrt(2))
    print(f"k={k}  flagged shots = {result.detectors.sum()} / {shots}")
```

With no flips, the detector stays quiet. With one flipped readout, it
fires on all 256 shots. In both cases, the logical state has the desired
$X_L$ and $Y_L$ expectations. The detector flags a readout error even
when the logical gate succeeds.

Two flips preserve the raw parity but produce a nonzero syndrome, so
this decoder reverses an already correct decision.

## How much does decoding help?

Switch from a fixed fault count to [`clifft.sample()`](simulation.md).
Now each of the seven readouts flips independently with probability 1%.
For this input, a wrong correction makes one of the two logical
expectations negative. Count those shots to estimate the failure rate.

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

With only these readout errors, decoding makes a wrong correction
**about 33 times less likely**. Raw parity fails on any odd number of
flips. Decoding corrects every single flip, so pairs of flips dominate
the remaining failures. At small readout error probability $p$, the
failure rate drops from approximately $7p$ to $\binom{7}{2}p^2 = 21p^2$.

<!--pytest-codeblocks:cont-->

??? example "Calculate the exact probabilities"

    Every ideal readout has zero syndrome. Flipping bits changes the
    parity and syndrome by the parity and syndrome of the flips alone.
    We can therefore start from `0000000` and sum the probabilities of
    all flip patterns that change the branch to 1.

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
