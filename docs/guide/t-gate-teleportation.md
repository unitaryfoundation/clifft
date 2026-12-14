# Tutorial: T Gate Teleportation with Classical Feed-Forward

The [magic state cultivation tutorial](importance-sampling-tutorial.md)
explores how to prepare a magic state. Once we have one, how do we use it?

In error-correcting codes such as the Steane code, we can apply logical
Clifford gates qubit by qubit. A logical $T$ gate takes more work. With
**gate teleportation**, we can consume a magic state to apply $T$ using
only Clifford gates and a measurement. The measurement tells us whether
to apply a final $S$ gate. This is **classical feed-forward**.

We'll start with two qubits in Clifft and check that both measurement
outcomes give the same final state. Then we'll encode both qubits and
simulate noisy readout. How often does the circuit choose the wrong
correction, and how much can a decoder help?

Run the Python examples in order with [Clifft](../getting-started/installation.md)
0.15 or later and NumPy.

## Physical T-gate teleportation

Qubit `0` holds the magic state $T|+\rangle$ and qubit `1` holds the data
state $|\psi\rangle$. We apply a CNOT **from the data qubit to the magic
qubit** (`CX 1 0`), then measure qubit `0` in the $Z$ basis. We call
the result $m$. The two outcomes are equally likely.

- If $m=0$, the data qubit holds $T|\psi\rangle$.
- If $m=1$, it holds $T^\dagger|\psi\rangle$ up to a global phase.

Since $S T^\dagger = T$, we only need to apply $S$ when $m=1$.
Here's the circuit for the input $|\psi\rangle = |+\rangle$.

![Qubit 1 controls a CNOT on qubit 0. The Z measurement of qubit 0 controls an S gate on qubit 1, leaving qubit 1 in T|+>.](images/t-gate-teleportation.svg)

In Clifft, the [conditioned gate](../reference/gates.md#conditioned-gates)
`CS rec[-1] 1` applies $S$ to qubit `1` when the most recent measurement
bit (`rec[-1]`) is `1`.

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

How can we tell whether the correction worked? On the Bloch sphere,
$T|+\rangle$ lies halfway between the positive $X$ and $Y$ axes. Its
expectation values are $\langle X\rangle = \langle Y\rangle = 1/\sqrt{2}$.
Together these components already give a unit vector, so they identify the
target state. For $T^\dagger|+\rangle$, the $Y$ component changes sign.

On hardware we'd estimate these expectations from repeated measurements.
In simulation, [`EXP_VAL`](../reference/gates.md#expectation-value-probes)
gives us both values on each shot without disturbing the state. We'll
compare the two branches with and without `CS`, enabling
[runtime Clifford frames](compilation.md#conditioned-gates) with
`runtime_frame="auto"` for the conditional $S$ gate.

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
| None | (0.707, 0.707) | (0.707, −0.707) |
| `CS` | (0.707, 0.707) | (0.707, 0.707) |

The correction changes only the $m=1$ branch. Both branches now give
$T|+\rangle$ on every shot.

## Teleporting a logical T gate

What changes when we encode the two qubits? The
[Steane code](https://doi.org/10.1103/PhysRevLett.77.793) encodes one
logical qubit in seven physical qubits and can correct any single-qubit
error. We'll use qubits `0`–`6` for the magic state and `7`–`13` for the
data. The logical CNOT is **transversal**, so each data qubit controls a
CNOT on its partner in the magic block, starting with `CX 7 0`.

<!--pytest-codeblocks:cont-->

???+ example "Encode both Steane blocks and apply the transversal CNOT"

    `encode(first)` spreads the state of qubit `first` over the block.
    We prepare the magic state before encoding it and treat state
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

Measuring the magic block in the $Z$ basis gives us seven bits. How do
we recover the single bit $m$ that controls the correction? The logical
$Z$ operator is $Z_L = Z^{\otimes 7}$, so with perfect readout $m$ is
the **parity** of the seven bits. We skip the correction for an even
number of ones and apply it for an odd number.

Two signs matter when we translate the rest of the circuit.

- **Correction.** Applying $S^\dagger$ to each data qubit implements
  logical $S$. The basis states in $|0_L\rangle$ have 0 or 4 ones and
  acquire phase $1$. Those in $|1_L\rangle$ have 3 or 7 ones and acquire
  phase $i$. We therefore use `CS_DAG` on all seven data qubits.
- **Output check.** With $X_L=X^{\otimes 7}$, we have
  $Y_L=iX_L Z_L=-Y^{\otimes 7}$. To recover $\langle Y_L\rangle$ we
  negate the second `EXP_VAL` result in Python.

### Using the raw parity

[`MPARITY`](../reference/gates.md#computed-record-bits) appends the parity
of the seven readouts to the measurement record. The same bit (`rec[-1]`)
controls all seven corrections, so we repeat it before each target.

We'll give each readout a 1% chance of flipping. These are the only errors
in the circuit, so [`clifft.sample_k()`](importance-sampling.md) lets us
choose exactly how many readouts flip on each shot. We'll start with `k=0`.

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
np.testing.assert_allclose(logical_xy(clean), target)
```

With perfect readout, both logical expectations equal $1/\sqrt{2}$ on
every shot, just as in the two-qubit example.

### What if one bit flips?

Suppose we should have read `0000000` but get `1000000`. The parity
changes from 0 to 1, so we apply an unnecessary $S_L$. Any single flip
reverses the decision. We can tell which mistake we made by checking
which expectation changes sign at `k=1`.

| Parity | Mistake | Flips sign |
|---|---|---|
| $0 \to 1$ | Extra $S_L$ | $\langle X_L\rangle$ |
| $1 \to 0$ | Missing $S_L$ | $\langle Y_L\rangle$ |

<!--pytest-codeblocks:cont-->
```python
flipped = clifft.sample_k(parity, shots=256, k=1, seed=43)
reported = flipped.measurements[:, 7]  # 7 readouts, then the parity bit
x, y = logical_xy(flipped)
np.testing.assert_array_equal(x < 0, reported == 1)
np.testing.assert_array_equal(y < 0, reported == 0)
```

## Decoding the readout inside the circuit

How can we tell that `1000000` is wrong? Every valid Steane readout
passes three parity checks, one for each $Z$ stabilizer generator.
The three check bits form the **syndrome**. With perfect readout it's
`000`. Each possible single flip gives a different nonzero syndrome.

We only need to know whether the parity changed. Assuming at most one
flip, we can **reverse the parity whenever any check fails**. Our
decoder returns two bits, the corrected decision followed by a flag
that tells us whether a check failed.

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

For `1000000`, the first two checks fail because they both include bit
`a`. The syndrome is `110`, so the decoder changes the parity back to
`0` and sets the flag to `1`. The result is `01`.

### Using the decoder in Clifft

`MPARITY` computes XOR, but `any(syndrome)` requires OR.
We use [`CONTROL_TABLE`](../reference/gates.md#computed-record-bits) to
store the decoder's answer for each of the 128 possible readouts.
`MCONTROL` looks up the answer during the shot, taking the first readout
as the most significant bit. Our example `1000000` selects entry 64.

<!--pytest-codeblocks:cont-->
```python
entries = ", ".join(str(decode(bits)) for bits in product((0, 1), repeat=7))
lookup = f"""
CONTROL_TABLE[steane]({entries})
MCONTROL[steane](2) {readouts}
DETECTOR rec[-1]
"""
decoded = logical_teleportation(lookup, "rec[-2]")
```

`MCONTROL` appends both bits to the record. The decision (`rec[-2]`)
controls `CS_DAG` and the flag (`rec[-1]`) triggers a detector. We keep
every shot, including those the detector flags, so we can check whether
the correction worked.

<!--pytest-codeblocks:cont-->
```python
shots = 256
for k in (0, 1):
    result = clifft.sample_k(decoded, shots=shots, k=k, seed=42 + k)
    assert np.all(result.detectors[:, 0] == k)
    np.testing.assert_allclose(logical_xy(result), target)
    print(f"k={k}  flagged shots = {result.detectors.sum()} / {shots}")
```

With no flips, the detector stays quiet. With one flip, it fires on all
256 shots and every shot still gives the target state.

Two flips expose the limit of this decoder. They preserve the parity
but give a nonzero syndrome, so the decoder reverses a correct decision.

## How much does decoding help?

With [`clifft.sample()`](simulation.md), each of the seven readouts now
flips independently with probability $p=0.01$. For our input, a wrong
correction makes either $\langle X_L\rangle$ or $\langle Y_L\rangle$
negative. Counting those shots gives us the failure rate for each method.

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

At 1% readout error, decoding makes a wrong correction **about 33 times
less likely**. Raw parity fails on any odd number of flips. Decoding
corrects every single flip, so pairs of flips account for most of the
remaining failures. For small $p$, the failure rate drops from about
$7p$ to $\binom{7}{2}p^2 = 21p^2$.

<!--pytest-codeblocks:cont-->

??? example "Verify the exact failure probabilities"

    Every ideal readout has zero syndrome. Only the pattern of flips
    determines whether the decoder makes a mistake, so we can start from
    `0000000`. We sum the probabilities of the patterns that make each
    method choose branch 1.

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

- Zhou, Leung, and Chuang, [Methodology for quantum logic gate constructions](https://arxiv.org/abs/quant-ph/0002039)
  (2000), on implementing gates by teleportation.
- Bravyi and Kitaev, [Universal quantum computation with ideal Clifford gates and noisy ancillas](https://arxiv.org/abs/quant-ph/0403025)
  (2005), on preparing and using magic states.
