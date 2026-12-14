# Theoretical Overview

Fault-tolerant and near-Clifford quantum circuits combine many physical qubits,
Clifford gates, stochastic noise, mid-circuit Pauli measurements, and classical
feedback with a smaller number of non-Clifford rotations. Pure stabilizer
simulators cannot represent the non-Clifford operations, while evolving a full
$n$-qubit statevector or density matrix scales exponentially with the physical
qubit count $n$.

Clifft simulates universal noisy circuits exactly by sampling pure quantum
trajectories in an adaptive stabilizer basis. Clifford structure and Pauli noise
are separated from non-Clifford interference ahead of time, confining
exponential work to a dense statevector of $2^k$ amplitudes over $k$ **active
stabilizer coordinates** rather than all $n$ physical qubits.

## Quantum Trajectories and Symbolic Factorization

A circuit with stochastic noise or mid-circuit measurements prepares a mixed
state $\rho$ equal to the ensemble of pure trajectories over all random
outcomes:

$$
\rho = \mathbb{E}_{s}\!\left[\,|\psi(s)\rangle\langle\psi(s)|\,\right].
$$

Rather than constructing $\rho$, Clifft simulates one pure trajectory per shot.
Each random realization along a shot—selecting a Pauli error from a noise
channel, flipping a noisy readout bit, or choosing a random measurement
outcome—is represented by Boolean outcome bits in $s = (s_0, s_1, \dots)$, with
multi-branch Pauli channels expanded into equivalent Boolean fault choices.

Following the symbolic frame factorization of
[Fang, Lou, and Li (2026)](https://arxiv.org/abs/2607.28600), Clifft exploits
two properties of the Pauli group to pull non-Clifford rotations and
measurements past Clifford gates, Pauli noise, and Pauli feedback:

1. **Clifford conjugation maps Paulis to Paulis:** For any Clifford unitary $C$
   and Pauli product $Q$, $C^\dagger Q C$ is another Pauli product $Q'$.
2. **Pauli conjugation flips only signs:** Conjugating $Q$ by an accumulated
   Pauli frame $P(s)$ leaves the operator body unchanged and multiplies it by
   $(-1)^{\ell_Q(s)}$, where the affine Boolean parity $\ell_Q(s)$ counts how
   many realized faults or feedback terms in $P(s)$ anticommute with $Q$:

$$
P(s)^\dagger Q P(s) = (-1)^{\ell_Q(s)} Q,
\qquad
\ell_Q(s) = c \oplus \bigoplus_{i \in I_Q} s_i.
$$

Traversing an $n$-qubit circuit initialized in $|0\rangle^{\otimes n}$ once in
execution order pulls every Pauli rotation $R_Q(\theta) = \exp(-i\theta Q / 2)$
and projective Pauli measurement $\Pi_{Q,m} = \tfrac{1}{2}(I + (-1)^m Q)$ back
to the front of the circuit, accumulating Clifford gates in $C$ and stochastic
Pauli faults and feedback in $P(s)$:

![Symbolic Clifford-Pauli factorization of a two-qubit noisy circuit into pulled-back signed Pauli operations followed by residual Pauli and Clifford frames, adapted from Fang, Lou, and Li (SymFT, Figure 1).](../assets/theory/symbolic-factorization-light.svg#only-light)
![Symbolic Clifford-Pauli factorization of a two-qubit noisy circuit into pulled-back signed Pauli operations followed by residual Pauli and Clifford frames, adapted from Fang, Lou, and Li (SymFT, Figure 1).](../assets/theory/symbolic-factorization-dark.svg#only-dark)

In this example (adapted from Figure 1 of
[SymFT](https://arxiv.org/abs/2607.28600)), pulling $R_Z(\theta)$ on $q_1$ and
$M_X$ on $q_0$ back through the entangling prefix $C = \mathrm{CNOT}_{0\to 1} H_0$
maps their axes to $C^\dagger Z_1 C = X_0 Z_1$ and $C^\dagger X_0 C = Z_0 X_1$,
while the single-qubit Pauli noise channels $\mathcal{E}$ contribute the Boolean
sign parities $\ell_1(s)$ and $\ell_2(s)$. Measurement-controlled feedback
$Z^m$ and the Clifford gates remain at the end in the residual frames $P(s)$
and $C$.

Because $C\,P(s)$ is unitary for every outcome assignment $s$, it cancels out of
Born-rule measurement probabilities. During sampling, a shot never replays
Clifford gates or updates an $n$-qubit Pauli frame after each fault; it only
evaluates the precomputed Boolean parities $\ell_Q(s)$ as outcomes in $s$ become
available and applies the signed rotations and measurements.

## Stabilizer Coordinates and Active Width

Pulling operations through $C$ and $P(s)$ leaves a sequence of signed Pauli
rotations and measurements acting on $|0\rangle^{\otimes n}$. To evolve that
state without $2^n$ amplitudes, Clifft works in an adaptive
stabilizer-destabilizer coordinate basis—equivalently, $n$ virtual qubits
related to the physical qubits by a Clifford unitary.

After step $j$ along a trajectory with outcomes $s_{\le j}$ sampled so far, the
pure state in Clifft's default static plan has the factored form

$$
|\psi_j(s_{\le j})\rangle
\sim
C_j\,
P_j(s_{\le j})\,
\Bigl(
|\phi_j(s_{\le j})\rangle_{A_j}
\otimes
|0\rangle_{D_j}
\Bigr),
$$

where $\sim$ denotes equality up to global phase and both the trajectory state
and $|\phi_j\rangle_{A_j}$ are normalized:

- **$C_j$ (Clifford coordinate map):** An $n$-qubit Clifford unitary mapping the
  current stabilizer coordinates into the physical qubit basis. Because $C_j$
  is determined by the circuit's Clifford gates and planned coordinate changes,
  it is identical across all shots and requires no per-shot tableau accounting.
- **$P_j(s_{\le j})$ (symbolic Pauli frame):** The trajectory's accumulated
  Pauli corrections from noise, measurement outcomes, and Pauli feedback. Its
  sign effects on later operations are already encoded by the Boolean parities
  $\ell(s_{\le j})$, so shots do not store or update an $n$-qubit Pauli string.
- **$A_j$ and $D_j$ (active and dormant coordinates):** A partition of the $n$
  stabilizer coordinates into $k_j$ **active** coordinates and $n - k_j$
  **dormant** coordinates. Every dormant coordinate is stabilized in
  $|0\rangle$ in this basis and carries no non-Clifford superposition.
- **$|\phi_j(s_{\le j})\rangle_{A_j}$ (active statevector):** A dense vector of
  $2^{k_j}$ complex amplitudes holding all non-Clifford superposition and
  entanglement on the active coordinates.

Stabilizer coordinates are basis elements rather than fixed physical qubits:
after entangling Clifford gates, a single coordinate can correspond to a
multi-qubit physical Pauli product without changing the size of the dense
array. Throughout these docs, **active width** $k_j$ means the number of active
stabilizer coordinates, and **active-state dimension** $2^{k_j}$ is the number
of amplitudes in $|\phi_j\rangle_{A_j}$.

### How Operations Change Active Width

During compilation, Clifft decomposes each pulled-back Pauli operator into its
active and dormant coordinate components ([Fang, Lou, and Li, 2026](https://arxiv.org/abs/2607.28600)).
First, check whether the operator has $X$ or $Y$ support on any dormant
coordinate (anticommuting with its $|0\rangle$ stabilizer): if so, a
non-Clifford rotation promotes one coordinate and a Pauli measurement draws a
uniformly random bit. Otherwise, the dormant component acts diagonally on
$|0\rangle$ and only the active component determines the state update:

| Operation in stabilizer coordinates | Physical example | Effect on trajectory state | Active width |
|---|---|---|---|
| **Rotation commuting with dormant stabilizers** | $Z$ or $X$ rotation supported on $A_j$ (plus optional $Z$ on $D_j$) | Updates the $2^k$ active statevector directly (or global phase if $A_j$ support is trivial) | $k \to k$ |
| **Rotation with dormant $X$ or $Y$ support** | Non-Clifford $R_X(\pi/4)$ on a dormant $\lvert 0\rangle$ coordinate | Aligns one dormant coordinate with the axis, promotes it into $A_j$, then rotates | $k \to k + 1$ |
| **Active measurement (no dormant $X$ or $Y$)** | $Z$ measurement supported on $A_j$ | Samples Born probabilities, projects and normalizes $\lvert\phi_j\rangle$, and returns one coordinate to $\lvert 0\rangle$ | $k \to k - 1$ |
| **Measurement with dormant $X$ or $Y$ support** | $X$ measurement on a dormant $\lvert 0\rangle$ coordinate | Draws an unbiased bit, updates the stabilizer coordinate, and records a symbolic Pauli correction | $k \to k$ |
| **Deterministic dormant measurement** | $Z$ measurement supported only on $D_j$ | Evaluates the outcome bit directly from its Boolean parity $\ell(s)$ | $k \to k$ |

The active statevector is the only state component with exponential size. If
$k_{\max}$ is the peak active width reached across the circuit, amplitude and
scratch memory scale as $O(2^{k_{\max}})$ instead of $O(2^n)$. Because mid-circuit
syndrome and ancilla measurements repeatedly collapse active coordinates back to
$|0\rangle$, fault-tolerant protocols often maintain a small $k_{\max}$ across
hundreds of physical qubits.

## Bounded Runtime Clifford Frames

In a static plan, all shots share the same Clifford coordinate map $C_j$ while
carrying their own Pauli parities and active amplitudes. That changes when noise
or random measurement outcomes flip the sign of a $T$ gate. Because
$T^\dagger = S^\dagger T$, a sign flip changes the trajectory by a **Clifford**
phase gate rather than a Pauli. Under a single static $C_j$, static rewrites
cannot cancel or merge a rotation whose sign varies across shots, so wide noisy
$T$ regions retain uncancelled rotations that promote dormant coordinates into
the dense statevector even when the noiseless circuit cancels them.

Compiling with a [runtime Clifford frame](runtime-clifford-frame.md) isolates
the $r_j$ coordinates where trajectories diverge by Cliffords and introduces a
shot-dependent Clifford $R_j(s_{\le j})$ acting only on that bounded subspace:

$$
|\psi_j(s_{\le j})\rangle
\sim
C_j\,
P_j(s_{\le j})\,
\Bigl[\,
R_j(s_{\le j})\,
\bigl(
|\phi_j(s_{\le j})\rangle_{A_j(s_{\le j})}
\otimes
|0\rangle_{D_j^{\mathrm{frame}}(s_{\le j})}
\bigr)
\otimes
|0\rangle_{D_j^{\mathrm{static}}}
\,\Bigr],
$$

with $0 \le k_j(s_{\le j}) \le r_j \le n$.

![Comparison of the n-coordinate partition in a static compiled plan (k_j active and n - k_j dormant coordinates) versus a bounded runtime Clifford frame (r_j frame coordinates split into k_j(s) active and r_j - k_j(s) frame-dormant coordinates, plus n - r_j static dormant coordinates).](../assets/theory/coordinate-partition-light.svg#only-light)
![Comparison of the n-coordinate partition in a static compiled plan (k_j active and n - k_j dormant coordinates) versus a bounded runtime Clifford frame (r_j frame coordinates split into k_j(s) active and r_j - k_j(s) frame-dormant coordinates, plus n - r_j static dormant coordinates).](../assets/theory/coordinate-partition-dark.svg#only-dark)

In short, $C_j$ is the trajectory-independent Clifford frame, while
$R_j(s_{\le j})$ tracks trajectory-specific conditional Cliffords on a bounded
subset of $r_j$ coordinates. Compilation resolves $C_j$, selects the $r_j$ frame
coordinates, and reduces the noiseless $T$ core once for the circuit; during
sampling, shots never apply $C_j$ and only update the small $2r_j$-row tableau
for $R_j(s_{\le j})$, keeping per-shot work independent of the total qubit count
$n$. As measurements or resets pin frame coordinates back to known stabilizers,
the frame releases them or retires completely; see
[Runtime Clifford Frames](runtime-clifford-frame.md).

## Circuit Optimization and Width Reduction

For an $n$-qubit trajectory state whose dormant stabilizer group $S$ has rank
$\dim S$, the structural active width is $k = n - \dim S$. Because dense-state
work scales as $2^k$, Clifft rewrites the pulled-back Pauli representation
before coordinate planning to keep $k$ small and short-lived. Passes fuse or
cancel commuting rotations, reduce commuting $T$-family regions using phase
polynomials over known stabilizers, and move measurements earlier or
non-Clifford rotations later where classical dependencies allow. Moving an
operation past Pauli noise updates its Boolean sign parity from its original
circuit position, preserving the exact outcome distribution for every noise
realization.

Optional [runtime Clifford frame](runtime-clifford-frame.md) planning for noisy
$T$ regions starts from the traced source order so earlier measurements do not
split commuting $T$ regions whose fixed-sign cores it reduces, whereas circuits
requiring a frame for non-Pauli conditioned gates also try HIR optimization and
scheduling to release teleported coordinates early. When a caller needs only
classical measurement records, detectors, observables, or postselection
statistics, global reconstruction runs independently and replaces the static or
runtime-frame plan whenever its rewritten circuit achieves a small enough active
width. See [Optimization for Simulation](stabilizer-optimization.md) and
[Compiling Circuits](../guide/compilation.md#choosing-width-reduction-options).

## Leakage, Loss, and Noncomputational States

Physical leakage or atom loss moves a site outside the computational
$\{|0\rangle, |1\rangle\}$ subspace, which can change whether later gates act
quantum mechanically on that site. Clifft represents such trajectories as hybrid
states pairing classical site status with the factored quantum state on the
remaining computational sites. When a transition instrument samples a jump that
alters downstream gates, execution can stop at a prepared boundary, compile a
continuation for that trajectory's site occupancy while preserving live
amplitudes and stabilizer coordinates, and resume—or evolve an online frame when
gate topology changes frequently. See
[Noncomputational States](noncomputational.md).

## Exact Statevectors and Probabilities

Sampling drops the trailing unitaries $C_j$ and $P_j(s)$ because they leave
branch probabilities unchanged. For eligible pure-state circuits, Clifft retains
the final Clifford coordinate map $C$ so the $2^k$ active statevector can be
mapped back to physical computational-basis states on demand.

[`clifft.basis_probabilities()`](basis_probabilities.md) evaluates selected
$n$-qubit computational-basis probabilities directly from this factored state
in $O(2^k)$ exponential time without expanding all $2^n$ amplitudes, while
`clifft.record_probabilities()` computes exact measurement-record probabilities
without sampling. See [Basis-State Probabilities](basis_probabilities.md) and
the [Exact Probabilities guide](../guide/strong-simulation.md).

## From Model to Compiled Execution

Clifft compiles a circuit once so that repeated shots execute minimal per-shot
work. Compilation traces Clifford gates into a Heisenberg representation, runs
Pauli and stabilizer optimizations, plans coordinate transitions and Boolean
sign dependencies into a target-independent sampling plan, and lowers that plan
to scalar, SIMD, shared-trajectory, or GPU kernels operating on preallocated
buffers. See [Software Architecture](architecture.md) for the compiler pipeline,
intermediate representations, and execution backends.

## Provenance and References

Clifft's factored active-state model—isolating non-Clifford superposition into a
dynamically sized $2^k$ dense statevector—was introduced by Chase and Labib in
the [Clifft paper](https://arxiv.org/abs/2604.27058).
[SymFT](https://arxiv.org/abs/2607.28600), developed by Fang, Lou, and Li as the
second-generation successor to [SOFT](https://arxiv.org/abs/2512.23037),
combined generalized-stabilizer coordinates with Clifft's dense active state and
introduced symbolic Clifford-Pauli frame factorization, adaptive
stabilizer-coordinate planning, and direct multi-coordinate kernels without
runtime localization.

Clifft adopts SymFT's symbolic factorization and coordinate-planning foundation,
adds bounded [runtime Clifford frames](runtime-clifford-frame.md) for noisy $T$
regions and conditioned gates, and models
[noncomputational leakage and loss](noncomputational.md).
Its output-preserving
[global reconstruction](stabilizer-optimization.md#closed-output-global-reconstruction)
and shared-trajectory execution were informed by
[Tsim](https://arxiv.org/abs/2604.01059). See
[Symbolic Sampling in Clifft](../updates/symbolic-sampling.md) for the v0.8
architecture migration and
[Acknowledgments and References](../acknowledgments.md) for the broader research
and software contributions to Clifft.

- Bradley A. Chase and Farrokh Labib, "Clifft: Fast Exact Simulation of
  Near-Clifford Quantum Circuits,"
  [arXiv:2604.27058](https://arxiv.org/abs/2604.27058), 2026.
- Wang Fang, Huazhe Lou, and Riling Li, "SymFT: Universal Fault-Tolerant
  Quantum Circuit Simulation via Symbolic Clifford-Pauli Frames and Stabilizer
  Coordinates," [arXiv:2607.28600](https://arxiv.org/abs/2607.28600), 2026.
- Rafael Haenel, Xiuzhe Luo, and Chen Zhao, "Tsim: Fast Universal Simulator for
  Quantum Error Correction,"
  [arXiv:2604.01059](https://arxiv.org/abs/2604.01059), 2026.
- Riling Li et al., "SOFT: A High-Performance Simulator for Universal
  Fault-Tolerant Quantum Circuits,"
  [arXiv:2512.23037](https://arxiv.org/abs/2512.23037), 2025.
