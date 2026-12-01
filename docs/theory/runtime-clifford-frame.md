# Runtime Clifford Frames

In Clifft's default static plan, all shots share the same Clifford coordinate
map $C_j$ while carrying their own symbolic Pauli parities and active
amplitudes. That changes when noise or random measurement outcomes flip the sign
of a $T$ gate: because $T^\dagger = S^\dagger T$, trajectories diverge by
**Clifford** operations rather than Paulis. Under a single static $C_j$, static
rewrites cannot cancel or merge a rotation whose sign varies between shots, so
wide noisy $T$ regions retain uncancelled rotations that promote dormant
coordinates into the dense statevector even when the noiseless circuit cancels
them.

A **runtime Clifford frame** resolves that bottleneck without evolving an
$n$-qubit tableau. Compilation isolates the $r$ coordinates where trajectories
diverge by Cliffords and tracks a per-shot Clifford tableau only on that bounded
subspace, leaving the remaining $n - r$ coordinates static and confining the
dense statevector to the $k \le r$ coordinates carrying genuine non-Clifford
superposition. For user-facing options and selection thresholds, see
[Runtime Clifford frame for noisy T regions](../guide/compilation.md#runtime-clifford-frame-for-noisy-t-regions).

Feed-forward diverges the same way. A
[conditioned gate](../reference/gates.md#conditioned-gates) applies a Clifford
in the shots where a measurement record is 1, and the frame holds it as
described [below](#conditioned-clifford-gates).

## Bounded Frame State Model

When a runtime Clifford frame is active after planned step $j$, the factored
trajectory state from the
[Theoretical Overview](overview.md#stabilizer-coordinates-and-active-width)
gains an inner shot-dependent Clifford $R_j(s_{\le j})$ over a compiler-bounded
subset of $r_j$ coordinates:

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

![Comparison of the n-coordinate partition in a static compiled plan versus a bounded runtime Clifford frame.](../assets/theory/coordinate-partition-light.svg#only-light)
![Comparison of the n-coordinate partition in a static compiled plan versus a bounded runtime Clifford frame.](../assets/theory/coordinate-partition-dark.svg#only-dark)

Outside the frame, the $n - r_j$ coordinates in $D_j^{\mathrm{static}}$ never
see $R_j(s_{\le j})$ and execute ordinary static plan actions with zero runtime
tableau work. Inside the frame, each shot stores $R_j(s_{\le j})$ as a
$2r_j$-row stabilizer-destabilizer tableau ($O(r_j^2)$ bits), absorbing
conditional Clifford gates in place so the $r_j - k_j(s_{\le j})$ dormant frame
coordinates remain in $|0\rangle$ without entering the dense vector. Only the
$k_j(s_{\le j})$ active coordinates occupy $|\phi_j\rangle_{A_j(s_{\le j})}$,
keeping per-action work independent of the total physical qubit count $n$.

## Sign-Splitting Commuting T Regions

Static [stabilizer optimization](stabilizer-optimization.md#simplifying-rotations)
cancels or merges commuting $T$-family rotations only when their signs match
across all shots. When a Pauli fault, a readout flip on feedback, or a random
stabilizer outcome flips a rotation's sign relative to the noiseless reference
by a Boolean parity $f(s_{\le j}) \in \{0, 1\}$, a generalized $T$ gate
$T_P = \exp(-i\tfrac{\pi}{8} P)$ splits into its fixed-sign rotation and a
conditional Clifford phase gate ($T_P^\dagger = S_P^\dagger T_P$):

$$
\exp\!\left(-i\tfrac{\pi}{8}(-1)^{f} P\right)
=
\exp\!\left(+i\tfrac{\pi}{4}\, f\, P\right)
\exp\!\left(-i\tfrac{\pi}{8} P\right).
$$

On each region of pairwise-commuting $T$-family rotations whose coordinates
enter without prior shot-dependent Clifford divergence, the planner:

1. Drops inert $Z$ factors from $P_j(s)$ on dormant $|0\rangle$ coordinates (so
   faults and outcomes from earlier rounds do not create spurious sign flips),
   then separates each rotation's noiseless reference sign from its per-shot
   flip parity $f(s)$.
2. Reduces the fixed-sign factors $\exp(-i\tfrac{\pi}{8} P)$ against the
   noiseless dormant stabilizers via phase-polynomial synthesis, leaving a
   reduced core of width $k \le r$.
3. Composes commuting conditional Cliffords $\exp(+i\tfrac{\pi}{4}\, f\, P)$
   that share an axis—absorbing pairs with identical condition bits into the
   symbolic Pauli frame or cancelling them—and applies the remaining conditional
   Cliffords to the $r$-coordinate frame $R_j(s)$.

## Conditioned Clifford Gates

A circuit can also ask for a Clifford that differs between shots. The `S`
correction of a `T` teleportation, `CS rec[-1] q`, applies $S$ exactly where a
measurement record $m$ reads 1. No static coordinate map holds a gate that
only some shots apply, so each conditioned gate becomes conditional Clifford
actions on the frame.

Every Clifford gate is, up to global phase, a product of quarter turns
$S_P = \exp(-i\tfrac{\pi}{4} P)$ about Pauli products followed by a Pauli. For
example $S = S_Z$, $H = Z\,S_Y$, and $CZ$ is three commuting turns about $Z_a$,
$Z_b$, and $Z_a Z_b$. Clifft derives the shortest such product for each gate
from its tableau: a quarter turn permutes unsigned Paulis as a transvection,
so a breadth-first search over the Clifford group of one or two qubits finds
it. A phase conditioned on a classical bit cannot be observed, so the gate
under a record is each of its turns and its Pauli under that record. The Pauli
joins $P_j(s)$ like any Pauli feedback.

A conditioned turn about the rewound Pauli $P$ acts on the frame's coordinates
as $S_Q^{\,m}$, where $Q$ is $P$ in current coordinates. Its sign depends on
the shot through the symbolic Pauli frame: with fixed direction $A = S_{\pm Q}$
and flip parity $f(s)$, the shot applies $A$ where $f = 0$ and $A^\dagger$
where $f = 1$. Counting quarter turns of $A$,

$$
m\,(1 - 2f) = (m \oplus f) - f,
$$

so the planner emits $A$ under the condition $m \oplus f$ and $A^\dagger$ under
$f$, and only the first when no fault or outcome can flip the axis. Both are
the conditional Clifford actions that sign-splitting uses. As for a region,
inert $Z$ factors on dormant coordinates are dropped from $f$ first.

The gate starts a frame when none is live and adds one dormant coordinate
where $Q$ has $X$ support outside it. A turn that acts only as $Z$ on dormant
$|0\rangle$ coordinates is a phase and is dropped, and a record whose value the
plan knows gives an ordinary Clifford that $C_j$ absorbs. Stabilizers that
measurements left on the frame and that anticommute with $Q$ no longer hold in
every shot, so the planner forgets them until later measurements restore them.
The dense width never grows: a conditioned gate adds tableau work only.

## Evolving and Retiring the Frame

Once a frame is live, rotations, measurements, and expectation-value probes
touching its $r$ coordinates conjugate their Pauli operator through the shot's
tableau $R_j(s)$. A mapped measurement supported only on dormant frame
coordinates is either deterministic (read from a tableau sign) or an unbiased
coin flip that updates only $R_j(s)$; it collapses the $2^{k(s)}$ statevector
only when its image overlaps active coordinates. Likewise, a mapped expectation
probe returns $0$ if any dormant factor is $X$ or $Y$. Otherwise dormant
factors contribute $+1$. If the active projection is the identity, only the
tableau and symbolic signs determine the result. For any other active
projection, those signs multiply its expectation on the statevector.
A later rotation promotes a dormant frame
coordinate only on shots where its mapped axis anticommutes with a dormant
$|0\rangle$ stabilizer. In shared-trajectory execution, shots in a group share
the unsigned tableau rows and store one packed sign bit per row, splitting
tableaus only when a conditional Clifford or measurement diverges; see
[Software Architecture](architecture.md#shared-trajectory-execution) and the
[Compiler IR Reference](../reference/compiler-ir.md#sampling-plan-actions).

A frame does not have to persist until the end of the circuit. Measurements and
resets leave stabilizers with known symbolic signs until a later operation
anticommutes with them. When such stabilizers pin every coordinate of the
frame—for instance, after measuring or resetting all qubits of a magic-state
factory—the planner moves their signs back into $P_j(s)$ and resets each shot's
tableau to the identity so the next $T$ region starts cleanly. When measurements
pin only part of the frame (such as factory ancillas while output qubits stay
unmeasured), the planner decouples and releases those pinned coordinates at the
start of the next $T$ region so rotations on them can still be reduced
statically.

## Limitations and Tradeoffs

- **$T$-family rotations only:** Doubling the $\pi/8$ exponent yields a Clifford
  $\pi/4$ rotation. Flipping the sign of a generic continuous rotation
  $\exp(-i\theta P / 2)$ leaves $\exp(+i\theta f P)$, which is non-Clifford and
  cannot be absorbed into a stabilizer tableau.
- **Conditioned gates are Clifford:** A conditioned $T$ gate or rotation would
  promote a coordinate in some shots only, which the frame's actions do not
  express. The parser rejects it.
- **Later rotations on live frame coordinates:** Phase-polynomial reduction
  requires incoming trajectories on the region's coordinates to differ by at
  most Paulis. Operations overlapping coordinates that still carry live
  shot-dependent Cliffords in $R_j(s)$ see different Pauli axes per shot, so
  they skip static core reduction and execute one at a time through the frame.
- **No HIR passes or transition instruments:** Frame plans are built directly
  from the traced circuit without the HIR pass pipeline (moving measurements
  earlier splits commuting $T$ regions), and circuits with transition
  instruments keep their static plan.
- **Upper-bound active width:** Once a frame starts, active width $k_j(s)$
  varies by shot, so `peak_active_width` reports a cross-shot upper bound (with
  the scalar executor growing its coefficient buffer lazily only if a shot
  promotes that far).
- **Tableau overhead vs. dense-state savings:** Updating a $2r$-row tableau
  costs $O(r^2)$ bit operations per frame action. On narrow circuits, that
  overhead exceeds the cost of updating a small dense vector; on wide noisy $T$
  regions—where static planning grows $k$ into the tens or exceeds the dense
  limit—trading $O(2^r)$ amplitudes for $O(r^2)$ tableau work plus $O(2^k)$ core
  amplitudes yields large memory and runtime reductions. `runtime_frame="auto"`
  therefore selects a frame plan only when the static plan exceeds the dense
  limit or is wide enough for the width reduction to pay back tableau overhead.
