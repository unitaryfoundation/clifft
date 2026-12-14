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
superposition. For user-facing options and limits, see
[Runtime Clifford frame for noisy T regions](../guide/compilation.md#runtime-clifford-frame-for-noisy-t-regions).

Classical unitary feed-forward introduces per-shot frame and promotion
divergence as well: a non-Pauli
[conditioned gate](../reference/gates.md#conditioned-gates) applies a Clifford
update or continuous rotation conditioned on a measurement outcome, which the
planner lowers onto $R_j(s)$ as described in
[Conditioned Gates](#conditioned-gates).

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

## Conditioned Gates

Unitary feed-forward such as `CS rec[-1] q` or `CR_Z(alpha) rec[-1] q` applies a
unitary gate conditioned on a classical measurement record $m(s) \in \{0, 1\}$.
Because no single static coordinate map $C_j$ can represent a Clifford update or
dormant promotion applied only on a subset of trajectories, non-Pauli
conditioned gates lower onto the runtime frame $R_j(s)$.

Up to global phase, every Clifford unitary factors into Pauli-product quarter
turns $S_P = \exp(-i\tfrac{\pi}{4} P)$ followed by a Pauli operator—for example,
$S = S_Z$, $H = X\,S_Y$, and $CZ_{a,b} = S_{-Z_a Z_b}\,S_{Z_b}\,S_{Z_a}$ (up to
phase). Because conjugation by $S_P$ acts on unsigned Paulis as a symplectic
transvection, Clifft finds a minimal-turn factorization for each one- and
two-qubit Clifford gate via breadth-first search over its unsigned tableau
action. A global phase conditioned on a classical measurement record is
unobservable within each measurement branch, so conditioning the gate on $m$ is
equivalent to conditioning each quarter turn and the trailing Pauli on $m$. The
trailing Pauli is absorbed into the symbolic Pauli frame $P_j(s)$ like ordinary
Pauli feedback.

After rewinding through $C_j$, a conditioned quarter turn about physical Pauli
$P$ maps to $S_Q^{\,m}$ in current coordinates, where $Q = C_j^{-1}(P)$ up to
sign. Conjugating through the symbolic Pauli frame $P_j(s)$ introduces a
shot-dependent sign flip $f(s) \in \{0, 1\}$ whenever prior faults or feedback
anticommute with $P$. Letting $A = S_{\pm Q}$ denote the quarter turn with its
noiseless reference sign, trajectories with $m = 0$ skip the turn, while
trajectories with $m = 1$ apply $A$ when $f = 0$ and $A^\dagger = Q\,A$ (up to
phase) when $f = 1$. The planner emits a single conditional Clifford action on
$R_j(s)$ with condition $m$ and axis sign $f$ (omitting $f$ when it is constant
or reducing it on the $m = 1$ branch). Because $A$ and $A^\dagger$ act on the
same unsigned tableau rows and differ only by row signs, shared execution keeps
shots with different axis signs in the same group and records the sign
difference in their per-shot row-sign bits. As in $T$-region planning, inert
$Z$ factors on dormant $|0\rangle$ coordinates are stripped from $P_j(s)$ before
evaluating $f(s)$.

If no runtime frame is active, the conditioned turn initializes one on the
current active coordinates and promotes at most one dormant coordinate if $Q$
carries $X$ or $Y$ support outside the frame. Two special cases require no frame
update: a turn supported purely as $Z$ on dormant $|0\rangle$ coordinates acts
as an unobservable branch phase and is elided, and a controlling record with a
known constant value splits via $U^{1 \oplus m'} = U\,(U^{-1})^{m'}$ so the
unconditional factor $U$ is absorbed into $C_j$. Any known frame stabilizers
from earlier measurements that anticommute with $Q$ are discarded
because they no longer hold across both branches of $m$. Conditioned Clifford
gates never promote coordinates into $|\phi_j\rangle$: they add $O(r_j^2)$
tableau work without increasing dense active width.

A conditioned non-Clifford rotation $\exp(-i\tfrac{\pi}{2}\alpha P)^m$ (after
Clifford-angle canonicalization) rewinds through $C_j$ to a signed frame Pauli
$Q = C_j^{-1}(P)$ with symbolic sign flip $f(s)$ and effective condition
$c(s)$ (accounting for `!rec[-k]`). Constant-false conditions emit nothing, and
constant-true conditions emit an ordinary rotation without forcing a runtime
frame. When $c(s)$ varies across shots, inert dormant $Z$ factors are dropped
(eliding pure $|0\rangle$ phases), at most one anticommuting dormant coordinate
joins $R_j(s)$ without promoting into $|\phi_j\rangle$ up front, and the planner
emits a conditioned `RotateFramePauli` action. At runtime, skipped shots leave
both $R_j(s)$ and $|\phi_j\rangle$ untouched, while firing shots promote or
rotate through $R_j(s)$.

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
tableaus only when a conditional Clifford, conditioned promotion, or measurement
diverges; see
[Software Architecture](architecture.md#shared-trajectory-execution) and the
[Compiler IR Reference](../reference/compiler-ir.md#sampling-plan-actions).

A frame does not have to persist until the end of the circuit. Measurements and
resets leave stabilizers with known symbolic signs until a later operation
anticommutes with them. When such stabilizers pin every coordinate of the
frame—for instance, after measuring or resetting all qubits of a magic-state
factory—the planner moves their signs back into $P_j(s)$ and resets each shot's
tableau to the identity so the next $T$ region starts cleanly. When measurements pin only part of the frame (such as factory ancillas while
output qubits stay unmeasured), the planner decouples and releases those
pinned coordinates before the next $T$ region or conditioned gate. Static core
reduction can then still apply to later $T$ regions on the released qubits.
Repeated rounds of ancilla feed-forward, measurement, and reset keep $r_j$
bounded while data qubits stay in the frame, and a gate conditioned on a
reused ancilla carries no sign from its reset.

## Limitations and Tradeoffs

- **$T$-family rotations only for region synthesis:** Doubling the $\pi/8$
  exponent yields a Clifford $\pi/4$ rotation. Flipping the sign of a generic
  continuous rotation $\exp(-i\theta P / 2)$ leaves $\exp(+i\theta f P)$, which
  is non-Clifford and cannot be absorbed into a stabilizer tableau.
- **Later rotations on live frame coordinates:** Phase-polynomial reduction
  requires incoming trajectories on the region's coordinates to differ by at
  most Paulis. Operations overlapping coordinates that still carry live
  shot-dependent Cliffords in $R_j(s)$ see different Pauli axes per shot, so
  they skip static core reduction and execute one at a time through the frame.
- **HIR passes and transition instruments:** Moving measurements earlier can split
  commuting $T$ regions, so `clifft.compile()` starts optional frame planning
  from the source order. In circuits with non-Pauli
  [conditioned gates](../guide/compilation.md#conditioned-gates), `compile()`
  also tries the default HIR pass pipeline so independent feed-forward rounds
  can release active coordinates early, keeping the optimized order when it
  lowers the width bound without raising the guaranteed allocation. To
  [compare orders](../guide/compilation.md#plan-and-prepare-execution) directly,
  use `clifft.lower(hir, runtime_frame=True)` before and after running HIR
  passes. Transition instruments are not supported on a runtime frame.
- **Upper-bound active width:** Once a frame starts, active width $k_j(s)$
  varies by shot. During a prefix of X products, the planner tracks the
  coordinates supporting the entry coefficients and subsequent rotations.
  Conditional X quarter turns commute with these directions. Measuring an X
  product fixes its value, so releasing its pivot substitutes the other
  factors of the product for that coordinate. The number of coordinates still
  supporting the directions bounds their rank. After a non-X frame
  operation, each rotation can add at most one active coordinate. Shared
  sampling budgets for `peak_active_width` across all shots, while the scalar
  executor grows its coefficient buffer as a shot needs it.
- **Tableau overhead vs. dense-state savings:** Updating a $2r$-row tableau
  costs $O(r^2)$ bit operations per frame action. On narrow circuits, that
  overhead exceeds the cost of updating a small dense vector; on wide noisy $T$
  regions—where static planning grows $k$ into the tens or exceeds the dense
  limit—trading $O(2^r)$ amplitudes for $O(r^2)$ tableau work plus $O(2^k)$ core
  amplitudes yields large memory and runtime reductions. `runtime_frame="auto"`
  therefore selects a frame plan only when the static plan exceeds the dense
  limit or is wide enough for the width reduction to pay back tableau overhead.
