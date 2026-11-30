# Runtime Clifford Frames

In Clifft's default compiled path, the Clifford coordinate map $C_j$ is fixed
at compile time and all trajectory differences are represented by the symbolic
Pauli frame $P_j(s_{\le j})$. That model stays fast whenever shots differ only
by Paulis. When noise, readout flips on feedback, or random measurement
outcomes flip the signs of $T$-family rotations, however, trajectories differ
by **Clifford** operators rather than Paulis. Under a frozen coordinate map,
every rotation whose sign varies between shots forces a dormant coordinate into
the dense active state, even when the noiseless circuit cancels most of those
rotations.

A **runtime Clifford frame** resolves that bottleneck without abandoning
compile-time planning. The compiler isolates the $r$ coordinates where
trajectories diverge by Cliffords and tracks a per-shot Clifford tableau only
on that bounded subspace. The remaining $n - r$ coordinates stay governed by
the static coordinate map and symbolic Pauli frame, and the dense coefficient
state holds only the $k \le r$ coordinates that carry genuine non-Clifford
interference.

For user-facing options, defaults, and selection thresholds, see
[Runtime Clifford frame for noisy T regions](../guide/compilation.md#runtime-clifford-frame-for-noisy-t-regions).

## Bounded Frame State Model

When a runtime Clifford frame is active after planned step $j$, the factored
trajectory state from the [Theoretical Overview](overview.md#stabilizer-coordinates-and-active-width)
gains an inner shot-dependent Clifford $R_j(s_{\le j})$ acting on a
compiler-bounded subset of $r_j$ coordinates:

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
\,\Bigr].
$$

The stabilizer coordinates split into three roles with
$0 \le k_j(s_{\le j}) \le r_j \le n$:

- **$D_j^{\mathrm{static}}$ ($n - r_j$ static dormant coordinates):** Never
  touched by $R_j$. Operations supported here use ordinary static plan actions
  and perform zero runtime tableau work.
- **$F_j = A_j(s_{\le j}) \sqcup D_j^{\mathrm{frame}}(s_{\le j})$ ($r_j$ frame
  coordinates):** Transformed by $R_j(s_{\le j})$, which each shot stores as a
  stabilizer-destabilizer tableau of $2r_j$ Pauli rows ($O(r_j^2)$ bits).
  Updating $R_j$ by a Clifford gate modifies those rows without promoting any
  dormant frame coordinate into the dense array.
- **$A_j(s_{\le j})$ ($k_j(s_{\le j})$ active coordinates):** The dense
  coefficient array of $2^{k_j(s_{\le j})}$ amplitudes. Because different shots
  can promote or collapse different frame coordinates, both the active subset
  $A_j(s_{\le j})$ and the active width $k_j(s_{\le j})$ depend on the shot.

Crucially, the $r_j - k_j(s_{\le j})$ coordinates in
$D_j^{\mathrm{frame}}(s_{\le j})$ stay in $|0\rangle$ inside the shot's frame.
Per-action work scales with $r_j$ and $2^{k_j(s_{\le j})}$, remaining
independent of the total physical qubit count $n$. Because $k_j(s_{\le j})$ can
vary by shot once a frame starts, the plan's reported `peak_active_width`
becomes an upper bound rather than an exact width reached by every trajectory.

## Sign-Splitting Commuting T Regions

Static [stabilizer optimization](stabilizer-optimization.md#simplifying-rotations)
cancels or merges $T$ gates only when their signs are fixed across all shots.
When a Pauli fault, a readout flip on feedback, or an uncompensated stabilizer
measurement flips a rotation's sign by a Boolean expression $t(s_{\le j})$, the
cancellation no longer holds statically across trajectories.

Writing a Pauli rotation by Bloch angle $\theta$ as
$R_P(\theta) = \exp(-i\theta P / 2)$, a $T$-family rotation has
$\theta = \pm\pi/4$ ($\pm 0.25$ half-turns in Clifft's circuit syntax). Flipping
its sign differs from the fixed-sign rotation by a Clifford $\pi/2$ rotation:

$$
\exp\!\left(-i\tfrac{\pi}{8}(-1)^{t} P\right)
=
\exp\!\left(+i\tfrac{\pi}{4}\, t\, P\right)
\exp\!\left(-i\tfrac{\pi}{8} P\right).
$$

This identity is specific to the third level of the Clifford hierarchy:
doubling a $\theta = \pi/4$ rotation produces a Clifford $\pi/2$ rotation
$\exp(+i\tfrac{\pi}{4}\, t\, P)$, whereas doubling a generic continuous angle
$\theta$ leaves a non-Clifford correction $\exp(+i\theta\, t\, P)$.

With `runtime_frame`, the planner applies this split to each region of
pairwise-commuting $T$-family rotations whose coordinates have clean entry:

1. Resolve each rotation axis $P$ against the symbolic Pauli frame to separate
   its noiseless reference sign ($s = 0$) from its per-shot flip expression
   $t(s)$.
2. Reduce the fixed-sign rotations $\exp(-i\tfrac{\pi}{8} P)$ against the
   dormant stabilizers of the noiseless reference, using the same
   phase-polynomial reduction as the static optimizer. This leaves a reduced
   core of active width $k \le r$ together with any static Clifford correction.
3. Emit the conditional quarter turns $\exp(+i\tfrac{\pi}{4}\, t\, P)$ as
   [`CONDITIONAL_CLIFFORD`](../reference/compiler-ir.md#conditional_clifford)
   actions over the $r$ coordinates the region touches.

Clean entry means that incoming trajectories on the region's coordinates differ
from the noiseless reference by at most a Pauli—that is, $R_j$ holds no live
non-Pauli Clifford dependence on those coordinates. Under clean entry, the
fixed-sign reduction applies to every shot, the conditional Cliffords update
only $R_j$, and the dense active width stays bounded by the noiseless core
width $k$.

That guarantee does not extend automatically to a second, non-commuting $T$
region touching coordinates where $R_j$ still carries a shot-dependent Clifford:
conjugating later $T$ gates through a shot-dependent Clifford changes their
axes and can create genuine non-Clifford rank on faulty shots. Operations
overlapping live frame coordinates therefore skip the fixed-sign reduction and
run one at a time through the frame.

## Frame Operations and Lifecycle

### Composing Commuting Corrections

The conditional Cliffords generated by a single commuting $T$ region pairwise
commute, so corrections about the same Pauli compose before the planner emits
them:

- Two corrections with the same condition bit combine into either a conditional
  Pauli (absorbed into the symbolic Pauli frame like any other Pauli
  correction) or the identity.
- Two corrections with different condition bits stay in the plan, and a shot
  where both bits are true applies their sum.

### Operations Through a Live Frame

Once a frame starts, operations touching its $r$ coordinates execute through
three frame actions while operations supported entirely outside $F_j$ continue
as ordinary static actions:

- **[`CONDITIONAL_CLIFFORD`](../reference/compiler-ir.md#conditional_clifford):**
  When its condition expression evaluates true, composes the named Clifford
  rotation (`sqrt`, `pauli`, or `sqrt_dag`) into the shot's $2r$-row tableau.
  Active width and coefficients are untouched.
- **[`ROTATE_FRAME`](../reference/compiler-ir.md#rotate_frame):** Maps its
  Pauli through the shot's tableau. If the mapped Pauli acts only on currently
  active coordinates, the shot applies the rotation to the dense coefficient
  state. If it has $X$ or $Y$ support on a dormant frame coordinate, the shot
  promotes one dormant coordinate into the active state (increasing $k$ by one,
  up to the frame width) before rotating.
- **[`MEASURE_FRAME`](../reference/compiler-ir.md#measure_frame):** Maps its
  Pauli through the shot's tableau and branches into one of three cases:
  1. **Deterministic dormant outcome:** the image is a signed product of $Z$
     operators on dormant coordinates; the outcome is read from the tableau
     sign with no coefficient work.
  2. **Random dormant outcome:** the image has $X$ or $Y$ support on dormant
     coordinates only; the shot samples an unbiased coin flip and updates only
     the tableau.
  3. **Active outcome:** the image acts on active coordinates; the shot samples
     and collapses the dense state and removes one active coordinate.

### Inert-Z Cleanup

Before a commuting $T$ region reads its entry signs, the planner drops every
$Z$ factor that the symbolic Pauli frame carries on a dormant coordinate. Such
a $Z$ acts trivially on $|0\rangle$, so dropping it preserves the state while
preventing faults and measurement outcomes from earlier rounds from turning
into unnecessary conditional Cliffords in the new region.

### Full Frame Retirement

A frame does not have to persist until the end of the circuit. Every frame
measurement leaves a stabilizer whose sign is that measurement's branch symbol,
and that stabilizer remains valid until a later operation anticommutes with it.

When accumulated measurement stabilizers determine every coordinate of the
frame—for example, after measuring or resetting all qubits of a magic-state
factory—the planner maps each stabilizer to $Z$ on a dormant coordinate, moves
its sign into the symbolic Pauli frame, and emits
[`RETIRE_FRAME`](../reference/compiler-ir.md#retire_frame). Those measurements
leave no active coordinates in the frame, so `RETIRE_FRAME` simply resets each
shot's tableau to the identity. Subsequent actions return to static
coordinates, and a later $T$ region starts a fresh frame from the reference
state.

### Partial Coordinate Release

Often measurements fix only part of a live frame—for instance, a factory's
ancillas are measured and reset while its output qubits remain unmeasured. At
the start of the next $T$ region, the planner releases each coordinate pinned
by a known stabilizer $G$:

1. The planner changes static coordinates so $G$ becomes $Z$ on the last frame
   coordinate, transfers its sign into the symbolic Pauli frame, and shrinks
   the frame by one coordinate via
   [`RELEASE_FRAME`](../reference/compiler-ir.md#release_frame).
2. Because $G$ came from a measurement that left its coordinate dormant and
   nothing since has anticommuted with it, every shot's tableau maps $G$ to a
   product of $Z$ operators on dormant coordinates.
3. Each shot's tableau follows the planner's coordinate change, collects that
   $Z$ product onto a single dormant coordinate $u$ using `CX` updates, and
   drops $Z_u$ from every other row (which acts as the identity on $|0\rangle$).

That decouples both the released coordinate and $u$ from the rest of the frame.
Because rotations within the new region commute, the planner reduces the
rotations supported on released and dormant coordinates cleanly, then applies
rotations that still touch the live remainder of the frame afterwards.

## Execution, Sharing, and Cost Tradeoffs

### Lazy Active-Width Growth

Because a frame plan's `peak_active_width` is an upper bound that many shots
never reach, the scalar executor allocates its coefficient buffer for the
plan's initial active-width capacity and grows storage only at explicit
activation boundaries when a shot promotes beyond its current capacity.
Ordinary per-shot dispatch remains allocation-free and exception-free.

### Shared-Trajectory Execution

In shared-trajectory execution, shots share a frame tableau alongside their
dense coefficient state. A Clifford conjugation update depends on the Pauli
bodies of tableau rows and not on their signs, so each shot keeps one packed
sign bit per row while the shared group holds the unsigned tableau. Shots split
into separate tableaus only where a conditional quarter turn fires on some
shots in a group and not others, or where measurements diverge.

### Cost Tradeoff

Tracking a $2r$-row tableau adds per-shot overhead that a static plan avoids.
On narrow circuits, tableau updates cost more than the dense amplitudes they
save. On wide noisy $T$ regions—where static planning grows active width into
the tens or exceeds the dense-state limit—trading $O(2^r)$ dense amplitudes for
$O(r^2)$ bit-tableau operations plus $O(2^k)$ core amplitudes yields large
memory and runtime reductions. That tradeoff is why `runtime_frame="auto"`
selects a frame plan only when the static plan exceeds the dense limit or is
wide enough for the width reduction to pay back the tableau overhead.
