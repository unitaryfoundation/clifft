# Acknowledgments and References

Clifft has benefited from open research and software that shaped its algorithms,
interfaces, and physical models. We acknowledge the following work and describe
how it contributed to Clifft.

## Stim

Stim's circuit format and compile-once, sample-many interfaces shaped Clifft's
frontend and sampling APIs. Clifft originally used Stim's C++ tableau
implementation; current production builds use Clifft's native Clifford
implementation. Stim continues to serve as an independent reference for
correctness tests and as a source of QEC circuit fixtures.

- Craig Gidney, ["Stim: a fast stabilizer circuit simulator"](https://doi.org/10.22331/q-2021-07-06-497),
  *Quantum* 5, 497 (2021).
- [Stim source](https://github.com/quantumlib/Stim).

## SOFT and SymFT

SOFT's generalized-stabilizer simulation and released magic-state cultivation
circuits informed Clifft's development and provided workloads for its examples
and benchmarks.

SymFT, the second-generation successor to SOFT, combines SOFT's
generalized-stabilizer simulation with Clifft's original dense active-state
representation. Clifft's current sampler adopts SymFT's symbolic
Clifford-Pauli-frame factorization, adaptive stabilizer-coordinate planning, and
direct multi-coordinate kernels. SymFT's packed cross-shot execution also
inspired Clifft's packed sampling path.

SymFT's [counts-focused CPU optimization work](https://github.com/haoliri0/SOFT/pull/19)
also motivated decoupling classical batch capacity from quantum state storage,
filtering shots with noise-only detector constraints before quantum evolution,
and skipping unused expectation probes in aggregate survivor sampling.

The [theoretical overview](theory/overview.md#provenance-and-references)
summarizes this lineage alongside Clifft's extensions. The
[symbolic sampling](updates/symbolic-sampling.md) and
[packed sampling](updates/packed-sampling.md) updates explain the adaptations.

- Riling Li et al., ["SOFT: a high-performance simulator for universal fault-tolerant quantum circuits"](https://arxiv.org/abs/2512.23037)
  (2025).
- Wang Fang, Huazhe Lou, and Riling Li, ["SymFT: Universal Fault-Tolerant Quantum Circuit Simulation via Symbolic Clifford-Pauli Frames and Stabilizer Coordinates"](https://arxiv.org/abs/2607.28600)
  (2026).
- [SOFT and SymFT source](https://github.com/haoliri0/SOFT).

## Microsoft QDK

QDK's skip-gate loss sampler supplied performance and differential-correctness
comparisons during development of the online noncomputational backend. Its
stabilizer-branching implementation informed the comparison between runtime
Clifford-frame updates and ahead-of-time coordinate planning. The backend reuses
Clifft's native Pauli representation and dense active-state kernels.

- [Microsoft QDK](https://github.com/microsoft/qdk).
- [Shared Clifford frame and sparse amplitudes](https://github.com/microsoft/qdk/blob/7660f71a2edfff7934a82c9bea97050fe96f0511/source/simulators/src/stabilizer_simulator/branching_state.rs).

## Tsim

Tsim's Stim-compatible approach to universal noisy-circuit simulation informed
Clifft's circuit-format and interface design. Its open code and data enabled
direct comparisons in Clifft's original performance study.

Tsim's [closed sampling reconstruction](https://github.com/QuEraComputing/tsim/pull/203)
also informed Clifft's native global-reconstruction compiler through its
output-distribution formulation, forgotten commutant measurements, and
measurement-first active-width scheduling. Clifft implements Clifford dilation,
causal stabilizer dressing, and projection folding directly with its own parser
and tableau algebra. The MSC reconstruction regression inputs are preserved
copies of the noisy SOFT/Tsim benchmark corpus.

Tsim's [trajectory sharing](https://github.com/QuEraComputing/tsim/pull/198)
informed Clifft's reuse of quantum state evolution across shots,
measurement-driven group splitting, and per-shot pruning within shared groups.
Clifft combines this grouping model with its prepared active-Pauli kernels,
independent per-shot RNG streams, and bounded state-pool growth at explicit
dispatch boundaries.

- Rafael Haenel, Xiuzhe Luo, and Chen Zhao, ["Tsim: Fast Universal Simulator for Quantum Error Correction"](https://arxiv.org/abs/2604.01059)
  (2026).
- [Tsim source](https://github.com/QuEraComputing/tsim).

## SqaleSim

Infleqtion's SqaleSim motivated Clifft's leakage/loss instrument design and its
five-level neutral-atom modeling. The public schedules and noise model from the
Sqale study underpin Clifft's [logical Shor noise-sweep tutorial](guide/neutral-atom-leakage.md).
That tutorial compares matched model assumptions with Clifft's exact conditional
back-action.

- Rines et al., ["Demonstration of a Logical Architecture Uniting Motion and In-Place Entanglement"](https://arxiv.org/abs/2509.13247).
- [Public supplementary artifact](https://zenodo.org/records/17137995), including
  the circuits and noise model used for Figure 9.

## deltakit-stim

Riverlane's deltakit-stim inspired Clifft's configurable leakage partner effects,
including partner noise and leakage spreading. Its binary leakage ledger and
status-conditioned Pauli randomization also informed the fixed execution
path: Clifft prepares packed classical status/noise columns for a shared quantum plan,
with separate readout handling to preserve its classifier correlations. The
[partner-interactions guide](guide/partner-interactions.md) describes Clifft's
model and API.

- [deltakit-stim source and documentation](https://github.com/Deltakit/deltakit-stim).
- [Leakage frame implementation](https://github.com/Deltakit/deltakit-stim/blob/adbcf7ed2fc229e643f53e9d581161ce3d616f87/src/stim/simulators/frame_simulator.inl#L203).

## TOHPE

Clifft's phase-polynomial optimizer implements Vivien Vandaele's TOHPE algorithm
for reducing T count. The author's Rust implementation served as a validation
reference. Clifft supplies the surrounding state constraints, non-Clifford core
extraction, and Clifford correction.

- Vivien Vandaele, ["Lower T-count with faster algorithms"](https://doi.org/10.22331/q-2025-09-16-1860),
  *Quantum* 9, 1860 (2025), Algorithm 2.
- [Author's implementation](https://github.com/VivienVandaele/quantum-circuit-optimization),
  with the [revision used for validation](https://github.com/VivienVandaele/quantum-circuit-optimization/blob/231e6fe9f92d5bb1ebf7459c2a9233f5e74d148e/src/t_opt.rs#L79).

## Merlin

Serban Cercelescu, Mark Koch, and Arthur Pesah's Merlin paper and simulator
motivated extending Clifft's existing phase-polynomial optimization to measured
code-switching preparations. Their description of states using affine support
and cubic phase polynomials informed the investigation of fixed constraints
recovered after measurement and feedback, and of cancellations visible only
across complete phase regions. This motivated the bounded region expansion and
basis-selection work in Clifft's static optimizer. Clifft uses its own Pauli
constraint analysis and TOHPE synthesis; this pass does not implement Merlin's
DCP simulator or per-history specialization.

Clifft also directly reuses circuits from Merlin's code-switching generator.
The BT27 fixture validates measurement-feedback constraint recovery and bounded
phase-region expansion. The modified direct-X BT81 fixture validates 87-variable
phase collection, basis selection, and measurement-aware squeezing.
The [BT27](https://github.com/unitaryfoundation/clifft/blob/main/tests/fixtures/merlin_bt27.stim)
and [BT81](https://github.com/unitaryfoundation/clifft/blob/main/tests/fixtures/merlin_bt81_direct_x.stim)
fixture headers record the pinned generator revision, construction recipes,
and modifications. These generated circuits are included under Apache-2.0;
the headers also pin Merlin's upstream license revision.

- Serban Cercelescu, Mark Koch, and Arthur Pesah,
  ["Polynomial-time simulation of non-Clifford quantum error correction"](https://arxiv.org/abs/2610.06811)
  (2026), especially Sections II-III on affine-support phase-polynomial states
  and their evolution, and Section VI on quantum error correction.
- [Merlin source](https://github.com/mark-koch/merlin-sim),
  [code-switching generator at the pinned revision](https://github.com/mark-koch/merlin-sim/blob/097380fac1a3968ca47925146e211fe990f4c396/benchmarks/protocols/code_switching.py),
  and [Apache-2.0 license](https://github.com/mark-koch/merlin-sim/blob/01b8f34e94d3cf92d5a5a1d5165c6a586f7cedb5/LICENCE).

## Triorthogonal circuits

Matthew Cha of Riverlane assembled the triorthogonal circuit collection used
to evaluate Clifft's phase-polynomial optimization. The
[release post](updates/smaller-active-states.md#reduce-commuting-t-rotations)
reports the results. The code families and distillation protocols are described
in:

- Sergey Bravyi and Jeongwan Haah, ["Magic state distillation with low overhead"](https://arxiv.org/abs/1209.2426),
  *Physical Review A* 86, 052329 (2012).
- Jeongwan Haah and Matthew B. Hastings, ["Codes and Protocols for Distilling T, controlled-S, and Toffoli Gates"](https://arxiv.org/abs/1709.02832),
  *Quantum* 2, 71 (2018).

Clifft benchmarks the active width of detector-only and full-record reconstruction
using external [Bravyi–Haah circuits from Magna](https://github.com/itpyi/magna/tree/01ae9c2/examples)
and their [Stim translations](https://github.com/rafaelha/tsim-bench/tree/78298f4bf9203c6bcaabb09657431cc0d8354795/papers/2610.22315_magna).

## MQT Bench

Clifft's fixed-input 32-qubit Draper QFT adder fixture was generated with
MQT Bench. It provides an arithmetic workload for validating and benchmarking
arbitrary-angle rotation simplification, as described in
[Richer Noise Models, Smaller Active States](updates/smaller-active-states.md#simplify-arbitrary-angle-rotations).

- Nils Quetschlich, Lukas Burgholzer, and Robert Wille, ["MQT Bench: Benchmarking Software and Design Automation Tools for Quantum Computing"](https://doi.org/10.22331/q-2023-07-20-1062),
  *Quantum* 7, 1062 (2023).
- [MQT Bench source](https://github.com/munich-quantum-toolkit/bench).

## Pauli Frame Sparse Representation

Thomas Tuloup and Thomas Ayral's work informed Clifft's stratified
importance-sampling approach to rare-event estimation. Clifft's
[importance-sampling tutorial](guide/importance-sampling-tutorial.md) follows
their cultivation analysis by conditioning on fault count and weighting each
stratum by its probability.

- Thomas Tuloup and Thomas Ayral, ["Computing logical error thresholds with the Pauli Frame Sparse Representation"](https://arxiv.org/abs/2603.14670)
  (2026).

## Magic-state cultivation

The magic-state cultivation protocol and its released circuits, data, and
analysis tools underpin Clifft's cultivation examples and benchmarks. Clifft
uses artifacts from the original work as well as T-gate circuits distributed
with SOFT; the fixture headers and tutorials record their individual sources.

- Craig Gidney, Noah Shutty, and Cody Jones, ["Magic state cultivation: growing T states as cheap as CNOT gates"](https://arxiv.org/abs/2409.17595)
  (2024).
- [Code and circuits](https://github.com/Strilanc/magic-state-cultivation).
- [Published data](https://doi.org/10.5281/zenodo.13777072).

## Magna

Magna's circuit notation writes classically controlled gates by prefixing the
gate name with `C` and placing the classical control first (`CS c q`,
`CCZ c a b`). Clifft adopts that naming convention for
[conditioned gates](reference/gates.md#conditioned-gates) with Stim `rec[-k]`
controls, extending Stim's `CX`/`CY`/`CZ` feedback syntax to Clifford and
non-Clifford unitary gates while lowering non-Pauli conditions onto Clifft's
bounded runtime Clifford frame.

- Yifei Wang and Yingfei Gu, ["Magna: simulating magic state factories as cheaply as Clifford circuits"](https://arxiv.org/abs/2610.22315)
  (2026).
- [Magna source](https://github.com/itpyi/magna).

## Fold-transversal S circuits

Clifft reuses a distance-3 rotated surface-code circuit from Zihan Chen et al.'s
study of fold-transversal Clifford gates on neutral-atom arrays. Conditioning
both fold-transversal `S` layers on a single random coin bit provides an
end-to-end validation [fixture](https://github.com/unitaryfoundation/clifft/blob/main/tests/fixtures/chen_double_fold_s_d3.stim)
whose logical $X$ readout must match the coin bit in every noiseless shot at
zero dense active width. The fixture header records the pinned upstream
revision, circuit modifications, and MIT license.

- Zihan Chen et al., ["Transversal Logical Clifford gates on rotated surface codes with reconfigurable neutral atom arrays"](https://arxiv.org/abs/2412.01391)
  (2024).
- [Circuits and decoding code](https://github.com/Zihan-Chen-PhMA/Dynamical-S-gate-decoding).

## xoshiro256++

Clifft uses David Blackman and Sebastiano Vigna's xoshiro256++ random-number
generator, seeded with SplitMix64, for sampling. The implementation follows the
public reference code, providing a small per-shot state and deterministic
integer output across platforms.

- David Blackman and Sebastiano Vigna, ["Scrambled Linear Pseudorandom Number Generators"](https://doi.org/10.1145/3460772),
  *ACM Transactions on Mathematical Software* 47(4), Article 36 (2021).
- [xoshiro256++ reference implementation](https://prng.di.unimi.it/xoshiro256plusplus.c)
  and [SplitMix64 seeding implementation](https://prng.di.unimi.it/splitmix64.c).
