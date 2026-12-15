# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/), and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.15.0] - 2026-12-15

Clifft 0.15.0 extends classical feed-forward beyond Pauli corrections to every supported non-identity unitary gate and adds in-circuit decoding of measurement outcomes. An opt-in runtime Clifford frame (`runtime_frame="auto"` or `True` in `clifft.compile()`) supports non-Pauli corrections and can reduce active width when noise prevents T gates from cancelling, while Pauli feedback and computed record bits work with the default settings. The release also adds reusable CPU execution calibration and broader trajectory sharing on ordinary plans. See [Runtime Clifford Frames and Feed-Forward](https://unitaryfoundation.github.io/clifft/stable/updates/runtime-clifford-frames/) for the release overview and the [T Gate Teleportation tutorial](https://unitaryfoundation.github.io/clifft/stable/guide/t-gate-teleportation/) for an end-to-end feed-forward walkthrough.

### Added

- Added [conditioned gates](https://unitaryfoundation.github.io/clifft/stable/reference/gates/#conditioned-gates) for Clifford and non-Clifford operations with syntax inspired by [Magna](https://unitaryfoundation.github.io/clifft/stable/acknowledgments/#magna). For example, `CS rec[-1] 1` applies the S correction in T teleportation. Non-Pauli corrections require `runtime_frame="auto"` or `True` in `clifft.compile()`. Pauli feedback now supports `CY` and inverted controls (`!rec[-1]`) with the default settings, by @bachase-agent in [#787](https://github.com/unitaryfoundation/clifft/pull/787), [#794](https://github.com/unitaryfoundation/clifft/pull/794), and [#842](https://github.com/unitaryfoundation/clifft/pull/842).
- Added [computed record bits](https://unitaryfoundation.github.io/clifft/stable/reference/gates/#computed-record-bits) for corrections that depend on several measurements. Use `MPARITY` for parity or `CONTROL_TABLE` and `MCONTROL` for a decoder lookup, by @bachase-agent in [#787](https://github.com/unitaryfoundation/clifft/pull/787) and [#791](https://github.com/unitaryfoundation/clifft/pull/791).
- Added [runtime Clifford frames](https://unitaryfoundation.github.io/clifft/stable/guide/compilation/#runtime-clifford-frame-for-noisy-t-regions) (`runtime_frame="auto"` or `True` in `clifft.compile()`, defaulting to `False`) for noisy commuting T regions with up to 2,048 independent rotation axes, including frame retirement and coordinate release across repeated rounds. Frame plans support scalar and shared CPU execution, fixed-fault sampling, exact record probabilities, and `EXP_VAL` probes. Inspect `program.original_plan.uses_runtime_frame` and `program.runtime_frame_fallback_reason` to check frame selection, by @bachase-agent in [#709](https://github.com/unitaryfoundation/clifft/pull/709), [#761](https://github.com/unitaryfoundation/clifft/pull/761), [#770](https://github.com/unitaryfoundation/clifft/pull/770), [#771](https://github.com/unitaryfoundation/clifft/pull/771), [#772](https://github.com/unitaryfoundation/clifft/pull/772), [#773](https://github.com/unitaryfoundation/clifft/pull/773), [#774](https://github.com/unitaryfoundation/clifft/pull/774), [#785](https://github.com/unitaryfoundation/clifft/pull/785), and [#792](https://github.com/unitaryfoundation/clifft/pull/792).
- Added [reusable CPU execution settings](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/#reusing-a-calibrated-configuration). Calibration compares noise preparation and grouping as well as batching and sharing. Pass `execution=result.execution` to reuse the settings without recalibrating, by @bachase-agent in [#801](https://github.com/unitaryfoundation/clifft/pull/801) and [#844](https://github.com/unitaryfoundation/clifft/pull/844).

### Changed

- **Breaking, CPU tuning:** Replace `batch_size="tune"` with [`execution="tune"`](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/#budgeted-calibration) in `sample()`, `sample_detectors()`, `sample_survivors()`, `sample_k()`, and `sample_k_survivors()`. Fixed execution in `clifft.noncomp` still uses `batch_size="tune"`, by @bachase-agent in [#801](https://github.com/unitaryfoundation/clifft/pull/801).
- **Breaking, compiler passes:** `compile()` on CPU, CUDA, and HIP now rejects `RemoveNoisePass` and `DropNonUnitaryPass` in `hir_passes`. [Run these passes on the traced HIR](https://unitaryfoundation.github.io/clifft/stable/guide/compilation/#optimize-the-hir) with `passes.run(hir)`, then call `lower(hir)`, by @bachase-agent in [#815](https://github.com/unitaryfoundation/clifft/pull/815).
- **Breaking, rotation angles:** Clifft now rounds [Pauli rotations](https://unitaryfoundation.github.io/clifft/stable/reference/gates/#continuous-rotations) within `1e-12` half-turns of `T` or `T_DAG` to the exact angle before fusion. They appear in the HIR as `T_GATE` with an `is_dagger` flag. Use a larger offset to preserve a deliberate overrotation, by @bachase-agent in [#802](https://github.com/unitaryfoundation/clifft/pull/802).

### Performance

- Measured default-mode speedups over v0.14 of 31.3x (1 core) and 19.5x (8 cores) on `BT27`, 3.06x / 2.57x on `BT81`, 18%-43% on fold-transversal `d=3`, and 12%-23% on cultivation `d=3`, with 41 of 76 matched pairs within 2% and a regression on `Draper adder m16` (-18.6% / -8.4%, where local profiling implicates code placement); see [Performance](https://unitaryfoundation.github.io/clifft/stable/guide/performance/#changes-in-v015).
- Absorbed symbolic dormant-coordinate promotion signs into the Pauli frame on ordinary plans, reducing shared-trajectory group splits and enabling automatic sharing on wider circuits. This preserves sampling distributions while potentially changing individual fixed-seed samples, by @bachase-agent in [#788](https://github.com/unitaryfoundation/clifft/pull/788).
- Commuted and fused rotations across conditioned gates and rescheduled independent teleportations to reuse active qubits; in a test with 60 noiseless T teleportations written in layers, the scheduled circuit needs just one active qubit at a time, by @bachase-agent in [#819](https://github.com/unitaryfoundation/clifft/pull/819), [#821](https://github.com/unitaryfoundation/clifft/pull/821), and [#838](https://github.com/unitaryfoundation/clifft/pull/838).
- Carried axis signs on conditional Clifford turns to preserve trajectory sharing in runtime Clifford frames, and enabled automatic sharing for frame plans with `EXP_VAL` outputs, by @bachase-agent in [#818](https://github.com/unitaryfoundation/clifft/pull/818) and [#831](https://github.com/unitaryfoundation/clifft/pull/831).

### Fixed

- Reduced angles modulo four half-turns before fusion so that adding a large rotation no longer rounds away a small one, by @bachase-agent in [#804](https://github.com/unitaryfoundation/clifft/pull/804).
- Allowed non-ASCII text in Stim comments, by @bachase-agent in [#826](https://github.com/unitaryfoundation/clifft/pull/826).

### Testing

- Checked conditioned gates against Qiskit Aer, verified decoded Steane T teleportation against separate correction branches with noisy readout, covered noisy feedback and multi-word postselection in shared runtime frames, and added runtime Clifford-frame workloads to the CPU benchmark canary, by @bachase-agent in [#784](https://github.com/unitaryfoundation/clifft/pull/784), [#787](https://github.com/unitaryfoundation/clifft/pull/787), [#791](https://github.com/unitaryfoundation/clifft/pull/791), [#794](https://github.com/unitaryfoundation/clifft/pull/794), [#841](https://github.com/unitaryfoundation/clifft/pull/841), and [#845](https://github.com/unitaryfoundation/clifft/pull/845).

### Documentation

- Added the [Runtime Clifford Frames and Feed-Forward](https://unitaryfoundation.github.io/clifft/stable/updates/runtime-clifford-frames/) development blog post, upgraded the Performance guide and interactive throughput widget to `clifft-bench/throughput/v3` (adding survivor records and repetition variability flags), and refreshed `README.md` for v0.15.0, by @bachase-agent in [#849](https://github.com/unitaryfoundation/clifft/pull/849).
- Added the [T Gate Teleportation with Classical Feed-Forward](https://unitaryfoundation.github.io/clifft/stable/guide/t-gate-teleportation/) tutorial, the [Runtime Clifford Frames](https://unitaryfoundation.github.io/clifft/stable/theory/runtime-clifford-frame/) theory guide, and refreshed compilation, pass, and CPU execution documentation for v0.15.0, by @bachase-agent in [#778](https://github.com/unitaryfoundation/clifft/pull/778), [#846](https://github.com/unitaryfoundation/clifft/pull/846), and [#848](https://github.com/unitaryfoundation/clifft/pull/848).

## [0.14.0] - 2026-11-24

Clifft 0.14.0 introduces global sampling reconstruction, shared trajectory execution, selective and bit-packed CPU outputs, runtime AVX2/AVX-512 batch dispatch, and automatic compilation and sampling defaults that select narrower plans and faster execution paths without configuration. Both global sampling reconstruction and shared trajectory execution draw inspiration from QuEra's [Tsim](https://github.com/QuEraComputing/tsim); see [Acknowledgments](https://unitaryfoundation.github.io/clifft/stable/acknowledgments/#tsim). Compilation and wide-circuit scaling also improve substantially through sparse HIR Pauli masks, unified wide phase synthesis, and faster active-width scheduling. See [Smaller Plans, Shared Trajectories](https://unitaryfoundation.github.io/clifft/stable/updates/smaller-plans-shared-trajectories/) for the release walkthrough and examples.

Thanks to Rafael Haenel (@rafaelha) for proposing an initial ZX-calculus-based reconstruction contribution in [#606](https://github.com/unitaryfoundation/clifft/pull/606), and to David Ryan (@ddri) for absorbing inverted measure-reset targets into the Clifford frame and bounding OpenQASM 2 expression nesting depth.

### Added

- Added global sampling reconstruction via `compile(..., reconstruction="auto")` (with `True` and `False` overrides), inspired by QuEra's Tsim, to prepare narrower output-specific CPU sampling plans for noisy Clifford+T, arbitrary-angle rotation, and 3-qubit Pauli-noise circuits while preserving joint output distributions and postselection acceptance. Compilation can succeed for output modes brought below the dense-state limit even when the original plan overflows. Inspect compiled plans with `Program.sampling_plan(keep_records=...)` and `Program.original_plan` (`PlanView`). See [Global reconstruction for sampling](https://unitaryfoundation.github.io/clifft/stable/guide/compilation/#global-reconstruction-for-sampling) and [Inspect sampling cost](https://unitaryfoundation.github.io/clifft/stable/guide/compilation/#inspect-sampling-cost), by @bachase-agent in [#603](https://github.com/unitaryfoundation/clifft/pull/603), [#666](https://github.com/unitaryfoundation/clifft/pull/666), [#716](https://github.com/unitaryfoundation/clifft/pull/716), [#730](https://github.com/unitaryfoundation/clifft/pull/730), and [#736](https://github.com/unitaryfoundation/clifft/pull/736).
- Added shared trajectory execution natively to `sample()`, `sample_detectors()`, and `sample_survivors()`, inspired by QuEra's Tsim, so shots following equivalent quantum trajectories share coefficient evolution while retaining independent per-shot classical records and early postselection pruning. Added keyword-only controls (`sharing`, `group_by_noise`, `noise_preparation`, and `max_worker_state_bytes`), `NoisePreparation`, read-only `result.execution` (`SamplingExecution`) summaries, and shared-vs-ordinary comparison in `batch_size="tune"`. See [Shared trajectory execution](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/#shared-trajectory-execution), by @bachase-agent in [#676](https://github.com/unitaryfoundation/clifft/pull/676), [#677](https://github.com/unitaryfoundation/clifft/pull/677), [#697](https://github.com/unitaryfoundation/clifft/pull/697), [#707](https://github.com/unitaryfoundation/clifft/pull/707), [#710](https://github.com/unitaryfoundation/clifft/pull/710), [#736](https://github.com/unitaryfoundation/clifft/pull/736), and [#755](https://github.com/unitaryfoundation/clifft/pull/755).
- Added selective record retention (`keep_records=True/"all"`, `"syndromes"`, `"measurements"`, or `False` for survivor counts) and Stim-compatible little-endian `b8` output packing (`bit_packed=True`) across CPU sampling functions, along with `clifft.sample_detectors()` and `SampleResult.retained_shots` / `SampleResult.bit_packed`. See [Select and pack outputs](https://unitaryfoundation.github.io/clifft/stable/guide/simulation/#select-and-pack-outputs), by @bachase-agent in [#701](https://github.com/unitaryfoundation/clifft/pull/701).

### Changed

- **Breaking, automatic compilation and sampling defaults:** `clifft.compile()` now defaults to `reconstruction="auto"` and includes a bounded `ActiveWidthSchedulePass` in the default HIR pipeline; when reconstruction is selected, `Program` metrics and inspection describe full-output sampling (use `Program.original_plan` for exact queries, replay, and fixed-fault sampling). `sample()`, `sample_detectors()`, and `sample_survivors()` now automatically choose between scalar, packed, and shared execution (including unpostselected noisy plans whose shots stay on few trajectories), expand automatic packing and noise-preparation selection, and account for terminal postselection and worker budgets. Output distributions are preserved, but compiled plans, compile time, and fixed-seed samples can change across versions or thread counts. To keep v0.13 behavior, pass `reconstruction=False` and a `HirPassManager` without `ActiveWidthSchedulePass` to `compile()`, and `sharing=False` with a numeric `batch_size` (or `batch_size=1` for scalar execution) when sampling; pass `min_equal_width=0` and `search_budget=None` to restore unbounded scheduler search. See [Compiling Circuits](https://unitaryfoundation.github.io/clifft/stable/guide/compilation/) and [CPU Execution and Tuning](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/), by @bachase-agent in [#666](https://github.com/unitaryfoundation/clifft/pull/666), [#669](https://github.com/unitaryfoundation/clifft/pull/669), [#707](https://github.com/unitaryfoundation/clifft/pull/707), [#710](https://github.com/unitaryfoundation/clifft/pull/710), [#711](https://github.com/unitaryfoundation/clifft/pull/711), [#736](https://github.com/unitaryfoundation/clifft/pull/736), and [#755](https://github.com/unitaryfoundation/clifft/pull/755).
- **Breaking, zero-shot survivor outputs:** Zero-shot survivor calls on CPU, CUDA, and HIP now return a zero-filled `observable_ones` array of shape `(num_observables,)` instead of an empty array, and GPU free survivor functions succeed without a device for zero shots. Check `result.total_shots == 0` to detect an empty run, by @bachase-agent in [#674](https://github.com/unitaryfoundation/clifft/pull/674).
- **Breaking, inverted measure-reset targets:** Inverted `MR`, `MRX`, and `MRY` targets are now absorbed into the Clifford frame rather than encoded as probability-1 readout noise, preserving noiseless reference outcomes and preventing `sample_k()` from counting deterministic inversions as faults. They no longer contribute synthetic entries to `Program.noise_site_probabilities` or external readout inputs; omit them from external inputs and count only explicit noise sites when selecting `sample_k()` strata, by @ddri in [#675](https://github.com/unitaryfoundation/clifft/pull/675).
- **Breaking, OpenQASM 2 parser:** Gate-argument expressions nested 100 or more levels deep now raise `ParseError` to prevent native stack overflow, matching the `REPEAT` nesting limit. Flatten deeply nested expressions, by @ddri in [#673](https://github.com/unitaryfoundation/clifft/pull/673).

### Performance

- Measured an 11.1x median speedup on one core (1.74x-65.0x) and 9.83x on eight cores (1.08x-58.2x) over v0.13 across all nine paired survivor-count workloads using Clifft's default compiler and sampling settings, extending the six-circuit QEC history to a 134x median chained speedup over v0.1; see [Performance](https://unitaryfoundation.github.io/clifft/stable/guide/performance/#changes-in-v014).
- Dispatched packed batch coefficient kernels to AVX2 and AVX-512 at runtime inside standard x86-64-v2 wheels and computed the packed collapse normalization scale once per lane, by @bachase-agent in [#754](https://github.com/unitaryfoundation/clifft/pull/754) and [#757](https://github.com/unitaryfoundation/clifft/pull/757).
- Stored shared trajectory groups as contiguous lane ranges and split groups by visiting only disagreeing lanes, cached output-specific plans, early checks, noise metadata, and grouping keys on `Program` at first use, packed shared measurement and readout draws, packed shared states into contiguous 64-byte-aligned slabs, and retained idle shared workers in a bounded 512 MiB LRU cache, by @bachase-agent in [#689](https://github.com/unitaryfoundation/clifft/pull/689), [#692](https://github.com/unitaryfoundation/clifft/pull/692), [#735](https://github.com/unitaryfoundation/clifft/pull/735), and [#758](https://github.com/unitaryfoundation/clifft/pull/758).
- Scaled global reconstruction to large Clifford-tail cultivation circuits by splitting trailing pure-Clifford suffixes, pruning dead-qubit faults, storing sparse fault signs, and bounding lowering memory; added same-sign rotation fusion and Clifford-angle folding inside reconstruction to remove redundant rotations and sign bits, by @bachase-agent in [#690](https://github.com/unitaryfoundation/clifft/pull/690), [#719](https://github.com/unitaryfoundation/clifft/pull/719), and [#745](https://github.com/unitaryfoundation/clifft/pull/745).
- Stored HIR Pauli masks sparsely and eliminated register-wide scans across `ActiveWidthSchedulePass`, `StatevectorSqueezePass`, reconstruction, and planning, and unified `PhasePolynomialPass` synthesis across regions up to 128 independent rotation axes, by @bachase-agent in [#693](https://github.com/unitaryfoundation/clifft/pull/693), [#698](https://github.com/unitaryfoundation/clifft/pull/698), [#702](https://github.com/unitaryfoundation/clifft/pull/702), [#717](https://github.com/unitaryfoundation/clifft/pull/717), and [#730](https://github.com/unitaryfoundation/clifft/pull/730).
- Hoisted immutable active-state size and Pauli masks out of coefficient loops in AVX-512 high-pivot rotation kernels, by @bachase-agent in [#657](https://github.com/unitaryfoundation/clifft/pull/657).

### Fixed

- Shared a single portable orbit-range kernel between serial and OpenMP-parallel fused rotations so `CLIFFT_FORCE_ISA=scalar` produces identical floating-point results regardless of intra-shot worker count under Clang Release builds, by @bachase-agent in [#747](https://github.com/unitaryfoundation/clifft/pull/747).
- Fixed `SITE_SPARSE` and `SITE_ROWS` noise preparation on plans containing zero-probability noise channels, by @bachase-agent in [#711](https://github.com/unitaryfoundation/clifft/pull/711).

### Testing

- Expanded shared conformance to reconstructed CPU sampling against exact categorical noise histories and Qiskit Aer references, tightened reconstructed output-probability checks to branch-relative tolerances (`2e-12`), added rare-fault mass and planted cultivation fault checks, and validated importance sampling by independently enumerating complete small categorical noise models, by @bachase-agent in [#668](https://github.com/unitaryfoundation/clifft/pull/668), [#670](https://github.com/unitaryfoundation/clifft/pull/670), [#726](https://github.com/unitaryfoundation/clifft/pull/726), and [#729](https://github.com/unitaryfoundation/clifft/pull/729).
- Added differential scale, multiword (>64-qubit), width 6-8 packed/shared, width-0 postselected, and bare-default pipeline coverage across QEC/cultivation fixtures and shared sampling canaries, by @bachase-agent in [#688](https://github.com/unitaryfoundation/clifft/pull/688) and [#748](https://github.com/unitaryfoundation/clifft/pull/748).

### Documentation and CI

- Updated the Performance guide, interactive throughput widget (`clifft-bench/throughput/v2` with output-mode and 1/8-core controls), `README.md`, and historical `v0.1`–`v0.14` speedup figures for v0.14.0, by @bachase-agent in [#759](https://github.com/unitaryfoundation/clifft/pull/759).
- Added Release `CLIFFT_FORCE_ISA=scalar` and Intel SDE `CLIFFT_FORCE_ISA=avx512` C++ and Python checks to `release-cpp-smoke`, reduced Python CI duplication by running expensive cases in Linux Release and full installed-wheel suites on `main`, and updated testing, compilation, sampling, and acknowledgments documentation for reconstruction and shared execution, by @bachase-agent in [#664](https://github.com/unitaryfoundation/clifft/pull/664) and [#748](https://github.com/unitaryfoundation/clifft/pull/748).

## [0.13.0] - 2026-11-04

Clifft 0.13.0 adds reusable, batched execution for eligible leakage and loss models and an opt-in online backend that handles changes to later gates without recompiling during a shot. Compiler improvements use measurement, feedback, and postselection to simplify more non-Clifford operations. See [Improved Leakage and Loss Sampling Throughput](https://unitaryfoundation.github.io/clifft/stable/updates/sampling-through-leakage-and-loss/) for the development story and examples.

### Added

- Added `noncomp.compile(circuit, model)` and reusable `NonComputationalProgram` objects. Automatic selection uses a fixed compiled plan for eligible models and trajectories otherwise; `program.explain()` describes the choice. Fixed execution supports scalar and packed sampling, non-Clifford gates, and `batch_size="tune"`. See [Compiling and Execution](https://unitaryfoundation.github.io/clifft/stable/guide/leakage-and-loss/#compiling-and-execution), by @bachase-agent in [#590](https://github.com/unitaryfoundation/clifft/pull/590), [#609](https://github.com/unitaryfoundation/clifft/pull/609), [#610](https://github.com/unitaryfoundation/clifft/pull/610), and [#635](https://github.com/unitaryfoundation/clifft/pull/635).
- Added explicit `execution="online"` for leakage and loss sampling. It evolves the Clifford frame and active state during each shot, avoiding trajectory recompilation when jumps change later operations. It runs scalar shots with optional cross-shot parallelism and skips compiler optimization passes, so compare active width and sampling time for your circuit. Automatic selection does not choose online execution. See [Online Execution](https://unitaryfoundation.github.io/clifft/stable/guide/leakage-and-loss/#online-execution), by @bachase-agent in [#640](https://github.com/unitaryfoundation/clifft/pull/640).
- Extended phase and rotation simplification to recover known stabilizers after measurement and feedback. Phase optimization also uses supported postselected measurements, searches larger commuting T regions, and removes rotations that cannot affect any remaining recorded output. See [Optimization Passes](https://unitaryfoundation.github.io/clifft/stable/reference/passes/#constraints-from-measurement-and-feedback), by @bachase-agent in [#552](https://github.com/unitaryfoundation/clifft/pull/552) and [#576](https://github.com/unitaryfoundation/clifft/pull/576).
- Added `default_hir_pass_manager(overrides=[...])` to customize individual default compiler passes while retaining the other passes and their order, by @bachase-agent in [#569](https://github.com/unitaryfoundation/clifft/pull/569).

### Changed

- **Breaking, leakage/loss outputs:** `noncomp.sample()` now defaults to `final_status=False`, leaving `result.final_status` as `None`. Pass `final_status=True` to retain detailed per-qubit final statuses. Automatic execution and batching can also change fixed-seed samples; choose an explicit execution strategy and batch size when recording a reproducible configuration, by @bachase-agent in [#610](https://github.com/unitaryfoundation/clifft/pull/610).
- **Breaking, compiler defaults:** `PhasePolynomialPass.max_variables` increases from 32 in v0.12 to 128. Use `default_hir_pass_manager(overrides=[clifft.PhasePolynomialPass(max_variables=32)])` to retain the previous collection limit. The new optimizations preserve measurement and survivor distributions but can change compiled plans and fixed-seed samples, by @bachase-agent in [#552](https://github.com/unitaryfoundation/clifft/pull/552) and [#576](https://github.com/unitaryfoundation/clifft/pull/576).
- **Breaking, automatic batching:** Postselected `batch_size="auto"` calls with peak active width 0-4 and at least 64 shots now use packed execution and can return different fixed-seed samples. Pass `batch_size=1` to retain scalar execution, by @bachase-agent in [#566](https://github.com/unitaryfoundation/clifft/pull/566).
- **Breaking, input validation:** Malformed operands and invalid noise arguments now fail during parsing. Single-probability noise instructions require exactly one finite probability in `[0, 1]`; use explicit `(0)` instead of omitting the argument, by @bachase-agent in [#597](https://github.com/unitaryfoundation/clifft/pull/597).
- **Breaking, macOS wheels:** New arm64 wheels require macOS 15 or newer. Users on macOS 14 must upgrade or use an older Clifft release, by @bachase-agent in [#643](https://github.com/unitaryfoundation/clifft/pull/643).

### Performance

- Measured 223x the v0.12 throughput on 15-to-1 distillation, 16.2x on Reed–Muller, and an 8.21% gain on the fixed-input Draper adder across the single-core release benchmark suite; see [Performance](https://unitaryfoundation.github.io/clifft/stable/guide/performance/#changes-in-v013).
- Skipped packed noise sampling for plans without quantum-noise sites, preserving RNG state and symbol finalization, by @bachase-agent in [#655](https://github.com/unitaryfoundation/clifft/pull/655).
- Reduced fixed leakage/loss sampling overhead by compiling and batching classical status, noise, and readout work and applying peephole fusion to fixed quantum plans. Automatic batch selection now accounts for classical work and memory, by @bachase-agent in [#605](https://github.com/unitaryfoundation/clifft/pull/605), [#625](https://github.com/unitaryfoundation/clifft/pull/625), [#629](https://github.com/unitaryfoundation/clifft/pull/629), and [#636](https://github.com/unitaryfoundation/clifft/pull/636).
- Reduced packed rotation-sign preparation and output-transposition overhead, and skipped unused scalar expectation-value probes, by @bachase-agent in [#572](https://github.com/unitaryfoundation/clifft/pull/572), [#593](https://github.com/unitaryfoundation/clifft/pull/593), and [#626](https://github.com/unitaryfoundation/clifft/pull/626).

### Fixed

- Accepted signed Pauli factors in `R_PAULI` and classical record operands in either position of `CZ`, including valid record-record pairs, by @bachase-agent in [#651](https://github.com/unitaryfoundation/clifft/pull/651).
- Clamped folded noise probabilities at one to avoid roundoff producing invalid totals, by @bachase-agent in [#631](https://github.com/unitaryfoundation/clifft/pull/631).
- Rejected non-integer CPU replay inputs instead of silently converting them, by @bachase-agent in [#618](https://github.com/unitaryfoundation/clifft/pull/618).

### Testing

- Added weighted replay of leakage/loss histories against an independent physical-state reference, including rare events, state-dependent filtering, heralds, recapture, reset, and feedback. Extended state-reuse checks across repeated shots, by @bachase-agent in [#620](https://github.com/unitaryfoundation/clifft/pull/620), [#644](https://github.com/unitaryfoundation/clifft/pull/644), and [#650](https://github.com/unitaryfoundation/clifft/pull/650).
- Applied shared structured circuit tests to fixed, trajectory, and online execution, with independent Aer and Stim references where applicable, by @bachase-agent in [#648](https://github.com/unitaryfoundation/clifft/pull/648).
- Strengthened compiler equivalence checks for recoverable stabilizers, noise and measurement barriers, and wide phase-polynomial regions, by @bachase-agent in [#579](https://github.com/unitaryfoundation/clifft/pull/579) and [#580](https://github.com/unitaryfoundation/clifft/pull/580).

### Documentation and CI

- Added interactive CPU throughput charts with simulator controls, measurement details, and circuit-source links, retaining static figures and complete data tables without JavaScript. See [Performance](https://unitaryfoundation.github.io/clifft/stable/guide/performance/), by @bachase-agent in [#661](https://github.com/unitaryfoundation/clifft/pull/661).
- Reworked the leakage/loss guides around model behavior and execution choices, clarified coherent-error reference normalization, and added a development-blog index, by @bachase-agent in [#588](https://github.com/unitaryfoundation/clifft/pull/588), [#608](https://github.com/unitaryfoundation/clifft/pull/608), and [#637](https://github.com/unitaryfoundation/clifft/pull/637).
- Added core-wheel smoke tests on Python 3.15, reduced routine CI test time, and documented how to publish performance results from one benchmark run, by @bachase-agent in [#592](https://github.com/unitaryfoundation/clifft/pull/592), [#594](https://github.com/unitaryfoundation/clifft/pull/594), and [#649](https://github.com/unitaryfoundation/clifft/pull/649).
- Compared performance-canary results against each PR's merge-base so newer base-branch changes do not distort the comparison, by @bachase-agent in [#654](https://github.com/unitaryfoundation/clifft/pull/654).

## [0.12.0] - 2026-10-13

Clifft 0.12.0 extends leakage and loss modeling with status probes and configurable effects on gate partners, adds two default compiler passes that find smaller active states, and introduces opt-in CPU batch tuning. See [Richer Noise Models, Smaller Active States](https://unitaryfoundation.github.io/clifft/stable/updates/smaller-active-states/) for examples.

Thanks to Daniel Gaskins (@danielgaskins) for removing the unused permissive Qiskit converter and simplifying the reference-test infrastructure.

### Added

- Added `HERALD_LEAKAGE_EVENT` and `HERALD_LOSS_EVENT` status probes that write measurement-record bits for detectors, observables, and feedback. See [Nondestructive Status Checks](https://unitaryfoundation.github.io/clifft/stable/guide/leakage-and-loss/#nondestructive-status-checks), by @bachase in [#533](https://github.com/unitaryfoundation/clifft/pull/533).
- Added opt-in `PartnerEffect` defaults, directional `InteractionRule` overrides, and explicit annotations for Pauli noise on gate partners and leakage spreading from leaked sources. See [Partner Interactions](https://unitaryfoundation.github.io/clifft/stable/guide/partner-interactions/), by @bachase in [#542](https://github.com/unitaryfoundation/clifft/pull/542).
- Added default `PhasePolynomialPass` optimization to reduce commuting T rotations using the known input state and TOHPE synthesis. See [Optimization Passes](https://unitaryfoundation.github.io/clifft/stable/reference/passes/), by @bachase in [#545](https://github.com/unitaryfoundation/clifft/pull/545).
- Added default `RotationSimplificationPass` optimization to combine equivalent arbitrary-angle rotations on the prepared state and absorb resulting Clifford operations, by @bachase in [#549](https://github.com/unitaryfoundation/clifft/pull/549).
- Added `batch_size="tune"` with a keyword-only `tuning_budget_seconds` budget to the four fixed-plan CPU sampling functions. Calibration runs before the requested shots and reports reusable settings in `result.batch_tuning`. See [CPU Execution and Tuning](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/#budgeted-batch-calibration), by @bachase in [#551](https://github.com/unitaryfoundation/clifft/pull/551).

### Changed

- **Breaking, default compiler behavior:** The default HIR pipeline now adds `PhasePolynomialPass` and `RotationSimplificationPass` between fusion and squeezing. Compiled plans and fixed-seed samples can change while distributions are preserved. To retain the previous pass selection, supply a `HirPassManager` containing `PeepholeFusionPass` and `StatevectorSqueezePass`; `hir_passes=None` still disables all HIR optimization. `ActiveWidthSchedulePass` remains opt-in, and leakage/loss continuations retain their existing pass selection, by @bachase in [#545](https://github.com/unitaryfoundation/clifft/pull/545) and [#549](https://github.com/unitaryfoundation/clifft/pull/549).

### Performance

- Reduced packed expectation-value copying overhead by processing small lane blocks, by @bachase in [#546](https://github.com/unitaryfoundation/clifft/pull/546).
- Reduced repeated memory accesses in packed noise sampling while preserving RNG draw order and seeded outputs, by @bachase in [#555](https://github.com/unitaryfoundation/clifft/pull/555).

### Testing

- Added exact phase-polynomial checks, independent Aer/Stim validation, and prepared and entangled arithmetic cases for the new compiler passes, by @bachase in [#545](https://github.com/unitaryfoundation/clifft/pull/545) and [#549](https://github.com/unitaryfoundation/clifft/pull/549).
- Extended sampling conformance tests to batch tuning, including calibration budgets, fallback, and isolation of trial shots, by @bachase in [#551](https://github.com/unitaryfoundation/clifft/pull/551).
- Added packed-noise RNG-state regression checks and bit-column view coverage, by @bachase in [#555](https://github.com/unitaryfoundation/clifft/pull/555).
- Removed the unused permissive Qiskit converter, retaining the strict independent unitary-reference path, by @danielgaskins in [#537](https://github.com/unitaryfoundation/clifft/pull/537).

### Documentation and CI

- Added local RC measurements on 1,037 noiseless triorthogonal circuits and credited Matthew Cha of Riverlane for assembling the collection, by @bachase in [#562](https://github.com/unitaryfoundation/clifft/pull/562).
- Added acknowledgments and references for research and software influences, by @bachase in [#560](https://github.com/unitaryfoundation/clifft/pull/560).
- Ran Linux default and scalar ISA checks in parallel and enforced routine GCC warning checks, by @bachase in [#534](https://github.com/unitaryfoundation/clifft/pull/534) and [#535](https://github.com/unitaryfoundation/clifft/pull/535).

## [0.11.0] - 2026-09-30

Clifft 0.11.0 adds an opt-in scheduler that searches for operation schedules with lower peak active width or less work at larger widths, defers scalar noise sampling until its first use, and introduces a Sinter-compatible sampler. Local single-thread scalar A/B measurements on four fixtures ranged from 0.86x to 2.31x sampling throughput with scheduling enabled, including both gains and a slowdown. See [Less Work per Shot in Clifft](https://unitaryfoundation.github.io/clifft/stable/updates/less-work-per-shot/) for the development story and local A/B measurements.

The matched single-core QEC campaign, using 0.11.0rc1 with scheduling enabled and independently calibrated batch sizes, records a 1.20x median per-workload throughput ratio over 0.10.0rc1 across six workloads. The coherent circuits improve by 2.52x and 2.21x, distillation by 1.30x, and cultivation at distance 5 by 1.10x; the other two workloads remain essentially unchanged. See [Performance](https://unitaryfoundation.github.io/clifft/stable/guide/performance/) for absolute rates, the SymFT and Stim comparisons, and measurement details.

The release extends the experimental AMD HIP backend with cooperative execution for wider active states and introduces an experimental NVIDIA CUDA backend. Thanks to @josemonsalve2 and AMD for the HIP contributions, and @FarLab for the CUDA backend. Both backends require explicit source builds, are outside the stable API, and are never selected automatically.

The shared test suite now checks sampling features across supported CPU and GPU execution modes, and gives new backends the existing tests for the features they support. This expands coverage in both directions, with independent Stim and Qiskit Aer references where applicable.

### Added

- Added the opt-in `ActiveWidthSchedulePass`, available in Python and the Playground. It searches legal operation orders for lower peak active width or less estimated dense work at the same peak, including supported motion across Pauli noise. The pass adds compilation cost and can change seeded samples while preserving their distribution; it remains disabled by default. See [Compiling Circuits](https://unitaryfoundation.github.io/clifft/stable/guide/compilation/#active-width-scheduling), by @bachase in [#507](https://github.com/unitaryfoundation/clifft/pull/507).
- Added `clifft.sinter.PerfectionistSampler` for all-detector postselection on supported Clifford circuits. Each Sinter worker uses Clifft's counts-only survivor sampling with packed execution by default, returning shots, discards, and logical error counts. Install the optional `clifft[sinter]` extra; ordinary installations still require neither Stim nor Sinter. See [Using with Sinter](https://unitaryfoundation.github.io/clifft/stable/guide/sinter/), by @bachase in [#521](https://github.com/unitaryfoundation/clifft/pull/521).
- Extended the experimental AMD HIP backend with shared-memory and global-memory cooperative tiers for wider active states, automatic tier selection, and tier inspection in Python and C++. See the [HIP Backend](https://unitaryfoundation.github.io/clifft/stable/development/hip-backend/), by @josemonsalve2 in [#498](https://github.com/unitaryfoundation/clifft/pull/498).
- Added an experimental NVIDIA CUDA sampling backend and Python facade under `clifft.experimental.cuda`, validated on Hopper-class devices. Eligible ordinary and survivor sampling use FP64 or experimental FP32 coefficients, with thread-per-shot and cooperative block execution tiers. See the [CUDA Backend](https://unitaryfoundation.github.io/clifft/stable/development/cuda-backend/), by @FarLab in [#464](https://github.com/unitaryfoundation/clifft/pull/464) and [#466](https://github.com/unitaryfoundation/clifft/pull/466).

### Changed

- **Breaking, experimental HIP API:** `block_size` now defaults to `0` for automatic sizing. Pass `block_size=256` to retain the previous explicit default, by @josemonsalve2 in [#498](https://github.com/unitaryfoundation/clifft/pull/498).

### Performance

- Deferred scalar noise draws to compiler-precomputed first-use deadlines, allowing rejected shots to skip remaining noise work, by @bachase in [#491](https://github.com/unitaryfoundation/clifft/pull/491).
- Skipped internal columns that are no longer needed during final packed-survivor compaction, preserving output ordering and seeded results, by @bachase in [#524](https://github.com/unitaryfoundation/clifft/pull/524).

### Fixed

- Made the measurement dust threshold depend on coefficient precision in HIP and CUDA sampling and forced replay. FP32 uses an empirical relative cutoff to suppress rounding residue on impossible branches; it also treats sufficiently small genuine probabilities as zero. The FP64 cutoff is unchanged, by @josemonsalve2 in [#509](https://github.com/unitaryfoundation/clifft/pull/509).
- Isolated the macOS Python extension's OpenMP runtime to prevent symbol conflicts when Qiskit Aer loads its own runtime, with import-order and wheel checks, by @bachase in [#506](https://github.com/unitaryfoundation/clifft/pull/506).
- Allowed Sinter 1.15 in the optional extra so wheel-only installations remain possible when newer Sinter releases lack wheels, by @bachase in [#525](https://github.com/unitaryfoundation/clifft/pull/525).
- Scaled the Playground's active-width timeline to circuit activity, by @bachase in [#496](https://github.com/unitaryfoundation/clifft/pull/496).

### Testing

- Expanded shared behavioral coverage across scalar, packed, cross-shot, intra-shot, and hybrid CPU execution, including importance sampling and noncomputational trajectories where supported, with independent Stim and Qiskit Aer references and shared compiler profiles, by @bachase in [#476](https://github.com/unitaryfoundation/clifft/pull/476), [#501](https://github.com/unitaryfoundation/clifft/pull/501), [#508](https://github.com/unitaryfoundation/clifft/pull/508), [#513](https://github.com/unitaryfoundation/clifft/pull/513), [#514](https://github.com/unitaryfoundation/clifft/pull/514), [#516](https://github.com/unitaryfoundation/clifft/pull/516), [#517](https://github.com/unitaryfoundation/clifft/pull/517), [#522](https://github.com/unitaryfoundation/clifft/pull/522), and [#529](https://github.com/unitaryfoundation/clifft/pull/529).
- Shared applicable sampling semantics with HIP and CUDA in FP64 and FP32, added cooperative-tier interaction coverage, and strengthened replay checks for biased active and dormant measurements and hidden records, by @bachase in [#511](https://github.com/unitaryfoundation/clifft/pull/511), [#512](https://github.com/unitaryfoundation/clifft/pull/512), [#523](https://github.com/unitaryfoundation/clifft/pull/523), [#526](https://github.com/unitaryfoundation/clifft/pull/526), [#527](https://github.com/unitaryfoundation/clifft/pull/527), and [#528](https://github.com/unitaryfoundation/clifft/pull/528).
- Added benchmark coverage for noise work after early rejection and reduced redundant Stim builds while retaining expensive test coverage in optimized CI builds, by @bachase in [#488](https://github.com/unitaryfoundation/clifft/pull/488) and [#515](https://github.com/unitaryfoundation/clifft/pull/515).

### Documentation

- Corrected links to versioned documentation, by @bachase in [#486](https://github.com/unitaryfoundation/clifft/pull/486).

## [0.10.1] - 2026-09-14

Clifft 0.10.1 fixes biased noise sampling in multi-shot leakage and loss simulations after a shot resumes through a continuation. The release also adds a worked neutral-atom logical Shor tutorial. Public APIs are unchanged.

### Fixed

- Fixed stale symbolic values carrying over between shots after leakage or loss continuations, which could make nonfiring Pauli noise act as a fired error and bias `noncomp.sample()` results. The executor now clears all symbols between shots, with reset lifecycle regressions and independent Stim comparisons covering noise statistics and seeded serial/parallel agreement, by @bachase in [#484](https://github.com/unitaryfoundation/clifft/pull/484).

### Documentation

- Added a [Logical Shor Noise Sweep on Neutral Atoms](https://unitaryfoundation.github.io/clifft/stable/guide/neutral-atom-leakage/) tutorial with four example circuits and a runnable script, comparing stabilizer-compatible rate rebalancing with exact no-jump back-action and studying postselection bias under asymmetric transition rates, by @bachase in [#481](https://github.com/unitaryfoundation/clifft/pull/481).

## [0.10.0] - 2026-09-03

Clifft 0.10.0 adds high-throughput packed batch sampling for eligible low-active-width CPU workloads. Automatic, cost-aware lane selection accelerates multi-shot sampling, while the new `batch_size` control lets advanced users trade throughput against memory. Apple Silicon builds also gain NEON active-state kernels, and optimizer changes reduce peak active width in coherent QEC workloads.

The release also adds dependency-free unitary OpenQASM 2 input and moves production compilation, planning, exact queries, Python, and WebAssembly targets onto Clifft's native Pauli and tableau implementation; Stim remains an independent test oracle. An experimental source-built AMD HIP workflow is available under `clifft.experimental.hip`. See [Circuit Inputs](https://unitaryfoundation.github.io/clifft/stable/guide/circuit-inputs/), [CPU Execution and Tuning](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/), and the [HIP Backend](https://unitaryfoundation.github.io/clifft/stable/development/hip-backend/) for details.

The matched single-core near-Clifford campaign records speedups over v0.9.0 on all eight workloads, with a median per-workload speedup of 3.23x. See [Packed Sampling in Clifft](https://unitaryfoundation.github.io/clifft/stable/updates/packed-sampling/) for the design and release results, and [Performance](https://unitaryfoundation.github.io/clifft/stable/guide/performance/) for absolute throughput, the SymFT comparison, dense Quantum Volume results, and measurement details.

### Added

- **Breaking:** Added automatic packed batch execution to `sample()`, `sample_survivors()`, `sample_k()`, and `sample_k_survivors()`. The new `batch_size="auto"` default may select packed execution for eligible multi-shot workloads; exact seeded rows remain reproducible within a fixed sampling mode and configuration but may differ between scalar and packed execution, by @bachase in [#407](https://github.com/unitaryfoundation/clifft/pull/407) and [#418](https://github.com/unitaryfoundation/clifft/pull/418).
- Added a dependency-free parser for the supported unitary OpenQASM 2 subset through `input_format="qasm2"`, `parse_qasm2()`, and `parse_qasm2_file()`, with gate semantics validated against Qiskit and unsupported dynamic constructs rejected explicitly, by @bachase in [#410](https://github.com/unitaryfoundation/clifft/pull/410).
- Added an experimental, source-built AMD HIP backend with retained FP32 and FP64 sampling, survivor sampling, forced replay, bounded device workspaces, and Python access through `clifft.experimental.hip`, by @bachase in [#384](https://github.com/unitaryfoundation/clifft/pull/384) and [#395](https://github.com/unitaryfoundation/clifft/pull/395).

### Changed

- Replaced Stim in production compilation and execution targets with Clifft's native Pauli and tableau implementation, including the frontend, optimizers, planner, exact state queries, Python extension, and WebAssembly build. Stim remains an independent test oracle, by @bachase in [#386](https://github.com/unitaryfoundation/clifft/pull/386), [#387](https://github.com/unitaryfoundation/clifft/pull/387), [#389](https://github.com/unitaryfoundation/clifft/pull/389), [#390](https://github.com/unitaryfoundation/clifft/pull/390), [#391](https://github.com/unitaryfoundation/clifft/pull/391), [#397](https://github.com/unitaryfoundation/clifft/pull/397), [#400](https://github.com/unitaryfoundation/clifft/pull/400), and [#401](https://github.com/unitaryfoundation/clifft/pull/401).
- **Breaking:** `HirPassManager.add()` now names its keyword argument `hir_pass` instead of the invalid Python keyword `pass`. Positional calls are unchanged, by @bachase.

### Performance

- Added Apple Silicon NEON kernels for direct and fused rotations and diagonal active measurements, with automatic dispatch, intra-shot parallel support, and scalar fallbacks below measured profitability thresholds, by @bachase in [#416](https://github.com/unitaryfoundation/clifft/pull/416).
- Allowed statevector-squeeze expansions to commute across expansion convoys, reducing peak active width from 8 to 5 on the coherent d3/r3 workload and from 24 to 13 on d5/r5, by @bachase in [#424](https://github.com/unitaryfoundation/clifft/pull/424).
- Restored native Clifford compile-time scaling with cached fixed-gate tableaus, sparse-row composition, reusable prepend storage, and packed planner updates, by @bachase in [#393](https://github.com/unitaryfoundation/clifft/pull/393).
- Reduced sampling metadata, memory, and compilation overhead by unifying planned syndrome values across scalar, packed, and HIP backends and page-aligning packed bit storage, by @bachase in [#413](https://github.com/unitaryfoundation/clifft/pull/413).

### Fixed

- Fixed `basis_probabilities()` for circuits where later Z-block pivots could leave earlier affine signs stale, with a deterministic entangled regression against analytic probabilities, by @bachase in [#423](https://github.com/unitaryfoundation/clifft/pull/423).
- Deferred packed post-selection lane compaction until the final output boundary, avoiding repeated sidecar movement while preserving survivor ordering, by @bachase in [#417](https://github.com/unitaryfoundation/clifft/pull/417).
- Hardened the native Clifford migration by rejecting unmapped inverse gates, handling floating cancellation during stabilizer projection, and expanding structural inverse coverage, by @bachase in [#392](https://github.com/unitaryfoundation/clifft/pull/392).

### Build

- Pinned Linux release wheels to Clang 22.1.8.1 with `lld`, ThinLTO, and explicit OpenMP, and added native, QEMU, and Intel SDE smoke coverage for installed artifacts, by @bachase in [#433](https://github.com/unitaryfoundation/clifft/pull/433).

### CI

- Replaced the scheduled absolute-timing history with an advisory paired A/B performance canary for pull requests, including a trusted reporter for fork contributions, by @bachase in [#435](https://github.com/unitaryfoundation/clifft/pull/435), [#436](https://github.com/unitaryfoundation/clifft/pull/436), [#437](https://github.com/unitaryfoundation/clifft/pull/437), and [#439](https://github.com/unitaryfoundation/clifft/pull/439).
- Extended documentation previews to stacked pull requests and queued shared `gh-pages` deployments, by @bachase in [#453](https://github.com/unitaryfoundation/clifft/pull/453) and [#454](https://github.com/unitaryfoundation/clifft/pull/454).
- Added release-candidate publishing to PyPI and GitHub prereleases while keeping candidate docs unpublished, by @bachase in [#456](https://github.com/unitaryfoundation/clifft/pull/456).

### Documentation

- Added the Performance guide, benchmark-backed v0.10.0 development post, updated home page and README, and a documented cross-repository benchmark refresh workflow, by @bachase in [#473](https://github.com/unitaryfoundation/clifft/pull/473).
- Added the v0.9 parallel sampling development post covering worker layouts, memory tradeoffs, and Quantum Volume scaling, by @bachase in [#465](https://github.com/unitaryfoundation/clifft/pull/465).
- Reorganized the documentation around circuit inputs, result-oriented workflows, CPU execution controls, exact probability APIs, importance sampling, and experimental HIP support, by @bachase in [#455](https://github.com/unitaryfoundation/clifft/pull/455).
- Kept changelog paragraphs and list items on single physical lines so GitHub release notes render editorial wrapping correctly, by @bachase in [#421](https://github.com/unitaryfoundation/clifft/pull/421).

## [0.9.0] - 2026-08-24

Clifft 0.9.0 adds parallel sampling across ordinary, post-selected, forced-fault, and noncomputational workloads. A single `threads` budget can spread work across independent shots, or, for some large `k`/active-width workloads, use OpenMP within each shot. Expert callers can select an explicit hybrid layout.

The release also defines exact statevectors projectively, up to global phase. That simpler contract lets the compiler absorb Clifford-valued rotations earlier and remove global-phase bookkeeping, while new SIMD measurement kernels accelerate important active-state paths. See [CPU Execution and Tuning](https://unitaryfoundation.github.io/clifft/stable/guide/cpu-execution/) for the threading model, resource tradeoffs, and advanced controls.

### Added

- Added parallel sampling to `sample()`, `sample_survivors()`, `sample_k()`, `sample_k_survivors()`, and `noncomp.sample()`. `threads` accepts a positive worker budget or `"auto"`; fixed-plan sampling automatically chooses cross-shot or intra-shot execution, while `thread_layout` and `intra_shot_min_active_width` provide expert control. This stack preserves seeded results across worker layouts and keeps noncomputational result sidecars in deterministic row order, by @bachase in [#352](https://github.com/unitaryfoundation/clifft/pull/352), [#354](https://github.com/unitaryfoundation/clifft/pull/354), [#355](https://github.com/unitaryfoundation/clifft/pull/355), and [#379](https://github.com/unitaryfoundation/clifft/pull/379).

### Changed

- **Breaking:** `threads` now represents a total sampling worker budget and may select intra-shot OpenMP execution for wide, undersubscribed fixed-plan workloads. Use `thread_layout=(shot_workers, 1)` to preserve cross-shot-only scheduling. Seeded ordinary and fixed-fault sampling now derives each shot from the call seed and global shot index, so rows differ from v0.8 for the same seed even though v0.9 results are reproducible across worker layouts, by @bachase in [#352](https://github.com/unitaryfoundation/clifft/pull/352) and [#379](https://github.com/unitaryfoundation/clifft/pull/379).
- **Breaking:** `get_statevector()` now returns a normalized representative of the final state ray and no longer guarantees the source matrix's global phase. Compare statevectors up to global phase, or compare probabilities or fidelity. Building on this contract, the compiler now removes global-phase bookkeeping and absorbs Clifford-valued axis and Pauli-product rotations during tracing and peephole fusion, avoiding unnecessary actions and active-width growth, by @bachase in [#369](https://github.com/unitaryfoundation/clifft/pull/369), [#372](https://github.com/unitaryfoundation/clifft/pull/372), [#378](https://github.com/unitaryfoundation/clifft/pull/378), and [#383](https://github.com/unitaryfoundation/clifft/pull/383).

### Performance

- Vectorized high-pivot and diagonal active-measurement probability and collapse paths for AVX2 and AVX-512 while retaining scalar fallbacks, by @bachase in [#374](https://github.com/unitaryfoundation/clifft/pull/374).

### Fixed

- Fixed `basis_probabilities()` for outcomes where multiple active coordinates interfere with complex relative weights. Both the Gray-code and fallback paths now conjugate the inverse-frame expansion correctly, with analytic and randomized independent-reference regressions, by @bachase in [#381](https://github.com/unitaryfoundation/clifft/pull/381).

### CI

- Consolidated the post-0.8 CI work into a stricter release-confidence stack: deterministic AVX-512 execution under Intel SDE, Linux arm64 coverage, the full Python suite against optimized builds, nightly ASan and UBSan, abi3 verification on the newest stable CPython, bounded tool setup and jobs, an aggregate merge gate, packaging round trips on every pull request, and a shorter dedicated benchmark-history workflow, by @bachase in [#353](https://github.com/unitaryfoundation/clifft/pull/353), [#356](https://github.com/unitaryfoundation/clifft/pull/356), [#357](https://github.com/unitaryfoundation/clifft/pull/357), [#358](https://github.com/unitaryfoundation/clifft/pull/358), [#359](https://github.com/unitaryfoundation/clifft/pull/359), [#363](https://github.com/unitaryfoundation/clifft/pull/363), [#364](https://github.com/unitaryfoundation/clifft/pull/364), [#365](https://github.com/unitaryfoundation/clifft/pull/365), [#368](https://github.com/unitaryfoundation/clifft/pull/368), [#370](https://github.com/unitaryfoundation/clifft/pull/370), and [#373](https://github.com/unitaryfoundation/clifft/pull/373).

### Documentation

- Corrected the arXiv badge identifier and made documentation links stable across versioned deployments, by @bachase in [#351](https://github.com/unitaryfoundation/clifft/pull/351) and [#362](https://github.com/unitaryfoundation/clifft/pull/362).

## [0.8.0] - 2026-08-18

Clifft 0.8.0 replaces the original localized-Pauli Schrodinger virtual machine (SVM) with a symbolic-coordinate compiler and sampler. Drawing on the recent [SymFT paper](https://arxiv.org/abs/2607.28600) and [reference implementation](https://github.com/haoliri0/SOFT), the new backend combines symbolic Clifford-Pauli-frame factorization and adaptive stabilizer-coordinate planning with Clifft's [original factored active-state representation](https://arxiv.org/abs/2604.27058). Its planner resolves Clifford coordinates, affine Pauli-frame effects, active Pauli shapes, and symbolic dependencies ahead of time, while prepared scalar, AVX2, and AVX-512 kernels apply multi-coordinate operations directly. The usual `compile()` and sampling APIs retain their output contracts, and the new path also powers exact state queries and leakage/loss continuations.

Across the release benchmark corpus, the new sampler is faster than the SVM on five of seven real workloads and remains close on the other two. See [Symbolic Sampling in Clifft](https://unitaryfoundation.github.io/clifft/stable/updates/symbolic-sampling/) for the design, API migration guide, matched benchmark results, and method provenance.

### Added

- Added `Program.inspect()` and `Program.inspect_action()` for diagnostic views of prepared sampling plans. The playground now presents the same symbolic plan with circuit-source provenance.
- Added generalized Pauli-product phase gates: Clifford `SPP` / `SPP_DAG` and non-Clifford `TPP` / `TPP_DAG` by @danielgaskins in [#333](https://github.com/unitaryfoundation/clifft/pull/333).
- Added the `LEAKAGE(p)` circuit annotation for source-preserving transitions from `g` to `leak_g` and `e` to `leak_e` by @bachase in [#244](https://github.com/unitaryfoundation/clifft/pull/244).
- Added `Program.peak_active_width` as the canonical name for the largest dense active-state width. `Program.peak_rank` remains as a deprecated alias for this release, by @bachase in [#338](https://github.com/unitaryfoundation/clifft/pull/338).

### Changed

- `clifft.compile()` now returns the symbolic sampling `Program`. It is an opaque, reusable compiled program rather than an iterable bytecode module; `num_actions` replaces `num_instructions` for diagnostic action counts.
- `clifft.noncomp.sample(..., max_rank=...)` is now `clifft.noncomp.sample(..., max_active_width=...)`.
- The default optimizer removes rotations whose phase is unobservable at a later terminal measurement, including safe cases across resets, disjoint conditional corrections, noise, and classical bookkeeping, by @bachase in [#239](https://github.com/unitaryfoundation/clifft/pull/239) and [#243](https://github.com/unitaryfoundation/clifft/pull/243).
- A fixed seed remains reproducible for a fixed version and call, but sampled rows need not match v0.7 because the new executor has a different random number schedule.

### Removed

- Removed the SVM, public `Opcode`, `Instruction`, bytecode `Program` iteration and inspection helpers (`source_map`, `active_k_history`, and `as_dict()`), bytecode pass APIs, and the `bytecode_passes` argument to `compile()`. Use `Program.inspect()` for diagnostic plan text; HIR passes remain the supported compiler-customization boundary.
- Removed the mutable `State` / `execute()` inspection workflow. Use `get_statevector(program)` for eligible final states.
- Removed the SVM backend and OpenMP controls: `svm_backend()`, `get_num_threads()`, and `set_num_threads()`. Parallel sampling and intra-shot parallel kernels are tracked as future work.

### Fixed

- Reject invalid inverted targets instead of accepting inversion on operations where it has no defined meaning, by @bachase in [#241](https://github.com/unitaryfoundation/clifft/pull/241).
- Harden noncomputational continuation planning and reuse its storage without changing trajectory semantics.

## [0.7.0] - 2026-07-31

Clifft 0.7.0 adds experimental simulation of leakage and loss through the new `clifft.noncomp` Python API. It samples trajectories across two computational levels, two leaked levels, and loss, with state-dependent transitions, state-selective measurement, and back-action on the computational state. Transitions can be attached to gates or placed explicitly in the circuit, and results include measurement records, detector and observable values, heralds, and final per-qubit status.

The [Leakage and Loss guide](https://unitaryfoundation.github.io/clifft/stable/guide/leakage-and-loss/) introduces the model and API. The [Delayed Loss tutorial](https://unitaryfoundation.github.io/clifft/stable/guide/delayed-loss/) applies it to a surface-code memory experiment, where losses of the same data qubit at different times produce the same final herald but different detector histories.

### CI

- pin NumPy for mypy hook (#221) by @bachase in [#221](https://github.com/unitaryfoundation/clifft/pull/221)

### Documentation

- add delayed-loss surface-code tutorial (#233) by @bachase in [#233](https://github.com/unitaryfoundation/clifft/pull/233)

### Features

- add leakage and loss simulation (#231) by @bachase in [#231](https://github.com/unitaryfoundation/clifft/pull/231)

### Testing

- align and simplify unit coverage (#230) by @bachase in [#230](https://github.com/unitaryfoundation/clifft/pull/230)

## [0.6.0] - 2026-07-14

Clifft 0.6.0 adds Stim-compatible correlated Pauli noise chains through `CORRELATED_ERROR` / `E` and `ELSE_CORRELATED_ERROR`. It also adds a dedicated [front-end integrations guide](https://unitaryfoundation.github.io/clifft/stable/getting-started/integrations/) for using Clifft from Qiskit and Cirq through their separately maintained companion packages.

### Documentation

- add front-end integration guide (#182) by @bachase in [#182](https://github.com/unitaryfoundation/clifft/pull/182)

### Features

- add correlated Pauli noise channels (#158) by @bachase in [#158](https://github.com/unitaryfoundation/clifft/pull/158)

## [0.5.0] - 2026-06-15

Clifft 0.5.0 broadens the circuits users can write directly and makes the project easier to try from both the playground and Python docs. The parser now accepts common controlled gates (`CCZ`, `CCX`, `CH`) through exact Clifford+T rewrites, the simulator supports three-qubit Pauli noise channels (`DEPOLARIZE3`), and phase-sensitive statevector behavior is better tested and documented.

This release also includes several [unitaryHACK 2026](https://unitaryhack.dev/) contributions: @Samfresh-ai added starter circuits to the playground, @manasa-manoj-nbr added an auto-generated Python API reference, and @ashmitjsg completed the Qiskit backend bounty as the companion [unitaryfoundation/clifft-qiskit](https://github.com/unitaryfoundation/clifft-qiskit) package, so Qiskit users can run supported circuits on Clifft without hand-writing Stim.

### Bug Fixes

- preserve global phase across tableau rewrites (#140) by @bachase in [#140](https://github.com/unitaryfoundation/clifft/pull/140)

### Build

- hide vendored Stim symbols (#131) by @bachase in [#131](https://github.com/unitaryfoundation/clifft/pull/131)

### CI

- enforce uv lockfile in workflows (#128) by @bachase in [#128](https://github.com/unitaryfoundation/clifft/pull/128)
- skip PR preview cleanup for forks (#122) by @bachase in [#122](https://github.com/unitaryfoundation/clifft/pull/122)
- replace stripped-binary audit with QEMU wheel smoke (#100) by @bachase in [#100](https://github.com/unitaryfoundation/clifft/pull/100)

### Documentation

- clarify statevector phase checks (#153) by @bachase in [#153](https://github.com/unitaryfoundation/clifft/pull/153)
- auto-generate Python API reference via mkdocstrings (#121) by @manasa-manoj-nbr in [#121](https://github.com/unitaryfoundation/clifft/pull/121)
- clarify Stim gate descriptions (#110) by @bachase in [#110](https://github.com/unitaryfoundation/clifft/pull/110)

### Features

- add parser rewrites for controlled gates (#151) by @bachase in [#151](https://github.com/unitaryfoundation/clifft/pull/151)
- add DEPOLARIZE3 and PAULI_CHANNEL_3 support (#149) by @bachase in [#149](https://github.com/unitaryfoundation/clifft/pull/149)
- add starter circuit catalog (#118) by @Samfresh-ai in [#118](https://github.com/unitaryfoundation/clifft/pull/118)

### Testing

- widen componentwise global-phase coverage (#145) by @bachase in [#145](https://github.com/unitaryfoundation/clifft/pull/145)
- add optimization pass docs drift test (#101) by @puneetdixit200 in [#101](https://github.com/unitaryfoundation/clifft/pull/101)

## [0.4.1] - 2026-05-19

This patch makes Linux wheel CPU targeting consistent and portable across Clifft and its dependencies. It fixes a build configuration issue where host-specific CPU settings could leak into binaries, potentially producing unsupported instructions on some Linux x86_64 systems.

### Bug Fixes

- set stim's SIMD_WIDTH so libstim respects the wheel baseline (#95) by @bachase in [#95](https://github.com/unitaryfoundation/clifft/pull/95)
- tighten AVX-2 dispatch and trap CLIFFT_FORCE_ISA misconfig (#94) by @bachase in [#94](https://github.com/unitaryfoundation/clifft/pull/94)

### CI

- fix Windows configure command (#98) by @bachase in [#98](https://github.com/unitaryfoundation/clifft/pull/98)
- align x86 wheel baseline with runtime dispatch (#97) by @bachase in [#97](https://github.com/unitaryfoundation/clifft/pull/97)

## [0.4.0] - 2026-05-15

This release expands strong simulation with a new `clifft.record_probabilities()` API that returns the joint probability `sample()` would assign to a given measurement record (or batch of records). Combined with the existing basis-probability path, Clifft now answers two complementary "what's the exact probability of …" questions: bitstring outcomes for unitary circuits, and measurement-record outcomes for circuits that contain measurements with or without classical feedback. See the [Exact Probabilities guide](https://unitaryfoundation.github.io/clifft/stable/guide/strong-simulation/) for both APIs side-by-side and more detail on when to choose one versus another.

The probability surface is also faster and clearer. `basis_probabilities()` is roughly 17× faster on representative inputs via a Gray-code walk over X-generators when the dormant block reduces cleanly during RREF. As part of unifying the docs, the two queries were renamed to make the queried object explicit:

  - `clifft.probabilities()` → `clifft.basis_probabilities()`
  - the newly-added `clifft.record_probabilities()`

There are no backward-compatibility aliases; callers must rename `basis_probabilities()`.

Beyond the probability work, 0.4.0 lands a scheduled benchmark-history workflow that records Catch2 and pytest-benchmark results daily ([charts](https://unitaryfoundation.github.io/clifft/bench/cpp/)), versioned docs deployments via `mike`, and a compile-time speedup on QEC circuits.

### CI

- add scheduled benchmark history workflow (#38) (#70) by @bachase in [#70](https://github.com/unitaryfoundation/clifft/pull/70)
- serialize docs preview deployments (#86) by @bachase in [#86](https://github.com/unitaryfoundation/clifft/pull/86)
- make MSVC debug builds ccache-friendly (#68) by @bachase in [#68](https://github.com/unitaryfoundation/clifft/pull/68)

### Documentation

- add versioned docs deployment (#85) by @bachase in [#85](https://github.com/unitaryfoundation/clifft/pull/85)

### Features

- rename probability APIs and unify strong-simulation docs (#84) by @bachase in [#84](https://github.com/unitaryfoundation/clifft/pull/84)
- add probability_of Python API (#82) by @bachase in [#82](https://github.com/unitaryfoundation/clifft/pull/82)
- add probability_of C++ entry point (#80) by @bachase in [#80](https://github.com/unitaryfoundation/clifft/pull/80)
- wire forced measurement opcodes into the SVM dispatcher (#79) by @bachase in [#79](https://github.com/unitaryfoundation/clifft/pull/79)
- add forced-outcome measurement kernels (#78) by @bachase in [#78](https://github.com/unitaryfoundation/clifft/pull/78)
- add forced-execution state fields to SchrodingerState (#77) by @bachase in [#77](https://github.com/unitaryfoundation/clifft/pull/77)
- add forced-measurement opcodes to the Opcode enum (#76) by @bachase in [#76](https://github.com/unitaryfoundation/clifft/pull/76)

### Performance

- ~17x faster probabilities() via gray-code walk over X-generators (#73) by @bachase in [#73](https://github.com/unitaryfoundation/clifft/pull/73)
- add profile_probability harness for strong-simulation profiling (#72) by @bachase in [#72](https://github.com/unitaryfoundation/clifft/pull/72)
- cut compile time on QEC circuits via heap-alloc fix and eager V_cum flush (#67) by @bachase in [#67](https://github.com/unitaryfoundation/clifft/pull/67)

### Testing

- cover SchrodingerState::reset() reuse semantics (#75) by @bachase in [#75](https://github.com/unitaryfoundation/clifft/pull/75)

## [0.3.0] - 2026-05-08

This release adds strong simulation for unitary circuits through exact computational-basis probability queries of the factored state. The new `clifft.probabilities()` API evaluates selected bitstrings without materializing the full $2^n$ statevector, so sparse output queries can scale with active width rather than output-space size. See the [strong-simulation tutorial](https://unitaryfoundation.github.io/clifft/stable/guide/strong-simulation/) for examples.

Clifft 0.3.0 also removes the old compile-time qubit ceiling by moving Pauli mask storage to runtime-width arenas. That fixed-width limit kept the early implementation simple and fast; the new arena path keeps the overhead localized while supporting circuits above the former inline-width bound.

The release also improves performance in the playground for larger circuits. The prior playground had some pauses when unnecessarily re-rendering the current program counter line in the active-width timeline.

### Bug Fixes

- version playground wasm assets (#57) to ensure users load the latest playground code by @bachase in [#57](https://github.com/unitaryfoundation/clifft/pull/57)


### Features

- add exact full-bitstring probabilities (#60) by @bachase in [#60](https://github.com/unitaryfoundation/clifft/pull/60)
- runtime-width SVM Pauli frame, drop kMaxInlineQubits ceiling (#53) by @bachase in [#53](https://github.com/unitaryfoundation/clifft/pull/53)
- migrate AOT-side Pauli mask storage to runtime-width arenas (#52) by @bachase in [#52](https://github.com/unitaryfoundation/clifft/pull/52)
- add runtime-width Pauli mask views and arena (#49) by @bachase in [#49](https://github.com/unitaryfoundation/clifft/pull/49)

### Performance

- decouple K-history highlight via recharts hooks (#59) by @bachase in [#59](https://github.com/unitaryfoundation/clifft/pull/59)
- O(1) cursor highlight via reverse source maps (#56) by @bachase in [#56](https://github.com/unitaryfoundation/clifft/pull/56)

### Testing

- cover introspection formatters (#61) by @bachase in [#61](https://github.com/unitaryfoundation/clifft/pull/61)
- add baseline benchmarks for runtime-qubit migration (#47) by @bachase in [#47](https://github.com/unitaryfoundation/clifft/pull/47)

## [0.2.0] - 2026-05-01

Version 0.2.0 of clifft is primarily a cleanup release to coincide with the release of the clifft [preprint](https://arxiv.org/abs/2604.27058) on the arXiv. There are no major functionality changes or fixes.

### Bug Fixes

- refresh uv lockfile (#32) by @bachase in [#32](https://github.com/unitaryfoundation/clifft/pull/32)
- silence libomp false positives via ignore_noninstrumented_modules (#30) by @bachase in [#30](https://github.com/unitaryfoundation/clifft/pull/30)
- tolerance-based EXP_VAL check for OpenMP determinism test (#20) by @bachase in [#20](https://github.com/unitaryfoundation/clifft/pull/20)

### Documentation

- add links to arXiv paper (#42) by @bachase in [#42](https://github.com/unitaryfoundation/clifft/pull/42)
- use docs group for mkdocs recipes (#35) by @bachase in [#35](https://github.com/unitaryfoundation/clifft/pull/35)
- add performance summaries to README and doc page (#31) by @bachase in [#31](https://github.com/unitaryfoundation/clifft/pull/31)
- make README URLs absolute so PyPI renders correctly (#29) by @bachase in [#29](https://github.com/unitaryfoundation/clifft/pull/29)
- brand logos, color scheme, and Unitary Foundation attribution (#16) by @bachase in [#16](https://github.com/unitaryfoundation/clifft/pull/16)
- align terminology and exposition with the paper draft (#12) by @bachase in [#12](https://github.com/unitaryfoundation/clifft/pull/12)
- drop "RISC" terminology in favor of "VM bytecode" (#14) by @bachase in [#14](https://github.com/unitaryfoundation/clifft/pull/14)
- correct OP_FRAME to mutate the virtual Pauli frame, not U_C (#11) by @bachase in [#11](https://github.com/unitaryfoundation/clifft/pull/11)

### Features

- highlight target panes during guided tour (#17) by @bachase in [#17](https://github.com/unitaryfoundation/clifft/pull/17)
- run default optimization passes by default in compile() (#15) by @bachase in [#15](https://github.com/unitaryfoundation/clifft/pull/15)
- load-from-URL button and origin-aware Share (#10) by @bachase in [#10](https://github.com/unitaryfoundation/clifft/pull/10)

### Refactoring

- move reference_syndrome from backend/ to api/ (#26) by @bachase in [#26](https://github.com/unitaryfoundation/clifft/pull/26)
- rename OP_PHASE_* bytecode opcodes to OP_ARRAY_* (#13) by @bachase in [#13](https://github.com/unitaryfoundation/clifft/pull/13)

## [0.1.0] - 2026-04-16

### Bug Fixes

- add pretend version for TestPyPI manual dispatch (#8) by @bachase in [#8](https://github.com/unitaryfoundation/clifft/pull/8)
- remove unused setup-uv from wheel jobs (#7) by @bachase in [#7](https://github.com/unitaryfoundation/clifft/pull/7)
- use manylinux_2_28 for Linux wheel builds (#6) by @bachase in [#6](https://github.com/unitaryfoundation/clifft/pull/6)
- set MACOSX_DEPLOYMENT_TARGET for macOS arm64 wheel (#5) by @bachase in [#5](https://github.com/unitaryfoundation/clifft/pull/5)
- update playground links after docs page removal (#4) by @bachase in [#4](https://github.com/unitaryfoundation/clifft/pull/4)
- playground link serves docs page instead of SPA (#3) by @bachase in [#3](https://github.com/unitaryfoundation/clifft/pull/3)
