<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unitaryfoundation/clifft/main/docs/assets/logos/clifft-logo-dark.png">
    <img src="https://raw.githubusercontent.com/unitaryfoundation/clifft/main/docs/assets/logos/clifft-logo-light.png" alt="Clifft" width="420">
  </picture>
</p>

[![Unitary Foundation](https://img.shields.io/badge/Supported%20By-Unitary%20Foundation-FFFF00.svg)](https://unitary.foundation)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://unitaryfoundation.github.io/clifft/)
[![arXiv](https://img.shields.io/badge/arXiv-2604.27058-b31b1b.svg)](https://arxiv.org/abs/2604.27058)
[![License](https://img.shields.io/github/license/unitaryfoundation/clifft.svg)](https://github.com/unitaryfoundation/clifft/blob/main/LICENSE)
[![Discord Chat](https://img.shields.io/badge/dynamic/json?color=orange&label=Discord&query=approximate_presence_count&suffix=%20online.&url=https%3A%2F%2Fdiscord.com%2Fapi%2Finvites%2FJqVGmpkP96%3Fwith_counts%3Dtrue)](http://discord.unitary.foundation)


[![PyPI version](https://img.shields.io/pypi/v/clifft.svg?color=blue)](https://pypi.org/project/clifft/)
[![Downloads](https://static.pepy.tech/badge/clifft)](https://pepy.tech/project/clifft)
[![CI](https://github.com/unitaryfoundation/clifft/actions/workflows/ci.yml/badge.svg)](https://github.com/unitaryfoundation/clifft/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/unitaryfoundation/clifft/graph/badge.svg)](https://codecov.io/gh/unitaryfoundation/clifft)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](https://github.com/unitaryfoundation/clifft/blob/main/CODE_OF_CONDUCT.md)


**Clifft** is a fast exact simulator for near-Clifford quantum circuits.

Built and maintained by the [Unitary Foundation](https://unitary.foundation).

Clifft accepts Stim-format circuits, extends them with non-Clifford gates, and
compiles them into symbolic-coordinate sampling plans. It is designed for
circuits whose dominant structure is Clifford, but whose behavior depends on
localized non-Clifford operations.

The dense active state has `2^k` amplitudes, where `k` is its active width. The
main simulation cost therefore scales with `2^k`, rather than directly with the
total number of physical qubits `n`. Non-Clifford operations can increase `k`,
while measurements can reduce it.

Clifft's original design established this factored active-state architecture,
described in the [Clifft paper](https://arxiv.org/abs/2604.27058).
[SymFT](https://arxiv.org/abs/2607.28600), by Wang Fang, Huazhe Lou, and Riling
Li, builds on [SOFT](https://arxiv.org/abs/2512.23037) and Clifft's dense
active-state representation, adding symbolic Clifford-Pauli-frame factorization,
adaptive stabilizer-coordinate planning, and direct multi-coordinate kernels.
Clifft adopts SymFT's symbolic factorization and coordinate-planning foundation,
adds bounded runtime Clifford frames for noisy `T` regions and conditioned
gates, models noncomputational leakage and loss, and incorporates global
reconstruction and shared-trajectory execution informed by
[Tsim](https://arxiv.org/abs/2604.01059).
See the [theoretical overview](https://unitaryfoundation.github.io/clifft/stable/theory/overview/#provenance-and-references)
and [acknowledgments](https://unitaryfoundation.github.io/clifft/stable/acknowledgments/)
for the full lineage, and the
[symbolic sampling update](https://unitaryfoundation.github.io/clifft/stable/updates/symbolic-sampling/)
for the v0.8 migration benchmarks.

## Why Clifft?

- **Stim-compatible format and API**: parse Stim-format circuits with noise,
  detectors, observables, and repeat blocks. Combine non-Clifford gates and
  measurement-controlled corrections in the
  [T gate teleportation tutorial](https://unitaryfoundation.github.io/clifft/stable/guide/t-gate-teleportation/).
- **Exact near-Clifford simulation**: simulate localized non-Clifford effects
  without approximating the quantum state.
- **Optimizing compiler pipeline**: resolve Clifford coordinates and symbolic
  dependencies once, then sample many shots from a prepared plan.
- **Active-width scaling**: for low-magic circuits, runtime and memory scale
  with the localized active state rather than the full Hilbert space.

For QEC workflows, Clifft also supports detector-based post-selection, survivor
sampling, and stratified importance sampling for rare-event estimation.

Experimental [AMD HIP](https://unitaryfoundation.github.io/clifft/stable/development/hip-backend/)
and [NVIDIA CUDA](https://unitaryfoundation.github.io/clifft/stable/development/cuda-backend/)
backends are available through an explicit source build and separate APIs.
They are not part of the published wheels or selected automatically.

## Performance

**Clifft reaches millions to hundreds of millions of attempted shots per
second** on complete near-Clifford circuits across one and eight CPU cores. Its
compiler keeps the active quantum state small and shares state evolution across
shots following the same trajectory, scaling cleanly across CPU cores.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unitaryfoundation/clifft-bench/eeff4d28344f2c95d7b80e76db4f4513eed28dec/reporting/figures/web/simulator-throughput-packed-dark.png">
  <img src="https://raw.githubusercontent.com/unitaryfoundation/clifft-bench/eeff4d28344f2c95d7b80e76db4f4513eed28dec/reporting/figures/web/simulator-throughput-packed-light.png" alt="Packed detector and observable sample throughput in attempted shots per second for Clifft 0.14, xtim, Stim, and Tsim on one and eight physical CPU cores side by side">
</picture>

See the [Performance guide](https://unitaryfoundation.github.io/clifft/stable/guide/performance/)
for the interactive throughput chart (including postselected survivor counts,
simulator filtering, and per-workload details), release-over-release gains, and
historical trends.

## Installation

<!--pytest.mark.skip-->

```bash
pip install clifft
```

| Platform / CPU family | PyPI wheel |
|---|---|
| Linux `x86_64` with x86-64-v2 support | Supported |
| Linux `aarch64` | Supported |
| macOS 15+ `arm64` | Supported |
| Windows `amd64` | Supported |

All other platforms and CPU families should build from source. See the
[installation docs](https://unitaryfoundation.github.io/clifft/stable/getting-started/installation/#from-source).

## Quick Start

```python
import clifft

program = clifft.compile("""
    H 0
    CNOT 0 1
    T 2
    M 0 1 2
""")

result = clifft.sample(program, shots=1000, seed=42)
print(result.measurements[:5])
```

Continue with the [Quick Start](https://unitaryfoundation.github.io/clifft/stable/getting-started/quickstart/),
or use [Choose a Workflow](https://unitaryfoundation.github.io/clifft/stable/getting-started/choosing-a-workflow/)
to select an API by the result you need. You can also try Clifft in the
web-based [interactive playground](https://unitaryfoundation.github.io/clifft/playground/).

## Circuit Inputs

| Starting point | Path |
|---|---|
| Stim circuits with Clifft extensions | Use the native `clifft` API for the broadest feature support. |
| OpenQASM 2 text | Pass `input_format="qasm2"` for supported unitary circuits. |
| Qiskit `QuantumCircuit` | Use [`clifft-qiskit`](https://github.com/unitaryfoundation/clifft-qiskit), a Qiskit `BackendV2` provider. |
| Cirq `cirq.Circuit` | Use [`clifft-cirq`](https://github.com/unitaryfoundation/clifft-cirq), a converter and Cirq-style sampler. |

See [Circuit Inputs](https://unitaryfoundation.github.io/clifft/stable/guide/circuit-inputs/)
for installation commands, minimal examples, and current limitations.

## Acknowledgments

Clifft has benefited from the following research and software:

- [Stim](https://github.com/quantumlib/Stim) for its circuit format, sampling
  interfaces, original tableau foundation, and independent validation.
- [SOFT and SymFT](https://github.com/haoliri0/SOFT) for generalized-stabilizer
  simulation, cultivation circuits, symbolic sampling, adaptive coordinate
  planning, and inspiration for packed execution and entrance filtering.
- [Tsim](https://github.com/QuEraComputing/tsim) for Stim-compatible universal
  simulation design, closed-output reconstruction and scheduling, trajectory
  sharing, and open code and data enabling comparisons.
- [SqaleSim](https://arxiv.org/abs/2509.13247) for motivating the leakage/loss
  instrument design and providing a five-level neutral-atom model and examples.
- [deltakit-stim](https://github.com/Deltakit/deltakit-stim) for inspiring
  configurable leakage partner effects and status-conditioned fixed execution.
- [Microsoft QDK](https://github.com/microsoft/qdk) for development comparisons
  informing online Clifford-frame execution for leakage and loss.
- [TOHPE](https://doi.org/10.22331/q-2025-09-16-1860) for T-count reduction in
  the phase-polynomial optimizer.
- [Merlin](https://arxiv.org/abs/2610.06811) for code-switching benchmark circuits
  and the affine-support, cubic-phase viewpoint that motivated extending static
  optimization to measured preparations and complete phase regions.
- [Pauli Frame Sparse Representation](https://arxiv.org/abs/2603.14670) for
  the importance-sampling approach used in cultivation analysis.
- [Magic-state cultivation](https://github.com/Strilanc/magic-state-cultivation)
  for protocols, circuits, data, and analysis tools used in examples and benchmarks.
- [Magna](https://arxiv.org/abs/2610.22315) for inspiring Clifft's
  conditioned-gate instruction syntax and supplying Bravyi-Haah benchmark
  circuits.
- [Dynamical S-gate decoding](https://github.com/Zihan-Chen-PhMA/Dynamical-S-gate-decoding)
  for a fold-transversal surface-code `S` circuit used to validate conditioned
  Clifford gates.
- [xoshiro256++](https://prng.di.unimi.it/) for the sampling random-number generator.

See [Acknowledgments and references](https://unitaryfoundation.github.io/clifft/stable/acknowledgments/)
for the specific contributions and associated papers, software, and artifacts.

## Citation

If you use Clifft in your work, please cite the arXiv [preprint](https://arxiv.org/abs/2604.27058) below.
```
@misc{chase2026clifftfastexactsimulation,
      title={Clifft: Fast Exact Simulation of Near-Clifford Quantum Circuits},
      author={Bradley A. Chase and Farrokh Labib},
      year={2026},
      eprint={2604.27058},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2604.27058},
}
```

## Development

See the [building from source](https://unitaryfoundation.github.io/clifft/stable/development/building/) guide for build
instructions.

Follow current priorities and release plans in the public
[Clifft development project](https://github.com/orgs/unitaryfoundation/projects/35).
Its README describes the planning and triage workflow.

## AI Acknowledgement

We used generative AI tools during parts of the research, software-development,
and writing workflow for this project. These tools assisted with code generation
and review, implementation analysis, documentation editing, and checks of
selected derivations or arguments. All substantive design, validation, and
release decisions were made by the human contributors.

## Funding

This work was supported by the U.S. Department of Energy, Office of Science,
Office of Advanced Scientific Computing Research, Accelerated Research in
Quantum Computing under Award Number DE-SC0025336.

This material is also based upon work supported by the U.S. Department of
Energy, Office of Science, National Quantum Information Science Research
Centers, Quantum Science Center.

## License

Apache-2.0
