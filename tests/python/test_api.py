"""Smoke tests for the Clifft Python API."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import clifft

_SAMPLING_SIGNATURES = {
    "sample": (
        "def sample(program: Program, shots: int, seed: int | None = None, "
        "threads: int | typing.Literal['auto'] = 1, "
        "thread_layout: tuple[int, int] | None = None, "
        "intra_shot_min_active_width: int | None = None, "
        "batch_size: int | typing.Literal['auto'] = 'auto', *, "
        "tuning_budget_seconds: float | None = None, "
        "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = True, "
        "bit_packed: bool = False, "
        "sharing: bool | typing.Literal['auto'] = 'auto', "
        "group_by_noise: bool | typing.Literal['auto'] = 'auto', "
        "noise_preparation: NoisePreparation | typing.Literal['auto'] = 'auto', "
        "max_worker_state_bytes: int = 67108864, "
        "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
        "clifft.SampleResult"
    ),
    "sample_k": (
        "def sample_k(program: Program, shots: int, k: int, seed: int | None = None, "
        "threads: int | typing.Literal['auto'] = 1, "
        "thread_layout: tuple[int, int] | None = None, "
        "intra_shot_min_active_width: int | None = None, "
        "batch_size: int | typing.Literal['auto'] = 'auto', *, "
        "tuning_budget_seconds: float | None = None, "
        "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = True, "
        "bit_packed: bool = False, "
        "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
        "clifft.SampleResult"
    ),
    "sample_k_survivors": (
        "def sample_k_survivors(program: Program, shots: int, k: int, seed: int | None = None, "
        "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = False, "
        "threads: int | typing.Literal['auto'] = 1, "
        "thread_layout: tuple[int, int] | None = None, "
        "intra_shot_min_active_width: int | None = None, "
        "batch_size: int | typing.Literal['auto'] = 'auto', *, "
        "tuning_budget_seconds: float | None = None, "
        "bit_packed: bool = False, "
        "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
        "clifft.SampleResult"
    ),
    "sample_survivors": (
        "def sample_survivors(program: Program, shots: int, seed: int | None = None, "
        "keep_records: bool | typing.Literal['all', 'syndromes', 'measurements'] = False, "
        "threads: int | typing.Literal['auto'] = 1, "
        "thread_layout: tuple[int, int] | None = None, "
        "intra_shot_min_active_width: int | None = None, "
        "batch_size: int | typing.Literal['auto'] = 'auto', *, "
        "tuning_budget_seconds: float | None = None, "
        "bit_packed: bool = False, "
        "sharing: bool | typing.Literal['auto'] = 'auto', "
        "group_by_noise: bool | typing.Literal['auto'] = 'auto', "
        "noise_preparation: NoisePreparation | typing.Literal['auto'] = 'auto', "
        "max_worker_state_bytes: int = 67108864, "
        "execution: SamplingExecution | typing.Literal['auto', 'tune'] = 'auto') -> "
        "clifft.SampleResult"
    ),
}


def test_import_without_optional_sinter_dependencies() -> None:
    """The ordinary package stays usable without the optional integration."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'stim', 'sinter'}:
            raise ModuleNotFoundError(fullname, name=fullname.split('.')[0])

sys.meta_path.insert(0, BlockOptional())
import clifft
assert clifft.sample(clifft.compile('M 0'), 1).measurements.shape == (1, 1)
assert 'stim' not in sys.modules and 'sinter' not in sys.modules
try:
    import clifft.sinter
except ImportError as error:
    assert 'clifft[sinter]' in str(error)
else:
    raise AssertionError('Optional integration imported without its dependency')
""",
        ],
        check=True,
    )


def test_version() -> None:
    """Test that version() returns a valid version string."""
    v = clifft.version()
    assert isinstance(v, str)
    assert len(v) > 0
    # Should be a semver-like string (e.g., "0.1.0")
    parts = v.split(".")
    assert len(parts) >= 2, f"Expected semver-like version, got: {v}"


def test_module_version_attribute() -> None:
    """Test that __version__ matches version()."""
    assert clifft.__version__ == clifft.version()


def test_runtime_isa_reports_a_kernel_backend() -> None:
    """Test that runtime_isa() reports one of the known kernel backends."""
    assert clifft.runtime_isa() in {"scalar", "neon", "avx2", "avx512"}


def test_runtime_isa_reflects_forced_scalar_backend() -> None:
    """Test that CLIFFT_FORCE_ISA=scalar resolves to scalar, even on non-dispatch builds."""
    environment = os.environ.copy()
    environment["CLIFFT_FORCE_ISA"] = "scalar"
    output = subprocess.check_output(
        [sys.executable, "-c", "import clifft; print(clifft.runtime_isa())"],
        env=environment,
        text=True,
    )
    assert output.strip() == "scalar"


@pytest.mark.parametrize(
    ("function_name", "expected_signature"),
    _SAMPLING_SIGNATURES.items(),
)
def test_sampling_signature_matches_public_contract(
    function_name: str,
    expected_signature: str,
) -> None:
    """Test that nanobind metadata matches the public sampling contract."""
    function = getattr(clifft, function_name)
    signatures = function.__nb_signature__
    assert len(signatures) == 1
    assert signatures[0][0] == expected_signature


def test_sampling_execution_and_noise_preparation_exports() -> None:
    """Test public NoisePreparation members and SamplingExecution summary."""
    assert set(clifft.NoisePreparation.__members__) == {
        "DENSE",
        "SPARSE",
        "SITE_SPARSE",
        "SITE_ROWS",
    }
    result = clifft.sample(clifft.compile("M 0"), 1)
    assert isinstance(result.execution, clifft.SamplingExecution)
    assert result.execution.executor == "scalar"
    assert result.execution.sharing is False
    assert result.execution.keep_records == "all"
    assert not result.execution.bit_packed


def test_hir_pass_manager_add_has_valid_keyword_name() -> None:
    """Test that pass managers expose a keyword that is valid Python syntax."""
    manager = clifft.HirPassManager()
    manager.add(hir_pass=clifft.PeepholeFusionPass())

    signatures = clifft.HirPassManager.add.__nb_signature__
    assert len(signatures) == 1
    assert signatures[0][0] == ("def add(self, hir_pass: clifft._clifft_core.HirPass) -> None")


# --------------------------------------------------------------------------
# Parser tests
# --------------------------------------------------------------------------


def test_parse_simple_circuit() -> None:
    """Test parsing a simple circuit."""
    circuit = clifft.parse("H 0\nCX 0 1\nM 0 1")
    assert len(circuit) == 4  # H, CX, M, M
    assert circuit.num_qubits == 2
    assert circuit.num_measurements == 2


def test_parse_circuit_nodes() -> None:
    """Test that circuit nodes have correct structure."""
    circuit = clifft.parse("H 0\nCX 0 1")
    assert len(circuit.nodes) == 2

    # Check H gate
    h_node = circuit.nodes[0]
    assert h_node.gate == clifft.GateType.H
    assert len(h_node.targets) == 1
    assert h_node.targets[0].value == 0
    assert not h_node.targets[0].is_rec

    # Check CX gate
    cx_node = circuit.nodes[1]
    assert cx_node.gate == clifft.GateType.CX
    assert len(cx_node.targets) == 2
    assert cx_node.targets[0].value == 0
    assert cx_node.targets[1].value == 1


def test_parse_mpp() -> None:
    """Test parsing MPP with Pauli-tagged targets."""
    circuit = clifft.parse("MPP X0*Z1")
    assert len(circuit) == 1
    assert circuit.nodes[0].gate == clifft.GateType.MPP
    assert len(circuit.nodes[0].targets) == 2

    # Check Pauli tags
    t0 = circuit.nodes[0].targets[0]
    assert t0.has_pauli
    assert t0.pauli_char == "X"
    assert t0.value == 0

    t1 = circuit.nodes[0].targets[1]
    assert t1.pauli_char == "Z"
    assert t1.value == 1


def test_parse_correlated_error() -> None:
    """Test parsing correlated Pauli noise."""
    circuit = clifft.parse("E(0.1) X0*Z1\nELSE_CORRELATED_ERROR(0.25) Y2")
    assert len(circuit) == 2
    assert circuit.nodes[0].gate == clifft.GateType.CORRELATED_ERROR
    assert circuit.nodes[1].gate == clifft.GateType.ELSE_CORRELATED_ERROR
    assert circuit.nodes[0].args == [0.1]
    assert [t.pauli_char for t in circuit.nodes[0].targets] == ["X", "Z"]


def test_parse_feedback() -> None:
    """Test parsing classical feedback with rec targets."""
    circuit = clifft.parse("M 0\nCX rec[-1] 1")
    assert len(circuit) == 2

    cx_node = circuit.nodes[1]
    assert cx_node.gate == clifft.GateType.CX
    assert cx_node.targets[0].is_rec
    assert cx_node.targets[0].value == 0  # rec[-1] resolved to 0
    assert not cx_node.targets[1].is_rec
    assert cx_node.targets[1].value == 1


def test_parse_error_unknown_gate() -> None:
    """Test that ParseError is raised for unknown gates."""
    with pytest.raises(clifft.ParseError) as exc_info:
        clifft.parse("BADGATE 0")
    assert "Unknown gate" in str(exc_info.value)
    assert "Line 1" in str(exc_info.value)


def test_parse_error_rec_out_of_bounds() -> None:
    """Test that ParseError is raised for out-of-bounds rec references."""
    with pytest.raises(clifft.ParseError) as exc_info:
        clifft.parse("CX rec[-1] 0")  # No measurements yet
    assert "out of bounds" in str(exc_info.value)


def test_repeat_unrolling() -> None:
    """Test that REPEAT blocks are unrolled correctly."""
    c = clifft.parse("REPEAT 3 {\nH 0\n}")
    assert len(c.nodes) == 3
    for node in c.nodes:
        assert node.gate == clifft.GateType.H


def test_repeat_safety_limit() -> None:
    """Test that exceeding max_ops raises ParseError."""
    with pytest.raises(clifft.ParseError) as exc_info:
        clifft.parse("REPEAT 10 {\nH 0\n}", max_ops=5)
    assert "exceeds maximum" in str(exc_info.value)


def test_parse_file() -> None:
    """Test parsing a circuit from a file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".stim", delete=False) as f:
        f.write("H 0\nCX 0 1\nM 0 1")
        f.flush()
        path = Path(f.name)

    try:
        circuit = clifft.parse_file(str(path))
        assert len(circuit) == 4
        assert circuit.num_qubits == 2
    finally:
        path.unlink()


def test_parse_file_not_found() -> None:
    """Test that RuntimeError is raised for missing files."""
    with pytest.raises(RuntimeError) as exc_info:
        clifft.parse_file("/nonexistent/path/circuit.stim")
    assert "Cannot open" in str(exc_info.value)


def test_circuit_repr() -> None:
    """Test Circuit __repr__."""
    circuit = clifft.parse("H 0\nM 0")
    repr_str = repr(circuit)
    assert "2 ops" in repr_str
    assert "1 qubits" in repr_str
    assert "1 measurements" in repr_str


def test_astnode_repr() -> None:
    """Test AstNode __repr__."""
    circuit = clifft.parse("CX 0 1")
    repr_str = repr(circuit.nodes[0])
    assert "CX" in repr_str
    assert "0" in repr_str
    assert "1" in repr_str


def test_target_repr() -> None:
    """Test Target __repr__."""
    circuit = clifft.parse("M 0\nCX rec[-1] 1")
    cx_node = circuit.nodes[1]

    # rec target
    rec_repr = repr(cx_node.targets[0])
    assert "rec[" in rec_repr

    # qubit target
    qubit_repr = repr(cx_node.targets[1])
    assert "1" in qubit_repr
