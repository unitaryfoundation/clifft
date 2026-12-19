"""Conditioned unitary gates, parity records, and classical control tables.

A gate named C plus a unitary gate name applies that gate in the shots where a
measurement record is 1, MPARITY appends the parity of earlier records, and
CONTROL_TABLE with MCONTROL appends bits looked up from an integer table.
Qiskit Aer checks each gate through deferred measurement: the measured controls
stay qubits and classical lookups or conditioned gates become controlled
unitaries.
"""

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import stim
from conftest import binomial_tolerance
from qiskit.circuit.library import UnitaryGate
from utils_conformance import unpack_bits
from utils_qiskit import qiskit_statevector, stim_to_qiskit_noiseless

import clifft
from clifft import noncomp

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _cliffords_with_fixed_targets() -> dict[str, int]:
    """Stim's one- and two-qubit unitary gates that Clifft also names, without the identities."""
    gates = {}
    for name, data in stim.gate_data().items():
        if not data.is_unitary or name not in clifft.GateType.__members__:
            continue
        if not (data.is_single_qubit_gate or data.is_two_qubit_gate):
            continue
        tableau = stim.Tableau.from_named_gate(name)
        if tableau != stim.Tableau(len(tableau)):
            gates[name] = len(tableau)
    return gates


CLIFFORDS = _cliffords_with_fixed_targets()
# Stim's own feedback gates, which Clifft reads the same way.
STIM_FEEDBACK = {"CX", "CY", "CZ"}

# Preparations of qubits 1 and 2, entangled with the control qubit 0, and a
# basis change before the final measurement. The first is a stabilizer state;
# the second needs two active coordinates.
PREPARATIONS = {
    "clifford": ("H 0 1\nCX 0 2\nS 1\nH 2\nCX 1 2\nS 2\nH 2", "H 1\nS 2\nH 2\nCX 2 1\nH 1"),
    "with-t": (
        "H 0 1\nCX 0 2\nT 1\nH 2\nCX 1 2\nT 2\nH 2",
        "H 1\nT 1\nS 2\nH 2\nCX 2 1\nH 1",
    ),
}


def test_the_gate_list_covers_the_clifford_registry() -> None:
    assert len(CLIFFORDS) > 40
    assert {"H", "S", "S_DAG", "SQRT_X", "C_XYZ", "CX", "SWAP", "ISWAP", "XCZ"} <= set(CLIFFORDS)


@pytest.mark.parametrize("gate", sorted(CLIFFORDS))
def test_stim_rejects_each_conditioned_gate(gate: str) -> None:
    """A circuit that uses the extension cannot run in Stim by mistake."""
    targets = "1" if CLIFFORDS[gate] == 1 else "1 2"
    plain = f"M 0\nC{gate} rec[-1] {targets}"
    inverted = f"M 0\nC{gate} !rec[-1] {targets}"
    clifft.parse(plain)
    clifft.parse(inverted)
    with pytest.raises(ValueError):
        stim.Circuit(inverted)
    if f"C{gate}" in STIM_FEEDBACK:
        stim.Circuit(plain)
    else:
        with pytest.raises(ValueError):
            stim.Circuit(plain)


@pytest.mark.parametrize(
    "text",
    [
        "M 0\nCSPP rec[-1] Z1*Z2",
        "M 0\nCSPP_DAG rec[-1] X1",
        "M 0\nCT rec[-1] 1",
        "M 0\nCT !rec[-1] 1",
        "M 0\nCT_DAG rec[-1] 1",
        "M 0\nCTPP rec[-1] X1*!Y2",
        "M 0\nCTPP_DAG !rec[-1] Z1*X2",
        "M 0\nCR_X(0.3) rec[-1] 1",
        "M 0\nCR_Y(-0.2) !rec[-1] 1",
        "M 0\nCR_Z(0.25) rec[-1] 1",
        "M 0\nCU3(0.1, 0.2, 0.3) rec[-1] 1",
        "M 0\nCU(0.1, 0.2, 0.3) !rec[-1] 1",
        "M 0\nCR_XX(0.3) rec[-1] 1 2",
        "M 0\nCR_YY(0.3) rec[-1] 1 2",
        "M 0\nCR_ZZ(0.3) rec[-1] 1 2",
        "M 0\nCR_PAULI(0.3) rec[-1] X1*Z2",
        "M 0\nCCH rec[-1] 1 2",
        "M 0\nCCCX rec[-1] 1 2 3",
        "M 0\nCCCZ !rec[-1] 1 2 3",
        "M 0 1\nMPARITY rec[-1] rec[-2]",
        "M 0\nMPARITY !rec[-1]",
        "CONTROL_TABLE[lut](0, 1)",
        "M 0\nMCONTROL[lut] rec[-1]",
        "M 0 1\nMCONTROL[decode](2) rec[-2] !rec[-1]",
    ],
)
def test_stim_rejects_phase_products_and_computed_bits(text: str) -> None:
    clifft.parse(text)
    with pytest.raises(ValueError):
        stim.Circuit(text)


def _controlled(matrix: np.ndarray, control_state: int = 1) -> UnitaryGate:
    """The unitary applied where the first of the gate's qubits is in control_state."""
    size = matrix.shape[0]
    controlled = np.eye(2 * size, dtype=complex)
    # The control is the lowest bit of the basis index.
    controlled[control_state::2, control_state::2] = matrix
    return UnitaryGate(controlled)


def _stim_unitary(gate: str) -> np.ndarray:
    return np.asarray(stim.Tableau.from_named_gate(gate).to_unitary_matrix(endian="little"))


def _expected_records(circuit: object, order: list[int]) -> tuple[list[str], np.ndarray]:
    """Record strings in the given qubit order with Aer's probabilities."""
    probabilities = np.abs(qiskit_statevector(circuit)) ** 2
    records = [
        "".join(str((index >> qubit) & 1) for qubit in order) for index in range(probabilities.size)
    ]
    return records, probabilities


def _assert_program_follows(program: object, records: list[str], expected: np.ndarray) -> None:
    np.testing.assert_allclose(clifft.record_probabilities(program, records), expected, atol=1e-12)
    shots = 20_000
    weights = 1 << np.arange(len(records[0]))
    index_of = {
        sum(int(bit) << i for i, bit in enumerate(record)): k for k, record in enumerate(records)
    }
    for seed, controls in enumerate(({"batch_size": 1}, {"sharing": True}), start=11):
        rows = clifft.sample(program, shots, seed=seed, **controls).measurements
        counts = np.zeros(len(records))
        values, value_counts = np.unique(rows @ weights, return_counts=True)
        for value, count in zip(values, value_counts):
            counts[index_of[int(value)]] = count
        sigma = np.sqrt(expected * (1 - expected) / shots)
        assert np.all(np.abs(counts / shots - expected) <= 6 * sigma + 1e-12)


@pytest.mark.parametrize("preparation", PREPARATIONS)
@pytest.mark.parametrize("inverted", [False, True], ids=["plain", "inverted"])
@pytest.mark.parametrize("gate", sorted(CLIFFORDS))
def test_a_conditioned_gate_matches_a_controlled_gate_in_qiskit(
    gate: str, inverted: bool, preparation: str
) -> None:
    before, after = PREPARATIONS[preparation]
    targets = [1] if CLIFFORDS[gate] == 1 else [1, 2]
    control = "!rec[-1]" if inverted else "rec[-1]"
    text = f"{before}\nM 0\nC{gate} {control} {' '.join(map(str, targets))}\n{after}\nM 1 2"
    program = clifft.compile(text, runtime_frame=True)
    assert (program.original_plan.peak_active_width == 0) == (preparation == "clifford")

    circuit = stim_to_qiskit_noiseless(before)
    circuit.append(_controlled(_stim_unitary(gate), 0 if inverted else 1), [0, *targets])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 1, 2]))


@pytest.mark.parametrize("preparation", PREPARATIONS)
@pytest.mark.parametrize("gate", ["S", "H", "SQRT_X_DAG", "C_XYZ", "CX", "SWAP", "ISWAP", "YCZ"])
def test_a_gate_conditioned_on_a_parity_matches_qiskit(gate: str, preparation: str) -> None:
    """Qubit 3 is a second control, and qubit 4 holds the parity in Aer."""
    before, after = PREPARATIONS[preparation]
    before += "\nH 3\nCX 3 1"
    targets = [1] if CLIFFORDS[gate] == 1 else [1, 2]
    text = (
        f"{before}\nM 0 3\nMPARITY rec[-2] !rec[-1]\n"
        f"C{gate} rec[-1] {' '.join(map(str, targets))}\n{after}\nM 1 2"
    )
    program = clifft.compile(text, runtime_frame="auto")
    assert (program.original_plan.peak_active_width == 0) == (preparation == "clifford")

    circuit = stim_to_qiskit_noiseless(before + "\nCX 0 4 3 4\nX 4")
    circuit.append(_controlled(_stim_unitary(gate)), [4, *targets])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    # Records: the two controls, the parity, then the final measurements.
    _assert_program_follows(program, *_expected_records(circuit, [0, 3, 4, 1, 2]))


def _table_lookup_unitary(
    inversions: list[bool], num_outputs: int, entries: list[int]
) -> UnitaryGate:
    """Reversible lookup U|x>|y> = |x>|y xor table(x)> in Qiskit's little-endian order."""
    num_inputs = len(inversions)
    dim = 1 << (num_inputs + num_outputs)
    matrix = np.zeros((dim, dim), dtype=complex)
    for col in range(dim):
        idx = 0
        for i, inv in enumerate(inversions):
            bit = ((col >> i) & 1) ^ int(inv)
            idx = (idx << 1) | bit
        entry = entries[idx]
        row = col
        for j in range(num_outputs):
            if (entry >> (num_outputs - 1 - j)) & 1:
                row ^= 1 << (num_inputs + j)
        matrix[row, col] = 1.0
    return UnitaryGate(matrix)


@pytest.mark.parametrize("preparation", PREPARATIONS)
@pytest.mark.parametrize("gate", ["S", "H", "SQRT_X_DAG", "C_XYZ", "CX", "SWAP", "ISWAP", "YCZ"])
def test_a_gate_conditioned_on_a_control_table_matches_qiskit(gate: str, preparation: str) -> None:
    """Two measured controls index a 2-bit table; both output bits steer gates."""
    entries = [0, 2, 3, 1]
    before, after = PREPARATIONS[preparation]
    before += "\nH 3\nCX 3 1"
    targets = [1] if CLIFFORDS[gate] == 1 else [1, 2]
    text = (
        f"CONTROL_TABLE[decode]({', '.join(map(str, entries))})\n"
        f"{before}\nM 0 3\nMCONTROL[decode](2) rec[-2] !rec[-1]\n"
        f"C{gate} rec[-2] {' '.join(map(str, targets))}\n"
        f"CZ !rec[-1] 1\n{after}\nM 1 2"
    )
    program = clifft.compile(text, runtime_frame="auto")
    assert (program.original_plan.peak_active_width == 0) == (preparation == "clifford")

    # Qubits 4 and 5 hold the two appended MCONTROL output bits in Aer.
    circuit = stim_to_qiskit_noiseless(f"{before}\nZ 5")
    circuit.append(_table_lookup_unitary([False, True], 2, entries), [0, 3, 4, 5])
    circuit.append(_controlled(_stim_unitary(gate)), [4, *targets])
    circuit.append(_controlled(_stim_unitary("Z"), control_state=0), [5, 1])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 3, 4, 5, 1, 2]))


@pytest.mark.parametrize("dagger", [False, True])
def test_a_conditioned_phase_product_matches_qiskit(dagger: bool) -> None:
    before, after = PREPARATIONS["with-t"]
    name = "CSPP_DAG" if dagger else "CSPP"
    program = clifft.compile(
        f"{before}\nM 0\n{name} rec[-1] X1*!Y2\n{after}\nM 1 2", runtime_frame=True
    )
    # SPP !P is the quarter turn about -P, which is SPP_DAG P.
    rotation = stim.Circuit("SPP X0*Y1" if dagger else "SPP_DAG X0*Y1")
    circuit = stim_to_qiskit_noiseless(before)
    matrix = rotation.to_tableau().to_unitary_matrix(endian="little")
    circuit.append(_controlled(matrix), [0, 1, 2])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 1, 2]))


def _pauli_product_matrix(
    num_qubits: int, terms: list[tuple[str, int]], sign: int = 1
) -> np.ndarray:
    paulis = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    factors = ["I"] * num_qubits
    for axis, qubit in terms:
        factors[qubit] = axis
    # Little-endian tensor product: qubit 0 is the least-significant bit.
    op = np.array([[complex(sign)]], dtype=complex)
    for axis in reversed(factors):
        op = np.kron(op, paulis[axis])
    return op


def _pauli_rotation_matrix(
    num_qubits: int, terms: list[tuple[str, int]], half_turns: float, sign: int = 1
) -> np.ndarray:
    half_angle = 0.5 * np.pi * half_turns
    op = _pauli_product_matrix(num_qubits, terms, sign=sign)
    return np.asarray(
        np.cos(half_angle) * np.eye(1 << num_qubits, dtype=complex) - 1j * np.sin(half_angle) * op,
        dtype=complex,
    )


def _noiseless_unitary(stim_line: str) -> np.ndarray:
    from qiskit.quantum_info import Operator

    return np.asarray(Operator(stim_to_qiskit_noiseless(stim_line)).data, dtype=complex)


NON_CLIFFORD_CASES: dict[str, tuple[str, list[int], np.ndarray]] = {
    "CT": ("CT {ctrl} 1", [1], _noiseless_unitary("T 0")),
    "CT_DAG": ("CT_DAG {ctrl} 1", [1], _noiseless_unitary("T_DAG 0")),
    "CTPP": (
        "CTPP {ctrl} X1*!Y2",
        [1, 2],
        _pauli_rotation_matrix(2, [("X", 0), ("Y", 1)], 0.25, -1),
    ),
    "CTPP_DAG": (
        "CTPP_DAG {ctrl} Z1*X2",
        [1, 2],
        _pauli_rotation_matrix(2, [("Z", 0), ("X", 1)], -0.25),
    ),
    "CR_X": ("CR_X(0.37) {ctrl} 1", [1], _noiseless_unitary("R_X(0.37) 0")),
    "CR_Y": ("CR_Y(-0.41) {ctrl} 2", [2], _noiseless_unitary("R_Y(-0.41) 0")),
    "CR_Z": ("CR_Z(0.29) {ctrl} 1", [1], _noiseless_unitary("R_Z(0.29) 0")),
    "CR_Z_clifford": ("CR_Z(0.5) {ctrl} 1", [1], _noiseless_unitary("R_Z(0.5) 0")),
    "CU3": (
        "CU3(0.31, -0.23, 0.47) {ctrl} 1",
        [1],
        _noiseless_unitary("U3(0.31, -0.23, 0.47) 0"),
    ),
    "CU": ("CU(0.19, 0.43, -0.17) {ctrl} 2", [2], _noiseless_unitary("U(0.19, 0.43, -0.17) 0")),
    "CR_XX": ("CR_XX(0.33) {ctrl} 1 2", [1, 2], _noiseless_unitary("R_XX(0.33) 0 1")),
    "CR_YY": ("CR_YY(-0.27) {ctrl} 1 2", [1, 2], _noiseless_unitary("R_YY(-0.27) 0 1")),
    "CR_ZZ": ("CR_ZZ(0.43) {ctrl} 1 2", [1, 2], _noiseless_unitary("R_ZZ(0.43) 0 1")),
    "CR_PAULI": (
        "CR_PAULI(0.21) {ctrl} X1*!Z2",
        [1, 2],
        _pauli_rotation_matrix(2, [("X", 0), ("Z", 1)], 0.21, -1),
    ),
    "CCH": ("CCH {ctrl} 1 2", [1, 2], _noiseless_unitary("CH 0 1")),
}


@pytest.mark.parametrize("preparation", PREPARATIONS)
@pytest.mark.parametrize("inverted", [False, True], ids=["plain", "inverted"])
@pytest.mark.parametrize("case_name", sorted(NON_CLIFFORD_CASES))
def test_a_conditioned_non_clifford_gate_matches_qiskit(
    case_name: str, inverted: bool, preparation: str
) -> None:
    before, after = PREPARATIONS[preparation]
    template, targets, matrix = NON_CLIFFORD_CASES[case_name]
    control = "!rec[-1]" if inverted else "rec[-1]"
    text = f"{before}\nM 0\n{template.format(ctrl=control)}\n{after}\nM 1 2"
    program = clifft.compile(text, runtime_frame="auto")

    circuit = stim_to_qiskit_noiseless(before)
    circuit.append(_controlled(matrix, 0 if inverted else 1), [0, *targets])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 1, 2]))


@pytest.mark.parametrize("inverted", [False, True], ids=["plain", "inverted"])
@pytest.mark.parametrize("gate", ["CCX", "CCZ"])
def test_conditioned_three_qubit_rewrite_gates_match_qiskit(gate: str, inverted: bool) -> None:
    before = "H 0 1 2 3\nCX 0 2\nT 1\nS 3\nH 3"
    after = "H 1 2 3\nS 2\nH 2"
    control = "!rec[-1]" if inverted else "rec[-1]"
    text = f"{before}\nM 0\nC{gate} {control} 1 2 3\n{after}\nM 1 2 3"
    program = clifft.compile(text, runtime_frame="auto")

    circuit = stim_to_qiskit_noiseless(before)
    circuit.append(
        _controlled(_noiseless_unitary(f"{gate} 0 1 2"), 0 if inverted else 1), [0, 1, 2, 3]
    )
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 1, 2, 3]))


@pytest.mark.parametrize("preparation", PREPARATIONS)
@pytest.mark.parametrize("case_name", ["CT", "CTPP", "CR_Z", "CR_PAULI", "CU3", "CCH"])
def test_a_non_clifford_gate_conditioned_on_a_parity_matches_qiskit(
    case_name: str, preparation: str
) -> None:
    before, after = PREPARATIONS[preparation]
    before += "\nH 3\nCX 3 1"
    template, targets, matrix = NON_CLIFFORD_CASES[case_name]
    text = (
        f"{before}\nM 0 3\nMPARITY rec[-2] !rec[-1]\n"
        f"{template.format(ctrl='rec[-1]')}\n{after}\nM 1 2"
    )
    program = clifft.compile(text, runtime_frame="auto")

    circuit = stim_to_qiskit_noiseless(before + "\nCX 0 4 3 4\nX 4")
    circuit.append(_controlled(matrix), [4, *targets])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 3, 4, 1, 2]))


@pytest.mark.parametrize("preparation", PREPARATIONS)
@pytest.mark.parametrize("case_name", ["CT", "CTPP_DAG", "CR_Z", "CR_XX", "CU3", "CCH"])
def test_a_non_clifford_gate_conditioned_on_a_control_table_matches_qiskit(
    case_name: str, preparation: str
) -> None:
    entries = [0, 2, 3, 1]
    before, after = PREPARATIONS[preparation]
    before += "\nH 3\nCX 3 1"
    template, targets, matrix = NON_CLIFFORD_CASES[case_name]
    text = (
        f"CONTROL_TABLE[decode]({', '.join(map(str, entries))})\n"
        f"{before}\nM 0 3\nMCONTROL[decode](2) rec[-2] !rec[-1]\n"
        f"{template.format(ctrl='rec[-2]')}\n"
        f"CT_DAG !rec[-1] 2\n{after}\nM 1 2"
    )
    program = clifft.compile(text, runtime_frame="auto")

    # Z 5 is a phase no-op on |0> that sizes the circuit to six qubits (0..5).
    circuit = stim_to_qiskit_noiseless(f"{before}\nZ 5")
    circuit.append(_table_lookup_unitary([False, True], 2, entries), [0, 3, 4, 5])
    circuit.append(_controlled(matrix), [4, *targets])
    circuit.append(_controlled(_noiseless_unitary("T_DAG 0"), control_state=0), [5, 2])
    circuit = circuit.compose(stim_to_qiskit_noiseless(after))
    _assert_program_follows(program, *_expected_records(circuit, [0, 3, 4, 5, 1, 2]))


CONDITIONED = "H 0 1\nM 0\nCS rec[-1] 1\nH 1\nM 1\n"


def test_a_conditioned_gate_needs_the_runtime_frame() -> None:
    with pytest.raises(ValueError, match="runtime_frame=True"):
        clifft.compile(CONDITIONED)
    with pytest.raises(ValueError, match="runtime_frame=True"):
        clifft.compile(CONDITIONED, runtime_frame=False)
    with pytest.raises(ValueError, match="runtime_frame=True"):
        clifft.compile(CONDITIONED + "DETECTOR rec[-1]", normalize_syndromes=True)
    choices: tuple[bool | Literal["auto"], ...] = (True, "auto")
    for runtime_frame in choices:
        program = clifft.compile(CONDITIONED, runtime_frame=runtime_frame)
        assert program.original_plan.uses_runtime_frame
        assert program.runtime_frame_fallback_reason == ""
        assert program.original_plan.peak_active_width == 0
        np.testing.assert_allclose(
            clifft.record_probabilities(program, ["00", "01", "10", "11"]),
            [0.5, 0.0, 0.25, 0.25],
            atol=1e-12,
        )


def test_conditioned_paulis_and_computed_bits_need_no_frame() -> None:
    text = (
        "H 0 1 2\nM 0 1\nMPARITY rec[-1] rec[-2]\nCY rec[-1] 2\nCX !rec[-2] 3\n"
        "H 2\nM 2 3\nDETECTOR rec[-1] rec[-4]\n"
    )
    program = clifft.compile(text)
    assert not program.original_plan.uses_runtime_frame
    result = clifft.sample(program, 4000, seed=2)
    rows = result.measurements
    assert set(np.unique(rows[:, 2] ^ rows[:, 0] ^ rows[:, 1])) == {0}
    # Y on |+> gives |->, which H maps to |1>.
    assert np.array_equal(rows[:, 3], rows[:, 2])
    # X on |0> unless the second record is 1.
    assert np.array_equal(rows[:, 4], 1 - rows[:, 1])
    assert result.detectors.all()


def test_a_gate_on_a_fixed_record_is_planned_without_a_frame() -> None:
    text = "X 0\nM 0\nH 1\nCS rec[-1] 1\nCS rec[-1] 1\nH 1\nM 1\n"
    program = clifft.compile(text, runtime_frame="auto")
    assert not program.original_plan.uses_runtime_frame
    assert "without a runtime Clifford frame" in program.runtime_frame_fallback_reason
    assert clifft.record_probabilities(program, ["11"])[0] == pytest.approx(1.0)


def test_a_record_that_disagrees_with_a_computed_bit_has_probability_zero() -> None:
    text = "H 0 1\nM 0 1\nMPARITY rec[-1] rec[-2]\nCS rec[-1] 2\nM 2\n"
    program = clifft.compile(text, runtime_frame=True)
    assert program.num_measurements == 4
    records = [f"{a}{b}{p}0" for a in "01" for b in "01" for p in "01"]
    probabilities = clifft.record_probabilities(program, records)
    for record, probability in zip(records, probabilities):
        consistent = int(record[2]) == int(record[0]) ^ int(record[1])
        assert probability == pytest.approx(0.25 if consistent else 0.0)

    table_text = (
        "CONTROL_TABLE[decode](1, 2, 3, 0)\n"
        "H 0 1\nM 0 1\nMCONTROL[decode](2) rec[-2] rec[-1]\nCS rec[-2] 2\nM 2\n"
    )
    table_program = clifft.compile(table_text, runtime_frame=True)
    assert table_program.num_measurements == 5
    entries = [1, 2, 3, 0]
    table_records = [f"{a}{b}{hi}{lo}0" for a in "01" for b in "01" for hi in "01" for lo in "01"]
    table_probs = clifft.record_probabilities(table_program, table_records)
    for record, probability in zip(table_records, table_probs):
        entry = entries[(int(record[0]) << 1) | int(record[1])]
        consistent = int(record[2]) == ((entry >> 1) & 1) and int(record[3]) == (entry & 1)
        assert probability == pytest.approx(0.25 if consistent else 0.0)


def test_readout_noise_on_a_record_reaches_the_gate_it_conditions() -> None:
    """The gate reads the recorded bit, after its readout flip."""
    text = "M 0\nREADOUT_NOISE(0.3) rec[-1]\nH 1\nCZ rec[-1] 1\nCH rec[-1] 2\nH 1\nM 1 2\n"
    program = clifft.compile(text, runtime_frame=True)
    shots = 40_000
    for sharing in (False, True):
        rows = clifft.sample(program, shots, seed=3 + sharing, sharing=sharing).measurements
        flipped = rows[:, 0] == 1
        assert abs(flipped.mean() - 0.3) < 6 * np.sqrt(0.21 / shots)
        # Z on |+> reads 1 after H, and H on |0> reads a fair coin.
        assert np.array_equal(rows[:, 1], rows[:, 0])
        assert not rows[~flipped, 2].any()
        assert abs(rows[flipped, 2].mean() - 0.5) < 6 * np.sqrt(0.25 / flipped.sum())


def test_reconstruction_declines_conditioned_circuits() -> None:
    text = "H 0 1\nM 0\nCS rec[-1] 1\nH 1\nM 1\nDETECTOR rec[-2]\n"
    program = clifft.compile(text, runtime_frame=True, reconstruction=True)
    for keep_records in ("syndromes", "all"):
        plan = program.sampling_plan(keep_records=keep_records)
        assert not plan.reconstruction_selected
        assert "conditioned gates" in plan.fallback_reason
    parity = "H 0 1\nT 0 1\nH 0 1\nM 0 1\nMPARITY rec[-1] rec[-2]\nDETECTOR rec[-1]\n"
    program = clifft.compile(parity, reconstruction=True)
    plan = program.sampling_plan(keep_records="all")
    assert not plan.reconstruction_selected
    assert "computed record bits" in plan.fallback_reason
    rows = clifft.sample(program, 100, seed=1).measurements
    assert np.array_equal(rows[:, 2], rows[:, 0] ^ rows[:, 1])

    table = (
        "CONTROL_TABLE[lut](0, 3, 1, 2)\n"
        "H 0 1\nT 0 1\nH 0 1\nM 0 1\nMCONTROL[lut](2) rec[-2] rec[-1]\nDETECTOR rec[-1]\n"
    )
    table_program = clifft.compile(table, reconstruction=True)
    table_plan = table_program.sampling_plan(keep_records="all")
    assert not table_plan.reconstruction_selected
    assert "computed record bits" in table_plan.fallback_reason


def test_default_passes_and_noise_removal_keep_a_conditioned_circuit() -> None:
    noisy = (
        "H 0 1 2\nT 2\nM 0\nX_ERROR(0.3) 1\nZ_ERROR(0.3) 2\nCS rec[-1] 1\nCCX rec[-1] 2 1\n"
        "T 1\nH 1 2\nM 1 2\n"
    )
    clean = "\n".join(line for line in noisy.splitlines() if "ERROR" not in line)
    records = [f"{value:03b}" for value in range(8)]
    expected = clifft.record_probabilities(
        clifft.lower(clifft.trace(clifft.parse(clean)), runtime_frame=True), records
    )
    assert np.count_nonzero(expected > 1e-9) > 4

    passes = clifft.default_hir_pass_manager()
    passes.add(clifft.RemoveNoisePass())
    hir = clifft.trace(clifft.parse(noisy))
    passes.run(hir)
    stripped = clifft.lower(hir, runtime_frame=True)
    np.testing.assert_allclose(clifft.record_probabilities(stripped, records), expected, atol=1e-12)

    optimized = clifft.compile(clean, runtime_frame=True)
    np.testing.assert_allclose(
        clifft.record_probabilities(optimized, records), expected, atol=1e-12
    )


def test_compile_skips_hir_passes_on_a_conditioned_circuit() -> None:
    # The two T gates fuse to an S, which the peephole pass counts.
    text = "H 0 1\nT 1\nT 1\nM 0\nCS rec[-1] 1\nH 1\nM 1\n"

    peephole = clifft.PeepholeFusionPass()
    passes = clifft.HirPassManager()
    passes.add(peephole)
    passes.run(clifft.trace(clifft.parse(text)))
    assert peephole.fusions == 1

    # Conditioned circuits build only a frame plan, so ordinary-plan HIR passes
    # are skipped and the compiled plan matches hir_passes=None.
    peephole = clifft.PeepholeFusionPass()
    passes = clifft.HirPassManager()
    passes.add(peephole)
    program = clifft.compile(text, hir_passes=passes, runtime_frame=True)
    assert peephole.fusions == 0
    without_manager = clifft.compile(text, hir_passes=None, runtime_frame=True)
    assert program.original_plan.inspect() == without_manager.original_plan.inspect()
    default_compiled = clifft.compile(text, runtime_frame=True)
    assert default_compiled.original_plan.inspect() == without_manager.original_plan.inspect()


def _layered_teleportation(n: int, noise: float = 0) -> str:
    ancillas = " ".join(map(str, range(n)))
    data = " ".join(map(str, range(n, 2 * n)))
    qubits = f"{ancillas} {data}"
    pairs = " ".join(f"{n + i} {i}" for i in range(n))
    corrections = "".join(f"CS rec[{i - n}] {n + i}\n" for i in range(n))
    return (
        f"H {qubits}\nT {ancillas}\n"
        + (f"DEPOLARIZE1({noise}) {qubits}\n" if noise else "")
        + f"CX {pairs}\nM {ancillas}\n{corrections}MX {data}\n"
    )


@pytest.mark.parametrize("n,noise,frame", [(30, 0.001, True), (60, 0, "auto")])
def test_layered_teleportation_samples_with_a_narrow_frame(
    n: int, noise: float, frame: bool | Literal["auto"]
) -> None:
    # At 60 gadgets even the noiseless reference overflows in source order.
    text = _layered_teleportation(n, noise) + "MPAD 1\nDETECTOR rec[-1]\n"
    program = clifft.compile(
        text, runtime_frame=frame, hir_passes=None, reconstruction=False, normalize_syndromes=True
    )
    assert program.peak_active_width <= (n // 2 if noise else 1)
    rows = clifft.sample(program, 4, threads=1, seed=42)
    assert rows.measurements.shape == (4, 2 * n + 1)
    assert not rows.detectors.any()


@pytest.mark.parametrize("noise", [0, 0.09])
def test_layered_teleportation_matches_exact_record_probabilities(noise: float) -> None:
    n = 3
    program = clifft.compile(_layered_teleportation(n, noise), runtime_frame="auto")
    assert program.peak_active_width < n
    # Each ancilla is a fair coin. In either branch the corrected data has
    # <X> = cos(pi/4), attenuated by the two independent depolarizing channels.
    p_one = (1 - np.cos(np.pi / 4) * (1 - 4 * noise / 3) ** 2) / 2
    records = [f"{i:0{2 * n}b}" for i in range(1 << (2 * n))]
    weights = np.array([s[n:].count("1") for s in records])
    expected = 0.5**n * p_one**weights * (1 - p_one) ** (n - weights)
    if not noise:
        np.testing.assert_allclose(clifft.record_probabilities(program, records), expected)
    shots = 40_000
    bits = clifft.sample(program, shots, seed=38, threads=1).measurements
    counts = np.bincount(bits @ (1 << np.arange(2 * n)[::-1]), minlength=len(records))
    assert np.all(np.abs(counts - shots * expected) < 6 * np.sqrt(shots * expected) + 1)


@pytest.mark.parametrize("conditional_ts,selected_width", [(15, 23), (16, 32)])
def test_frame_width_cutoff_with_loose_bounds(conditional_ts: int, selected_width: int) -> None:
    # One random bit controls all the extra T gates. They raise both upper
    # bounds without raising either lower bound. Scheduling saves eight axes
    # in both cases, leaving the optimized width just at or above the cutoff.
    targets = range(33, 33 + conditional_ts)
    text = "H 32 " + " ".join(map(str, targets)) + "\nM 32\n"
    text += "".join(f"CT rec[-1] {q}\n" for q in targets)
    text += _layered_teleportation(16, 0.001)

    hir = clifft.trace(clifft.parse(text))
    source = clifft.lower(hir, runtime_frame=True)
    clifft.default_hir_pass_manager().run(hir)
    optimized = clifft.lower(hir, runtime_frame=True)
    assert source.peak_active_width == 16 + conditional_ts
    assert optimized.peak_active_width == 8 + conditional_ts
    selected = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert selected.peak_active_width == selected_width


def test_wide_optimized_frame_fits_below_required_dense_width() -> None:
    # The first CS starts a live frame. Each unconditional T then promotes a
    # fresh axis while the frame is live. The optimized bound is still large,
    # but it fits below the width required by those 48 simultaneous promotions.
    text = "H 96 97\nM 97\nCS rec[-1] 96\n" + _layered_teleportation(48, 0.001)
    hir = clifft.trace(clifft.parse(text))
    source = clifft.lower(hir, runtime_frame=True)
    clifft.default_hir_pass_manager().run(hir)
    optimized = clifft.lower(hir, runtime_frame=True)
    selected = clifft.compile(text, runtime_frame=True, reconstruction=False)
    assert source.peak_active_width == 48
    assert selected.peak_active_width == optimized.peak_active_width < source.peak_active_width


def test_normalized_syndromes_follow_a_conditioned_circuit() -> None:
    # Two conditioned S gates are a Z that copies the coin onto qubit 1, and
    # qubit 2 adds a fixed 1 that only normalization removes.
    text = (
        "H 0 1\nX 2\nM 0\nCS rec[-1] 1\nCS rec[-1] 1\nH 1\nM 1 2\n"
        "DETECTOR rec[-1] rec[-2] rec[-3]\n"
    )
    plain = clifft.compile(text, runtime_frame=True)
    assert clifft.sample(plain, 500, seed=4).detectors.all()
    program = clifft.compile(text, runtime_frame=True, normalize_syndromes=True)
    assert program.original_plan.uses_runtime_frame
    assert not clifft.sample(program, 500, seed=4).detectors.any()
    postselected = clifft.compile(
        text, postselection_mask=[1], runtime_frame=True, normalize_syndromes=True
    )
    assert postselected.original_plan.uses_runtime_frame
    assert clifft.sample_survivors(postselected, 200, seed=4).passed_shots == 200


def test_lower_plans_a_conditioned_circuit_on_request() -> None:
    text = "H 0 1 2\nT 2\nM 0\nCS rec[-1] 1\nCCX rec[-1] 2 1\nT 1\nH 1 2\nM 1 2\n"
    hir = clifft.trace(clifft.parse(text))
    with pytest.raises(ValueError, match="runtime_frame=True"):
        clifft.lower(hir)

    compiled = clifft.compile(text, runtime_frame=True)
    staged = clifft.lower(hir, runtime_frame=True)
    assert staged.original_plan.uses_runtime_frame
    assert staged.runtime_frame_fallback_reason == ""
    records = [f"{value:03b}" for value in range(8)]
    expected = clifft.record_probabilities(staged, records)
    assert np.count_nonzero(expected > 1e-9) > 4
    np.testing.assert_allclose(clifft.record_probabilities(compiled, records), expected, atol=1e-12)

    # A caller's passes run before the staged plan.
    clifft.default_hir_pass_manager().run(hir)
    optimized = clifft.lower(hir, runtime_frame=True)
    assert optimized.original_plan.uses_runtime_frame
    np.testing.assert_allclose(
        clifft.record_probabilities(optimized, records), expected, atol=1e-12
    )


def test_the_staged_reference_shot_takes_the_runtime_frame() -> None:
    # The detector reads 1 in every noiseless shot; see the test above.
    text = (
        "H 0 1\nX 2\nM 0\nCS rec[-1] 1\nCS rec[-1] 1\nH 1\nM 1 2\n"
        "DETECTOR rec[-1] rec[-2] rec[-3]\n"
    )
    circuit = clifft.parse(text)
    with pytest.raises(ValueError, match="runtime_frame=True"):
        clifft.compute_reference_syndrome(clifft.trace(circuit))
    with pytest.raises(ValueError, match="runtime_frame=True"):
        clifft.trace(circuit, normalize_syndromes=True)

    reference = clifft.compute_reference_syndrome(clifft.trace(circuit), runtime_frame=True)
    assert list(reference["detectors"]) == [1]
    hir = clifft.trace(circuit, normalize_syndromes=True, runtime_frame=True)
    assert list(hir.expected_detectors) == [1]
    program = clifft.lower(hir, runtime_frame=True)
    assert not clifft.sample(program, 500, seed=4).detectors.any()


def test_noncomputational_sampling_rejects_the_new_instructions() -> None:
    for text in (
        CONDITIONED,
        "M 0\nCT rec[-1] 1\n",
        "M 0\nCR_Z(0.3) rec[-1] 1\n",
        "M 0\nMPARITY rec[-1]\n",
        "CONTROL_TABLE[lut](0, 1)\nM 0\n",
        "CONTROL_TABLE[lut](0, 1)\nM 0\nMCONTROL[lut] rec[-1]\n",
        "M 0\nCY rec[-1] 1\n",
    ):
        with pytest.raises(ValueError, match="not supported in noncomputational sampling"):
            noncomp.sample(text, noncomp.Model(), shots=10, seed=1)


def _unconditioned(text: str, coin: int) -> str:
    """The Stim circuit a conditioned fixture runs when its coin has a fixed value."""
    lines = []
    for line in text.splitlines():
        if line.startswith("MX 17"):
            lines.append(f"MPAD {coin}")
        elif "rec[" in line and line.startswith(("CCZ", "CS")):
            if coin:
                name = line.split()[0]
                targets = re.sub(r"rec\[-\d+\] ", "", line[len(name) :])
                lines.append({"CCZ": "CZ", "CS": "S", "CS_DAG": "S_DAG"}[name] + targets)
        else:
            lines.append(line)
    return "\n".join(lines)


def test_two_conditioned_fold_transversal_s_gates_apply_a_logical_z() -> None:
    """Chen et al.'s d=3 circuit with both folds on one fair coin."""
    text = (FIXTURES / "chen_double_fold_s_d3.stim").read_text()
    # Stim runs each branch: no gate leaves logical X at 0, both folds flip it.
    for fixed_coin in (0, 1):
        branch = stim.Circuit(_unconditioned(text, fixed_coin))
        rows = branch.compile_sampler(seed=fixed_coin).sample(256)
        assert np.all((rows[:, -8] ^ rows[:, -5] ^ rows[:, -2]) == fixed_coin)

    program = clifft.compile(text, runtime_frame="auto")
    assert program.original_plan.uses_runtime_frame
    assert program.original_plan.peak_active_width == 0
    for sharing in (False, True):
        result = clifft.sample(program, 4096, seed=5 + sharing, sharing=sharing)
        coin = result.measurements[:, 0]
        assert 0.4 < coin.mean() < 0.6
        assert np.array_equal(result.observables[:, 0], coin)


# The [[7,1,3]] Steane code on seven qubits starting at `first`: a state on
# the first qubit spreads along the logical X on three qubits, and three
# pivots add the X stabilizers.
def _steane_encode(first: int) -> str:
    q = [first + i for i in range(7)]
    return (
        f"CX {q[0]} {q[1]} {q[0]} {q[2]}\n"
        f"H {q[3]} {q[4]} {q[5]}\n"
        f"CX {q[4]} {q[0]} {q[4]} {q[2]} {q[4]} {q[6]}\n"
        f"CX {q[5]} {q[1]} {q[5]} {q[2]} {q[5]} {q[6]}\n"
        f"CX {q[3]} {q[0]} {q[3]} {q[1]} {q[3]} {q[6]}\n"
    )


def _steane_t_teleportation(correction: str) -> str:
    """Logical |+> on qubits 0-6 takes a T gate from a magic state on 7-13.

    The transversal CX and Z measurement of the magic block leave T or its
    inverse on the data, by the parity of the seven outcomes. Transversal
    S_DAG is the logical S that turns the inverse into T.
    """
    data = " ".join(map(str, range(7)))
    magic = " ".join(map(str, range(7, 14)))
    pairs = " ".join(f"{q} {q + 7}" for q in range(7))
    return (
        "H 0\n"
        + _steane_encode(0)
        + "H 7\nT 7\n"
        + _steane_encode(7)
        + f"CX {pairs}\nM {magic}\n"
        + "MPARITY "
        + " ".join(f"rec[-{k}]" for k in range(1, 8))
        + "\n"
        + correction
        + f"MY {data}\n"
    )


@pytest.mark.parametrize("blocks", [1, 6, 11])
def test_shared_sampling_of_repeated_steane_teleportation(blocks: int) -> None:
    # Each magic block is reset before the next round. Its measured parity
    # controls the transversal correction on the corresponding data block.
    prepare, rounds, measure = [], [], []
    for first in range(0, blocks * 14, 14):
        data = range(first, first + 7)
        magic = range(first + 7, first + 14)
        ancillas = " ".join(map(str, magic))
        pairs = " ".join(f"{d} {m}" for d, m in zip(data, magic))
        controls = " ".join(f"rec[-1] {q}" for q in data)
        prepare.append(f"H {first}\n" + _steane_encode(first))
        rounds.append(
            f"R {ancillas}\nH {magic.start}\nT {magic.start}\n"
            + _steane_encode(magic.start)
            + f"DEPOLARIZE1(0.001) {' '.join(map(str, [*data, *magic]))}\n"
            + f"CX {pairs}\nM(0.001) {ancillas}\n"
            + "MPARITY rec[-1] rec[-2] rec[-3] rec[-4] rec[-5] rec[-6] rec[-7]\n"
            + f"CS_DAG {controls}\nDETECTOR rec[-1]\n"
        )
        measure.append(f"MY {' '.join(map(str, data))}\n")
    source = "".join(prepare + rounds * 8 + measure)
    # Commuting corrections leave one active coordinate per data block.
    # The next magic state needs just one more, regardless of round count.
    assert clifft.active_width_trace(clifft.trace(clifft.parse(source)))["peak"] == blocks + 1
    program = clifft.compile(source, runtime_frame=True)
    assert program.peak_active_width == blocks + 1
    shots = 128
    automatic = clifft.sample(program, shots, seed=790, threads=1)
    forced = clifft.sample(program, shots, seed=790, threads=1, sharing=True)
    assert (automatic.execution.batch_size < shots) == (blocks == 11)
    for result in (automatic, forced):
        assert result.execution.executor == "shared"
        assert result.execution.max_worker_state_bytes == 64 * 1024 * 1024
        records = result.measurements[:, : 8 * 8 * blocks].reshape(shots, 8 * blocks, 8)
        np.testing.assert_array_equal(records[:, :, 7], records[:, :, :7].sum(axis=2) % 2)
    np.testing.assert_array_equal(automatic.measurements, forced.measurements)


def test_noisy_multi_round_steane_teleportation_emits_one_turn_per_conditioned_gate() -> None:
    """Later rounds of noisy Steane T teleportation keep one signed turn per gate."""
    data = range(7)
    magic = range(7, 14)
    ancillas = " ".join(map(str, magic))
    pairs = " ".join(f"{d} {m}" for d, m in zip(data, magic))
    controls = " ".join(f"rec[-1] {q}" for q in data)
    one_round = (
        f"R {ancillas}\nH 7\nT 7\n"
        + _steane_encode(7)
        + f"DEPOLARIZE1(0.05) {' '.join(map(str, range(14)))}\n"
        + f"CX {pairs}\nM(0.02) {ancillas}\n"
        + "MPARITY rec[-1] rec[-2] rec[-3] rec[-4] rec[-5] rec[-6] rec[-7]\n"
        + f"CS_DAG {controls}\n"
    )
    circuit = "H 0\n" + _steane_encode(0) + one_round * 3 + f"MY {' '.join(map(str, data))}\n"
    program = clifft.compile(circuit, runtime_frame=True)
    # 3 rounds * 7 transversal CS_DAG gates lower to exactly 21 signed turns.
    frame_clifford_lines = [
        line for line in program.inspect().splitlines() if "FRAME_CLIFFORD" in line
    ]
    signed_lines = [line for line in frame_clifford_lines if " sign=" in line]
    assert len(frame_clifford_lines) == 21
    assert len(signed_lines) == 21
    shots = 20_000
    shared = clifft.sample(program, shots, seed=805, sharing=True)
    scalar = clifft.sample(program, shots, seed=806, sharing=False)
    for col in range(shared.measurements.shape[1]):
        _assert_close_counts(
            int(shared.measurements[:, col].sum()),
            int(scalar.measurements[:, col].sum()),
            shots,
        )
    shared_y = shared.measurements[:, -7:].sum(axis=1) % 2
    scalar_y = scalar.measurements[:, -7:].sum(axis=1) % 2
    _assert_close_counts(int(shared_y.sum()), int(scalar_y.sum()), shots)


def test_steane_t_teleportation_matches_one_circuit_per_branch() -> None:
    decoded = "CS_DAG " + " ".join(f"rec[-1] {q}" for q in range(7)) + "\n"
    one_circuit = clifft.compile(_steane_t_teleportation(decoded), runtime_frame="auto")
    assert one_circuit.original_plan.uses_runtime_frame
    assert one_circuit.original_plan.peak_active_width == 1
    # One circuit per branch, as a tool without feed-forward has to run it.
    branches = [
        clifft.compile(_steane_t_teleportation("")),
        clifft.compile(_steane_t_teleportation("S_DAG 0 1 2 3 4 5 6\n")),
    ]

    shots = 20_000
    rows = clifft.sample(one_circuit, shots, seed=7).measurements
    decoded_bit = rows[:, 7]
    assert np.array_equal(decoded_bit, rows[:, :7].sum(axis=1) % 2)
    assert 0.45 < decoded_bit.mean() < 0.55

    # Each record of the one circuit has the probability its branch gives it,
    # and no probability with the other value of the decoded bit.
    patterns = np.unique(rows, axis=0)[:400]
    records = ["".join(map(str, row)) for row in patterns]
    actual = clifft.record_probabilities(one_circuit, records)
    for branch_bit, branch in enumerate(branches):
        chosen = patterns[:, 7] == branch_bit
        assert chosen.sum() > 50
        expected = clifft.record_probabilities(branch, records)
        np.testing.assert_allclose(actual[chosen], expected[chosen], rtol=1e-9, atol=0)
    flipped = patterns.copy()
    flipped[:, 7] ^= 1
    assert not clifft.record_probabilities(
        one_circuit, ["".join(map(str, row)) for row in flipped]
    ).any()

    # The data holds T|+> after either outcome: the parity of the Y
    # measurements, which reads -Y, is 1 with probability cos^2(pi/8).
    logical_y = rows[:, 8:].sum(axis=1) % 2
    expected_mean = np.cos(np.pi / 8) ** 2
    for bit in (0, 1):
        mean = logical_y[decoded_bit == bit].mean()
        assert abs(mean - expected_mean) < 6 * np.sqrt(0.125 / (shots / 2.2))
    # Filtered shots of each branch give the same statistics. The shots the
    # uncorrected branch drops hold the inverse T gate instead.
    for branch_bit, branch in enumerate(branches):
        branch_rows = clifft.sample(branch, shots, seed=20 + branch_bit).measurements
        kept = branch_rows[branch_rows[:, 7] == branch_bit]
        assert abs((kept[:, 8:].sum(axis=1) % 2).mean() - expected_mean) < 0.03
        if branch_bit == 0:
            dropped = branch_rows[branch_rows[:, 7] == 1]
            assert abs((dropped[:, 8:].sum(axis=1) % 2).mean() - (1 - expected_mean)) < 0.03


# A T gate teleported onto qubit 1 and undone, so qubit 1 reads 0 unless a
# fault reaches it or flips the record that switches the S correction.
NOISY_TELEPORTATION = (
    "H 0 1\nT 0\nCX 1 0\nX_ERROR(0.1) 0\nZ_ERROR(0.1) 1\nM 0\nCS rec[-1] 1\nT_DAG 1\nH 1\nM 1\n"
    "DETECTOR rec[-1]\nH 2\nCX 2 3\nX_ERROR(0.2) 3\nM 2 3\n"
    "OBSERVABLE_INCLUDE(0) rec[-1] rec[-2] rec[-4]\n"
)


def _assert_close_counts(a: int, b: int, shots: int) -> None:
    pooled = (a + b) / (2 * shots)
    assert abs(a - b) / shots <= 6 * np.sqrt(2 * pooled * (1 - pooled) / shots) + 1e-12


@pytest.mark.parametrize("sharing", [False, True])
def test_postselected_survivors_follow_the_unselected_rows(sharing: bool) -> None:
    shots = 40_000
    rows = clifft.sample(
        clifft.compile(NOISY_TELEPORTATION, runtime_frame=True), shots, seed=51, sharing=sharing
    )
    kept = rows.detectors[:, 0] == 0
    assert 0.05 < 1 - kept.mean() < 0.4

    selected = clifft.compile(NOISY_TELEPORTATION, postselection_mask=[1], runtime_frame=True)
    survivors = clifft.sample_survivors(selected, shots, seed=52, sharing=sharing)
    _assert_close_counts(survivors.passed_shots, int(kept.sum()), shots)
    _assert_close_counts(survivors.logical_errors, int(rows.observables[kept, 0].sum()), shots)


def test_fixed_fault_sampling_runs_a_conditioned_circuit() -> None:
    """With no fault the teleportation is exact; one fault can break it."""
    program = clifft.compile(NOISY_TELEPORTATION, runtime_frame=True)
    shots = 20_000
    clean = clifft.sample_k(program, shots, 0, seed=61)
    assert not clean.detectors.any()
    assert 0.4 < clean.measurements[:, 0].mean() < 0.6
    one_fault = clifft.sample_k(program, shots, 1, seed=62)
    assert 0.2 < one_fault.detectors.mean() < 0.9


def _steane_syndrome_table_entries() -> list[int]:
    """2-bit entries (decoded_branch << 1) | error_detected for 7-bit magic Z readouts.

    Under _steane_encode, the Z stabilizers have supports {0,1,4,5}, {0,2,3,5},
    and {3,4,5,6}. Every single-qubit readout flip produces a unique nonzero
    3-bit syndrome and flips the raw 7-bit parity once, so XORing raw parity
    with (syndrome != 0) recovers the exact logical Z outcome on all weight-0
    and weight-1 readout error patterns.
    """
    entries: list[int] = []
    for index in range(128):
        bits = [(index >> (6 - q)) & 1 for q in range(7)]
        s0 = bits[0] ^ bits[1] ^ bits[4] ^ bits[5]
        s1 = bits[0] ^ bits[2] ^ bits[3] ^ bits[5]
        s2 = bits[3] ^ bits[4] ^ bits[5] ^ bits[6]
        has_error = int((s0 | s1 | s2) != 0)
        raw_parity = bits[0] ^ bits[1] ^ bits[2] ^ bits[3] ^ bits[4] ^ bits[5] ^ bits[6]
        decoded_branch = raw_parity ^ has_error
        entries.append((decoded_branch << 1) | has_error)
    return entries


def _noisy_decoded_steane_t_teleportation(
    readout_error: float | None, correction: str, *, include_detector: bool = True
) -> str:
    entries = ", ".join(map(str, _steane_syndrome_table_entries()))
    data = " ".join(map(str, range(7)))
    magic = " ".join(map(str, range(7, 14)))
    pairs = " ".join(f"{q} {q + 7}" for q in range(7))
    inputs = " ".join(f"rec[-{k}]" for k in range(7, 0, -1))
    meas = f"M {magic}" if readout_error is None else f"M({readout_error}) {magic}"
    detector = "DETECTOR rec[-1]\n" if include_detector else ""
    return (
        f"CONTROL_TABLE[steane_decode]({entries})\n"
        + "H 0\n"
        + _steane_encode(0)
        + "H 7\nT 7\n"
        + _steane_encode(7)
        + f"CX {pairs}\n{meas}\n"
        + f"MCONTROL[steane_decode](2) {inputs}\n"
        + correction
        + detector
        + f"MY {data}\n"
    )


def test_decoded_noisy_steane_t_teleportation_recovers_single_faults_and_matches_branches() -> None:
    """Syndrome-decoded Steane T teleportation written as a single circuit."""
    p_readout = 0.03
    table = np.asarray(_steane_syndrome_table_entries(), dtype=np.uint8)
    decoded_correction = "CS_DAG " + " ".join(f"rec[-2] {q}" for q in range(7)) + "\n"
    one_circuit = clifft.compile(
        _noisy_decoded_steane_t_teleportation(p_readout, decoded_correction), runtime_frame="auto"
    )
    assert one_circuit.original_plan.uses_runtime_frame
    assert one_circuit.original_plan.peak_active_width == 1

    branches = [
        clifft.compile(_noisy_decoded_steane_t_teleportation(p_readout, "")),
        clifft.compile(_noisy_decoded_steane_t_teleportation(p_readout, "S_DAG 0 1 2 3 4 5 6\n")),
    ]

    # Fixed-fault check: 0 faults fire no detector; 1 magic readout fault always
    # fires the syndrome detector, yet the lookup table still recovers the exact
    # logical T|+> state on every shot (whereas raw parity would apply S_DAG on
    # the wrong branch).
    expected_clean_y = np.cos(np.pi / 8) ** 2
    zero_fault = clifft.sample_k(one_circuit, 8_000, 0, seed=71)
    assert not zero_fault.detectors.any()
    one_fault = clifft.sample_k(one_circuit, 12_000, 1, seed=72)
    assert one_fault.detectors.all()
    for sample in (zero_fault, one_fault):
        logical_y = sample.measurements[:, 9:].sum(axis=1) % 2
        for branch_bit in (0, 1):
            chosen = sample.measurements[:, 7] == branch_bit
            assert chosen.sum() > 3_000
            mean = logical_y[chosen].mean()
            assert abs(mean - expected_clean_y) < 6 * np.sqrt(0.125 / chosen.sum())

    # Full noisy sampling (scalar/packed and shared) matches the two-branch
    # circuits on record_probabilities, logical outcomes, detectors, and
    # postselected survivors. Note record_probabilities requires noiseless
    # readout, so compare exact record probabilities on the p=0 specialization.
    clean_one = clifft.compile(
        _noisy_decoded_steane_t_teleportation(None, decoded_correction, include_detector=False),
        runtime_frame="auto",
    )
    clean_branches = [
        clifft.compile(_noisy_decoded_steane_t_teleportation(None, "", include_detector=False)),
        clifft.compile(
            _noisy_decoded_steane_t_teleportation(
                None, "S_DAG 0 1 2 3 4 5 6\n", include_detector=False
            )
        ),
    ]
    clean_patterns = np.unique(clifft.sample(clean_one, 8_000, seed=73).measurements, axis=0)[:300]
    clean_records = ["".join(map(str, row)) for row in clean_patterns]
    actual_probs = clifft.record_probabilities(clean_one, clean_records)
    for branch_bit, branch in enumerate(clean_branches):
        chosen = clean_patterns[:, 7] == branch_bit
        assert chosen.sum() > 40
        expected_probs = clifft.record_probabilities(branch, clean_records)
        np.testing.assert_allclose(actual_probs[chosen], expected_probs[chosen], rtol=1e-9, atol=0)
    for bad_col in (7, 8):
        corrupted = clean_patterns[:80].copy()
        corrupted[:, bad_col] ^= 1
        assert not clifft.record_probabilities(
            clean_one, ["".join(map(str, row)) for row in corrupted]
        ).any()

    shots = 24_000
    weights = 1 << np.arange(6, -1, -1)
    branch_kept_y = []
    for branch_bit, branch in enumerate(branches):
        branch_res = clifft.sample(branch, shots, seed=80 + branch_bit)
        kept = branch_res.measurements[:, 7] == branch_bit
        branch_kept_y.append(branch_res.measurements[kept, 9:].sum(axis=1) % 2)
    expected_noisy_y = np.concatenate(branch_kept_y).mean()

    for sharing in (False, True):
        res = clifft.sample(one_circuit, shots, seed=90 + sharing, sharing=sharing)
        rows = res.measurements
        indices = rows[:, :7] @ weights
        looked_up = table[indices]
        assert np.array_equal(rows[:, 7], (looked_up >> 1) & 1)
        assert np.array_equal(rows[:, 8], looked_up & 1)
        assert np.array_equal(res.detectors[:, 0], rows[:, 8])
        logical_y = rows[:, 9:].sum(axis=1) % 2
        assert abs(logical_y.mean() - expected_noisy_y) < 6 * np.sqrt(0.25 / shots)

        det_only = clifft.sample_detectors(one_circuit, shots, seed=100 + sharing, sharing=sharing)
        _assert_close_counts(int(det_only.sum()), int(res.detectors.sum()), shots)

    with_obs = (
        _noisy_decoded_steane_t_teleportation(p_readout, decoded_correction)
        + "OBSERVABLE_INCLUDE(0) "
        + " ".join(f"rec[-{k}]" for k in range(1, 8))
        + "\n"
    )
    unselected = clifft.sample(clifft.compile(with_obs, runtime_frame="auto"), shots, seed=110)
    kept_mask = unselected.detectors[:, 0] == 0
    postselected = clifft.compile(with_obs, postselection_mask=[1], runtime_frame="auto")
    for sharing in (False, True):
        survivors = clifft.sample_survivors(
            postselected, shots, seed=120 + sharing, sharing=sharing
        )
        _assert_close_counts(survivors.passed_shots, int(kept_mask.sum()), shots)
        _assert_close_counts(
            survivors.logical_errors, int(unselected.observables[kept_mask, 0].sum()), shots
        )


def test_shared_control_table_keeps_entrance_symbols_and_bounds_fanout() -> None:
    """Uncompacted survivor rows preserve table symbols and cap pool reservation at 2^n."""
    text = (
        "CONTROL_TABLE[id](0, 1)\n"
        "H 0 3 4 5\nT 3 4 5\nCX 3 4\nCX 4 5\nT 5\nH 3 4 5\n"
        "X_ERROR(0.3) 2\nM 0 2\nMCONTROL[id] rec[-2]\n"
        "DETECTOR rec[-1] rec[-2]\nM 3 4 5\n"
    )
    program = clifft.compile(text, postselection_mask=[1])
    shots = 20_000
    survivors = clifft.sample_survivors(program, shots, seed=5, keep_records=True, sharing=True)
    assert abs(survivors.passed_shots / shots - 0.5) < 6 * np.sqrt(0.25 / shots)
    assert np.array_equal(survivors.measurements[:, 0], survivors.measurements[:, 1])
    assert abs(survivors.measurements[:, 1].mean() - 0.3) < 6 * np.sqrt(
        0.21 / survivors.passed_shots
    )

    fanout = (
        "CONTROL_TABLE[fanout](0, 255)\n"
        "H 0 1 2\nT 1 2\nM 0\nMCONTROL[fanout](8) rec[-1]\n"
        "CX rec[-8] 1\nCZ rec[-7] 1\nCX rec[-6] 2\nCZ rec[-5] 2\nH 1 2\nT 1 2\n"
        "CX rec[-4] 1\nCZ rec[-3] 1\nCX rec[-2] 2\nCZ rec[-1] 2\nH 1 2\nT 1 2\n"
        "M 1 2\n"
    )
    fanout_program = clifft.compile(fanout)
    grouped = clifft.sample(
        fanout_program,
        256,
        seed=9,
        batch_size=256,
        sharing=True,
        group_by_noise=True,
        max_worker_state_bytes=32 * 1024,
    )
    assert grouped.measurements.shape == (256, 11)
    assert np.all(grouped.measurements[:, 1:9] == grouped.measurements[:, [0]])


def test_star_teleported_small_angle_rotation_supports_sampling_replay_and_sample_k() -> None:
    """Teleporting R_Z(theta) corrects the m=1 branch with CR_Z(2*theta) rec[-1]."""
    theta = 0.17
    noisy_star = (
        f"H 0 1\nR_Z({theta}) 0\nCX 1 0\n"
        "X_ERROR(0.08) 0\nZ_ERROR(0.06) 1\n"
        f"M 0\nCR_Z({2 * theta}) rec[-1] 1\n"
        f"EXP_VAL X1 Y1\nR_Z({-theta}) 1\nH 1\nM 1\n"
        "DETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-2]\n"
    )
    program = clifft.compile(noisy_star, runtime_frame="auto")
    assert program.original_plan.uses_runtime_frame
    assert program.original_plan.peak_active_width == 1

    # Zero faults undo R_Z(theta) on both branches, leaving detector=0 and exact <X1>, <Y1>.
    clean_k = clifft.sample_k(program, 2_000, 0, seed=131)
    assert not clean_k.detectors.any()
    assert 0.4 < clean_k.measurements[:, 0].mean() < 0.6
    np.testing.assert_allclose(clean_k.exp_vals[:, 0], np.cos(np.pi * theta), atol=1e-12)
    np.testing.assert_allclose(clean_k.exp_vals[:, 1], np.sin(np.pi * theta), atol=1e-12)

    faulted_k = clifft.sample_k(program, 4_000, 1, seed=132)
    assert faulted_k.detectors.mean() > 0.2

    shots = 20_000
    scalar = clifft.sample(program, shots, seed=133, sharing=False)
    shared = clifft.sample(program, shots, seed=134, sharing=True)
    _assert_close_counts(int(scalar.detectors.sum()), int(shared.detectors.sum()), shots)
    np.testing.assert_allclose(
        scalar.exp_vals.mean(axis=0), shared.exp_vals.mean(axis=0), atol=0.03
    )

    postselected = clifft.compile(noisy_star, postselection_mask=[1], runtime_frame="auto")
    kept = scalar.detectors[:, 0] == 0
    for sharing in (False, True):
        survivors = clifft.sample_survivors(
            postselected, shots, seed=140 + sharing, sharing=sharing
        )
        _assert_close_counts(survivors.passed_shots, int(kept.sum()), shots)
        _assert_close_counts(
            survivors.logical_errors, int(scalar.observables[kept, 0].sum()), shots
        )
    k1_survivors = clifft.sample_k_survivors(postselected, 4_000, 1, seed=145)
    assert 0 < k1_survivors.passed_shots < 4_000

    without_probes = "\n".join(
        line for line in noisy_star.splitlines() if not line.startswith("EXP_VAL")
    )
    rec_program = clifft.compile(without_probes, runtime_frame="auto", reconstruction=True)
    rec_plan = rec_program.sampling_plan(keep_records="syndromes")
    assert not rec_plan.reconstruction_selected
    assert "conditioned gates" in rec_plan.fallback_reason


@pytest.mark.parametrize("k", [None, 0, 1], ids=["shared", "no-fault", "one-fault"])
@pytest.mark.parametrize("bit_packed", [False, True])
def test_repeated_lookup_controls_a_postselected_rotation(k: int | None, bit_packed: bool) -> None:
    # Each lookup emits the input and its complement. Their parity flips
    # the input, so after 33 rounds the inverted control is the fault bit.
    text = """
        CONTROL_TABLE[split](1, 2)
        X_ERROR(0.25) 0
        M 0
        REPEAT 33 {
            MCONTROL[split](2) rec[-1]
            MPARITY rec[-3] rec[-2] rec[-1]
        }
        CR_X(0.25) !rec[-1] 1
        EXP_VAL Z1
        M !1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """
    program = clifft.compile(
        text, runtime_frame="auto", postselection_mask=[1], normalize_syndromes=True
    )
    assert program.original_plan.uses_runtime_frame
    shots = 8193
    if k is None:
        result = clifft.sample_survivors(
            program,
            shots,
            seed=123,
            sharing=True,
            batch_size=65,
            keep_records=True,
            bit_packed=bit_packed,
        )
        assert result.execution.executor == "shared"
    else:
        result = clifft.sample_k_survivors(
            program, shots, k, seed=123, keep_records=True, bit_packed=bit_packed
        )

    rows = (
        unpack_bits(result.measurements, program.num_measurements)
        if bit_packed
        else result.measurements
    )
    assert rows.shape == (result.passed_shots, 101)
    fault = rows[:, 0]
    inputs = fault[:, None] ^ (np.arange(33, dtype=np.uint8) % 2)
    rounds = rows[:, 1:-1].reshape(-1, 33, 3)
    np.testing.assert_array_equal(rounds, np.stack([inputs, 1 - inputs, 1 - inputs], axis=2))

    # Both reference bits are one. Surviving shots retain the raw inverted
    # measurement, while the normalized observable equals the fault bit.
    assert rows[:, -1].all()
    assert not result.detectors.any()
    np.testing.assert_array_equal(result.observables[:, 0], fault)
    np.testing.assert_allclose(
        result.exp_vals[:, 0], np.where(fault, 2**-0.5, 1), atol=1e-12, rtol=0
    )

    # Clean shots always pass. A fault applies R_X(pi/4) before postselection.
    fault_rate = 0.25 if k is None else k
    assert result.logical_errors == fault.sum()
    for bit, probability in enumerate([1 - fault_rate, fault_rate * np.cos(np.pi / 8) ** 2]):
        observed = np.count_nonzero(fault == bit) / shots
        assert abs(observed - probability) < binomial_tolerance(probability, shots)


def test_gate_enum_order_syndrome_compaction_and_large_angles() -> None:
    # CR_PAULI is appended after MCONTROL so pre-existing GateType IDs do not shift.
    assert clifft.GateType.MPARITY.value == clifft.GateType.CSPP_DAG.value + 1
    assert clifft.GateType.CONTROL_TABLE.value == clifft.GateType.CSPP_DAG.value + 2
    assert clifft.GateType.MCONTROL.value == clifft.GateType.CSPP_DAG.value + 3
    assert clifft.GateType.CR_PAULI.value == clifft.GateType.MCONTROL.value + 1

    large = clifft.compile("MX 0\nCR_X(1125899906842624.25) rec[-1] 1\nM 1", runtime_frame="auto")
    small = clifft.compile("MX 0\nCR_X(0.25) rec[-1] 1\nM 1", runtime_frame="auto")
    records = ["00", "01", "10", "11"]
    np.testing.assert_allclose(
        clifft.record_probabilities(large, records),
        clifft.record_probabilities(small, records),
        atol=1e-15,
    )

    syndrome_src = (
        "MR 0\nMRX 0\nMRX 1\nCT rec[-1] 0\nCCH rec[-1] 0 1\nMX 0\nM 1\n"
        "DETECTOR rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-5]\n"
    )
    prog = clifft.compile(syndrome_src, runtime_frame="auto")
    shots = 20_000
    full = clifft.sample(prog, shots, seed=201, keep_records="all", sharing=True)
    for sharing in (False, True):
        synd = clifft.sample(
            prog, shots, seed=210 + sharing, keep_records="syndromes", sharing=sharing
        )
        _assert_close_counts(int(synd.detectors.sum()), int(full.detectors.sum()), shots)
        _assert_close_counts(int(synd.observables.sum()), int(full.observables.sum()), shots)
