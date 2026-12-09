"""Focused contracts for statevector extraction from compiled programs."""

from typing import Any

import numpy as np
import pytest
from conftest import assert_statevectors_equiv

import clifft


def test_statevector_preserves_relative_amplitudes() -> None:
    program = clifft.compile("H 0\nT 0\nT 0\nH 0")
    assert_statevectors_equiv(
        np.asarray(clifft.get_statevector(program)),
        np.asarray([0.5 + 0.5j, 0.5 - 0.5j]),
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "circuit,kwargs",
    [
        ("M 0", {}),
        ("M(0.1) 0", {}),
        ("X_ERROR(0.1) 0", {}),
        ("M 0\nDETECTOR rec[-1]", {}),
        ("M 0\nDETECTOR rec[-1]", {"postselection_mask": [1]}),
        ("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]", {}),
        ("M 0\nCX rec[-1] 1", {}),
    ],
)
def test_statevector_rejects_nonunitary_programs(circuit: str, kwargs: dict[str, Any]) -> None:
    program = clifft.compile(circuit, **kwargs)
    with pytest.raises(ValueError, match="requires pure-state unitary evolution"):
        clifft.get_statevector(program)


def test_statevector_allows_expectation_probes() -> None:
    with_probe = clifft.compile("H 0\nEXP_VAL X0")
    without_probe = clifft.compile("H 0")
    assert_statevectors_equiv(
        np.asarray(clifft.get_statevector(with_probe)),
        np.asarray(clifft.get_statevector(without_probe)),
        rtol=1e-10,
    )


def test_drop_non_unitary_pass_enables_unitary_skeleton() -> None:
    hir = clifft.trace(clifft.parse("H 0\nM 0\nX_ERROR(0.1) 0"))
    passes = clifft.HirPassManager()
    passes.add(clifft.DropNonUnitaryPass())
    passes.run(hir)
    program = clifft.lower(hir)
    expected = 1.0 / np.sqrt(2.0)
    assert_statevectors_equiv(
        np.asarray(clifft.get_statevector(program)),
        np.asarray([expected, expected]),
        rtol=1e-10,
    )


def test_statevector_keeps_existing_dense_limit() -> None:
    program = clifft.compile("H 10")
    with pytest.raises(RuntimeError, match="limited to 10 qubits"):
        clifft.get_statevector(program)
