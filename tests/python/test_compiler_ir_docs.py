"""Validate the HIR and sampling-plan entries in docs/compiler_ir.json.

These tests check HIR-op completeness against the C++ enum and require the
documented fields used to render both HIR operations and sampling-plan actions.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

import clifft

ROOT = Path(__file__).resolve().parent.parent.parent
HIR_HEADER = ROOT / "src" / "clifft" / "frontend" / "hir.h"
COMPILER_IR_JSON = ROOT / "docs" / "compiler_ir.json"

# Sentinel values that should NOT have documentation entries
SENTINELS = {"NUM_OP_TYPES"}


def _extract_enum_members(header: Path, enum_name: str) -> list[str]:
    """Extract member names from a C++ enum class."""
    text = header.read_text()
    pattern = rf"enum\s+class\s+{enum_name}\s*:\s*\w+\s*\{{(.*?)\}}"
    match = re.search(pattern, text, re.DOTALL)
    assert match, f"Could not find 'enum class {enum_name}' in {header}"
    body = match.group(1)
    members = re.findall(r"^\s*(\w+)", body, re.MULTILINE)
    return [m for m in members if m not in SENTINELS]


@pytest.fixture(scope="module")
def compiler_ir_data() -> dict[str, Any]:
    with open(COMPILER_IR_JSON) as f:
        return json.load(f)  # type: ignore[no-any-return]


class TestHirDocCompleteness:
    """Every C++ OpType enum member must have a compiler IR metadata entry."""

    def test_all_hir_ops_documented(self, compiler_ir_data: dict[str, Any]) -> None:
        cpp_ops = set(_extract_enum_members(HIR_HEADER, "OpType"))
        json_ops = set(compiler_ir_data["hir_ops"].keys())
        missing = cpp_ops - json_ops
        assert not missing, (
            f"HIR OpTypes in C++ but missing from docs/compiler_ir.json: {sorted(missing)}. "
            f"Add entries for these op types to keep documentation complete."
        )

    def test_no_stale_hir_docs(self, compiler_ir_data: dict[str, Any]) -> None:
        cpp_ops = set(_extract_enum_members(HIR_HEADER, "OpType"))
        json_ops = set(compiler_ir_data["hir_ops"].keys())
        stale = json_ops - cpp_ops
        assert not stale, (
            f"HIR OpTypes in docs/compiler_ir.json but removed from C++: {sorted(stale)}. "
            f"Remove these stale entries."
        )


class TestJsonStructure:
    """Validate that each entry has the required fields."""

    def test_hir_entries_have_required_fields(self, compiler_ir_data: dict[str, Any]) -> None:
        for name, doc in compiler_ir_data["hir_ops"].items():
            assert "category" in doc, f"{name} missing 'category'"
            assert "summary" in doc, f"{name} missing 'summary'"
            assert "detail" in doc, f"{name} missing 'detail'"

    def test_plan_entries_have_required_fields(self, compiler_ir_data: dict[str, Any]) -> None:
        for name, doc in compiler_ir_data["plan_actions"].items():
            assert "category" in doc, f"{name} missing 'category'"
            assert "summary" in doc, f"{name} missing 'summary'"
            assert "detail" in doc, f"{name} missing 'detail'"
            assert "operands" in doc, f"{name} missing 'operands'"


class TestHirDisplayKeywords:
    """The playground finds an op's hover text by the first keyword on its line."""

    def test_traced_ops_start_with_a_documented_keyword(
        self, compiler_ir_data: dict[str, Any]
    ) -> None:
        hir = clifft.trace(
            clifft.parse(
                """
                H 0
                T 0
                R_Z(0.3) 0
                X_ERROR(0.1) 0
                M(0.01) 0
                CX rec[-1] 1
                CS rec[-1] 1
                CT rec[-1] 1
                MPARITY rec[-1]
                CONTROL_TABLE[lut](0, 1)
                MCONTROL[lut] rec[-1]
                DETECTOR rec[-1]
                OBSERVABLE_INCLUDE(0) rec[-1]
                EXP_VAL Z1
                """
            )
        )
        seen = set()
        for index in range(len(hir)):
            op = hir[index]
            name = op.op_type.name
            seen.add(name)
            assert str(op).split()[0] in compiler_ir_data["hir_ops"][name]["display"], str(op)
        # Instrument sites need options that trace does not take from Python.
        assert seen == set(compiler_ir_data["hir_ops"]) - {"INSTRUMENT"}
