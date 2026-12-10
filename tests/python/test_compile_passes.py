"""Tests for compile() and lower() with configurable HIR optimization passes."""

import gc

import pytest
from conftest import assert_statevectors_equiv, random_dense_clifford_t_circuit

import clifft


def test_compile_default_matches_explicit_pipeline() -> None:
    text = "H 0\nT 0\nCNOT 0 1\nM 0 1"
    compiled = clifft.compile(text)

    hir = clifft.trace(clifft.parse(text))
    clifft.default_hir_pass_manager().run(hir)
    manual = clifft.lower(hir)

    assert compiled.num_actions == manual.num_actions
    assert compiled.peak_active_width == manual.peak_active_width


def test_compile_explicit_none_skips_optimization() -> None:
    text = "H 0\nT 0\nCNOT 0 1\nM 0 1"
    compiled = clifft.compile(text, hir_passes=None, reconstruction=False)
    manual = clifft.lower(clifft.trace(clifft.parse(text)))

    assert compiled.num_actions == manual.num_actions
    assert compiled.peak_active_width == manual.peak_active_width


def test_hir_passes_reduce_t_cancellation() -> None:
    text = "H 0\nT 0\nT_DAG 0\nM 0"
    unoptimized = clifft.compile(text, hir_passes=None)
    optimized = clifft.compile(text)
    assert optimized.peak_active_width <= unoptimized.peak_active_width


def test_compile_postselection_with_passes() -> None:
    program = clifft.compile(
        "H 0\nM 0\nDETECTOR rec[-1]",
        postselection_mask=[1],
        hir_passes=clifft.default_hir_pass_manager(),
    )
    assert program.num_detectors == 1
    assert program.has_postselection


@pytest.mark.parametrize(
    "num_qubits,depth,seed",
    [(3, 50, 5000), (4, 80, 5001), (5, 100, 5002), (6, 100, 5004)],
)
def test_statevector_equiv_with_passes(num_qubits: int, depth: int, seed: int) -> None:
    text = random_dense_clifford_t_circuit(num_qubits, depth, seed)
    baseline = clifft.get_statevector(clifft.compile(text, hir_passes=None))
    optimized = clifft.get_statevector(clifft.compile(text))
    assert_statevectors_equiv(optimized, baseline)


def test_custom_pass_manager_via_compile() -> None:
    manager = clifft.HirPassManager()
    manager.add(clifft.PeepholeFusionPass())
    program = clifft.compile("H 0\nT 0\nT_DAG 0\nM 0", hir_passes=manager)
    assert program.peak_active_width == 0


def test_default_overrides_replace_in_original_slot() -> None:
    phase = clifft.PhasePolynomialPass(max_variables=0)
    manager = clifft.default_hir_pass_manager(overrides=[phase])
    program = clifft.compile("H 0\nT 0\nT_DAG 0\nT 1\nH 1\nM 0 1", hir_passes=manager)

    # Peephole cancels the pair before this disabled phase pass sees T 1.
    # The retained rotation pass removes T 1 afterward.
    assert phase.input_t_count == phase.output_t_count == 1
    assert not phase.applied
    assert program.peak_active_width == 0


@pytest.mark.parametrize("empty", [[], ()])
def test_empty_overrides_preserve_defaults(empty: object) -> None:
    source = "H 0 1\nT 0\nT 1\nH 0 1\nM 0 1"
    expected = clifft.trace(clifft.parse(source))
    actual = clifft.trace(clifft.parse(source))
    clifft.default_hir_pass_manager().run(expected)
    clifft.default_hir_pass_manager(overrides=empty).run(actual)
    assert actual.as_dict() == expected.as_dict()


@pytest.mark.parametrize("seed", [5000, 5001, 5002, 5004])
def test_default_configured_override_matches_default_pipeline(seed: int) -> None:
    source = random_dense_clifford_t_circuit(4, 80, seed)
    expected = clifft.trace(clifft.parse(source))
    actual = clifft.trace(clifft.parse(source))
    clifft.default_hir_pass_manager().run(expected)
    clifft.default_hir_pass_manager(overrides=[clifft.PhasePolynomialPass()]).run(actual)
    assert actual.as_dict() == expected.as_dict()


def test_multiple_overrides_ignore_argument_order() -> None:
    phase = clifft.PhasePolynomialPass(max_variables=0)
    peephole = clifft.PeepholeFusionPass()
    manager = clifft.default_hir_pass_manager(overrides=(phase, peephole))
    source = "H 0 1\nT 0\nT_DAG 0\nT 0\nT 1\nH 0 1\nM 0 1"
    hir = clifft.trace(clifft.parse(source))
    manager.run(hir)

    assert peephole.cancellations == 1
    assert phase.input_t_count == 2
    assert clifft.lower(hir).peak_active_width == 1


def test_overrides_retain_each_instance_until_manager_is_deleted() -> None:
    deleted = []

    class TrackedPhase(clifft.PhasePolynomialPass):
        def __del__(self) -> None:
            deleted.append(True)

    overrides = [TrackedPhase(max_variables=0)]
    manager = clifft.default_hir_pass_manager(overrides=overrides)
    overrides.clear()
    gc.collect()
    assert deleted == []
    program = clifft.compile("T 0", hir_passes=manager)
    assert program.peak_active_width == 0
    del manager
    gc.collect()
    assert deleted == [True]


def test_duplicate_overrides_are_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate override for PhasePolynomialPass"):
        clifft.default_hir_pass_manager(
            overrides=[clifft.PhasePolynomialPass(), clifft.PhasePolynomialPass(max_variables=0)]
        )


@pytest.mark.parametrize("pass_type", [clifft.RemoveNoisePass, clifft.DropNonUnitaryPass])
def test_plan_selection_rejects_a_pass_that_changes_the_distribution(pass_type: type) -> None:
    passes = clifft.default_hir_pass_manager()
    passes.add(pass_type())
    text = "H 0\nX_ERROR(0.25) 0\nM 0"
    with pytest.raises(ValueError, match="changes the sampling distribution"):
        clifft.compile(text, hir_passes=passes)
    with pytest.raises(ValueError, match="changes the sampling distribution"):
        clifft.lower(clifft.trace(clifft.parse(text)), runtime_frame=True, hir_passes=passes)
    # GPU compile() entry points share _prepare_hir_for_lowering and enforce
    # the same optimization-passes-only rule.
    with pytest.raises(ValueError, match="changes the sampling distribution"):
        clifft._prepare_hir_for_lowering(text, hir_passes=passes)


def test_lower_prefers_the_optimized_plan_on_a_width_tie() -> None:
    hir = clifft.trace(clifft.parse("H 0\nR_Z(0.1) 0\nR_Z(0.2) 0\nMX 0\nDETECTOR rec[-1]"))
    before = clifft.lower(hir)
    passes = clifft.default_hir_pass_manager()
    optimized = clifft.lower(hir, postselection_mask=[1], hir_passes=passes)
    assert optimized.has_postselection
    assert before.peak_active_width == optimized.peak_active_width == 1
    assert optimized.num_actions < before.num_actions


@pytest.mark.parametrize(("expected", "gate"), [(0, "T"), (1, "T_DAG")])
def test_lower_uses_postselection_overrides_during_optimization(expected: int, gate: str) -> None:
    circuit = clifft.parse(
        f"H 0 1\nM 1\nDETECTOR rec[-1]\nT 0\nCX 0 1\n{gate} 1\nCX 0 1\nMX 0\n"
        "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    hir = clifft.trace(circuit, postselection_mask=[0])
    phase = clifft.PhasePolynomialPass()
    passes = clifft.HirPassManager()
    passes.add(phase)
    options = dict(postselection_mask=[1], expected_detectors=[expected], expected_observables=[1])
    selected = clifft.lower(hir, hir_passes=passes, **options)
    assert phase.blocks_reduced == 1
    assert selected.peak_active_width == 0
    assert hir.postselection_mask == [0]
    assert hir.expected_detectors == hir.expected_observables == []
    traced = clifft.trace(circuit, **options)
    passes.run(traced)
    assert selected.original_plan.inspect() == clifft.lower(traced).original_plan.inspect()


def test_lower_rejects_incompatible_options_before_running_passes() -> None:
    hir = clifft.trace(
        clifft.parse("H 0 1 2\nM 0\nDETECTOR rec[-1]\nT 1\nCS rec[-1] 2\nT 1\nMX 1 2"),
        postselection_mask=[1],
    )
    fusion = clifft.PeepholeFusionPass()
    passes = clifft.HirPassManager()
    passes.add(fusion)
    with pytest.raises(ValueError, match="runtime_frame"):
        clifft.lower(hir, hir_passes=passes)
    with pytest.raises(ValueError, match="postselection_mask"):
        clifft.lower(hir, runtime_frame=True, postselection_mask=[], hir_passes=passes)
    with pytest.raises(ValueError, match="expected_detectors"):
        clifft.lower(hir, runtime_frame=True, expected_detectors=[1], hir_passes=passes)
    assert fusion.fusions == 0
    clifft.lower(hir, runtime_frame=True, hir_passes=passes)
    assert fusion.fusions == 1


@pytest.mark.parametrize("pass_type", [clifft.RemoveNoisePass, clifft.DropNonUnitaryPass])
def test_nondefault_overrides_are_rejected(pass_type: type) -> None:
    with pytest.raises(ValueError, match="is not a default HIR pass"):
        clifft.default_hir_pass_manager(overrides=[pass_type()])


@pytest.mark.parametrize("invalid", [None, 1, "PhasePolynomialPass", clifft.PhasePolynomialPass])
def test_override_instances_are_required(invalid: object) -> None:
    with pytest.raises(TypeError, match="overrides must contain HIR pass instances"):
        clifft.default_hir_pass_manager(overrides=[invalid])


def test_overrides_require_a_sequence() -> None:
    with pytest.raises(TypeError):
        clifft.default_hir_pass_manager(overrides=None)
