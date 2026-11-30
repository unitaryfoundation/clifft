"""Tests for the paired benchmark canary report."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest


def _load_benchmark_canary_module():
    path = Path(__file__).parents[2] / "tools" / "ci" / "benchmark_canary.py"
    spec = importlib.util.spec_from_file_location("clifft_benchmark_canary_under_test", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


benchmark_canary = _load_benchmark_canary_module()

REPOSITORY = "unitaryfoundation/clifft"
HEAD_REPOSITORY = "contributor/clifft"
BASE_SHA = "1" * 40
HEAD_SHA = "2" * 40
BENCHMARK_SHA = "4" * 40


def _registered_workloads() -> list[str]:
    return [
        name
        for path in benchmark_canary._benchmark_source_files()
        for name in re.findall(r'->Name\("([^"]+)"\)', path.read_text())
    ]


def _write_results(
    path: Path,
    results: dict[str, float],
    *,
    relative_stddev: float = 0.0,
    error: str | None = None,
) -> Path:
    benchmarks = []
    for name, value in results.items():
        for repetition, multiplier in enumerate(
            (1.0 - relative_stddev, 1.0, 1.0 + relative_stddev)
        ):
            benchmarks.append(
                {
                    "name": name,
                    "run_name": name,
                    "run_type": "iteration",
                    "repetition_index": repetition,
                    "cpu_time": value * multiplier,
                    "time_unit": "ns",
                    "error_occurred": error is not None,
                    "error_message": error or "",
                }
            )
        benchmarks.append(
            {
                "name": f"{name}_median",
                "run_name": name,
                "run_type": "aggregate",
                "aggregate_name": "median",
                "cpu_time": value,
                "time_unit": "ns",
            }
        )
    path.write_text(json.dumps({"context": {}, "benchmarks": benchmarks}))
    return path


def _write_fork_evidence(path: Path) -> Path:
    path.mkdir()
    for directory_name, multiplier in (
        ("base-first", 1.0),
        ("head-first", 1.1),
        ("head-second", 1.1),
        ("base-second", 1.0),
    ):
        directory = path / directory_name
        directory.mkdir()
        for index, name in enumerate(_registered_workloads(), start=1):
            _write_results(directory / f"{name}.json", {name: index * 1_000_000.0 * multiplier})
    benchmark_canary.write_manifest(
        path / "manifest.json",
        repository=REPOSITORY,
        pr_number=123,
        base_label="main",
        base_sha=BASE_SHA,
        head_repository=HEAD_REPOSITORY,
        head_sha=HEAD_SHA,
        run_id=456,
        repetitions=benchmark_canary.CANARY_REPETITIONS,
        min_time=benchmark_canary.CANARY_MIN_TIME,
        warmup_time=benchmark_canary.CANARY_WARMUP_TIME,
        cpu_core="3",
        cpu="Example CPU",
        compiler="Example compiler",
    )
    return path


def test_report_classifies_paired_changes(tmp_path: Path) -> None:
    base = {
        "stable": 10_000_000.0,
        "notable": 10_000_000.0,
        "regression": 10_000_000.0,
        "improvement": 10_000_000.0,
    }
    head = {
        "stable": 10_400_000.0,
        "notable": 10_600_000.0,
        "regression": 11_400_000.0,
        "improvement": 8_900_000.0,
    }
    comparisons, added, removed = benchmark_canary.compare_runs(
        _write_results(tmp_path / "base-first.json", base),
        _write_results(tmp_path / "head-first.json", head),
        _write_results(tmp_path / "head-second.json", head),
        _write_results(tmp_path / "base-second.json", base),
    )

    report = benchmark_canary.render_report(
        comparisons,
        base_label="main",
        base_sha="1234567890",
        head_sha="abcdef0123",
        repetitions=3,
        min_time=0.5,
        warmup_time=0.2,
        added=added,
        removed=removed,
        cpu="Example CPU",
        compiler="Example compiler",
        cpu_core="3",
        run_url="https://example.com/run",
    )

    assert "**Possible regression detected:** 1 of 4 benchmarks was at least 10% slower." in report
    assert "| stable | 10.0 ms | 10.4 ms | +4.0% | No material change |" in report
    assert "| notable | 10.0 ms | 10.6 ms | **+6.0%** | Notable slowdown |" in report
    assert "| regression | 10.0 ms | 11.4 ms | **+14.0%** | Possible regression |" in report
    assert "| improvement | 10.0 ms | 8.90 ms | **-11.0%** | Improvement |" in report
    assert "## :baby_chick: Performance Canary" in report
    assert "<summary>View 4 benchmark results</summary>" not in report
    assert (
        "<sub>Compared this PR (<code>abcdef0</code>) with its merge-base on "
        "<code>main</code> (<code>1234567</code>)"
    ) in report
    assert "Example CPU" in report
    assert "Pinned logical CPU: <code>3</code>" in report
    assert "Release, x86-64-v2, ThinLTO, lld" in report
    assert "[View workflow run](https://example.com/run)" in report


def test_report_notes_benchmark_set_changes(tmp_path: Path) -> None:
    comparisons, added, removed = benchmark_canary.compare_runs(
        _write_results(tmp_path / "base-first.json", {"common": 100.0, "removed": 20.0}),
        _write_results(tmp_path / "head-first.json", {"common": 100.0, "added": 30.0}),
        _write_results(tmp_path / "head-second.json", {"common": 100.0, "added": 30.0}),
        _write_results(tmp_path / "base-second.json", {"common": 100.0, "removed": 20.0}),
    )

    report = benchmark_canary.render_report(
        comparisons,
        base_label="main",
        base_sha="1234567",
        head_sha="abcdef0",
        repetitions=3,
        min_time=0.5,
        warmup_time=0.2,
        added=added,
        removed=removed,
        cpu="CPU",
        compiler="compiler",
    )

    assert "Added in the PR and not compared: added" in report
    assert "Absent from the PR and not compared: removed" in report


def test_compare_rejects_inconsistent_repeat(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="two base runs"):
        benchmark_canary.compare_runs(
            _write_results(tmp_path / "base-first.json", {"one": 100.0}),
            _write_results(tmp_path / "head-first.json", {"one": 100.0}),
            _write_results(tmp_path / "head-second.json", {"one": 100.0}),
            _write_results(tmp_path / "base-second.json", {"other": 100.0}),
        )


def test_material_change_requires_consistent_low_noise_pairs(tmp_path: Path) -> None:
    inconsistent, _, _ = benchmark_canary.compare_runs(
        _write_results(tmp_path / "inconsistent-base-first.json", {"bench": 100.0}),
        _write_results(tmp_path / "inconsistent-head-first.json", {"bench": 120.0}),
        _write_results(tmp_path / "inconsistent-head-second.json", {"bench": 100.0}),
        _write_results(tmp_path / "inconsistent-base-second.json", {"bench": 100.0}),
    )
    noisy, _, _ = benchmark_canary.compare_runs(
        _write_results(tmp_path / "noisy-base-first.json", {"bench": 100.0}),
        _write_results(tmp_path / "noisy-head-first.json", {"bench": 120.0}, relative_stddev=0.06),
        _write_results(tmp_path / "noisy-head-second.json", {"bench": 120.0}),
        _write_results(tmp_path / "noisy-base-second.json", {"bench": 100.0}),
    )

    assert inconsistent[0].assessment == "Inconclusive"
    assert noisy[0].assessment == "Inconclusive"


def test_inconclusive_summary_retains_improvements() -> None:
    improvement = benchmark_canary.Comparison(
        name="improvement",
        base_ns=1_000_000.0,
        head_ns=880_000.0,
        change=-0.12,
        first_change=-0.12,
        second_change=-0.12,
        max_relative_stddev=0.01,
    )
    inconclusive = benchmark_canary.Comparison(
        name="inconclusive",
        base_ns=1_000_000.0,
        head_ns=1_120_000.0,
        change=0.12,
        first_change=0.12,
        second_change=0.12,
        max_relative_stddev=0.06,
    )

    summary = benchmark_canary._summary([improvement, inconclusive])

    assert "**No confirmed regressions detected.**" in summary
    assert "1 benchmark showed an improvement of at least 5%." in summary
    assert "1 benchmark comparison was inconclusive." in summary


@pytest.mark.parametrize(
    ("name", "label", "rel_path", "rationale"),
    [
        (
            "squeeze_parallel_t_8192",
            "Squeeze 8192 T gates",
            "benchmarks/cpu/optimizer.cc",
            "// Expansion-only suffixes",
        ),
        (
            "phase_measurement_barriers_4096",
            "Phase pass, 4,096 measurement barriers",
            "benchmarks/cpu/optimizer.cc",
            "// Unsupported observers",
        ),
        (
            "phase_clifford_regions_4096",
            "Phase pass, 4,096 Clifford regions",
            "benchmarks/cpu/optimizer.cc",
            "// Repeated Clifford extraction",
        ),
        (
            "phase_rank_limited_region_32000",
            "Phase pass, 32,000 rank-limited rotations",
            "benchmarks/cpu/optimizer.cc",
            "// Forty independent axes",
        ),
        (
            "phase_postselection_4096",
            "Phase pass, 4,096 postselected lookahead regions",
            "benchmarks/cpu/optimizer.cc",
            "// Postselection lookahead must stop",
        ),
        (
            "sample_native_surface_d7_packed_syndromes_65536_shots",
            "sample_native_surface_d7_packed_syndromes_65536_shots",
            "benchmarks/cpu/sampling.cc",
            "// Width-zero calls spend their time",
        ),
        (
            "sample_shared_cultivation_d3_compact_grouped_65536_shots",
            "sample_shared_cultivation_d3_compact_grouped_65536_shots",
            "benchmarks/cpu/sampling.cc",
            "// Pinned shared-execution configurations",
        ),
        (
            "external_inputs_surface_d7_scalar_256_shots",
            "external_inputs_surface_d7_scalar_256_shots",
            "benchmarks/cpu/noncomp.cc",
            "// Isolate reusable quantum execution",
        ),
    ],
)
def test_report_links_workload_name_to_source_rationale(
    monkeypatch: pytest.MonkeyPatch, name: str, label: str, rel_path: str, rationale: str
) -> None:
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", "unitaryfoundation/clifft")
    source_lines_by_path = {
        path.relative_to(benchmark_canary.REPO_ROOT).as_posix(): path.read_text().splitlines()
        for path in benchmark_canary._benchmark_source_files()
    }
    rationale_line = next(
        index
        for index, line in enumerate(source_lines_by_path[rel_path], start=1)
        if line.startswith(rationale)
    )
    source_links = benchmark_canary._benchmark_source_links("abcdef0")
    assert set(_registered_workloads()) == set(source_links.keys())
    assert benchmark_canary.DISPLAY_NAMES.keys() <= source_links.keys()
    prefix = "https://github.example/unitaryfoundation/clifft/blob/abcdef0/"
    for source_link in source_links.values():
        assert source_link.startswith(prefix)
        linked_rel_path, line_str = source_link.removeprefix(prefix).rsplit("#L", 1)
        assert source_lines_by_path[linked_rel_path][int(line_str) - 1].startswith("//")
    comparison = benchmark_canary.Comparison(
        name=name,
        base_ns=100.0,
        head_ns=100.0,
        change=0.0,
        first_change=0.0,
        second_change=0.0,
        max_relative_stddev=0.0,
    )

    report = benchmark_canary.render_report(
        [comparison],
        base_label="main",
        base_sha="1234567",
        head_sha="abcdef0",
        repetitions=3,
        min_time=0.5,
        warmup_time=0.2,
        added=[],
        removed=[],
        cpu="CPU",
        compiler="compiler",
    )

    expected_link = f"{prefix}{rel_path}#L{rationale_line}"
    assert "<summary>View 1 benchmark result</summary>" in report
    assert f"| [{label}]({expected_link}) |" in report


def test_failure_report_uses_succinct_heading() -> None:
    report = benchmark_canary.render_failure(
        base_label="main",
        base_sha="1234567",
        head_sha="abcdef0",
    )

    assert "## :baby_chick: Performance Canary" in report
    assert "(advisory)" not in report


def _comparison(
    name: str,
    base_ns: float,
    change: float,
    *,
    first_change: float | None = None,
    second_change: float | None = None,
    max_relative_stddev: float = 0.0,
) -> Any:
    return benchmark_canary.Comparison(
        name=name,
        base_ns=base_ns,
        head_ns=base_ns * (1.0 + change),
        change=change,
        first_change=change if first_change is None else first_change,
        second_change=change if second_change is None else second_change,
        max_relative_stddev=max_relative_stddev,
    )


def _render_comparisons(comparisons: list[Any], **kwargs: Any) -> str:
    report: str = benchmark_canary.render_report(
        comparisons,
        base_label="main",
        base_sha="1234567890",
        head_sha="abcdef0123",
        repetitions=3,
        min_time=0.5,
        warmup_time=0.2,
        added=[],
        removed=[],
        cpu="CPU",
        compiler="compiler",
        **kwargs,
    )
    return report


@pytest.mark.parametrize(
    ("base_ns", "head_first_ns", "head_second_ns", "expected"),
    [
        (50_000.0, 57_500.0, 57_500.0, "Micro-workload change"),
        (50_000.0, 65_000.0, 65_000.0, "Possible regression"),
        (50_000.0, 35_000.0, 35_000.0, "Improvement"),
        (50_000.0, 57_500.0, 50_000.0, "Inconclusive"),
        (150_000.0, 172_500.0, 172_500.0, "Possible regression"),
    ],
)
def test_micro_workloads_need_a_larger_change_for_a_verdict(
    tmp_path: Path,
    base_ns: float,
    head_first_ns: float,
    head_second_ns: float,
    expected: str,
) -> None:
    comparisons, _, _ = benchmark_canary.compare_runs(
        _write_results(tmp_path / "base-first.json", {"bench": base_ns}),
        _write_results(tmp_path / "head-first.json", {"bench": head_first_ns}),
        _write_results(tmp_path / "head-second.json", {"bench": head_second_ns}),
        _write_results(tmp_path / "base-second.json", {"bench": base_ns}),
    )

    assert comparisons[0].assessment == expected


def test_micro_workload_change_is_reported_without_a_verdict() -> None:
    micro = _comparison("micro", 50_000.0, 0.15)
    stable = _comparison("stable", 1_000_000.0, 0.01)

    report = _render_comparisons([stable, micro])

    assert (
        "**No possible regressions detected.** 1 micro-workload benchmark changed by at least "
        "5% and is reported without a verdict."
    ) in report
    assert "No material performance changes detected" not in report
    assert "| micro | 50.0 us | 57.5 us | **+15.0%** | Micro-workload change |" in report
    assert "<details>\n<summary>View" not in report


def test_micro_workload_change_does_not_count_as_a_regression() -> None:
    regression = _comparison("regression", 1_000_000.0, 0.20)
    micro = _comparison("micro", 50_000.0, 0.15)

    summary = benchmark_canary._summary([regression, micro])

    assert summary == (
        "**Possible regression detected:** 1 of 2 benchmarks was at least 10% slower. "
        "1 micro-workload benchmark changed by at least 5% and is reported without a verdict. "
        "This does not block merging."
    )


def test_micro_workload_summary_follows_other_sentences() -> None:
    improvement = _comparison("improvement", 1_000_000.0, -0.12)
    micro_slower = _comparison("micro_slower", 50_000.0, 0.15)
    micro_faster = _comparison("micro_faster", 50_000.0, -0.15)
    inconclusive = _comparison("inconclusive", 1_000_000.0, 0.12, max_relative_stddev=0.06)

    improvements_only = benchmark_canary._summary([improvement, micro_slower, micro_faster])
    with_inconclusive = benchmark_canary._summary([inconclusive, micro_slower, micro_faster])

    assert improvements_only == (
        "**No possible regressions detected.** 1 benchmark showed an improvement of at least 5%. "
        "2 micro-workload benchmarks changed by at least 5% and are reported without a verdict."
    )
    assert with_inconclusive == (
        "**No confirmed regressions detected.** 1 benchmark comparison was inconclusive. "
        "2 micro-workload benchmarks changed by at least 5% and are reported without a verdict. "
        "This does not block merging."
    )


@pytest.mark.parametrize(
    ("base_distance", "sentence"),
    [
        (
            3,
            "<code>main</code> has 3 newer commits that are not part of this comparison; "
            "merge or rebase onto <code>main</code> to measure against its tip.",
        ),
        (
            1,
            "<code>main</code> has 1 newer commit that is not part of this comparison; "
            "merge or rebase onto <code>main</code> to measure against its tip.",
        ),
        (0, None),
        (None, None),
    ],
)
def test_report_notes_base_commits_beyond_the_merge_base(
    base_distance: int | None, sentence: str | None
) -> None:
    report = _render_comparisons(
        [_comparison("stable", 1_000_000.0, 0.0)], base_distance=base_distance
    )

    assert "with its merge-base on <code>main</code> (<code>1234567</code>)" in report
    if sentence is None:
        assert "newer commit" not in report
    else:
        assert sentence in report
    assert "Benchmarks under 100 us need at least 25% to count as a possible" in report


def test_failure_report_names_the_merge_base() -> None:
    report = benchmark_canary.render_failure(
        base_label="main",
        base_sha="1234567",
        head_sha="abcdef0",
        base_distance=2,
    )
    without_distance = benchmark_canary.render_failure(
        base_label="main",
        base_sha="1234567",
        head_sha="abcdef0",
    )

    assert (
        "Attempted to compare this PR (<code>abcdef0</code>) with its merge-base on "
        "<code>main</code> (<code>1234567</code>)."
    ) in report
    assert (
        "<code>main</code> has 2 newer commits that are not part of this comparison; "
        "merge or rebase onto <code>main</code> to measure against its tip."
    ) in report
    assert "with its merge-base on <code>main</code>" in without_distance
    assert "newer commit" not in without_distance


def test_parser_rejects_failed_google_benchmark_run(tmp_path: Path) -> None:
    path = _write_results(tmp_path / "failed.json", {"one": 100.0}, error="benchmark failed")
    with pytest.raises(ValueError, match="did not succeed"):
        benchmark_canary.parse_google_benchmarks(path)


def test_parser_normalizes_time_units(tmp_path: Path) -> None:
    path = tmp_path / "units.json"
    path.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "name": "one",
                        "run_name": "one",
                        "run_type": "iteration",
                        "cpu_time": 1.25,
                        "time_unit": "ms",
                    }
                ]
            }
        )
    )

    assert benchmark_canary.parse_google_benchmarks(path)["one"].median_ns == 1_250_000


def test_parser_combines_one_benchmark_per_file(tmp_path: Path) -> None:
    directory = tmp_path / "results"
    directory.mkdir()
    _write_results(directory / "one.json", {"one": 100.0})
    _write_results(directory / "two.json", {"two": 200.0})

    assert set(benchmark_canary.parse_google_benchmarks(directory)) == {"one", "two"}


def test_fork_report_validates_evidence_and_uses_base_workloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)

    report = benchmark_canary.render_fork_report(
        evidence,
        expected_repository=REPOSITORY,
        expected_pr_number=123,
        expected_base_label="main",
        expected_base_sha=BASE_SHA,
        expected_head_repository=HEAD_REPOSITORY,
        expected_head_sha=HEAD_SHA,
        expected_run_id=456,
        run_url="https://github.example/run/456",
        benchmark_sha=BENCHMARK_SHA,
    )

    workload_count = len(_registered_workloads())
    assert (
        f"**Possible regression detected:** {workload_count} of {workload_count} "
        "benchmarks were at least 10% slower." in report
    )
    for filename in ("optimizer.cc", "sampling.cc", "noncomp.cc"):
        assert f"/{REPOSITORY}/blob/{BENCHMARK_SHA}/benchmarks/cpu/{filename}#L" in report
    assert f"/blob/{BASE_SHA}/" not in report
    assert f"/blob/{HEAD_SHA}/" not in report
    assert "Runner CPU: ` Example CPU `" in report
    assert "Workloads and fixtures come from the base revision for fork isolation." in report
    assert "[View workflow run](https://github.example/run/456)" in report
    for label in (
        "Phase pass, 4,096 measurement barriers",
        "Phase pass, 4,096 Clifford regions",
        "Phase pass, 32,000 rank-limited rotations",
    ):
        assert f"| [{label}](" in report


def test_fork_report_rejects_invalid_benchmark_revision(tmp_path: Path) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")

    with pytest.raises(ValueError, match="invalid commit SHA"):
        benchmark_canary.render_fork_report(
            evidence,
            expected_repository=REPOSITORY,
            expected_pr_number=123,
            expected_base_label="main",
            expected_base_sha=BASE_SHA,
            expected_head_repository=HEAD_REPOSITORY,
            expected_head_sha=HEAD_SHA,
            expected_run_id=456,
            run_url="https://github.example/run/456",
            benchmark_sha="not-a-sha",
        )


def test_fork_report_rejects_manifest_not_bound_to_run(tmp_path: Path) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    manifest_path = evidence / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["head_sha"] = "3" * 40
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="head_sha does not match"):
        benchmark_canary.render_fork_report(
            evidence,
            expected_repository=REPOSITORY,
            expected_pr_number=123,
            expected_base_label="main",
            expected_base_sha=BASE_SHA,
            expected_head_repository=HEAD_REPOSITORY,
            expected_head_sha=HEAD_SHA,
            expected_run_id=456,
            run_url="https://github.example/run/456",
            benchmark_sha=BENCHMARK_SHA,
        )


def test_fork_report_rejects_base_revision_not_bound_to_artifact(tmp_path: Path) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    manifest_path = evidence / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["base_sha"] = "3" * 40
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="base_sha does not match"):
        benchmark_canary.render_fork_report(
            evidence,
            expected_repository=REPOSITORY,
            expected_pr_number=123,
            expected_base_label="main",
            expected_base_sha=BASE_SHA,
            expected_head_repository=HEAD_REPOSITORY,
            expected_head_sha=HEAD_SHA,
            expected_run_id=456,
            run_url="https://github.example/run/456",
            benchmark_sha=BENCHMARK_SHA,
        )


def test_fork_report_accepts_workloads_independent_of_display_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    for leg in ("base-first", "head-first", "head-second", "base-second"):
        _write_results(evidence / leg / "new_workload.json", {"new_workload": 100.0})
    monkeypatch.setattr(
        benchmark_canary, "DISPLAY_NAMES", {"only_in_newer_main": "A newer workload"}
    )

    report = benchmark_canary.render_fork_report(
        evidence,
        expected_repository=REPOSITORY,
        expected_pr_number=123,
        expected_base_label="main",
        expected_base_sha=BASE_SHA,
        expected_head_repository=HEAD_REPOSITORY,
        expected_head_sha=HEAD_SHA,
        expected_run_id=456,
        run_url="https://github.example/run/456",
        benchmark_sha=BENCHMARK_SHA,
    )

    assert "| new_workload | 100 ns | 100 ns | +0.0% | No material change |" in report
    assert "A newer workload" not in report


@pytest.mark.parametrize("legs", [("base-first",), ("base-first", "base-second")])
def test_fork_report_rejects_inconsistent_workload_sets(
    tmp_path: Path, legs: tuple[str, ...]
) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    for leg in legs:
        _write_results(evidence / leg / "new_workload.json", {"new_workload": 100.0})

    with pytest.raises(ValueError, match="different (benchmarks|workloads)"):
        benchmark_canary.render_fork_report(
            evidence,
            expected_repository=REPOSITORY,
            expected_pr_number=123,
            expected_base_label="main",
            expected_base_sha=BASE_SHA,
            expected_head_repository=HEAD_REPOSITORY,
            expected_head_sha=HEAD_SHA,
            expected_run_id=456,
            run_url="https://github.example/run/456",
            benchmark_sha=BENCHMARK_SHA,
        )


@pytest.mark.parametrize(
    ("filename", "name", "error"),
    [
        ("bad-name.json", "bad-name", "invalid filename"),
        ("notes.txt", "new_workload", "invalid filename"),
        ("new_workload.json", "another_workload", "does not match its filename"),
        ("new_workload.json", "[link](https://example.invalid)", "does not match its filename"),
    ],
)
def test_fork_results_reject_malformed_workload_names(
    tmp_path: Path, filename: str, name: str, error: str
) -> None:
    _write_results(tmp_path / filename, {name: 100.0})

    with pytest.raises(ValueError, match=error):
        benchmark_canary._validate_fork_results(tmp_path, 3)


@pytest.mark.parametrize("count", [0, benchmark_canary.MAX_BENCHMARK_FILES + 1])
def test_fork_results_reject_invalid_file_counts(tmp_path: Path, count: int) -> None:
    for index in range(count):
        (tmp_path / f"workload_{index}.json").write_text("{}")

    with pytest.raises(ValueError, match="invalid file count"):
        benchmark_canary._validate_fork_results(tmp_path, 3)


def test_fork_results_reject_multiple_workloads_in_one_file(tmp_path: Path) -> None:
    _write_results(tmp_path / "one.json", {"one": 100.0, "two": 200.0})

    with pytest.raises(ValueError, match="does not match its filename"):
        benchmark_canary._validate_fork_results(tmp_path, 3)


def test_fork_results_reject_incomplete_repetitions(tmp_path: Path) -> None:
    path = _write_results(tmp_path / "one.json", {"one": 100.0})
    payload = json.loads(path.read_text())
    payload["benchmarks"].pop(0)
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="unexpected repetition count"):
        benchmark_canary._validate_fork_results(tmp_path, 3)


def test_fork_report_rejects_multiline_environment_text(tmp_path: Path) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    manifest_path = evidence / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["compiler"] = "compiler\nforged report"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="invalid compiler"):
        benchmark_canary.render_fork_report(
            evidence,
            expected_repository=REPOSITORY,
            expected_pr_number=123,
            expected_base_label="main",
            expected_base_sha=BASE_SHA,
            expected_head_repository=HEAD_REPOSITORY,
            expected_head_sha=HEAD_SHA,
            expected_run_id=456,
            run_url="https://github.example/run/456",
            benchmark_sha=BENCHMARK_SHA,
        )


def test_fork_report_quotes_markdown_in_environment_text(tmp_path: Path) -> None:
    evidence = _write_fork_evidence(tmp_path / "evidence")
    manifest_path = evidence / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cpu"] = "[click](https://example.invalid)"
    manifest["compiler"] = "compiler `with` backticks"
    manifest_path.write_text(json.dumps(manifest))

    report = benchmark_canary.render_fork_report(
        evidence,
        expected_repository=REPOSITORY,
        expected_pr_number=123,
        expected_base_label="main",
        expected_base_sha=BASE_SHA,
        expected_head_repository=HEAD_REPOSITORY,
        expected_head_sha=HEAD_SHA,
        expected_run_id=456,
        run_url="https://github.example/run/456",
        benchmark_sha=BENCHMARK_SHA,
    )

    assert "Runner CPU: ` [click](https://example.invalid) `" in report
    assert "Compiler: `` compiler `with` backticks ``" in report
    assert "<code>[click]" not in report


def test_manifest_rejects_settings_not_supported_by_reporter(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="settings do not match"):
        benchmark_canary.write_manifest(
            tmp_path / "manifest.json",
            repository=REPOSITORY,
            pr_number=123,
            base_label="main",
            base_sha=BASE_SHA,
            head_repository=HEAD_REPOSITORY,
            head_sha=HEAD_SHA,
            run_id=456,
            repetitions=4,
            min_time=benchmark_canary.CANARY_MIN_TIME,
            warmup_time=benchmark_canary.CANARY_WARMUP_TIME,
            cpu_core="3",
            cpu="Example CPU",
            compiler="Example compiler",
        )
