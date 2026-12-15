"""MkDocs macros for compiler metadata and published benchmark views."""

import json
import math
import posixpath
from pathlib import Path
from typing import Any


def define_env(env: Any) -> None:
    """Called by mkdocs-macros-plugin to inject template variables."""
    docs_dir = Path(env.conf["docs_dir"])
    data_path = docs_dir / "compiler_ir.json"

    with open(data_path) as f:
        data = json.load(f)

    site_url = env.conf["site_url"].rstrip("/")
    env.variables["playground_url"] = f"{site_url}/playground/"

    @env.macro
    def throughput_widget() -> str:
        """Render the published benchmark view and its no-JavaScript table."""
        asset_dir = "assets/performance/"
        view = json.loads((docs_dir / asset_dir / "simulator-throughput.json").read_text())
        if view["format"] != "clifft-bench/throughput/v3":
            raise ValueError(f"Unsupported throughput export format: {view['format']!r}")
        evidence = env.page.meta["throughput_evidence"]
        sources = {
            key: {**source, "url": evidence[source["run"]["id"]]}
            for key, source in view["sources"].items()
        }
        series = {item["variant_id"]: item for item in view["series"]}
        simulators = {item["simulator"]["implementation_id"]: item for item in view["series"]}

        def rate_label(value: float) -> str:
            for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
                if value >= scale:
                    return f"{value / scale:.3g}{suffix}"
            return f"{value:.3g}"

        def rate_detail(value: float | None) -> str:
            if value is None:
                return "Not recorded"
            if value >= 100:
                return f"{value:,.0f}"
            if value >= 10:
                return f"{value:,.2f}"
            return f"{value:,.3f}"

        def duration_label(value: float | None) -> str:
            if value is None:
                return "Not recorded"
            if value >= 1.0:
                return f"{value:.3g} s"
            if value >= 1e-3:
                return f"{value * 1e3:.3g} ms"
            return f"{value * 1e6:.3g} \u00b5s"

        def speedup_label(value: float | None) -> str:
            if value is None:
                return "Not recorded"
            return f"{value:.3g}\u00d7"

        def error_label(value: Any) -> str:
            if isinstance(value, dict):
                return str(value.get("message") or value.get("type") or value)
            return str(value)

        mode_meta = {
            "records": {
                "key": "records",
                "label": "Packed samples",
                "detail": "postselection off",
            },
            "survivor-records": {
                "key": "survivor-records",
                "label": "Survivor records",
                "detail": "postselection on",
            },
            "survivor-counts": {
                "key": "survivor-counts",
                "label": "Survivor counts",
                "detail": "postselection on",
            },
        }
        modes_seen: set[str] = set()
        cores_seen: set[int] = set()

        # Positions and ticks use the supplied panel limits, even when a series is hidden.
        for panel in view["panels"]:
            jobs = {row["job"] for row in panel["rows"]}
            if len(jobs) != 1:
                raise ValueError(f"Mixed or missing job values in panel {panel['title']!r}")
            mode_key = next(iter(jobs))
            if mode_key not in mode_meta:
                raise ValueError(f"Unknown job {mode_key!r} in panel {panel['title']!r}")

            thread_counts = {
                value["threads_requested"]
                for row in panel["rows"]
                for value in row["values"]
                if value.get("threads_requested") is not None
            }
            if len(thread_counts) != 1:
                raise ValueError(
                    f"Expected one core budget in panel {panel['title']!r}, got {thread_counts!r}"
                )
            cores = next(iter(thread_counts))
            modes_seen.add(mode_key)
            cores_seen.add(cores)

            parts = [part.strip() for part in panel["title"].split("\u00b7")]
            panel["mode"] = mode_key
            panel["mode_label"] = mode_meta[mode_key]["label"]
            panel["cores"] = str(cores)
            panel["cores_label"] = "1 core" if cores == 1 else f"{cores} cores"
            panel["category"] = parts[-1] if parts else panel["title"]

            low, high = map(math.log10, panel["x_limits"])
            step = max(1, math.ceil((high - low) / 6))
            panel["ticks"] = [
                {"position": 100 * (power - low) / (high - low), "label": rate_label(10**power)}
                for power in range(math.ceil(low), math.floor(high) + 1, step)
            ]
            simulators_present: set[str] = set()
            panel_has_variability = False
            for row in panel["rows"]:
                row["circuit_url"] = env.page.meta["throughput_circuits"][row["artifact_sha256"]]
                semantics = row["semantics"]
                if row["job"] == "records":
                    row["postselection_summary"] = (
                        "Postselection off; returns all detectors and observables"
                    )
                else:
                    output_kind = (
                        "survivor records"
                        if row["job"] == "survivor-records"
                        else "survivor counts"
                    )
                    if semantics.get("postselect_all_detectors"):
                        prefix = f"All-detector postselection ({output_kind})"
                    elif semantics.get("postselection_detector_indices"):
                        count = len(semantics["postselection_detector_indices"])
                        prefix = f"{count}-detector postselection ({output_kind})"
                    else:
                        prefix = f"Postselection on ({output_kind})"
                    observable_index = semantics.get("observable_index")
                    if observable_index is not None:
                        row["postselection_summary"] = f"{prefix}; observable {observable_index}"
                    else:
                        row["postselection_summary"] = prefix

                for value in row["values"]:
                    rate = value["median_attempted_shots_per_second"]
                    if value["outcome"] != "out of scope":
                        simulators_present.add(
                            series[value["variant_id"]]["simulator"]["implementation_id"]
                        )
                    high_var = bool(value.get("high_variability"))
                    value["high_variability"] = high_var
                    sample_rates = value.get("sample_rates")
                    value["sample_rates_label"] = (
                        ", ".join(rate_detail(r) for r in sample_rates) if sample_rates else None
                    )
                    if value["outcome"] == "measured":
                        if high_var:
                            panel_has_variability = True
                        value["position"] = 100 * (math.log10(rate) - low) / (high - low)
                        suffix = "\u2020" if high_var else ""
                        value["label"] = rate_label(rate) + "/s" + suffix
            panel["simulators_present"] = sorted(simulators_present)
            panel["has_high_variability"] = panel_has_variability

        modes = [
            mode_meta[key]
            for key in ("records", "survivor-records", "survivor-counts")
            if key in modes_seen
        ]
        core_options = [
            {"key": str(c), "label": "1 core" if c == 1 else f"{c} cores"}
            for c in sorted(cores_seen)
        ]
        default_mode = modes[0]["key"]
        default_cores = core_options[0]["key"]
        any_high_variability = any(panel["has_high_variability"] for panel in view["panels"])

        templates = env.env.overlay(autoescape=True)
        templates.filters = {
            **templates.filters,
            "number": lambda value: "Not recorded" if value is None else format(value, ","),
            "rate": rate_detail,
            "duration": duration_label,
            "speedup": speedup_label,
            "error_text": error_label,
        }
        template = (docs_dir / "templates/throughput.html").read_text()
        return str(
            templates.from_string(template).render(
                view=view,
                series=series,
                simulators=simulators,
                sources=sources,
                modes=modes,
                core_options=core_options,
                default_mode=default_mode,
                default_cores=default_cores,
                any_high_variability=any_high_variability,
                assets=posixpath.relpath(asset_dir, posixpath.dirname(env.page.url)) + "/",
            )
        )

    # -- HIR ops --
    hir_ops = data.get("hir_ops", {})
    hir_categories_order = [
        "Non-Clifford",
        "Measurement",
        "Instrument",
        "Feedback",
        "Noise",
        "QEC",
    ]
    hir_by_category: dict[str, list[dict[str, object]]] = {}
    for cat in hir_categories_order:
        hir_by_category[cat] = []
    for name, info in hir_ops.items():
        cat = info.get("category", "Meta")
        entry = {"name": name, **info}
        if cat not in hir_by_category:
            hir_by_category[cat] = []
        hir_by_category[cat].append(entry)

    unknown_hir_categories = sorted(set(hir_by_category) - set(hir_categories_order))
    if unknown_hir_categories:
        raise ValueError(
            "docs/compiler_ir.json contains HIR categories missing from docs/macros.py: "
            + ", ".join(unknown_hir_categories)
        )

    env.variables["hir_ops"] = hir_ops
    env.variables["hir_categories"] = [c for c in hir_categories_order if hir_by_category.get(c)]
    env.variables["hir_by_category"] = hir_by_category

    # -- Sampling plan actions --
    plan_actions = data.get("plan_actions", {})
    plan_categories_order = [
        "Rotation",
        "Measurement",
        "Classical",
        "Output",
        "Instrument",
    ]
    plan_by_category: dict[str, list[dict[str, object]]] = {}
    for cat in plan_categories_order:
        plan_by_category[cat] = []
    for name, info in plan_actions.items():
        cat = info.get("category", "")
        entry = {"name": name, **info}
        if cat not in plan_by_category:
            plan_by_category[cat] = []
        plan_by_category[cat].append(entry)

    unknown_plan_categories = sorted(set(plan_by_category) - set(plan_categories_order))
    if unknown_plan_categories:
        raise ValueError(
            "docs/compiler_ir.json contains sampling-plan categories missing from docs/macros.py: "
            + ", ".join(unknown_plan_categories)
        )

    env.variables["plan_actions"] = plan_actions
    env.variables["plan_categories"] = [c for c in plan_categories_order if plan_by_category.get(c)]
    env.variables["plan_by_category"] = plan_by_category

    # -- Optimization passes --
    # Hardcoded from pass_registry.h (single source of truth in C++).
    # When a new pass is added in C++, add it here too.
    passes = [
        {
            "name": "PeepholeFusionPass",
            "kind": "HIR",
            "default_enabled": True,
            "preserves_record_order": True,
            "preserves_instrument_prefix": True,
            "python_name": "PeepholeFusionPass",
            "summary": "Fuse same-axis T gates and remove terminal phases.",
            "detail": (
                "Scans the HIR to cancel or fuse T/T_dag gates acting on the "
                "same virtual Pauli axis using the symplectic inner product as "
                "a commutation check. T+T fuses to S, T+T_dag cancels to identity. "
                "Phase rotations within an absolute tolerance of 1e-12 half-turns "
                "of supported Clifford or T angles are canonicalized. "
                "It also removes a T gate or Pauli phase rotation when a later "
                "same-axis measurement consumes the phase; intervening Pauli "
                "noise is left in place."
            ),
        },
        {
            "name": "PhasePolynomialPass",
            "kind": "HIR",
            "default_enabled": True,
            "preserves_record_order": True,
            "preserves_instrument_prefix": False,
            "python_name": "PhasePolynomialPass",
            "summary": "Reduce T count using identities among commuting rotations.",
            "detail": (
                "Uses TOHPE from [Vandaele, *Lower T-count with faster algorithms*, "
                "Algorithm 2](https://arxiv.org/abs/2407.08695) for T-count reduction. "
                "Clifft tracks commuting T rotations as a Boolean phase polynomial "
                "and uses Pauli constraints from the all-zero input to separate a "
                "non-Clifford core from a Clifford correction. TOHPE synthesizes the "
                "core; Clifft supplies the state analysis, measurement/noise handling, "
                "and exact Clifford correction."
            ),
        },
        {
            "name": "RotationSimplificationPass",
            "kind": "HIR",
            "default_enabled": True,
            "preserves_record_order": True,
            "preserves_instrument_prefix": False,
            "python_name": "RotationSimplificationPass",
            "summary": "Simplify arbitrary-angle Pauli rotations using known stabilizers.",
            "detail": (
                "Tracks stabilizer constraints from the all-zero initial state. "
                "With detector postselection, the pass can also use constraints "
                "that hold only on surviving shots. These constraints let it "
                "combine equivalent commuting Pauli rotations with arbitrary "
                "angles and absorb the resulting Clifford operations."
            ),
        },
        {
            "name": "StatevectorSqueezePass",
            "kind": "HIR",
            "default_enabled": True,
            "preserves_record_order": False,
            "preserves_instrument_prefix": False,
            "python_name": "StatevectorSqueezePass",
            "summary": "Minimizes peak active width by reordering HIR operations.",
            "detail": (
                "Attempts to reduce `peak_active_width` by compacting qubit lifetimes. "
                "Sweep 1 (leftward) bubbles MEASURE ops as early as possible. "
                "Sweep 2 (rightward) bubbles T_GATE and PHASE_ROTATION ops as "
                "late as possible, bypassing other commuting expansions when "
                "that exposes a movable non-expanding operation. "
                "This prevents a blocked expansion from keeping a later movable "
                "expansion live across a measurement. Measurements reduce active "
                "width sooner, and non-Clifford expansions are deferred."
            ),
        },
        {
            "name": "ActiveWidthSchedulePass",
            "kind": "HIR",
            "default_enabled": True,
            "preserves_record_order": False,
            "preserves_instrument_prefix": False,
            "python_name": "ActiveWidthSchedulePass",
            "summary": "State-aware scheduling that reduces peak active width, then dense work.",
            "detail": (
                "Searches legal reorderings of the HIR for one that lowers peak active "
                "width first and an estimated dense-work cost second. "
                "The default search bounds speculative sweeps and classification probes "
                "and keeps narrow equal-width schedules in their original order. Supply an "
                "explicit pass to customize search options and inspect its statistics."
            ),
        },
        {
            "name": "RemoveNoisePass",
            "kind": "HIR",
            "default_enabled": False,
            "preserves_record_order": False,
            "preserves_instrument_prefix": False,
            "python_name": "RemoveNoisePass",
            "summary": "Strips all noise from the HIR.",
            "detail": (
                "Removes stochastic noise and readout noise while preserving "
                "`source_map` entries for the remaining operations. "
                "`compile()` rejects this pass because it changes the sampling "
                "distribution. Run it on the traced HIR and call `lower()` to prepare "
                "a noiseless program. `compute_reference_syndrome()` uses this pass "
                "for the reference shot."
            ),
        },
        {
            "name": "DropNonUnitaryPass",
            "kind": "HIR",
            "default_enabled": False,
            "preserves_record_order": False,
            "preserves_instrument_prefix": False,
            "python_name": "DropNonUnitaryPass",
            "summary": "Drops non-evolution operations from the HIR.",
            "detail": (
                "Removes every op except T gates and phase rotations and clears "
                "the matching metadata. Not included in the default pipeline and not "
                "semantics-preserving; use only when intentionally querying a "
                "unitary-only circuit skeleton. Not accepted by compile(): run it "
                "on the traced HIR and lower the result."
            ),
        },
    ]

    default_hir = [p for p in passes if p["default_enabled"]]

    env.variables["passes"] = passes
    env.variables["hir_passes"] = passes
    env.variables["default_hir_passes"] = default_hir
