"""Regenerate the schematic figures for the theory documentation.

Run with Matplotlib:
    uv run --with matplotlib python tools/plot_theory_overview.py

Generates light and dark SVG pairs in docs/assets/theory/:
  - symbolic-factorization-{light,dark}.svg
  - coordinate-partition-{light,dark}.svg
  - compiler-pipeline-{light,dark}.svg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


@dataclass(frozen=True)
class Palette:
    name: str
    fg: str
    muted: str
    wire: str
    blue_stroke: str
    blue_fill: str
    blue_text: str
    green_stroke: str
    green_fill: str
    amber_stroke: str
    amber_fill: str
    purple_stroke: str
    purple_fill: str
    dormant_stroke: str
    dormant_fill: str
    preview_bg: str


PALETTES = [
    Palette(
        name="light",
        fg="#243044",
        muted="#596579",
        wire="#475569",
        blue_stroke="#3c64b4",
        blue_fill="#e8effc",
        blue_text="#1e3a7a",
        green_stroke="#2b7a69",
        green_fill="#e6f5f1",
        amber_stroke="#b46924",
        amber_fill="#fdf2e6",
        purple_stroke="#6d529e",
        purple_fill="#f1ecf9",
        dormant_stroke="#94a3b8",
        dormant_fill="#f1f5f9",
        preview_bg="#ffffff",
    ),
    Palette(
        name="dark",
        fg="#e2e8f0",
        muted="#a9b5c8",
        wire="#94a3b8",
        blue_stroke="#7ba3f0",
        blue_fill="#1e2f4f",
        blue_text="#d6e4ff",
        green_stroke="#5cc4ae",
        green_fill="#163530",
        amber_stroke="#e59a54",
        amber_fill="#382819",
        purple_stroke="#b097e0",
        purple_fill="#2b233d",
        dormant_stroke="#64748b",
        dormant_fill="#1e293b",
        preview_bg="#1e2129",
    ),
]


def _rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.4,
    linestyle: str | tuple[int, tuple[float, ...]] = "solid",
    pad: float = 0.04,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size=0.07",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _save_clean_svg(fig: plt.Figure, target: Path, preview_dir: Path | None, bg: str) -> None:
    fig.savefig(target, transparent=True, metadata={"Date": None})
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            preview_dir / f"{target.stem}.png",
            dpi=200,
            facecolor=bg,
            edgecolor="none",
        )


def draw_symbolic_factorization(pal: Palette, output_dir: Path, preview_dir: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 3.05))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0.0, 10.8)
    ax.set_ylim(0.0, 3.05)
    ax.set_aspect("equal")
    ax.axis("off")

    y0, y1 = 1.72, 0.86

    # Panel headings
    ax.text(
        0.42,
        2.74,
        "Noisy circuit",
        fontsize=11.5,
        fontweight="bold",
        color=pal.fg,
        ha="left",
        va="center",
    )
    ax.text(
        0.42,
        2.44,
        "Cliffords, Pauli noise, rotation, measurement, and feedback",
        fontsize=8.8,
        color=pal.muted,
        ha="left",
        va="center",
    )
    ax.text(
        5.58,
        2.74,
        "Factorized trajectory representation",
        fontsize=11.5,
        fontweight="bold",
        color=pal.fg,
        ha="left",
        va="center",
    )
    ax.text(
        5.58,
        2.44,
        "Pulled-back Paulis carry Boolean signs; trailing frames cancel in probabilities",
        fontsize=8.8,
        color=pal.muted,
        ha="left",
        va="center",
    )

    # Left circuit wires and input kets
    ax.text(0.40, y0, r"$|0\rangle$", fontsize=10.5, color=pal.fg, ha="right", va="center")
    ax.text(0.40, y1, r"$|0\rangle$", fontsize=10.5, color=pal.fg, ha="right", va="center")
    ax.plot([0.48, 4.32], [y0, y0], color=pal.wire, lw=1.4, zorder=1)
    ax.plot([0.48, 4.32], [y1, y1], color=pal.wire, lw=1.4, zorder=1)

    # H on q0
    _rounded_box(
        ax, 0.64, y0 - 0.22, 0.48, 0.44, facecolor=pal.green_fill, edgecolor=pal.green_stroke
    )
    ax.text(0.88, y0, r"$H$", fontsize=10.2, color=pal.fg, ha="center", va="center", zorder=4)

    # CNOT q0 -> q1
    cx_x = 1.38
    ax.plot([cx_x, cx_x], [y1, y0], color=pal.green_stroke, lw=1.6, zorder=2)
    ax.add_patch(Circle((cx_x, y0), 0.055, facecolor=pal.green_stroke, edgecolor="none", zorder=4))
    ax.add_patch(
        Circle(
            (cx_x, y1),
            0.135,
            facecolor=pal.green_fill,
            edgecolor=pal.green_stroke,
            lw=1.5,
            zorder=3,
        )
    )
    ax.plot([cx_x - 0.135, cx_x + 0.135], [y1, y1], color=pal.green_stroke, lw=1.4, zorder=4)
    ax.plot([cx_x, cx_x], [y1 - 0.135, y1 + 0.135], color=pal.green_stroke, lw=1.4, zorder=4)

    # Pauli noise channels on q0, q1
    for y in (y0, y1):
        _rounded_box(
            ax,
            1.76,
            y - 0.22,
            0.48,
            0.44,
            facecolor=pal.amber_fill,
            edgecolor=pal.amber_stroke,
            linestyle=(0, (3, 2)),
        )
        ax.text(
            2.00,
            y,
            r"$\mathcal{E}$",
            fontsize=10.2,
            color=pal.fg,
            ha="center",
            va="center",
            zorder=4,
        )

    # Non-Clifford R_Z(theta) on q1
    _rounded_box(
        ax, 2.46, y1 - 0.22, 0.80, 0.44, facecolor=pal.blue_fill, edgecolor=pal.blue_stroke
    )
    ax.text(
        2.86, y1, r"$R_Z(\theta)$", fontsize=9.8, color=pal.fg, ha="center", va="center", zorder=4
    )

    # Measurement M_X on q0 with vertical classical control down to feedback Z^m on q1
    fb_x = 3.76
    _rounded_box(
        ax,
        fb_x - 0.31,
        y0 - 0.22,
        0.62,
        0.44,
        facecolor=pal.purple_fill,
        edgecolor=pal.purple_stroke,
    )
    ax.text(fb_x, y0, r"$M_X$", fontsize=9.8, color=pal.fg, ha="center", va="center", zorder=4)
    for dx in (-0.028, 0.028):
        ax.plot(
            [fb_x + dx, fb_x + dx],
            [y1 + 0.20, y0 - 0.20],
            color=pal.muted,
            lw=1.1,
            zorder=2,
        )
    ax.text(
        fb_x + 0.12, (y0 + y1) / 2, r"$m$", fontsize=9.2, color=pal.muted, ha="left", va="center"
    )
    _rounded_box(
        ax, fb_x - 0.29, y1 - 0.22, 0.58, 0.44, facecolor=pal.amber_fill, edgecolor=pal.amber_stroke
    )
    ax.text(fb_x, y1, r"$Z^m$", fontsize=9.8, color=pal.fg, ha="center", va="center", zorder=4)

    # Center arrow
    arrow = FancyArrowPatch(
        (4.54, 1.29),
        (5.28, 1.29),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color=pal.muted,
        lw=1.7,
    )
    ax.add_patch(arrow)
    ax.text(
        4.91,
        1.58,
        "pull back",
        fontsize=9.2,
        color=pal.fg,
        ha="center",
        va="center",
    )

    # Right factorized circuit
    ax.text(5.78, y0, r"$|0\rangle$", fontsize=10.5, color=pal.fg, ha="right", va="center")
    ax.text(5.78, y1, r"$|0\rangle$", fontsize=10.5, color=pal.fg, ha="right", va="center")
    ax.plot([5.86, 10.64], [y0, y0], color=pal.wire, lw=1.4, zorder=1)
    ax.plot([5.86, 10.64], [y1, y1], color=pal.wire, lw=1.4, zorder=1)

    box_y = y1 - 0.26
    box_h = (y0 + 0.26) - box_y

    # Pulled-back rotation
    _rounded_box(ax, 6.00, box_y, 1.56, box_h, facecolor=pal.blue_fill, edgecolor=pal.blue_stroke)
    ax.text(
        6.78,
        1.29,
        r"$R_{X_0 Z_1}\!\left((-1)^{\ell_1(s)}\theta\right)$",
        fontsize=9.6,
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )

    # Pulled-back measurement projector
    _rounded_box(
        ax, 7.68, box_y, 1.46, box_h, facecolor=pal.purple_fill, edgecolor=pal.purple_stroke
    )
    ax.text(
        8.41,
        1.29,
        r"$\Pi_{Z_0 X_1,\, m \oplus \ell_2(s)}$",
        fontsize=9.8,
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )

    # Residual Pauli frame P(s)
    _rounded_box(
        ax,
        9.28,
        box_y,
        0.62,
        box_h,
        facecolor=pal.amber_fill,
        edgecolor=pal.amber_stroke,
        linestyle=(0, (3, 2)),
    )
    ax.text(9.59, 1.29, r"$P(s)$", fontsize=9.8, color=pal.fg, ha="center", va="center", zorder=4)

    # Residual Clifford map C
    _rounded_box(
        ax,
        9.98,
        box_y,
        0.54,
        box_h,
        facecolor=pal.green_fill,
        edgecolor=pal.green_stroke,
        linestyle=(0, (3, 2)),
    )
    ax.text(10.25, 1.29, r"$C$", fontsize=10.0, color=pal.fg, ha="center", va="center", zorder=4)

    # Bottom bracket annotations
    brace_y = 0.42
    ax.plot([6.04, 9.10], [brace_y, brace_y], color=pal.blue_stroke, lw=1.2)
    ax.plot([6.04, 6.04], [brace_y, brace_y + 0.07], color=pal.blue_stroke, lw=1.2)
    ax.plot([9.10, 9.10], [brace_y, brace_y + 0.07], color=pal.blue_stroke, lw=1.2)
    ax.text(
        7.57,
        0.19,
        "Simulated in stabilizer coordinates",
        fontsize=8.8,
        color=pal.blue_stroke,
        ha="center",
        va="center",
    )

    ax.plot([9.31, 10.49], [brace_y, brace_y], color=pal.muted, lw=1.2)
    ax.plot([9.31, 9.31], [brace_y, brace_y + 0.07], color=pal.muted, lw=1.2)
    ax.plot([10.49, 10.49], [brace_y, brace_y + 0.07], color=pal.muted, lw=1.2)
    ax.text(
        9.90,
        0.19,
        "Residual frames",
        fontsize=8.8,
        color=pal.muted,
        ha="center",
        va="center",
    )

    target = output_dir / f"symbolic-factorization-{pal.name}.svg"
    _save_clean_svg(fig, target, preview_dir, pal.preview_bg)
    plt.close(fig)


def draw_coordinate_partition(pal: Palette, output_dir: Path, preview_dir: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 3.25))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0.0, 10.8)
    ax.set_ylim(0.0, 3.25)
    ax.set_aspect("equal")
    ax.axis("off")

    bar_left = 2.55
    bar_right = 10.55

    # Top span ruler for all n stabilizer coordinates
    ruler_y = 2.90
    ax.annotate(
        "",
        xy=(bar_left, ruler_y),
        xytext=(bar_right, ruler_y),
        arrowprops=dict(arrowstyle="<->", color=pal.muted, lw=1.2),
    )
    ax.text(
        (bar_left + bar_right) / 2,
        3.09,
        (
            r"$n$ stabilizer coordinates "
            r"(mapped to physical qubits by static $C_j$ and symbolic Pauli frame $P_j(s)$)"
        ),
        fontsize=9.2,
        color=pal.muted,
        ha="center",
        va="center",
    )

    # --- Row 1: Static compiled plan ---
    r1_y = 1.88
    r1_h = 0.72
    ax.text(
        0.20,
        r1_y + 0.48,
        "Static compiled plan",
        fontsize=10.8,
        fontweight="bold",
        color=pal.fg,
        ha="left",
        va="center",
    )
    ax.text(
        0.20,
        r1_y + 0.19,
        "Shots differ only by Paulis ($r = 0$)",
        fontsize=8.8,
        color=pal.muted,
        ha="left",
        va="center",
    )

    # Active k_j
    k_right = 4.80
    _rounded_box(
        ax,
        bar_left,
        r1_y,
        k_right - bar_left,
        r1_h,
        facecolor=pal.blue_fill,
        edgecolor=pal.blue_stroke,
    )
    ax.text(
        (bar_left + k_right) / 2,
        r1_y + 0.46,
        r"Active $A_j$",
        fontsize=9.8,
        fontweight="bold",
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        (bar_left + k_right) / 2,
        r1_y + 0.20,
        r"$k_j$ coords $\cdot$ $2^{k_j}$ amplitudes",
        fontsize=8.6,
        color=pal.blue_text,
        ha="center",
        va="center",
        zorder=4,
    )

    # Dormant n - k_j
    d_left = k_right + 0.10
    _rounded_box(
        ax,
        d_left,
        r1_y,
        bar_right - d_left,
        r1_h,
        facecolor=pal.dormant_fill,
        edgecolor=pal.dormant_stroke,
    )
    ax.text(
        (d_left + bar_right) / 2,
        r1_y + 0.46,
        r"Dormant $D_j$",
        fontsize=9.8,
        fontweight="bold",
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        (d_left + bar_right) / 2,
        r1_y + 0.20,
        r"$n - k_j$ coords in $|0\rangle$ $\cdot$ fixed at compile time",
        fontsize=8.6,
        color=pal.muted,
        ha="center",
        va="center",
        zorder=4,
    )

    # --- Row 2: Bounded runtime Clifford frame ---
    r2_y = 0.34
    r2_h = 0.74
    ax.text(
        0.20,
        r2_y + 0.67,
        "Runtime Clifford frame",
        fontsize=10.8,
        fontweight="bold",
        color=pal.fg,
        ha="left",
        va="center",
    )
    ax.text(
        0.20,
        r2_y + 0.36,
        "Shots differ by Cliffords",
        fontsize=8.8,
        color=pal.muted,
        ha="left",
        va="center",
    )
    ax.text(
        0.20,
        r2_y + 0.12,
        r"($0 \leq k_j(s) \leq r_j \leq n$)",
        fontsize=8.8,
        color=pal.muted,
        ha="left",
        va="center",
    )

    # Outer frame container covering r_j coordinates
    frame_right = 7.35
    _rounded_box(
        ax,
        bar_left - 0.06,
        r2_y - 0.08,
        (frame_right - bar_left) + 0.12,
        r2_h + 0.48,
        facecolor="none",
        edgecolor=pal.green_stroke,
        lw=1.5,
        linestyle=(0, (4, 2.5)),
        zorder=2,
    )
    ax.text(
        (bar_left + frame_right) / 2,
        r2_y + r2_h + 0.19,
        r"Per-shot Clifford frame $R_j(s)$ over $r_j$ coordinates ($2r_j$-row tableau)",
        fontsize=8.9,
        fontweight="bold",
        color=pal.green_stroke,
        ha="center",
        va="center",
        zorder=4,
    )

    # Active k_j(s) inside frame
    kf_right = 4.65
    _rounded_box(
        ax,
        bar_left,
        r2_y,
        kf_right - bar_left,
        r2_h,
        facecolor=pal.blue_fill,
        edgecolor=pal.blue_stroke,
    )
    ax.text(
        (bar_left + kf_right) / 2,
        r2_y + 0.46,
        r"Active $A_j(s)$",
        fontsize=9.5,
        fontweight="bold",
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        (bar_left + kf_right) / 2,
        r2_y + 0.19,
        r"$k_j(s)$ coords $\cdot$ $2^{k_j(s)}$ amplitudes",
        fontsize=8.5,
        color=pal.blue_text,
        ha="center",
        va="center",
        zorder=4,
    )

    # Frame dormant r_j - k_j(s)
    df_left = kf_right + 0.08
    _rounded_box(
        ax,
        df_left,
        r2_y,
        frame_right - df_left,
        r2_h,
        facecolor=pal.green_fill,
        edgecolor=pal.green_stroke,
    )
    ax.text(
        (df_left + frame_right) / 2,
        r2_y + 0.46,
        r"Frame dormant $D_j^{\mathrm{frame}}(s)$",
        fontsize=9.5,
        fontweight="bold",
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        (df_left + frame_right) / 2,
        r2_y + 0.19,
        r"$r_j - k_j(s)$ coords in $|0\rangle$ (tableau)",
        fontsize=8.5,
        color=pal.muted,
        ha="center",
        va="center",
        zorder=4,
    )

    # Static dormant n - r_j outside frame
    ds_left = frame_right + 0.14
    _rounded_box(
        ax,
        ds_left,
        r2_y,
        bar_right - ds_left,
        r2_h,
        facecolor=pal.dormant_fill,
        edgecolor=pal.dormant_stroke,
    )
    ax.text(
        (ds_left + bar_right) / 2,
        r2_y + 0.46,
        r"Static dormant $D_j^{\mathrm{static}}$",
        fontsize=9.5,
        fontweight="bold",
        color=pal.fg,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        (ds_left + bar_right) / 2,
        r2_y + 0.19,
        r"$n - r_j$ coords in $|0\rangle$ $\cdot$ fixed",
        fontsize=8.5,
        color=pal.muted,
        ha="center",
        va="center",
        zorder=4,
    )

    target = output_dir / f"coordinate-partition-{pal.name}.svg"
    _save_clean_svg(fig, target, preview_dir, pal.preview_bg)
    plt.close(fig)


def draw_compiler_pipeline(pal: Palette, output_dir: Path, preview_dir: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 2.25))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0.0, 10.8)
    ax.set_ylim(0.0, 2.25)
    ax.set_aspect("equal")
    ax.axis("off")

    box_y = 0.48
    box_h = 0.84
    mid_y = box_y + box_h / 2

    stages = [
        (0.12, 1.20, "Circuit", "Stim or QASM", pal.dormant_fill, pal.dormant_stroke, ""),
        (1.62, 1.62, "Heisenberg IR", "Trace & passes", pal.green_fill, pal.green_stroke, ""),
        (
            3.54,
            1.78,
            "SamplingPlan",
            "Coords & sign parities",
            pal.blue_fill,
            pal.blue_stroke,
            "target-independent",
        ),
        (
            5.62,
            1.78,
            "ExecutablePlan",
            "Kernels & tables",
            pal.blue_fill,
            pal.blue_stroke,
            "immutable (Program)",
        ),
        (
            7.92,
            1.48,
            "Executor",
            "Preallocated state",
            pal.purple_fill,
            pal.purple_stroke,
            "reused across shots",
        ),
        (9.68, 1.00, "Results", "Samples", pal.dormant_fill, pal.dormant_stroke, ""),
    ]

    for x, w, title, subtitle, fill, stroke, note in stages:
        _rounded_box(ax, x, box_y, w, box_h, facecolor=fill, edgecolor=stroke)
        ax.text(
            x + w / 2,
            box_y + 0.54,
            title,
            fontsize=9.6,
            fontweight="bold",
            color=pal.fg,
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            box_y + 0.25,
            subtitle,
            fontsize=8.3,
            color=pal.muted,
            ha="center",
            va="center",
            zorder=4,
        )
        if note:
            ax.text(
                x + w / 2,
                0.21,
                note,
                fontsize=8.2,
                color=pal.muted,
                ha="center",
                va="center",
            )

    # Arrows between stages
    arrow_pairs = [
        (0.12 + 1.20, 1.62),
        (1.62 + 1.62, 3.54),
        (3.54 + 1.78, 5.62),
        (5.62 + 1.78, 7.92),
        (7.92 + 1.48, 9.68),
    ]
    for x0, x1 in arrow_pairs:
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.03, mid_y),
                (x1 - 0.03, mid_y),
                arrowstyle="-|>,head_length=5,head_width=3.2",
                color=pal.muted,
                lw=1.4,
            )
        )

    # Dashed compile / runtime boundary
    bx = 7.66
    ax.plot([bx, bx], [0.16, 1.98], color=pal.muted, lw=1.2, linestyle=(0, (3.5, 2.5)), zorder=1)

    # Top phase brackets
    br_y = 1.56
    ax.plot([0.16, 7.36], [br_y, br_y], color=pal.blue_stroke, lw=1.3)
    ax.plot([0.16, 0.16], [br_y - 0.07, br_y], color=pal.blue_stroke, lw=1.3)
    ax.plot([7.36, 7.36], [br_y - 0.07, br_y], color=pal.blue_stroke, lw=1.3)
    ax.text(
        (0.16 + 7.36) / 2,
        1.84,
        "Compile once per circuit",
        fontsize=9.6,
        fontweight="bold",
        color=pal.blue_stroke,
        ha="center",
        va="center",
    )

    ax.plot([7.96, 10.64], [br_y, br_y], color=pal.purple_stroke, lw=1.3)
    ax.plot([7.96, 7.96], [br_y - 0.07, br_y], color=pal.purple_stroke, lw=1.3)
    ax.plot([10.64, 10.64], [br_y - 0.07, br_y], color=pal.purple_stroke, lw=1.3)
    ax.text(
        (7.96 + 10.64) / 2,
        1.84,
        "Repeated shot execution",
        fontsize=9.6,
        fontweight="bold",
        color=pal.purple_stroke,
        ha="center",
        va="center",
    )

    target = output_dir / f"compiler-pipeline-{pal.name}.svg"
    _save_clean_svg(fig, target, preview_dir, pal.preview_bg)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory for rasterized PNG previews.",
    )
    args = parser.parse_args()

    output_dir = Path(__file__).resolve().parents[1] / "docs" / "assets" / "theory"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "svg.hashsalt": "clifft-theory-overview",
        }
    )

    for pal in PALETTES:
        draw_symbolic_factorization(pal, output_dir, args.preview_dir)
        draw_coordinate_partition(pal, output_dir, args.preview_dir)
        draw_compiler_pipeline(pal, output_dir, args.preview_dir)
        print(f"Generated {pal.name} theory figures in {output_dir}")


if __name__ == "__main__":
    main()
