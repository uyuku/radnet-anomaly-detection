"""
Generates the shared overview flowchart (Figure 1 in the Interim Report).

Uses Times New Roman font and a. through i. stage labels per user formatting instructions.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report_work"))

from shared_style import FULL_WIDTH_IN, CM_TO_INCH, apply_shared_style

STAGE_STYLES = {
    "data": {
        "label": "Data Ingestion & Quality Control",
        "facecolor": "#E6F2FF",
        "edgecolor": "#0072B2",
    },
    "physics": {
        "label": "Physical Feature & Plume Modeling",
        "facecolor": "#E8F8F2",
        "edgecolor": "#009E73",
    },
    "model": {
        "label": "Model Training & Calibration",
        "facecolor": "#FFF4E6",
        "edgecolor": "#D55E00",
    },
    "eval": {
        "label": "Out-of-Sample Evaluation & Audits",
        "facecolor": "#F8EBF4",
        "edgecolor": "#CC79A7",
    },
}

BOXES = [
    {
        "id": "B1",
        "title": "a. Data Sources",
        "body": "Hourly 8-channel gamma counts,\nambient dose rate, and surface\nweather at 11 US stations",
        "stage": "data",
        "x0": 0.20,
        "y0": 8.20,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B2",
        "title": "b. Quality Control & Alignment",
        "body": "Continuous hourly UTC grid,\nchannel completeness checks,\nand missing weather propagation",
        "stage": "data",
        "x0": 5.35,
        "y0": 8.20,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B3",
        "title": "c. Chronological Partitioning",
        "body": "Fit period: 2017 to 2020  |  Validation period: 2021 to 2022\nHeld-out test period: 2023 to 2025  |  Real-event period: March 2011",
        "stage": "data",
        "x0": 0.50,
        "y0": 6.32,
        "w": 9.00,
        "h": 1.38,
    },
    {
        "id": "B4",
        "title": "d. Causal Feature Construction",
        "body": "Rolling Z-scores, spectral shares,\nradon basis projection, washout\nkinetics, and dose coupling",
        "stage": "physics",
        "x0": 0.20,
        "y0": 4.16,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B5",
        "title": "e. Synthetic Plume Injection",
        "body": "450 multi-nuclide plumes added\nto background with analytic and\nMonte Carlo detector responses",
        "stage": "physics",
        "x0": 5.35,
        "y0": 4.16,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B6",
        "title": "f. Baseline & Model Training",
        "body": "Statistical, subspace, and\nunsupervised baselines plus\ngradient-boosted decision trees",
        "stage": "model",
        "x0": 0.20,
        "y0": 2.08,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B7",
        "title": "g. Threshold Calibration",
        "body": "Validation threshold selection\nvia detection targets, false-alarm\nbudgets, and score calibration",
        "stage": "model",
        "x0": 5.35,
        "y0": 2.08,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B8",
        "title": "h. Held-Out Test Evaluation",
        "body": "Real-background false alarms,\nsynthetic plume detection rates,\ndelays, and bootstrap intervals",
        "stage": "eval",
        "x0": 0.20,
        "y0": 0.04,
        "w": 4.45,
        "h": 1.62,
    },
    {
        "id": "B9",
        "title": "i. Extended Audits & Transfer",
        "body": "Cross-station transfer, hardware\ndrift remediation, 2011 real-event\ntest, and alarm categorization",
        "stage": "eval",
        "x0": 5.35,
        "y0": 0.04,
        "w": 4.45,
        "h": 1.62,
    },
]


def write_graphviz_dot(dot_path: Path) -> None:
    lines = [
        "digraph RadNetFlowchart {",
        "  rankdir=TB;",
        '  graph [fontname="Times-Roman", fontsize=10, pad="0.2", nodesep="0.35", ranksep="0.45"];',
        '  node [shape=box, style="rounded,filled", fontname="Times-Roman", fontsize=9.5, margin="0.15,0.10"];',
        '  edge [fontname="Times-Roman", fontsize=9, color="#333333", penwidth=1.4];',
        "",
    ]
    for b in BOXES:
        st = STAGE_STYLES[b["stage"]]
        lbl = f"{b['title']}\\n{b['body']}".replace("\n", "\\n")
        lines.append(
            f'  {b["id"]} [label="{lbl}", fillcolor="{st["facecolor"]}", color="{st["edgecolor"]}", penwidth=1.6];'
        )
    lines.append("")
    edges = [
        ("B1", "B2"),
        ("B2", "B3"),
        ("B3", "B4"),
        ("B3", "B5"),
        ("B4", "B6"),
        ("B5", "B6"),
        ("B6", "B7"),
        ("B7", "B8"),
        ("B8", "B9"),
    ]
    for u, v in edges:
        lines.append(f"  {u} -> {v};")
    lines.append("}")
    dot_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_flowchart() -> None:
    apply_shared_style()

    fig_w = FULL_WIDTH_IN
    fig_h = 14.0 * CM_TO_INCH
    fig = plt.figure(figsize=(fig_w, fig_h), layout="none")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.88])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    for b in BOXES:
        x0, y0, w, h = b["x0"], b["y0"], b["w"], b["h"]
        st = STAGE_STYLES[b["stage"]]

        patch = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=st["facecolor"],
            edgecolor=st["edgecolor"],
            linewidth=1.5,
            zorder=2,
        )
        ax.add_patch(patch)

        ax.text(
            x0 + w / 2.0,
            y0 + h - 0.18,
            b["title"],
            ha="center",
            va="top",
            fontsize=9.6,
            fontweight="bold",
            color="#111111",
            zorder=3,
        )
        ax.text(
            x0 + w / 2.0,
            y0 + (h - 0.36) / 2.0,
            b["body"],
            ha="center",
            va="center",
            fontsize=9.2,
            color="#222222",
            linespacing=1.22,
            zorder=3,
        )

    arrow_kw = dict(
        arrowstyle="-|>,head_length=5.5,head_width=3.8",
        color="#333333",
        linewidth=1.4,
        zorder=4,
    )

    ax.add_patch(FancyArrowPatch((4.72, 9.01), (5.28, 9.01), **arrow_kw))
    ax.add_patch(FancyArrowPatch((7.57, 8.13), (7.57, 7.75), **arrow_kw))
    ax.add_patch(FancyArrowPatch((2.43, 6.25), (2.43, 5.84), **arrow_kw))
    ax.add_patch(FancyArrowPatch((7.57, 6.25), (7.57, 5.84), **arrow_kw))
    ax.add_patch(FancyArrowPatch((4.72, 4.97), (5.28, 4.97), **arrow_kw))
    ax.add_patch(FancyArrowPatch((2.43, 4.10), (2.43, 3.76), **arrow_kw))
    ax.add_patch(FancyArrowPatch((7.57, 4.10), (7.57, 3.76), **arrow_kw))
    ax.add_patch(FancyArrowPatch((4.72, 2.89), (5.28, 2.89), **arrow_kw))
    ax.add_patch(FancyArrowPatch((2.43, 2.02), (2.43, 1.72), **arrow_kw))
    ax.add_patch(FancyArrowPatch((7.57, 2.02), (7.57, 1.72), **arrow_kw))
    ax.add_patch(FancyArrowPatch((4.72, 0.85), (5.28, 0.85), **arrow_kw))

    legend_handles = [
        Patch(facecolor=st["facecolor"], edgecolor=st["edgecolor"], linewidth=1.4, label=st["label"])
        for st in STAGE_STYLES.values()
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        fontsize=9.1,
        columnspacing=1.5,
        handlelength=1.6,
        handletextpad=0.6,
    )

    shared_dot = ROOT / "report_work" / "flowchart.dot"
    shared_png = ROOT / "report_work" / "flowchart.png"
    shared_pdf = ROOT / "report_work" / "flowchart.pdf"

    write_graphviz_dot(shared_dot)
    fig.savefig(shared_png, dpi=300)
    fig.savefig(shared_pdf)
    plt.close(fig)

    for sub in ("interim", "final"):
        fig_dir = ROOT / "report_work" / sub / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shared_dot, fig_dir / "fig1_flowchart.dot")
        shutil.copyfile(shared_png, fig_dir / "fig1_flowchart.png")
        shutil.copyfile(shared_pdf, fig_dir / "fig1_flowchart.pdf")
        shutil.copyfile(Path(__file__), fig_dir / "generate_fig1_flowchart.py")


if __name__ == "__main__":
    render_flowchart()
    print("Flowchart re-generated with Times New Roman and a.-i. labels.")
