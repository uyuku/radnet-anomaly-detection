"""
Shared Matplotlib Figure Style and Naming Module for MUH401 Interim and Final Reports.

Enforces:
- Full width: 16 cm (6.30 inches) or Half width: 8 cm (3.15 inches)
- Minimum 9 pt text at printed size across all axes, ticks, legends, and annotations
- Colorblind-safe Okabe-Ito / Tol palette where one color maps consistently to one method
- Distinct line styles and markers that remain distinguishable in grayscale
- Panel labels (a), (b), (c)... outside or in clean upper-left corners
- Zero internal figure titles (captions sit below figures in the document)
- Constrained layout enabled by default with fixed subplot gaps
- Export helper producing both 300 dpi PNG and vector PDF
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# Dimensions in centimeters converted to inches
CM_TO_INCH = 1.0 / 2.54
FULL_WIDTH_IN = 16.0 * CM_TO_INCH   # 6.299 in (16.0 cm)
HALF_WIDTH_IN = 8.0 * CM_TO_INCH    # 3.150 in (8.0 cm)

# Canonical Station Names (identical across text, tables, and figures)
STATION_NAMES = {
    "al_birmingham": "Birmingham, AL",
    "dc_washington": "Washington, DC",
    "ca_san_diego": "San Diego, CA",
    "tx_dallas": "Dallas, TX",
    "fl_tampa": "Tampa, FL",
    "az_phoenix": "Phoenix, AZ",
    "ne_omaha": "Omaha, NE",
    "hi_honolulu": "Honolulu, HI",
    "ak_anchorage": "Anchorage, AK",
    "la_baton_rouge": "Baton Rouge, LA",
    "vt_burlington": "Burlington, VT",
    "ks_kansas_city": "Kansas City, KS",
    "ma_boston": "Boston, MA",
    "nv_las_vegas": "Las Vegas, NV",
    "pr_san_juan": "San Juan, PR",
}

# Canonical Method Names (identical across text, tables, and figures)
METHOD_NAMES = {
    "RGZ": "Rolling 7-Day Gross Z-Score (RGZ)",
    "SDZ": "Static Dry Gross Z-Score (SDZ)",
    "RMZ": "Rain-Masked Dry Gross Z-Score (RMZ)",
    "LWR": "Linear Weather Regression (LWR)",
    "SWR": "Spline Weather Regression (SWR)",
    "GRP": "Global Radon Projection (GRP)",
    "LRP": "Local Radon Projection (LRP)",
    "SRP": "Spectral Radon Projection (SRP)",
    "PCS": "Principal Component Subspace (PCS)",
    "NMS": "Non-Negative Matrix Subspace (NMS)",
    "UIF": "Unsupervised Isolation Forest (UIF)",
    "USVM": "Unsupervised One-Class SVM (USVM)",
    "SLR": "Supervised Logistic Regression (SLR)",
    "SDT": "Supervised Shallow Decision Tree (SDT)",
    "OSA": "Operational Screening Approximation (OSA)",
    "G-GBDT": "Gross Count Gradient Boosting (G-GBDT)",
    "GW-GBDT": "Gross and Weather Gradient Boosting (GW-GBDT)",
    "S-GBDT": "Spectral Gradient Boosting (S-GBDT)",
    "WS-GBDT": "Weather-Spectral Gradient Boosting (WS-GBDT)",
    "WS-MLP": "Weather-Spectral Neural Network (WS-MLP)",
    "NP-GBDT": "Nuclear-Physics Gradient Boosting (NP-GBDT)",
    "NW-ABL": "Nuclear-Without-Weather Ablation (NW-ABL)",
    "WSS-ABL": "Weather-Spectral Plus Stripping Ablation (WSS-ABL)",
    "WSB-ABL": "Weather-Spectral Plus Washout Kinetics Ablation (WSB-ABL)",
}

# Colorblind-safe Okabe-Ito / Tol palette: one color + linestyle + marker per method
METHOD_STYLES = {
    "NP-GBDT": {
        "color": "#0072B2",      # Okabe-Ito Blue
        "linestyle": "-",
        "marker": "o",
        "linewidth": 2.2,
        "markersize": 5.5,
        "hatch": "",
        "zorder": 6,
    },
    "WS-GBDT": {
        "color": "#009E73",      # Okabe-Ito Bluish Green
        "linestyle": "--",
        "marker": "s",
        "linewidth": 2.0,
        "markersize": 5.0,
        "hatch": "//",
        "zorder": 5,
    },
    "SRP": {
        "color": "#D55E00",      # Okabe-Ito Vermilion
        "linestyle": "-.",
        "marker": "^",
        "linewidth": 2.0,
        "markersize": 5.5,
        "hatch": "\\\\",
        "zorder": 5,
    },
    "S-GBDT": {
        "color": "#CC79A7",      # Okabe-Ito Reddish Purple
        "linestyle": ":",
        "marker": "D",
        "linewidth": 1.9,
        "markersize": 4.8,
        "hatch": "xx",
        "zorder": 4,
    },
    "GW-GBDT": {
        "color": "#E69F00",      # Okabe-Ito Orange
        "linestyle": (0, (5, 2)),
        "marker": "v",
        "linewidth": 1.8,
        "markersize": 5.0,
        "hatch": "..",
        "zorder": 3,
    },
    "G-GBDT": {
        "color": "#56B4E9",      # Okabe-Ito Sky Blue
        "linestyle": (0, (3, 2, 1, 2)),
        "marker": "P",
        "linewidth": 1.8,
        "markersize": 5.0,
        "hatch": "--",
        "zorder": 3,
    },
    "RGZ": {
        "color": "#555555",      # Dark Gray
        "linestyle": "--",
        "marker": "X",
        "linewidth": 1.7,
        "markersize": 5.0,
        "hatch": "++",
        "zorder": 2,
    },
    "SDZ": {
        "color": "#888888",      # Medium Gray
        "linestyle": ":",
        "marker": "*",
        "linewidth": 1.7,
        "markersize": 5.5,
        "hatch": "||",
        "zorder": 2,
    },
    "RMZ": {
        "color": "#332288",      # Tol Indigo
        "linestyle": "-.",
        "marker": "<",
        "linewidth": 1.7,
        "markersize": 4.8,
        "hatch": "//",
        "zorder": 2,
    },
    "SWR": {
        "color": "#AA4499",      # Tol Purple
        "linestyle": ":",
        "marker": ">",
        "linewidth": 1.7,
        "markersize": 4.8,
        "hatch": "\\\\",
        "zorder": 2,
    },
    "USVM": {
        "color": "#117733",      # Tol Forest Green
        "linestyle": "--",
        "marker": "h",
        "linewidth": 1.7,
        "markersize": 5.0,
        "hatch": "xx",
        "zorder": 3,
    },
    "WS-MLP": {
        "color": "#882255",      # Tol Wine
        "linestyle": "-.",
        "marker": "d",
        "linewidth": 1.7,
        "markersize": 4.8,
        "hatch": "..",
        "zorder": 3,
    },
}

# Energy windows of the eight RadNet channels (keV), as in src/detector_response.py
CHANNEL_WINDOWS_KEV = {
    "R02": (101, 200),
    "R03": (201, 400),
    "R04": (401, 600),
    "R05": (601, 800),
    "R06": (801, 1000),
    "R07": (1001, 1400),
    "R08": (1401, 1800),
    "R09": (1801, 2200),
}
CHANNEL_LABELS = [f"{name}\n{lo}–{hi}" for name, (lo, hi) in CHANNEL_WINDOWS_KEV.items()]

# Physical / environmental channel colors
ENV_COLORS = {
    "gross": "#1B365D",          # Deep Navy
    "dose": "#B22222",           # Firebrick Red
    "rain": "#0072B2",           # Cerulean Blue
    "pressure": "#666666",       # Slate Gray
    "r02": "#56B4E9",            # Sky Blue
    "r03": "#009E73",            # Green (Pb-214 / I-131)
    "r05": "#E69F00",            # Orange (Bi-214 / Cs-137)
    "r07": "#CC79A7",            # Purple (Bi-214 / Co-60)
    "r08": "#332288",            # Indigo (Bi-214 high-E)
}

# General Okabe-Ito colorblind-safe palette dictionary for multi-panel plots
PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "indigo": "#332288",
    "yellow": "#F0E442",
    "grey": "#7F7F7F",
    "black": "#111111",
}


def apply_shared_style() -> None:
    """Applies unified matplotlib rcParams for both interim and final reports."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "legend.title_fontsize": 9.0,
        "figure.titlesize": 10.0,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.4,
        "grid.linestyle": ":",
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.02, y: float = 1.05) -> None:
    """Adds a bold panel label such as (a) or (b) above the top-left of an axes."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def add_header(ax: plt.Axes, label: str, ncol: int = 3, handles: list | None = None, **legend_kw) -> None:
    """Puts the panel label and, to its right, the legend in a row above the axes."""
    ax.set_title(label, loc="left", fontsize=10.0, fontweight="bold", pad=6)
    if handles is None:
        handles = ax.get_legend_handles_labels()[0]
    if handles:
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.05, 1.0),
            ncol=ncol,
            frameon=False,
            borderaxespad=0.2,
            columnspacing=1.2,
            handletextpad=0.5,
            **legend_kw,
        )


def save_figure(fig: plt.Figure, out_base: Path | str) -> tuple[Path, Path]:
    """Saves figure as both 300 dpi PNG and vector PDF without internal figure title."""
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    png_path = base.with_suffix(".png")
    pdf_path = base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path
