"""
Master Environmental Engineering Synthesis Visualization.

Synthesizes the complete RadNet anomaly detection framework:
1. Physical Station & Dual-Stream Architecture.
2. Meteorological Forcing Mechanisms (Washout & Boundary Layer Inversion).
3. Multi-Tier Decision Paradigm & Operational Trade-Offs.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec

# Matplotlib styling for high-legibility engineering report
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def generate_engineering_synthesis_figure():
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.1, 1.1], hspace=0.38, wspace=0.24)

    # -------------------------------------------------------------------------
    # ROW 1: TASK 1 - Environmental Monitoring Strategy & Architecture
    # -------------------------------------------------------------------------
    ax_t1 = fig.add_subplot(gs[0, :])
    ax_t1.set_xlim(0, 100)
    ax_t1.set_ylim(0, 40)
    ax_t1.axis("off")

    ax_t1.set_title(
        "CONTINUOUS AIR MONITORING STRATEGY & DUAL-STREAM ACQUISITION ARCHITECTURE\n"
        "Continuous High-Volume Particulate Filter Tape & Dual-Stream Radiometric/Spectrometric Telemetry",
        fontweight="bold", fontsize=12, pad=12, loc="left"
    )

    # Box 1: Atmospheric Inflow
    b1 = patches.FancyBboxPatch((2, 4), 18, 32, boxstyle="round,pad=0.8", ec="#2b5c8f", fc="#eef4fa", lw=1.8)
    ax_t1.add_patch(b1)
    ax_t1.text(11, 33.5, "1. Atmospheric Sampling", ha="center", va="top", fontweight="bold", color="#1d3d60", fontsize=9.5)
    ax_t1.text(11, 28.0, "• High-Volume Air Inflow\n• Ambient Aerosol & Dust\n• Radon Progeny ($^{214}\\mathrm{Pb}, ^{214}\\mathrm{Bi}$)\n• Potential Anthropogenic Plumes\n  ($^{137}\\mathrm{Cs}, ^{131}\\mathrm{I}, ^{60}\\mathrm{Co}, ^{134}\\mathrm{Cs}$)",
               ha="center", va="top", fontsize=8.2, color="#222222")
    ax_t1.text(11, 5.5, "Continuous Air Intake\n$\\approx 1.0\\;\\mathrm{m^3/min}$", ha="center", va="bottom", style="italic", fontsize=7.8, color="#555555")

    # Arrow 1 -> 2
    ax_t1.annotate("", xy=(24, 20), xytext=(20.5, 20), arrowprops=dict(arrowstyle="->", lw=2.2, color="#2b5c8f"))

    # Box 2: Filter Tape Cycle
    b2 = patches.FancyBboxPatch((24.5, 4), 22, 32, boxstyle="round,pad=0.8", ec="#d97706", fc="#fffbeb", lw=1.8)
    ax_t1.add_patch(b2)
    ax_t1.text(35.5, 33.5, "2. Particulate Filter Tape", ha="center", va="top", fontweight="bold", color="#92400e", fontsize=9.5)
    ax_t1.text(35.5, 28.0, "• Accumulation Phase:\n  Linear/Sigmoidal retention of\n  airborne particulates\n• Automatic Tape Advance:\n  Step drop every $\\approx 2\\text{--}4$ days\n  ($\\Delta \\approx -800\\text{ to } -1800\\;\\mathrm{CPM}$)\n• Clears accumulated background",
               ha="center", va="top", fontsize=8.2, color="#222222")
    ax_t1.text(35.5, 5.5, "Physical Clearing Mechanism\n(Sawtooth Baseline Dynamics)", ha="center", va="bottom", style="italic", fontsize=7.8, color="#78350f")

    # Arrow 2 -> 3
    ax_t1.annotate("", xy=(50.5, 20), xytext=(47, 20), arrowprops=dict(arrowstyle="->", lw=2.2, color="#d97706"))

    # Box 3: Dual Sensor Streams
    b3 = patches.FancyBboxPatch((51, 4), 22, 32, boxstyle="round,pad=0.8", ec="#059669", fc="#ecfdf5", lw=1.8)
    ax_t1.add_patch(b3)
    ax_t1.text(62, 33.5, "3. Dual-Stream Detection", ha="center", va="top", fontweight="bold", color="#065f46", fontsize=9.5)
    ax_t1.text(62, 28.0, "Stream A: Gross Radiation Rate\n• Total Gross CPM & Dose (nSv/h)\n• Scintillator / Pressurized Ion Chamber\n\nStream B: NaI(Tl) Spectrometry\n• 8 Energy Windows: R02 to R09\n• Photopeak Channel Fingerprinting",
               ha="center", va="top", fontsize=8.0, color="#222222")
    ax_t1.text(62, 5.2, "Hourly Synchronized Stream\n(8,760 h/yr Continuous Telemetry)", ha="center", va="bottom", style="italic", fontsize=7.8, color="#047857")

    # Arrow 3 -> 4
    ax_t1.annotate("", xy=(77, 20), xytext=(73.5, 20), arrowprops=dict(arrowstyle="->", lw=2.2, color="#059669"))

    # Box 4: Multi-Station Telemetry Network
    b4 = patches.FancyBboxPatch((77.5, 4), 20.5, 32, boxstyle="round,pad=0.8", ec="#7c3aed", fc="#f5f3ff", lw=1.8)
    ax_t1.add_patch(b4)
    ax_t1.text(87.75, 33.5, "4. Environmental Data Fusion", ha="center", va="top", fontweight="bold", color="#5b21b6", fontsize=9.5)
    ax_t1.text(87.75, 28.0, "• Meteorological Stream:\n  Precipitation, $T, P_{\\mathrm{atm}}, RH$\n• Networked EPA Nodes:\n  Birmingham, Washington DC,\n  San Diego, Dallas, Tampa\n• Automated Quality Control &\n  Online Machine Learning Inference",
               ha="center", va="top", fontsize=8.0, color="#222222")
    ax_t1.text(87.75, 5.2, "Zero-Day Autonomous Alerting\n(Real-Time Plume Warning)", ha="center", va="bottom", style="italic", fontsize=7.8, color="#6d28d9")

    # -------------------------------------------------------------------------
    # ROW 2: TASK 2 - Relevant Meteorological & Environmental Parameters (Real Data)
    # -------------------------------------------------------------------------
    df_bhm = pd.concat([
        pd.read_csv("data/processed/labeled_al_birmingham_train.csv.gz"),
        pd.read_csv("data/processed/labeled_al_birmingham_test.csv.gz"),
    ], ignore_index=True)
    df_bhm["dt"] = pd.to_datetime(df_bhm["dt"])
    df_bhm = df_bhm.sort_values("dt").reset_index(drop=True)

    # Left: Real Convective Storm Scavenging & Radon Washout Episode (Birmingham, Jan 25, 2023)
    ax_t2_rain = fig.add_subplot(gs[1, 0])

    t0_utc = pd.to_datetime("2023-01-25 00:00:00")
    m_storm = (df_bhm["dt"] >= t0_utc - pd.Timedelta(hours=12)) & (df_bhm["dt"] <= t0_utc + pd.Timedelta(hours=24))
    sub_storm = df_bhm.loc[m_storm].copy().reset_index(drop=True)
    t_storm = (sub_storm["dt"] - t0_utc).dt.total_seconds().to_numpy() / 3600.0
    gross_cpm = sub_storm["gross_cpm"].to_numpy()
    rain_profile = sub_storm["precip_1h_mm"].fillna(0.0).to_numpy()

    peak_idx = int(np.nanargmax(gross_cpm))
    peak_t = float(t_storm[peak_idx])
    peak_cpm = float(gross_cpm[peak_idx])
    peak_rain = float(np.nanmax(rain_profile))

    ax_t2_rain.plot(t_storm, gross_cpm, color="#b91c1c", marker="o", markersize=3.5, lw=2.2, label="Observed Gross Count Rate (CPM)")
    ax_t2_rain.set_ylabel("Observed Gross Count Rate (CPM)", color="#b91c1c", fontweight="bold")
    ax_t2_rain.tick_params(axis="y", labelcolor="#b91c1c")
    ax_t2_rain.set_xlabel("Hours Relative to Storm Onset (2023-01-25 00:00 UTC, Birmingham, AL)")
    ax_t2_rain.set_xlim(-12, 24)
    ax_t2_rain.set_ylim(3100, 5400)
    ax_t2_rain.grid(True, alpha=0.35)

    # Secondary twin axis for precipitation
    ax_rain_bar = ax_t2_rain.twinx()
    ax_rain_bar.bar(t_storm, rain_profile, width=0.8, color="#0284c7", alpha=0.35, edgecolor="#0369a1", label="Observed Precipitation (mm/h)")
    ax_rain_bar.set_ylabel("Precipitation Rate (mm/h)", color="#0284c7", fontweight="bold")
    ax_rain_bar.tick_params(axis="y", labelcolor="#0284c7")
    ax_rain_bar.set_ylim(0, 20)

    ax_t2_rain.axvline(0, color="#0284c7", linestyle="--", lw=1.5)
    ax_t2_rain.text(-11.2, 5100, f"Observed Storm Onset ($t=0$)\nPeak Rain: {peak_rain:.1f} mm/h", color="#0284c7", fontsize=8.5, fontweight="bold")

    ax_t2_rain.annotate(
        f"Empirical Radon Washout Peak:\nGross CPM reaches {peak_cpm:,.0f} CPM\n($^{{214}}\\mathrm{{Pb}}, ^{{214}}\\mathrm{{Bi}}$ wet deposition)",
        xy=(peak_t, peak_cpm), xytext=(peak_t + 3.5, 4950),
        arrowprops=dict(facecolor="#b91c1c", edgecolor="#b91c1c", shrink=0.08, width=1.4, headwidth=5),
        fontsize=8.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#b91c1c", alpha=0.9)
    )

    ax_t2_rain.annotate(
        "Radioactive Decay After Rain Stops:\n$T_{1/2} = 26.8\\;\\mathrm{min}$ ($^{214}\\mathrm{Pb}$)\n$T_{1/2} = 19.9\\;\\mathrm{min}$ ($^{214}\\mathrm{Bi}$)\nReturns toward dry baseline in 4--8 h",
        xy=(9.0, float(gross_cpm[t_storm == 9.0][0])), xytext=(9.5, 3450),
        arrowprops=dict(facecolor="#374151", shrink=0.08, width=1.2, headwidth=5),
        fontsize=8.0, color="#1f2937",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f9fafb", edgecolor="#9ca3af", alpha=0.9)
    )

    ax_t2_rain.set_title(
        "PRECIPITATION-INDUCED RADON WASHOUT DYNAMICS (EMPIRICAL STORM PROFILE)\n"
        "Observed Wet Scavenging Washout Surge vs. Natural Progeny Decay (Birmingham, AL)",
        fontweight="bold", fontsize=10.5, pad=8
    )

    # Right: Real Empirical Diurnal Cycle of Dry-Weather Gross CPM & Ambient Temperature
    ax_t2_inv = fig.add_subplot(gs[1, 1])

    df_bhm["precip_24h_mm"] = df_bhm["precip_1h_mm"].fillna(0.0).rolling(24, min_periods=1).sum()
    valid_dry = (
        df_bhm["has_radnet_obs"]
        & df_bhm["rad_complete_channels"]
        & (df_bhm["precip_24h_mm"] == 0.0)
        & (df_bhm["precip_1h_mm"] == 0.0)
    )
    df_dry = df_bhm.loc[valid_dry].copy()
    # Convert UTC hour to Birmingham Local Standard Time (CST = UTC - 6)
    df_dry["local_hour"] = (df_dry["dt"].dt.hour - 6) % 24
    diurnal_grp = df_dry.groupby("local_hour", as_index=False).agg(
        mean_cpm=("gross_cpm", "mean"),
        mean_temp_c=("temp_c", "mean"),
    ).sort_values("local_hour")

    hours = diurnal_grp["local_hour"].to_numpy()
    diurnal_cpm = diurnal_grp["mean_cpm"].to_numpy()
    diurnal_temp = diurnal_grp["mean_temp_c"].to_numpy()

    diurnal_summary = pd.read_csv("data/processed/diurnal_cycle_summary.csv")
    bhm_amp_pct = float(diurnal_summary.loc[diurnal_summary["Station"].str.contains("Birmingham"), "Diurnal Amplitude (%)"].iloc[0])
    min_amp_pct = float(diurnal_summary["Diurnal Amplitude (%)"].min())
    max_amp_pct = float(diurnal_summary["Diurnal Amplitude (%)"].max())

    max_h_idx = int(np.argmax(diurnal_cpm))
    min_h_idx = int(np.argmin(diurnal_cpm))

    ax_t2_inv.plot(hours, diurnal_cpm, color="#d97706", marker="o", markersize=4, lw=2.4, label="Observed Dry-Weather Mean Gross CPM")
    ax_t2_inv.set_ylabel("Dry-Weather Mean Gross CPM (Birmingham)", color="#b45309", fontweight="bold")
    ax_t2_inv.tick_params(axis="y", labelcolor="#b45309")
    ax_t2_inv.set_xlabel("Local Standard Time (CST, UTC-6)")
    ax_t2_inv.set_xlim(0, 23)
    ax_t2_inv.set_xticks(np.arange(0, 24, 4))
    ax_t2_inv.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00"])
    ax_t2_inv.set_ylim(3550, 4150)
    ax_t2_inv.grid(True, alpha=0.35)

    ax_pbl = ax_t2_inv.twinx()
    ax_pbl.plot(hours, diurnal_temp, color="#4338ca", marker="s", markersize=3.5, lw=1.8, linestyle="--", label="Observed Mean Ambient Temp (°C)")
    ax_pbl.set_ylabel("Mean Ambient Temperature (°C, PBL Proxy)", color="#4338ca", fontweight="bold")
    ax_pbl.tick_params(axis="y", labelcolor="#4338ca")
    ax_pbl.set_ylim(10, 28)

    # Shaded nocturnal inversion zone
    ax_t2_inv.axvspan(0, 8, color="#fef3c7", alpha=0.35, label="Nocturnal Inversion Phase")
    ax_t2_inv.axvspan(20, 23, color="#fef3c7", alpha=0.35)

    ax_t2_inv.annotate(
        f"Observed Inversion Peak ({int(hours[max_h_idx]):02d}:00 CST, {diurnal_cpm[max_h_idx]:,.0f} CPM):\nNocturnal cooling traps ground-exhaled $^{{222}}\\mathrm{{Rn}}$;\nBirmingham amplitude = {bhm_amp_pct:.1f}% (network: {min_amp_pct:.1f}%--{max_amp_pct:.1f}%)",
        xy=(float(hours[max_h_idx]), float(diurnal_cpm[max_h_idx])), xytext=(8.2, 4010),
        arrowprops=dict(facecolor="#d97706", shrink=0.08, width=1.4, headwidth=5),
        fontsize=8.2, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbeb", edgecolor="#d97706", alpha=0.9)
    )

    ax_t2_inv.annotate(
        f"Solar Convective Trough ({int(hours[min_h_idx]):02d}:00 CST, {diurnal_cpm[min_h_idx]:,.0f} CPM):\nDaytime heating expands boundary layer;\nradon dilutes into troposphere",
        xy=(float(hours[min_h_idx]), float(diurnal_cpm[min_h_idx])), xytext=(8.5, 3600),
        arrowprops=dict(facecolor="#4338ca", shrink=0.08, width=1.2, headwidth=5),
        fontsize=8.0, color="#312e81",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef2ff", edgecolor="#6366f1", alpha=0.9)
    )

    ax_t2_inv.set_title(
        "DIURNAL PLANETARY BOUNDARY LAYER INVERSION DYNAMICS (EMPIRICAL CYCLE)\n"
        "Observed 24-Hour Dry-Weather Gross CPM vs. Ambient Temperature Oscillation",
        fontweight="bold", fontsize=10.5, pad=8
    )

    # -------------------------------------------------------------------------
    # ROW 3: TASK 3 - Environmental Data Processing & Interpretation
    # -------------------------------------------------------------------------
    # Left: The Processing Dilemma — False Alarm Suppression vs Sensitivity (20-Seed Benchmark)
    ax_t3_perf = fig.add_subplot(gs[2, 0])

    base_roc_df = pd.read_csv("data/processed/rigorous_baseline_continuous_roc.csv")
    agg_df = pd.read_csv("data/processed/rigorous_benchmark_summary.csv")

    r3_row = base_roc_df[(base_roc_df["baseline_type"] == "rolling_7d_local_z") & (np.isclose(base_roc_df["k_multiplier"], 3.0))].iloc[0]
    r5_row = base_roc_df[(base_roc_df["baseline_type"] == "rolling_7d_local_z") & (np.isclose(base_roc_df["k_multiplier"], 5.0))].iloc[0]
    t1_row = agg_df[(agg_df["tier_name"] == "Tier 1 (Gross)") & (agg_df["target_detection_pct"] == 95.0)].iloc[0]
    t2_row = agg_df[(agg_df["tier_name"] == "Tier 2 (Spectral)") & (agg_df["target_detection_pct"] == 95.0)].iloc[0]
    t3_row = agg_df[(agg_df["tier_name"] == "Tier 3 (Weather Fusion)") & (agg_df["target_detection_pct"] == 95.0)].iloc[0]
    t4_row = agg_df[(agg_df["tier_name"] == "Tier 4 (Physics-Motivated Nuclear)") & (agg_df["target_detection_pct"] == 95.0)].iloc[0]
    mlp_row = agg_df[(agg_df["tier_name"] == "Tier 3 MLP") & (agg_df["target_detection_pct"] == 95.0)].iloc[0]

    methods = [
        "Baseline\nRolling 7d 3σ",
        "Baseline\nRolling 7d 5σ",
        "Tier 1\nGross GBDT",
        "Tier 2\nSpectral GBDT",
        "Tier 3\nWeather Fusion",
        "Tier 4\nNuclear GBDT",
    ]
    x_m = np.arange(len(methods))
    w_bar = 0.34

    fa_rates = [
        float(r3_row["false_alarms_per_year"]),
        float(r5_row["false_alarms_per_year"]),
        float(t1_row["fa_per_year_mean"]),
        float(t2_row["fa_per_year_mean"]),
        float(t3_row["fa_per_year_mean"]),
        float(t4_row["fa_per_year_mean"]),
    ]
    det_rates = [
        float(r3_row["detection_rate_pct"]),
        float(r5_row["detection_rate_pct"]),
        float(t1_row["det_total_mean"]),
        float(t2_row["det_total_mean"]),
        float(t3_row["det_total_mean"]),
        float(t4_row["det_total_mean"]),
    ]

    b_fa = ax_t3_perf.bar(x_m - w_bar / 2, fa_rates, w_bar, label="False Alarms / Station-Yr (Clean Data)", color="#ef4444", alpha=0.85, edgecolor="black", lw=0.6)
    ax_t3_perf.set_ylabel("False Alarms per Station-Year", color="#b91c1c", fontweight="bold")
    ax_t3_perf.set_yscale("log")
    ax_t3_perf.set_ylim(1.0, 400)
    ax_t3_perf.tick_params(axis="y", labelcolor="#b91c1c")
    ax_t3_perf.grid(True, which="both", axis="y", alpha=0.3)

    # Twin axis for detection rate
    ax_t3_det = ax_t3_perf.twinx()
    b_det = ax_t3_det.bar(x_m + w_bar / 2, det_rates, w_bar, label="Plume Detection Probability (%)", color="#10b981", alpha=0.85, edgecolor="black", lw=0.6)
    ax_t3_det.set_ylabel("Realized Event Detection Rate (%)", color="#047857", fontweight="bold")
    ax_t3_det.tick_params(axis="y", labelcolor="#047857")
    ax_t3_det.set_ylim(0, 115)
    ax_t3_det.axhline(90, color="gray", linestyle=":", lw=1.2, alpha=0.7)

    # Annotate values on bars
    for idx, (fa, det) in enumerate(zip(fa_rates, det_rates)):
        ax_t3_perf.text(x_m[idx] - w_bar / 2, fa * 1.15, f"{fa:.2f}", ha="center", va="bottom", fontsize=8, color="#991b1b", fontweight="bold")
        ax_t3_det.text(x_m[idx] + w_bar / 2, det + 2.0, f"{det:.1f}%", ha="center", va="bottom", fontsize=8, color="#065f46", fontweight="bold")

    ax_t3_perf.set_xticks(x_m)
    ax_t3_perf.set_xticklabels(methods, fontsize=9)

    ax_t3_perf.set_title(
        "OPERATIONAL DETECTION BENCHMARK & FALSE ALARM SUPPRESSION\n"
        "Multi-Tier Decision Paradigm: Confound Suppression vs. Radiological Sensitivity",
        fontweight="bold", fontsize=10.5, pad=8
    )

    # Combined legend for Task 3A
    ax_t3_perf.legend([b_fa, b_det], ["False Alarms/yr (Lower is Better)", "Detection Rate % (Higher is Better)"],
                      loc="upper left", framealpha=0.9, fontsize=8.5)

    # Right: Physical Decision Interpretation Architecture
    ax_t3_matrix = fig.add_subplot(gs[2, 1])
    ax_t3_matrix.set_xlim(0, 100)
    ax_t3_matrix.set_ylim(0, 100)
    ax_t3_matrix.axis("off")

    ax_t3_matrix.set_title(
        "DECISION LOGIC & INTERPRETABILITY ARCHITECTURE\n"
        "How Weather & Nuclear Fusion Processing Resolves Operational Alarm Floods",
        fontweight="bold", fontsize=10.5, pad=8
    )

    r3_rain_pct = float(r3_row["rain_coincident_pct"])
    r5_rain_pct = float(r5_row["rain_coincident_pct"])
    t3_fa = float(t3_row["fa_per_year_mean"])
    t2_fa = float(t2_row["fa_per_year_mean"])
    t3_det = float(t3_row["det_total_mean"])
    t3_med_delay = float(t3_row["median_delay_mean"])
    t3_rain_pct = float(t3_row["rain_coincident_mean"])
    mlp_fa = float(mlp_row["fa_per_year_mean"])
    fa_red_vs_r3 = (float(r3_row["false_alarms_per_year"]) - t3_fa) / float(r3_row["false_alarms_per_year"]) * 100.0
    fa_red_vs_t2 = (t2_fa - t3_fa) / t2_fa * 100.0

    # Comparison Table / Cards
    card1 = patches.FancyBboxPatch((2, 52), 96, 42, boxstyle="round,pad=0.8", ec="#ef4444", fc="#fef2f2", lw=1.5)
    ax_t3_matrix.add_patch(card1)
    ax_t3_matrix.text(5, 87, "Naive Static Baselines (Rolling 3σ / 5σ) — FAILED IN PRACTICE", fontweight="bold", color="#991b1b", fontsize=9.5)
    ax_t3_matrix.text(5, 76,
        f"• Root Cause: Treat all count elevations as anomalous without physical context.\n"
        f"• Flaw 1: Rain scavenging creates gross surges -> {r3_rain_pct:.1f}% to {r5_rain_pct:.1f}% of alarms are rain washout.\n"
        f"• Flaw 2: Dialing threshold to 5σ to suppress alarms collapses detection to {float(r5_row['detection_rate_pct']):.1f}% (plumes missed).\n"
        f"• Outcome: Severe alarm fatigue ({float(r3_row['false_alarms_per_year']):.2f} FA/yr at 3σ), operator blindness during storms.",
        fontsize=8.5, color="#1f2937", va="top"
    )

    card2 = patches.FancyBboxPatch((2, 4), 96, 44, boxstyle="round,pad=0.8", ec="#10b981", fc="#ecfdf5", lw=1.5)
    ax_t3_matrix.add_patch(card2)
    ax_t3_matrix.text(5, 41, "Tier 4 Weather & Nuclear Physics Fusion — OPERATIONAL SOLUTION", fontweight="bold", color="#065f46", fontsize=9.5)
    t4_fa = float(t4_row["fa_per_year_mean"])
    t4_det = float(t4_row["det_total_mean"])
    t4_med_delay = float(t4_row["median_delay_mean"])
    fa_red_vs_r3_t4 = (float(r3_row["false_alarms_per_year"]) - t4_fa) / float(r3_row["false_alarms_per_year"]) * 100.0
    ax_t3_matrix.text(5, 30,
        f"• Joint Fusion: Integrates NaI(Tl) spectra + weather memory + Bateman ODE residuals.\n"
        f"• Discrimination: Separates natural radon washout from fission products via decay kinetics.\n"
        f"• False Alarm Suppression: Cuts false alarms to {t4_fa:.2f} FA/yr ({fa_red_vs_r3_t4:.1f}% reduction vs. 3σ baseline).\n"
        f"• Plume Sensitivity: Preserves {t4_det:.1f}% detection ({t4_med_delay:.1f} h median delay); outclasses classical models.",
        fontsize=8.5, color="#1f2937", va="top"
    )

    out_file = FIGURES_DIR / "environmental_engineering_synthesis.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    generate_engineering_synthesis_figure()
