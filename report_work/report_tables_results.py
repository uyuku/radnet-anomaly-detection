"""Tables of Section 4 of the final report."""

from __future__ import annotations

from typing import Any

import pandas as pd

from report_sections_method import BA140, CO60, CS137, I131, LA140, NB95, RU103, ZR95, Block, table_block
from report_values import ReportValues, row, table

PM = r" $\pm$ "
TIERS = {
    "Tier 1 (Gross)": "Tier 1, gross (12 features)",
    "Tier 1b (Gross+Weather)": "Tier 1b, gross and weather (29)",
    "Tier 2 (Spectral)": "Tier 2, spectrum (30)",
    "Tier 3 (Weather Fusion)": "Tier 3, spectrum and weather (48)",
    "Tier 4 (Physics-Motivated Nuclear)": "Tier 4, physical features added (59)",
}
CLIMATES = {
    "Humid_Subtropical_SE": "Humid subtropical",
    "Temperate_MidAtlantic": "Mid-Atlantic",
    "Coastal_Mediterranean": "Mediterranean coast",
    "Convective_Plains": "Southern plains",
    "Subtropical_Gulf_Coastal": "Gulf coast",
    "Arid_Interior": "Hot desert",
    "Cold_Continental": "Cold continental",
    "Tropical_Maritime": "Tropical island",
    "High_Latitude_Subarctic": "Subarctic",
}
TIER3, TIER4 = "Tier 3 (Weather Fusion)", "Tier 4 (Physics-Motivated Nuclear)"
B4C = "B4c: Radon Projection + Peak Channel Z (Non-ML)"
PLAIN, NORM = "ZeroShot_Uncalibrated", "ZeroShot_Local168h_Normalized"
# Draft values of Table 13 (detection, false alarms) for B4c, Tier 3 normalised, Tier 4 as trained, Tier 4 normalised.
# The draft combined the other six stations into different groups.
CLIMATES_DRAFT = {
    "Temperate_MidAtlantic": [("75.00", "0.00"), ("92.50", "0.00"), ("95.00", "0.00"), ("92.50", "0.00")],
    "Coastal_Mediterranean": [("60.00", "1.40"), ("75.00", "0.00"), ("57.50", "0.00"), ("80.00", "1.05")],
    "Convective_Plains": [("62.50", "0.00"), ("87.50", "0.00"), ("77.50", "0.00"), ("95.00", "0.00")],
    "Arid_Interior": [("57.50", "0.00"), ("75.00", "0.00"), ("67.50", "0.00"), ("82.50", "0.00")],
    "Cold_Continental": [("61.25", "0.00"), ("92.50", "0.00"), ("83.75", "0.57"), ("93.75", "0.00")],
}


def det_fa(V: ReportValues, name: str, det: float, fa: float, source: str, old: tuple[str, str] = ("", ""), spec: str = ".1f") -> str:
    """'detection / false alarms' cell."""
    return (
        f"{V(f'{name}: detection (%)', det, spec, source, old[0])} / "
        f"{V(f'{name}: false alarms per year', fa, '.2f' if fa < 10 else '.1f', source, old[1])}"
    )


def table_storms(V: ReportValues) -> Block:
    """Table 8: decay after rain."""
    source = "rain_event_decay_station_summary.csv"
    draft = {
        "ca_san_diego": ("28", "2.540", "0.39", "92.9", "0.20", "0.157", "0.117"),
        "al_birmingham": ("273", "1.150", "0.87", "93.0", "0.25", "0.500", "0.427"),
        "tx_dallas": ("198", "0.738", "1.36", "83.8", "0.25", "0.517", "0.435"),
        "dc_washington": ("307", "0.605", "1.65", "87.6", "0.45", "0.554", "0.533"),
        "fl_tampa": ("204", "1.028", "0.97", "80.9", "0.20", "0.334", "0.280"),
        "ak_anchorage": ("321", "0.525", "1.90", "75.7", "0.30", "0.282", "0.262"),
        "az_phoenix": ("25", "1.355", "0.74", "88.0", "0.50", "0.212", "0.210"),
        "hi_honolulu": ("128", "0.770", "1.30", "75.8", "0.45", "0.347", "0.330"),
        "la_baton_rouge": ("219", "1.125", "0.89", "85.4", "0.25", "0.433", "0.364"),
        "ne_omaha": ("250", "0.650", "1.54", "88.4", "0.40", "0.636", "0.599"),
        "vt_burlington": ("491", "0.745", "1.34", "92.7", "0.50", "0.621", "0.608"),
    }
    rows = []
    for _, r in table(source).iterrows():
        old, name = draft[r["station_id"]], r["station_name"]
        rows.append([
            name,
            V(f"{name}: storms used", r["n_qualifying_rain_events_2017_2020"], "d", source, old[0]),
            V(f"{name}: median decay rate (1/h)", r["median_lambda_obs_nls_0_3h"], ".2f", source, old[1]),
            f"{V(f'{name}: decay rate, lower quartile (1/h)', r['iqr25_lambda_obs_nls_0_3h'], '.2f', source)}–"
            f"{V(f'{name}: decay rate, upper quartile (1/h)', r['iqr75_lambda_obs_nls_0_3h'], '.2f', source)}",
            V(f"{name}: storms with decreasing excess (%)", r["pct_events_positive_clearance"], ".1f", source, old[3]),
            V(f"{name}: fitted scavenging exponent", r["fitted_scavenging_beta"], ".2f", source, old[4]),
            f"{V(f'{name}: correlation with fitted exponent', r['bateman_corr_at_fitted_beta'], '.2f', source, old[5])} / "
            f"{V(f'{name}: correlation with exponent 0.65', r['bateman_corr_at_assumed_0p65'], '.2f', source, old[6])}",
        ])
    return table_block(
        r"Decay of the excess count rate in the three hours after rain, 2017–2020, and exponent $\beta$ of the rain rate. The fit limits "
        r"$\lambda_{\text{obs}}$ to 3.0 h$^{-1}$ and $\beta$ to 0.20–1.20. The last column gives the correlation between the Bateman model and the measured "
        r"excess for the fitted $\beta$ and for $\beta = 0.65$.",
        ["Station", "Storms", r"Median $\lambda_{\text{obs}}$ (h$^{-1}$)", "Quartiles (h$^{-1}$)", "Decreasing excess (%)", r"Fitted $\beta$", "Correlation"],
        rows,
        [0.20, 0.10, 0.14, 0.15, 0.14, 0.11, 0.16],
        center=1,
    )


def table_tiers(V: ReportValues) -> Block:
    """Table 9: tree models on the first and the final catalog, and on withheld nuclides."""
    source, hold, roc = "benchmark_realism_comparison.csv", "benchmark_holdout_templates.csv", "rigorous_baseline_continuous_roc.csv"
    draft = {
        "Tier 1 (Gross)": ("90.08", "1.33", "104.77", "14.42", "87.95", "2.38", "206.47", "52.91"),
        "Tier 1b (Gross+Weather)": ("79.28", "0.84", "9.70", "1.69", "83.42", "1.60", "55.43", "6.91"),
        "Tier 2 (Spectral)": ("93.53", "1.09", "35.68", "41.01", "82.92", "3.60", "0.33", "0.37"),
        "Tier 3 (Weather Fusion)": ("90.20", "1.72", "3.44", "0.73", "85.83", "2.48", "1.23", "1.08"),
        "Tier 4 (Physics-Motivated Nuclear)": ("94.10", "1.12", "2.78", "1.55", "93.60", "1.03", "7.19", "1.17"),
    }
    draft_hold = {
        "Tier 2 (Spectral)": ("0.50", "96.00", "1.67"),
        "Tier 3 (Weather Fusion)": ("2.00", "98.67", "0.83"),
        "Tier 4 (Physics-Motivated Nuclear)": ("48.17", "98.83", "0.00"),
    }
    rows = []
    for kind, label, olds in [
        ("rolling_7d_local_z", r"Rolling 7-day $3\sigma$ rule", ("52.50", "82.62")),
        ("global_dry_sigma", r"Fixed dry-weather $3\sigma$ rule", ("57.00", "52.86")),
    ]:
        r = row(roc, baseline_type=kind, k_multiplier=3.0)
        key = "rolling 7-day 3 sigma" if kind.startswith("rolling") else "dry-weather 3 sigma"
        rows.append([
            label, "–", "–",
            V(f"detection, {key} (%)", r["detection_rate_pct"], ".1f", roc, olds[0]),
            V(f"false alarms, {key} (per station-year)", r["false_alarms_per_year"], ".1f", roc, olds[1]),
            "–", "–", "–",
        ])
    for tier, label in TIERS.items():
        r, old = row(source, tier_name=tier), draft[tier]
        short = label.split(",")[0]

        def pm(what: str, mean: float, sd: float, o1: str, o2: str) -> str:
            spec = ".1f"
            return V(f"{short}, {what}", mean, spec, source, o1) + PM + V(f"{short}, {what}, SD over seeds", sd, spec, source, o2)

        cells = [
            label,
            pm("first catalog, detection (%)", r["old_det_pct_mean"], r["old_det_pct_std"], old[0], old[1]),
            pm("first catalog, false alarms per year", r["old_fa_per_yr_mean"], r["old_fa_per_yr_std"], old[2], old[3]),
            pm("final catalog, detection (%)", r["new_det_pct_mean"], r["new_det_pct_std"], old[4], old[5]),
            pm("final catalog, false alarms per year", r["new_fa_per_yr_mean"], r["new_fa_per_yr_std"], old[6], old[7]),
        ]
        if tier in draft_hold:
            for condition, nuclide, o in zip(
                ("Unseen_fission_pure_ru103", "Unseen_fission_zr95_nb95", "Holdout_fission_pure_i131"), ("Ru-103", "Zr-95/Nb-95", "I-131"), draft_hold[tier]
            ):
                h = row(hold, condition_name=condition, tier_name=tier)
                cells.append(V(f"{short}, detection of withheld {nuclide} (%)", h["realized_detection_pct"], ".1f", hold, o))
        else:
            cells += ["–", "–", "–"]
        rows.append(cells)
    return table_block(
        r"Tree models at the 95% validation target (mean and standard deviation over 20 seeds) and simple rules with fixed limits on the test years. The first "
        "catalog is the version with artefacts (Section 3.6), the final catalog is used everywhere else. The last three columns give the detection of "
        "nuclides that were not in the training data (3 seeds).",
        [
            "Detector", "First catalog, detection (%)", "First catalog, FA/yr", "Detection (%)", "FA/yr",
            f"{RU103} (%)", f"{ZR95}/{NB95} (%)", f"{I131} (%)",
        ],
        rows,
        [0.21, 0.13, 0.15, 0.13, 0.15, 0.07, 0.10, 0.06],
        center=1,
    )


BASELINES = [
    ("B1a_Rolling168h_Z", "B1a, rolling 168 h score", "No", ("84.0", "227.07"), ("86.5", "254.61"), ("5.0", "11.18")),
    ("B2a_RainMasked_Holdoff6h", "B2a, dry score, silent for 6 h after rain", "No", ("79.5", "118.14"), ("79.5", "118.14"), ("19.5", "5.01")),
    ("B3b_WeatherRegression_SplineGAM", "B3b, weather regression", "No", ("65.5", "72.26"), ("76.5", "101.45"), ("19.0", "8.55")),
    ("B4b_RadonProjection_Local168h", "B4b, radon projection", "No", ("77.0", "47.35"), ("82.0", "59.36"), ("31.0", "14.88")),
    ("B4c_RadonProjection_Combined", "B4c, radon projection with channel scores", "No", ("70.0", "0.74"), ("80.0", "2.30"), ("89.0", "6.49")),
    ("B5b_NMF_Background_Reconstruction", "B5b, matrix factorisation of the background", "No", ("79.5", "129.89"), ("80.0", "276.80"), ("57.0", "110.74")),
    ("B6c_OneClassSVM_Tier4_BgOnly", "B6c, one-class support vector machine", "No", ("86.0", "103.01"), ("78.5", "41.43"), ("72.0", "9.29")),
    ("B7a_LogisticRegression_Tier3", "B7a, logistic regression", "Yes", ("61.5", "24.42"), ("70.5", "23.59"), ("71.5", "24.17")),
    ("ML_Tier4_PhysicsNuclear", "Tier 4 (seed 42)", "Yes", ("", ""), ("98.0", "10.77"), ("98.0", "10.77")),
]


def table_baselines(V: ReportValues) -> Block:
    """Table 10: baselines and Tier 4 at three operating points."""
    det, fa = "baseline_matched_detection_table.csv", "baseline_matched_fa_table.csv"
    rows = []
    for key, label, plumes, o90, o95, o10 in BASELINES:
        r90 = row(det, detector_id=key, val_target_detection_pct=90.0)
        r95 = row(det, detector_id=key, val_target_detection_pct=95.0)
        r10 = row(fa, detector_id=key, val_fa_budget_per_yr=10.0)
        name = label.split(",")[0]
        rows.append([
            label, plumes,
            det_fa(V, f"{name}, 90% target", r90["test_realized_detection_pct"], r90["test_fa_per_station_year"], det, o90),
            det_fa(V, f"{name}, 95% target", r95["test_realized_detection_pct"], r95["test_fa_per_station_year"], det, o95),
            det_fa(V, f"{name}, 10 FA/yr budget", r10["test_realized_detection_pct"], r10["test_fa_per_station_year"], fa, o10),
        ])
    return table_block(
        "Detection (%) and false alarms per station-year on the test years for thresholds chosen on 2021–2022: at 90% and 95% detection of the "
        "validation plumes, and at 10 false alarms per station-year. The second column tells whether synthetic plumes were used for fitting. B2a "
        "cannot reach 95% on validation data; its highest detection is used.",
        ["Detector", "Plumes in fit", "90% target", "95% target", "10 FA/yr budget"],
        rows,
        [0.36, 0.12, 0.17, 0.17, 0.18],
        center=1,
    )


STAGE2 = [
    ("Stage2_Decay_Only", "Post-rain decay", ("42.5", "84.35"), ("27.0", "7.23"), "16.0", "11.5", "54.0"),
    ("Stage2_Decay_Persistence", "Post-rain decay and dry excess", ("83.5", "121.43"), ("32.0", "5.26"), "12.0", "16.0", "46.0"),
    ("Stage2_Window_Ratio_1h", "Window ratio, 1 h", ("85.5", "7.65"), ("86.5", "8.06"), "81.5", "5.0", "87.0"),
    ("Stage2_Window_Ratio_6h", "Window ratio, 6 h mean", ("86.0", "3.95"), ("86.0", "4.69"), "79.5", "7.5", "86.0"),
    ("Stage2_CUSUM", "Cumulative sum", ("83.0", "2.22"), ("89.5", "4.11"), "68.5", "10.0", "97.0"),
    ("Stage1_Stage2_Combined", "Stages 1 and 2 combined", ("87.0", "3.21"), ("91.0", "4.77"), "82.5", "8.0", "95.0"),
    ("Stage1_B4c_RadonProjection", "Stage 1 alone (B4c)", ("80.0", "2.30"), ("89.0", "6.49"), "81.5", "7.0", "91.0"),
    ("ML_Tier4_PhysicsNuclear", "Tier 4 (seed 42)", ("98.0", "10.77"), ("98.0", "10.77"), "95.5", "4.0", "98.0"),
]


def table_stage2(V: ReportValues) -> Block:
    """Table 11: physical rules."""
    source, scen = "stage2_test_evaluation.csv", "stage2_scenario_breakdown.csv"
    rows = []
    for key, label, o95, o10, o12, odelay, os2 in STAGE2:
        a = row(source, detector_id=key, operating_point_type="matched_detection_pct", operating_target=95.0)
        b = row(source, detector_id=key, operating_point_type="matched_fa_budget", operating_target=10.0)
        s2 = row(scen, detector_id=key, operating_point_type="matched_fa_budget", operating_target=10.0, scenario_group="S2_Rain_Coincident")
        name = {"Stage 1 alone (B4c)": "B4c", "Tier 4 (seed 42)": "Tier 4 (seed 42)"}.get(label, label)
        rows.append([
            label,
            det_fa(V, f"{name}, 95% target", a["test_detection_pct"], a["test_fa_per_station_year"], source, o95),
            det_fa(V, f"{name}, 10 FA/yr budget", b["test_detection_pct"], b["test_fa_per_station_year"], source, o10),
            V(f"{name}, 10 FA/yr budget: detection within 12 h (%)", b["test_detection_le_12h_pct"], ".1f", source, o12),
            V(f"{name}, 10 FA/yr budget: median delay (h)", b["test_median_delay_hours"], ".1f", source, odelay),
            V(f"{name}, 10 FA/yr budget: detection in S2 (%)", s2["test_detection_pct"], ".1f", scen, os2),
        ])
    return table_block(
        "Physical rules on the test years: detection (%) and false alarms per station-year for thresholds from 2021–2022. The last three columns "
        "refer to the budget of 10 false alarms per station-year; S2 are plumes during rain.",
        ["Rule", "95% target", "10 FA/yr budget", "Within 12 h (%)", "Median delay (h)", "S2 detection (%)"],
        rows,
        [0.28, 0.17, 0.17, 0.12, 0.13, 0.13],
        center=1,
    )


def signed_interval(V: ReportValues, name: str, low: float, high: float, source: str, old: tuple[str, ...] = ("", "")) -> str:
    """'[low, high]' with signs."""
    return f"[{V(f'{name}, lower limit', low, '+.1f', source, old[0])}, {V(f'{name}, upper limit', high, '+.1f', source, old[1])}]"


def table_uncertainty(V: ReportValues) -> Block:
    """Table 12: paired comparisons with bootstrap intervals."""
    source = "uncertainty_paired_comparisons.csv"
    draft = {
        "Tier 4 minus B4c, 95% target": ("+24.00", "+17.50", "+30.50", "+6.41", "+2.69", "+11.65"),
        "Tier 4 minus Tier 3, 95% target": ("+11.50", "+7.00", "+16.50", "+6.74", "+3.12", "+11.88"),
    }
    rows = []
    for _, r in table(source)[lambda d: d["operating_point_type"] != "fa_budget_per_yr"].iterrows():
        a, b = r["detector_a"], r["detector_b"]
        short = {"ML_Tier4_PhysicsNuclear": "Tier 4", "ML_Tier3_WeatherFusion": "Tier 3", "ML_Tier2_Spectral": "Tier 2", "B4c_RadonProjection_Combined": "B4c"}
        pair = f"{short.get(a, a)} minus {short.get(b, b)}"
        point = f"{r['operating_target']:.0f}% target" if r["operating_point_type"] == "matched_detection_pct" else f"{r['operating_target']:.0f} FA/yr budget"
        name = f"{pair}, {point}"
        old = draft.get(name, ("",) * 6)
        rows.append([
            pair, point,
            V(f"{name}: difference in detection (points)", r["delta_det_pct_point"], "+.1f", source, old[0]),
            signed_interval(V, f"{name}: difference in detection", r["delta_det_ci_low_pct"], r["delta_det_ci_high_pct"], source, old[1:3]),
            V(f"{name}: difference in false alarms", r["delta_fa_per_yr_point"], "+.1f", source, old[3]),
            signed_interval(V, f"{name}: difference in false alarms", r["delta_fa_ci_low_per_yr"], r["delta_fa_ci_high_per_yr"], source, old[4:]),
        ])
    return table_block(
        "Paired differences between detectors on the test years with 95% intervals from 10,000 bootstrap samples of plumes and station-months. "
        "Thresholds are fixed; the first row is the comparison named in the analysis plan.",
        ["Comparison", "Operating point", "Detection (points)", "95% interval", "FA/yr", "95% interval"],
        rows,
        [0.21, 0.17, 0.14, 0.17, 0.11, 0.20],
        center=2,
    )


def table_transfer(V: ReportValues) -> Block:
    """Table 13: leave one climate out."""
    loco, loso = "extended_loco_climate_summary.csv", "extended_loso_11station_summary.csv"
    b4c = table(loso)[lambda d: d["detector_name"] == B4C]
    rows = []
    for group, label in CLIMATES.items():
        r = table(loco)[lambda d: d["held_out_climate_group"] == group]
        stations = b4c[b4c["climate_group"] == group]
        years = stations["exposure_station_years"].sum()
        old = CLIMATES_DRAFT.get(group, [("", "")] * 4)
        cells = [
            label,
            ", ".join(s.split(",")[0] for s in stations["station_name"]),
            det_fa(V, f"{label}, B4c", 100 * stations["n_detected"].sum() / stations["n_plumes"].sum(), stations["false_alarm_episodes"].sum() / years, loso, old[0]),
        ]
        columns = [(TIER3, NORM, "Tier 3, 168 h normalised"), (TIER4, PLAIN, "Tier 4, as trained"), (TIER4, NORM, "Tier 4, 168 h normalised")]
        for (tier, mode, name), before in zip(columns, old[1:]):
            x = r[(r["tier_name"] == tier) & (r["transfer_mode"] == mode)].iloc[0]
            cells.append(det_fa(V, f"{label}, {name}", x["detection_pct"], x["fa_per_yr"], loco, before))
        rows.append(cells)
    return table_block(
        "Transfer to climates that were left out of training: detection (%) and false alarms per station-year on 2023–2025. Thresholds are set for 90% "
        "detection on the validation data of the training stations.",
        ["Climate left out", "Stations", "B4c", "Tier 3, 168 h normalised", "Tier 4, as trained", "Tier 4, 168 h normalised"],
        rows,
        [0.17, 0.21, 0.14, 0.16, 0.16, 0.16],
        center=2,
    )


HYBRID = [
    ("Stage1_Stage2_Combined", "Stages 1 and 2 (physical rules)"),
    ("Standard_Tier4", "Tier 4"),
    ("Local168h_Transit_Tier4", "Tier 4, passage labels, 168 h normalised"),
    ("Hybrid_H1_Local168h", "Hybrid H1 (either of the two above)"),
    ("Hybrid_H2", "Hybrid H2 (combined probability)"),
]
HYBRID_DRAFT = {
    ("Stage1_Stage2_Combined", 10.0): ("91.0", "82.5", "8.0", "4.77"),
    ("Local168h_Transit_Tier4", 10.0): ("94.0", "88.5", "4.0", "1.73"),
    ("Hybrid_H1_Local168h", 10.0): ("97.5", "93.5", "4.0", "6.49"),
    ("Hybrid_H1_Local168h", 5.0): ("97.0", "92.5", "4.0", "5.10"),
    ("Hybrid_H2", 10.0): ("91.0", "84.0", "6.0", "1.64"),
}


def table_hybrid(V: ReportValues) -> Block:
    """Table 15: hybrid detectors on the test years."""
    source = "hybrid_cascade_evaluation.csv"
    rows = []
    for key, label in HYBRID:
        for budget in (5.0, 10.0):
            r = row(source, detector_id=key, operating_target=budget, scenario_group="ALL_POOLED")
            old = HYBRID_DRAFT.get((key, budget), ("",) * 4)
            name = f"{label.split(' (')[0]}, {budget:.0f} FA/yr budget"
            rows.append([
                label if budget == 5.0 else "", f"{budget:.0f}",
                V(f"{name}: detection (%)", r["detection_pct"], ".1f", source, old[0]),
                V(f"{name}: detection within 12 h (%)", r["detection_le_12h_pct"], ".1f", source, old[1]),
                V(f"{name}: median delay (h)", r["median_delay_hours"], ".1f", source, old[2]),
                V(f"{name}: false alarms per year", r["fa_per_station_year"], ".2f", source, old[3]),
                V(f"{name}: share of false-alarm hours with rain (%)", r["rain_coincident_fa_pct"], ".1f", source),
            ])
    return table_block(
        "Hybrid detectors on the test years for validation budgets of 5 and 10 false alarms per station-year.",
        ["Detector", "Budget", "Detection (%)", "Within 12 h (%)", "Median delay (h)", "FA/yr", "Hours with rain (%)"],
        rows,
        [0.34, 0.09, 0.12, 0.12, 0.12, 0.09, 0.12],
        center=1,
    )


WITHHELD = [
    ("Holdout_withheld_I131", I131, "I-131"),
    ("Unseen_Ru103", RU103, "Ru-103"),
    ("Unseen_Zr95_Nb95", f"{ZR95}/{NB95}", "Zr-95/Nb-95"),
    ("Unseen_Ba140_La140", f"{BA140}/{LA140}", "Ba-140/La-140"),
]
WITHHELD_DRAFT = {
    ("Holdout_withheld_I131", "Standard_Tier4"): "10.0",
    ("Holdout_withheld_I131", "Local168h_Transit_Tier4"): "0.0",
    ("Holdout_withheld_I131", "Stage1_Stage2_Combined"): "82.5",
    ("Holdout_withheld_I131", "Hybrid_H1_Local168h"): "82.5",
    ("Unseen_Ru103", "Hybrid_H1_Local168h"): "71.0",
    ("Unseen_Zr95_Nb95", "Hybrid_H1_Local168h"): "99.5",
    ("Unseen_Ba140_La140", "Hybrid_H1_Local168h"): "10.5",
}


def table_withheld(V: ReportValues) -> Block:
    """Table 16: nuclides that were not in the training data."""
    source = "hybrid_ood_holdout.csv"
    detectors = [("Standard_Tier4", "Tier 4"), ("Local168h_Transit_Tier4", "Tier 4, 168 h normalised"), ("Stage1_Stage2_Combined", "Stages 1 and 2"), ("Hybrid_H1_Local168h", "Hybrid H1")]
    rows = []
    for condition, label, name in WITHHELD:
        cells = [label, f"{int(table(source).query('holdout_condition == @condition')['n_plumes'].iloc[0])}"]
        for key, det in detectors:
            r = row(source, holdout_condition=condition, detector_id=key, operating_target=10.0)
            cells.append(V(f"Withheld {name}, {det}: detection (%)", r["detection_pct"], ".1f", source, WITHHELD_DRAFT.get((condition, key), "")))
        rows.append(cells)
    return table_block(
        f"Detection (%) of nuclides that were not in the training data, at 10 false alarms per station-year on validation data. {I131} was removed from "
        "training for this test; the other nuclides were never part of it.",
        ["Nuclide", "Plumes", "Tier 4", "Tier 4, 168 h normalised", "Stages 1 and 2", "Hybrid H1"],
        rows,
        [0.20, 0.10, 0.14, 0.20, 0.18, 0.18],
        center=1,
    )


def table_attribution(V: ReportValues) -> Block:
    """Table 17: nuclide attribution."""
    source = "stage3_attribution_metrics.csv"
    subsets = [
        ("ALL_DETECTED_PLUMES", "All detected plumes", ("79.5", "96.9", "92.3", "99.5")),
        ("TrueClass_I-131", I131, ("",) * 4),
        ("TrueClass_Cs-137", CS137, ("",) * 4),
        ("TrueClass_Co-60", CO60, ("",) * 4),
        ("TrueClass_Reactor_Mix", "Mixtures", ("",) * 4),
        ("CLEAN_FA_RADON_REJECTION", "False alarms, correct answer radon", ("96.2", "100", "92.4", "98.7")),
    ]
    data = table(source)[lambda d: d["detector_id"] == "Hybrid_H1_Local168h_10FA"].set_index("subset")
    rows = []
    for key, label, old in subsets:
        if key not in data.index:
            raise LookupError(f"{source}: no subset {key}; found {list(data.index)}")
        r = data.loc[key]
        name = {I131: "I-131", CS137: "Cs-137", CO60: "Co-60"}.get(label, label)
        rows.append([
            label,
            V(f"Attribution, {name}: number of alarms", r["n_episodes"], "d", source),
            V(f"Attribution, {name}: first 6 h, best answer correct (%)", r["first_6h_top1_acc_pct"], ".1f", source, old[0]),
            V(f"Attribution, {name}: first 6 h, among best two (%)", r["first_6h_top2_acc_pct"], ".1f", source, old[1]),
            V(f"Attribution, {name}: whole alarm, best answer correct (%)", r["full_episode_top1_acc_pct"], ".1f", source, old[2]),
            V(f"Attribution, {name}: whole alarm, among best two (%)", r["full_episode_top2_acc_pct"], ".1f", source, old[3]),
        ])
    return table_block(
        "Nuclide attribution for the alarms of the hybrid detector H1 on the test years (10 FA/yr budget): share of alarms for which the best answer, or one "
        "of the best two, is correct.",
        ["Alarms", "Number", "6 h, best (%)", "6 h, best two (%)", "Whole alarm, best (%)", "Whole alarm, best two (%)"],
        rows,
        [0.30, 0.10, 0.14, 0.14, 0.16, 0.16],
        center=1,
    )


def table_2026(V: ReportValues) -> Block:
    """Table 18: prospective test."""
    source = "prospective_2026_summary.csv"
    draft = {
        ("Full_2026_YTD", "All_10_Active", "B1a_Rolling3sigma"): ("80.67", "60.0", "57.0", "661", "4.0"),
        ("Full_2026_YTD", "All_10_Active", "Stage1_Stage2_10FA"): ("6.47", "96.0", "94.0", "53", "5.0"),
        ("Full_2026_YTD", "All_10_Active", "Local168h_Transit_Tier4_10FA"): ("0.98", "94.0", "93.0", "8", "2.0"),
        ("Full_2026_YTD", "All_10_Active", "Hybrid_H1_Local168h_10FA"): ("6.71", "97.0", "97.0", "55", "2.0"),
        ("Full_2026_YTD", "Primary_3_Stable", "B1a_Rolling3sigma"): ("77.69", "63.3", "", "", "5.0"),
        ("Full_2026_YTD", "Primary_3_Stable", "Hybrid_H1_Local168h_10FA"): ("1.18", "96.7", "", "", "2.0"),
        ("Autumn_Sep_Nov_2026", "All_10_Active", "B1a_Rolling3sigma"): ("69.23", "65.5", "65.5", "137", "3.0"),
        ("Autumn_Sep_Nov_2026", "All_10_Active", "Hybrid_H1_Local168h_10FA"): ("2.02", "100.0", "100", "4", "2.0"),
    }
    names = {
        "B1a_Rolling3sigma": r"Rolling 7-day $3\sigma$",
        "Stage1_Stage2_10FA": "Stages 1 and 2",
        "Local168h_Transit_Tier4_10FA": "Tier 4, 168 h normalised",
        "Hybrid_H1_Local168h_10FA": "Hybrid H1",
    }
    groups = [
        ("Full_2026_YTD", "All_10_Active", "January–November, ten stations"),
        ("Full_2026_YTD", "Primary_3_Stable", "January–November, Birmingham, Washington and San Diego"),
        ("Autumn_Sep_Nov_2026", "All_10_Active", "September–November, ten stations"),
    ]
    rows = []
    for window, cohort, label in groups:
        for i, (key, det) in enumerate(names.items()):
            r = row(source, row_type="cohort_summary", window=window, cohort_or_station=cohort, detector_id=key)
            old = draft.get((window, cohort, key), ("",) * 5)
            name = f"2026, {label}, {'Rolling 3 sigma' if key.startswith('B1a') else det}"
            rows.append([
                label if i == 0 else "", det,
                f"{V(f'{name}: false alarms per year', r['clean_fa_per_station_year'], '.2f' if r['clean_fa_per_station_year'] < 10 else '.1f', source, old[0])} "
                f"({V(f'{name}: number of false alarms', r['clean_false_alarm_episodes'], 'd', source, old[3])})",
                V(f"{name}: detection (%)", r["prospective_detection_pct"], ".1f", source, old[1]),
                V(f"{name}: detection within 12 h (%)", r["prospective_det_le_12h_pct"], ".1f", source, old[2]),
                V(f"{name}: median delay (h)", r["prospective_median_delay_hrs"], ".1f", source, old[4]),
            ])
    return table_block(
        "Test on data from 1 January to 24 November 2026: false alarms per station-year with the number of episodes in brackets, and detection of 100 "
        "simulated plumes. Thresholds correspond to 10 false alarms per station-year on 2021–2022.",
        ["Period and stations", "Detector", "FA/yr (episodes)", "Detection (%)", "Within 12 h (%)", "Median delay (h)"],
        rows,
        [0.27, 0.22, 0.16, 0.12, 0.12, 0.11],
        center=2,
    )


def table_weather(V: ReportValues) -> Block:
    """Table 19: weather sources in 2026."""
    source = "prospective_2026_weather_comparison.csv"
    r = row(source, station_id="POOLED_ACTIVE_10")
    draft = {"asos": ("7,277", "6.50", "6.25", "0.298"), "ghcnh": ("6,857", "6.62", "6.50", "0.304"), "era5": ("10,045", "6.84", "6.60", "0.179")}
    rows = []
    for key, label, name in [("asos", "IEM airport data (ASOS)", "ASOS"), ("ghcnh", "NOAA GHCNh", "GHCNh"), ("era5", "ERA5 reanalysis (Open-Meteo)", "ERA5")]:
        old = draft[key]
        rows.append([
            label,
            V(f"2026 rain, {name} (mm)", r[f"{key}_precip_sum_mm"], ",.0f", source, old[0]),
            V(f"2026 correlation of rain and count rate, {name}", r[f"washout_corr_{key}"], ".2f", source, old[3]),
            V(f"2026 false alarms of H1 with {name}", r[f"hybrid_h1_local_10fa_yr_{key}"], ".2f", source, old[1]),
            V(f"2026 false alarms of Stages 1 and 2 with {name}", r[f"stage12_10fa_yr_{key}"], ".2f", source, old[2]),
        ])
    return table_block(
        "Effect of the weather source on the 2026 results, ten stations together: total rain, correlation between rain and count rate, and false alarms per "
        "station-year on the hours covered by each source.",
        ["Weather source", "Rain (mm)", "Correlation with count rate", "FA/yr, hybrid H1", "FA/yr, Stages 1 and 2"],
        rows,
        [0.32, 0.14, 0.20, 0.17, 0.17],
        center=1,
    )


def table_drift(V: ReportValues) -> Block:
    """Table 20: drift monitor on Tampa and on the stations with a warning in 2026."""
    source = "gain_drift_monitor_results.csv"
    names = dict(zip(table("station_hours_summary.csv")["station_id"], table("station_hours_summary.csv")["station_name"]))
    data = table(source)
    tampa = data[(data["evaluation_period"] == "2017_2025_Retrospective") & (data["station_id"] == "fl_tampa")].iloc[0]
    rows = [
        [
            "Tampa 2023–2025, model trained without Tampa",
            tampa["first_core_alert_utc"][:10],
            det_fa(V, "Tampa, trained without Tampa, no monitor", tampa["loso_uncal_det_pct"], tampa["loso_uncal_fa_yr"], source, ("100", "260.19")),
            det_fa(V, "Tampa, trained without Tampa, with monitor", tampa["loso_self_heal_det_pct"], tampa["loso_self_heal_fa_yr"], source, ("95.0", "14.38")),
        ],
        [
            "Tampa 2023–2025, hybrid H1",
            tampa["first_core_alert_utc"][:10],
            V("Tampa, H1 without monitor: false alarms per year", tampa["uncal_h1_glob_10fa_yr"], ".2f", source, "25.17"),
            V("Tampa, H1 with monitor: false alarms per year", tampa["self_heal_h1_10fa_yr"], ".2f", source, "11.23"),
        ],
    ]
    for _, r in data[data["evaluation_period"] == "2026_YTD_Prospective"].iterrows():
        if not (r["core_gain_drift_triggered"] or r["k40_r08_advisory_triggered"]):
            continue
        name = names[r["station_id"]].split(",")[0]
        first = r["first_core_alert_utc"] if r["core_gain_drift_triggered"] else r["first_r08_advisory_utc"]
        rows.append([
            f"{name} 2026, hybrid H1" + ("" if r["core_gain_drift_triggered"] else " (R08 notice only)"),
            first[:10],
            V(f"{name} 2026, H1 without monitor: false alarms per year", r["uncal_h1_glob_10fa_yr"], ".2f", source),
            V(f"{name} 2026, H1 with monitor: false alarms per year", r["self_heal_h1_10fa_yr"], ".2f", source, {"Honolulu": "4.84", "Washington": "1.16"}.get(name, "")),
        ])
    return table_block(
        "Drift monitor: date of the first warning and false alarms per station-year without and with the switch to 168 h normalised features. For the "
        "model trained without Tampa the first number is the detection (%).",
        ["Case", "First warning", "Without monitor", "With monitor"],
        rows,
        [0.46, 0.16, 0.19, 0.19],
        center=1,
    )


def table_akkuyu(V: ReportValues) -> Block:
    """Table 21: Akkuyu case study."""
    source = "akkuyu_mersin_case_study.csv"
    detectors = [
        ("B1a_Rolling3sigma", r"Rolling 7-day $3\sigma$", "Rolling 3 sigma", ("16.77", "67.5", "65")),
        ("Stage1_B4c_10FA", "Stage 1 (B4c)", "Stage 1", ("0.00", "97.5", "0")),
        ("Stage1_Stage2_10FA", "Stages 1 and 2", "Stages 1 and 2", ("0.00", "100.0", "0")),
        ("Local168h_Transit_Tier4_10FA", "Tier 4, 168 h normalised", "Tier 4, 168 h normalised", ("", "", "")),
        ("Hybrid_H1_Local168h_10FA", "Hybrid H1", "Hybrid H1", ("1.55", "100", "6")),
    ]
    rows = []
    for key, label, name, old in detectors:
        r = row(source, detector_id=key, scenario_group="ALL_POOLED")
        s3 = row(source, detector_id=key, scenario_group="S3_Low_Level_Prolonged")
        rows.append([
            label,
            f"{V(f'Akkuyu, {name}: false alarms per year', r['clean_fa_per_yr'], '.2f', source, old[0])} "
            f"({V(f'Akkuyu, {name}: number of false alarms', r['clean_fa_episodes'], 'd', source, old[2])})",
            V(f"Akkuyu, {name}: detection (%)", r["detection_pct"], ".1f", source, old[1]),
            V(f"Akkuyu, {name}: detection within 12 h (%)", r["det_le_12h_pct"], ".1f", source),
            V(f"Akkuyu, {name}: detection of weak plumes S3 (%)", s3["detection_pct"], ".1f", source, "25" if key.startswith("B1a") else ""),
        ])
    return table_block(
        "Akkuyu case study: synthetic background driven by ERA5 weather and simulated plumes. False alarms per station-year with the number of episodes "
        "in brackets.",
        ["Detector", "FA/yr (episodes)", "Detection (%)", "Within 12 h (%)", "Weak plumes S3 (%)"],
        rows,
        [0.32, 0.20, 0.16, 0.16, 0.16],
        center=1,
    )


def table_adaptive(V: ReportValues) -> Block:
    """Table 22: adaptive variant, exploratory."""
    source = "operational_adaptive_stage12_benchmark.csv"
    cases = [("2023_2025_Primary_Test", "2023–2025, five stations"), ("2026_YTD_Pooled", "2026, ten stations")]
    rows = []
    for benchmark, label in cases:
        cells = [label]
        for variant, name in [
            ("Frozen_Stage12_10FA", "Stages 1 and 2"), ("Adaptive_Stage12_10FA", "Stages 1 and 2, adaptive"), ("Frozen_H1_Local168h_10FA", "H1"), ("Adaptive_H1_Local168h_10FA", "H1, adaptive"),
        ]:
            r = row(source, benchmark=benchmark, variant=variant)
            cells.append(det_fa(V, f"Exploratory, {label}, {name}", r["detection_pct"], r["clean_fa_per_yr"], source))
        rows.append(cells)
    return table_block(
        "Exploratory comparison with adaptive physical rules: detection (%) and false alarms per station-year. The adaptive variant was "
        "designed after the 2026 results were known.",
        ["Data", "Stages 1 and 2", "Stages 1 and 2, adaptive", "Hybrid H1", "Hybrid H1, adaptive rules"],
        rows,
        [0.28, 0.17, 0.19, 0.17, 0.19],
        center=1,
    )


def table_tasks() -> Block:
    """Table 14: tasks of the work plan."""
    return table_block(
        "Tasks of the work plan in the interim report and where they are reported.",
        ["Task", "Team", "Reported in", "Status"],
        [
            [r"1. Fit $\lambda_{\text{obs}}$ and $\beta$ to rain events 2017–2020", "Nuclear", "4.1", "Done for eleven stations"],
            ["2. Check nuclear data and detector response", "Nuclear", "3.4", "Done; one reference calculation is not independent of family A"],
            ["3. Calibrate the Stage 2 rules on S1–S4", "Nuclear", "4.3", "Done"],
            ["4. Test transfer to eleven stations", "Environmental", "4.5", "Done"],
            ["5. Calibrate probabilities and false-alarm budgets", "Environmental", "4.4", "Done"],
            ["6. Review 100 test alarms; evaluate the 2011 Fukushima period", "Joint", "4.6", "Done with automatic categories; no manual review of alarms"],
        ],
        [0.41, 0.16, 0.12, 0.31],
    )


