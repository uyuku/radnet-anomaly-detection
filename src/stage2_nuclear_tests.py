"""
Standalone Stage 2 Physical Nuclear Discrimination Pipeline & Threshold Calibration.

Implements Task 3 of the Nuclear Engineering work plan:
1. Stage 2 Physical Nuclear Tests applied to Stage 1 weather- and radon-compensated residuals:
   - Test 1 (`Stage2_Decay_Only` and `Stage2_Decay_Persistence`):
     Post-rain apparent decay constant test (lambda_obs vs theoretical Bateman clearance
     rate of 214Pb/214Bi, combined with `post_rain_persistence_anomaly`).
   - Test 2 (`Stage2_Window_Ratio_1h` and `Stage2_Window_Ratio_6h`):
     Window-Ratio test on R03/R08, R05/R08, and R07 anchored by the high-energy 214Bi
     tracer in R07+R08 (`max(local_stripped_r03_z, local_stripped_r05_z, local_stripped_r07_z)`).
   - Test 3 (`Stage2_CUSUM`):
     Tabular cumulative sum control chart S_H(t) = max(0, S_H(t-1) + Z_res(t) - k)
     with filter-reset handling, calibrating reference allowance k and threshold h
     strictly on the 2021-2022 validation split.
   - Combined Stage 1 + Stage 2 Rule Pipeline (`Stage1_Stage2_Combined`):
     Integrates Stage 1 local spectral radon projection (B4c) with Stage 2 Decay
     Persistence, Window-Ratio, and CUSUM tests.
2. Calibrates all operating thresholds strictly on the 2021-2022 validation split under
   both validation detection targets (80%, 90%, 95%) and validation false-alarm budgets
   (1, 2, 5, 10, 50 FA/station-year), with zero tuning on the 2023-2025 test split.
3. Evaluates out-of-sample performance on the 2023-2025 test split (12.16 station-years,
   200 test plumes), including scenario breakdown across S1 (Dry volatile release),
   S2 (Rain-coincident release), S3 (Low-level prolonged release), and S4 (Complex
   reactor / hold-out nuclide mix), comparing side-by-side against B4c and Tier 4 GBDT.

Outputs:
  - `data/processed/stage2_threshold_calibration.csv`
  - `data/processed/stage2_test_evaluation.csv`
  - `data/processed/stage2_scenario_breakdown.csv`
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baselines import score_b4c_radon_projection_combined
from src.evaluate_baselines import (
    _build_adaptive_threshold_grid,
    _evaluate_grid_on_split,
    _prepare_all_station_data,
    evaluate_single_threshold_detailed,
    select_threshold_for_detection_target,
    select_threshold_for_fa_budget,
)
from src.feature_engineering import TIER_4_NUCLEAR_FEATURES
from src.train_and_evaluate_models import LABEL_MAP

STAGE2_DETECTION_TARGETS = [80.0, 90.0, 95.0]
STAGE2_FA_BUDGETS = [1.0, 2.0, 5.0, 10.0, 50.0]


def compute_stage2_window_ratio_score(df: pd.DataFrame, smooth_hours: int = 1) -> np.ndarray:
    """
    Computes the Stage 2 Window-Ratio test statistic Z_res(t):
    maximum standardized radon-stripped excess across fission photopeak windows
    R03 (I-131, Te-132), R05 (Cs-137, Cs-134, I-132), and R07 (Co-60, Cs-134)
    anchored by the high-energy Bi-214 (1764.5 keV) tracer in R07+R08.
    """
    r3 = np.nan_to_num(df["local_stripped_r03_z"].to_numpy(dtype=float), nan=0.0)
    r5 = np.nan_to_num(df["local_stripped_r05_z"].to_numpy(dtype=float), nan=0.0)
    r7 = np.nan_to_num(df["local_stripped_r07_z"].to_numpy(dtype=float), nan=0.0)
    z_pk = np.maximum.reduce([r3, r5, r7])
    if smooth_hours > 1:
        z_pk = pd.Series(z_pk).rolling(int(smooth_hours), min_periods=1).mean().to_numpy(dtype=float)
    return z_pk


def compute_stage2_decay_test_score(df: pd.DataFrame, include_dry_residual: bool = False) -> np.ndarray:
    """
    Computes the Stage 2 Post-Rain Decay Test statistic:
    After rainfall ceases (`0 < hours_since_rain <= 6`), natural 214Pb and 214Bi
    progeny decay with apparent decay constant lambda_obs in [0.8, 1.6] h^-1
    (effective lifetime tau_eff ~ 0.65-0.86 h), whereas long-lived fission products
    exhibit lambda_obs ~ 0 and persistent positive excess (`post_rain_persistence_anomaly`).

    Parameters
    ----------
    df : pd.DataFrame
        Feature dataframe for a station series.
    include_dry_residual : bool, default False
        If False (`Stage2_Decay_Only`), scores > 0 ONLY during/after rain (`hours_since_rain <= 6`),
        isolating the standalone post-rain decay test.
        If True (`Stage2_Decay_Persistence`), combines post-rain persistence anomaly during wet/post-wet
        hours with the weather-compensated dry excess interaction during dry hours.
    """
    pers = np.nan_to_num(df["post_rain_persistence_anomaly"].to_numpy(dtype=float), nan=0.0)
    bateman_res = np.nan_to_num(df["bateman_washout_residual_ratio"].to_numpy(dtype=float), nan=0.0)
    hsr = np.nan_to_num(df["hours_since_rain"].to_numpy(dtype=float), nan=168.0)

    # Also compute explicit empirical apparent decay deficit during hours 1..4 post-rain
    z_168 = np.maximum(0.0, np.nan_to_num(df["z_score_168h"].to_numpy(dtype=float), nan=0.0))
    z_lag1 = pd.Series(z_168).shift(1).fillna(0.0).to_numpy(dtype=float)
    z_lag2 = pd.Series(z_168).shift(2).fillna(0.0).to_numpy(dtype=float)
    # Expected natural decay factor after 1h is ~0.48, after 2h is ~0.13
    decay_deficit_1h = np.where((hsr >= 1.0) & (hsr <= 4.0), np.maximum(0.0, z_168 - 0.48 * z_lag1), 0.0)
    decay_deficit_2h = np.where((hsr >= 2.0) & (hsr <= 5.0), np.maximum(0.0, z_168 - 0.15 * z_lag2), 0.0)

    wet_score = 0.50 * pers + 0.25 * np.maximum(0.0, bateman_res) + 0.25 * np.maximum(decay_deficit_1h, decay_deficit_2h)
    is_post_rain = hsr <= 6.0

    if not include_dry_residual:
        return np.where(is_post_rain, wet_score, -1.0)

    dry_exc = np.nan_to_num(df["dry_excess_interaction"].to_numpy(dtype=float), nan=0.0)
    return np.where(is_post_rain, wet_score, dry_exc)


def compute_tabular_cusum_score(
    z_res: np.ndarray,
    k_allowance: float = 1.5,
    reset_mask: np.ndarray | None = None,
    max_cap: float = 50.0,
) -> np.ndarray:
    """
    Computes the Stage 2 Tabular One-Sided Upper CUSUM statistic (Equation 9):
        S_H(t) = max(0, S_H(t - 1) + Z_res(t) - k_allowance)
    with optional resets when a particulate filter tape change occurs (`reset_mask[t] == True`)
    so accumulated background drift does not carry across filter changes.
    """
    z = np.nan_to_num(np.asarray(z_res, dtype=float), nan=0.0)
    n = len(z)
    s_h = np.zeros(n, dtype=float)
    k = float(k_allowance)
    resets = np.zeros(n, dtype=bool) if reset_mask is None else np.asarray(reset_mask, dtype=bool)

    acc = 0.0
    for i in range(n):
        if resets[i]:
            acc = 0.0
        acc = max(0.0, min(max_cap, acc + z[i] - k))
        s_h[i] = acc
    return s_h


def calibrate_cusum_allowance_k_on_validation(
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
    k_candidates: list[float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """
    Calibrates the CUSUM reference allowance parameter k in {0.5, 1.0, 1.5, 2.0, 2.5}
    strictly on the 2021-2022 validation split by maximizing validation detection at the
    10 FA/station-year validation budget.
    """
    if k_candidates is None:
        k_candidates = [0.5, 1.0, 1.5, 2.0, 2.5]

    rows = []
    best_k = 1.5
    best_det = -1.0

    for k_val in k_candidates:
        v_c, v_i = {}, {}
        for st_id, st_d in val_data.items():
            for is_inj, target_dict in [(False, v_c), (True, v_i)]:
                df = st_d["feats_inj"] if is_inj else st_d["feats_cln"]
                z_in = score_b4c_radon_projection_combined(df)
                rst = df["filter_drop_detected"].to_numpy(dtype=bool) if "filter_drop_detected" in df.columns else None
                target_dict[st_id] = compute_tabular_cusum_score(z_in, k_allowance=k_val, reset_mask=rst)

        val_cln_concat = np.concatenate([
            v_c[st_id][val_data[st_id]["calendar_mask"]][val_data[st_id]["valid_mask"]]
            for st_id in val_data
        ])
        val_inj_concat = np.concatenate([
            v_i[sl["station_id"]][sl["indices"]]
            for sl in val_plumes
        ])
        grid = _build_adaptive_threshold_grid(val_cln_concat, val_inj_concat, n_grid=800)
        val_det_frac, val_fa_yr = _evaluate_grid_on_split(val_data, val_plumes, v_c, v_i, grid)
        h_10, b_met, det_10, fa_10 = select_threshold_for_fa_budget(grid, val_det_frac, val_fa_yr, 10.0)
        h_90, t_met, det_90, fa_90 = select_threshold_for_detection_target(grid, val_det_frac, val_fa_yr, 90.0)

        rows.append({
            "cusum_k_allowance": k_val,
            "val_h_at_10fa_budget": round(h_10, 4),
            "val_det_pct_at_10fa_budget": det_10,
            "val_fa_yr_at_10fa_budget": fa_10,
            "val_h_at_90pct_target": round(h_90, 4),
            "val_det_pct_at_90pct_target": det_90,
            "val_fa_yr_at_90pct_target": fa_90,
        })
        if det_10 > best_det:
            best_det = det_10
            best_k = float(k_val)

    return best_k, pd.DataFrame(rows)


def compute_stage1_stage2_combined_score(df: pd.DataFrame, cusum_k: float = 2.0) -> np.ndarray:
    """
    Computes the Combined Stage 1 (Environmental B4c spectral radon stripping) +
    Stage 2 (Nuclear Window-Ratio + Post-Rain Decay Persistence + Tabular CUSUM)
    anomaly score.
    """
    b4c = score_b4c_radon_projection_combined(df)
    wr_6h = compute_stage2_window_ratio_score(df, smooth_hours=6)
    pers = np.maximum(0.0, np.nan_to_num(df["post_rain_persistence_anomaly"].to_numpy(dtype=float), nan=0.0))
    rst = df["filter_drop_detected"].to_numpy(dtype=bool) if "filter_drop_detected" in df.columns else None
    cusum = compute_tabular_cusum_score(b4c, k_allowance=cusum_k, reset_mask=rst)
    # Combine Stage 1 B4c residual + Stage 2 Window-Ratio + dampened CUSUM + Post-Rain Persistence
    return 0.50 * b4c + 0.30 * np.maximum(0.0, wr_6h) + 0.12 * np.minimum(10.0, cusum) + 0.08 * np.minimum(5.0, pers)


def map_plume_to_report_scenario(plume_slice: dict[str, Any]) -> str:
    """
    Maps a synthetic injection plume slice to one of the four physical scenarios
    defined in Section 3.6 of the report (S1, S2, S3, S4):
      - S2_Rain_Coincident: Release coinciding with rain (`rain_washout` or `mixed_diurnal_rain`)
      - S3_Low_Level_Prolonged: Weak dry-weather release with `peak_snr_168h < 2.5`
      - S4_Complex_Reactor_Mix: Multi-nuclide reactor or hold-out mix (`fission_reactor_fukushima`,
        `mixed_fission_activation`, `fission_pure_ru103`, `fission_zr95_nb95`, `fission_ba140_la140`)
      - S1_Dry_Single_Nuclide: Dry-weather volatile/single-nuclide release (`fission_pure_i131`,
        `fission_pure_cs137`, `activation_orphan_co60`) with `peak_snr_168h >= 2.5`.
    """
    env = str(plume_slice.get("environment", "")).lower()
    scen = str(plume_slice.get("scenario", ""))
    snr = float(plume_slice.get("peak_snr_168h", 3.0))

    if "rain" in env:
        return "S2_Rain_Coincident"
    if np.isfinite(snr) and snr < 2.5:
        return "S3_Low_Level_Prolonged"
    if scen in (
        "fission_reactor_fukushima",
        "mixed_fission_activation",
        "fission_pure_ru103",
        "fission_zr95_nb95",
        "fission_ba140_la140",
    ):
        return "S4_Complex_Reactor_Mix"
    return "S1_Dry_Single_Nuclide"


def run_stage2_evaluation() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Runs full Stage 2 calibration on 2021-2022 and evaluation on 2023-2025."""
    import os
    os.chdir(PROJECT_ROOT)
    print("=== Step 1: Preparing 2017-2020 Fit, 2021-2022 Val, and 2023-2025 Test Splits ===")
    fit_data, val_data, test_data, val_plumes, test_plumes = _prepare_all_station_data()

    print("=== Step 2: Calibrating Stage 2 CUSUM Reference Allowance k on 2021-2022 Validation ===")
    best_k, df_k_cal = calibrate_cusum_allowance_k_on_validation(val_data, val_plumes)
    print(f"  Selected CUSUM k_allowance = {best_k} on 2021-2022 validation:")
    print(df_k_cal.to_string(index=False))

    # Train Tier 4 LightGBM on 2017-2020 for direct side-by-side comparison
    X_fit_all = pd.concat(
        [fd["feats_inj"].loc[fd["fit_labeled_mask"], TIER_4_NUCLEAR_FEATURES] for fd in fit_data.values()],
        ignore_index=True,
    )
    y_fit_all = np.concatenate([
        fd["feats_inj"].loc[fd["fit_labeled_mask"], "label"].map(LABEL_MAP).to_numpy(dtype=int)
        for fd in fit_data.values()
    ])
    clf_t4 = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    clf_t4.fit(X_fit_all, y_fit_all)

    detector_specs = [
        (
            "Stage2_Decay_Only",
            "Stage 2a: Post-Rain Decay Test Only (Wet Window)",
            lambda df: compute_stage2_decay_test_score(df, include_dry_residual=False),
        ),
        (
            "Stage2_Decay_Persistence",
            "Stage 2b: Post-Rain Decay Persistence + Dry Excess",
            lambda df: compute_stage2_decay_test_score(df, include_dry_residual=True),
        ),
        (
            "Stage2_Window_Ratio_1h",
            "Stage 2c: Window-Ratio Test (R03/R05/R07 vs R08, 1h)",
            lambda df: compute_stage2_window_ratio_score(df, smooth_hours=1),
        ),
        (
            "Stage2_Window_Ratio_6h",
            "Stage 2d: Window-Ratio Test (R03/R05/R07 vs R08, 6h Mean)",
            lambda df: compute_stage2_window_ratio_score(df, smooth_hours=6),
        ),
        (
            "Stage2_CUSUM",
            f"Stage 2e: Tabular CUSUM on Stage 1 Residual (k={best_k})",
            lambda df: compute_tabular_cusum_score(
                score_b4c_radon_projection_combined(df),
                k_allowance=best_k,
                reset_mask=df["filter_drop_detected"].to_numpy(dtype=bool) if "filter_drop_detected" in df.columns else None,
            ),
        ),
        (
            "Stage1_Stage2_Combined",
            "Stage 1 + Stage 2 Combined Physical Rule Pipeline",
            lambda df: compute_stage1_stage2_combined_score(df, cusum_k=best_k),
        ),
        (
            "Stage1_B4c_RadonProjection",
            "Stage 1 (B4c): Local 168h Spectral Radon Projection",
            lambda df: score_b4c_radon_projection_combined(df),
        ),
        (
            "ML_Tier4_PhysicsNuclear",
            "Tier 4: Integrated Physics-Motivated Nuclear GBDT (59 feats)",
            lambda df: clf_t4.predict_proba(df[TIER_4_NUCLEAR_FEATURES])[:, 2],
        ),
    ]

    cal_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []

    print("=== Step 3: Calibrating Thresholds on 2021-2022 Val & Evaluating on 2023-2025 Test ===")
    for det_id, det_name, fn_score in detector_specs:
        v_c, v_i, t_c, t_i = {}, {}, {}, {}
        for st_id in fit_data:
            v_c[st_id] = fn_score(val_data[st_id]["feats_cln"])
            v_i[st_id] = fn_score(val_data[st_id]["feats_inj"])
            t_c[st_id] = fn_score(test_data[st_id]["feats_cln"])
            t_i[st_id] = fn_score(test_data[st_id]["feats_inj"])

        val_cln_concat = np.concatenate([
            v_c[st_id][val_data[st_id]["calendar_mask"]][val_data[st_id]["valid_mask"]]
            for st_id in val_data
        ])
        val_inj_concat = np.concatenate([
            v_i[sl["station_id"]][sl["indices"]]
            for sl in val_plumes
        ])
        grid = _build_adaptive_threshold_grid(val_cln_concat, val_inj_concat, n_grid=1200)
        val_det_frac, val_fa_yr = _evaluate_grid_on_split(val_data, val_plumes, v_c, v_i, grid)

        # Evaluate both detection targets and FA budgets
        op_configs: list[tuple[str, float, float, bool, float, float]] = []
        for target_pct in STAGE2_DETECTION_TARGETS:
            tau, t_met, v_det, v_fa = select_threshold_for_detection_target(grid, val_det_frac, val_fa_yr, target_pct)
            op_configs.append(("matched_detection_pct", target_pct, tau, t_met, v_det, v_fa))
        for budget_fa in STAGE2_FA_BUDGETS:
            tau, b_met, v_det, v_fa = select_threshold_for_fa_budget(grid, val_det_frac, val_fa_yr, budget_fa)
            op_configs.append(("matched_fa_budget", budget_fa, tau, b_met, v_det, v_fa))

        for op_type, op_target, tau, met_flag, v_det, v_fa in op_configs:
            cal_rows.append({
                "detector_id": det_id,
                "detector_name": det_name,
                "operating_point_type": op_type,
                "operating_target": op_target,
                "threshold_tau": round(tau, 6),
                "val_constraint_met": bool(met_flag),
                "val_realized_detection_pct": v_det,
                "val_fa_per_station_year": v_fa,
            })

            te_sum, te_plumes, _ = evaluate_single_threshold_detailed(
                det_id, det_name, "test", op_type, op_target, tau, met_flag,
                test_data, test_plumes, t_c, t_i,
            )
            eval_rows.append({
                "detector_id": det_id,
                "detector_name": det_name,
                "operating_point_type": op_type,
                "operating_target": op_target,
                "threshold_tau": round(tau, 6),
                "val_constraint_met": bool(met_flag),
                "val_detection_pct": v_det,
                "val_fa_per_station_year": v_fa,
                "test_detection_pct": te_sum["realized_detection_pct"],
                "test_detection_le_12h_pct": te_sum["detection_le_12h_pct"],
                "test_median_delay_hours": te_sum["median_delay_hours"],
                "test_false_alarm_episodes": te_sum["false_alarm_episodes"],
                "test_fa_per_station_year": te_sum["false_alarms_per_station_year"],
                "test_rain_coincident_fa_pct": te_sum["rain_coincident_fa_pct"],
            })

            # Scenario breakdown S1..S4 at 10 FA/yr validation budget and 90% detection target
            if (op_type == "matched_fa_budget" and op_target == 10.0) or (
                op_type == "matched_detection_pct" and op_target == 90.0
            ):
                for p_row, sl in zip(te_plumes, test_plumes):
                    p_row["report_scenario_group"] = map_plume_to_report_scenario(sl)
                pdf = pd.DataFrame(te_plumes)
                for s_grp, grp_df in pdf.groupby("report_scenario_group"):
                    scenario_rows.append({
                        "detector_id": det_id,
                        "detector_name": det_name,
                        "operating_point_type": op_type,
                        "operating_target": op_target,
                        "threshold_tau": round(tau, 6),
                        "scenario_group": str(s_grp),
                        "n_test_plumes": len(grp_df),
                        "test_detection_pct": round(100.0 * float(grp_df["detected"].mean()), 2),
                        "test_median_delay_hours": round(float(grp_df["delay_hours"].dropna().median()), 2)
                        if len(grp_df["delay_hours"].dropna()) > 0
                        else np.nan,
                    })

        r10 = [
            r for r in eval_rows
            if r["detector_id"] == det_id and r["operating_point_type"] == "matched_fa_budget" and r["operating_target"] == 10.0
        ][0]
        r90 = [
            r for r in eval_rows
            if r["detector_id"] == det_id and r["operating_point_type"] == "matched_detection_pct" and r["operating_target"] == 90.0
        ][0]
        print(
            f"  {det_name:<58} | @10ValFA: TestDet={r10['test_detection_pct']:5.1f}%, "
            f"TestFA={r10['test_fa_per_station_year']:6.2f}/yr (RainFA={r10['test_rain_coincident_fa_pct']:4.1f}%) | "
            f"@90%ValDet: TestDet={r90['test_detection_pct']:5.1f}%, TestFA={r90['test_fa_per_station_year']:6.2f}/yr"
        )

    df_cal = pd.DataFrame(cal_rows)
    df_eval = pd.DataFrame(eval_rows)
    df_scen = pd.DataFrame(scenario_rows)

    out_cal = PROJECT_ROOT / "data/processed/stage2_threshold_calibration.csv"
    out_eval = PROJECT_ROOT / "data/processed/stage2_test_evaluation.csv"
    out_scen = PROJECT_ROOT / "data/processed/stage2_scenario_breakdown.csv"

    df_cal.to_csv(out_cal, index=False)
    df_eval.to_csv(out_eval, index=False)
    df_scen.to_csv(out_scen, index=False)
    print(f"Saved Stage 2 outputs to:\n  - {out_cal}\n  - {out_eval}\n  - {out_scen}")
    return df_cal, df_eval, df_scen


if __name__ == "__main__":
    run_stage2_evaluation()
