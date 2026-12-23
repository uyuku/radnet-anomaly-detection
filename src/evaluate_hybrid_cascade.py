"""
Workstream B: Hybrid Physical + ML Rescue Cascade (Solving the OOD & Withheld I-131 Blind Spot).

Combines:
  - Transit-Only Tier 4 Nuclear-Physics GBDT (trained on active passage hours only, rapid triage)
  - Training-Free Combined Stage 1 + Stage 2 Physical Rules (SRP + WR-6h + Post-Rain Decay + filter-reset CUSUM)

Calibrates two strictly validation-calibrated (2021-2022) fusion rules at 5 and 10 FA/station-year budgets:
  - Rule H1 (Calibrated Logical-OR Cascade): Alarm if P_transit_T4 >= tau_ML OR S_stage12_phys >= tau_phys
  - Rule H2 (Cross-Fitted Isotonic Score Fusion): 2-fold 2021/2022 isotonic probability scaling + noisy-OR fusion

Also calibrates a Local-168h normalized Transit Tier 4 + Hybrid H1 variant for zero-shot cross-station
transfer and online self-healing gain-drift re-anchoring (Workstreams A, D, E).

Exports:
  - `data/processed/hybrid_cascade_evaluation.csv` (2023-2025 held-out test + S1-S4 breakdown)
  - `data/processed/hybrid_ood_holdout.csv` (withheld I-131 + unseen Ru-103, Zr-95/Nb-95, Ba-140/La-140)
  - `data/processed/frozen_hybrid_bundle.pkl` (frozen 2017-2022 models & calibrated thresholds)
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.classifier import fit_classifier, make_classifier
from src.artifact_tests import (
    WARMUP_HOURS,
    _build_station_features_for_config,
    _enrich_catalog_with_snr_and_resets,
)
from src.baselines import score_b1a_rolling168h_z, score_b4c_radon_projection_combined
from src.detector_response import sample_derived_spectrum
from src.evaluate_baselines import (
    HOURS_PER_YEAR,
    _build_adaptive_threshold_grid,
    _evaluate_grid_on_split,
    _prepare_all_station_data,
    evaluate_single_threshold_detailed,
    select_threshold_for_fa_budget,
)
from src.feature_engineering import TIER_4_NUCLEAR_FEATURES, compute_features_for_series
from src.generalization_tampa import apply_normalization_variant
from src.stage2_nuclear_tests import (
    calibrate_cusum_allowance_k_on_validation,
    compute_stage1_stage2_combined_score,
    map_plume_to_report_scenario,
)
from src.train_and_evaluate_models import LABEL_MAP, STATIONS
FA_BUDGETS = [5.0, 10.0]


def _extract_transit_training_xy(
    fit_data: dict[str, dict[str, Any]],
    cat_meta: dict[str, dict[str, Any]],
    exclude_scenario: str | None = None,
    transit_only: bool = True,
    local_168h: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extracts 2017-2020 training X, y with optional transit-only masking and scenario exclusion."""
    X_list: list[pd.DataFrame] = []
    y_list: list[np.ndarray] = []

    for st_id, fd in fit_data.items():
        base_df = fd["feats_inj"]
        if local_168h:
            base_df = apply_normalization_variant(base_df, "local_168h_baseline")
        f_inj = base_df.loc[fd["fit_labeled_mask"]].copy()
        y_arr = f_inj["label"].map(LABEL_MAP).to_numpy(dtype=int)

        keep_mask = np.ones(len(f_inj), dtype=bool)
        if exclude_scenario is not None or transit_only:
            for inj_id, grp in f_inj[f_inj["injection_active"] == True].groupby("injection_id"):
                if not inj_id or inj_id not in cat_meta:
                    continue
                meta = cat_meta[inj_id]
                if exclude_scenario is not None and str(meta["nuclide_scenario"]) == exclude_scenario:
                    pos = f_inj.index.get_indexer(grp.index)
                    keep_mask[pos] = False
                    continue
                if transit_only:
                    limit_h = int(meta["t_passage_hours"])
                    start_dt = pd.to_datetime(meta["start_utc"])
                    elapsed_h = (pd.to_datetime(grp["dt"]) - start_dt).dt.total_seconds() / 3600.0
                    late_locs = grp.index[elapsed_h >= limit_h]
                    pos = f_inj.index.get_indexer(late_locs)
                    keep_mask[pos] = False

        f_inj = f_inj.iloc[keep_mask]
        y_arr = y_arr[keep_mask]
        X_list.append(f_inj[TIER_4_NUCLEAR_FEATURES])
        y_list.append(y_arr)

    return pd.concat(X_list, ignore_index=True), np.concatenate(y_list)


def _evaluate_binary_alarms_on_split(
    det_id: str,
    det_name: str,
    split_name: str,
    op_type: str,
    op_target: float,
    tau_label: str,
    val_constraint_met: bool,
    split_data: dict[str, dict[str, Any]],
    plumes: list[dict[str, Any]],
    al_clean: dict[str, np.ndarray],
    al_inj: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluates pre-computed boolean alarm arrays cleanly across episodes & S1-S4 plumes."""
    plume_rows: list[dict[str, Any]] = []
    det_cnt = 0
    det_6h = 0
    det_12h = 0
    det_24h = 0
    delays: list[float] = []

    for sl in plumes:
        st_id = sl["station_id"]
        idx = sl["indices"]
        a_i = al_inj[st_id][idx]
        a_c = al_clean[st_id][idx]
        net_al = a_i & (~a_c)
        is_det = bool(net_al.any())
        delay_h = np.nan
        if is_det:
            det_cnt += 1
            first_i = int(np.where(net_al)[0][0])
            delay_h = float((sl["dts"].iloc[first_i] - sl["start_dt"]).total_seconds() / 3600.0)
            delays.append(delay_h)
            if delay_h <= 6.0:
                det_6h += 1
            if delay_h <= 12.0:
                det_12h += 1
            if delay_h <= 24.0:
                det_24h += 1

        plume_rows.append(
            {
                "plume_id": sl["plume_id"],
                "station_id": st_id,
                "environment": sl["environment"],
                "scenario": sl["scenario"],
                "report_scenario_group": map_plume_to_report_scenario(sl),
                "snr_bin": sl["snr_bin"],
                "peak_snr_168h": sl["peak_snr_168h"],
                "detected": int(is_det),
                "delay_hours": round(delay_h, 2) if np.isfinite(delay_h) else np.nan,
            }
        )

    tot_ep = 0
    tot_al_hrs = 0
    tot_rain_al_hrs = 0
    tot_obs_hrs = 0
    for st_id, st_d in split_data.items():
        m_cal = st_d["calendar_mask"]
        val_m = st_d["valid_mask"]
        rain_m = st_d["rain_mask"]
        is_on = al_clean[st_id][m_cal] & val_m
        prior = np.concatenate([[False], is_on[:-1]])
        tot_ep += int((is_on & (~prior)).sum())
        tot_al_hrs += int(is_on.sum())
        tot_rain_al_hrs += int((is_on & rain_m).sum())
        tot_obs_hrs += int(val_m.sum())

    n_pl = max(1, len(plumes))
    st_yrs = max(1e-6, tot_obs_hrs / HOURS_PER_YEAR)
    summary = {
        "detector_id": det_id,
        "detector_name": det_name,
        "split": split_name,
        "operating_point_type": op_type,
        "operating_target": op_target,
        "threshold_label": tau_label,
        "val_constraint_met": bool(val_constraint_met),
        "n_plumes": len(plumes),
        "detection_pct": round(100.0 * det_cnt / n_pl, 2),
        "detection_le_6h_pct": round(100.0 * det_6h / n_pl, 2),
        "detection_le_12h_pct": round(100.0 * det_12h / n_pl, 2),
        "detection_le_24h_pct": round(100.0 * det_24h / n_pl, 2),
        "median_delay_hours": round(float(np.median(delays)), 2) if delays else np.nan,
        "false_alarm_episodes": tot_ep,
        "fa_per_station_year": round(tot_ep / st_yrs, 2),
        "rain_coincident_fa_pct": round(100.0 * tot_rain_al_hrs / tot_al_hrs, 1) if tot_al_hrs > 0 else 0.0,
        "observed_station_years": round(st_yrs, 4),
    }
    return summary, plume_rows


def _calibrate_scalar_fa_budget(
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
    v_c: dict[str, np.ndarray],
    v_i: dict[str, np.ndarray],
    budget_fa: float,
) -> tuple[float, bool, float, float]:
    val_cln_concat = np.concatenate([v_c[st_id][val_data[st_id]["calendar_mask"]][val_data[st_id]["valid_mask"]] for st_id in val_data])
    val_inj_concat = np.concatenate([v_i[sl["station_id"]][sl["indices"]] for sl in val_plumes]) if val_plumes else val_cln_concat
    grid = _build_adaptive_threshold_grid(val_cln_concat, val_inj_concat, n_grid=1200)
    val_det_frac, val_fa_yr = _evaluate_grid_on_split(val_data, val_plumes, v_c, v_i, grid)
    return select_threshold_for_fa_budget(grid, val_det_frac, val_fa_yr, budget_fa)


def _calibrate_h1_logical_or(
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
    v_ml_c: dict[str, np.ndarray],
    v_ml_i: dict[str, np.ndarray],
    v_ph_c: dict[str, np.ndarray],
    v_ph_i: dict[str, np.ndarray],
    budget_fa: float,
) -> dict[str, Any]:
    """
    Calibrates Hybrid Rule H1 (P_transit_T4 >= tau_ML OR S_stage12_phys >= tau_phys)
    strictly on 2021-2022 validation by sweeping budget splits alpha in [0.30..0.70]
    (guaranteeing >= 30% of the FA budget for the physical OOD rescue branch).
    """
    ml_cln = np.concatenate([v_ml_c[st_id][val_data[st_id]["calendar_mask"]][val_data[st_id]["valid_mask"]] for st_id in val_data])
    ml_inj = np.concatenate([v_ml_i[sl["station_id"]][sl["indices"]] for sl in val_plumes])
    grid_ml = _build_adaptive_threshold_grid(ml_cln, ml_inj, n_grid=1200)
    det_ml, fa_ml = _evaluate_grid_on_split(val_data, val_plumes, v_ml_c, v_ml_i, grid_ml)

    ph_cln = np.concatenate([v_ph_c[st_id][val_data[st_id]["calendar_mask"]][val_data[st_id]["valid_mask"]] for st_id in val_data])
    ph_inj = np.concatenate([v_ph_i[sl["station_id"]][sl["indices"]] for sl in val_plumes])
    grid_ph = _build_adaptive_threshold_grid(ph_cln, ph_inj, n_grid=1200)
    det_ph, fa_ph = _evaluate_grid_on_split(val_data, val_plumes, v_ph_c, v_ph_i, grid_ph)

    candidates: list[dict[str, Any]] = []
    for alpha in [0.30, 0.40, 0.50, 0.60, 0.70]:
        tau_ml, _, _, _ = select_threshold_for_fa_budget(grid_ml, det_ml, fa_ml, alpha * budget_fa)
        tau_ph, _, _, _ = select_threshold_for_fa_budget(grid_ph, det_ph, fa_ph, (1.0 - alpha) * budget_fa)

        al_c = {st_id: (v_ml_c[st_id] >= tau_ml) | (v_ph_c[st_id] >= tau_ph) for st_id in val_data}
        al_i = {st_id: (v_ml_i[st_id] >= tau_ml) | (v_ph_i[st_id] >= tau_ph) for st_id in val_data}
        s_val, _ = _evaluate_binary_alarms_on_split(
            "Hybrid_H1", "Hybrid H1", "val", "fa_budget", budget_fa, f"tauML={tau_ml:.4f},tauPh={tau_ph:.4f}",
            True, val_data, val_plumes, al_c, al_i,
        )
        candidates.append(
            {
                "alpha_ml": alpha,
                "tau_ml": float(tau_ml),
                "tau_phys": float(tau_ph),
                "val_det_pct": float(s_val["detection_pct"]),
                "val_fa_yr": float(s_val["fa_per_station_year"]),
                "budget_met": float(s_val["fa_per_station_year"]) <= budget_fa + 1e-9,
            }
        )

    feasible = [c for c in candidates if c["budget_met"]]
    pool = feasible if feasible else candidates
    # Maximize validation detection, break ties by lowest val_fa_yr, then larger physical branch weight (smaller alpha)
    best = max(pool, key=lambda c: (c["val_det_pct"], -c["val_fa_yr"], -c["alpha_ml"]))
    return best


def _calibrate_h2_isotonic_fusion(
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
    v_ml_c: dict[str, np.ndarray],
    v_ml_i: dict[str, np.ndarray],
    v_ph_c: dict[str, np.ndarray],
    v_ph_i: dict[str, np.ndarray],
    budget_fa: float,
) -> dict[str, Any]:
    """
    Calibrates Hybrid Rule H2 using 2-fold temporal cross-fitting inside 2021-2022 validation:
      - Fold A: Fit IsotonicRegression on 2021, apply to 2022
      - Fold B: Fit IsotonicRegression on 2022, apply to 2021
    Combines calibrated probabilities via noisy-OR: 1 - (1 - w*q_ML)*(1 - (1-w)*q_phys).
    """
    mid_dt = pd.Timestamp("2022-01-01")
    ml_21, ph_21, y_21 = [], [], []
    ml_22, ph_22, y_22 = [], [], []

    for st_id, vd in val_data.items():
        f_inj = vd["feats_inj"]
        dt = pd.to_datetime(f_inj["dt"])
        m_cal = vd["calendar_mask"]
        val_full = np.zeros(len(f_inj), dtype=bool)
        val_full[m_cal] = vd["valid_mask"]

        y_bin = (f_inj["label"] == "fission_product").to_numpy(dtype=int)
        m21 = val_full & (dt >= "2021-01-01").to_numpy() & (dt < mid_dt).to_numpy()
        m22 = val_full & (dt >= mid_dt).to_numpy()

        ml_21.append(v_ml_i[st_id][m21])
        ph_21.append(v_ph_i[st_id][m21])
        y_21.append(y_bin[m21])

        ml_22.append(v_ml_i[st_id][m22])
        ph_22.append(v_ph_i[st_id][m22])
        y_22.append(y_bin[m22])

    iso_ml_21 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.concatenate(ml_21), np.concatenate(y_21))
    iso_ph_21 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.concatenate(ph_21), np.concatenate(y_21))
    iso_ml_22 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.concatenate(ml_22), np.concatenate(y_22))
    iso_ph_22 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.concatenate(ph_22), np.concatenate(y_22))

    # Build out-of-fold calibrated validation probabilities
    q_ml_c, q_ml_i, q_ph_c, q_ph_i = {}, {}, {}, {}
    for st_id, vd in val_data.items():
        dt = pd.to_datetime(vd["feats_inj"]["dt"]).to_numpy()
        is_21 = dt < np.datetime64("2022-01-01")
        qc_m = np.where(is_21, iso_ml_22.predict(v_ml_c[st_id]), iso_ml_21.predict(v_ml_c[st_id]))
        qi_m = np.where(is_21, iso_ml_22.predict(v_ml_i[st_id]), iso_ml_21.predict(v_ml_i[st_id]))
        qc_p = np.where(is_21, iso_ph_22.predict(v_ph_c[st_id]), iso_ph_21.predict(v_ph_c[st_id]))
        qi_p = np.where(is_21, iso_ph_22.predict(v_ph_i[st_id]), iso_ph_21.predict(v_ph_i[st_id]))
        q_ml_c[st_id], q_ml_i[st_id] = np.clip(qc_m, 0.0, 1.0), np.clip(qi_m, 0.0, 1.0)
        q_ph_c[st_id], q_ph_i[st_id] = np.clip(qc_p, 0.0, 1.0), np.clip(qi_p, 0.0, 1.0)

    best_cfg: dict[str, Any] | None = None
    for w_ml in [0.40, 0.50, 0.60, 0.70]:
        s_c = {st_id: 1.0 - (1.0 - w_ml * q_ml_c[st_id]) * (1.0 - (1.0 - w_ml) * q_ph_c[st_id]) for st_id in val_data}
        s_i = {st_id: 1.0 - (1.0 - w_ml * q_ml_i[st_id]) * (1.0 - (1.0 - w_ml) * q_ph_i[st_id]) for st_id in val_data}
        tau, b_met, v_det, v_fa = _calibrate_scalar_fa_budget(val_data, val_plumes, s_c, s_i, budget_fa)
        cand = {
            "w_ml": w_ml,
            "tau_h2": float(tau),
            "budget_met": bool(b_met),
            "val_det_pct": float(v_det),
            "val_fa_yr": float(v_fa),
            "iso_ml_21": iso_ml_21,
            "iso_ph_21": iso_ph_21,
            "iso_ml_22": iso_ml_22,
            "iso_ph_22": iso_ph_22,
        }
        if best_cfg is None or (cand["budget_met"], cand["val_det_pct"], -cand["val_fa_yr"]) > (
            best_cfg["budget_met"], best_cfg["val_det_pct"], -best_cfg["val_fa_yr"]
        ):
            best_cfg = cand
    assert best_cfg is not None
    return best_cfg


def score_h2_averaged(
    ml_scores: np.ndarray,
    ph_scores: np.ndarray,
    h2_cfg: dict[str, Any],
) -> np.ndarray:
    """Computes cross-fitted averaged H2 fusion score on test / prospective data."""
    q_ml = 0.5 * (h2_cfg["iso_ml_21"].predict(ml_scores) + h2_cfg["iso_ml_22"].predict(ml_scores))
    q_ph = 0.5 * (h2_cfg["iso_ph_21"].predict(ph_scores) + h2_cfg["iso_ph_22"].predict(ph_scores))
    w = float(h2_cfg["w_ml"])
    return 1.0 - (1.0 - w * np.clip(q_ml, 0.0, 1.0)) * (1.0 - (1.0 - w) * np.clip(q_ph, 0.0, 1.0))


def fit_and_calibrate_frozen_bundle(
    fit_data: dict[str, dict[str, Any]],
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
    cat_meta: dict[str, dict[str, Any]],
    exclude_scenario: str | None = None,
    cusum_k_fixed: float | None = None,
) -> dict[str, Any]:
    """
    Fits all 2017-2020 models and calibrates all 2021-2022 thresholds (zero test/2026 leakage).
    """
    if cusum_k_fixed is None:
        best_k, _ = calibrate_cusum_allowance_k_on_validation(val_data, val_plumes)
    else:
        best_k = float(cusum_k_fixed)

    # 1. Fit 2017-2020 classifiers
    X_std, y_std = _extract_transit_training_xy(fit_data, cat_meta, exclude_scenario=exclude_scenario, transit_only=False, local_168h=False)
    clf_std = fit_classifier(make_classifier(42), X_std, y_std)

    X_trn, y_trn = _extract_transit_training_xy(fit_data, cat_meta, exclude_scenario=exclude_scenario, transit_only=True, local_168h=False)
    clf_transit = fit_classifier(make_classifier(42), X_trn, y_trn)

    X_loc, y_loc = _extract_transit_training_xy(fit_data, cat_meta, exclude_scenario=exclude_scenario, transit_only=True, local_168h=True)
    clf_local_transit = fit_classifier(make_classifier(42), X_loc, y_loc)

    # 2. Score validation split
    v_b4c_c, v_b4c_i = {}, {}
    v_s12_c, v_s12_i = {}, {}
    v_std_c, v_std_i = {}, {}
    v_trn_c, v_trn_i = {}, {}
    v_loc_c, v_loc_i = {}, {}

    for st_id, vd in val_data.items():
        fc, fi = vd["feats_cln"], vd["feats_inj"]
        fc_loc = apply_normalization_variant(fc, "local_168h_baseline")
        fi_loc = apply_normalization_variant(fi, "local_168h_baseline")

        v_b4c_c[st_id] = score_b4c_radon_projection_combined(fc)
        v_b4c_i[st_id] = score_b4c_radon_projection_combined(fi)
        v_s12_c[st_id] = compute_stage1_stage2_combined_score(fc, cusum_k=best_k)
        v_s12_i[st_id] = compute_stage1_stage2_combined_score(fi, cusum_k=best_k)
        v_std_c[st_id] = clf_std.predict_proba(fc[TIER_4_NUCLEAR_FEATURES])[:, 2]
        v_std_i[st_id] = clf_std.predict_proba(fi[TIER_4_NUCLEAR_FEATURES])[:, 2]
        v_trn_c[st_id] = clf_transit.predict_proba(fc[TIER_4_NUCLEAR_FEATURES])[:, 2]
        v_trn_i[st_id] = clf_transit.predict_proba(fi[TIER_4_NUCLEAR_FEATURES])[:, 2]
        v_loc_c[st_id] = clf_local_transit.predict_proba(fc_loc[TIER_4_NUCLEAR_FEATURES])[:, 2]
        v_loc_i[st_id] = clf_local_transit.predict_proba(fi_loc[TIER_4_NUCLEAR_FEATURES])[:, 2]

    thresholds: dict[str, dict[float, Any]] = {
        "Stage1_B4c": {},
        "Stage1_Stage2_Combined": {},
        "Standard_Tier4": {},
        "Transit_Tier4": {},
        "Local168h_Transit_Tier4": {},
        "Hybrid_H1": {},
        "Hybrid_H1_Local168h": {},
        "Hybrid_H2": {},
    }

    for b in FA_BUDGETS:
        tau_b4c, met_b4c, vdet_b4c, vfa_b4c = _calibrate_scalar_fa_budget(val_data, val_plumes, v_b4c_c, v_b4c_i, b)
        thresholds["Stage1_B4c"][b] = {"tau": tau_b4c, "met": met_b4c, "val_det": vdet_b4c, "val_fa": vfa_b4c}

        tau_s12, met_s12, vdet_s12, vfa_s12 = _calibrate_scalar_fa_budget(val_data, val_plumes, v_s12_c, v_s12_i, b)
        thresholds["Stage1_Stage2_Combined"][b] = {"tau": tau_s12, "met": met_s12, "val_det": vdet_s12, "val_fa": vfa_s12}

        tau_std, met_std, vdet_std, vfa_std = _calibrate_scalar_fa_budget(val_data, val_plumes, v_std_c, v_std_i, b)
        thresholds["Standard_Tier4"][b] = {"tau": tau_std, "met": met_std, "val_det": vdet_std, "val_fa": vfa_std}

        tau_trn, met_trn, vdet_trn, vfa_trn = _calibrate_scalar_fa_budget(val_data, val_plumes, v_trn_c, v_trn_i, b)
        thresholds["Transit_Tier4"][b] = {"tau": tau_trn, "met": met_trn, "val_det": vdet_trn, "val_fa": vfa_trn}

        tau_loc, met_loc, vdet_loc, vfa_loc = _calibrate_scalar_fa_budget(val_data, val_plumes, v_loc_c, v_loc_i, b)
        thresholds["Local168h_Transit_Tier4"][b] = {"tau": tau_loc, "met": met_loc, "val_det": vdet_loc, "val_fa": vfa_loc}

        thresholds["Hybrid_H1"][b] = _calibrate_h1_logical_or(val_data, val_plumes, v_trn_c, v_trn_i, v_s12_c, v_s12_i, b)
        thresholds["Hybrid_H1_Local168h"][b] = _calibrate_h1_logical_or(val_data, val_plumes, v_loc_c, v_loc_i, v_s12_c, v_s12_i, b)
        thresholds["Hybrid_H2"][b] = _calibrate_h2_isotonic_fusion(val_data, val_plumes, v_trn_c, v_trn_i, v_s12_c, v_s12_i, b)

    return {
        "cusum_k": best_k,
        "clf_std": clf_std,
        "clf_transit": clf_transit,
        "clf_local_transit": clf_local_transit,
        "thresholds": thresholds,
    }


def _evaluate_bundle_on_test(
    bundle: dict[str, Any],
    test_data: dict[str, dict[str, Any]],
    test_plumes: list[dict[str, Any]],
    include_scenarios: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Evaluates all frozen detectors in `bundle` on a test split (2023-2025 or OOD)."""
    best_k = bundle["cusum_k"]
    th = bundle["thresholds"]

    t_r3s_c, t_r3s_i = {}, {}
    t_b4c_c, t_b4c_i = {}, {}
    t_s12_c, t_s12_i = {}, {}
    t_std_c, t_std_i = {}, {}
    t_trn_c, t_trn_i = {}, {}
    t_loc_c, t_loc_i = {}, {}

    for st_id, td in test_data.items():
        fc, fi = td["feats_cln"], td["feats_inj"]
        fc_loc = apply_normalization_variant(fc, "local_168h_baseline")
        fi_loc = apply_normalization_variant(fi, "local_168h_baseline")

        t_r3s_c[st_id] = score_b1a_rolling168h_z(fc)
        t_r3s_i[st_id] = score_b1a_rolling168h_z(fi)
        t_b4c_c[st_id] = score_b4c_radon_projection_combined(fc)
        t_b4c_i[st_id] = score_b4c_radon_projection_combined(fi)
        t_s12_c[st_id] = compute_stage1_stage2_combined_score(fc, cusum_k=best_k)
        t_s12_i[st_id] = compute_stage1_stage2_combined_score(fi, cusum_k=best_k)
        t_std_c[st_id] = bundle["clf_std"].predict_proba(fc[TIER_4_NUCLEAR_FEATURES])[:, 2]
        t_std_i[st_id] = bundle["clf_std"].predict_proba(fi[TIER_4_NUCLEAR_FEATURES])[:, 2]
        t_trn_c[st_id] = bundle["clf_transit"].predict_proba(fc[TIER_4_NUCLEAR_FEATURES])[:, 2]
        t_trn_i[st_id] = bundle["clf_transit"].predict_proba(fi[TIER_4_NUCLEAR_FEATURES])[:, 2]
        t_loc_c[st_id] = bundle["clf_local_transit"].predict_proba(fc_loc[TIER_4_NUCLEAR_FEATURES])[:, 2]
        t_loc_i[st_id] = bundle["clf_local_transit"].predict_proba(fi_loc[TIER_4_NUCLEAR_FEATURES])[:, 2]

    rows: list[dict[str, Any]] = []
    cached_alarms: dict[str, dict[str, np.ndarray]] = {}

    # Fixed 3-sigma Rolling baseline
    al_r3_c = {st: t_r3s_c[st] >= 3.0 for st in test_data}
    al_r3_i = {st: t_r3s_i[st] >= 3.0 for st in test_data}
    s_r3, p_r3 = _evaluate_binary_alarms_on_split(
        "B1a_Rolling3sigma", "Rolling 7-Day 3sigma (Z >= 3.0)", "test", "fixed_3sigma", 3.0, "3.0", True,
        test_data, test_plumes, al_r3_c, al_r3_i,
    )
    rows.append({**s_r3, "scenario_group": "ALL_POOLED"})
    if include_scenarios:
        df_p = pd.DataFrame(p_r3)
        for s_grp, gdf in df_p.groupby("report_scenario_group"):
            rows.append({**s_r3, "scenario_group": str(s_grp), "n_plumes": len(gdf), "detection_pct": round(100.0 * gdf["detected"].mean(), 2), "median_delay_hours": round(float(gdf["delay_hours"].dropna().median()), 2) if gdf["delay_hours"].notna().any() else np.nan})

    for b in FA_BUDGETS:
        configs = [
            ("Stage1_B4c", "Stage 1 (B4c): Spectral Radon Projection", t_b4c_c, t_b4c_i, th["Stage1_B4c"][b]),
            ("Stage1_Stage2_Combined", "Stage 1+2 Combined Physical Rules", t_s12_c, t_s12_i, th["Stage1_Stage2_Combined"][b]),
            ("Standard_Tier4", "Standard Tier 4 Nuclear GBDT", t_std_c, t_std_i, th["Standard_Tier4"][b]),
            ("Transit_Tier4", "Transit-Only Tier 4 Nuclear GBDT", t_trn_c, t_trn_i, th["Transit_Tier4"][b]),
            ("Local168h_Transit_Tier4", "Local-168h Transit Tier 4 GBDT", t_loc_c, t_loc_i, th["Local168h_Transit_Tier4"][b]),
        ]
        for det_id, det_name, sc_c, sc_i, cfg in configs:
            tau = float(cfg["tau"])
            al_c = {st: sc_c[st] >= tau for st in test_data}
            al_i = {st: sc_i[st] >= tau for st in test_data}
            s_res, p_res = _evaluate_binary_alarms_on_split(
                det_id, det_name, "test", "matched_fa_budget", b, f"{tau:.5f}", cfg["met"],
                test_data, test_plumes, al_c, al_i,
            )
            s_res["val_detection_pct"] = cfg["val_det"]
            s_res["val_fa_per_yr"] = cfg["val_fa"]
            rows.append({**s_res, "scenario_group": "ALL_POOLED"})
            if include_scenarios:
                df_p = pd.DataFrame(p_res)
                for s_grp, gdf in df_p.groupby("report_scenario_group"):
                    rows.append({**s_res, "scenario_group": str(s_grp), "n_plumes": len(gdf), "detection_pct": round(100.0 * gdf["detected"].mean(), 2), "median_delay_hours": round(float(gdf["delay_hours"].dropna().median()), 2) if gdf["delay_hours"].notna().any() else np.nan})

        # Hybrid H1 (Global & Local-168h)
        for h_id, h_name, ml_c, ml_i, h_cfg in [
            ("Hybrid_H1", "Hybrid Rule H1 (Transit T4 OR Stage 1+2)", t_trn_c, t_trn_i, th["Hybrid_H1"][b]),
            ("Hybrid_H1_Local168h", "Hybrid Rule H1 Local-168h (Self-Healing)", t_loc_c, t_loc_i, th["Hybrid_H1_Local168h"][b]),
        ]:
            al_c = {st: (ml_c[st] >= h_cfg["tau_ml"]) | (t_s12_c[st] >= h_cfg["tau_phys"]) for st in test_data}
            al_i = {st: (ml_i[st] >= h_cfg["tau_ml"]) | (t_s12_i[st] >= h_cfg["tau_phys"]) for st in test_data}
            if h_id == "Hybrid_H1" and b == 10.0:
                cached_alarms["Hybrid_H1_10FA_clean"] = al_c
                cached_alarms["Hybrid_H1_10FA_inj"] = al_i
            lbl = f"ML>={h_cfg['tau_ml']:.4f}|Phys>={h_cfg['tau_phys']:.4f}"
            s_res, p_res = _evaluate_binary_alarms_on_split(
                h_id, h_name, "test", "matched_fa_budget", b, lbl, h_cfg["budget_met"],
                test_data, test_plumes, al_c, al_i,
            )
            s_res["val_detection_pct"] = h_cfg["val_det_pct"]
            s_res["val_fa_per_yr"] = h_cfg["val_fa_yr"]
            rows.append({**s_res, "scenario_group": "ALL_POOLED"})
            if include_scenarios:
                df_p = pd.DataFrame(p_res)
                for s_grp, gdf in df_p.groupby("report_scenario_group"):
                    rows.append({**s_res, "scenario_group": str(s_grp), "n_plumes": len(gdf), "detection_pct": round(100.0 * gdf["detected"].mean(), 2), "median_delay_hours": round(float(gdf["delay_hours"].dropna().median()), 2) if gdf["delay_hours"].notna().any() else np.nan})

        # Hybrid H2 (Cross-fitted Isotonic Score Fusion)
        h2_cfg = th["Hybrid_H2"][b]
        t_h2_c = {st: score_h2_averaged(t_trn_c[st], t_s12_c[st], h2_cfg) for st in test_data}
        t_h2_i = {st: score_h2_averaged(t_trn_i[st], t_s12_i[st], h2_cfg) for st in test_data}
        al_c = {st: t_h2_c[st] >= h2_cfg["tau_h2"] for st in test_data}
        al_i = {st: t_h2_i[st] >= h2_cfg["tau_h2"] for st in test_data}
        lbl = f"w={h2_cfg['w_ml']:.2f},tau={h2_cfg['tau_h2']:.4f}"
        s_res, p_res = _evaluate_binary_alarms_on_split(
            "Hybrid_H2", "Hybrid Rule H2 (Cross-Fit Isotonic Fusion)", "test", "matched_fa_budget", b, lbl, h2_cfg["budget_met"],
            test_data, test_plumes, al_c, al_i,
        )
        s_res["val_detection_pct"] = h2_cfg["val_det_pct"]
        s_res["val_fa_per_yr"] = h2_cfg["val_fa_yr"]
        rows.append({**s_res, "scenario_group": "ALL_POOLED"})
        if include_scenarios:
            df_p = pd.DataFrame(p_res)
            for s_grp, gdf in df_p.groupby("report_scenario_group"):
                rows.append({**s_res, "scenario_group": str(s_grp), "n_plumes": len(gdf), "detection_pct": round(100.0 * gdf["detected"].mean(), 2), "median_delay_hours": round(float(gdf["delay_hours"].dropna().median()), 2) if gdf["delay_hours"].notna().any() else np.nan})

    return rows, cached_alarms


def _convert_artifact_test_data_to_eval_format(
    te_dict: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Converts `src/artifact_tests._build_station_features_for_config` test output into evaluator format."""
    test_data: dict[str, dict[str, Any]] = {}
    test_plumes: list[dict[str, Any]] = []
    for st_id, td in te_dict.items():
        fc = td["feats_cln"]
        fi = td["feats_inj"]
        val_m = td["valid"].to_numpy(dtype=bool)
        test_data[st_id] = {
            "feats_cln": fc,
            "feats_inj": fi,
            "calendar_mask": np.ones(len(fc), dtype=bool),
            "valid_mask": val_m,
            "rain_mask": td["rain_1h"].to_numpy(dtype=bool),
            "year_month": pd.to_datetime(fc["dt"]).dt.strftime("%Y-%m").to_numpy(),
        }
        for sl in td["test_inj_slices"]:
            # (st_id, idx, s_dt, dts_sub, inj_id, scen, snr_val, snr_bin, f_age)
            test_plumes.append(
                {
                    "plume_id": str(sl[4]),
                    "station_id": st_id,
                    "indices": sl[1],
                    "dts": sl[3],
                    "start_dt": sl[2],
                    "environment": "rain_washout" if td["rain_1h"].iloc[sl[1]].any() else "strictly_dry",
                    "scenario": str(sl[5]),
                    "snr_bin": str(sl[7]),
                    "peak_snr_168h": float(sl[6]),
                    "duration_hours": int(len(sl[1])),
                }
            )
    return test_data, test_plumes


def run_hybrid_cascade_evaluation() -> tuple[pd.DataFrame, pd.DataFrame]:
    os.chdir(PROJECT_ROOT)
    print("=== Workstream B: Preparing 2017-2020 Fit, 2021-2022 Val, 2023-2025 Test ===")
    fit_data, val_data, test_data, val_plumes, test_plumes = _prepare_all_station_data()
    cat_df = pd.read_csv("data/processed/synthetic_injection_catalog.csv")
    cat_meta = cat_df.set_index("injection_id").to_dict(orient="index")

    print("=== Fitting & Calibrating Frozen Hybrid Bundle on 2017-2022 ===")
    bundle = fit_and_calibrate_frozen_bundle(fit_data, val_data, val_plumes, cat_meta)
    print(f"  Calibrated Stage 2 CUSUM k = {bundle['cusum_k']}")
    for b in FA_BUDGETS:
        h1 = bundle["thresholds"]["Hybrid_H1"][b]
        h2 = bundle["thresholds"]["Hybrid_H2"][b]
        print(
            f"  [Val {b:4.1f} FA budget] H1: alpha_ml={h1['alpha_ml']:.2f}, tau_ml={h1['tau_ml']:.4f}, "
            f"tau_phys={h1['tau_phys']:.4f}, ValDet={h1['val_det_pct']:.1f}%, ValFA={h1['val_fa_yr']:.2f}/yr | "
            f"H2: w_ml={h2['w_ml']:.2f}, tau={h2['tau_h2']:.4f}, ValDet={h2['val_det_pct']:.1f}%, ValFA={h2['val_fa_yr']:.2f}/yr"
        )

    with open("data/processed/frozen_hybrid_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("  Saved frozen bundle -> data/processed/frozen_hybrid_bundle.pkl")

    print("\n=== Evaluating Hybrid Cascade vs Baselines on 2023-2025 Held-Out Test ===")
    eval_rows, _ = _evaluate_bundle_on_test(bundle, test_data, test_plumes, include_scenarios=True)
    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv("data/processed/hybrid_cascade_evaluation.csv", index=False)

    pooled = df_eval[df_eval["scenario_group"] == "ALL_POOLED"]
    for _, r in pooled.iterrows():
        print(
            f"  {r['detector_id']:24s} | @{r['operating_target']:4.1f} | "
            f"Det={r['detection_pct']:5.1f}% (<=12h:{r['detection_le_12h_pct']:5.1f}%), "
            f"Delay={r['median_delay_hours']:4.1f}h, FA={r['fa_per_station_year']:5.2f}/yr (RainFA={r['rain_coincident_fa_pct']:4.1f}%)"
        )

    # Out-of-Distribution Hold-Out Benchmark
    print("\n=== Evaluating Out-of-Distribution Hold-Out Nuclides (I-131, Ru-103, Zr-95/Nb-95, Ba-140/La-140) ===")
    ood_rows: list[dict[str, Any]] = []

    # 1. Withheld I-131 (exclude fission_pure_i131 from 2017-2020 training & 2021-2022 val threshold selection)
    i131_val_ids = set(
        cat_df[(cat_df["split"] == "train") & (cat_df["nuclide_scenario"] == "fission_pure_i131")]["injection_id"].tolist()
    )
    val_plumes_noi131 = [sl for sl in val_plumes if sl["plume_id"] not in i131_val_ids]
    bundle_noi131 = fit_and_calibrate_frozen_bundle(
        fit_data, val_data, val_plumes_noi131, cat_meta, exclude_scenario="fission_pure_i131", cusum_k_fixed=bundle["cusum_k"]
    )
    test_plumes_i131 = [sl for sl in test_plumes if sl["scenario"] == "fission_pure_i131"]
    rows_i131, _ = _evaluate_bundle_on_test(bundle_noi131, test_data, test_plumes_i131, include_scenarios=False)
    for r in rows_i131:
        r["holdout_condition"] = "Holdout_withheld_I131"
        r["holdout_nuclide_label"] = "Withheld I-131 (N=40)"
        ood_rows.append(r)

    # 2. Unseen test-only radionuclides (Ru-103, Zr-95/Nb-95, Ba-140/La-140) using Family B test simulation
    with open("data/processed/station_dry_baselines_train_only.json", "r") as f:
        train_baselines = json.load(f)

    merged_by_station: dict[str, pd.DataFrame] = {}
    clean_feats_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for st in STATIONS:
        st_id = st["id"]
        df_m = pd.read_csv(f"data/processed/merged_{st_id}_2017_2025.csv.gz")
        df_m["dt"] = pd.to_datetime(df_m["utc_hour"])
        df_m = df_m.sort_values("dt").reset_index(drop=True)
        merged_by_station[st_id] = df_m

        sub_tr = df_m[(df_m["dt"] >= "2017-01-01") & (df_m["dt"] < "2023-01-01")].copy().reset_index(drop=True)
        # history from 2022, as for the injected test series, so both start 2023 with full windows
        first_te = int(np.flatnonzero(df_m["dt"] >= "2023-01-01")[0])
        sub_te = df_m.iloc[first_te - WARMUP_HOURS :][lambda d: d["dt"] < "2026-01-01"].copy().reset_index(drop=True)
        for s_df in (sub_tr, sub_te):
            s_df["label"] = "normal"
            s_df["injection_active"] = False
        clean_feats_cache[(st_id, "train")] = compute_features_for_series(sub_tr, st_id, use_injected=False)
        clean_feats_cache[(st_id, "test")] = compute_features_for_series(sub_te, st_id, use_injected=False).iloc[
            WARMUP_HOURS:
        ].reset_index(drop=True)

    rng_unseen = np.random.RandomState(999)
    unseen_labels = [
        ("fission_pure_ru103", "Unseen_Ru103", "Unseen Ru-103 (N=200)"),
        ("fission_zr95_nb95", "Unseen_Zr95_Nb95", "Unseen Zr-95/Nb-95 (N=200)"),
        ("fission_ba140_la140", "Unseen_Ba140_La140", "Unseen Ba-140/La-140 (N=200)"),
    ]
    for unseen_scen, cond_id, cond_label in unseen_labels:
        cat_unseen = cat_df.copy()
        te_mask = cat_unseen["split"] == "test"
        for idx_r in cat_unseen[te_mask].index:
            s8, nuc = sample_derived_spectrum(rng_unseen, unseen_scen, family="B")
            cat_unseen.loc[idx_r, "nuclide_scenario"] = unseen_scen
            for ch_i in range(8):
                cat_unseen.loc[idx_r, f"share_r0{ch_i+2}"] = round(float(s8[ch_i]), 6)
            cat_unseen.loc[idx_r, "fraction_cs137"] = nuc["fraction_cs137"]
            cat_unseen.loc[idx_r, "fraction_i131"] = nuc["fraction_i131"]
            cat_unseen.loc[idx_r, "fraction_co60"] = nuc["fraction_co60"]
            cat_unseen.loc[idx_r, "fraction_cs134"] = nuc["fraction_cs134"]

        _, te_raw = _build_station_features_for_config(
            cat_unseen, merged_by_station, clean_feats_cache, train_baselines,
            add_counting_noise=True, independent_dose=True, seed=42,
        )
        te_fmt, te_pl_unseen = _convert_artifact_test_data_to_eval_format(te_raw)
        rows_u, _ = _evaluate_bundle_on_test(bundle, te_fmt, te_pl_unseen, include_scenarios=False)
        for r in rows_u:
            r["holdout_condition"] = cond_id
            r["holdout_nuclide_label"] = cond_label
            ood_rows.append(r)

    df_ood = pd.DataFrame(ood_rows)
    df_ood.to_csv("data/processed/hybrid_ood_holdout.csv", index=False)

    print("\n--- OOD Hold-Out Summary (@10 FA/yr Val Budget) ---")
    sub_ood = df_ood[(df_ood["operating_target"] == 10.0) & (df_ood["detector_id"].isin([
        "Standard_Tier4", "Transit_Tier4", "Stage1_Stage2_Combined", "Hybrid_H1", "Hybrid_H2"
    ]))]
    for _, r in sub_ood.iterrows():
        print(
            f"  {r['holdout_condition']:22s} | {r['detector_id']:22s} | "
            f"Det={r['detection_pct']:5.1f}% (<=12h:{r['detection_le_12h_pct']:5.1f}%), FA={r['fa_per_station_year']:5.2f}/yr"
        )

    return df_eval, df_ood


if __name__ == "__main__":
    run_hybrid_cascade_evaluation()
