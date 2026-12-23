"""
Drift monitor for the detector response, tested on 2017-2025 and on 2026.

A two-sided Page-Hinkley test on exponentially smoothed values (alpha = 0.05) compares dry
hours (at least 12 h after rain) with the mean and spread of the same station in 2017-2020:
  1. Channel shares `share_r02`, `share_r05` and `ratio_r05_r03` (tolerance 4 SD): a warning is
     given after 72 consecutive valid hours above the limit. The detectors then use features
     normalised to the last 168 h. The warning ends after 720 dry hours in a row with smoothed
     deviations below 1 SD.
  2. `share_r08`, the window of the K-40 line (tolerance 3.5 SD): notice only.

The limits are 100 for the first test and 25 for the second, or 1.5 times the largest test value of
2017-2020 if that is higher (it is not). Limits, tolerances and waiting times were set by hand. The monitor needs the station's own data of 2017-2020, also in the comparison in which
the classifier is trained without Tampa.

Evaluates:
  - Tampa 2023-2025 with classifiers trained on the other four stations
  - Operational 5-station @5 & @10 FA/yr Hybrid Cascade across 2017-2025
  - All 10 active stations in 2026 YTD prospective telemetry

Exports:
  - `data/processed/gain_drift_monitor_results.csv`
  - `data/processed/gain_drift_tampa_timeseries.csv`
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

import lightgbm as lgb
import numpy as np
import pandas as pd

import src.feature_engineering as fe
from src.classifier import fit_classifier, make_classifier
from src.download_prospective_2026 import PROSPECTIVE_STATIONS
from src.evaluate_baselines import HOURS_PER_YEAR, _prepare_all_station_data
from src.evaluate_prospective_2026 import _build_warmed_2026_panel, _load_all_baselines
from src.generalization_tampa import apply_normalization_variant
from src.operating_threshold import THRESHOLD_GRID
from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score
from src.train_and_evaluate_models import LABEL_MAP
CORE_INDICATORS = ["share_r02", "share_r05", "ratio_r05_r03"]
R08_INDICATORS = ["share_r08"]
ALL_INDICATORS = CORE_INDICATORS + R08_INDICATORS

EWMA_ALPHA = 0.05
PH_DELTA_CORE = 4.0
PH_DELTA_R08 = 3.5
PERSISTENCE_HOURS = 72
RECOVERY_DRY_HOURS = 720


def _compute_dry_indicator_stats(feats_clean: pd.DataFrame, end_dt: str = "2021-01-01") -> dict[str, tuple[float, float]]:
    dt = pd.to_datetime(feats_clean["dt"])
    valid = feats_clean["has_radnet_obs"].astype(bool) & feats_clean["rad_complete_channels"].astype(bool)
    dry = valid & (dt < end_dt) & (feats_clean["hours_since_rain"].fillna(0.0) >= 12.0)
    if int(dry.sum()) < 100:
        dry = valid & (dt < end_dt)
    stats: dict[str, tuple[float, float]] = {}
    for col in ALL_INDICATORS:
        vals = pd.to_numeric(feats_clean.loc[dry, col], errors="coerce").dropna().to_numpy(dtype=float)
        mu = float(np.mean(vals))
        sd = max(1e-4, float(np.std(vals)))
        stats[col] = (mu, sd)
    return stats


def _run_ph_channel(
    feats_df: pd.DataFrame,
    ref_stats: dict[str, tuple[float, float]],
    indicators: list[str],
    delta: float,
    lambda_ph: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(feats_df)
    valid = (feats_df["has_radnet_obs"].astype(bool) & feats_df["rad_complete_channels"].astype(bool)).to_numpy(dtype=bool)
    hsr = feats_df["hours_since_rain"].fillna(0.0).to_numpy(dtype=float)
    is_dry_valid = valid & (hsr >= 12.0)

    m = len(indicators)
    z_mat = np.zeros((n, m), dtype=float)
    for j, col in enumerate(indicators):
        mu, sd = ref_stats[col]
        arr = pd.to_numeric(feats_df[col], errors="coerce").to_numpy(dtype=float)
        z_mat[:, j] = np.nan_to_num((arr - mu) / sd, nan=0.0)

    ewma = np.zeros(m, dtype=float)
    u_pos = np.zeros(m, dtype=float)
    u_neg = np.zeros(m, dtype=float)

    ph_max_arr = np.zeros(n, dtype=float)
    ewma_first_arr = np.zeros(n, dtype=float)
    active_arr = np.zeros(n, dtype=bool)

    consec_above = 0
    consec_normal_dry = 0
    latched = False

    for i in range(n):
        if is_dry_valid[i]:
            for j in range(m):
                z_val = float(np.clip(z_mat[i, j], -12.0, 12.0))
                ewma[j] = EWMA_ALPHA * z_val + (1.0 - EWMA_ALPHA) * ewma[j]
                u_pos[j] = max(0.0, u_pos[j] + ewma[j] - delta)
                u_neg[j] = max(0.0, u_neg[j] - ewma[j] - delta)

            if float(np.max(np.abs(ewma))) < 1.0:
                consec_normal_dry += 1
            else:
                consec_normal_dry = 0

        cur_ph = float(max(np.max(u_pos), np.max(u_neg)))
        ph_max_arr[i] = cur_ph
        ewma_first_arr[i] = ewma[0]

        if valid[i]:
            if cur_ph > lambda_ph:
                consec_above += 1
            else:
                consec_above = 0
            if consec_above >= PERSISTENCE_HOURS:
                latched = True

        if latched and consec_normal_dry >= RECOVERY_DRY_HOURS:
            latched = False
            u_pos[:] = 0.0
            u_neg[:] = 0.0
            consec_above = 0
            consec_normal_dry = 0

        active_arr[i] = latched

    return ph_max_arr, ewma_first_arr, active_arr


def _fit_tampa_loso_models(
    fit_data: dict[str, dict[str, Any]],
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Trains Tier 4 without Tampa, with features as they are and with 168 h normalised features.
    The thresholds reach 90% detection on the 2021-2022 validation data of the other stations.
    """
    non_tampa = [st_id for st_id in fit_data if st_id != "fl_tampa"]
    val_plumes_nt = [sl for sl in val_plumes if sl["station_id"] != "fl_tampa"]

    def _run_variant(use_local: bool) -> tuple[lgb.LGBMClassifier, float]:
        X_list, y_list = [], []
        for st_id in non_tampa:
            fd = fit_data[st_id]
            fi = apply_normalization_variant(fd["feats_inj"], "local_168h_baseline") if use_local else fd["feats_inj"]
            X_list.append(fi.loc[fd["fit_labeled_mask"], fe.TIER_4_NUCLEAR_FEATURES])
            y_list.append(fi.loc[fd["fit_labeled_mask"], "label"].map(LABEL_MAP).to_numpy(dtype=int))

        clf = make_classifier(42)
        clf = fit_classifier(clf, pd.concat(X_list, ignore_index=True), np.concatenate(y_list))

        v_c, v_i = {}, {}
        val_obs = 0
        for st_id in non_tampa:
            vd = val_data[st_id]
            fc = apply_normalization_variant(vd["feats_cln"], "local_168h_baseline") if use_local else vd["feats_cln"]
            fi = apply_normalization_variant(vd["feats_inj"], "local_168h_baseline") if use_local else vd["feats_inj"]
            v_c[st_id] = clf.predict_proba(fc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
            v_i[st_id] = clf.predict_proba(fi[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
            val_obs += int(vd["valid_mask"].sum())

        loso_grid = np.unique(np.concatenate([np.linspace(0.50, 0.98, 49), np.linspace(0.981, 0.999, 37)]))
        det_grid = np.zeros(len(loso_grid))
        for sl in val_plumes_nt:
            st_id = sl["station_id"]
            idx = sl["indices"]
            det_grid += ((v_i[st_id][idx, None] >= loso_grid[None, :]) & (v_c[st_id][idx, None] < loso_grid[None, :])).any(axis=0)
        det_grid /= max(1, len(val_plumes_nt))

        ep_grid = np.zeros(len(loso_grid))
        for st_id in non_tampa:
            vd = val_data[st_id]
            p = v_c[st_id][vd["calendar_mask"]]
            vm = vd["valid_mask"]
            on = (p[:, None] >= loso_grid[None, :]) & vm[:, None]
            pr = np.vstack([np.zeros((1, len(loso_grid)), dtype=bool), on[:-1]])
            ep_grid += (on & (~pr)).sum(axis=0)

        elig = np.flatnonzero(det_grid >= 0.90)
        if len(elig) > 0:
            best_i = int(elig[np.argmin(ep_grid[elig])])
        else:
            max_d = det_grid.max()
            cands = np.flatnonzero(det_grid >= max_d - 1e-9)
            best_i = int(cands[np.argmin(ep_grid[cands])])
        return clf, float(loso_grid[best_i])

    clf_glob, tau_glob = _run_variant(use_local=False)
    clf_loc, tau_loc = _run_variant(use_local=True)
    return {"clf_glob": clf_glob, "tau_glob": tau_glob, "clf_loc": clf_loc, "tau_loc": tau_loc}


def _count_fa_and_det(
    al_c: np.ndarray,
    val_m: np.ndarray,
    rain_m: np.ndarray,
    plume_slices: list[dict[str, Any]] | None = None,
    al_i: np.ndarray | None = None,
) -> dict[str, Any]:
    is_on = al_c & val_m
    prior = np.concatenate([[False], is_on[:-1]])
    ep = int((is_on & (~prior)).sum())
    obs = int(val_m.sum())
    st_yrs = max(1e-6, obs / HOURS_PER_YEAR)
    det_pct = np.nan
    if plume_slices is not None and al_i is not None and len(plume_slices) > 0:
        det_cnt = sum(1 for sl in plume_slices if (al_i[sl["indices"]] & (~al_c[sl["indices"]])).any())
        det_pct = round(100.0 * det_cnt / len(plume_slices), 2)
    return {
        "fa_episodes": ep,
        "fa_per_yr": round(ep / st_yrs, 2),
        "rain_fa_pct": round(100.0 * float((is_on & rain_m).sum()) / max(1, int(is_on.sum())), 1) if is_on.any() else 0.0,
        "obs_station_years": round(st_yrs, 4),
        "det_pct": det_pct,
    }


def run_gain_drift_monitor() -> tuple[pd.DataFrame, pd.DataFrame]:
    os.chdir(PROJECT_ROOT)
    print("=== Workstream D: Online Self-Healing Gain-Drift Monitor (Core Gain-Shift + K-40 Advisory) ===")
    _load_all_baselines()

    with open("data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    fit_data, val_data, test_data, val_plumes, test_plumes = _prepare_all_station_data()
    tampa_loso = _fit_tampa_loso_models(fit_data, val_data, val_plumes)

    # Step 1: Fit 2017-2020 dry stats & calibrate global lambda_PH strictly on 2017-2020
    ref_stats_by_st: dict[str, dict[str, tuple[float, float]]] = {}
    max_fit_core = 0.0
    max_fit_r08 = 0.0
    for st_id, fd in fit_data.items():
        fc_tr = fd["feats_cln"]
        ref_stats_by_st[st_id] = _compute_dry_indicator_stats(fc_tr, end_dt="2021-01-01")
        m_fit = (pd.to_datetime(fc_tr["dt"]) < "2021-01-01").to_numpy(dtype=bool)
        f_fit = fc_tr.loc[m_fit].reset_index(drop=True)
        ph_c, _, _ = _run_ph_channel(f_fit, ref_stats_by_st[st_id], CORE_INDICATORS, PH_DELTA_CORE, 1e9)
        ph_r, _, _ = _run_ph_channel(f_fit, ref_stats_by_st[st_id], R08_INDICATORS, PH_DELTA_R08, 1e9)
        max_fit_core = max(max_fit_core, float(ph_c.max()))
        max_fit_r08 = max(max_fit_r08, float(ph_r.max()))
        print(f"  [2017-2020 Cal] {st_id:15s}: max CorePH = {ph_c.max():6.2f}, max R08PH = {ph_r.max():6.2f}")

    lambda_core = round(max(100.0, 1.5 * max_fit_core), 2)
    lambda_r08 = round(max(25.0, 1.5 * max_fit_r08), 2)
    print(f"  Calibrated 2017-2020 thresholds: lambda_PH_core={lambda_core:.2f}, lambda_PH_R08={lambda_r08:.2f} (persist>={PERSISTENCE_HOURS}h)")

    best_k = bundle["cusum_k"]
    h1_glob_5 = bundle["thresholds"]["Hybrid_H1"][5.0]
    h1_loc_5 = bundle["thresholds"]["Hybrid_H1_Local168h"][5.0]
    h1_glob_10 = bundle["thresholds"]["Hybrid_H1"][10.0]
    h1_loc_10 = bundle["thresholds"]["Hybrid_H1_Local168h"][10.0]
    std_tau_10 = bundle["thresholds"]["Standard_Tier4"][10.0]["tau"]
    loc_tau_10 = bundle["thresholds"]["Local168h_Transit_Tier4"][10.0]["tau"]

    result_rows: list[dict[str, Any]] = []
    tampa_daily_df: pd.DataFrame | None = None

    # Step 2: Evaluate continuously across 2017-2025 for 5 primary stations
    for st_id in fit_data:
        fc_tr = fit_data[st_id]["feats_cln"]
        fc_te = test_data[st_id]["feats_cln"]
        fi_te = test_data[st_id]["feats_inj"]

        fc_all = pd.concat([fc_tr, fc_te], ignore_index=True).sort_values("dt").reset_index(drop=True)
        ph_core, ewma_r02, core_active = _run_ph_channel(fc_all, ref_stats_by_st[st_id], CORE_INDICATORS, PH_DELTA_CORE, lambda_core)
        ph_r08, _, r08_active = _run_ph_channel(fc_all, ref_stats_by_st[st_id], R08_INDICATORS, PH_DELTA_R08, lambda_r08)

        n_tr = len(fc_tr)
        core_te = core_active[n_tr:]

        trig_c = np.flatnonzero(core_active)
        first_core_utc = str(fc_all.loc[trig_c[0], "dt"]) if len(trig_c) > 0 else "NONE"
        last_core_utc = str(fc_all.loc[trig_c[-1], "dt"]) if len(trig_c) > 0 else "NONE"
        trig_r = np.flatnonzero(r08_active)
        first_r08_utc = str(fc_all.loc[trig_r[0], "dt"]) if len(trig_r) > 0 else "NONE"

        val_m = test_data[st_id]["valid_mask"]
        rain_m = test_data[st_id]["rain_mask"]
        st_plumes = [sl for sl in test_plumes if sl["station_id"] == st_id]

        fc_warm = pd.concat([fc_tr.tail(250), fc_te], ignore_index=True)
        fi_warm = pd.concat([fc_tr.tail(250), fi_te], ignore_index=True)
        fc_loc = apply_normalization_variant(fc_warm, "local_168h_baseline").iloc[250:].reset_index(drop=True)
        fi_loc = apply_normalization_variant(fi_warm, "local_168h_baseline").iloc[250:].reset_index(drop=True)

        p_std_c = bundle["clf_std"].predict_proba(fc_te[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_std_i = bundle["clf_std"].predict_proba(fi_te[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_trn_c = bundle["clf_transit"].predict_proba(fc_te[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_trn_i = bundle["clf_transit"].predict_proba(fi_te[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_loc_c = bundle["clf_local_transit"].predict_proba(fc_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_loc_i = bundle["clf_local_transit"].predict_proba(fi_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        s12_c = compute_stage1_stage2_combined_score(fc_te, cusum_k=best_k)
        s12_i = compute_stage1_stage2_combined_score(fi_te, cusum_k=best_k)

        al_std_c = p_std_c >= std_tau_10
        al_std_i = p_std_i >= std_tau_10
        al_loc_ml_c = p_loc_c >= loc_tau_10
        al_loc_ml_i = p_loc_i >= loc_tau_10

        al_h1g5_c = (p_trn_c >= h1_glob_5["tau_ml"]) | (s12_c >= h1_glob_5["tau_phys"])
        al_h1g5_i = (p_trn_i >= h1_glob_5["tau_ml"]) | (s12_i >= h1_glob_5["tau_phys"])
        al_h1l5_c = (p_loc_c >= h1_loc_5["tau_ml"]) | (s12_c >= h1_loc_5["tau_phys"])
        al_h1l5_i = (p_loc_i >= h1_loc_5["tau_ml"]) | (s12_i >= h1_loc_5["tau_phys"])

        al_h1g10_c = (p_trn_c >= h1_glob_10["tau_ml"]) | (s12_c >= h1_glob_10["tau_phys"])
        al_h1g10_i = (p_trn_i >= h1_glob_10["tau_ml"]) | (s12_i >= h1_glob_10["tau_phys"])
        al_h1l10_c = (p_loc_c >= h1_loc_10["tau_ml"]) | (s12_c >= h1_loc_10["tau_phys"])
        al_h1l10_i = (p_loc_i >= h1_loc_10["tau_ml"]) | (s12_i >= h1_loc_10["tau_phys"])

        al_heal_ml_c = np.where(core_te, al_loc_ml_c, al_std_c)
        al_heal_ml_i = np.where(core_te, al_loc_ml_i, al_std_i)
        al_heal_h1_5_c = np.where(core_te, al_h1l5_c, al_h1g5_c)
        al_heal_h1_5_i = np.where(core_te, al_h1l5_i, al_h1g5_i)
        al_heal_h1_10_c = np.where(core_te, al_h1l10_c, al_h1g10_c)
        al_heal_h1_10_i = np.where(core_te, al_h1l10_i, al_h1g10_i)

        m_std = _count_fa_and_det(al_std_c, val_m, rain_m, st_plumes, al_std_i)
        m_h1g10 = _count_fa_and_det(al_h1g10_c, val_m, rain_m, st_plumes, al_h1g10_i)
        m_heal_ml = _count_fa_and_det(al_heal_ml_c, val_m, rain_m, st_plumes, al_heal_ml_i)
        m_heal_h1_5 = _count_fa_and_det(al_heal_h1_5_c, val_m, rain_m, st_plumes, al_heal_h1_5_i)
        m_heal_h1_10 = _count_fa_and_det(al_heal_h1_10_c, val_m, rain_m, st_plumes, al_heal_h1_10_i)

        # LOSO Tampa counterfactual metrics (and daily trace)
        loso_uncal_fa = np.nan
        loso_uncal_det = np.nan
        loso_heal_fa = np.nan
        loso_heal_det = np.nan
        latency_days = np.nan

        if st_id == "fl_tampa":
            p_lg_c = tampa_loso["clf_glob"].predict_proba(fc_te[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
            p_lg_i = tampa_loso["clf_glob"].predict_proba(fi_te[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
            p_ll_c = tampa_loso["clf_loc"].predict_proba(fc_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
            p_ll_i = tampa_loso["clf_loc"].predict_proba(fi_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]

            al_lg_c = p_lg_c >= tampa_loso["tau_glob"]
            al_lg_i = p_lg_i >= tampa_loso["tau_glob"]
            al_ll_c = p_ll_c >= tampa_loso["tau_loc"]
            al_ll_i = p_ll_i >= tampa_loso["tau_loc"]

            al_l_heal_c = np.where(core_te, al_ll_c, al_lg_c)
            al_l_heal_i = np.where(core_te, al_ll_i, al_lg_i)

            m_lg = _count_fa_and_det(al_lg_c, val_m, rain_m, st_plumes, al_lg_i)
            m_lh = _count_fa_and_det(al_l_heal_c, val_m, rain_m, st_plumes, al_l_heal_i)
            loso_uncal_fa, loso_uncal_det = m_lg["fa_per_yr"], m_lg["det_pct"]
            loso_heal_fa, loso_heal_det = m_lh["fa_per_yr"], m_lh["det_pct"]

            if len(trig_c) > 0:
                t_trig = pd.to_datetime(first_core_utc)
                latency_days = round((t_trig - pd.Timestamp("2023-01-01")).total_seconds() / 86400.0, 2)

            # Build Tampa daily timeseries (2021-2025 + 2026)
            panel26_tp, _ = _build_warmed_2026_panel("fl_tampa", weather_source="asos")
            feats26_tp = fe.compute_features_for_series(panel26_tp, "fl_tampa", use_injected=False)
            m26_tp = (feats26_tp["dt"] >= "2026-01-01 00:00:00").to_numpy(dtype=bool)
            feats26_tp_only = feats26_tp.loc[m26_tp].reset_index(drop=True)
            fc_tp_21_26 = pd.concat([fc_all, feats26_tp_only], ignore_index=True).sort_values("dt").reset_index(drop=True)
            ph_tp, ew_tp, act_tp = _run_ph_channel(fc_tp_21_26, ref_stats_by_st["fl_tampa"], CORE_INDICATORS, PH_DELTA_CORE, lambda_core)

            df_tp = pd.DataFrame(
                {
                    "dt": pd.to_datetime(fc_tp_21_26["dt"]),
                    "valid": (fc_tp_21_26["has_radnet_obs"].astype(bool) & fc_tp_21_26["rad_complete_channels"].astype(bool)),
                    "gross_cpm": pd.to_numeric(fc_tp_21_26["gross_cpm"], errors="coerce"),
                    "share_r02": pd.to_numeric(fc_tp_21_26["share_r02"], errors="coerce"),
                    "share_r05": pd.to_numeric(fc_tp_21_26["share_r05"], errors="coerce"),
                    "share_r08": pd.to_numeric(fc_tp_21_26["share_r08"], errors="coerce"),
                    "ph_core_score": ph_tp,
                    "ewma_share_r02_z": ew_tp,
                    "lambda_ph_core": lambda_core,
                    "drift_warning_latched": act_tp.astype(int),
                }
            )
            df_tp["loso_uncal_alarm"] = 0
            df_tp["loso_self_heal_alarm"] = 0
            m_23_25 = (df_tp["dt"] >= "2023-01-01") & (df_tp["dt"] < "2026-01-01")
            df_tp.loc[m_23_25, "loso_uncal_alarm"] = (al_lg_c & val_m).astype(int)
            df_tp.loc[m_23_25, "loso_self_heal_alarm"] = (al_l_heal_c & val_m).astype(int)

            df_tp = df_tp[df_tp["dt"] >= "2021-01-01"].copy()
            df_tp["date"] = df_tp["dt"].dt.floor("D")
            tampa_daily_df = (
                df_tp[df_tp["valid"]]
                .groupby("date")
                .agg(
                    gross_cpm=("gross_cpm", "mean"),
                    share_r02=("share_r02", "mean"),
                    share_r05=("share_r05", "mean"),
                    share_r08=("share_r08", "mean"),
                    ph_core_score=("ph_core_score", "max"),
                    ewma_share_r02_z=("ewma_share_r02_z", "mean"),
                    lambda_ph_core=("lambda_ph_core", "first"),
                    drift_warning_latched=("drift_warning_latched", "max"),
                    loso_uncal_alarm_hours=("loso_uncal_alarm", "sum"),
                    loso_self_heal_alarm_hours=("loso_self_heal_alarm", "sum"),
                )
                .reset_index()
            )
            tampa_daily_df.to_csv("data/processed/gain_drift_tampa_timeseries.csv", index=False)

        result_rows.append(
            {
                "evaluation_period": "2017_2025_Retrospective",
                "station_id": st_id,
                "lambda_ph_core": lambda_core,
                "lambda_ph_r08": lambda_r08,
                "max_ph_core": round(float(ph_core.max()), 2),
                "max_ph_r08": round(float(ph_r08.max()), 2),
                "core_gain_drift_triggered": bool(len(trig_c) > 0),
                "first_core_alert_utc": first_core_utc,
                "last_core_alert_utc": last_core_utc,
                "k40_r08_advisory_triggered": bool(len(trig_r) > 0),
                "first_r08_advisory_utc": first_r08_utc,
                "tampa_latency_days_from_2023_01_01": latency_days,
                "loso_uncal_fa_yr": loso_uncal_fa,
                "loso_uncal_det_pct": loso_uncal_det,
                "loso_self_heal_fa_yr": loso_heal_fa,
                "loso_self_heal_det_pct": loso_heal_det,
                "uncal_std_t4_10fa_yr": m_std["fa_per_yr"],
                "uncal_h1_glob_10fa_yr": m_h1g10["fa_per_yr"],
                "self_heal_local_ml_10fa_yr": m_heal_ml["fa_per_yr"],
                "self_heal_h1_5fa_yr": m_heal_h1_5["fa_per_yr"],
                "self_heal_h1_5fa_det_pct": m_heal_h1_5["det_pct"],
                "self_heal_h1_10fa_yr": m_heal_h1_10["fa_per_yr"],
                "self_heal_h1_10fa_det_pct": m_heal_h1_10["det_pct"],
            }
        )
        print(
            f"  [2017-2025] {st_id:15s} | CoreDrift={str(len(trig_c)>0):5s} ({first_core_utc:19s}) | "
            f"R08Adv={str(len(trig_r)>0):5s} ({first_r08_utc:19s}) | "
            f"SelfHeal_H1@5FA={m_heal_h1_5['fa_per_yr']:5.2f}/yr ({m_heal_h1_5['det_pct']:.1f}%)"
            + (f" | LOSO: {loso_uncal_fa:.2f} -> {loso_heal_fa:.2f} FA/yr ({loso_heal_det:.1f}% det)" if st_id == "fl_tampa" else "")
        )

    # Step 3: Evaluate all 10 active stations on 2026 YTD prospective telemetry
    with open("data/processed/extended_station_dry_baselines_2017_2020.json", "r") as f:
        ext_b = json.load(f)
    for st_id_ext in ext_b:
        df_ext_tr = pd.read_csv(f"data/processed/merged_{st_id_ext}_2017_2025.csv.gz")
        df_ext_tr["dt"] = pd.to_datetime(df_ext_tr["utc_hour"])
        df_ext_tr = df_ext_tr[df_ext_tr["dt"] < "2021-01-01"].copy().reset_index(drop=True)
        df_ext_tr["label"] = "normal"
        df_ext_tr["injection_active"] = False
        f_ext_tr = fe.compute_features_for_series(df_ext_tr, st_id_ext, use_injected=False)
        ref_stats_by_st[st_id_ext] = _compute_dry_indicator_stats(f_ext_tr, end_dt="2021-01-01")

    active_2026 = [st for st in PROSPECTIVE_STATIONS if Path(f"data/processed/merged_{st['id']}_2026_prospective.csv.gz").exists()]
    for st in active_2026:
        st_id = st["id"]
        panel26, df26 = _build_warmed_2026_panel(st_id, weather_source="asos")
        feats26 = fe.compute_features_for_series(panel26, st_id, use_injected=False)
        m26 = (feats26["dt"] >= "2026-01-01 00:00:00").to_numpy(dtype=bool)
        feats26_only = feats26.loc[m26].reset_index(drop=True)

        ph_c26, _, act_c26 = _run_ph_channel(feats26_only, ref_stats_by_st[st_id], CORE_INDICATORS, PH_DELTA_CORE, lambda_core)
        ph_r26, _, act_r26 = _run_ph_channel(feats26_only, ref_stats_by_st[st_id], R08_INDICATORS, PH_DELTA_R08, lambda_r08)

        trig_c26 = np.flatnonzero(act_c26)
        trig_r26 = np.flatnonzero(act_r26)
        first_c26 = str(feats26_only.loc[trig_c26[0], "dt"]) if len(trig_c26) > 0 else "NONE"
        first_r26 = str(feats26_only.loc[trig_r26[0], "dt"]) if len(trig_r26) > 0 else "NONE"

        val_m26 = (df26["has_radnet_obs"] & df26["rad_complete_channels"]).to_numpy(dtype=bool)
        rain_m26 = (df26["precip_1h_mm"].fillna(0.0) > 0.0).to_numpy(dtype=bool)
        feats26_loc = apply_normalization_variant(feats26, "local_168h_baseline").loc[m26].reset_index(drop=True)

        p_std26 = bundle["clf_std"].predict_proba(feats26_only[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_trn26 = bundle["clf_transit"].predict_proba(feats26_only[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        p_loc26 = bundle["clf_local_transit"].predict_proba(feats26_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        s12_26 = compute_stage1_stage2_combined_score(feats26_only, cusum_k=best_k)

        al_std26 = p_std26 >= std_tau_10
        al_loc26 = p_loc26 >= loc_tau_10
        al_h1g5_26 = (p_trn26 >= h1_glob_5["tau_ml"]) | (s12_26 >= h1_glob_5["tau_phys"])
        al_h1l5_26 = (p_loc26 >= h1_loc_5["tau_ml"]) | (s12_26 >= h1_loc_5["tau_phys"])
        al_h1g10_26 = (p_trn26 >= h1_glob_10["tau_ml"]) | (s12_26 >= h1_glob_10["tau_phys"])
        al_h1l10_26 = (p_loc26 >= h1_loc_10["tau_ml"]) | (s12_26 >= h1_loc_10["tau_phys"])

        al_heal_ml26 = np.where(act_c26, al_loc26, al_std26)
        al_heal_h1_5_26 = np.where(act_c26, al_h1l5_26, al_h1g5_26)
        al_heal_h1_10_26 = np.where(act_c26, al_h1l10_26, al_h1g10_26)

        m_std26 = _count_fa_and_det(al_std26, val_m26, rain_m26)
        m_h1g26 = _count_fa_and_det(al_h1g10_26, val_m26, rain_m26)
        m_hml26 = _count_fa_and_det(al_heal_ml26, val_m26, rain_m26)
        m_hh1_5_26 = _count_fa_and_det(al_heal_h1_5_26, val_m26, rain_m26)
        m_hh1_10_26 = _count_fa_and_det(al_heal_h1_10_26, val_m26, rain_m26)

        result_rows.append(
            {
                "evaluation_period": "2026_YTD_Prospective",
                "station_id": st_id,
                "lambda_ph_core": lambda_core,
                "lambda_ph_r08": lambda_r08,
                "max_ph_core": round(float(ph_c26.max()), 2),
                "max_ph_r08": round(float(ph_r26.max()), 2),
                "core_gain_drift_triggered": bool(len(trig_c26) > 0),
                "first_core_alert_utc": first_c26,
                "last_core_alert_utc": str(feats26_only.loc[trig_c26[-1], "dt"]) if len(trig_c26) > 0 else "NONE",
                "k40_r08_advisory_triggered": bool(len(trig_r26) > 0),
                "first_r08_advisory_utc": first_r26,
                "tampa_latency_days_from_2023_01_01": np.nan,
                "loso_uncal_fa_yr": np.nan,
                "loso_uncal_det_pct": np.nan,
                "loso_self_heal_fa_yr": np.nan,
                "loso_self_heal_det_pct": np.nan,
                "uncal_std_t4_10fa_yr": m_std26["fa_per_yr"],
                "uncal_h1_glob_10fa_yr": m_h1g26["fa_per_yr"],
                "self_heal_local_ml_10fa_yr": m_hml26["fa_per_yr"],
                "self_heal_h1_5fa_yr": m_hh1_5_26["fa_per_yr"],
                "self_heal_h1_5fa_det_pct": np.nan,
                "self_heal_h1_10fa_yr": m_hh1_10_26["fa_per_yr"],
                "self_heal_h1_10fa_det_pct": np.nan,
            }
        )
        print(
            f"  [2026 YTD ] {st_id:15s} | CorePH={ph_c26.max():7.1f} Drift={str(len(trig_c26)>0):5s} ({first_c26:19s}) | "
            f"R08PH={ph_r26.max():7.1f} Adv={str(len(trig_r26)>0):5s} | "
            f"UncalStd={m_std26['fa_per_yr']:6.2f} -> SelfHealML={m_hml26['fa_per_yr']:5.2f}, SelfHealH1@10={m_hh1_10_26['fa_per_yr']:5.2f}"
        )

    df_res = pd.DataFrame(result_rows)
    df_res.to_csv("data/processed/gain_drift_monitor_results.csv", index=False)
    return df_res, tampa_daily_df if tampa_daily_df is not None else pd.DataFrame()


if __name__ == "__main__":
    run_gain_drift_monitor()
