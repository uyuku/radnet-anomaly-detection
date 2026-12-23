"""
Exploratory (post hoc) variant of the Stage 1+2 score with adaptive dispersion floors.

STATUS: this variant was designed after the 2026 false alarms at Anchorage, Phoenix,
Baton Rouge and Honolulu had been seen. Its 2026 numbers therefore describe a fit to known
failures and are not a prospective result. The frozen pipeline does not use it, and a fair
test needs data collected after this file was written.

Changes relative to the frozen score:
  1. K-40 spillover compensation: a drop in R08 cancels the matching rise in R07, which is
     what a downward gain shift does to the 1460.8 keV line.
  2. A trailing 336 h dry-hour dispersion floor per channel, taken from hours t-360 to t-24
     that carried no Stage 1 excess. It is computed from the same series that is scored.
  3. CUSUM reset after an outage of 24 h or more, next to the filter-change reset.

Output: data/processed/operational_adaptive_stage12_benchmark.csv
"""

from __future__ import annotations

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

import src.feature_engineering as fe
from src.download_prospective_2026 import PROSPECTIVE_STATIONS
from src.evaluate_baselines import HOURS_PER_YEAR, _prepare_all_station_data
from src.evaluate_prospective_2026 import (
    _build_warmed_2026_panel,
    _count_episodes_and_hours,
    _generate_2026_synthetic_plumes,
    _load_all_baselines,
)
from src.generalization_tampa import apply_normalization_variant
from src.online_gain_drift_monitor import PH_DELTA_CORE, PH_DELTA_R08, _compute_dry_indicator_stats, _run_ph_channel
from src.stage2_nuclear_tests import compute_tabular_cusum_score, map_plume_to_report_scenario

CHANNELS_8 = [f"cpm_r0{i}" for i in range(2, 10)]


def compute_adaptive_stage12_scores(
    panel: pd.DataFrame,
    feats: pd.DataFrame,
    station_id: str,
    cusum_k: float = 0.5,
    use_injected: bool = False,
    dry_indicator_ref: dict[str, tuple[float, float]] | None = None,
) -> dict[str, np.ndarray]:
    """
    Computes Causal Adaptive Stage 1 (B4c_adapt) and Stage 1+2 (S12_adapt) scores
    alongside Page-Hinkley core/R08 drift flags and basis-refresh events.
    """
    n = len(panel)
    st_base = fe.STATION_DRY_BASELINES[station_id.lower()]
    s_rn_static = np.asarray(st_base.get("radon_washout_basis", fe.DEFAULT_RADON_BASIS), dtype=float)
    s_rn_static = np.maximum(1e-6, s_rn_static)
    s_rn_static = s_rn_static / np.sum(s_rn_static)

    ch_mu_dry = np.asarray(st_base.get("channel_mu_dry", st_base["mu"] * s_rn_static), dtype=float)
    ch_sigma_dry = np.maximum(1.0, np.asarray(st_base.get("channel_sigma_dry", st_base["sigma"] * s_rn_static), dtype=float))

    prefix = "inj_" if use_injected else ""
    cols = [f"{prefix}{c}" if f"{prefix}{c}" in panel.columns else c for c in CHANNELS_8]
    c_mat = np.column_stack([panel[c].to_numpy(dtype=float) for c in cols])

    valid = (panel["has_radnet_obs"].astype(bool) & panel["rad_complete_channels"].astype(bool)).to_numpy(dtype=bool)
    p6 = feats["precip_6h_mm"].fillna(0.0).to_numpy(dtype=float)
    z168 = np.nan_to_num(feats["z_score_168h"].to_numpy(dtype=float), nan=0.0)

    # Gap detection (>24h outage triggers post-outage baseline/CUSUM reset)
    outage_reset = np.zeros(n, dtype=bool)
    consec_missing = 0
    for i in range(n):
        if not valid[i]:
            consec_missing += 1
        else:
            if consec_missing >= 24:
                outage_reset[i] = True
            consec_missing = 0

    # Page-Hinkley reference statistics must come from an earlier period than the scored one.
    if dry_indicator_ref is None:
        dry_indicator_ref = _compute_dry_indicator_stats(feats, end_dt="2021-01-01")
    if any(np.isnan(v[0]) or np.isnan(v[1]) for v in dry_indicator_ref.values()):
        raise ValueError(f"{station_id}: no dry-hour reference before 2021; pass dry_indicator_ref")

    ph_core, _, core_latched = _run_ph_channel(feats, dry_indicator_ref, ["share_r02", "share_r05", "ratio_r05_r03"], PH_DELTA_CORE, 100.0)
    ph_r08, _, r08_latched = _run_ph_channel(feats, dry_indicator_ref, ["share_r08"], PH_DELTA_R08, 25.0)
    drift_or_gap_regime = core_latched | r08_latched

    # Causal local-168h channel baselines (identical causal windowing to feature_engineering.py)
    local_means = np.zeros((n, 8), dtype=float)
    local_stds = np.zeros((n, 8), dtype=float)
    for j in range(8):
        s = pd.Series(c_mat[:, j])
        local_means[:, j] = s.rolling(168, min_periods=24).mean().fillna(ch_mu_dry[j]).to_numpy(dtype=float)
        local_stds[:, j] = s.rolling(168, min_periods=24).std().fillna(ch_sigma_dry[j]).clip(lower=1.0).to_numpy(dtype=float)

    # Causal plume-safe lagged [t-360h, t-24h] dry channel dispersion & share tracker
    # The last 24 h and hours with a Stage 1 excess are excluded, so a slow plume does not raise its own floor.
    r03_raw = np.nan_to_num(feats["local_stripped_r03_z"].to_numpy(dtype=float), nan=0.0)
    r05_raw = np.nan_to_num(feats["local_stripped_r05_z"].to_numpy(dtype=float), nan=0.0)
    plume_safe_dry = valid & (p6 == 0.0) & (r03_raw < 2.2) & (r05_raw < 2.2) & (z168 < 2.5)

    sigma_floor = np.tile(ch_sigma_dry, (n, 1))

    # Fast causal rolling estimation over shifted plume-safe dry clean/observed series
    for j in range(8):
        s_dry = pd.Series(np.where(plume_safe_dry, c_mat[:, j], np.nan)).shift(24)
        roll_sd = s_dry.rolling(336, min_periods=48).std().ffill().to_numpy(dtype=float)
        roll_sd = np.nan_to_num(roll_sd, nan=ch_sigma_dry[j])
        # Floor channel dispersion by both frozen dry sigma and observed recent dry sigma
        sigma_floor[:, j] = np.maximum(ch_sigma_dry[j], 0.90 * roll_sd)

    # Also track regime since last outage recovery (>24h gap)
    post_outage_flag = np.zeros(n, dtype=bool)
    seen_outage = False
    for i in range(n):
        if outage_reset[i]:
            seen_outage = True
        post_outage_flag[i] = seen_outage

    # Reported as a diagnostic flag only; the radon basis itself stays fixed.
    has_refreshed_basis = post_outage_flag | drift_or_gap_regime

    # Signed and non-negative local 168h excesses
    delta_c_signed = c_mat - local_means
    delta_c_local = np.maximum(0.0, np.nan_to_num(delta_c_signed, nan=0.0))

    # K-40 1400 keV boundary-spillover compensation:
    # Downward gain shift moves K-40 (1460.8 keV) from R08 (idx=6) into R07 (idx=5) -> anti-correlated (dR08 < 0, dR07 > 0).
    d_r08_signed = np.nan_to_num(delta_c_signed[:, 6], nan=0.0)
    delta_c_comp = delta_c_local.copy()
    delta_c_comp[:, 5] = np.maximum(0.0, delta_c_local[:, 5] + np.minimum(0.0, d_r08_signed))

    eff_stds = np.maximum(local_stds, sigma_floor)

    # Orthogonal spectral radon projection using adapted s_rn(t) & eff_stds(t)
    loc_l2_adapt = np.zeros(n, dtype=float)
    loc_r03_z = np.zeros(n, dtype=float)
    loc_r05_z = np.zeros(n, dtype=float)
    loc_r07_z = np.zeros(n, dtype=float)

    for i in range(n):
        sr = s_rn_static
        d_vec = delta_c_comp[i]
        d_gross = float(np.sum(d_vec))
        alpha = max(0.0, float(np.dot(d_vec, sr) / max(1e-8, float(np.dot(sr, sr)))))
        resid_vec = d_vec - alpha * sr
        loc_l2_adapt[i] = float(np.linalg.norm(resid_vec) / (d_gross + 10.0))

        s_r07_08 = max(1e-6, float(sr[5] + sr[6]))
        s_r02_03 = max(1e-6, float(sr[0] + sr[1]))
        r07_08_loc = d_vec[5] + d_vec[6]
        r02_03_loc = d_vec[0] + d_vec[1]

        loc_r03_z[i] = (d_vec[1] - (sr[1] / s_r07_08) * r07_08_loc) / (eff_stds[i, 1] + 1.0)
        loc_r05_z[i] = (d_vec[3] - (sr[3] / s_r07_08) * r07_08_loc) / (eff_stds[i, 3] + 1.0)
        loc_r07_z[i] = (d_vec[5] - (sr[5] / s_r02_03) * r02_03_loc) / (eff_stds[i, 5] + 1.0)

    loc_l2_3h = pd.Series(loc_l2_adapt).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    r03_3h = pd.Series(loc_r03_z).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    r05_3h = pd.Series(loc_r05_z).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    r07_3h = pd.Series(loc_r07_z).rolling(3, min_periods=1).mean().to_numpy(dtype=float)

    l2_6h = pd.Series(loc_l2_3h).rolling(6, min_periods=1).mean().to_numpy(dtype=float)
    pk_1h = np.maximum.reduce([r03_3h, r05_3h, r07_3h])
    pk_6h = pd.Series(pk_1h).rolling(6, min_periods=1).mean().to_numpy(dtype=float)
    b4c_adapt = 0.5 * l2_6h + 0.5 * np.maximum(0.0, pk_6h)

    wr_6h = np.maximum(0.0, pk_6h)
    pers = np.maximum(0.0, np.nan_to_num(feats["post_rain_persistence_anomaly"].to_numpy(dtype=float), nan=0.0))
    # Also scale persistence anomaly cleanly if sigma_floor increased
    sigma_ratio = np.maximum(1.0, sigma_floor[:, 5] / ch_sigma_dry[5])
    pers_adapt = pers / sigma_ratio

    rst = np.zeros(n, dtype=bool)
    if "filter_drop_detected" in feats.columns:
        rst |= feats["filter_drop_detected"].fillna(False).to_numpy(dtype=bool)
    rst |= outage_reset
    cusum_adapt = compute_tabular_cusum_score(b4c_adapt, k_allowance=cusum_k, reset_mask=rst)
    s12_adapt = 0.50 * b4c_adapt + 0.30 * wr_6h + 0.12 * np.minimum(10.0, cusum_adapt) + 0.08 * np.minimum(5.0, pers_adapt)

    return {
        "b4c_adapt": b4c_adapt,
        "s12_adapt": s12_adapt,
        "core_ph": ph_core,
        "r08_ph": ph_r08,
        "core_latched": core_latched,
        "r08_latched": r08_latched,
        "basis_refreshed": has_refreshed_basis,
        "outage_reset": outage_reset,
        "sigma_floor_r07": sigma_floor[:, 5],
        "r07_comp_excess": delta_c_comp[:, 5],
    }


def run_adaptive_benchmark() -> pd.DataFrame:
    os.chdir(PROJECT_ROOT)
    _load_all_baselines()
    with open(PROJECT_ROOT / "data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    th = bundle["thresholds"]
    tau_s12 = th["Stage1_Stage2_Combined"][10.0]["tau"]
    tau_ml_loc = th["Hybrid_H1_Local168h"][10.0]["tau_ml"]
    tau_phys_loc = th["Hybrid_H1_Local168h"][10.0]["tau_phys"]

    fit_data, _, test_data, _, test_plumes = _prepare_all_station_data()

    # Build train indicator stats from 2017-2020 primary fit fold and extended station clean 2026 baselines fallback
    rows: list[dict[str, Any]] = []

    # 1. Verify zero regression on held-out 2023-2025 primary test set (N = 200 plumes)
    from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score

    names = ("Frozen_H1_Local168h_10FA", "Adaptive_H1_Local168h_10FA", "Frozen_Stage12_10FA", "Adaptive_Stage12_10FA")
    test_cln: dict[str, dict[str, np.ndarray]] = {name: {} for name in names}
    test_inj: dict[str, dict[str, np.ndarray]] = {name: {} for name in names}
    test_valid: dict[str, np.ndarray] = {}
    test_rain: dict[str, np.ndarray] = {}

    for st_id, sd in test_data.items():
        # Need train indicator ref from fit_data[st_id]
        ref_stats = _compute_dry_indicator_stats(fit_data[st_id]["feats_cln"], end_dt="2021-01-01")
        cm = sd["calendar_mask"]
        vm = sd["valid_mask"]
        test_valid[st_id] = vm
        p_col = "precip_1h_mm" if "precip_1h_mm" in sd["feats_cln"].columns else "precip_1h"
        test_rain[st_id] = sd["feats_cln"].loc[cm, p_col].fillna(0.0).to_numpy(dtype=float) >= 0.1

        # Clean test
        f_cln_all = sd["feats_cln"]
        f_loc_cln = apply_normalization_variant(f_cln_all, "local_168h_baseline")
        ml_cln = bundle["clf_local_transit"].predict_proba(f_loc_cln[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        s12_cln_fr = compute_stage1_stage2_combined_score(f_cln_all, cusum_k=bundle["cusum_k"])
        ad_cln = compute_adaptive_stage12_scores(
            _panel_from_test_struct(st_id, sd, use_inj=False),
            f_cln_all,
            st_id,
            cusum_k=bundle["cusum_k"],
            use_injected=False,
            dry_indicator_ref=ref_stats,
        )["s12_adapt"]
        clean_alarms = (
            (ml_cln >= tau_ml_loc) | (s12_cln_fr >= tau_phys_loc),
            (ml_cln >= tau_ml_loc) | (ad_cln >= tau_phys_loc),
            s12_cln_fr >= tau_s12,
            ad_cln >= tau_s12,
        )
        for name, alarm in zip(names, clean_alarms):
            test_cln[name][st_id] = alarm[cm]

        # Injected test
        f_inj_all = sd["feats_inj"]
        f_loc_inj = apply_normalization_variant(f_inj_all, "local_168h_baseline")
        ml_inj = bundle["clf_local_transit"].predict_proba(f_loc_inj[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        s12_inj_fr = compute_stage1_stage2_combined_score(f_inj_all, cusum_k=bundle["cusum_k"])
        ad_inj = compute_adaptive_stage12_scores(
            _panel_from_test_struct(st_id, sd, use_inj=True),
            f_inj_all,
            st_id,
            cusum_k=bundle["cusum_k"],
            use_injected=True,
            dry_indicator_ref=ref_stats,
        )["s12_adapt"]
        # Paired detection: the alarm must be absent from the same hour without the plume.
        plume_alarms = (
            (ml_inj >= tau_ml_loc) | (s12_inj_fr >= tau_phys_loc),
            (ml_inj >= tau_ml_loc) | (ad_inj >= tau_phys_loc),
            s12_inj_fr >= tau_s12,
            ad_inj >= tau_s12,
        )
        for name, alarm, clean in zip(names, plume_alarms, clean_alarms):
            test_inj[name][st_id] = alarm & ~clean

    for variant_name in names:
        cln_map, inj_map = test_cln[variant_name], test_inj[variant_name]
        tot_ep, tot_obs = 0, 0
        for st_id in test_data:
            ep, _, _, obs = _count_episodes_and_hours(cln_map[st_id], test_valid[st_id], test_rain[st_id])
            tot_ep += ep
            tot_obs += obs
        fa_yr = tot_ep / (tot_obs / HOURS_PER_YEAR)
        det_all = sum(bool(np.any(inj_map[pl["station_id"]][pl["indices"]])) for pl in test_plumes)
        co60_pl = [pl for pl in test_plumes if pl["scenario"] == "activation_orphan_co60"]
        det_co60 = sum(bool(np.any(inj_map[pl["station_id"]][pl["indices"]])) for pl in co60_pl)
        rows.append({
            "benchmark": "2023_2025_Primary_Test",
            "station_or_cohort": "POOLED_5_PRIMARY",
            "variant": variant_name,
            "observed_station_years": round(tot_obs / HOURS_PER_YEAR, 4),
            "clean_fa_episodes": tot_ep,
            "clean_fa_per_yr": round(fa_yr, 2),
            "n_plumes": len(test_plumes),
            "detection_pct": round(100.0 * det_all / len(test_plumes), 2),
            "co60_detection_pct": round(100.0 * det_co60 / max(1, len(co60_pl)), 2),
        })

    # 2. Full 2026 YTD across all 10 active stations + N = 100 2026 Family B plumes
    from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score

    active_panels: dict[str, dict[str, Any]] = {}
    dry_refs: dict[str, dict[str, tuple[float, float]]] = {}
    for st in PROSPECTIVE_STATIONS:
        st_id = st["id"]
        if st_id == "tx_dallas":
            continue
        panel_clean, _ = _build_warmed_2026_panel(st_id, "asos")
        feats_clean = fe.compute_features_for_series(panel_clean, station_id=st_id, use_injected=False)
        m26 = (panel_clean["dt"] >= "2026-01-01 00:00:00").to_numpy(dtype=bool)
        if st_id in fit_data:
            ref_stats = _compute_dry_indicator_stats(fit_data[st_id]["feats_cln"], end_dt="2021-01-01")
        else:
            p25 = pd.read_csv(PROJECT_ROOT / f"data/processed/merged_{st_id}_2017_2025.csv.gz")
            p25["dt"] = pd.to_datetime(p25["utc_hour"])
            sub20 = p25[p25["dt"] < "2021-01-01"].copy()
            sub20["label"] = "normal"
            sub20["injection_active"] = False
            sub20["has_radnet_obs"] = sub20["gross_cpm"].notna()
            sub20["rad_complete_channels"] = sub20["rad_complete_channels"].fillna(False).astype(bool)
            grid = pd.date_range(sub20["dt"].min(), sub20["dt"].max(), freq="h")
            sub20 = pd.DataFrame({"dt": grid}).merge(sub20, on="dt", how="left")
            sub20["utc_hour"] = sub20["dt"]
            sub20["has_radnet_obs"] = sub20["gross_cpm"].notna()
            sub20["rad_complete_channels"] = sub20["rad_complete_channels"].fillna(False).astype(bool)
            sub20["label"] = "normal"
            sub20["injection_active"] = False
            f20 = fe.compute_features_for_series(sub20, station_id=st_id, use_injected=False)
            ref_stats = _compute_dry_indicator_stats(f20, end_dt="2021-01-01")
        dry_refs[st_id] = ref_stats

        f_loc = apply_normalization_variant(feats_clean, "local_168h_baseline")
        ml_26 = bundle["clf_local_transit"].predict_proba(f_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2][m26]
        s12_fr = compute_stage1_stage2_combined_score(feats_clean, cusum_k=bundle["cusum_k"])[m26]
        ad_res = compute_adaptive_stage12_scores(
            panel_clean, feats_clean, st_id, cusum_k=bundle["cusum_k"], use_injected=False, dry_indicator_ref=ref_stats
        )
        s12_ad = ad_res["s12_adapt"][m26]
        b4c_ad = ad_res["b4c_adapt"][m26]

        valid_26 = (panel_clean.loc[m26, "has_radnet_obs"] & panel_clean.loc[m26, "rad_complete_channels"]).to_numpy(dtype=bool)
        rain_26 = panel_clean.loc[m26, "precip_1h_mm"].fillna(0.0).to_numpy(dtype=float) >= 0.1

        active_panels[st_id] = {
            "panel_clean": panel_clean,
            "feats_clean": feats_clean,
            "m26": m26,
            "n_warmup": int((~m26).sum()),
            "valid_26": valid_26,
            "rain_26": rain_26,
            "alarms_cln": {
                "Frozen_Stage12_10FA": s12_fr >= tau_s12,
                "Adaptive_Stage12_10FA": s12_ad >= tau_s12,
                "Frozen_H1_Local168h_10FA": (ml_26 >= tau_ml_loc) | (s12_fr >= tau_phys_loc),
                "Adaptive_H1_Local168h_10FA": (ml_26 >= tau_ml_loc) | (s12_ad >= tau_phys_loc),
            },
        }

    inj_panels, plumes_26 = _generate_2026_synthetic_plumes(active_panels, seed=2026)
    alarms_inj_26: dict[str, dict[str, np.ndarray]] = {}
    for st_id, p_inj in inj_panels.items():
        m26 = active_panels[st_id]["m26"]
        f_inj = fe.compute_features_for_series(p_inj, station_id=st_id, use_injected=True)
        f_loc_inj = apply_normalization_variant(f_inj, "local_168h_baseline")
        ml_i = bundle["clf_local_transit"].predict_proba(f_loc_inj[fe.TIER_4_NUCLEAR_FEATURES])[:, 2][m26]
        s12_i_fr = compute_stage1_stage2_combined_score(f_inj, cusum_k=bundle["cusum_k"])[m26]
        s12_i_ad = compute_adaptive_stage12_scores(
            p_inj, f_inj, st_id, cusum_k=bundle["cusum_k"], use_injected=True, dry_indicator_ref=dry_refs[st_id]
        )["s12_adapt"][m26]
        alarms_inj_26[st_id] = {
            "Frozen_Stage12_10FA": s12_i_fr >= tau_s12,
            "Adaptive_Stage12_10FA": s12_i_ad >= tau_s12,
            "Frozen_H1_Local168h_10FA": (ml_i >= tau_ml_loc) | (s12_i_fr >= tau_phys_loc),
            "Adaptive_H1_Local168h_10FA": (ml_i >= tau_ml_loc) | (s12_i_ad >= tau_phys_loc),
        }
        for variant, clean_alarm in active_panels[st_id]["alarms_cln"].items():
            alarms_inj_26[st_id][variant] = alarms_inj_26[st_id][variant] & ~clean_alarm

    variants = [
        "Frozen_Stage12_10FA",
        "Adaptive_Stage12_10FA",
        "Frozen_H1_Local168h_10FA",
        "Adaptive_H1_Local168h_10FA",
    ]
    for st_id, pdata in active_panels.items():
        st_plumes = [pl for pl in plumes_26 if pl["station_id"] == st_id]
        for v in variants:
            ep, _, _, obs = _count_episodes_and_hours(pdata["alarms_cln"][v], pdata["valid_26"], pdata["rain_26"])
            det = sum(bool(np.any(alarms_inj_26[st_id][v][pl["indices"]])) for pl in st_plumes)
            rows.append({
                "benchmark": "2026_YTD_Per_Station",
                "station_or_cohort": st_id,
                "variant": v,
                "observed_station_years": round(obs / HOURS_PER_YEAR, 4),
                "clean_fa_episodes": ep,
                "clean_fa_per_yr": round(ep / (obs / HOURS_PER_YEAR), 2),
                "n_plumes": len(st_plumes),
                "detection_pct": round(100.0 * det / len(st_plumes), 2),
                "co60_detection_pct": np.nan,
            })

    for v in variants:
        tot_ep, tot_obs = 0, 0
        for st_id, pdata in active_panels.items():
            ep, _, _, obs = _count_episodes_and_hours(pdata["alarms_cln"][v], pdata["valid_26"], pdata["rain_26"])
            tot_ep += ep
            tot_obs += obs
        det = sum(bool(np.any(alarms_inj_26[pl["station_id"]][v][pl["indices"]])) for pl in plumes_26)
        rows.append({
            "benchmark": "2026_YTD_Pooled",
            "station_or_cohort": "All_10_Active",
            "variant": v,
            "observed_station_years": round(tot_obs / HOURS_PER_YEAR, 4),
            "clean_fa_episodes": tot_ep,
            "clean_fa_per_yr": round(tot_ep / (tot_obs / HOURS_PER_YEAR), 2),
            "n_plumes": len(plumes_26),
            "detection_pct": round(100.0 * det / len(plumes_26), 2),
            "co60_detection_pct": np.nan,
        })

    out_df = pd.DataFrame(rows)
    out_df["analysis_status"] = "post hoc, exploratory"
    out_path = PROJECT_ROOT / "data/processed/operational_adaptive_stage12_benchmark.csv"
    out_df.to_csv(out_path, index=False)
    print("\n=== Adaptive Stage 1+2 Operational Benchmark ===")
    print(out_df[out_df["benchmark"].isin(["2023_2025_Primary_Test", "2026_YTD_Pooled"])].to_string(index=False))
    print("\n=== Key Problem Stations (Anchorage, Phoenix, Baton Rouge, Honolulu) ===")
    prob_sub = out_df[out_df["station_or_cohort"].isin(["ak_anchorage", "az_phoenix", "la_baton_rouge", "hi_honolulu"])]
    print(prob_sub.to_string(index=False))
    return out_df


def _panel_from_test_struct(st_id: str, sd: dict[str, Any], use_inj: bool) -> pd.DataFrame:
    """Reconstructs panel DataFrame aligned with feats_cln/feats_inj using exact inverse of z_score_global_dry & channel shares."""
    df_src = sd["feats_inj"] if use_inj else sd["feats_cln"]
    st_base = fe.STATION_DRY_BASELINES[st_id.lower()]
    mu, sigma = float(st_base["mu"]), float(st_base["sigma"])
    gross = (df_src["z_score_global_dry"].to_numpy(dtype=float) * sigma) + mu

    panel = pd.DataFrame({"dt": pd.to_datetime(df_src["dt"])})
    panel["utc_hour"] = panel["dt"]
    panel["has_radnet_obs"] = df_src["has_radnet_obs"].astype(bool).to_numpy()
    panel["rad_complete_channels"] = df_src["rad_complete_channels"].astype(bool).to_numpy()
    panel["gross_cpm"] = np.where(panel["has_radnet_obs"], gross, np.nan)
    for k in range(2, 10):
        sh = df_src[f"share_r0{k}"].to_numpy(dtype=float)
        col_val = np.where(panel["has_radnet_obs"], sh * gross, np.nan)
        panel[f"cpm_r0{k}"] = col_val
        if use_inj:
            panel[f"inj_cpm_r0{k}"] = col_val
    return panel


if __name__ == "__main__":
    run_adaptive_benchmark()
