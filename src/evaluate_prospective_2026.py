"""
Workstream A (Part 2): Prospective Out-of-Time Blind Validation (Full 2026 YTD & Sep 1 - Nov 24, 2026).

Evaluates the COMPLETELY FROZEN 2017-2022 models and calibrated thresholds
(`data/processed/frozen_hybrid_bundle.pkl`, ZERO retraining and ZERO threshold tuning)
on fresh 2026 telemetry across all 10 active stations (~8.38 station-years) collected up
to 2026-11-24:
  1. Clean-background false-alarm rates (episodes, FA/yr, rain-coincident FA %) separately for:
     - Full 2026 YTD (`2026-01-01` to station `max_timestamp_utc`)
     - Post-Freeze Autumn Window (`2026-09-01` to station `max_timestamp_utc`)
     across Primary Active 3 (un-drifted), Primary Active 4 (with Tampa), Extended 6 (zero-shot),
     and All 10 Active stations, plus per-station diagnostics.
  2. Multi-source 2026 weather sensitivity test comparing realized clean FA/yr when driving
     the frozen detectors with IEM ASOS vs. NOAA GHCNh vs. Open-Meteo ERA5 meteorology.
  3. Fresh N = 100 Family B 3D Monte Carlo synthetic plume injections across S1-S4 overlaid
     onto real 2026 background to measure prospective detection rate & median delay.
  4. Catalog of real 2026 rain-washout storms across all 10 stations.

Exports:
  - `data/processed/prospective_2026_summary.csv`
  - `data/processed/prospective_2026_storms.csv`
  - updates `data/processed/prospective_2026_weather_comparison.csv` with weather-source FA/yr columns.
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

import src.feature_engineering as fe
from src.baselines import score_b1a_rolling168h_z, score_b4c_radon_projection_combined
from src.detector_response import (
    apply_counting_noise,
    compute_independent_injected_dose_rate,
    sample_derived_spectrum,
)
from src.download_prospective_2026 import PROSPECTIVE_STATIONS
from src.evaluate_hybrid_cascade import score_h2_averaged
from src.generalization_tampa import apply_normalization_variant
from src.nuclear_physics import CHANNELS, compute_multinuclide_injection_timeseries
from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score, map_plume_to_report_scenario
from src.synthetic_injection import SCENARIOS, classify_snr_bin

HOURS_PER_YEAR = 8766.0
AUTUMN_START = pd.Timestamp("2026-09-01 00:00:00")


def _load_all_baselines() -> dict[str, Any]:
    with open(PROJECT_ROOT / "data/processed/station_dry_baselines_train_only.json", "r") as f:
        b = json.load(f)
    ext_path = PROJECT_ROOT / "data/processed/extended_station_dry_baselines_2017_2020.json"
    if ext_path.exists():
        with open(ext_path, "r") as f:
            b.update(json.load(f))
    fe.STATION_DRY_BASELINES.update(b)
    return b


def _build_warmed_2026_panel(st_id: str, weather_source: str = "asos") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads `merged_{st_id}_2026_prospective.csv.gz` prepended with the last 250 hours of
    Dec 2025 from `merged_{st_id}_2017_2025.csv.gz` on a continuous hourly UTC grid.
    Optionally substitutes `ghcnh` or `era5` weather columns for sensitivity evaluation.
    Returns `(panel_with_warmup, df_2026_only)`.
    """
    p25 = PROJECT_ROOT / f"data/processed/merged_{st_id}_2017_2025.csv.gz"
    p26 = PROJECT_ROOT / f"data/processed/merged_{st_id}_2026_prospective.csv.gz"
    df25 = pd.read_csv(p25)
    df25["dt"] = pd.to_datetime(df25["utc_hour"])
    warm = df25[(df25["dt"] >= "2025-12-21 14:00:00") & (df25["dt"] <= "2025-12-31 23:00:00")].copy()

    df26 = pd.read_csv(p26)
    df26["dt"] = pd.to_datetime(df26["utc_hour"])

    if weather_source == "ghcnh":
        df26["precip_1h_mm"] = df26["precip_1h_ghcnh_mm"]
        df26["temp_c"] = df26["temp_ghcnh_c"]
        df26["dewpoint_c"] = df26["dewpoint_ghcnh_c"]
        df26["rel_humidity_pct"] = df26["rel_humidity_ghcnh_pct"]
        df26["pressure_hpa"] = df26["pressure_ghcnh_hpa"]
    elif weather_source == "era5":
        df26["precip_1h_mm"] = df26["precip_1h_era5_mm"]
        df26["temp_c"] = df26["temp_era5_c"]
        df26["dewpoint_c"] = df26["dewpoint_era5_c"]
        df26["rel_humidity_pct"] = df26["rel_humidity_era5_pct"]
        df26["pressure_hpa"] = df26["pressure_era5_hpa"]

    # Keep common columns and build continuous hourly grid
    keep = [
        "dt", "utc_hour", "rad_complete_channels", "gross_cpm", "dose_rate_nsvh",
        "cpm_r02", "cpm_r03", "cpm_r04", "cpm_r05", "cpm_r06", "cpm_r07", "cpm_r08", "cpm_r09",
        "precip_1h_mm", "pressure_hpa", "temp_c", "dewpoint_c", "rel_humidity_pct",
        "has_radnet_obs", "has_weather_obs", "is_raining", "precip_1h_era5_mm",
    ]
    warm_sub = warm[[c for c in keep if c in warm.columns]].copy()
    if "precip_1h_era5_mm" not in warm_sub.columns:
        warm_sub["precip_1h_era5_mm"] = np.nan
    d26_sub = df26[[c for c in keep if c in df26.columns]].copy()
    if "precip_1h_era5_mm" not in d26_sub.columns:
        d26_sub["precip_1h_era5_mm"] = np.nan
    panel = pd.concat([warm_sub, d26_sub], ignore_index=True).sort_values("dt").drop_duplicates(subset=["dt"])

    full_grid = pd.date_range(panel["dt"].min(), panel["dt"].max(), freq="h")
    panel = pd.DataFrame({"dt": full_grid}).merge(panel, on="dt", how="left")
    panel["utc_hour"] = panel["dt"]
    panel["has_radnet_obs"] = panel["gross_cpm"].notna()
    panel["rad_complete_channels"] = panel["rad_complete_channels"].fillna(False).astype(bool)
    panel["label"] = "normal"
    panel["injection_active"] = False
    panel["injection_id"] = None
    panel["synthetic_excess_cpm"] = 0.0
    panel["station_id"] = st_id

    df26_clean = panel[panel["dt"] >= "2026-01-01 00:00:00"].reset_index(drop=True)
    return panel, df26_clean


def _compute_2026_scores(
    feats_panel: pd.DataFrame,
    bundle: dict[str, Any],
    slice_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Computes raw score arrays on `feats_panel`, then slices to `slice_mask` (2026 only)."""
    feats_loc = apply_normalization_variant(feats_panel, "local_168h_baseline")

    s_r3s = score_b1a_rolling168h_z(feats_panel)[slice_mask]
    s_b4c = score_b4c_radon_projection_combined(feats_panel)[slice_mask]
    s_s12 = compute_stage1_stage2_combined_score(feats_panel, cusum_k=bundle["cusum_k"])[slice_mask]
    s_std = bundle["clf_std"].predict_proba(feats_panel[fe.TIER_4_NUCLEAR_FEATURES])[:, 2][slice_mask]
    s_trn = bundle["clf_transit"].predict_proba(feats_panel[fe.TIER_4_NUCLEAR_FEATURES])[:, 2][slice_mask]
    s_loc = bundle["clf_local_transit"].predict_proba(feats_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2][slice_mask]

    return {
        "r3s": s_r3s,
        "b4c": s_b4c,
        "s12": s_s12,
        "std": s_std,
        "trn": s_trn,
        "loc": s_loc,
        "h2_5": score_h2_averaged(s_trn, s_s12, bundle["thresholds"]["Hybrid_H2"][5.0]),
        "h2_10": score_h2_averaged(s_trn, s_s12, bundle["thresholds"]["Hybrid_H2"][10.0]),
    }


def _detector_alarm_dict(scores: dict[str, np.ndarray], bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    th = bundle["thresholds"]
    return {
        "B1a_Rolling3sigma": scores["r3s"] >= 3.0,
        "Stage1_B4c_10FA": scores["b4c"] >= th["Stage1_B4c"][10.0]["tau"],
        "Stage1_Stage2_5FA": scores["s12"] >= th["Stage1_Stage2_Combined"][5.0]["tau"],
        "Stage1_Stage2_10FA": scores["s12"] >= th["Stage1_Stage2_Combined"][10.0]["tau"],
        "Standard_Tier4_10FA": scores["std"] >= th["Standard_Tier4"][10.0]["tau"],
        "Transit_Tier4_5FA": scores["trn"] >= th["Transit_Tier4"][5.0]["tau"],
        "Transit_Tier4_10FA": scores["trn"] >= th["Transit_Tier4"][10.0]["tau"],
        "Local168h_Transit_Tier4_10FA": scores["loc"] >= th["Local168h_Transit_Tier4"][10.0]["tau"],
        "Hybrid_H1_5FA": (scores["trn"] >= th["Hybrid_H1"][5.0]["tau_ml"]) | (scores["s12"] >= th["Hybrid_H1"][5.0]["tau_phys"]),
        "Hybrid_H1_10FA": (scores["trn"] >= th["Hybrid_H1"][10.0]["tau_ml"]) | (scores["s12"] >= th["Hybrid_H1"][10.0]["tau_phys"]),
        "Hybrid_H1_Local168h_5FA": (scores["loc"] >= th["Hybrid_H1_Local168h"][5.0]["tau_ml"]) | (scores["s12"] >= th["Hybrid_H1_Local168h"][5.0]["tau_phys"]),
        "Hybrid_H1_Local168h_10FA": (scores["loc"] >= th["Hybrid_H1_Local168h"][10.0]["tau_ml"]) | (scores["s12"] >= th["Hybrid_H1_Local168h"][10.0]["tau_phys"]),
        "Hybrid_H2_5FA": scores["h2_5"] >= th["Hybrid_H2"][5.0]["tau_h2"],
        "Hybrid_H2_10FA": scores["h2_10"] >= th["Hybrid_H2"][10.0]["tau_h2"],
    }


def _count_episodes_and_hours(alarm: np.ndarray, valid: np.ndarray, rain: np.ndarray) -> tuple[int, int, int, int]:
    is_on = alarm & valid
    prior = np.concatenate([[False], is_on[:-1]])
    ep = int((is_on & (~prior)).sum())
    hrs = int(is_on.sum())
    rain_hrs = int((is_on & rain).sum())
    obs = int(valid.sum())
    return ep, hrs, rain_hrs, obs


def _generate_2026_synthetic_plumes(
    active_panels: dict[str, dict[str, Any]],
    seed: int = 2026,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """
    Injects N = 100 fresh Family B 3D Monte Carlo synthetic plumes (10 per active station:
    balanced across S1-S4 & 5 scenarios) onto real 2026 background.
    """
    rng = np.random.RandomState(seed)
    inj_panels: dict[str, pd.DataFrame] = {}
    plume_slices: list[dict[str, Any]] = []
    plume_counter = 1

    shapes = ["linear_ramp", "step", "sigmoidal", "exponential"]

    for st_id, pdata in active_panels.items():
        panel = pdata["panel_clean"].copy()
        panel["inj_gross_cpm"] = panel["gross_cpm"].copy()
        panel["inj_dose_rate_nsvh"] = panel["dose_rate_nsvh"].copy()
        for ch in CHANNELS:
            panel[f"inj_{ch}"] = panel[ch].copy()

        dts = pd.to_datetime(panel["dt"])
        valid = (panel["has_radnet_obs"] & panel["rad_complete_channels"]).to_numpy(dtype=bool)
        precip = panel["precip_1h_mm"].fillna(0.0).to_numpy(dtype=float)
        p24 = pd.Series(precip).rolling(24, min_periods=1).sum().to_numpy(dtype=float)
        sig168 = panel["gross_cpm"].rolling(168, min_periods=24).std().ffill().fillna(120.0).to_numpy(dtype=float)

        # Restrict injections strictly to 2026 (after 2026-01-05)
        lo = int(np.flatnonzero(dts >= "2026-01-05 00:00:00")[0])
        hi = len(panel) - 36
        occupied = np.zeros(len(panel), dtype=bool)

        # Target 10 plumes per station: 5 rain-coincident (S2), 5 dry (2 S1, 2 S3 low-SNR, 1 S4)
        targets = [
            ("rain", "fission_pure_i131", "moderate"),
            ("rain", "fission_pure_cs137", "moderate"),
            ("rain", "fission_reactor_fukushima", "moderate"),
            ("rain", "mixed_fission_activation", "strong"),
            ("rain", "activation_orphan_co60", "moderate"),
            ("dry", "fission_pure_i131", "strong"),
            ("dry", "fission_pure_cs137", "moderate"),
            ("dry", "fission_reactor_fukushima", "low"),
            ("dry", "mixed_fission_activation", "low"),
            ("dry", "activation_orphan_co60", "strong"),
        ]

        for env_want, scen, snr_lvl in targets:
            t_pass = int(rng.choice([4, 6, 8, 12]))
            t_ret = int(rng.choice([12, 18, 24]))
            dur = t_pass + t_ret

            cands = np.arange(lo, hi - dur)
            cands = cands[valid[cands]]
            chosen = None
            for s in rng.permutation(cands):
                s_i = int(s)
                e_i = s_i + dur - 1
                if occupied[max(0, s_i - 36): min(len(panel), e_i + 37)].any():
                    continue
                if int((~valid[s_i:e_i + 1]).sum()) > 1:
                    continue
                if env_want == "rain":
                    if (precip[s_i:s_i + t_pass] >= 0.5).any():
                        chosen = s_i
                        break
                else:
                    if precip[s_i:e_i + 1].max() == 0.0 and p24[s_i] == 0.0:
                        chosen = s_i
                        break

            # Fallback if a very dry station (e.g. Phoenix/San Diego) has fewer than 5 discrete rain slots
            if chosen is None:
                for s in rng.permutation(cands):
                    s_i = int(s)
                    e_i = s_i + dur - 1
                    if occupied[max(0, s_i - 36): min(len(panel), e_i + 37)].any():
                        continue
                    if valid[s_i:e_i + 1].all():
                        chosen = s_i
                        env_want = "rain" if precip[s_i:s_i + t_pass].max() > 0 else "dry"
                        break

            assert chosen is not None, f"Could not place plume on {st_id}"
            s_i = chosen
            e_i = s_i + dur - 1
            occupied[s_i:e_i + 1] = True

            bg_sig = max(15.0, float(sig168[s_i]))
            if snr_lvl == "low":
                target_snr = float(rng.uniform(1.4, 2.3))
            elif snr_lvl == "moderate":
                target_snr = float(rng.uniform(2.8, 4.5))
            else:
                target_snr = float(rng.uniform(5.0, 8.0))
            peak_cpm = round(target_snr * bg_sig, 1)

            spec, nuc = sample_derived_spectrum(rng, scen, family="B")
            shape = str(rng.choice(shapes))
            rise_p = float(rng.uniform(1.5, 4.0))
            _, ch_prof = compute_multinuclide_injection_timeseries(
                shape_family=shape,
                t_passage=t_pass,
                t_retention=t_ret,
                peak_cpm=peak_cpm,
                rise_param=rise_p,
                scenario=scen,
                spectrum_at_peak=spec,
                f_cs137=nuc["fraction_cs137"],
                f_i131=nuc["fraction_i131"],
                f_co60=nuc["fraction_co60"],
                f_cs134=nuc["fraction_cs134"],
            )
            gross_prof, ch_prof = apply_counting_noise(ch_prof, rng=rng, include_overdispersion=True)
            dose_prof = compute_independent_injected_dose_rate(ch_prof, rng=rng)

            plume_id = f"PROSP2026_{plume_counter:03d}"
            plume_counter += 1
            for step_i, idx_p in enumerate(range(s_i, e_i + 1)):
                panel.loc[idx_p, "synthetic_excess_cpm"] = float(gross_prof[step_i])
                panel.loc[idx_p, "injection_active"] = True
                panel.loc[idx_p, "injection_id"] = plume_id
                if valid[idx_p]:
                    panel.loc[idx_p, "inj_gross_cpm"] += float(gross_prof[step_i])
                    panel.loc[idx_p, "inj_dose_rate_nsvh"] += float(dose_prof[step_i])
                    for ch_k, ch_name in enumerate(CHANNELS):
                        panel.loc[idx_p, f"inj_{ch_name}"] += float(ch_prof[step_i, ch_k])
                    panel.loc[idx_p, "label"] = "fission_product"

            # Index in 2026-only slice (offset by n_warmup)
            n_warm = pdata["n_warmup"]
            idx_26 = np.arange(s_i, e_i + 1) - n_warm
            idx_26 = idx_26[valid[s_i:e_i + 1]]
            plume_slices.append(
                {
                    "plume_id": plume_id,
                    "station_id": st_id,
                    "indices": idx_26,
                    "dts": dts.iloc[s_i:e_i + 1][valid[s_i:e_i + 1]],
                    "start_dt": dts.iloc[s_i],
                    "environment": "rain_washout" if env_want == "rain" else "strictly_dry",
                    "scenario": scen,
                    "snr_bin": classify_snr_bin(target_snr),
                    "peak_snr_168h": round(target_snr, 3),
                    "duration_hours": dur,
                }
            )

        inj_panels[st_id] = panel

    return inj_panels, plume_slices


def run_prospective_2026_evaluation() -> tuple[pd.DataFrame, pd.DataFrame]:
    os.chdir(PROJECT_ROOT)
    _load_all_baselines()

    with open("data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    print("=== Workstream A (Part 2): Evaluating Frozen 2017-2022 Detectors on Full 2026 Prospective Data ===")
    active_stations = [st for st in PROSPECTIVE_STATIONS if Path(f"data/processed/merged_{st['id']}_2026_prospective.csv.gz").exists()]

    station_cache: dict[str, dict[str, Any]] = {}
    storm_rows: list[dict[str, Any]] = []

    for st in active_stations:
        st_id = st["id"]
        panel, df26 = _build_warmed_2026_panel(st_id, weather_source="asos")
        feats_panel = fe.compute_features_for_series(panel, st_id, use_injected=False)
        m26 = (feats_panel["dt"] >= "2026-01-01 00:00:00").to_numpy(dtype=bool)
        n_warm = int((~m26).sum())

        scores26 = _compute_2026_scores(feats_panel, bundle, m26)
        alarms26 = _detector_alarm_dict(scores26, bundle)

        dt26 = pd.to_datetime(df26["dt"])
        valid26 = (df26["has_radnet_obs"] & df26["rad_complete_channels"]).to_numpy(dtype=bool)
        rain26 = (df26["precip_1h_mm"].fillna(0.0) > 0.0).to_numpy(dtype=bool)

        station_cache[st_id] = {
            "meta": st,
            "panel_clean": panel,
            "df26": df26,
            "dt26": dt26,
            "valid26": valid26,
            "rain26": rain26,
            "n_warmup": n_warm,
            "scores26": scores26,
            "alarms26": alarms26,
        }

        # Log major real 2026 rain-washout storms (precip_6h >= 5 mm & surge >= +15%)
        gross26 = df26["gross_cpm"].to_numpy(dtype=float)
        roll168 = panel["gross_cpm"].rolling(168, min_periods=24).mean().to_numpy(dtype=float)[m26]
        p6 = feats_panel["precip_6h_mm"].fillna(0.0).to_numpy(dtype=float)[m26]
        p6_era5 = df26["precip_1h_era5_mm"].rolling(6, min_periods=1).sum().fillna(0.0).to_numpy(dtype=float)
        surge_pct = 100.0 * (gross26 - roll168) / np.maximum(1.0, roll168)

        cand_idx = np.flatnonzero(valid26 & (p6 >= 5.0) & (surge_pct >= 15.0))
        visited = np.zeros(len(df26), dtype=bool)
        # Greedy non-maximum suppression (24h window) by peak surge
        order = cand_idx[np.argsort(-surge_pct[cand_idx])]
        for idx_p in order:
            if visited[idx_p]:
                continue
            lo_w, hi_w = max(0, idx_p - 12), min(len(df26), idx_p + 13)
            visited[max(0, idx_p - 24): min(len(df26), idx_p + 25)] = True
            t_pk = dt26.iloc[idx_p]
            storm_rows.append(
                {
                    "station_id": st_id,
                    "station_name": st["name"],
                    "role": st["role"],
                    "climate": st["climate"],
                    "peak_utc": str(t_pk),
                    "window_start_utc": str(dt26.iloc[lo_w]),
                    "window_end_utc": str(dt26.iloc[hi_w - 1]),
                    "in_autumn_sep_nov": bool(t_pk >= AUTUMN_START),
                    "precip_6h_asos_mm": round(float(np.max(p6[lo_w:hi_w])), 1),
                    "precip_6h_era5_mm": round(float(np.max(p6_era5[lo_w:hi_w])), 1),
                    "baseline_168h_cpm": round(float(roll168[idx_p]), 1),
                    "peak_gross_cpm": round(float(gross26[idx_p]), 1),
                    "peak_surge_pct": round(float(surge_pct[idx_p]), 1),
                    "peak_z_168h": round(float(scores26["r3s"][idx_p]), 2),
                    "rolling_3sigma_alarm": bool(alarms26["B1a_Rolling3sigma"][lo_w:hi_w].any()),
                    "b4c_10fa_alarm": bool(alarms26["Stage1_B4c_10FA"][lo_w:hi_w].any()),
                    "stage12_10fa_alarm": bool(alarms26["Stage1_Stage2_10FA"][lo_w:hi_w].any()),
                    "hybrid_h1_local_10fa_alarm": bool(alarms26["Hybrid_H1_Local168h_10FA"][lo_w:hi_w].any()),
                }
            )

    df_storms = pd.DataFrame(storm_rows).sort_values(["in_autumn_sep_nov", "peak_surge_pct"], ascending=[False, False]).reset_index(drop=True)
    df_storms.to_csv("data/processed/prospective_2026_storms.csv", index=False)
    print(f"  Logged {len(df_storms)} real 2026 precipitation washout storms ({df_storms['in_autumn_sep_nov'].sum()} in Sep-Nov 2026)")

    # Inject 100 fresh Family B prospective plumes onto 2026 background
    print("  Injecting N=100 fresh Family B synthetic plumes onto real 2026 background...")
    inj_panels, plumes26 = _generate_2026_synthetic_plumes(station_cache, seed=2026)
    inj_alarms_by_st: dict[str, dict[str, np.ndarray]] = {}
    for st_id, p_inj in inj_panels.items():
        feats_inj = fe.compute_features_for_series(p_inj, st_id, use_injected=True)
        m26 = (feats_inj["dt"] >= "2026-01-01 00:00:00").to_numpy(dtype=bool)
        sc_inj = _compute_2026_scores(feats_inj, bundle, m26)
        inj_alarms_by_st[st_id] = _detector_alarm_dict(sc_inj, bundle)

    # Aggregate prospective metrics across cohorts & windows
    det_keys = list(next(iter(station_cache.values()))["alarms26"].keys())
    cohorts = [
        ("Primary_3_Stable", ["al_birmingham", "dc_washington", "ca_san_diego"]),
        ("Primary_4_WithTampa", ["al_birmingham", "dc_washington", "ca_san_diego", "fl_tampa"]),
        ("Extended_6_ZeroShot", ["az_phoenix", "ne_omaha", "hi_honolulu", "ak_anchorage", "la_baton_rouge", "vt_burlington"]),
        ("All_10_Active", [st["id"] for st in active_stations]),
    ]
    windows = [
        ("Full_2026_YTD", lambda dt: np.ones(len(dt), dtype=bool)),
        ("Autumn_Sep_Nov_2026", lambda dt: (dt >= AUTUMN_START).to_numpy(dtype=bool)),
    ]

    summary_rows: list[dict[str, Any]] = []
    for win_name, win_fn in windows:
        for coh_name, st_ids in cohorts:
            for det_id in det_keys:
                tot_ep = tot_hrs = tot_rain_hrs = tot_obs = 0
                for st_id in st_ids:
                    sc = station_cache[st_id]
                    w_m = win_fn(sc["dt26"])
                    ep, hrs, r_hrs, obs = _count_episodes_and_hours(
                        sc["alarms26"][det_id][w_m],
                        sc["valid26"][w_m],
                        sc["rain26"][w_m],
                    )
                    tot_ep += ep
                    tot_hrs += hrs
                    tot_rain_hrs += r_hrs
                    tot_obs += obs

                st_yrs = max(1e-6, tot_obs / HOURS_PER_YEAR)
                # Compute plume detection over cohort's plumes in this window
                pl_sub = [
                    pl for pl in plumes26
                    if pl["station_id"] in st_ids and (win_name == "Full_2026_YTD" or pl["start_dt"] >= AUTUMN_START)
                ]
                det_cnt = det_12h = 0
                delays = []
                for pl in pl_sub:
                    st_id = pl["station_id"]
                    idx = pl["indices"]
                    net = inj_alarms_by_st[st_id][det_id][idx] & (~station_cache[st_id]["alarms26"][det_id][idx])
                    if net.any():
                        det_cnt += 1
                        fi = int(np.where(net)[0][0])
                        dh = float((pl["dts"].iloc[fi] - pl["start_dt"]).total_seconds() / 3600.0)
                        delays.append(dh)
                        if dh <= 12.0:
                            det_12h += 1

                summary_rows.append(
                    {
                        "row_type": "cohort_summary",
                        "window": win_name,
                        "cohort_or_station": coh_name,
                        "detector_id": det_id,
                        "observed_hours": tot_obs,
                        "observed_station_years": round(st_yrs, 4),
                        "clean_false_alarm_episodes": tot_ep,
                        "clean_fa_per_station_year": round(tot_ep / st_yrs, 2),
                        "rain_coincident_fa_pct": round(100.0 * tot_rain_hrs / tot_hrs, 1) if tot_hrs > 0 else 0.0,
                        "n_prospective_plumes": len(pl_sub),
                        "prospective_detection_pct": round(100.0 * det_cnt / len(pl_sub), 2) if pl_sub else np.nan,
                        "prospective_det_le_12h_pct": round(100.0 * det_12h / len(pl_sub), 2) if pl_sub else np.nan,
                        "prospective_median_delay_hrs": round(float(np.median(delays)), 2) if delays else np.nan,
                    }
                )

    # Per-station rows for Full 2026 YTD & Autumn Sep-Nov 2026 on key detectors
    key_st_dets = [
        "B1a_Rolling3sigma",
        "Stage1_B4c_10FA",
        "Stage1_Stage2_10FA",
        "Standard_Tier4_10FA",
        "Local168h_Transit_Tier4_10FA",
        "Hybrid_H1_10FA",
        "Hybrid_H1_Local168h_10FA",
        "Hybrid_H1_Local168h_5FA",
    ]
    for win_name, win_fn in windows:
        for st_id, sc in station_cache.items():
            w_m = win_fn(sc["dt26"])
            for det_id in key_st_dets:
                ep, hrs, r_hrs, obs = _count_episodes_and_hours(
                    sc["alarms26"][det_id][w_m],
                    sc["valid26"][w_m],
                    sc["rain26"][w_m],
                )
                st_yrs = max(1e-6, obs / HOURS_PER_YEAR)
                pl_sub = [
                    pl for pl in plumes26
                    if pl["station_id"] == st_id and (win_name == "Full_2026_YTD" or pl["start_dt"] >= AUTUMN_START)
                ]
                det_cnt = sum(
                    1 for pl in pl_sub
                    if (inj_alarms_by_st[st_id][det_id][pl["indices"]] & (~sc["alarms26"][det_id][pl["indices"]])).any()
                )
                summary_rows.append(
                    {
                        "row_type": "per_station",
                        "window": win_name,
                        "cohort_or_station": st_id,
                        "detector_id": det_id,
                        "observed_hours": obs,
                        "observed_station_years": round(st_yrs, 4),
                        "clean_false_alarm_episodes": ep,
                        "clean_fa_per_station_year": round(ep / st_yrs, 2),
                        "rain_coincident_fa_pct": round(100.0 * r_hrs / hrs, 1) if hrs > 0 else 0.0,
                        "n_prospective_plumes": len(pl_sub),
                        "prospective_detection_pct": round(100.0 * det_cnt / len(pl_sub), 2) if pl_sub else np.nan,
                        "prospective_det_le_12h_pct": np.nan,
                        "prospective_median_delay_hrs": np.nan,
                    }
                )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv("data/processed/prospective_2026_summary.csv", index=False)

    # Multi-source 2026 weather sensitivity on detector FA/yr (on overlapping hours where each source exists)
    print("  Running 3-source weather comparison (ASOS vs GHCNh vs ERA5) on Hybrid_H1_Local168h_10FA...")
    comp_df = pd.read_csv("data/processed/prospective_2026_weather_comparison.csv")
    src_fa_cols: dict[str, dict[str, float]] = {"asos": {}, "ghcnh": {}, "era5": {}}
    src_s12_cols: dict[str, dict[str, float]] = {"asos": {}, "ghcnh": {}, "era5": {}}

    for w_src in ["asos", "ghcnh", "era5"]:
        tot_ep_h1 = tot_ep_s12 = tot_obs_w = 0
        for st in active_stations:
            st_id = st["id"]
            panel_w, df26_w = _build_warmed_2026_panel(st_id, weather_source=w_src)
            feats_w = fe.compute_features_for_series(panel_w, st_id, use_injected=False)
            m26_w = (feats_w["dt"] >= "2026-01-01 00:00:00").to_numpy(dtype=bool)
            sc_w = _compute_2026_scores(feats_w, bundle, m26_w)
            al_w = _detector_alarm_dict(sc_w, bundle)
            val_w = (df26_w["has_radnet_obs"] & df26_w["rad_complete_channels"] & df26_w["temp_c"].notna()).to_numpy(dtype=bool)
            rain_w = (df26_w["precip_1h_mm"].fillna(0.0) > 0.0).to_numpy(dtype=bool)
            ep_h1, _, _, obs_w = _count_episodes_and_hours(al_w["Hybrid_H1_Local168h_10FA"], val_w, rain_w)
            ep_s12, _, _, _ = _count_episodes_and_hours(al_w["Stage1_Stage2_10FA"], val_w, rain_w)
            st_yrs_w = max(1e-6, obs_w / HOURS_PER_YEAR)
            src_fa_cols[w_src][st_id] = round(ep_h1 / st_yrs_w, 2)
            src_s12_cols[w_src][st_id] = round(ep_s12 / st_yrs_w, 2)
            tot_ep_h1 += ep_h1
            tot_ep_s12 += ep_s12
            tot_obs_w += obs_w
        src_fa_cols[w_src]["POOLED_ACTIVE_10"] = round(tot_ep_h1 / max(1e-6, tot_obs_w / HOURS_PER_YEAR), 2)
        src_s12_cols[w_src]["POOLED_ACTIVE_10"] = round(tot_ep_s12 / max(1e-6, tot_obs_w / HOURS_PER_YEAR), 2)

    for w_src in ["asos", "ghcnh", "era5"]:
        comp_df[f"hybrid_h1_local_10fa_yr_{w_src}"] = comp_df["station_id"].map(src_fa_cols[w_src])
        comp_df[f"stage12_10fa_yr_{w_src}"] = comp_df["station_id"].map(src_s12_cols[w_src])
    comp_df.to_csv("data/processed/prospective_2026_weather_comparison.csv", index=False)

    print("\n=== Prospective 2026 Summary (All 10 Active Stations & Primary 3 Stable) ===")
    show = df_summary[
        (df_summary["row_type"] == "cohort_summary")
        & (df_summary["cohort_or_station"].isin(["Primary_3_Stable", "All_10_Active"]))
        & (df_summary["detector_id"].isin([
            "B1a_Rolling3sigma", "Stage1_B4c_10FA", "Stage1_Stage2_10FA",
            "Local168h_Transit_Tier4_10FA", "Hybrid_H1_10FA", "Hybrid_H1_Local168h_10FA", "Hybrid_H1_Local168h_5FA",
        ]))
    ]
    print(show[["window", "cohort_or_station", "detector_id", "observed_station_years", "clean_false_alarm_episodes", "clean_fa_per_station_year", "prospective_detection_pct", "prospective_median_delay_hrs"]].to_string(index=False))

    return df_summary, df_storms


if __name__ == "__main__":
    run_prospective_2026_evaluation()
