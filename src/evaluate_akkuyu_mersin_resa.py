"""
Workstream E: Akkuyu NPP / Mersin (Turkiye RESA) Real Meteorology Stress Test.

Downloads and caches real 2023-2026 hourly meteorology for Akkuyu NPP (36.144N, 33.541E)
and nearest Turkish WMO coastal stations (NOAA GHCNh Mersin TUM00017340 & NOAA ISD
Silifke 17330099999) in `data/raw/akkuyu_mersin/` (chmod 444, SHA-256 hashed in
`data/raw/MANIFEST.sha256`, logged in `data/raw/DATA_LOG.md`).

Cross-validates ERA5 meteorology against WMO Mersin/Silifke observations, synthesizes a
3.89-year (2023-01-01 to 2026-11-23, 34,152 h) Mediterranean coastal NaI(Tl) background
calibrated to coastal Mediterranean San Diego + empirical Table 8 Bateman washout kinetics
driven by REAL Akkuyu hourly precipitation, injects N = 80 Family B 3D Monte Carlo plumes
(S1-S4, including winter Mediterranean convective storm + I-131/Cs-137 releases), and
evaluates completely FROZEN US-trained detectors + Stage 3 NNLS Nuclide Attribution.

Exports:
  - `data/processed/akkuyu_mersin_case_study.csv`
  - `data/processed/akkuyu_mersin_storm_replay.csv`
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from datetime import datetime, timezone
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
from src.download_pilot_data import fetch_to_file, format_size, log_download, update_manifest
from src.generalization_tampa import apply_normalization_variant
from src.merge_radnet_weather import parse_noaa_value
from src.nuclear_physics import (
    CHANNELS,
    DEFAULT_RADON_BASIS,
    compute_channel_dose_response_vector,
    compute_multinuclide_injection_timeseries,
    solve_bateman_washout_ode,
)
from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score, map_plume_to_report_scenario
from src.stage3_nuclide_attribution import (
    SCENARIO_TO_TRUE_CLASS,
    attribute_episode,
    load_family_a_templates,
)
from src.synthetic_injection import classify_snr_bin

RAW_AKKUYU_DIR = PROJECT_ROOT / "data/raw/akkuyu_mersin"
HOURS_PER_YEAR = 8766.0

AKKUYU_LAT = 36.144
AKKUYU_LON = 33.541


def _download_akkuyu_raw(url: str, filename: str, label: str, notes: str) -> Path:
    """Downloads once, then reuses the read-only local copy. Every use is hashed and logged."""
    RAW_AKKUYU_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_AKKUYU_DIR / filename
    rel_key = f"akkuyu_mersin/{filename}"
    if target.exists():
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
    else:
        sha = fetch_to_file(url, target)
    update_manifest(rel_key, sha)
    log_download(label, url, rel_key, sha, format_size(target), notes)
    return target


def _load_akkuyu_and_wmo_weather() -> tuple[pd.DataFrame, dict[str, Any]]:
    retrieval_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    om_url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={AKKUYU_LAT:.3f}&longitude={AKKUYU_LON:.3f}"
        f"&start_date=2023-01-01&end_date=2026-11-23"
        f"&hourly=temperature_2m,dew_point_2m,relative_humidity_2m,pressure_msl,precipitation"
        f"&timezone=UTC"
    )
    om_path = _download_akkuyu_raw(
        om_url,
        "openmeteo_era5_akkuyu_2023_2026.json",
        "Akkuyu NPP, Mersin (Open-Meteo ERA5)",
        f"Open-Meteo ERA5 hourly weather at Akkuyu NPP 36.144N 33.541E (retrieved {retrieval_utc})",
    )
    payload = json.loads(om_path.read_text(encoding="utf-8"))
    h = payload["hourly"]
    df_ak = pd.DataFrame(
        {
            "utc_hour": pd.to_datetime(h["time"]),
            "temp_c": pd.to_numeric(h["temperature_2m"], errors="coerce"),
            "dewpoint_c": pd.to_numeric(h["dew_point_2m"], errors="coerce"),
            "rel_humidity_pct": pd.to_numeric(h["relative_humidity_2m"], errors="coerce"),
            "pressure_hpa": pd.to_numeric(h["pressure_msl"], errors="coerce"),
            "precip_1h_mm": pd.to_numeric(h["precipitation"], errors="coerce"),
        }
    )

    # NOAA GHCNh Mersin (TUM00017340) 2023-2026
    mersin_dfs = []
    for yr in [2023, 2024, 2025, 2026]:
        u = f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/{yr}/psv/GHCNh_TUM00017340_{yr}.psv"
        p = _download_akkuyu_raw(
            u,
            f"ghcnh_mersin_tum00017340_{yr}.psv",
            f"Mersin, TR (NOAA GHCNh TUM00017340)",
            f"NOAA NCEI GHCNh {yr} for Mersin synoptic station (retrieved {retrieval_utc})",
        )
        d = pd.read_csv(
            p, sep="|",
            usecols=lambda c: c in ["DATE", "temperature", "sea_level_pressure", "precipitation_6_hour", "precipitation_24_hour"],
            low_memory=False,
        )
        mersin_dfs.append(d)
    df_mer = pd.concat(mersin_dfs, ignore_index=True)
    df_mer["utc_hour"] = pd.to_datetime(df_mer["DATE"], errors="coerce").dt.round("h")
    df_mer["mer_temp"] = pd.to_numeric(df_mer["temperature"], errors="coerce")
    df_mer["mer_slp"] = pd.to_numeric(df_mer["sea_level_pressure"], errors="coerce")
    df_mer["mer_p24"] = pd.to_numeric(df_mer["precipitation_24_hour"], errors="coerce")
    hr_mer = df_mer.groupby("utc_hour").agg({"mer_temp": "mean", "mer_slp": "mean", "mer_p24": "max"}).reset_index()

    # NOAA ISD Silifke (17330099999) 2023-2025 (nearest coastal WMO station to Akkuyu)
    sil_dfs = []
    for yr in [2023, 2024, 2025]:
        u = f"https://noaa-global-hourly-pds.s3.amazonaws.com/{yr}/17330099999.csv"
        p = _download_akkuyu_raw(
            u,
            f"isd_silifke_17330099999_{yr}.csv",
            "Silifke, Mersin TR (NOAA ISD 17330099999)",
            f"NOAA ISD Global-Hourly {yr} for Silifke nearest coastal WMO site (retrieved {retrieval_utc})",
        )
        d = pd.read_csv(p, usecols=lambda c: c in ["DATE", "TMP", "SLP"], low_memory=False)
        sil_dfs.append(d)
    df_sil = pd.concat(sil_dfs, ignore_index=True)
    df_sil["utc_hour"] = pd.to_datetime(df_sil["DATE"], errors="coerce").dt.round("h")
    df_sil["sil_temp"] = df_sil["TMP"].apply(lambda v: parse_noaa_value(v, "+9999", 10.0))
    df_sil["sil_slp"] = df_sil["SLP"].apply(lambda v: parse_noaa_value(v, "99999", 10.0))
    hr_sil = df_sil.groupby("utc_hour").agg({"sil_temp": "mean", "sil_slp": "mean"}).reset_index()

    chk_mer = df_ak.merge(hr_mer, on="utc_hour", how="inner")
    chk_sil = df_ak.merge(hr_sil, on="utc_hour", how="inner")

    # The Mersin report at 06 UTC covers the 24 hours before it, so ERA5 is summed over the same 24 hours.
    era5_24h = df_ak.set_index("utc_hour")["precip_1h_mm"].rolling(24).sum().rename("era5_p24")
    pairs = hr_mer.set_index("utc_hour")[["mer_p24"]].join(era5_24h, how="inner").dropna()
    r_p24 = round(float(pairs["era5_p24"].corr(pairs["mer_p24"])), 4) if len(pairs) > 10 else np.nan

    wx_meta = {
        "n_hours_2023_2026": int(len(df_ak)),
        "era5_total_precip_mm": round(float(df_ak["precip_1h_mm"].sum()), 1),
        "era5_wet_hours_ge_0p1": int((df_ak["precip_1h_mm"] >= 0.1).sum()),
        "era5_max_1h_mm": round(float(df_ak["precip_1h_mm"].max()), 1),
        "corr_temp_vs_mersin_ghcnh": round(float(chk_mer["temp_c"].corr(chk_mer["mer_temp"])), 4),
        "corr_slp_vs_mersin_ghcnh": round(float(chk_mer["pressure_hpa"].corr(chk_mer["mer_slp"])), 4),
        "corr_temp_vs_silifke_isd": round(float(chk_sil["temp_c"].corr(chk_sil["sil_temp"])), 4),
        "corr_precip24h_vs_mersin_synop": r_p24,
    }
    return df_ak, wx_meta


def _synthesize_mediterranean_background(
    df_wx: pd.DataFrame,
    sd_base: dict[str, Any],
    beta_med: float = 0.25,
    washout_k_cpm: float = 220.0,
    seed: int = 202605,
) -> pd.DataFrame:
    """
    Synthesizes realistic 3.89-year Mediterranean coastal NaI(Tl) gamma background
    driven by REAL Akkuyu hourly precipitation and pressure, grounded in San Diego's
    coastal dry spectrum, Bateman 3-stage radon progeny washout kinetics, 168 h filter
    tape cycles, and Gamma-Poisson overdispersed counting statistics.
    """
    rng = np.random.RandomState(seed)
    n = len(df_wx)
    dt = pd.to_datetime(df_wx["utc_hour"])
    precip = df_wx["precip_1h_mm"].fillna(0.0).to_numpy(dtype=float)
    slp = df_wx["pressure_hpa"].ffill().fillna(1013.2).to_numpy(dtype=float)

    mu_ch = np.asarray(sd_base["channel_mu_dry"], dtype=float)
    s_rn = np.asarray(sd_base.get("radon_washout_basis", DEFAULT_RADON_BASIS), dtype=float)
    s_rn = s_rn / np.sum(s_rn)
    mu_dose_dry = float(sd_base["mu_dose"])
    k_dose_vec = np.asarray(sd_base.get("k_dose_channel", compute_channel_dose_response_vector(0.02359, s_rn)), dtype=float)

    # 1. Slow meteorological + diurnal PBL radon modulation + AR(1) background drift (~3.5% CV)
    hour_utc = dt.dt.hour.to_numpy(dtype=float)
    # Akkuyu local time is UTC+3: morning PBL inversion peak around 06:00 local = 03:00 UTC
    diurnal = 0.022 * np.cos(2.0 * np.pi * (hour_utc - 3.0) / 24.0)
    baro = -0.0025 * (slp - 1013.2)
    ar_noise = np.zeros(n, dtype=float)
    eps = rng.normal(0.0, 0.015, size=n)
    for i in range(1, n):
        ar_noise[i] = 0.88 * ar_noise[i - 1] + eps[i]

    # Weekly 168h filter tape buildup + clean filter reset modulation (~3.5% sawtooth)
    filter_cycle = 0.018 * ((np.arange(n) % 168) / 168.0 - 0.5)
    bg_scale = np.clip(1.0 + diurnal + baro + ar_noise + filter_cycle, 0.88, 1.15)
    bg_ch = bg_scale[:, None] * mu_ch[None, :]

    # 2. Real precipitation-driven 3-stage Bateman radon washout ODE
    ode = solve_bateman_washout_ode(df_wx["precip_1h_mm"], beta=beta_med, memory_hours=6)
    wash_idx = np.nan_to_num(ode["bateman_expected_index"], nan=0.0)
    # Add realistic storm-to-storm radon concentration scatter (lognormal around 1.0)
    storm_mult = np.exp(rng.normal(0.0, 0.18, size=n))
    wash_gross = washout_k_cpm * wash_idx * storm_mult
    # Reset accumulated washout on exact filter tape advance hours
    wash_gross[np.arange(n) % 168 == 0] *= 0.20
    wash_ch = wash_gross[:, None] * s_rn[None, :]

    # 3. Apply realistic Gamma-Poisson counting overdispersion
    mean_ch = np.maximum(1.0, bg_ch + wash_ch)
    gross_obs, ch_obs = apply_counting_noise(mean_ch, rng=rng, include_overdispersion=True)
    dose_obs = mu_dose_dry + np.tensordot(np.maximum(0.0, ch_obs - mu_ch[None, :]), k_dose_vec, axes=([-1], [0]))
    dose_obs = np.maximum(5.0, dose_obs + rng.normal(0.0, 0.8, size=n))

    df_out = df_wx.copy()
    df_out["dt"] = dt
    df_out["station_id"] = "tr_akkuyu_mersin"
    df_out["station_name"] = "Akkuyu NPP / Mersin (RESA)"
    df_out["rad_complete_channels"] = True
    df_out["has_radnet_obs"] = True
    df_out["has_weather_obs"] = True
    df_out["is_raining"] = df_out["precip_1h_mm"] > 0.0
    df_out["gross_cpm"] = np.round(gross_obs, 2)
    df_out["dose_rate_nsvh"] = np.round(dose_obs, 2)
    for k, ch in enumerate(CHANNELS):
        df_out[ch] = np.round(ch_obs[:, k], 2)
    df_out["label"] = "normal"
    df_out["injection_active"] = False
    df_out["injection_id"] = None
    df_out["synthetic_excess_cpm"] = 0.0
    return df_out


def run_akkuyu_mersin_case_study() -> tuple[pd.DataFrame, pd.DataFrame]:
    os.chdir(PROJECT_ROOT)
    print("=== Workstream E: Akkuyu NPP / Mersin (Turkiye RESA) Real Meteorology Stress Test ===")

    with open("data/processed/station_dry_baselines_train_only.json", "r") as f:
        baselines = json.load(f)
    sd_base = baselines["ca_san_diego"]
    fe.STATION_DRY_BASELINES["tr_akkuyu_mersin"] = sd_base

    decay_df = pd.read_csv("data/processed/rain_event_decay_station_summary.csv")
    sd_decay = decay_df[decay_df["station_id"] == "ca_san_diego"].iloc[0]
    beta_sd = float(sd_decay["fitted_scavenging_beta"])

    df_wx, wx_meta = _load_akkuyu_and_wmo_weather()
    print(
        f"  Loaded {wx_meta['n_hours_2023_2026']:,} h Akkuyu ERA5 (2023-2026): "
        f"{wx_meta['era5_total_precip_mm']} mm across {wx_meta['era5_wet_hours_ge_0p1']} wet h, "
        f"max 1h={wx_meta['era5_max_1h_mm']} mm"
    )
    print(
        f"  WMO Cross-Val: Temp r={wx_meta['corr_temp_vs_mersin_ghcnh']} (Mersin GHCNh), "
        f"r={wx_meta['corr_temp_vs_silifke_isd']} (Silifke ISD); "
        f"SLP r={wx_meta['corr_slp_vs_mersin_ghcnh']}; Daily Precip r={wx_meta['corr_precip24h_vs_mersin_synop']}"
    )

    df_clean = _synthesize_mediterranean_background(df_wx, sd_base, beta_med=max(0.25, beta_sd), washout_k_cpm=220.0)
    with open("data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    # Inject N = 80 Family B 3D Monte Carlo synthetic Akkuyu release plumes (20 per S1-S4)
    rng = np.random.RandomState(202607)
    df_inj = df_clean.copy()
    df_inj["inj_gross_cpm"] = df_inj["gross_cpm"].copy()
    df_inj["inj_dose_rate_nsvh"] = df_inj["dose_rate_nsvh"].copy()
    for ch in CHANNELS:
        df_inj[f"inj_{ch}"] = df_inj[ch].copy()

    n = len(df_clean)
    dts = pd.to_datetime(df_clean["dt"])
    precip = df_clean["precip_1h_mm"].fillna(0.0).to_numpy(dtype=float)
    p6 = pd.Series(precip).rolling(6, min_periods=1).sum().to_numpy(dtype=float)
    p24 = pd.Series(precip).rolling(24, min_periods=1).sum().to_numpy(dtype=float)
    sig168 = df_clean["gross_cpm"].rolling(168, min_periods=24).std().ffill().fillna(310.0).to_numpy(dtype=float)
    months = dts.dt.month.to_numpy()

    occupied = np.zeros(n, dtype=bool)
    plumes: list[dict[str, Any]] = []
    shapes = ["linear_ramp", "step", "sigmoidal", "exponential"]

    # Scenario blueprint: 20 plumes per S1..S4 (80 total)
    plan = (
        [("S1_Dry_Single_Nuclide", "dry", sc, "strong") for sc in ["fission_pure_i131", "fission_pure_cs137", "activation_orphan_co60"] * 7][:20]
        + [("S2_Rain_Coincident", "winter_rain", sc, "moderate") for sc in ["fission_reactor_fukushima", "fission_pure_i131", "fission_pure_cs137", "mixed_fission_activation"] * 5][:20]
        + [("S3_Low_Level_Prolonged", "dry", sc, "low") for sc in ["fission_pure_i131", "fission_pure_cs137", "fission_reactor_fukushima", "activation_orphan_co60"] * 5][:20]
        + [("S4_Complex_Reactor_Mix", "dry", sc, "moderate") for sc in ["fission_reactor_fukushima", "mixed_fission_activation"] * 10][:20]
    )

    # Prioritize placing the very first S2 plume on the strongest Mediterranean winter convective storm
    winter_storm_idx = int(np.argmax(np.where(np.isin(months, [11, 12, 1, 2, 3]), p6, 0.0)))
    peak_storm_plume_info: dict[str, Any] | None = None

    for p_i, (s_grp, env_mode, scen, snr_lvl) in enumerate(plan):
        t_pass = int(rng.choice([4, 6, 8, 12]))
        t_ret = int(rng.choice([12, 18, 24]))
        dur = t_pass + t_ret

        if p_i == 20:  # First S2 plume pinned directly onto peak winter convective storm
            s_i = max(250, winter_storm_idx - 2)
            t_pass, t_ret = 6, 18
            dur = 24
        else:
            cands = np.arange(250, n - dur - 24)
            chosen = None
            for s in rng.permutation(cands):
                s_c = int(s)
                e_c = s_c + dur - 1
                if occupied[max(0, s_c - 48): min(n, e_c + 49)].any():
                    continue
                if env_mode == "winter_rain":
                    if (precip[s_c:s_c + t_pass] >= 1.5).any():
                        chosen = s_c
                        break
                else:
                    if precip[s_c:e_c + 1].max() == 0.0 and p24[s_c] == 0.0:
                        chosen = s_c
                        break
            assert chosen is not None, f"Could not place Akkuyu plume {p_i}"
            s_i = chosen

        e_i = s_i + dur - 1
        occupied[s_i:e_i + 1] = True

        bg_sig = max(20.0, float(sig168[s_i]))
        if snr_lvl == "low":
            target_snr = float(rng.uniform(1.6, 2.3))
        elif snr_lvl == "moderate":
            target_snr = float(rng.uniform(3.0, 4.5))
        else:
            target_snr = float(rng.uniform(4.6, 7.5))
        peak_cpm = round(target_snr * bg_sig, 1)

        spec, nuc = sample_derived_spectrum(rng, scen, family="B")
        shape = str(rng.choice(shapes))
        rise_p = float(rng.uniform(1.5, 4.0))
        _, ch_prof = compute_multinuclide_injection_timeseries(
            shape_family=shape, t_passage=t_pass, t_retention=t_ret,
            peak_cpm=peak_cpm, rise_param=rise_p, scenario=scen, spectrum_at_peak=spec,
            f_cs137=nuc["fraction_cs137"], f_i131=nuc["fraction_i131"],
            f_co60=nuc["fraction_co60"], f_cs134=nuc["fraction_cs134"],
        )
        gross_prof, ch_prof = apply_counting_noise(ch_prof, rng=rng, include_overdispersion=True)
        dose_prof = compute_independent_injected_dose_rate(ch_prof, rng=rng)

        plume_id = f"AKK_{p_i + 1:03d}"
        for step_i, idx_p in enumerate(range(s_i, e_i + 1)):
            df_inj.loc[idx_p, "synthetic_excess_cpm"] = float(gross_prof[step_i])
            df_inj.loc[idx_p, "injection_active"] = True
            df_inj.loc[idx_p, "injection_id"] = plume_id
            df_inj.loc[idx_p, "inj_gross_cpm"] += float(gross_prof[step_i])
            df_inj.loc[idx_p, "inj_dose_rate_nsvh"] += float(dose_prof[step_i])
            for ch_k, ch_name in enumerate(CHANNELS):
                df_inj.loc[idx_p, f"inj_{ch_name}"] += float(ch_prof[step_i, ch_k])
            df_inj.loc[idx_p, "label"] = "fission_product"

        pl_rec = {
            "plume_id": plume_id,
            "station_id": "tr_akkuyu_mersin",
            "indices": np.arange(s_i, e_i + 1),
            "dts": dts.iloc[s_i:e_i + 1],
            "start_dt": dts.iloc[s_i],
            "environment": "rain_washout" if env_mode == "winter_rain" else "strictly_dry",
            "scenario": scen,
            "report_scenario_group": s_grp,
            "snr_bin": classify_snr_bin(target_snr),
            "peak_snr_168h": round(target_snr, 3),
            "duration_hours": dur,
        }
        plumes.append(pl_rec)
        if p_i == 20:
            peak_storm_plume_info = pl_rec

    # Compute strictly causal features and skip first 168h warmup for evaluation
    feats_cln = fe.compute_features_for_series(df_clean, "tr_akkuyu_mersin", use_injected=False)
    feats_inj = fe.compute_features_for_series(df_inj, "tr_akkuyu_mersin", use_injected=True)
    feats_cln_loc = apply_normalization_variant(feats_cln, "local_168h_baseline")
    feats_inj_loc = apply_normalization_variant(feats_inj, "local_168h_baseline")

    eval_mask = np.zeros(n, dtype=bool)
    eval_mask[168:] = True
    obs_years = float(eval_mask.sum()) / HOURS_PER_YEAR

    best_k = bundle["cusum_k"]
    th = bundle["thresholds"]

    sc_r3s_c = score_b1a_rolling168h_z(feats_cln)
    sc_r3s_i = score_b1a_rolling168h_z(feats_inj)
    sc_b4c_c = score_b4c_radon_projection_combined(feats_cln)
    sc_b4c_i = score_b4c_radon_projection_combined(feats_inj)
    sc_s12_c = compute_stage1_stage2_combined_score(feats_cln, cusum_k=best_k)
    sc_s12_i = compute_stage1_stage2_combined_score(feats_inj, cusum_k=best_k)
    sc_loc_c = bundle["clf_local_transit"].predict_proba(feats_cln_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
    sc_loc_i = bundle["clf_local_transit"].predict_proba(feats_inj_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]

    detectors = [
        ("B1a_Rolling3sigma", "Rolling 7-Day 3sigma (Z >= 3.0)", sc_r3s_c >= 3.0, sc_r3s_i >= 3.0),
        ("Stage1_B4c_10FA", "Stage 1 (B4c): Spectral Radon Projection (@10 FA)", sc_b4c_c >= th["Stage1_B4c"][10.0]["tau"], sc_b4c_i >= th["Stage1_B4c"][10.0]["tau"]),
        ("Stage1_Stage2_5FA", "Stage 1+2 Combined Physical Rules (@5 FA)", sc_s12_c >= th["Stage1_Stage2_Combined"][5.0]["tau"], sc_s12_i >= th["Stage1_Stage2_Combined"][5.0]["tau"]),
        ("Stage1_Stage2_10FA", "Stage 1+2 Combined Physical Rules (@10 FA)", sc_s12_c >= th["Stage1_Stage2_Combined"][10.0]["tau"], sc_s12_i >= th["Stage1_Stage2_Combined"][10.0]["tau"]),
        ("Local168h_Transit_Tier4_10FA", "Local-168h Transit Tier 4 GBDT (@10 FA)", sc_loc_c >= th["Local168h_Transit_Tier4"][10.0]["tau"], sc_loc_i >= th["Local168h_Transit_Tier4"][10.0]["tau"]),
        ("Hybrid_H1_Local168h_5FA", "Hybrid H1 Local-168h (@5 FA)", (sc_loc_c >= th["Hybrid_H1_Local168h"][5.0]["tau_ml"]) | (sc_s12_c >= th["Hybrid_H1_Local168h"][5.0]["tau_phys"]), (sc_loc_i >= th["Hybrid_H1_Local168h"][5.0]["tau_ml"]) | (sc_s12_i >= th["Hybrid_H1_Local168h"][5.0]["tau_phys"])),
        ("Hybrid_H1_Local168h_10FA", "Hybrid H1 Local-168h (@10 FA)", (sc_loc_c >= th["Hybrid_H1_Local168h"][10.0]["tau_ml"]) | (sc_s12_c >= th["Hybrid_H1_Local168h"][10.0]["tau_phys"]), (sc_loc_i >= th["Hybrid_H1_Local168h"][10.0]["tau_ml"]) | (sc_s12_i >= th["Hybrid_H1_Local168h"][10.0]["tau_phys"])),
    ]

    # Stage 3 attribution setup (frozen Family A templates + Radon gate from Stage 3)
    templates = load_family_a_templates()
    s3_df = pd.read_csv("data/processed/stage3_attribution_metrics.csv")
    llr_gate = float(s3_df["llr_radon_gate"].iloc[0])
    s_rn = np.asarray(sd_base.get("radon_washout_basis", DEFAULT_RADON_BASIS), dtype=float)
    c_cln_mat = df_clean[CHANNELS].to_numpy(dtype=float)
    c_inj_mat = df_inj[[f"inj_{c}" for c in CHANNELS]].to_numpy(dtype=float)
    valid_all = np.ones(n, dtype=bool)

    case_rows: list[dict[str, Any]] = []
    for det_id, det_name, al_c, al_i in detectors:
        is_on = al_c & eval_mask
        prior = np.concatenate([[False], is_on[:-1]])
        ep_fa = int((is_on & (~prior)).sum())
        fa_yr = round(ep_fa / obs_years, 2)
        rain_fa_pct = round(100.0 * float((is_on & (precip > 0.0)).sum()) / max(1, int(is_on.sum())), 1) if is_on.any() else 0.0

        pl_recs = []
        for pl in plumes:
            idx = pl["indices"]
            net = al_i[idx] & (~al_c[idx])
            is_det = bool(net.any())
            delay_h = np.nan
            t1_6h = t2_6h = t1_full = t2_full = False
            if is_det:
                fi = int(np.where(net)[0][0])
                delay_h = float((pl["dts"].iloc[fi] - pl["start_dt"]).total_seconds() / 3600.0)
                if det_id == "Hybrid_H1_Local168h_10FA":
                    true_c = SCENARIO_TO_TRUE_CLASS[pl["scenario"]]
                    act_idx = idx[fi:]
                    r6 = attribute_episode(c_inj_mat, valid_all, act_idx[:6], s_rn, templates, llr_radon_gate=llr_gate)
                    rf = attribute_episode(c_inj_mat, valid_all, act_idx, s_rn, templates, llr_radon_gate=llr_gate)
                    t1_6h = r6["top1_class"] == true_c
                    t2_6h = true_c in (r6["top1_class"], r6["top2_class"])
                    t1_full = rf["top1_class"] == true_c
                    t2_full = true_c in (rf["top1_class"], rf["top2_class"])

            pl_recs.append(
                {
                    "scenario_group": pl["report_scenario_group"],
                    "detected": int(is_det),
                    "det_12h": int(is_det and delay_h <= 12.0),
                    "delay_h": delay_h,
                    "t1_6h": t1_6h,
                    "t2_6h": t2_6h,
                    "t1_full": t1_full,
                    "t2_full": t2_full,
                }
            )
        pdf = pd.DataFrame(pl_recs)

        s3_t1_6 = round(100.0 * float(pdf.loc[pdf["detected"] == 1, "t1_6h"].mean()), 2) if (det_id == "Hybrid_H1_Local168h_10FA" and (pdf["detected"] == 1).any()) else np.nan
        s3_t2_6 = round(100.0 * float(pdf.loc[pdf["detected"] == 1, "t2_6h"].mean()), 2) if (det_id == "Hybrid_H1_Local168h_10FA" and (pdf["detected"] == 1).any()) else np.nan
        s3_t1_f = round(100.0 * float(pdf.loc[pdf["detected"] == 1, "t1_full"].mean()), 2) if (det_id == "Hybrid_H1_Local168h_10FA" and (pdf["detected"] == 1).any()) else np.nan
        s3_t2_f = round(100.0 * float(pdf.loc[pdf["detected"] == 1, "t2_full"].mean()), 2) if (det_id == "Hybrid_H1_Local168h_10FA" and (pdf["detected"] == 1).any()) else np.nan

        for grp_lbl, gdf in [("ALL_POOLED", pdf)] + [(str(k), v) for k, v in pdf.groupby("scenario_group")]:
            case_rows.append(
                {
                    "detector_id": det_id,
                    "detector_name": det_name,
                    "scenario_group": grp_lbl,
                    "n_plumes": len(gdf),
                    "detection_pct": round(100.0 * float(gdf["detected"].mean()), 2),
                    "det_le_12h_pct": round(100.0 * float(gdf["det_12h"].mean()), 2),
                    "median_delay_hours": round(float(gdf["delay_h"].dropna().median()), 2) if gdf["delay_h"].notna().any() else np.nan,
                    "clean_fa_episodes": ep_fa if grp_lbl == "ALL_POOLED" else np.nan,
                    "clean_fa_per_yr": fa_yr if grp_lbl == "ALL_POOLED" else np.nan,
                    "rain_coincident_fa_pct": rain_fa_pct if grp_lbl == "ALL_POOLED" else np.nan,
                    "stage3_first6h_top1_pct": s3_t1_6 if grp_lbl == "ALL_POOLED" else np.nan,
                    "stage3_first6h_top2_pct": s3_t2_6 if grp_lbl == "ALL_POOLED" else np.nan,
                    "stage3_full_top1_pct": s3_t1_f if grp_lbl == "ALL_POOLED" else np.nan,
                    "stage3_full_top2_pct": s3_t2_f if grp_lbl == "ALL_POOLED" else np.nan,
                    **{k: v for k, v in wx_meta.items()},
                }
            )

    df_case = pd.DataFrame(case_rows)
    df_case.to_csv("data/processed/akkuyu_mersin_case_study.csv", index=False)

    # Export 144-hour storm replay window around peak winter convective storm + S2 release
    assert peak_storm_plume_info is not None
    c_start = max(168, int(peak_storm_plume_info["indices"][0]) - 48)
    c_end = min(n, c_start + 144)
    sl_w = slice(c_start, c_end)
    h1_c = (sc_loc_c >= th["Hybrid_H1_Local168h"][10.0]["tau_ml"]) | (sc_s12_c >= th["Hybrid_H1_Local168h"][10.0]["tau_phys"])
    h1_i = (sc_loc_i >= th["Hybrid_H1_Local168h"][10.0]["tau_ml"]) | (sc_s12_i >= th["Hybrid_H1_Local168h"][10.0]["tau_phys"])

    replay_df = pd.DataFrame(
        {
            "utc_hour": dts.iloc[sl_w].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "precip_1h_mm": np.round(precip[sl_w], 2),
            "pressure_hpa": np.round(df_clean["pressure_hpa"].to_numpy(dtype=float)[sl_w], 1),
            "temp_c": np.round(df_clean["temp_c"].to_numpy(dtype=float)[sl_w], 1),
            "clean_gross_cpm": df_clean["gross_cpm"].to_numpy(dtype=float)[sl_w],
            "inj_gross_cpm": df_inj["inj_gross_cpm"].to_numpy(dtype=float)[sl_w],
            "synthetic_excess_cpm": df_inj["synthetic_excess_cpm"].to_numpy(dtype=float)[sl_w],
            "clean_z_168h": np.round(sc_r3s_c[sl_w], 3),
            "inj_z_168h": np.round(sc_r3s_i[sl_w], 3),
            "clean_s12_score": np.round(sc_s12_c[sl_w], 3),
            "inj_s12_score": np.round(sc_s12_i[sl_w], 3),
            "clean_local_t4_prob": np.round(sc_loc_c[sl_w], 4),
            "inj_local_t4_prob": np.round(sc_loc_i[sl_w], 4),
            "clean_rolling_3sigma_alarm": (sc_r3s_c[sl_w] >= 3.0).astype(int),
            "clean_hybrid_h1_alarm": h1_c[sl_w].astype(int),
            "inj_hybrid_h1_alarm": h1_i[sl_w].astype(int),
        }
    )
    for ch_k, ch_name in enumerate(CHANNELS):
        replay_df[f"clean_{ch_name}"] = c_cln_mat[sl_w, ch_k]
        replay_df[f"inj_{ch_name}"] = c_inj_mat[sl_w, ch_k]
    replay_df.to_csv("data/processed/akkuyu_mersin_storm_replay.csv", index=False)

    print("\n=== Akkuyu NPP / Mersin RESA 2023-2026 Stress Test Summary ===")
    pooled = df_case[df_case["scenario_group"] == "ALL_POOLED"]
    print(pooled[["detector_id", "detection_pct", "det_le_12h_pct", "median_delay_hours", "clean_fa_episodes", "clean_fa_per_yr", "stage3_first6h_top1_pct", "stage3_full_top1_pct"]].to_string(index=False))
    return df_case, replay_df


if __name__ == "__main__":
    run_akkuyu_mersin_case_study()
