"""
Exports five replay scenarios for the dashboard to `dashboard/replay_data.json` and
`dashboard/replay_data.js` (the second file lets the page open from disk without a server).

  1. Birmingham storm, 28 April to 2 May 2023 (measured data)
  2. Rain-coincident simulated reactor plume on measured test background; the plume with the
     most rain during its release is used, whatever the detector scores are
  3. Tampa gain drift, July 2022 to December 2023 (measured data, daily means)
  4. Omaha storm, 29 September to 3 October 2026 (measured data, frozen models)
  5. Akkuyu / Mersin storm (ERA5 weather, synthetic background, simulated release)

Every number in the titles and subtitles is computed here from the exported frames.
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
from src.evaluate_baselines import STATIONS, _prepare_all_station_data
from src.evaluate_prospective_2026 import _build_warmed_2026_panel, _load_all_baselines
from src.generalization_tampa import apply_normalization_variant
from src.nuclear_physics import CHANNELS, DEFAULT_RADON_BASIS
from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score, map_plume_to_report_scenario
from src.stage3_nuclide_attribution import attribute_episode, load_family_a_templates

CHANNEL_LABELS = ["R02\n101-200", "R03\n201-400", "R04\n401-600", "R05\n601-800", "R06\n801-1000", "R07\n1001-1400", "R08\n1401-1800", "R09\n1801-2200"]


def _num(value: Any, digits: int) -> float | None:
    """Rounded float, or None when the value is missing."""
    return round(float(value), digits) if pd.notna(value) and np.isfinite(value) else None


def _alarm_text(frames: list[dict[str, Any]]) -> str:
    n_r3, n_s12, n_hyb = (sum(bool(f[k]) for f in frames) for k in ("r3_alarm", "s12_alarm", "hybrid_alarm"))
    return f"Hours in alarm: rolling 3-sigma {n_r3}, Stage 1+2 {n_s12}, Hybrid H1 {n_hyb} (of {len(frames)})."


def _storm_text(frames: list[dict[str, Any]]) -> str:
    rain = [f["precip_1h_mm"] or 0.0 for f in frames]
    surge = max(100.0 * (f["gross_cpm"] / f["baseline_cpm"] - 1.0) for f in frames if f["gross_cpm"] and f["baseline_cpm"])
    return f"Peak rain {max(rain):.1f} mm/h, {sum(rain):.1f} mm in total; peak count rate {surge:+.0f}% against the 168 h mean."


def _pack_hourly_frames(
    df_feats: pd.DataFrame,
    c_mat: np.ndarray,
    valid_mask: np.ndarray,
    s_rn: np.ndarray,
    templates: dict[str, Any],
    llr_gate: float,
    bundle: dict[str, Any],
    start_ts: str,
    end_ts: str,
    extra_precip_era5: np.ndarray | None = None,
    clean_gross_ref: np.ndarray | None = None,
    use_local_ml: bool = True,
) -> list[dict[str, Any]]:
    dts = pd.to_datetime(df_feats["dt"])
    w_idx = np.flatnonzero((dts >= start_ts) & (dts <= end_ts))

    best_k = bundle["cusum_k"]
    th = bundle["thresholds"]
    tau_s12 = float(th["Stage1_Stage2_Combined"][10.0]["tau"])
    h1_cfg = th["Hybrid_H1_Local168h"][10.0] if use_local_ml else th["Hybrid_H1"][10.0]

    feats_loc = apply_normalization_variant(df_feats, "local_168h_baseline") if use_local_ml else df_feats
    clf = bundle["clf_local_transit"] if use_local_ml else bundle["clf_transit"]

    z_arr = score_b1a_rolling168h_z(df_feats)
    b4c_arr = score_b4c_radon_projection_combined(df_feats)
    s12_arr = compute_stage1_stage2_combined_score(df_feats, cusum_k=best_k)
    ml_arr = clf.predict_proba(feats_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]

    gross_arr = np.where(valid_mask, np.sum(c_mat, axis=1), np.nan)
    gross_series = pd.Series(gross_arr)
    roll168_mean = gross_series.rolling(168, min_periods=24).mean().to_numpy(dtype=float)

    s_rn_norm = np.maximum(1e-6, np.asarray(s_rn, dtype=float))
    s_rn_norm /= np.sum(s_rn_norm)

    frames: list[dict[str, Any]] = []
    for idx in w_idx:
        # Causal 168h baseline spectrum prior to frame (or pre-window median)
        pre_lo = max(0, idx - 168)
        pre_v = valid_mask[pre_lo:idx]
        if np.sum(pre_v) >= 24:
            c_base = np.quantile(c_mat[pre_lo:idx][pre_v], 0.45, axis=0)
        else:
            raise ValueError(f"Fewer than 24 valid hours before {dts.iloc[idx]}")

        cur_c = c_mat[idx] if valid_mask[idx] else c_base
        delta_c = np.maximum(0.0, cur_c - c_base)
        tot_exc = float(np.sum(delta_c))
        radon_scaled = tot_exc * s_rn_norm

        # 3-hour causal attribution window up to `idx`
        win_idx = np.arange(max(0, idx - 2), idx + 1)
        attr = attribute_episode(c_mat, valid_mask, win_idx, s_rn_norm, templates, llr_radon_gate=llr_gate)

        r3_on = bool(z_arr[idx] >= 3.0 and valid_mask[idx])
        s12_on = bool(s12_arr[idx] >= tau_s12 and valid_mask[idx])
        hyb_on = bool(((ml_arr[idx] >= h1_cfg["tau_ml"]) or (s12_arr[idx] >= h1_cfg["tau_phys"])) and valid_mask[idx])

        fr: dict[str, Any] = {
            "t": dts.iloc[idx].strftime("%Y-%m-%d %H:%M UTC"),
            "gross_cpm": _num(gross_series.iloc[idx], 1),
            "baseline_cpm": _num(roll168_mean[idx], 1),
            "precip_1h_mm": _num(df_feats["precip_1h_mm"].iloc[idx], 2),
            "z_168h": round(float(z_arr[idx]), 2),
            "b4c_score": round(float(b4c_arr[idx]), 3),
            "s12_score": round(float(s12_arr[idx]), 3),
            "ml_prob": round(float(ml_arr[idx]), 4),
            "r3_alarm": r3_on,
            "s12_alarm": s12_on,
            "hybrid_alarm": hyb_on,
            "drift_status": "NORMAL",
            "excess_channels": [round(float(x), 1) for x in delta_c],
            "radon_basis_scaled": [round(float(x), 1) for x in radon_scaled],
            "attr_top1": attr["top1_class"],
            "attr_probs": attr["probs"],
            "attr_elem": attr["elemental_fractions"],
            "max_llr": attr["max_llr"],
        }
        if extra_precip_era5 is not None:
            fr["precip_era5_mm"] = _num(extra_precip_era5[idx], 2)
        if clean_gross_ref is not None:
            fr["clean_gross_cpm"] = _num(clean_gross_ref[idx], 1)
        frames.append(fr)
    return frames


def export_all_replays() -> dict[str, Any]:
    os.chdir(PROJECT_ROOT)
    print("=== Exporting five replay scenarios for the dashboard ===")
    all_baselines = _load_all_baselines()

    with open("data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    templates = load_family_a_templates()
    s3_df = pd.read_csv("data/processed/stage3_attribution_metrics.csv")
    llr_gate = float(s3_df["llr_radon_gate"].iloc[0])

    fit_data, _, test_data, _, test_plumes = _prepare_all_station_data()
    th = bundle["thresholds"]

    # Scenario 1: Birmingham Apr 28 - May 2, 2023 Convective Storm (clean test)
    bhm_fc = test_data["al_birmingham"]["feats_cln"].copy()
    bhm_cmat = bhm_fc[CHANNELS].to_numpy(dtype=float)
    bhm_vm = test_data["al_birmingham"]["valid_mask"]
    bhm_srn = np.asarray(all_baselines["al_birmingham"]["radon_washout_basis"], dtype=float)
    s1_frames = _pack_hourly_frames(
        bhm_fc, bhm_cmat, bhm_vm, bhm_srn, templates, llr_gate, bundle,
        "2023-04-28 00:00:00", "2023-05-02 23:00:00",
    )

    # Scenario 2: rain-coincident reactor plume with the most rain during its release
    def _plume_rain(pl: dict[str, Any]) -> float:
        rain = test_data[pl["station_id"]]["feats_cln"]["precip_1h_mm"].to_numpy(dtype=float)
        return float(np.nansum(rain[pl["indices"]]))

    s2_plumes = [
        pl for pl in test_plumes
        if map_plume_to_report_scenario(pl).startswith("S2") and pl["scenario"] == "fission_reactor_fukushima"
    ]
    s2_pl = max(s2_plumes, key=_plume_rain)
    s2_st = s2_pl["station_id"]
    s2_fi = test_data[s2_st]["feats_inj"].copy()
    s2_start, s2_end = pd.Timestamp(s2_pl["dts"].iloc[0]), pd.Timestamp(s2_pl["dts"].iloc[-1])
    s2_frames = _pack_hourly_frames(
        s2_fi, s2_fi[[f"inj_{c}" for c in CHANNELS]].to_numpy(dtype=float), test_data[s2_st]["valid_mask"],
        np.asarray(all_baselines[s2_st]["radon_washout_basis"], dtype=float), templates, llr_gate, bundle,
        str(s2_start - pd.Timedelta(hours=36)), str(s2_end + pd.Timedelta(hours=24)),
        clean_gross_ref=test_data[s2_st]["feats_cln"]["gross_cpm"].to_numpy(dtype=float),
    )
    in_release = [f for f in s2_frames if s2_start <= pd.Timestamp(f["t"][:16]) <= s2_end]
    s2_top = [f["attr_top1"] for f in in_release if f["hybrid_alarm"]]
    s2_first = next((f for f in in_release if f["hybrid_alarm"]), None)
    s2_delay = (pd.Timestamp(s2_first["t"][:16]) - s2_start).total_seconds() / 3600.0 if s2_first else None

    # Scenario 3: Tampa 2022-2023 PMT Gain Drift (daily trace from gain_drift_tampa_timeseries.csv)
    tp_daily = pd.read_csv("data/processed/gain_drift_tampa_timeseries.csv")
    tp_daily["date_dt"] = pd.to_datetime(tp_daily["date"])
    tp_sub = tp_daily[(tp_daily["date_dt"] >= "2022-07-01") & (tp_daily["date_dt"] <= "2023-12-31")].copy()
    tp_results = pd.read_csv("data/processed/gain_drift_monitor_results.csv")
    tp_res = tp_results[(tp_results["station_id"] == "fl_tampa") & (tp_results["evaluation_period"] == "2017_2025_Retrospective")].iloc[0]
    tp_ref_ch = np.asarray(all_baselines["fl_tampa"]["channel_mu_dry"], dtype=float)
    tp_ref_sh = tp_ref_ch / np.sum(tp_ref_ch)

    # Compute daily mean spectral shares for Tampa across 2022-2023
    df_tp_all = pd.concat([fit_data["fl_tampa"]["feats_cln"], test_data["fl_tampa"]["feats_cln"]], ignore_index=True)
    df_tp_all["date_str"] = pd.to_datetime(df_tp_all["dt"]).dt.strftime("%Y-%m-%d")
    tp_day_ch = df_tp_all.groupby("date_str")[CHANNELS].mean()

    s3_frames: list[dict[str, Any]] = []
    for _, r in tp_sub.iterrows():
        d_str = str(r["date"])[:10]
        ch_v = tp_day_ch.loc[d_str].to_numpy(dtype=float)
        sh_v = ch_v / float(np.sum(ch_v))
        latched = bool(int(r["drift_warning_latched"]) == 1)
        s3_frames.append(
            {
                "t": d_str,
                "gross_cpm": round(float(r["gross_cpm"]), 1),
                "baseline_cpm": round(float(all_baselines["fl_tampa"]["mu"]), 1),
                "ph_core_score": round(float(r["ph_core_score"]), 1),
                "lambda_ph_core": round(float(r["lambda_ph_core"]), 1),
                "share_r02": round(float(r["share_r02"]), 4),
                "share_r05": round(float(r["share_r05"]), 4),
                "loso_uncal_alarm_hours": int(r["loso_uncal_alarm_hours"]),
                "loso_self_heal_alarm_hours": int(r["loso_self_heal_alarm_hours"]),
                "in_test_period": d_str >= "2023-01-01",
                "drift_status": "DRIFT" if latched else "NORMAL",
                "excess_channels": [round(float(x * 100.0), 2) for x in sh_v],
                "radon_basis_scaled": [round(float(x * 100.0), 2) for x in tp_ref_sh],
            }
        )

    # Scenario 4: Fresh Autumn 2026 Prospective Convective Storm (Omaha, NE Oct 1, 2026, +184.3% real washout)
    panel_oma, df26_oma = _build_warmed_2026_panel("ne_omaha", weather_source="asos")
    feats_oma = fe.compute_features_for_series(panel_oma, "ne_omaha", use_injected=False)
    oma_cmat = panel_oma[CHANNELS].to_numpy(dtype=float)
    oma_vm = (panel_oma["has_radnet_obs"] & panel_oma["rad_complete_channels"]).to_numpy(dtype=bool)
    oma_srn = np.asarray(all_baselines["ne_omaha"]["radon_washout_basis"], dtype=float)
    oma_era5 = panel_oma["precip_1h_era5_mm"].to_numpy(dtype=float)
    s4_frames = _pack_hourly_frames(
        feats_oma, oma_cmat, oma_vm, oma_srn, templates, llr_gate, bundle,
        "2026-09-29 12:00:00", "2026-10-03 12:00:00",
        extra_precip_era5=oma_era5,
    )

    # Scenario 5: Akkuyu NPP / Mersin RESA Mediterranean Winter Storm + S2 Release
    akk_rep = pd.read_csv("data/processed/akkuyu_mersin_storm_replay.csv")
    akk_srn = np.asarray(all_baselines["ca_san_diego"]["radon_washout_basis"], dtype=float)
    akk_srn /= np.sum(akk_srn)
    akk_cmat_i = akk_rep[[f"inj_{c}" for c in CHANNELS]].to_numpy(dtype=float)
    akk_vm = np.ones(len(akk_rep), dtype=bool)
    akk_gross = akk_rep["inj_gross_cpm"].to_numpy(dtype=float)
    akk_clean = akk_rep["clean_gross_cpm"].to_numpy(dtype=float)
    akk_base = float(all_baselines["ca_san_diego"]["mu"])
    akk_cbase = np.asarray(all_baselines["ca_san_diego"]["channel_mu_dry"], dtype=float)

    s5_frames: list[dict[str, Any]] = []
    for idx in range(len(akk_rep)):
        row = akk_rep.iloc[idx]
        cur_c = akk_cmat_i[idx]
        delta_c = np.maximum(0.0, cur_c - akk_cbase)
        radon_sc = float(np.sum(delta_c)) * akk_srn
        win_idx = np.arange(max(0, idx - 2), idx + 1)
        attr = attribute_episode(akk_cmat_i, akk_vm, win_idx, akk_srn, templates, llr_radon_gate=llr_gate)
        s5_frames.append(
            {
                "t": str(row["utc_hour"])[:-3] + " UTC",
                "gross_cpm": round(float(akk_gross[idx]), 1),
                "clean_gross_cpm": round(float(akk_clean[idx]), 1),
                "baseline_cpm": round(akk_base, 1),
                "precip_1h_mm": _num(row["precip_1h_mm"], 2),
                "z_168h": round(float(row["inj_z_168h"]), 2),
                "s12_score": round(float(row["inj_s12_score"]), 3),
                "ml_prob": round(float(row["inj_local_t4_prob"]), 4),
                "r3_alarm": bool(row["inj_z_168h"] >= 3.0),
                "s12_alarm": bool(row["inj_s12_score"] >= th["Stage1_Stage2_Combined"][10.0]["tau"]),
                "hybrid_alarm": bool(int(row["inj_hybrid_h1_alarm"]) == 1),
                "drift_status": "NORMAL",
                "excess_channels": [round(float(x), 1) for x in delta_c],
                "radon_basis_scaled": [round(float(x), 1) for x in radon_sc],
                "attr_top1": attr["top1_class"],
                "attr_probs": attr["probs"],
                "attr_elem": attr["elemental_fractions"],
                "max_llr": attr["max_llr"],
            }
        )

    tp_first = pd.to_datetime(tp_res["first_core_alert_utc"])
    tp_2023 = tp_daily[tp_daily["date_dt"].dt.year == 2023]["share_r02"].mean()
    drops = sorted(tp_daily.set_index("date_dt")["share_r02"].diff().nsmallest(2).index)
    station_names = {st["id"]: st["name"] for st in STATIONS}
    s2_delay_text = "Hybrid H1 does not alarm during the release." if s2_delay is None else (
        f"First Hybrid H1 alarm {s2_delay:.0f} h after the start of the release; most frequent attribution in alarm hours: "
        f"{max(set(s2_top), key=s2_top.count).replace('_', ' ')}."
    )

    payload = {
        "channel_labels": CHANNEL_LABELS,
        "thresholds": {
            "r3_z": 3.0,
            "s12_10fa": round(float(th["Stage1_Stage2_Combined"][10.0]["tau"]), 4),
            "h1_loc_ml_10fa": round(float(th["Hybrid_H1_Local168h"][10.0]["tau_ml"]), 4),
            "h1_loc_phys_10fa": round(float(th["Hybrid_H1_Local168h"][10.0]["tau_phys"]), 4),
            "llr_gate": round(llr_gate, 1),
            "lambda_ph_core": round(float(tp_res["lambda_ph_core"]), 1),
        },
        "scenarios": [
            {
                "id": "s1_birmingham",
                "short_label": "1. Birmingham storm (2023)",
                "title": "Birmingham thunderstorm, 28 April to 2 May 2023",
                "subtitle": f"{_storm_text(s1_frames)} {_alarm_text(s1_frames)}",
                "data_kind": "Measured data",
                "has_plume": False,
                "mode": "hourly_spectrum",
                "frames": s1_frames,
            },
            {
                "id": "s2_fission_plume",
                "short_label": "2. Rain and simulated plume",
                "title": f"Simulated reactor plume during rain, {station_names[s2_st]}, {s2_start:%d %b} to {s2_end:%d %b %Y}",
                "subtitle": f"Plume {s2_pl['plume_id']} on measured background, {_plume_rain(s2_pl):.1f} mm of rain during the release. {s2_delay_text} {_alarm_text(s2_frames)}",
                "data_kind": "Measured background, simulated plume",
                "has_plume": True,
                "mode": "hourly_spectrum",
                "frames": s2_frames,
            },
            {
                "id": "s3_tampa_drift",
                "short_label": "3. Tampa gain drift",
                "title": "Tampa gain drift, July 2022 to December 2023",
                "subtitle": (
                    f"The R02 share falls in two steps, about {drops[0].day} {drops[0]:%B %Y} and {drops[1].day} {drops[1]:%B %Y}, from "
                    f"{100 * tp_ref_sh[0]:.1f}% (2017-2020 dry hours) to {100 * tp_2023:.1f}% in 2023. The first warning comes on {tp_first.day} {tp_first:%B %Y}. "
                    f"The switch to the last 168 h as reference lowers the false alarms of 2023-2025 from {tp_res['loso_uncal_fa_yr']:.1f} to "
                    f"{tp_res['loso_self_heal_fa_yr']:.1f} per year if Tampa was left out of training, but raises those of the hybrid from "
                    f"{tp_res['uncal_h1_glob_10fa_yr']:.1f} to {tp_res['self_heal_h1_10fa_yr']:.1f}."
                ),
                "data_kind": "Measured data, daily means",
                "has_plume": False,
                "mode": "drift_shares",
                "ref_share_r02": round(float(tp_ref_sh[0]), 4),
                "ref_share_r05": round(float(tp_ref_sh[3]), 4),
                "frames": s3_frames,
            },
            {
                "id": "s4_prospective_2026",
                "short_label": "4. Omaha storm (2026)",
                "title": "Omaha storm, 29 September to 3 October 2026",
                "subtitle": f"2026 data scored with models and thresholds fixed on 2017-2022 data. {_storm_text(s4_frames)} {_alarm_text(s4_frames)}",
                "data_kind": "Measured data",
                "has_plume": False,
                "mode": "hourly_spectrum",
                "frames": s4_frames,
            },
            {
                "id": "s5_akkuyu_resa",
                "short_label": "5. Akkuyu / Mersin case",
                "title": f"Akkuyu / Mersin winter storm with a simulated release, {s5_frames[0]['t'][:10]} to {s5_frames[-1]['t'][:10]}",
                "subtitle": (
                    f"ERA5 weather for Akkuyu; the detector background and the release are both simulated, so this shows behaviour and not "
                    f"measured performance. Peak rain {max(f['precip_1h_mm'] or 0.0 for f in s5_frames):.1f} mm/h. {_alarm_text(s5_frames)}"
                ),
                "data_kind": "Simulated background and plume, ERA5 weather",
                "has_plume": True,
                "mode": "hourly_spectrum",
                "frames": s5_frames,
            },
        ],
    }

    dash_dir = PROJECT_ROOT / "dashboard"
    dash_dir.mkdir(parents=True, exist_ok=True)
    json_path = dash_dir / "replay_data.json"
    js_path = dash_dir / "replay_data.js"
    json_text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    js_path.write_text(f"window.REPLAY_DATA = {json_text};\n", encoding="utf-8", newline="\n")
    print(f"Saved {len(payload['scenarios'])} replay scenarios ({[len(s['frames']) for s in payload['scenarios']]} frames) to {json_path} and {js_path}")
    return payload


if __name__ == "__main__":
    export_all_replays()
