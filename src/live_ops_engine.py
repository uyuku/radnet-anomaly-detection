"""
Local operations demo: SQLite state, optional live poller and alert queue (`data/ops/radnet_ops.db`).

The alarm rule combines the frozen local-168h classifier with the adaptive Stage 1+2 score
from `adaptive_stage12_engine.py`. That score was designed after the 2026 false alarms had
been seen, so this console is an exploratory demonstration and not the evaluated detector.
The report only uses the frozen cascade.

`--poll-live` contacts the EPA RadNet, Iowa Environmental Mesonet and Open-Meteo servers with
station names, coordinates and dates. Nothing else in this module uses the network.
"""

from __future__ import annotations

import io
import json
import pickle
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import requests

import src.feature_engineering as fe
from src.adaptive_stage12_engine import compute_adaptive_stage12_scores
from src.download_prospective_2026 import PROSPECTIVE_STATIONS
from src.evaluate_prospective_2026 import _load_all_baselines
from src.generalization_tampa import apply_normalization_variant
from src.merge_radnet_weather import CHANNEL_KEYS, clean_dose_rate
from src.nuclear_physics import DEFAULT_RADON_BASIS
from src.online_gain_drift_monitor import _compute_dry_indicator_stats
from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score
from src.stage3_nuclide_attribution import ATTR_CLASSES, attribute_episode, load_family_a_templates

DEFAULT_DB_PATH = PROJECT_ROOT / "data/ops/radnet_ops.db"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; python-requests)"}

_CACHE: dict[str, Any] = {}


def _get_runtime_assets() -> dict[str, Any]:
    if _CACHE:
        return _CACHE
    _load_all_baselines()
    with open(PROJECT_ROOT / "data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    templates = load_family_a_templates()

    # Load or compute train-only dry Page-Hinkley indicator stats per station
    ref_stats_map: dict[str, dict[str, tuple[float, float]]] = {}
    for st in PROSPECTIVE_STATIONS:
        st_id = st["id"]
        p25 = PROJECT_ROOT / f"data/processed/merged_{st_id}_2017_2025.csv.gz"
        if not p25.exists():
            continue
        df = pd.read_csv(p25)
        df["dt"] = pd.to_datetime(df["utc_hour"])
        sub = df[df["dt"] < "2021-01-01"].copy()
        if sub.empty:
            continue
        grid = pd.date_range(sub["dt"].min(), sub["dt"].max(), freq="h")
        sub = pd.DataFrame({"dt": grid}).merge(sub, on="dt", how="left")
        sub["utc_hour"] = sub["dt"]
        sub["has_radnet_obs"] = sub["gross_cpm"].notna()
        sub["rad_complete_channels"] = sub["rad_complete_channels"].fillna(False).astype(bool)
        sub["label"] = "normal"
        sub["injection_active"] = False
        f20 = fe.compute_features_for_series(sub, station_id=st_id, use_injected=False)
        ref_stats_map[st_id] = _compute_dry_indicator_stats(f20, end_dt="2021-01-01")

    _CACHE["bundle"] = bundle
    _CACHE["templates"] = templates
    _CACHE["llr_gate"] = float(pd.read_csv(PROJECT_ROOT / "data/processed/stage3_attribution_metrics.csv")["llr_radon_gate"].iloc[0])
    _CACHE["ref_stats"] = ref_stats_map
    return _CACHE


def init_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS stations (
            station_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            state TEXT NOT NULL,
            city TEXT NOT NULL,
            role TEXT NOT NULL,
            climate TEXT NOT NULL,
            probe_type TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            online_status TEXT NOT NULL,
            last_obs_utc TEXT,
            last_poll_utc TEXT,
            latest_gross_cpm REAL,
            latest_dose_nsvh REAL,
            latest_precip_mm REAL,
            drift_state TEXT NOT NULL DEFAULT 'NORMAL',
            core_ph_score REAL DEFAULT 0.0,
            r08_ph_score REAL DEFAULT 0.0,
            basis_refreshed_utc TEXT,
            open_alert_count INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS telemetry_hourly (
            station_id TEXT NOT NULL,
            utc_hour TEXT NOT NULL,
            gross_cpm REAL,
            dose_rate_nsvh REAL,
            cpm_r02 REAL,
            cpm_r03 REAL,
            cpm_r04 REAL,
            cpm_r05 REAL,
            cpm_r06 REAL,
            cpm_r07 REAL,
            cpm_r08 REAL,
            cpm_r09 REAL,
            precip_1h_mm REAL,
            temp_c REAL,
            pressure_hpa REAL,
            z_168h REAL,
            s12_legacy REAL,
            s12_adaptive REAL,
            ml_prob REAL,
            hybrid_alarm INTEGER DEFAULT 0,
            r3_alarm INTEGER DEFAULT 0,
            drift_status TEXT DEFAULT 'NORMAL',
            max_llr REAL DEFAULT 0.0,
            attr_top1 TEXT DEFAULT 'Natural_Radon',
            attr_probs_json TEXT,
            excess_channels_json TEXT,
            radon_basis_json TEXT,
            PRIMARY KEY (station_id, utc_hour)
        );

        CREATE INDEX IF NOT EXISTS idx_telemetry_st_dt ON telemetry_hourly (station_id, utc_hour);

        CREATE TABLE IF NOT EXISTS alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_key TEXT UNIQUE NOT NULL,
            station_id TEXT NOT NULL,
            started_utc TEXT NOT NULL,
            latest_utc TEXT NOT NULL,
            severity TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            detector_source TEXT NOT NULL,
            attr_top1 TEXT NOT NULL,
            max_llr REAL DEFAULT 0.0,
            peak_cpm REAL DEFAULT 0.0,
            precip_mm REAL DEFAULT 0.0,
            summary TEXT NOT NULL,
            operator_name TEXT DEFAULT '',
            operator_note TEXT DEFAULT '',
            updated_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS poll_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_utc TEXT NOT NULL,
            finished_utc TEXT NOT NULL,
            mode TEXT NOT NULL,
            stations_polled INTEGER DEFAULT 0,
            new_hours INTEGER DEFAULT 0,
            alerts_upserted INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            notes TEXT DEFAULT ''
        );
        """
    )
    conn.commit()
    return conn


def _evaluate_and_store_station(
    conn: sqlite3.Connection,
    st_meta: dict[str, Any],
    df_raw: pd.DataFrame,
    poll_utc: str,
    store_tail_hours: int = 720,
) -> tuple[int, int]:
    """
    Runs the Adaptive Stage 1+2 + Hybrid H1 + Stage 3 NNLS + Page-Hinkley pipeline on a station's
    continuous DataFrame and writes the trailing `store_tail_hours` rows + deduplicated alerts to SQLite.
    Returns `(new_or_updated_rows, alerts_upserted)`.
    """
    assets = _get_runtime_assets()
    bundle = assets["bundle"]
    templates = assets["templates"]
    st_id = st_meta["id"]
    ref_stats = assets["ref_stats"].get(st_id)
    llr_gate = assets["llr_gate"]
    th = bundle["thresholds"]
    tau_ml_loc = float(th["Hybrid_H1_Local168h"][10.0]["tau_ml"])
    tau_phys_loc = float(th["Hybrid_H1_Local168h"][10.0]["tau_phys"])

    df = df_raw.copy()
    df["dt"] = pd.to_datetime(df["utc_hour"])
    df = df.sort_values("dt").drop_duplicates(subset=["dt"])
    grid = pd.date_range(df["dt"].min(), df["dt"].max(), freq="h")
    panel = pd.DataFrame({"dt": grid}).merge(df, on="dt", how="left")
    panel["utc_hour"] = panel["dt"]
    panel["has_radnet_obs"] = panel["gross_cpm"].notna()
    panel["rad_complete_channels"] = panel[[f"cpm_r0{k}" for k in range(2, 10)]].notna().all(axis=1)
    panel["label"] = "normal"
    panel["injection_active"] = False
    panel["station_id"] = st_id

    feats = fe.compute_features_for_series(panel, station_id=st_id, use_injected=False)
    feats_loc = apply_normalization_variant(feats, "local_168h_baseline")
    ml_prob = bundle["clf_local_transit"].predict_proba(feats_loc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
    s12_leg = compute_stage1_stage2_combined_score(feats, cusum_k=bundle["cusum_k"])
    adapt = compute_adaptive_stage12_scores(
        panel, feats, st_id, cusum_k=bundle["cusum_k"], use_injected=False, dry_indicator_ref=ref_stats
    )
    s12_ad = adapt["s12_adapt"]
    z168 = np.nan_to_num(feats["z_score_168h"].to_numpy(dtype=float), nan=0.0)
    hyb_alarm = (ml_prob >= tau_ml_loc) | (s12_ad >= tau_phys_loc)
    r3_alarm = z168 >= 3.0

    st_base = fe.STATION_DRY_BASELINES[st_id.lower()]
    s_rn = np.asarray(st_base.get("radon_washout_basis", DEFAULT_RADON_BASIS), dtype=float)
    s_rn = np.maximum(1e-6, s_rn) / np.sum(np.maximum(1e-6, s_rn))

    c_mat = panel[[f"cpm_r0{k}" for k in range(2, 10)]].fillna(0.0).to_numpy(dtype=float)
    valid = (panel["has_radnet_obs"] & panel["rad_complete_channels"]).to_numpy(dtype=bool)
    n = len(panel)
    start_store = max(0, n - store_tail_hours)

    # Pre-check existing timestamps in DB to report newly ingested hours accurately
    existing_ts = {
        r[0]
        for r in conn.execute("SELECT utc_hour FROM telemetry_hourly WHERE station_id = ?", (st_id,)).fetchall()
    }
    new_hours = 0

    rows_to_insert = []
    # Compute 168h baseline per stored frame for clean spectrum excess & Stage 3 attribution on active episodes
    roll_base_ch = panel[[f"cpm_r0{k}" for k in range(2, 10)]].rolling(168, min_periods=24).mean().ffill().fillna(0.0).to_numpy(dtype=float)

    for i in range(start_store, n):
        if not valid[i]:
            continue
        ts_str = panel["dt"].iloc[i].strftime("%Y-%m-%d %H:%M:%S")
        if ts_str not in existing_ts:
            new_hours += 1

        exc = np.maximum(0.0, c_mat[i] - roll_base_ch[i])
        alpha_rn = max(0.0, float(np.dot(exc, s_rn) / max(1e-8, float(np.dot(s_rn, s_rn)))))
        rad_scaled = alpha_rn * s_rn

        is_alarmed = bool(hyb_alarm[i] or r3_alarm[i])
        if is_alarmed:
            attr = attribute_episode(c_mat, valid, np.array([i]), s_rn, templates, llr_radon_gate=llr_gate)
            top1 = attr["top1_class"]
            probs = attr["probs"]
            llr = float(attr["max_llr"])
        else:
            top1 = "Natural_Radon"
            probs = {c: (1.0 if c == "Natural_Radon" else 0.0) for c in ATTR_CLASSES}
            llr = 0.0

        drift_str = (
            "CORE_GAIN_DRIFT"
            if adapt["core_latched"][i]
            else ("K40_R08_SHIFT_ADAPTED" if adapt["r08_latched"][i] else "NORMAL")
        )

        rows_to_insert.append((
            st_id,
            ts_str,
            round(float(panel["gross_cpm"].iloc[i]), 2),
            round(float(panel["dose_rate_nsvh"].iloc[i]), 3) if pd.notna(panel["dose_rate_nsvh"].iloc[i]) else None,
            *[round(float(c_mat[i, k]), 2) for k in range(8)],
            round(float(panel["precip_1h_mm"].iloc[i]), 2) if pd.notna(panel["precip_1h_mm"].iloc[i]) else None,
            round(float(panel["temp_c"].iloc[i]), 2) if pd.notna(panel["temp_c"].iloc[i]) else None,
            round(float(panel["pressure_hpa"].iloc[i]), 2) if pd.notna(panel["pressure_hpa"].iloc[i]) else None,
            round(float(z168[i]), 3),
            round(float(s12_leg[i]), 4),
            round(float(s12_ad[i]), 4),
            round(float(ml_prob[i]), 4),
            1 if hyb_alarm[i] else 0,
            1 if r3_alarm[i] else 0,
            drift_str,
            round(llr, 2),
            top1,
            json.dumps({k: round(float(v), 4) for k, v in probs.items()}),
            json.dumps([round(float(x), 2) for x in exc]),
            json.dumps([round(float(x), 2) for x in rad_scaled]),
        ))

    conn.executemany(
        """
        INSERT OR REPLACE INTO telemetry_hourly (
            station_id, utc_hour, gross_cpm, dose_rate_nsvh,
            cpm_r02, cpm_r03, cpm_r04, cpm_r05, cpm_r06, cpm_r07, cpm_r08, cpm_r09,
            precip_1h_mm, temp_c, pressure_hpa, z_168h, s12_legacy, s12_adaptive, ml_prob,
            hybrid_alarm, r3_alarm, drift_status, max_llr, attr_top1,
            attr_probs_json, excess_channels_json, radon_basis_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        rows_to_insert,
    )

    # Deduplicated alert episodes over stored window
    alerts_upserted = _upsert_station_alerts(
        conn, st_meta, panel.iloc[start_store:], valid[start_store:], hyb_alarm[start_store:],
        r3_alarm[start_store:], adapt["core_latched"][start_store:], adapt["r08_latched"][start_store:],
        c_mat[start_store:], c_mat, valid, start_store, s_rn, templates, llr_gate, poll_utc
    )

    # Update latest station summary row
    valid_indices = np.flatnonzero(valid)
    last_i = int(valid_indices[-1]) if len(valid_indices) > 0 else n - 1
    last_obs_utc = panel["dt"].iloc[last_i].strftime("%Y-%m-%d %H:%M:%S")
    latest_drift = (
        "CORE_GAIN_DRIFT"
        if adapt["core_latched"][last_i]
        else ("K40_R08_SHIFT_ADAPTED" if adapt["r08_latched"][last_i] else "NORMAL")
    )
    basis_ref_indices = np.flatnonzero(adapt["outage_reset"] | adapt["core_latched"] | adapt["r08_latched"])
    basis_ref_utc = panel["dt"].iloc[int(basis_ref_indices[-1])].strftime("%Y-%m-%d %H:%M:%S") if len(basis_ref_indices) else None
    open_cnt = conn.execute(
        "SELECT COUNT(*) FROM alerts WHERE station_id = ? AND status = 'OPEN'", (st_id,)
    ).fetchone()[0]

    conn.execute(
        """
        INSERT OR REPLACE INTO stations (
            station_id, name, state, city, role, climate, probe_type, lat, lon,
            online_status, last_obs_utc, last_poll_utc, latest_gross_cpm,
            latest_dose_nsvh, latest_precip_mm, drift_state, core_ph_score,
            r08_ph_score, basis_refreshed_utc, open_alert_count
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            st_id,
            st_meta["name"],
            st_meta["state"],
            st_meta["city"],
            st_meta["role"],
            st_meta["climate"],
            "NaI(Tl) 8-Bin (RadNet)",
            float(st_meta["lat"]),
            float(st_meta["lon"]),
            "ONLINE",
            last_obs_utc,
            poll_utc,
            round(float(panel["gross_cpm"].iloc[last_i]), 1) if pd.notna(panel["gross_cpm"].iloc[last_i]) else None,
            round(float(panel["dose_rate_nsvh"].iloc[last_i]), 2) if pd.notna(panel["dose_rate_nsvh"].iloc[last_i]) else None,
            round(float(panel["precip_1h_mm"].iloc[last_i]), 1) if pd.notna(panel["precip_1h_mm"].iloc[last_i]) else None,
            latest_drift,
            round(float(adapt["core_ph"][last_i]), 1),
            round(float(adapt["r08_ph"][last_i]), 1),
            basis_ref_utc,
            int(open_cnt),
        ),
    )
    conn.commit()
    return new_hours, alerts_upserted


def _extract_runs(mask: np.ndarray, max_gap: int = 4) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs: list[tuple[int, int]] = []
    s = int(idx[0])
    e = int(idx[0])
    for k in idx[1:]:
        ki = int(k)
        if ki - e <= max_gap:
            e = ki
        else:
            runs.append((s, e))
            s, e = ki, ki
    runs.append((s, e))
    return runs


def _upsert_station_alerts(
    conn: sqlite3.Connection,
    st_meta: dict[str, Any],
    p_tail: pd.DataFrame,
    v_tail: np.ndarray,
    hyb_tail: np.ndarray,
    r3_tail: np.ndarray,
    core_tail: np.ndarray,
    r08_tail: np.ndarray,
    c_tail: np.ndarray,
    c_full: np.ndarray,
    v_full: np.ndarray,
    offset: int,
    s_rn: np.ndarray,
    templates: dict[str, Any],
    llr_gate: float,
    poll_utc: str,
) -> int:
    st_id = st_meta["id"]
    dts = pd.to_datetime(p_tail["dt"]).reset_index(drop=True)
    precip = p_tail["precip_1h_mm"].fillna(0.0).to_numpy(dtype=float)
    gross = p_tail["gross_cpm"].fillna(0.0).to_numpy(dtype=float)
    upserted = 0

    def _upsert(ep_key: str, s_utc: str, l_utc: str, sev: str, default_status: str, det_src: str, top1: str, llr: float, pk_cpm: float, rain_mm: float, summary: str) -> None:
        nonlocal upserted
        conn.execute(
            """
            INSERT INTO alerts (
                episode_key, station_id, started_utc, latest_utc, severity, status,
                detector_source, attr_top1, max_llr, peak_cpm, precip_mm, summary, updated_utc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(episode_key) DO UPDATE SET
                latest_utc=excluded.latest_utc,
                max_llr=MAX(alerts.max_llr, excluded.max_llr),
                peak_cpm=MAX(alerts.peak_cpm, excluded.peak_cpm),
                precip_mm=MAX(alerts.precip_mm, excluded.precip_mm),
                summary=excluded.summary,
                updated_utc=excluded.updated_utc
            """,
            (ep_key, st_id, s_utc, l_utc, sev, default_status, det_src, top1, round(llr, 2), round(pk_cpm, 1), round(rain_mm, 1), summary, poll_utc),
        )
        upserted += 1

    # 1. Critical / Hybrid H1 Adaptive alarms
    for s_i, e_i in _extract_runs(hyb_tail & v_tail, max_gap=4):
        full_idx = np.arange(offset + s_i, offset + e_i + 1)
        attr = attribute_episode(c_full, v_full, full_idx, s_rn, templates, llr_radon_gate=llr_gate)
        top1 = attr["top1_class"]
        llr = float(attr["max_llr"])
        s_utc = dts.iloc[s_i].strftime("%Y-%m-%d %H:%M:%S")
        l_utc = dts.iloc[e_i].strftime("%Y-%m-%d %H:%M:%S")
        pk = float(np.max(gross[s_i : e_i + 1]))
        rmax = float(np.max(precip[max(0, s_i - 6) : e_i + 1]))
        sev = "CRITICAL_FISSION" if (top1 != "Natural_Radon" and llr >= llr_gate) else "WARNING_SPECTRAL"
        stat = "OPEN"
        summ = (
            f"Adaptive Hybrid H1 episode ({e_i - s_i + 1}h, peak {pk:.0f} CPM): Stage 3 NNLS -> {top1} (LLR {llr:.1f})."
        )
        _upsert(f"{st_id}:HYB:{s_utc}", s_utc, l_utc, sev, stat, "Adaptive_Hybrid_H1", top1, llr, pk, rmax, summ)

    # 2. Active Page-Hinkley hardware drift (1 deduplicated active episode per station + drift type)
    if bool(core_tail[-1]) or bool(r08_tail[-1]):
        mask_d = core_tail if bool(core_tail[-1]) else r08_tail
        runs_d = _extract_runs(mask_d, max_gap=24)
        if runs_d:
            s_i, e_i = runs_d[-1]
            s_utc = dts.iloc[s_i].strftime("%Y-%m-%d %H:%M:%S")
            l_utc = dts.iloc[e_i].strftime("%Y-%m-%d %H:%M:%S")
            kind = "CORE_PMT_GAIN_SHIFT" if bool(core_tail[-1]) else "K40_R08_DRIFT_ADVISORY"
            _upsert(
                f"{st_id}:DRIFT:{kind}",
                s_utc,
                l_utc,
                "WARNING_DRIFT",
                "OPEN",
                "Page_Hinkley_Monitor",
                kind,
                0.0,
                float(np.max(gross[s_i : e_i + 1])),
                0.0,
                f"{kind} active on {st_meta['name']}: Adaptive Local-168h & K-40 compensation engaged.",
            )

    # 3. Suppressed legacy Rolling 3-sigma washout storms (recent evidence in triage queue)
    supp_mask = r3_tail & (~hyb_tail) & v_tail
    for s_i, e_i in _extract_runs(supp_mask, max_gap=4)[-3:]:
        s_utc = dts.iloc[s_i].strftime("%Y-%m-%d %H:%M:%S")
        l_utc = dts.iloc[e_i].strftime("%Y-%m-%d %H:%M:%S")
        pk = float(np.max(gross[s_i : e_i + 1]))
        rmax = float(np.max(precip[max(0, s_i - 6) : e_i + 1]))
        _upsert(
            f"{st_id}:WASHOUT:{s_utc}",
            s_utc,
            l_utc,
            "INFO_WASHOUT_SUPPRESSED",
            "RESOLVED_WASHOUT",
            "Rolling_3sigma_Suppressed",
            "Natural_Radon",
            0.0,
            pk,
            rmax,
            f"Legacy 3-sigma spiked (peak {pk:.0f} CPM, {rmax:.1f} mm/h rain), automatically suppressed by Adaptive Stage 1+2 radon parity.",
        )

    return upserted


def bootstrap_from_2026_cache(db_path: Path = DEFAULT_DB_PATH, tail_hours: int = 720) -> dict[str, Any]:
    conn = init_db(db_path)
    poll_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    total_new = 0
    total_alerts = 0
    polled = 0

    for st in PROSPECTIVE_STATIONS:
        st_id = st["id"]
        if st_id == "tx_dallas":
            conn.execute(
                """
                INSERT OR REPLACE INTO stations (
                    station_id, name, state, city, role, climate, probe_type, lat, lon,
                    online_status, last_obs_utc, last_poll_utc, drift_state, open_alert_count
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                """,
                (
                    st_id, st["name"], st["state"], st["city"], st["role"], st["climate"],
                    "NaI(Tl) 8-Bin (Offline 2026)", float(st["lat"]), float(st["lon"]),
                    "OFFLINE_2026", "2025-12-31 23:00:00", poll_utc, "OFFLINE",
                ),
            )
            continue

        p25 = pd.read_csv(PROJECT_ROOT / f"data/processed/merged_{st_id}_2017_2025.csv.gz")
        p25["dt"] = pd.to_datetime(p25["utc_hour"])
        warm = p25[p25["dt"] >= "2025-12-15 00:00:00"].copy()
        p26 = pd.read_csv(PROJECT_ROOT / f"data/processed/merged_{st_id}_2026_prospective.csv.gz")
        df_all = pd.concat([warm, p26], ignore_index=True).sort_values("utc_hour").tail(1200).reset_index(drop=True)
        new_h, al_c = _evaluate_and_store_station(conn, st, df_all, poll_utc, store_tail_hours=tail_hours)
        total_new += new_h
        total_alerts += al_c
        polled += 1

    conn.execute(
        "INSERT INTO poll_runs (started_utc, finished_utc, mode, stations_polled, new_hours, alerts_upserted, status, notes) VALUES (?,?,?,?,?,?,?,?)",
        (poll_utc, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "BOOTSTRAP_2026_CACHE", polled, total_new, total_alerts, "OK", "Initialized 10 active + 1 offline station from 2026 YTD archive."),
    )
    conn.commit()
    conn.close()
    return {"mode": "BOOTSTRAP_2026_CACHE", "stations_polled": polled, "new_hours": total_new, "alerts_upserted": total_alerts}


def _fetch_live_radnet_df(state: str, city: str, timeout: int = 20) -> pd.DataFrame | None:
    city_enc = quote(city)
    url = f"https://radnet.epa.gov/cdx-radnet-rest/api/rest/csv/{datetime.now(timezone.utc).year}/fixed/{state}/{city_enc}"
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    if len(resp.content) < 400:
        return None
    df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
    if df.empty or "SAMPLE COLLECTION TIME" not in df.columns:
        return None
    df["dt_raw"] = pd.to_datetime(df["SAMPLE COLLECTION TIME"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["dt_raw"]).sort_values("dt_raw")
    df["utc_hour"] = df["dt_raw"].dt.round("h")
    df = df.drop_duplicates(subset=["utc_hour"]).copy()
    chan_map = {k: [c for c in df.columns if k in c][0] for k in CHANNEL_KEYS}
    for k, col in chan_map.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    cols = [chan_map[k] for k in CHANNEL_KEYS]
    df["rad_complete_channels"] = df[cols].notna().all(axis=1)
    df["gross_cpm"] = np.where(df["rad_complete_channels"], df[cols].sum(axis=1), np.nan)
    dose_col = "DOSE EQUIVALENT RATE (nSv/h)"
    df["dose_rate_nsvh"] = clean_dose_rate(df[dose_col]) if dose_col in df.columns else np.nan
    df = df.rename(columns={chan_map[k]: f"cpm_{k.lower()}" for k in CHANNEL_KEYS})
    keep = ["utc_hour", "rad_complete_channels", "gross_cpm", "dose_rate_nsvh"] + [f"cpm_r0{k}" for k in range(2, 10)]
    return df[keep].tail(900).reset_index(drop=True)


def _fetch_live_weather_tail(st: dict[str, Any], start_dt: datetime, end_dt: datetime, timeout: int = 15) -> pd.DataFrame:
    # Fast Open-Meteo latest + IEM ASOS blend for past 14-45 days
    days_back = max(7, min(60, (end_dt - start_dt).days + 2))
    url_om = (
        f"https://api.open-meteo.com/v1/forecast?latitude={st['lat']}&longitude={st['lon']}"
        f"&hourly=temperature_2m,relative_humidity_2m,surface_pressure,precipitation"
        f"&past_days={days_back}&forecast_days=1&timezone=UTC"
    )
    om_df = pd.DataFrame(columns=["utc_hour", "precip_1h_mm", "temp_c", "pressure_hpa"])
    try:
        r = requests.get(url_om, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        h = r.json().get("hourly", {})
        if h.get("time"):
            om_df = pd.DataFrame({
                "utc_hour": pd.to_datetime(h["time"]),
                "temp_c": pd.to_numeric(h.get("temperature_2m"), errors="coerce"),
                "pressure_hpa": pd.to_numeric(h.get("surface_pressure"), errors="coerce"),
                "precip_1h_mm": pd.to_numeric(h.get("precipitation"), errors="coerce"),
            })
    except Exception as exc:
        print(f"  weather request failed for {st['id']}: {exc}", file=sys.stderr)

    # Prefer live IEM ASOS where available for gauge-exact convective rainfall
    s_date = start_dt - timedelta(days=1)
    e_date = end_dt + timedelta(days=1)
    url_iem = (
        f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
        f"station={st['iem_call']}&data=tmpc&data=dwpc&data=mslp&data=p01m"
        f"&year1={s_date.year}&month1={s_date.month}&day1={s_date.day}"
        f"&year2={e_date.year}&month2={e_date.month}&day2={e_date.day}"
        f"&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
    )
    try:
        r = requests.get(url_iem, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        if len(r.text) > 100 and "valid," in r.text:
            df = pd.read_csv(io.StringIO(r.text), low_memory=False)
            df["utc_hour"] = pd.to_datetime(df["valid"], errors="coerce").dt.round("h")
            df = df.dropna(subset=["utc_hour"])
            df["precip_1h_mm"] = pd.to_numeric(df["p01m"].replace({"T": "0.0", "M": np.nan}), errors="coerce")
            df["temp_c"] = pd.to_numeric(df["tmpc"].replace({"M": np.nan}), errors="coerce")
            df["pressure_hpa"] = pd.to_numeric(df["mslp"].replace({"M": np.nan}), errors="coerce")
            asos = df.groupby("utc_hour").agg({"precip_1h_mm": "max", "temp_c": "mean", "pressure_hpa": "mean"}).reset_index()
            if not om_df.empty:
                merged = om_df.merge(asos, on="utc_hour", how="outer", suffixes=("_om", "_as"))
                merged["precip_1h_mm"] = merged["precip_1h_mm_as"].combine_first(merged["precip_1h_mm_om"])
                merged["temp_c"] = merged["temp_c_as"].combine_first(merged["temp_c_om"])
                merged["pressure_hpa"] = merged["pressure_hpa_as"].combine_first(merged["pressure_hpa_om"])
                return merged[["utc_hour", "precip_1h_mm", "temp_c", "pressure_hpa"]]
            return asos
    except Exception as exc:
        print(f"  weather request failed for {st['id']}: {exc}", file=sys.stderr)
    return om_df


def poll_live_network(db_path: Path = DEFAULT_DB_PATH, timeout: int = 20) -> dict[str, Any]:
    if not db_path.exists():
        bootstrap_from_2026_cache(db_path)

    conn = init_db(db_path)
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    total_new = 0
    total_alerts = 0
    polled = 0
    errors: list[str] = []

    for st in PROSPECTIVE_STATIONS:
        st_id = st["id"]
        try:
            rad_live = _fetch_live_radnet_df(st["state"], st["city"], timeout=timeout)
            if rad_live is None or rad_live.empty:
                conn.execute(
                    "UPDATE stations SET online_status = ?, last_poll_utc = ? WHERE station_id = ?",
                    ("OFFLINE_2026", started_utc, st_id),
                )
                continue

            min_dt = pd.to_datetime(rad_live["utc_hour"].min())
            max_dt = pd.to_datetime(rad_live["utc_hour"].max())
            wx = _fetch_live_weather_tail(st, min_dt, max_dt, timeout=timeout)
            merged_live = rad_live.merge(wx, on="utc_hour", how="left") if not wx.empty else rad_live
            merged_live["utc_hour"] = pd.to_datetime(merged_live["utc_hour"]).dt.strftime("%Y-%m-%d %H:%M:%S")
            for c in ["precip_1h_mm", "temp_c", "pressure_hpa", "dewpoint_c", "rel_humidity_pct"]:
                if c not in merged_live.columns:
                    merged_live[c] = np.nan

            # Stitch onto existing SQLite history so rolling 168h & PH state stay continuous
            hist = pd.read_sql_query(
                """
                SELECT utc_hour, gross_cpm, dose_rate_nsvh, cpm_r02, cpm_r03, cpm_r04, cpm_r05,
                       cpm_r06, cpm_r07, cpm_r08, cpm_r09, precip_1h_mm, temp_c, pressure_hpa
                FROM telemetry_hourly WHERE station_id = ? ORDER BY utc_hour
                """,
                conn,
                params=(st_id,),
            )
            hist["rad_complete_channels"] = True
            combined = pd.concat([hist, merged_live], ignore_index=True)
            combined = combined.drop_duplicates(subset=["utc_hour"], keep="last").sort_values("utc_hour").reset_index(drop=True)
            new_h, al_c = _evaluate_and_store_station(conn, st, combined, started_utc, store_tail_hours=720)
            total_new += new_h
            total_alerts += al_c
            polled += 1
        except Exception as exc:
            errors.append(f"{st_id}: {exc}")

    fin_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    status_str = "OK" if not errors else ("PARTIAL" if polled > 0 else "FAILED")
    notes = f"Errors: {'; '.join(errors[:3])}" if errors else "All live EPA RadNet + ASOS/Open-Meteo feeds synchronized."
    conn.execute(
        "INSERT INTO poll_runs (started_utc, finished_utc, mode, stations_polled, new_hours, alerts_upserted, status, notes) VALUES (?,?,?,?,?,?,?,?)",
        (started_utc, fin_utc, "LIVE_HTTP_POLL", polled, total_new, total_alerts, status_str, notes),
    )
    conn.commit()
    conn.close()
    return {
        "mode": "LIVE_HTTP_POLL",
        "status": status_str,
        "stations_polled": polled,
        "new_hours": total_new,
        "alerts_upserted": total_alerts,
        "errors": errors,
        "finished_utc": fin_utc,
    }


def triage_alert(
    alert_id: int,
    new_status: str,
    operator_name: str = "Duty Officer",
    operator_note: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    allowed = {"OPEN", "ACKNOWLEDGED", "RESOLVED_WASHOUT", "ESCALATED_INCIDENT"}
    if new_status not in allowed:
        raise ValueError(f"Invalid status '{new_status}'. Allowed: {sorted(allowed)}")
    conn = init_db(db_path)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        """
        UPDATE alerts SET status = ?, operator_name = ?, operator_note = ?, updated_utc = ?
        WHERE alert_id = ?
        """,
        (new_status, operator_name.strip() or "Duty Officer", operator_note.strip(), now_utc, int(alert_id)),
    )
    row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (int(alert_id),)).fetchone()
    if row is None:
        conn.close()
        raise KeyError(f"Alert {alert_id} not found.")
    st_id = row["station_id"]
    open_cnt = conn.execute("SELECT COUNT(*) FROM alerts WHERE station_id = ? AND status = 'OPEN'", (st_id,)).fetchone()[0]
    conn.execute("UPDATE stations SET open_alert_count = ? WHERE station_id = ?", (int(open_cnt), st_id))
    conn.commit()
    res = dict(row)
    conn.close()
    return res


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RadNet Persistent SQLite Operations Engine")
    parser.add_argument("--bootstrap", action="store_true", help="Bootstrap SQLite DB from 2026 YTD cache")
    parser.add_argument("--poll-live", action="store_true", help="Poll live EPA RadNet + ASOS feeds")
    args = parser.parse_args()

    if args.bootstrap or not DEFAULT_DB_PATH.exists():
        print("Bootstrapping SQLite DB from 2026 YTD cache...")
        print(bootstrap_from_2026_cache(DEFAULT_DB_PATH))
    if args.poll_live:
        print("Polling live EPA RadNet + ASOS/Open-Meteo feeds...")
        print(poll_live_network(DEFAULT_DB_PATH))
