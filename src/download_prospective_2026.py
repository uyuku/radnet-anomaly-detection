"""
Workstream A (Part 1): Full 2026 YTD Prospective RadNet & Multi-Source Weather Downloader.

Downloads 2026 YTD hourly data up to 2026-11-24 for all 11 study stations across:
  1. EPA RadNet CDX REST API (`https://radnet.epa.gov/cdx-radnet-rest/api/rest/csv/2026/fixed/{STATE}/{CITY}`)
  2. Iowa Environmental Mesonet (IEM) NWS/FAA ASOS/METAR (`report_type=3`, zero-lag primary 2026 weather)
  3. NOAA NCEI GHCNh 2026 PSV (`https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2026/psv/`)
  4. Open-Meteo ERA5/IFS Reanalysis Archive (`https://archive-api.open-meteo.com/v1/archive`)

Enforces read-only permissions (chmod 444) in `data/raw/prospective_2026/`, records full SHA-256
hashes in `data/raw/MANIFEST.sha256`, logs retrieval UTC timestamps in `data/raw/DATA_LOG.md`,
builds merged uniform hourly UTC datasets `data/processed/merged_{st_id}_2026_prospective.csv.gz`,
and exports 3-source weather & radon-washout correlation comparisons to
`data/processed/prospective_2026_weather_comparison.csv`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.download_pilot_data import fetch_to_file, format_size, log_download, update_manifest
from src.merge_radnet_weather import CHANNEL_KEYS, calculate_relative_humidity, clean_dose_rate

PROSPECTIVE_STATIONS: list[dict[str, Any]] = [
    {
        "id": "al_birmingham",
        "station_id_upper": "AL_BIRMINGHAM",
        "name": "Birmingham, AL",
        "state": "AL",
        "city": "BIRMINGHAM",
        "role": "primary",
        "climate": "Humid Subtropical (Cfa)",
        "iem_call": "BHM",
        "ghcnh_id": "USW00013876",
        "lat": 33.56545,
        "lon": -86.74490,
    },
    {
        "id": "dc_washington",
        "station_id_upper": "DC_WASHINGTON",
        "name": "Washington, DC",
        "state": "DC",
        "city": "WASHINGTON",
        "role": "primary",
        "climate": "Mid-Atlantic Temperate (Cfa)",
        "iem_call": "DCA",
        "ghcnh_id": "USW00013743",
        "lat": 38.84721,
        "lon": -77.03454,
    },
    {
        "id": "ca_san_diego",
        "station_id_upper": "CA_SAN_DIEGO",
        "name": "San Diego, CA",
        "state": "CA",
        "city": "SAN DIEGO",
        "role": "primary",
        "climate": "Coastal Mediterranean (CSa)",
        "iem_call": "SAN",
        "ghcnh_id": "USW00023188",
        "lat": 32.73360,
        "lon": -117.18310,
    },
    {
        "id": "tx_dallas",
        "station_id_upper": "TX_DALLAS",
        "name": "Dallas, TX",
        "state": "TX",
        "city": "DALLAS",
        "role": "primary",
        "climate": "Southern Plains Convective (Cfa)",
        "iem_call": "DFW",
        "ghcnh_id": "USW00003927",
        "lat": 32.89744,
        "lon": -97.02196,
    },
    {
        "id": "fl_tampa",
        "station_id_upper": "FL_TAMPA",
        "name": "Tampa, FL",
        "state": "FL",
        "city": "TAMPA",
        "role": "primary",
        "climate": "Gulf Subtropical Coastal (Cfa)",
        "iem_call": "TPA",
        "ghcnh_id": "USW00012842",
        "lat": 27.96331,
        "lon": -82.54000,
    },
    {
        "id": "az_phoenix",
        "station_id_upper": "AZ_PHOENIX",
        "name": "Phoenix, AZ",
        "state": "AZ",
        "city": "PHOENIX",
        "role": "extended",
        "climate": "Arid Interior (BWh)",
        "iem_call": "PHX",
        "ghcnh_id": "USW00023183",
        "lat": 33.42780,
        "lon": -112.00365,
    },
    {
        "id": "ne_omaha",
        "station_id_upper": "NE_OMAHA",
        "name": "Omaha, NE",
        "state": "NE",
        "city": "OMAHA",
        "role": "extended",
        "climate": "Cold Continental (Dfa)",
        "iem_call": "OMA",
        "ghcnh_id": "USW00014942",
        "lat": 41.31186,
        "lon": -95.90186,
    },
    {
        "id": "hi_honolulu",
        "station_id_upper": "HI_HONOLULU",
        "name": "Honolulu, HI",
        "state": "HI",
        "city": "HONOLULU",
        "role": "extended",
        "climate": "Tropical Trade-Wind (As)",
        "iem_call": "PHNL",
        "ghcnh_id": "USW00022521",
        "lat": 21.32402,
        "lon": -157.93946,
    },
    {
        "id": "ak_anchorage",
        "station_id_upper": "AK_ANCHORAGE",
        "name": "Anchorage, AK",
        "state": "AK",
        "city": "ANCHORAGE",
        "role": "extended",
        "climate": "High-Latitude Subarctic (Dfc)",
        "iem_call": "PANC",
        "ghcnh_id": "USW00026451",
        "lat": 61.16916,
        "lon": -150.02771,
    },
    {
        "id": "la_baton_rouge",
        "station_id_upper": "LA_BATON_ROUGE",
        "name": "Baton Rouge, LA",
        "state": "LA",
        "city": "BATON ROUGE",
        "role": "extended",
        "climate": "High-Rainfall Gulf Coastal (Cfa)",
        "iem_call": "BTR",
        "ghcnh_id": "USW00013970",
        "lat": 30.53782,
        "lon": -91.14681,
    },
    {
        "id": "vt_burlington",
        "station_id_upper": "VT_BURLINGTON",
        "name": "Burlington, VT",
        "state": "VT",
        "city": "BURLINGTON",
        "role": "extended",
        "climate": "Northern Cold Continental (Dfb)",
        "iem_call": "BTV",
        "ghcnh_id": "USW00014742",
        "lat": 44.46825,
        "lon": -73.14990,
    },
]

RAW_PROSP_DIR = PROJECT_ROOT / "data/raw/prospective_2026"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
# Reported prospective window, fixed in docs/analysis_plan.md before the 2026 data were scored.
# The EPA endpoint keeps growing, so later hours are cut here and never enter the reported results.
PROSPECTIVE_WINDOW_END = pd.Timestamp("2026-11-24 23:00:00")


def _download_with_audit(
    url: str,
    target_path: Path,
    station_label: str,
    notes: str,
    timeout: int = 90,
) -> Path:
    """Downloads once, then reuses the read-only local copy. Every use is hashed and logged."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    rel_key = f"prospective_2026/{target_path.name}"
    if target_path.exists():
        sha256 = hashlib.sha256(target_path.read_bytes()).hexdigest()
    else:
        sha256 = fetch_to_file(url, target_path, timeout=timeout)
    update_manifest(rel_key, sha256)
    log_download(station_label, url, rel_key, sha256, format_size(target_path), notes)
    return target_path


def _parse_radnet_2026_csv(
    csv_path: Path, window_end: pd.Timestamp = PROSPECTIVE_WINDOW_END
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(csv_path, low_memory=False)
    if df.empty:
        return pd.DataFrame(columns=["utc_hour"]), {"n_raw_rows": 0, "min_ts": None, "max_ts": None}

    df["dt_raw"] = pd.to_datetime(df["SAMPLE COLLECTION TIME"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["dt_raw"]).sort_values("dt_raw")
    df["utc_hour"] = df["dt_raw"].dt.round("h")
    df = df[df["utc_hour"] <= window_end]
    if df.empty:
        return pd.DataFrame(columns=["utc_hour"]), {"n_raw_rows": 0, "min_ts": None, "max_ts": None}
    min_ts = df["dt_raw"].min()
    max_ts = df["dt_raw"].max()

    df = df.drop_duplicates(subset=["utc_hour"]).copy()

    chan_cols_map = {k: [c for c in df.columns if k in c][0] for k in CHANNEL_KEYS}
    chan_cols = [chan_cols_map[k] for k in CHANNEL_KEYS]
    for c in chan_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["rad_complete_channels"] = df[chan_cols].notna().all(axis=1)
    df["gross_cpm"] = np.nan
    df.loc[df["rad_complete_channels"], "gross_cpm"] = df.loc[df["rad_complete_channels"], chan_cols].sum(axis=1)

    dose_col = "DOSE EQUIVALENT RATE (nSv/h)"
    df["dose_rate_nsvh"] = clean_dose_rate(df[dose_col]) if dose_col in df.columns else np.nan
    df = df.rename(columns={chan_cols_map[k]: f"cpm_{k.lower()}" for k in CHANNEL_KEYS})

    keep_cols = [
        "utc_hour",
        "rad_complete_channels",
        "gross_cpm",
        "dose_rate_nsvh",
        "cpm_r02",
        "cpm_r03",
        "cpm_r04",
        "cpm_r05",
        "cpm_r06",
        "cpm_r07",
        "cpm_r08",
        "cpm_r09",
    ]
    return df[keep_cols], {"n_raw_rows": int(len(df)), "min_ts": min_ts, "max_ts": max_ts}


def _parse_iem_asos_2026(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df["dt_raw"] = pd.to_datetime(df["valid"], errors="coerce")
    df = df.dropna(subset=["dt_raw"]).copy()
    df["utc_hour"] = df["dt_raw"].dt.round("h")

    df["precip_1h_mm"] = pd.to_numeric(df["p01m"].replace({"T": "0.0", "M": np.nan}), errors="coerce")
    df["temp_c"] = pd.to_numeric(df["tmpc"].replace({"M": np.nan}), errors="coerce")
    df["dewpoint_c"] = pd.to_numeric(df["dwpc"].replace({"M": np.nan}), errors="coerce")
    df["pressure_hpa"] = pd.to_numeric(df["mslp"].replace({"M": np.nan}), errors="coerce")
    df["rel_humidity_pct"] = pd.to_numeric(df["relh"].replace({"M": np.nan}), errors="coerce")

    missing_rh = df["rel_humidity_pct"].isna() & df["temp_c"].notna() & df["dewpoint_c"].notna()
    if missing_rh.any():
        df.loc[missing_rh, "rel_humidity_pct"] = [
            calculate_relative_humidity(t, d)
            for t, d in zip(df.loc[missing_rh, "temp_c"], df.loc[missing_rh, "dewpoint_c"])
        ]

    hourly = df.groupby("utc_hour").agg(
        {
            "precip_1h_mm": "max",
            "pressure_hpa": "mean",
            "temp_c": "mean",
            "dewpoint_c": "mean",
            "rel_humidity_pct": "mean",
        }
    ).reset_index()
    for c in ["pressure_hpa", "temp_c", "dewpoint_c", "rel_humidity_pct"]:
        hourly[c] = hourly[c].round(1)
    return hourly


def _parse_ghcnh_2026(psv_path: Path) -> pd.DataFrame:
    use_cols = [
        "DATE",
        "temperature",
        "temperature_Report_Type",
        "dew_point_temperature",
        "relative_humidity",
        "sea_level_pressure",
        "precipitation",
        "precipitation_Measurement_Code",
        "precipitation_Quality_Code",
        "precipitation_Report_Type",
    ]
    df = pd.read_csv(psv_path, sep="|", usecols=lambda c: c in use_cols, low_memory=False)
    # Isolate routine hourly METAR (FM15), falling back to FM16 only if an hour has no FM15
    df["is_fm15"] = df["temperature_Report_Type"].astype(str) == "FM15"
    df["is_fm16"] = df["temperature_Report_Type"].astype(str) == "FM16"
    sub = df[df["is_fm15"] | df["is_fm16"]].copy()
    sub["dt_raw"] = pd.to_datetime(sub["DATE"], errors="coerce")
    sub = sub.dropna(subset=["dt_raw"]).copy()
    sub["utc_hour"] = sub["dt_raw"].dt.round("h")

    # Prefer FM15 over FM16 when both occur in the same hour to match routine hourly METAR totals
    has_fm15 = sub.groupby("utc_hour")["is_fm15"].transform("any")
    sub = sub[(~has_fm15) | sub["is_fm15"]].copy()

    sub["temp_ghcnh_c"] = pd.to_numeric(sub["temperature"], errors="coerce")
    sub["dewpoint_ghcnh_c"] = pd.to_numeric(sub["dew_point_temperature"], errors="coerce")
    sub["rel_humidity_ghcnh_pct"] = pd.to_numeric(sub["relative_humidity"], errors="coerce")
    sub["pressure_ghcnh_hpa"] = pd.to_numeric(sub["sea_level_pressure"], errors="coerce")

    p_num = pd.to_numeric(sub["precipitation"], errors="coerce")
    p_rep = sub["precipitation_Report_Type"].astype(str)
    is_1h_rep = p_rep.isin(["FM15", "FM16"])
    q_bad = sub["precipitation_Quality_Code"].astype(str).isin(["2", "3", "6", "7"])
    meas_t = sub["precipitation_Measurement_Code"].astype(str) == "T"
    # On valid FM15/FM16 METAR rows, blank precipitation (or non-FM15/FM16 summary rows like FM94_1)
    # without a bad QC flag indicates 0.0 mm hourly METAR rain; FM94_1 multi-hour totals are excluded.
    p_clean = np.where(
        q_bad,
        np.nan,
        np.where(meas_t, 0.0, np.where(is_1h_rep & p_num.notna(), p_num, 0.0)),
    )
    sub["precip_1h_ghcnh_mm"] = p_clean

    hourly = sub.groupby("utc_hour").agg(
        {
            "precip_1h_ghcnh_mm": "max",
            "temp_ghcnh_c": "mean",
            "dewpoint_ghcnh_c": "mean",
            "rel_humidity_ghcnh_pct": "mean",
            "pressure_ghcnh_hpa": "mean",
        }
    ).reset_index()
    for c in ["temp_ghcnh_c", "dewpoint_ghcnh_c", "rel_humidity_ghcnh_pct", "pressure_ghcnh_hpa"]:
        hourly[c] = hourly[c].round(1)
    return hourly


def _parse_openmeteo_2026(json_path: Path) -> pd.DataFrame:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    h = payload["hourly"]
    df = pd.DataFrame(
        {
            "utc_hour": pd.to_datetime(h["time"]),
            "temp_era5_c": pd.to_numeric(h["temperature_2m"], errors="coerce"),
            "dewpoint_era5_c": pd.to_numeric(h["dew_point_2m"], errors="coerce"),
            "rel_humidity_era5_pct": pd.to_numeric(h["relative_humidity_2m"], errors="coerce"),
            "pressure_era5_hpa": pd.to_numeric(h["pressure_msl"], errors="coerce"),
            "precip_1h_era5_mm": pd.to_numeric(h["precipitation"], errors="coerce"),
        }
    )
    return df


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if int(m.sum()) < 24:
        return np.nan
    sa, sb = a.loc[m].astype(float), b.loc[m].astype(float)
    if sa.std() <= 1e-12 or sb.std() <= 1e-12:
        return np.nan
    return round(float(sa.corr(sb)), 4)


def run_prospective_download_and_merge() -> pd.DataFrame:
    os.chdir(PROJECT_ROOT)
    RAW_PROSP_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    retrieval_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"=== Workstream A (Part 1): Downloading 2026 Prospective Data ({retrieval_utc}) ===")

    comp_rows: list[dict[str, Any]] = []
    merged_list: list[pd.DataFrame] = []

    for st in PROSPECTIVE_STATIONS:
        st_id = st["id"]
        city_slug = st["city"].replace(" ", "_")
        city_url = st["city"].replace(" ", "%20")
        rad_url = f"https://radnet.epa.gov/cdx-radnet-rest/api/rest/csv/2026/fixed/{st['state']}/{city_url}"
        rad_filename = f"{st['state']}_{city_slug}_2026.csv"
        rad_path = _download_with_audit(
            rad_url,
            RAW_PROSP_DIR / rad_filename,
            st["name"],
            f"2026 YTD EPA RadNet fixed monitor CSV (retrieved {retrieval_utc})",
        )

        df_rad, rad_meta = _parse_radnet_2026_csv(rad_path)
        if rad_meta["n_raw_rows"] == 0:
            print(f"  [OFFLINE] {st['name']:16s}: 0 RadNet observations in 2026 (header-only CSV)")
            comp_rows.append(
                {
                    "station_id": st_id,
                    "station_name": st["name"],
                    "role": st["role"],
                    "climate": st["climate"],
                    "status_2026": "OFFLINE_2026",
                    "radnet_valid_hours": 0,
                    "grid_hours": 0,
                    "radnet_coverage_pct": 0.0,
                    "min_timestamp_utc": None,
                    "max_timestamp_utc": None,
                    "asos_precip_sum_mm": np.nan,
                    "asos_wet_hours": np.nan,
                    "ghcnh_precip_sum_mm": np.nan,
                    "ghcnh_wet_hours": np.nan,
                    "era5_precip_sum_mm": np.nan,
                    "era5_wet_hours": np.nan,
                    "corr_temp_asos_vs_ghcnh": np.nan,
                    "corr_slp_asos_vs_ghcnh": np.nan,
                    "corr_precip3h_asos_vs_ghcnh": np.nan,
                    "corr_temp_asos_vs_era5": np.nan,
                    "corr_slp_asos_vs_era5": np.nan,
                    "corr_precip3h_asos_vs_era5": np.nan,
                    "washout_corr_asos": np.nan,
                    "washout_corr_ghcnh": np.nan,
                    "washout_corr_era5": np.nan,
                }
            )
            continue

        # Download 3 weather sources for active station
        iem_url = (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
            f"?station={st['iem_call']}&data=tmpc&data=dwpc&data=relh&data=mslp&data=p01m"
            f"&year1=2026&month1=1&day1=1&year2=2026&month2=11&day2=25"
            f"&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
        )
        iem_path = _download_with_audit(
            iem_url,
            RAW_PROSP_DIR / f"iem_asos_{st['iem_call'].lower()}_2026.csv",
            f"{st['name']} (IEM ASOS {st['iem_call']})",
            f"IEM NWS/FAA ASOS routine hourly METAR 2026 YTD (retrieved {retrieval_utc})",
        )

        ghcnh_url = (
            f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/"
            f"hourly/access/by-year/2026/psv/GHCNh_{st['ghcnh_id']}_2026.psv"
        )
        ghcnh_path = _download_with_audit(
            ghcnh_url,
            RAW_PROSP_DIR / f"ghcnh_{st['ghcnh_id'].lower()}_2026.psv",
            f"{st['name']} (NOAA GHCNh {st['ghcnh_id']})",
            f"NOAA NCEI GHCNh hourly PSV 2026 YTD (retrieved {retrieval_utc})",
        )

        om_url = (
            f"https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={st['lat']:.5f}&longitude={st['lon']:.5f}"
            f"&start_date=2026-01-01&end_date=2026-11-23"
            f"&hourly=temperature_2m,dew_point_2m,relative_humidity_2m,pressure_msl,precipitation"
            f"&timezone=UTC"
        )
        om_path = _download_with_audit(
            om_url,
            RAW_PROSP_DIR / f"openmeteo_era5_{st_id}_2026.json",
            f"{st['name']} (Open-Meteo ERA5)",
            f"Open-Meteo ERA5/IFS hourly reanalysis 2026-01-01..2026-11-23 (retrieved {retrieval_utc})",
        )

        df_iem = _parse_iem_asos_2026(iem_path)
        df_ghcnh = _parse_ghcnh_2026(ghcnh_path)
        df_era5 = _parse_openmeteo_2026(om_path)

        max_hour = df_rad["utc_hour"].max()
        grid = pd.date_range("2026-01-01 00:00:00", max_hour, freq="h", name="utc_hour")
        merged = pd.DataFrame(index=grid).reset_index()
        merged = pd.merge(merged, df_rad, on="utc_hour", how="left")
        merged = pd.merge(merged, df_iem, on="utc_hour", how="left")
        merged = pd.merge(merged, df_ghcnh, on="utc_hour", how="left")
        merged = pd.merge(merged, df_era5, on="utc_hour", how="left")

        merged["station_id"] = st["station_id_upper"]
        merged["station_name"] = st["name"]
        merged["year"] = merged["utc_hour"].dt.year
        merged["month"] = merged["utc_hour"].dt.month
        merged["day"] = merged["utc_hour"].dt.day
        merged["hour_utc"] = merged["utc_hour"].dt.hour
        merged["dayofweek"] = merged["utc_hour"].dt.dayofweek
        merged["has_radnet_obs"] = merged["gross_cpm"].notna()
        merged["has_weather_obs"] = merged["temp_c"].notna()
        merged["is_raining"] = merged["precip_1h_mm"] > 0.0

        out_merged = PROCESSED_DIR / f"merged_{st_id}_2026_prospective.csv.gz"
        merged.to_csv(out_merged, compression="gzip", index=False)
        merged_list.append(merged)

        valid_rad = merged["has_radnet_obs"] & merged["rad_complete_channels"].fillna(False)
        n_valid_rad = int(valid_rad.sum())

        # Compute 3h precipitation sums and local excess for weather-source comparison
        roll168 = merged["gross_cpm"].rolling(168, min_periods=24).mean()
        excess_cpm = merged["gross_cpm"] - roll168

        p3_asos = merged["precip_1h_mm"].rolling(3, min_periods=3).sum()
        p3_ghcnh = merged["precip_1h_ghcnh_mm"].rolling(3, min_periods=3).sum()
        p3_era5 = merged["precip_1h_era5_mm"].rolling(3, min_periods=3).sum()

        w_corr_asos = _safe_corr(excess_cpm, np.sqrt(np.maximum(0.0, p3_asos)))
        w_corr_ghcnh = _safe_corr(excess_cpm, np.sqrt(np.maximum(0.0, p3_ghcnh)))
        w_corr_era5 = _safe_corr(excess_cpm, np.sqrt(np.maximum(0.0, p3_era5)))

        row = {
            "station_id": st_id,
            "station_name": st["name"],
            "role": st["role"],
            "climate": st["climate"],
            "status_2026": "ACTIVE",
            "radnet_valid_hours": n_valid_rad,
            "grid_hours": int(len(merged)),
            "radnet_coverage_pct": round(100.0 * n_valid_rad / len(merged), 2),
            "min_timestamp_utc": str(rad_meta["min_ts"]),
            "max_timestamp_utc": str(rad_meta["max_ts"]),
            "asos_precip_sum_mm": round(float(merged["precip_1h_mm"].sum(skipna=True)), 1),
            "asos_wet_hours": int((merged["precip_1h_mm"] >= 0.1).sum()),
            "ghcnh_precip_sum_mm": round(float(merged["precip_1h_ghcnh_mm"].sum(skipna=True)), 1),
            "ghcnh_wet_hours": int((merged["precip_1h_ghcnh_mm"] >= 0.1).sum()),
            "era5_precip_sum_mm": round(float(merged["precip_1h_era5_mm"].sum(skipna=True)), 1),
            "era5_wet_hours": int((merged["precip_1h_era5_mm"] >= 0.1).sum()),
            "corr_temp_asos_vs_ghcnh": _safe_corr(merged["temp_c"], merged["temp_ghcnh_c"]),
            "corr_slp_asos_vs_ghcnh": _safe_corr(merged["pressure_hpa"], merged["pressure_ghcnh_hpa"]),
            "corr_precip3h_asos_vs_ghcnh": _safe_corr(p3_asos, p3_ghcnh),
            "corr_temp_asos_vs_era5": _safe_corr(merged["temp_c"], merged["temp_era5_c"]),
            "corr_slp_asos_vs_era5": _safe_corr(merged["pressure_hpa"], merged["pressure_era5_hpa"]),
            "corr_precip3h_asos_vs_era5": _safe_corr(p3_asos, p3_era5),
            "washout_corr_asos": w_corr_asos,
            "washout_corr_ghcnh": w_corr_ghcnh,
            "washout_corr_era5": w_corr_era5,
        }
        comp_rows.append(row)
        print(
            f"  [ACTIVE]  {st['name']:16s}: {n_valid_rad:4d}/{len(merged):4d} hrs "
            f"({row['radnet_coverage_pct']:5.1f}%), max={rad_meta['max_ts']}, "
            f"Rain(ASOS/GHCNh/ERA5)={row['asos_precip_sum_mm']:.0f}/{row['ghcnh_precip_sum_mm']:.0f}/{row['era5_precip_sum_mm']:.0f} mm, "
            f"Washout r={w_corr_asos:.3f}/{w_corr_ghcnh:.3f}/{w_corr_era5:.3f}"
        )

    # Pooled summary row across all 10 active stations
    df_all = pd.concat(merged_list, ignore_index=True)
    active_df = pd.DataFrame([r for r in comp_rows if r["status_2026"] == "ACTIVE"])
    p3_a = df_all.groupby("station_id")["precip_1h_mm"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    p3_g = df_all.groupby("station_id")["precip_1h_ghcnh_mm"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    p3_e = df_all.groupby("station_id")["precip_1h_era5_mm"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    exc_all = df_all.groupby("station_id")["gross_cpm"].transform(lambda s: s - s.rolling(168, min_periods=24).mean())

    pooled_row = {
        "station_id": "POOLED_ACTIVE_10",
        "station_name": "Pooled 10 Active Stations",
        "role": "all_active",
        "climate": "7 Koppen Regimes",
        "status_2026": "POOLED_10_ACTIVE",
        "radnet_valid_hours": int(active_df["radnet_valid_hours"].sum()),
        "grid_hours": int(active_df["grid_hours"].sum()),
        "radnet_coverage_pct": round(100.0 * active_df["radnet_valid_hours"].sum() / active_df["grid_hours"].sum(), 2),
        "min_timestamp_utc": str(active_df["min_timestamp_utc"].min()),
        "max_timestamp_utc": str(active_df["max_timestamp_utc"].max()),
        "asos_precip_sum_mm": round(float(active_df["asos_precip_sum_mm"].sum()), 1),
        "asos_wet_hours": int(active_df["asos_wet_hours"].sum()),
        "ghcnh_precip_sum_mm": round(float(active_df["ghcnh_precip_sum_mm"].sum()), 1),
        "ghcnh_wet_hours": int(active_df["ghcnh_wet_hours"].sum()),
        "era5_precip_sum_mm": round(float(active_df["era5_precip_sum_mm"].sum()), 1),
        "era5_wet_hours": int(active_df["era5_wet_hours"].sum()),
        "corr_temp_asos_vs_ghcnh": _safe_corr(df_all["temp_c"], df_all["temp_ghcnh_c"]),
        "corr_slp_asos_vs_ghcnh": _safe_corr(df_all["pressure_hpa"], df_all["pressure_ghcnh_hpa"]),
        "corr_precip3h_asos_vs_ghcnh": _safe_corr(p3_a, p3_g),
        "corr_temp_asos_vs_era5": _safe_corr(df_all["temp_c"], df_all["temp_era5_c"]),
        "corr_slp_asos_vs_era5": _safe_corr(df_all["pressure_hpa"], df_all["pressure_era5_hpa"]),
        "corr_precip3h_asos_vs_era5": _safe_corr(p3_a, p3_e),
        "washout_corr_asos": _safe_corr(exc_all, np.sqrt(np.maximum(0.0, p3_a))),
        "washout_corr_ghcnh": _safe_corr(exc_all, np.sqrt(np.maximum(0.0, p3_g))),
        "washout_corr_era5": _safe_corr(exc_all, np.sqrt(np.maximum(0.0, p3_e))),
    }
    comp_rows.append(pooled_row)

    df_comp = pd.DataFrame(comp_rows)
    out_comp = PROCESSED_DIR / "prospective_2026_weather_comparison.csv"
    df_comp.to_csv(out_comp, index=False)
    print(f"\nSaved 3-source 2026 weather comparison to {out_comp}")
    return df_comp


if __name__ == "__main__":
    run_prospective_download_and_merge()
