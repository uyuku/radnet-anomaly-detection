"""
Fits the dose-rate coupling slope (nSv/h per CPM) from radon washout hours and spreads it
over the 8 channels with ICRP-74 dose conversion and NaI(Tl) efficiency.

The slopes feed the Tier 4 dose residual, so they use the 2017-2020 fit fold only.
`compute_train_only_baselines.py` imports `fit_dose_slope` and stores the result in the
baseline file; this script writes the regression table for the report.

Saves: data/processed/dose_rate_cpm_regression_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from src.nuclear_physics import (
    DEFAULT_RADON_BASIS,
    compute_channel_dose_response_vector,
)
from src.runtime_config import LazyBaselines

FIT_FOLD_END = "2021-01-01"

STATIONS = [
    {"id": "al_birmingham", "name": "Birmingham, AL"},
    {"id": "dc_washington", "name": "Washington, DC"},
    {"id": "ca_san_diego", "name": "San Diego, CA"},
    {"id": "tx_dallas", "name": "Dallas, TX"},
    {"id": "fl_tampa", "name": "Tampa, FL"},
]


def select_washout_dose_excess(df_merged: pd.DataFrame, end_dt: str = FIT_FOLD_END) -> pd.DataFrame:
    """
    Returns the rain hours before `end_dt` with a gross excess of at least 100 CPM and a
    positive dose excess over the causal 168 h median (`cpm_excess`, `dose_excess`).
    """
    df = df_merged.copy()
    df["dt"] = pd.to_datetime(df["utc_hour"])
    df = df[df["dt"] < end_dt].sort_values("dt").reset_index(drop=True)
    df["cpm_excess"] = df["gross_cpm"] - df["gross_cpm"].rolling(168, min_periods=72).median()
    df["dose_excess"] = df["dose_rate_nsvh"] - df["dose_rate_nsvh"].rolling(168, min_periods=72).median()
    mask = (
        (df["precip_1h_mm"] >= 1.0)
        & (df["cpm_excess"] >= 100.0)
        & (df["dose_excess"] > 0.0)
        & df["has_radnet_obs"].fillna(False).astype(bool)
        & df["rad_complete_channels"].fillna(False).astype(bool)
    )
    return df.loc[mask, ["dt", "cpm_excess", "dose_excess"]].dropna()


def fit_dose_slope(df_merged: pd.DataFrame, end_dt: str = FIT_FOLD_END):
    """Fits dose excess against gross excess on washout hours; returns (regression, table)."""
    sub = select_washout_dose_excess(df_merged, end_dt)
    if len(sub) <= 10:
        raise ValueError(f"Only {len(sub)} washout hours before {end_dt}; cannot fit a dose slope.")
    return stats.linregress(sub["cpm_excess"], sub["dose_excess"]), sub


def run_dose_calibration() -> pd.DataFrame:
    baselines = LazyBaselines()
    results = []
    pooled = []

    for st in STATIONS:
        reg, sub = fit_dose_slope(pd.read_csv(f"data/processed/merged_{st['id']}_2017_2025.csv.gz"))
        ci_95 = 1.96 * reg.stderr
        slope = round(float(reg.slope), 5)
        if abs(slope - float(baselines[st["id"]]["k_dose_slope"])) > 1e-9:
            raise RuntimeError("Baseline file is out of date. Run: python src/compute_train_only_baselines.py")
        k_vec = compute_channel_dose_response_vector(
            slope, np.asarray(baselines[st["id"]]["radon_washout_basis"], dtype=float)
        )
        row = {
            "Station_ID": st["id"],
            "Station_Name": st["name"],
            "Fit_Period": "2017-2020",
            "Rain_Hours_Analyzed": len(sub),
            "Slope_nSvh_per_CPM": slope,
            "Intercept_nSvh": round(float(reg.intercept), 2),
            "R_Squared": round(float(reg.rvalue ** 2), 3),
            "Std_Err": round(float(reg.stderr), 6),
            "CI95_Lower": round(float(reg.slope - ci_95), 5),
            "CI95_Upper": round(float(reg.slope + ci_95), 5),
            "P_Value": float(reg.pvalue),
        }
        for ch_idx in range(8):
            row[f"k_dose_r0{ch_idx+2}"] = round(float(k_vec[ch_idx]), 6)
        results.append(row)
        pooled.append(sub)

    # Pooled network regression
    df_pool = pd.concat(pooled, ignore_index=True)
    reg_pool = stats.linregress(df_pool["cpm_excess"], df_pool["dose_excess"])
    ci_95_pool = 1.96 * reg_pool.stderr
    pool_slope = round(float(reg_pool.slope), 5)
    k_vec_pool = compute_channel_dose_response_vector(pool_slope, DEFAULT_RADON_BASIS)
    pool_row = {
        "Station_ID": "pooled_network",
        "Station_Name": "Pooled Network (5 Stations)",
        "Fit_Period": "2017-2020",
        "Rain_Hours_Analyzed": len(df_pool),
        "Slope_nSvh_per_CPM": pool_slope,
        "Intercept_nSvh": round(float(reg_pool.intercept), 2),
        "R_Squared": round(float(reg_pool.rvalue ** 2), 3),
        "Std_Err": round(float(reg_pool.stderr), 6),
        "CI95_Lower": round(float(reg_pool.slope - ci_95_pool), 5),
        "CI95_Upper": round(float(reg_pool.slope + ci_95_pool), 5),
        "P_Value": float(reg_pool.pvalue),
    }
    for ch_idx in range(8):
        pool_row[f"k_dose_r0{ch_idx+2}"] = round(float(k_vec_pool[ch_idx]), 6)
    results.append(pool_row)

    out_df = pd.DataFrame(results)
    out_csv = Path("data/processed/dose_rate_cpm_regression_summary.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"Saved channel-resolved dose-rate coupling calibration to {out_csv}")
    print(out_df.to_string(index=False))
    return out_df


if __name__ == "__main__":
    run_dose_calibration()
