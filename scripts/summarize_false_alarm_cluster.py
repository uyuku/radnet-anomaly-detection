"""
Describes the largest group of false alarms on the test years: San Diego, May to August 2025.

The period was chosen after looking at the false alarms per month (baseline_per_month.csv), so
this is a description of the result. No threshold or model depends on it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
STATION, MONTHS = "ca_san_diego", ["2025-05", "2025-06", "2025-07", "2025-08"]
DETECTORS = ["B4c_RadonProjection_Combined", "ML_Tier4_PhysicsNuclear"]
BUDGET = 10.0
CHANNELS = [f"cpm_r0{i}" for i in range(2, 10)]
AFTERNOON_UTC = {22, 23, 0, 1, 2, 3}  # 14 to 20 h Pacific Standard Time


def summarize() -> pd.DataFrame:
    months = pd.read_csv(PROCESSED / "baseline_per_month.csv")
    months = months[(months["split"] == "test") & (months["operating_point_type"] == "matched_fa_budget") & (months["operating_target"] == BUDGET)]
    limits = pd.read_csv(PROCESSED / "baseline_matched_fa_table.csv")
    limits = limits[limits["val_fa_budget_per_yr"] == BUDGET].set_index("detector_id")["threshold_tau"]
    scores = pd.read_csv(
        PROCESSED / "test_scores_hourly.csv.gz", usecols=["station_id", "dt", "year_month", "is_valid", *(f"score_cln__{d}" for d in DETECTORS)], parse_dates=["dt"]
    )
    scores = scores[(scores["station_id"] == STATION) & scores["year_month"].isin(MONTHS) & scores["is_valid"].astype(bool)].set_index("dt")

    counts = pd.read_csv(PROCESSED / f"merged_{STATION}_2017_2025.csv.gz", usecols=["utc_hour", "precip_1h_mm", *CHANNELS], parse_dates=["utc_hour"]).set_index("utc_hour")
    past = counts[CHANNELS].rolling(168, min_periods=72)
    excess = counts[CHANNELS] - past.mean().shift(1)

    rows = []
    for detector in DETECTORS:
        own = months[months["detector_id"] == detector]
        cluster = own[(own["station_id"] == STATION) & own["year_month"].isin(MONTHS)]["false_alarm_episodes"].sum()
        hours = scores.index[scores[f"score_cln__{detector}"] >= limits[detector]]
        if hours.empty:
            raise ValueError(f"No alarm hours of {detector} at {STATION} in {MONTHS}")
        mean = excess.loc[hours].mean()
        rows.append(
            {
                "detector_id": detector,
                "false_alarms_test": int(own["false_alarm_episodes"].sum()),
                "false_alarms_cluster": int(cluster),
                "cluster_share_pct": round(100.0 * cluster / own["false_alarm_episodes"].sum(), 2),
                "alarm_hours": len(hours),
                "afternoon_hours_pct": round(100.0 * pd.Index(hours.hour).isin(AFTERNOON_UTC).mean(), 2),
                "rain_hours_pct": round(100.0 * (counts.loc[hours, "precip_1h_mm"] > 0).mean(), 2),
                "gross_excess_cpm": round(float(mean.sum()), 2),
                **{f"excess_{c[4:]}_cpm": round(float(mean[c]), 2) for c in CHANNELS},
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = summarize()
    table.to_csv(PROCESSED / "false_alarm_cluster_san_diego_2025.csv", index=False)
    print(table.T.to_string())
