"""
Counts the hours behind every station in one table: grid, valid, synchronous and rain hours,
hours per data split, and the mean dry-weather gross count rate.

Output: data/processed/station_hours_summary.csv (one row per station and period).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parent.parent / "data/processed"
STATIONS = (
    "al_birmingham", "dc_washington", "ca_san_diego", "tx_dallas", "fl_tampa",
    "az_phoenix", "ne_omaha", "hi_honolulu", "ak_anchorage", "la_baton_rouge", "vt_burlington",
)
SPLITS = {"fit": ("2017", "2021"), "validation": ("2021", "2023"), "test": ("2023", "2026")}


def summarize(df: pd.DataFrame) -> dict:
    """Hour counts of one merged station file. Dry means no rain in the hour and the 24 h before it."""
    hours = pd.to_datetime(df["utc_hour"])
    gross = df["gross_cpm"].notna()
    valid = gross & df["rad_complete_channels"].fillna(False).astype(bool)
    rain = df["precip_1h_mm"].fillna(0.0) > 0.0
    dry = valid & (df["precip_1h_mm"] == 0.0) & (df["precip_1h_mm"].rolling(24, min_periods=12).sum() == 0.0)
    row = {
        "grid_hours": len(df),
        "radnet_hours": int(gross.sum()),
        "valid_hours": int(valid.sum()),
        "synchronous_hours": int((gross & df["temp_c"].notna()).sum()),
        "rain_hours": int((gross & rain).sum()),
        "precip_total_mm": round(float(df["precip_1h_mm"].sum()), 1),
        "dry_hours": int(dry.sum()),
        "dry_gross_mean_cpm": round(float(df.loc[dry, "gross_cpm"].mean()), 1),
    }
    for name, (start, end) in SPLITS.items():
        row[f"{name}_valid_hours"] = int((valid & (hours >= start) & (hours < end)).sum())
    return row


def main() -> None:
    rows = []
    for station in STATIONS:
        for period in ("2017_2025", "2026_prospective"):
            path = PROCESSED / f"merged_{station}_{period}.csv.gz"
            if period == "2026_prospective" and station == "tx_dallas":
                continue  # the Dallas monitor was offline in 2026
            df = pd.read_csv(path)
            name = str(df["station_name"].dropna().iloc[0])
            rows.append({"station_id": station, "station_name": name, "period": "2026" if period.startswith("2026") else "2017_2025", **summarize(df)})
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "station_hours_summary.csv", index=False)
    print(out.to_string(index=False))
    print(out.groupby("period")[["grid_hours", "radnet_hours", "valid_hours", "synchronous_hours", "rain_hours"]].sum())


if __name__ == "__main__":
    main()
