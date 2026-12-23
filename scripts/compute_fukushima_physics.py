"""
Expected signal of the Fukushima plume of March 2011 at a RadNet station, compared with the noise
at Honolulu before the event.

Two paths are estimated for I-131: the dose rate from the passing cloud and the activity that
collects on the sampler filter in front of the detector. The filter signal uses the project's own
detector model (families A and B in src/detector_response.py) and an assumed air flow.

Outputs:
- data/processed/fukushima_physics_recomputation.json
- docs/fukushima_physics_derivation.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector_response import DetectorGeometryParams, compute_nuclide_template
from src.operating_threshold import load_fa_budget_thresholds

PROCESSED = ROOT / "data" / "processed"

# Highest particulate I-131 concentration reported for the United States (Thakur et al., 2012)
AIR_BQ_M3 = 0.031
# Federal Guidance Report No. 12, Table III.1, air submersion, I-131 (Sv m3 Bq-1 s-1)
SUBMERSION_SV = 1.82e-14
# Assumptions: air flow of a RadNet sampler, 35 cubic feet per minute (30-40), and retention of
# particles by the glass-fibre filter. EPA does not publish the flow of the fixed stations.
FLOW_M3_H, FLOW_RANGE = 60.0, (51.0, 68.0)
RETENTION, RETENTION_RANGE = 0.95, (0.90, 1.00)
HOURS = 24.0

EVENT = ("2011-03-11 05:47:00", "2011-04-30 23:59:00")
TIER4 = "Tier 4 (Physics-Motivated Nuclear)"


def counts_per_decay() -> dict[str, dict[str, float]]:
    """Counts per I-131 decay on the filter in R03 and in R02-R09 for both detector models."""
    geometry = {
        "A": DetectorGeometryParams(standoff_cm=1.4, filter_radius_cm=2.0, al_window_mm=0.8),
        "B": DetectorGeometryParams(standoff_cm=1.8, filter_radius_cm=2.15, al_window_mm=1.0),
    }
    result = {}
    for family, params in geometry.items():
        shares, _, total = compute_nuclide_template(nuclide="I-131", family=family, params=params, n_histories_per_line=40000, seed=42)
        result[family] = {"r03": float(total * shares[2]), "gross": float(total * shares[1:].sum())}
    return result


def filter_signal(efficiency: dict[str, dict[str, float]], window: str) -> tuple[float, float, float]:
    """CPM after HOURS at AIR_BQ_M3: mean of both detector models, lowest and highest value."""
    values = [e[window] for e in efficiency.values()]
    unit = HOURS * AIR_BQ_M3 * 60.0
    return (
        unit * FLOW_M3_H * RETENTION * float(np.mean(values)),
        unit * FLOW_RANGE[0] * RETENTION_RANGE[0] * min(values),
        unit * FLOW_RANGE[1] * RETENTION_RANGE[1] * max(values),
    )


def honolulu_alarms(hours: pd.DataFrame, summary: pd.DataFrame) -> dict[str, object]:
    """Tier 4 alarms at Honolulu during the event window."""
    tier4 = summary[(summary["station_id"] == "hi_honolulu") & (summary["detector"] == TIER4)].iloc[0]
    alarms = hours[(hours["alarm_t4"] == 1) & hours["dt"].between(*EVENT) & hours["has_radnet_obs"]]
    others = ["alarm_t1", "alarm_t2", "alarm_t3", "alarm_b4c"]
    records = [
        {
            "dt": str(r["dt"]),
            "gross_cpm": float(r["gross_cpm"]),
            "precip_1h_mm": float(r["precip_1h_mm"]),
            "hours_since_rain": float(r["hours_since_rain"]),
            "score_t4": round(float(r["score_t4"]), 4),
            "other_detector": bool(r[others].sum() > 0),
        }
        for _, r in alarms.iterrows()
    ]
    return {
        "event_alarms": int(tier4["event_alarms"]),
        "first_alarm_utc": str(tier4["first_alarm_utc"]),
        "threshold": round(load_fa_budget_thresholds(5.0)[TIER4], 4),
        "alarm_hours": records,
    }


def main() -> None:
    dose = AIR_BQ_M3 * SUBMERSION_SV * 1e12 * 3600.0  # pSv/h
    slopes = pd.read_csv(PROCESSED / "dose_rate_cpm_regression_summary.csv").set_index("Station_ID")
    slope = float(slopes.loc["pooled_network", "Slope_nSvh_per_CPM"])

    efficiency = counts_per_decay()
    r03, r03_low, r03_high = filter_signal(efficiency, "r03")
    gross, gross_low, gross_high = filter_signal(efficiency, "gross")

    hours = pd.read_csv(PROCESSED / "real_event_fukushima_evaluation.csv")
    hours = hours[hours["station_id"] == "hi_honolulu"]
    dry = hours[(hours["dt"] < "2011-03-11") & hours["has_radnet_obs"] & (hours["precip_1h_mm"] == 0.0)]
    natural_r03, natural_gross = float(dry["cpm_r03"].std()), float(dry["gross_cpm"].std())
    limit = 3.0 * natural_r03 / r03 * AIR_BQ_M3 * 1000.0  # mBq/m3 for a signal of three standard deviations after HOURS

    result = {
        "submersion_dose": {
            "air_concentration_mbq_m3": AIR_BQ_M3 * 1000.0,
            "coefficient_sv_m3_per_bq_s": SUBMERSION_SV,
            "dose_rate_submersion_psvh": round(dose, 3),
            "slope_nsvh_per_cpm": slope,
            "ambient_excess_cpm_submersion": round(dose / 1000.0 / slope, 4),
        },
        "filter_accumulation": {
            "hours": HOURS,
            "flow_m3_h": FLOW_M3_H,
            "flow_range_m3_h": FLOW_RANGE,
            "retention": RETENTION,
            "retention_range": RETENTION_RANGE,
            "activity_on_filter_bq": round(FLOW_M3_H * HOURS * AIR_BQ_M3 * RETENTION, 2),
            "counts_per_decay": {k: {w: round(x, 4) for w, x in v.items()} for k, v in efficiency.items()},
            "r03_cpm": round(r03, 1),
            "r03_cpm_range": [round(r03_low, 1), round(r03_high, 1)],
            "gross_cpm": round(gross, 1),
            "gross_cpm_range": [round(gross_low, 1), round(gross_high, 1)],
            "limit_mbq_m3": round(limit, 2),
        },
        "honolulu_before_event": {
            "dry_hours": len(dry),
            "r03_mean_cpm": round(float(dry["cpm_r03"].mean()), 1),
            "r03_counting_noise_cpm": round(float(np.sqrt(dry["cpm_r03"].mean() / 60.0)), 2),
            "r03_natural_sd_cpm": round(natural_r03, 1),
            "gross_mean_cpm": round(float(dry["gross_cpm"].mean()), 1),
            "gross_counting_noise_cpm": round(float(np.sqrt(dry["gross_cpm"].mean() / 60.0)), 2),
            "gross_natural_sd_cpm": round(natural_gross, 1),
        },
        "honolulu_event_alarms": honolulu_alarms(hours, pd.read_csv(PROCESSED / "real_event_fukushima_station_summary.csv")),
    }
    (PROCESSED / "fukushima_physics_recomputation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_note(result)
    print(json.dumps(result, indent=2))


def write_note(result: dict) -> None:
    """Short derivation for docs/."""
    sub, fil, hon, alarms = (result[k] for k in ("submersion_dose", "filter_accumulation", "honolulu_before_event", "honolulu_event_alarms"))
    listing = "\n".join(
        f"| {a['dt']} | {a['score_t4']:.4f} | {a['gross_cpm']:.0f} | {a['precip_1h_mm']:.1f} | {a['hours_since_rain']:.0f} | {'yes' if a['other_detector'] else 'no'} |" for a in alarms["alarm_hours"]
    )
    table = f"\n| Hour (UTC) | Tier 4 score | Gross (CPM) | Rain (mm) | Hours since rain | Tier 1, 2, 3 or B4c also in alarm |\n|---|---:|---:|---:|---:|---|\n{listing}\n" if listing else ""
    eff = fil["counts_per_decay"]
    text = f"""# Expected signal of the Fukushima plume at a RadNet station

Written by `scripts/compute_fukushima_physics.py`. Do not edit by hand.

## 1. Passing cloud

The highest particulate I-131 concentration in the United States was {sub['air_concentration_mbq_m3']:.0f} mBq/m³ (Thakur et al., 2012). With the coefficient of Federal Guidance Report 12
for submersion ({sub['coefficient_sv_m3_per_bq_s']:.2e} Sv m³ Bq⁻¹ s⁻¹) the dose rate is {sub['dose_rate_submersion_psvh']:.2f} pSv/h. At {sub['slope_nsvh_per_cpm']:.4f} nSv/h per CPM
(washout regression, 2017–2020) this is {sub['ambient_excess_cpm_submersion']:.2f} CPM and cannot be measured.

## 2. Activity on the filter

- Air flow {fil['flow_m3_h']:.0f} m³/h (range {fil['flow_range_m3_h'][0]:.0f}–{fil['flow_range_m3_h'][1]:.0f}). This is an assumption; EPA does not publish the value.
- Retention of particles {fil['retention']:.2f} (range {fil['retention_range'][0]:.2f}–{fil['retention_range'][1]:.2f}), also an assumption. The concentration above is already the particulate part, so gaseous iodine is not included.
- Activity after {fil['hours']:.0f} hours at the highest concentration: {fil['activity_on_filter_bq']:.1f} Bq (decay during collection neglected, 4%).
- Counts per decay in R03: {eff['A']['r03']:.3f} (family A) and {eff['B']['r03']:.3f} (family B).
- Signal in R03: {fil['r03_cpm']:.0f} CPM (range {fil['r03_cpm_range'][0]:.0f}–{fil['r03_cpm_range'][1]:.0f}); in R02–R09: {fil['gross_cpm']:.0f} CPM (range {fil['gross_cpm_range'][0]:.0f}–{fil['gross_cpm_range'][1]:.0f}).

The November version assumed a photopeak efficiency of 2.5% and multiplied the particulate concentration again by a particulate fraction of 25%. The first value
contradicts the detector model of this project and the second counts the same loss twice.

## 3. Comparison with Honolulu, January 1 to March 10, 2011 ({hon['dry_hours']} dry hours)

| | R03 (CPM) | R02–R09 (CPM) |
|---|---:|---:|
| Mean | {hon['r03_mean_cpm']:.0f} | {hon['gross_mean_cpm']:.0f} |
| Counting noise of one hour | {hon['r03_counting_noise_cpm']:.1f} | {hon['gross_counting_noise_cpm']:.1f} |
| Natural spread (standard deviation) | {hon['r03_natural_sd_cpm']:.0f} | {hon['gross_natural_sd_cpm']:.0f} |

A signal of three standard deviations in R03 after {fil['hours']:.0f} hours needs about {fil['limit_mbq_m3']:.1f} mBq/m³. The concentration at Honolulu was not measured by the station itself, so
the absence or presence of an alarm does not test the detectors.

## 4. Tier 4 at Honolulu during the event

Threshold {alarms['threshold']:.4f} (5 false alarms per station-year on 2021–2022). Alarm hours between March 11 and April 30, 2011: {alarms['event_alarms']}.
{table}"""
    (ROOT / "docs" / "fukushima_physics_derivation.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
