"""
Comparison of the final report with the November 2026 draft: for every number that was also in
the draft, whether it changed and why.
"""

from __future__ import annotations

import re

import pandas as pd

OTHER = (
    "Other plumes. The draft's catalog was not in the hand-over and the original program does not reproduce it: with the downloaded data it places 158 and 92 plumes in the fit "
    "and validation years instead of 169 and 81, and the spectra of its test plumes changed with every start because of a seed from Python's hash()."
)
CATALOG = f"{OTHER} With equal plumes the original and the corrected program give the same result (docs/original_vs_corrected_code.csv)."
REGRESSION = (
    f"{OTHER} In addition, missing weather values are no longer filled; with equal plumes this changes detection by up to 7 points and false alarms by up to 5 per year "
    "(docs/original_vs_corrected_code.csv)."
)
MODEL = (
    f"{OTHER} In addition, the dose slope now comes from 2017-2020 only and missing values are no longer filled; with equal plumes this changes the detection of Tier 4 by at most "
    "1 point and its false alarms by at most 2 per year (docs/original_vs_corrected_code.csv)."
)
RULES = (
    f"{OTHER} In addition, the CUSUM is now set to zero at filter changes, which moves the threshold of the CUSUM and of the combined score; with equal plumes the combined score at ten "
    "false alarms on validation data changes from 86.0% at 1.81 to 95.5% at 12.17 (docs/original_vs_corrected_code.csv)."
)
HYBRID = f"{RULES} The Tier 4 part was fitted again with the new plumes and the corrected dose slope."
TRANSFER = (
    f"{OTHER} The dose slope and the handling of missing values also changed. The transfer tests were not repeated with the original program, so the two parts cannot be separated."
)
SVM = f"{OTHER} With equal plumes the corrected dose slope changes the false alarms of this detector by at most 0.6 per year (docs/original_vs_corrected_code.csv)."
TYPED = "Draft value was typed and does not agree with the downloaded files."
STORMS = "Storm selection no longer uses back-filled count rates."
HOURS_2026 = "The files of 2026 were downloaded again and contain 127 more valid hours, all in September to November. The number of alarms is the same."
WEATHER_2026 = "The weather files of 2026 were downloaded again; the files of the draft were not in the hand-over, so the difference cannot be traced."

# First match wins: (pattern for claim, pattern for source file, cause)
CAUSES: list[tuple[str, str, str]] = [
    (r"^passage hours as label", "", "Not confirmed. The project's own table of October 2026 (docs/threshold_diagnosis.md, 1d) already gave 27.79 false alarms per year and 99.0% for this case, so the draft value came from another calculation."),
    (r"photopeak efficiency, hand", "", "Draft value did not follow from the quantities in the same table."),
    (r"2026", r"station_hours", HOURS_2026),
    (r"^(Birmingham|Washington|San Diego|Dallas|Tampa).*mean dry", r"station_hours", "The draft took the mean of the 24 hourly means (diurnal_cycle_summary.csv); the report gives the mean of all dry hours."),
    ("", r"station_hours", TYPED),
    ("", r"rain_event_decay", STORMS),
    (r"false alarms, dry", r"baseline_continuous_roc", "The draft used dry-weather statistics of 2017-2022; the code uses the fit period 2017-2020, as stated in the text."),
    (r"Rolling 3 sigma: false alarms", r"prospective_2026", HOURS_2026),
    (r"2026 (rain|correlation)", r"prospective_2026", WEATHER_2026),
    (r"Rolling 3 sigma|Stage 1: |^B4c", r"prospective_2026|akkuyu|stage2_", CATALOG),
    (r"H1: (false alarms|number)", r"akkuyu", f"{MODEL} All alarms come from the tree model; the synthetic background is the same, since the 7-day rule gives the same 65 alarms."),
    ("", r"baseline_continuous_roc", CATALOG),
    (r"plume hours in training", "", OTHER),
    ("", r"injection_catalog|filter_age|counting_noise", OTHER),
    (r"^B3", r"baseline_", REGRESSION),
    (r"^B6c", r"baseline_", SVM),
    (r"trained without|left out|normalised|as trained|, B4c: ", r"loso|loco|tampa_gain_drift_hyp|gain_drift_monitor", TRANSFER),
    (r"^(?=.*(B1|B2|B4|B5|B7|Tier 1|Tier 2|Tier 3|MLP))(?!.*Tier 4)", r"baseline_|benchmark_|rigorous_|artifact_|eval_", CATALOG),
    (r"^(Window ratio|Post-rain decay|Stage 1 alone)", r"stage2_", CATALOG),
    (r"Hybrid|H1|H2", r"hybrid_|prospective_2026|gain_drift|akkuyu", HYBRID),
    (r"Tier 4|trained without Tampa", r"stage2_|hybrid_|prospective_2026|gain_drift|akkuyu", MODEL),
    ("", r"stage2_|hybrid_|prospective_2026|gain_drift|akkuyu", RULES),
    ("", r"artifact_|benchmark_|baseline_|ml_ablation|rigorous_|threshold_|uncertainty_|loso|loco|tampa|stage3|post_hoc|val_test|importance|adaptive", MODEL),
    ("", r"spectroscopic", "New plume catalog and thresholds."),
    (r"natural spread", r"fukushima", "Draft value was typed; it is close to the spread of the gross count rate, not of R03."),
    ("", r"fukushima", "The draft assumed a photopeak efficiency of 2.5%, which contradicts the detector model, and applied the particulate fraction twice."),
    ("", r"alarm", "New sample from the alarms of the refitted models."),
]


def _number(text: str) -> tuple[float, int] | None:
    """Value and number of decimals of a printed number."""
    match = re.fullmatch(r"([+-]?\d[\d,]*)(?:\.(\d+))?%?", str(text).strip())
    return None if match is None else (float(str(text).strip().rstrip("%").replace(",", "")), len(match.group(2) or ""))


def drift_table(values: pd.DataFrame) -> pd.DataFrame:
    """One row per number with a draft value: draft, final, status and cause."""
    rows = []
    for _, row in values[values["draft_value"] != ""].drop_duplicates("claim").iterrows():
        old = _number(row["draft_value"])
        if old is None:
            raise ValueError(f"Draft value of {row['claim']!r} is not a number: {row['draft_value']!r}")
        decimals = min(old[1], (_number(row["value"]) or old)[1])  # both numbers at the coarser of the two roundings
        same = abs(float(row["raw_value"]) - old[0]) < 0.5 * 10.0**-decimals + 1e-9
        cause = ""
        if not same:
            cause = next((c for claim, source, c in CAUSES if re.search(claim, row["claim"]) and re.search(source, row["source"])), "")
            if not cause:
                raise ValueError(f"No cause given for the change of {row['claim']!r} ({row['source']})")
        rows.append(
            {
                "section": row["section"],
                "claim": row["claim"],
                "draft_value": row["draft_value"],
                "final_value": row["value"],
                "status": "unchanged" if same else "changed",
                "cause": cause,
                "source": row["source"],
            }
        )
    return pd.DataFrame(rows)
