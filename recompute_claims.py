"""
Checks the numbers in the final report and in README.md.

1. Recomputes key results from the hourly data and the exported scores with code that is
   independent of the evaluation scripts, and compares them with the result tables.
2. Rebuilds the list of all numbers in the report from the result tables and compares it with
   docs/report_values.csv.
3. Checks that every listed number is printed in report.tex and report.docx, and that the
   results block of README.md is current.

    python recompute_claims.py                    all checks (needs data/processed)
    python recompute_claims.py --documents-only   step 3 only (no data needed)

Exits with 1 if any check fails.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "report_work"))

from report_values import plain  # noqa: E402

DATA = ROOT / "data/processed"
FINAL = ROOT / "report_work/final"
VALUES_CSV = ROOT / "docs/report_values.csv"
HOURS_PER_YEAR = 8766.0
PRIMARY = ["al_birmingham", "dc_washington", "ca_san_diego", "tx_dallas", "fl_tampa"]
CHANNELS = [f"cpm_r0{i}" for i in range(2, 10)]
README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"


class Checks:
    """Collects comparisons and prints them as a table."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, float, float, bool]] = []

    def compare(self, name: str, recomputed: float, reported: float, tolerance: float = 0.0) -> None:
        same = abs(float(recomputed) - float(reported)) <= tolerance + 1e-9
        self.rows.append((name, float(recomputed), float(reported), same))

    @property
    def failed(self) -> list[str]:
        return [f"{name}: recomputed {a:g}, table {b:g}" for name, a, b, same in self.rows if not same]

    def show(self) -> None:
        for name, a, b, same in self.rows:
            print(f"  {'ok  ' if same else 'FAIL'} {name:<66} {a:>12,.2f} {b:>12,.2f}")


def count_episodes(alarm: np.ndarray, valid: np.ndarray) -> int:
    """Alarm episodes on valid hours; an episode ends when the alarm or the data stop."""
    on = alarm & valid
    return int((on & ~np.concatenate([[False], on[:-1]])).sum())


def check_hours(checks: Checks) -> None:
    """Hours per station, counted in the merged files."""
    summary = pd.read_csv(DATA / "station_hours_summary.csv").query("period == '2017_2025'").set_index("station_id")
    for station, row in summary.iterrows():
        df = pd.read_csv(DATA / f"merged_{station}_2017_2025.csv.gz", usecols=["utc_hour", *CHANNELS])
        valid = df[CHANNELS].notna().all(axis=1)
        checks.compare(f"{row['station_name']}: valid hours", valid.sum(), row["valid_hours"])
        if station in PRIMARY:
            year = df["utc_hour"].str[:4].astype(int)
            checks.compare(f"{row['station_name']}: valid hours 2023-2025", (valid & (year >= 2023)).sum(), row["test_valid_hours"])


def rolling_z(gross: pd.Series, hours: int = 168) -> np.ndarray:
    """Deviation from the mean of the previous `hours` hours including the current one, in standard deviations."""
    window = gross.rolling(hours, min_periods=24)
    return ((gross - window.mean()) / (window.std() + 1e-6)).to_numpy()


def check_rolling_rule(checks: Checks) -> None:
    """Rolling 7-day rule at 3 and 5 sigma on the test years, computed from the labelled series."""
    episodes, detected, hours, plumes = {3.0: 0, 5.0: 0}, {3.0: 0, 5.0: 0}, 0, 0
    for station in PRIMARY:
        train = pd.read_csv(DATA / f"labeled_{station}_train.csv.gz").iloc[-250:]
        test = pd.read_csv(DATA / f"labeled_{station}_test.csv.gz")
        clean = rolling_z(pd.concat([train["gross_cpm"], test["gross_cpm"]], ignore_index=True))[len(train) :]
        injected = rolling_z(pd.concat([train["gross_cpm"], test["inj_gross_cpm"]], ignore_index=True))[len(train) :]
        valid = (test["has_radnet_obs"] & test["rad_complete_channels"]).to_numpy(dtype=bool)
        hours += int(valid.sum())
        groups = test[test["injection_active"].fillna(False).astype(bool)].groupby("injection_id").indices
        active = np.flatnonzero(test["injection_active"].fillna(False).astype(bool))
        plumes += len(groups)
        for k in episodes:
            episodes[k] += count_episodes(clean > k, valid)
            for index in groups.values():
                i = active[index]
                detected[k] += bool(((injected[i] > k) & ~(clean[i] > k)).any())
    table = pd.read_csv(DATA / "rigorous_baseline_continuous_roc.csv").query("baseline_type == 'rolling_7d_local_z'").set_index("k_multiplier")
    for k in episodes:
        checks.compare(f"Rolling 7-day {k:.0f} sigma: false alarms per year", episodes[k] / (hours / HOURS_PER_YEAR), table.loc[k, "false_alarms_per_year"], 0.02)
        checks.compare(f"Rolling 7-day {k:.0f} sigma: detection (%)", 100 * detected[k] / plumes, table.loc[k, "detection_rate_pct"], 0.02)


def check_scores(checks: Checks) -> None:
    """Detection and false alarms of all detectors, recounted from the exported hourly scores."""
    scores = pd.read_csv(DATA / "test_scores_hourly.csv.gz", dtype={"plume_id": str})
    valid = scores["is_valid"].to_numpy(dtype=bool)
    new_station = scores["station_id"].ne(scores["station_id"].shift()).to_numpy()
    years = valid.sum() / HOURS_PER_YEAR
    plumes = scores.groupby("plume_id").indices
    exact = pd.read_csv(DATA / "test_scores_thresholds.csv").set_index(["detector_id", "criterion", "target"])["threshold"]
    points = [
        ("10 FA/yr budget", ("fa_budget_per_yr", 10.0), pd.read_csv(DATA / "baseline_matched_fa_table.csv").query("val_fa_budget_per_yr == 10")),
        ("95% target", ("detection_target_pct", 95.0), pd.read_csv(DATA / "baseline_matched_detection_table.csv").query("val_target_detection_pct == 95")),
    ]
    for label, key, table in points:
        for _, row in table.iterrows():
            name = row["detector_id"]
            if f"score_cln__{name}" not in scores:
                continue
            tau = exact[(name, *key)]
            checks.compare(f"{name}, {label}: threshold", tau, row["threshold_tau"], 1e-6)
            clean = scores[f"score_cln__{name}"].to_numpy() >= tau
            injected = scores[f"score_inj__{name}"].to_numpy() >= tau
            on = clean & valid
            starts = on & (~np.concatenate([[False], on[:-1]]) | new_station)
            hit = np.mean([(injected[i] & ~clean[i]).any() for i in plumes.values()])
            checks.compare(f"{name}, {label}: false alarms per year", starts.sum() / years, row["test_fa_per_station_year"], 0.02)
            checks.compare(f"{name}, {label}: detection (%)", 100 * hit, row["test_realized_detection_pct"], 0.02)


def check_registry() -> list[str]:
    """Differences between docs/report_values.csv and the values rebuilt from the result tables."""
    from build_final_report import get_final_spec

    current = get_final_spec()[1].frame().set_index(["section", "claim"])["value"].astype(str)
    stored = pd.read_csv(VALUES_CSV, dtype=str, keep_default_na=False).set_index(["section", "claim"])["value"]
    errors = [f"{key}: only in one of the two lists" for key in current.index.symmetric_difference(stored.index)]
    common = current.index.intersection(stored.index)
    errors += [f"{k}: list {stored[k]}, tables {current[k]}" for k in common if stored[k] != current[k]]
    return errors


def docx_text(path: Path) -> str:
    """Text of a DOCX file without markup."""
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    return re.sub(r"<[^>]+>", "", xml.replace("</w:p>", "\n").replace("</w:tc>", " | ")).replace("\u2212", "-")


def check_documents() -> list[str]:
    """Checks report.tex, report.docx and README.md against docs/report_values.csv."""
    values = pd.read_csv(VALUES_CSV, dtype=str, keep_default_na=False)
    tex_raw = (FINAL / "report.tex").read_text(encoding="utf-8")
    word = docx_text(FINAL / "report.docx")
    texts = {"report.tex": plain(tex_raw), "report.docx": word}
    errors = []
    for name, text in texts.items():
        for _, row in values.iterrows():
            if not re.search(rf"(?<![\d.,]){re.escape(row['value'])}(?![\d]|[.,]\d)", text):
                errors.append(f"{name}: {row['value']} missing ({row['claim']})")
    for token in ("??", "[[CITE", "TBD", "fancyhead"):
        if token in tex_raw:
            errors.append(f"report.tex contains {token!r}")
    for token in ("\\text", "\\beta", "[[CITE", "TBD"):
        if token in word:
            errors.append(f"report.docx contains {token!r}")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.partition(README_START)[2].partition(README_END)[0]
    if not block.strip():
        errors.append("README.md has no results block")
    known = set(values["value"]) | {v.lstrip("+") for v in values["value"]}
    # Row labels (first column), dates and expressions in brackets or code marks hold no results.
    block = re.sub(r"^\|[^|\n]*\||\([^)]*\)|`[^`]*`|\b\d+ (?:January|November)\b", "|", block, flags=re.M)
    for number in re.findall(r"(?<![\w.,–-])[+-]?\d(?:[\d.,]*\d)?(?=[%\s|.,;:]|$)", block):
        if number not in known and not re.fullmatch(r"20\d\d|\d", number):
            errors.append(f"README.md: {number} is not in docs/report_values.csv")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--documents-only", action="store_true", help="check the documents only")
    args = parser.parse_args()

    errors: list[str] = []
    if not args.documents_only:
        checks = Checks()
        print("Recomputed from hourly data (recomputed value, table value)")
        for step in (check_hours, check_rolling_rule, check_scores):
            step(checks)
        checks.show()
        errors += checks.failed
        registry = check_registry()
        print(f"Report values against the result tables: {len(registry)} differences")
        errors += registry
    documents = check_documents()
    print(f"Documents against docs/report_values.csv: {len(documents)} differences")
    errors += documents
    for error in errors:
        print(f"  {error}")
    print("All checks passed." if not errors else f"{len(errors)} checks failed.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
