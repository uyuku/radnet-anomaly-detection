"""
Numbers for the report: every value printed in the text or a table is read from an output of
the pipeline, formatted here and logged together with its source file.

`docs/report_values.csv` is the resulting list. `recompute_claims.py` checks it against the
data and against the finished documents. Values that also appeared in the November 2026 draft
carry the old value, so the list doubles as the drift table (`docs/drift_table.csv`).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    """One output table of the pipeline."""
    return pd.read_csv(PROCESSED / name)


@lru_cache(maxsize=None)
def document(name: str) -> dict[str, Any]:
    """One JSON output of the pipeline."""
    return json.loads((PROCESSED / name).read_text(encoding="utf-8"))


def row(name: str, **where: Any) -> pd.Series:
    """The single row of a table that matches all conditions."""
    df = table(name)
    for column, wanted in where.items():
        df = df[df[column] == wanted]
    if len(df) != 1:
        raise LookupError(f"{name}: {len(df)} rows match {where}")
    return df.iloc[0]


def plain(text: str) -> str:
    """Value without LaTeX markup, for comparison and for the CSV files."""
    text = text.replace("$", "").replace("\\%", "%").replace("\\pm", "±").replace("{,}", ",")
    text = re.sub(r"\\[a-zA-Z]+|[{}\\;]", " ", text)
    return re.sub(r"\s+", " ", text).strip().replace("\u2212", "-")


class ReportValues:
    """Formats numbers for the report and keeps the list of everything that was printed."""

    def __init__(self) -> None:
        self.section = ""
        self.rows: list[dict[str, Any]] = []

    def __call__(self, claim: str, value: Any, spec: str, source: str, old: str = "") -> str:
        """Formats `value` with a format spec, e.g. V("rain hours", n, ",d", "rain.csv", old="15,602")."""
        if value is None or value != value:
            raise ValueError(f"No value for {claim!r} from {source}")
        number = int(value) if spec.endswith("d") else float(value)
        text = format(number, spec)
        if float(text.replace(",", "").rstrip("%")) == 0:
            text = text.replace("-", "")
        printed = re.sub(r"^-", "$-$", text)
        self.rows.append(
            {"section": self.section, "claim": claim, "value": text, "raw_value": number, "source": source, "draft_value": old}
        )
        return printed

    def frame(self) -> pd.DataFrame:
        """All printed values, one row per claim."""
        out = pd.DataFrame(self.rows).drop_duplicates(["section", "claim", "value"]).reset_index(drop=True)
        clash = out.groupby("claim")["raw_value"].nunique()
        if (clash > 1).any():
            raise ValueError(f"Different values printed for the same claim: {list(clash[clash > 1].index)}")
        return out
