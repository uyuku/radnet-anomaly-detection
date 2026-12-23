"""Tests of the check that compares the report and the README with the data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import recompute_claims as rc


def test_episodes_end_with_the_alarm_or_with_the_data() -> None:
    alarm = np.array([1, 1, 0, 1, 1, 1, 0], dtype=bool)
    valid = np.array([1, 1, 1, 1, 0, 1, 1], dtype=bool)
    assert rc.count_episodes(alarm, valid) == 3


def test_rolling_score_uses_past_hours_only() -> None:
    gross = pd.Series(np.random.default_rng(1).normal(2000.0, 20.0, 400))
    changed = gross.copy()
    changed.iloc[300:] += 500.0
    np.testing.assert_array_equal(rc.rolling_z(gross)[:300], rc.rolling_z(changed)[:300])
    assert np.isnan(rc.rolling_z(gross)[:23]).all()
    assert rc.rolling_z(changed)[300] > 5.0


def test_a_wrong_table_value_is_reported() -> None:
    checks = rc.Checks()
    checks.compare("equal", 10.004, 10.0, 0.01)
    checks.compare("different", 11.0, 10.0, 0.01)
    assert checks.failed == ["different: recomputed 11, table 10"]


def test_documents_contain_every_listed_number() -> None:
    """report.tex, report.docx and the README agree with docs/report_values.csv."""
    assert rc.check_documents() == []


def test_a_changed_number_in_the_readme_is_found(tmp_path, monkeypatch) -> None:
    """A number that is not in the list of report values makes the check fail."""
    readme = (rc.ROOT / "README.md").read_text(encoding="utf-8")
    (tmp_path / "README.md").write_text(readme.replace(rc.README_END, f"| Extra | 12.345 |\n{rc.README_END}"), encoding="utf-8")
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    assert any("12.345" in error for error in rc.check_documents())


@pytest.mark.integration
def test_simple_rule_and_hours_agree_with_the_tables() -> None:
    checks = rc.Checks()
    rc.check_rolling_rule(checks)
    assert len(checks.rows) == 4
    assert checks.failed == []


def test_drift_table_gives_a_cause_for_every_change() -> None:
    drift = pd.read_csv(rc.ROOT / "docs/drift_table.csv", keep_default_na=False)
    assert set(drift["status"]) <= {"changed", "unchanged"}
    assert (drift.loc[drift["status"] == "changed", "cause"] != "").all()
    assert not drift["claim"].duplicated().any()


def test_evidence_in_the_claims_audit_exists() -> None:
    """Every file and function named in docs/claims_audit.csv exists."""
    claims = pd.read_csv(rc.ROOT / "docs/claims_audit.csv", keep_default_na=False)
    assert set(claims["status"]) <= {"CONFIRMED", "CORRECTED", "ADDED"}
    for evidence in "; ".join(claims["evidence"]).split("; "):
        name, _, function = evidence.partition(":")
        path = rc.ROOT / name
        assert path.is_file(), name
        if function:
            assert f"def {function}(" in path.read_text(encoding="utf-8"), evidence
