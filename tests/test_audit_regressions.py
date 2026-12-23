"""
Regression tests for the errors corrected in the December 2026 audit: each test fails on
the code as it was before the correction.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.classifier import fission_scores, fit_classifier, make_classifier
from src.detector_response import RADNET_WINDOWS_9
from src.feature_engineering import TIER_4_NUCLEAR_FEATURES, compute_features_for_series, detect_filter_drop_flags
from src.merge_radnet_weather import clean_dose_rate
from src.runtime_config import LazyBaselines
from src.stage2_nuclear_tests import compute_tabular_cusum_score
from src.synthetic_injection import parse_filter_reset_steps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report_work"))


@pytest.fixture(scope="module")
def training_data() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(1500, 6)).round(2), columns=[f"f{i}" for i in range(6)])
    X[rng.random(X.shape) < 0.05] = np.nan
    y = (X["f0"].fillna(0) > 0.5).astype(int) + (X["f1"].fillna(0) > 0.8).astype(int)
    return X, y.to_numpy()


def test_tier4_features_do_not_depend_on_the_future(hourly_frame) -> None:
    """Changing every value after hour 250 must leave all features up to hour 250 unchanged."""
    base = hourly_frame(320)
    base.loc[100:104, "precip_1h_mm"] = 6.0
    changed = base.copy()
    for col in changed.columns:
        if col.startswith(("gross", "cpm", "dose", "precip", "temp", "dewpoint", "pressure", "rel_hum")):
            changed.loc[251:, col] = changed.loc[251:, col] * 3.0 + 5.0
    a = compute_features_for_series(base, "al_birmingham", use_injected=False)
    b = compute_features_for_series(changed, "al_birmingham", use_injected=False)
    for col in [*TIER_4_NUCLEAR_FEATURES, "filter_drop_detected"]:
        np.testing.assert_array_equal(a.loc[:250, col].to_numpy(float), b.loc[:250, col].to_numpy(float), err_msg=col)


def test_first_hours_have_no_backfilled_values(hourly_frame) -> None:
    """Without 24 hours of history the 168-hour score is missing, not copied from later hours."""
    feats = compute_features_for_series(hourly_frame(60), "al_birmingham", use_injected=False)
    assert feats["z_score_168h"].iloc[:23].isna().all()
    assert feats["z_score_168h"].iloc[24:].notna().all()


def test_filter_change_resets_the_cusum() -> None:
    gross = pd.Series([4000.0] * 30 + [3500.0] * 30)
    dry = pd.Series(np.zeros(60))
    flags = detect_filter_drop_flags(gross, dry, pd.Series(np.ones(60, dtype=bool)), "al_birmingham")
    assert flags.nonzero()[0].tolist() == [30]
    with_reset = compute_tabular_cusum_score(np.full(60, 1.5), k_allowance=1.0, reset_mask=flags)
    assert with_reset[29] == pytest.approx(15.0) and with_reset[30] == pytest.approx(0.5)

    rainy = dry.copy()
    rainy.iloc[20] = 2.0  # a fall after rain is radon decay, not a new filter
    assert not detect_filter_drop_flags(gross, rainy, pd.Series(np.ones(60, dtype=bool)), "al_birmingham").any()


@pytest.mark.parametrize("value, expected", [("24.0", [24]), (24.0, [24]), ("12,36", [12, 36]), ("", None), (np.nan, None)])
def test_filter_reset_steps_survive_a_csv_round_trip(value, expected) -> None:
    assert parse_filter_reset_steps(value) == expected


def test_zero_dose_readings_are_missing() -> None:
    assert clean_dose_rate(pd.Series([0.0, 52.0, -1.0, None])).isna().tolist() == [True, False, True, True]


def test_missing_baseline_file_raises(tmp_path: Path) -> None:
    lazy = LazyBaselines(tmp_path / "absent.json")
    with pytest.raises(FileNotFoundError):
        lazy["al_birmingham"]
    (tmp_path / "absent.json").write_text(json.dumps({"al_birmingham": {"mu": 1.0}}), encoding="utf-8")
    assert lazy["al_birmingham"] == {"mu": 1.0}


def test_dose_calibration_uses_the_fit_period_only() -> None:
    dose = pd.read_csv(ROOT / "data/processed/dose_rate_cpm_regression_summary.csv")
    assert set(dose["Fit_Period"]) == {"2017-2020"}


def test_model_is_independent_of_the_thread_count(training_data) -> None:
    X, y = training_data
    one, four = (make_classifier(42).set_params(n_jobs=n).fit(X, y).predict_proba(X) for n in (1, 4))
    np.testing.assert_array_equal(one, four)


def test_stored_model_and_repeated_rows_give_identical_scores(training_data, tmp_path: Path, monkeypatch) -> None:
    X, y = training_data
    monkeypatch.setenv("RADNET_MODEL_CACHE", str(tmp_path))
    fresh = fit_classifier(make_classifier(42), X, y)
    stored = fit_classifier(make_classifier(42), X, y)
    assert len(list(tmp_path.glob("*.pkl"))) == 1
    plain = lgb.LGBMClassifier.predict_proba(fresh, X)
    np.testing.assert_array_equal(stored.predict_proba(X), plain)
    np.testing.assert_array_equal(stored.predict_proba(X.iloc[::-1]), plain[::-1])

    rows = np.arange(len(X)) % 3 == 0
    scores = fission_scores([stored], {"a": X}, {"a": rows})[0]["a"]
    assert np.isnan(scores[~rows]).all()
    np.testing.assert_array_equal(scores[rows], plain[rows, 2])


def test_figures_and_detector_model_use_the_same_energy_windows() -> None:
    from shared_style import CHANNEL_WINDOWS_KEV

    model = {name: (low, high) for name, low, high in RADNET_WINDOWS_9}
    for name, (low, high) in CHANNEL_WINDOWS_KEV.items():
        assert model[name] == (low - 1, high)


def test_report_values_format_and_log() -> None:
    from report_values import ReportValues, plain

    V = ReportValues()
    assert V("median change (%)", -8.65, "+.1f", "x.csv", "-8.65") == "$-$8.7"
    assert V("hours", 15602, ",d", "x.csv") == "15,602"
    assert V("no change", -0.001, ".1f", "x.csv") == "0.0"
    assert plain("$-$8.7\\%") == "-8.7%"
    V("hours", 15603, ",d", "x.csv")
    with pytest.raises(ValueError, match="Different values"):
        V.frame()
    with pytest.raises(ValueError, match="No value"):
        V("missing", float("nan"), ".1f", "x.csv")


def test_ops_server_rejects_posts_from_other_sites() -> None:
    from src.ops_server import OpsRequestHandler

    server = ThreadingHTTPServer(("127.0.0.1", 0), OpsRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/alerts/1/triage"
        request = urllib.request.Request(url, data=b"{}", headers={"Origin": "http://example.com"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=10)
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_monte_carlo_templates_do_not_depend_on_the_python_process():
    """Strings hash differently in every process, so hash() must not be used to seed the templates."""
    code = (
        "import numpy as np; from src.detector_response import sample_derived_spectrum as s; "
        "print(s(np.random.RandomState(1), 'fission_pure_cs137', family='B')[0].tolist())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT)), capture_output=True, text=True, check=True
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def test_frame_store_returns_the_same_table() -> None:
    from src.frame_store import FrameStore

    frame = pd.DataFrame(
        {"a": [1.0, np.nan, 3.5], "label": ["x", "y", "z"], "n": np.array([1, 2, 3], dtype=np.int32), "b": [0.1, 0.2, 0.3]}, index=[5, 6, 9]
    )
    store = FrameStore()
    try:
        stored = store.put(frame)
        pd.testing.assert_frame_equal(stored[list(frame.columns)], frame)
        pd.testing.assert_frame_equal(store.put(frame, columns=["b", "a"]), frame[["b", "a"]])
    finally:
        folder = store.folder
        del stored
        store.close()
    assert not folder.exists()


def test_word_equations_keep_structure_and_reject_unknown_commands() -> None:
    """Fractions and scripts become Word equation elements; an unsupported command stops the build."""
    from word_math import MATH_NS, equation_lines

    lines = equation_lines(r"\begin{aligned} a &= \frac{b_{i}}{c^{2}}, \\ d &= \sum_{k=1}^{3} \text{to be} \end{aligned}")
    assert len(lines) == 2
    first, second = (ElementTree.fromstring(x.replace("<m:oMath>", f'<m:oMath xmlns:m="{MATH_NS}" xmlns:w="w">', 1)) for x in lines)
    tags = [element.tag.split("}")[1] for element in first.iter()]
    assert {"f", "num", "den", "sSub", "sSup"} <= set(tags)
    assert "".join(first.itertext()) == "a=bic2,"
    assert "".join(second.itertext()) == "d=k=13to be"
    with pytest.raises(ValueError):
        equation_lines(r"\unknown{a}")
