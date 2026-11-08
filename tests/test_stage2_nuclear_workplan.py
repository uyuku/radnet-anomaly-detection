"""
Unit tests for the Nuclear Engineering Stage 2 work-plan modules:
  - `src/fit_rain_event_decay.py`
  - `scripts/verify_detector_response.py`
  - `src/stage2_nuclear_tests.py`
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.verify_detector_response import (
    assign_radnet_window,
    verify_662kev_hand_calculation,
)
from src.fit_rain_event_decay import (
    compute_theoretical_bateman_post_rain_lambda,
    extract_and_fit_station_rain_events,
)
from src.stage2_nuclear_tests import (
    compute_stage1_stage2_combined_score,
    compute_stage2_decay_test_score,
    compute_stage2_window_ratio_score,
    compute_tabular_cusum_score,
    map_plume_to_report_scenario,
)


def test_theoretical_bateman_post_rain_lambda_in_expected_band():
    theo = compute_theoretical_bateman_post_rain_lambda()
    assert 0.80 <= theo["lambda_bateman_2h"] <= 1.60
    assert 0.80 <= theo["lambda_bateman_ols_0_3h"] <= 1.60
    assert 0.50 <= theo["tau_eff_bateman_h"] <= 1.25


def test_extract_and_fit_synthetic_rain_event_recovers_decay_rate():
    n = 300
    dts = pd.date_range("2019-05-01", periods=n, freq="1h", tz="UTC")
    gross = np.full(n, 1000.0, dtype=float)
    precip = np.zeros(n, dtype=float)

    # Inject a synthetic rain event at index 200 followed by exponential decay with lambda = 1.10 h^-1
    precip[199:201] = 8.0
    lam_true = 1.10
    for dt_h in range(0, 6):
        gross[200 + dt_h] = 1000.0 + 120.0 * np.exp(-lam_true * dt_h)

    df = pd.DataFrame({
        "dt": dts,
        "precip_1h_mm": precip,
        "gross_cpm": gross,
        "cpm_r03": gross * 0.20,
        "cpm_r05": gross * 0.10,
        "cpm_r07": gross * 0.05,
        "cpm_r08": gross * 0.03,
        "has_radnet_obs": True,
        "rad_complete_channels": True,
    })
    events = extract_and_fit_station_rain_events(df, "test_station", min_initial_excess_cpm=15.0)
    assert len(events) == 1
    ev = events[0]
    assert abs(ev["lambda_obs_nls_0_3h"] - lam_true) < 0.05
    assert abs(ev["lambda_obs_2h"] - lam_true) < 0.05
    assert ev["in_theoretical_band_0p8_1p6"] is True


def test_verify_662kev_hand_calculation_and_cs134_window():
    assert assign_radnet_window(795.864) == "R05"
    assert assign_radnet_window(661.657) == "R05"
    assert assign_radnet_window(364.489) == "R03"
    assert assign_radnet_window(1764.491) == "R08"

    res = verify_662kev_hand_calculation()
    assert abs(res["total_efficiency_hand"] - res["total_efficiency_family_a"]) < 1e-3
    assert 0.30 <= res["r05_photopeak_fraction_family_a"] <= 0.65
    assert 0.25 <= res["r05_photopeak_fraction_family_b"] <= 0.55


def test_stage2_cusum_and_combined_scores():
    z = np.array([0.2, 0.3, 2.5, 3.0, 2.8, 0.1, 0.1], dtype=float)
    resets = np.array([False, False, False, False, False, True, False])
    s_h = compute_tabular_cusum_score(z, k_allowance=1.0, reset_mask=resets)
    assert s_h[0] == 0.0
    assert s_h[2] > 1.0
    assert s_h[4] > s_h[2]
    assert s_h[5] == 0.0

    df = pd.DataFrame({
        "local_radon_stripping_residual_l2": z,
        "local_stripped_r03_z": z,
        "local_stripped_r05_z": z * 0.5,
        "local_stripped_r07_z": np.zeros_like(z),
        "post_rain_persistence_anomaly": z * 0.8,
        "bateman_washout_residual_ratio": z * 0.4,
        "hours_since_rain": np.array([24.0, 25.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        "z_score_168h": z,
        "dry_excess_interaction": z,
        "filter_drop_detected": resets,
    })
    wr = compute_stage2_window_ratio_score(df, smooth_hours=1)
    dec_wet = compute_stage2_decay_test_score(df, include_dry_residual=False)
    comb = compute_stage1_stage2_combined_score(df, cusum_k=1.0)
    assert np.allclose(wr, z)
    assert dec_wet[0] == -1.0 and dec_wet[2] > 0.0
    assert len(comb) == len(z) and np.max(comb) > 1.5


def test_map_plume_to_report_scenario():
    assert map_plume_to_report_scenario({"environment": "test_standard_rain", "scenario": "fission_pure_i131", "peak_snr_168h": 4.0}) == "S2_Rain_Coincident"
    assert map_plume_to_report_scenario({"environment": "test_standard_strictly_dry", "scenario": "fission_pure_i131", "peak_snr_168h": 1.8}) == "S3_Low_Level_Prolonged"
    assert map_plume_to_report_scenario({"environment": "test_standard_strictly_dry", "scenario": "fission_reactor_fukushima", "peak_snr_168h": 4.5}) == "S4_Complex_Reactor_Mix"
    assert map_plume_to_report_scenario({"environment": "test_standard_strictly_dry", "scenario": "fission_pure_cs137", "peak_snr_168h": 4.5}) == "S1_Dry_Single_Nuclide"
