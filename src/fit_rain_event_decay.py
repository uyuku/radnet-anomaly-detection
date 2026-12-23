"""
Empirical Fitting of Post-Rain Radon Progeny Decay Constants (lambda_obs)
and Precipitation Scavenging Exponents (beta) on 2017-2020 Station Data.

Implements Task 1 of the Nuclear Engineering work plan:
1. Identifies individual precipitation events in the 2017-2020 fit split across
   EPA RadNet stations (requiring >= 0.1 mm/h rainfall followed by >= 4 consecutive
   dry hours so post-rain clearance is uncontaminated by subsequent rainfall, and an
   initial washout surge Delta Y(t_end) >= 15 CPM above causal 168h local dry baseline).
2. Fits the apparent post-rain decay constant lambda_obs (h^-1) from Equation (8):
       lambda_obs(t) = - (1 / (t - t_end)) * ln(Delta Y(t) / Delta Y(t_end))
   and via log-linear least squares over t - t_end in {1, 2, 3} hours, comparing
   empirical station distributions against the theoretical Bateman clearance curve
   for 218Po -> 214Pb -> 214Bi.
3. Fits station-specific precipitation scavenging exponents beta in S(t) = k * R(t)^beta
   by optimizing the 3-stage Bateman washout ODE prediction against observed 2017-2020
   rain-induced count excesses, comparing empirical best-fit beta and effective clearance
   lifetime tau_eff = 1 / lambda_obs against the default hand-set constants (beta = 0.65,
   tau_eff = 0.65 h).

Outputs:
  - `data/processed/rain_event_decay_fits.csv`
  - `data/processed/rain_event_decay_station_summary.csv`
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.nuclear_physics import (
    LAMBDA_BI214,
    LAMBDA_PB214,
    LAMBDA_PO218,
    bateman_three_step_atoms,
    solve_bateman_washout_ode,
)
from src.train_and_evaluate_models import STATIONS

EXTENDED_STATIONS = [
    {"id": "ca_san_diego", "name": "San Diego, CA", "is_pilot": True},
    {"id": "al_birmingham", "name": "Birmingham, AL", "is_pilot": True},
    {"id": "tx_dallas", "name": "Dallas, TX", "is_pilot": True},
    {"id": "dc_washington", "name": "Washington, DC", "is_pilot": True},
    {"id": "fl_tampa", "name": "Tampa, FL", "is_pilot": True},
    {"id": "ak_anchorage", "name": "Anchorage, AK", "is_pilot": False},
    {"id": "az_phoenix", "name": "Phoenix, AZ", "is_pilot": False},
    {"id": "hi_honolulu", "name": "Honolulu, HI", "is_pilot": False},
    {"id": "la_baton_rouge", "name": "Baton Rouge, LA", "is_pilot": False},
    {"id": "ne_omaha", "name": "Omaha, NE", "is_pilot": False},
    {"id": "vt_burlington", "name": "Burlington, VT", "is_pilot": False},
]


def compute_theoretical_bateman_post_rain_lambda() -> dict[str, float]:
    """
    Computes the theoretical apparent decay constant lambda_Bateman (h^-1) of combined
    214Pb (36% NaI weight) + 214Bi (64% NaI weight) gamma activity at 1, 2, and 3 hours
    after rain stops, starting from equilibrium wet-deposition activity shares
    (Po-218 : Pb-214 : Bi-214 = 1.0 : 0.8 : 0.6 at t_end = 0).
    """
    n1_0 = 1.0 / LAMBDA_PO218
    n2_0 = 0.8 / LAMBDA_PB214
    n3_0 = 0.6 / LAMBDA_BI214

    t_hours = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    _, n2, n3, _ = bateman_three_step_atoms(
        n1_0, n2_0, n3_0, LAMBDA_PO218, LAMBDA_PB214, LAMBDA_BI214, t_hours
    )
    a_pb = LAMBDA_PB214 * n2
    a_bi = LAMBDA_BI214 * n3
    y_comb = 0.36 * a_pb + 0.64 * a_bi
    y_rel = y_comb / y_comb[0]

    lam_1h = float(-np.log(y_rel[1]) / 1.0)
    lam_2h = float(-np.log(y_rel[2]) / 2.0)
    lam_3h = float(-np.log(y_rel[3]) / 3.0)
    # Log-linear OLS slope across t in [0, 1, 2, 3] h
    slope_ols = float(-np.polyfit(t_hours, np.log(y_rel), 1)[0])

    return {
        "rel_activity_1h": round(float(y_rel[1]), 4),
        "rel_activity_2h": round(float(y_rel[2]), 4),
        "rel_activity_3h": round(float(y_rel[3]), 4),
        "lambda_bateman_1h": round(lam_1h, 4),
        "lambda_bateman_2h": round(lam_2h, 4),
        "lambda_bateman_3h": round(lam_3h, 4),
        "lambda_bateman_ols_0_3h": round(slope_ols, 4),
        "tau_eff_bateman_h": round(1.0 / slope_ols, 4),
    }


def extract_and_fit_station_rain_events(
    df: pd.DataFrame,
    station_id: str,
    min_rain_mm: float = 0.1,
    min_post_dry_hours: int = 4,
    min_initial_excess_cpm: float = 15.0,
) -> list[dict[str, Any]]:
    """
    Identifies qualifying 2017-2020 rain events at a station and fits post-rain
    apparent decay constants lambda_obs (h^-1) and clearance half-times.

    Event definition:
      - Contiguous wet period with `precip_1h_mm >= min_rain_mm` ending at index `i_end`
      - Followed by at least `min_post_dry_hours` dry hours (`precip_1h_mm < min_rain_mm`)
        with valid RadNet observations and no filter-tape reset during the 3h decay window
      - Initial washout excess above causal 168h rolling dry baseline at `i_end`:
        `Delta Y(t_end) >= min_initial_excess_cpm`.
    """
    sub = df.copy()
    dt_col = "dt" if "dt" in sub.columns else "utc_hour"
    sub["dt"] = pd.to_datetime(sub[dt_col])
    sub = sub[sub["dt"] < "2021-01-01"].sort_values("dt").reset_index(drop=True)

    p1 = sub["precip_1h_mm"].fillna(0.0).to_numpy(dtype=float)
    gross = sub["gross_cpm"].to_numpy(dtype=float)
    valid = (
        sub["has_radnet_obs"].astype(bool).to_numpy()
        & sub["rad_complete_channels"].astype(bool).to_numpy()
        & np.isfinite(gross)
    )

    # Causal 168h rolling dry baseline (hours with precip_1h == 0 and precip_24h == 0)
    p24 = pd.Series(p1).rolling(24, min_periods=1).sum().to_numpy(dtype=float)
    is_dry = (p1 < min_rain_mm) & (p24 < min_rain_mm) & valid
    dry_gross = pd.Series(np.where(is_dry, gross, np.nan))
    baseline_168h = dry_gross.rolling(168, min_periods=12).median().ffill().to_numpy(dtype=float)

    # Also compute radon-window sum (R03 + R05 + R07 + R08) excess
    rn_cols = ["cpm_r03", "cpm_r05", "cpm_r07", "cpm_r08"]
    if all(c in sub.columns for c in rn_cols):
        rn_sum = sub[rn_cols].sum(axis=1).to_numpy(dtype=float)
        dry_rn = pd.Series(np.where(is_dry, rn_sum, np.nan))
        base_rn_168h = dry_rn.rolling(168, min_periods=12).median().ffill().to_numpy(dtype=float)
    else:
        rn_sum = gross * 0.45
        base_rn_168h = baseline_168h * 0.45

    # Detect sharp filter drops (>25% negative jump in 1 hour) so we exclude filter resets mid-decay
    gross_diff = np.diff(gross, prepend=gross[0])
    filter_reset = gross_diff < -0.22 * np.maximum(100.0, baseline_168h)

    is_wet = p1 >= min_rain_mm
    n = len(sub)
    events: list[dict[str, Any]] = []

    i = 0
    while i < n - min_post_dry_hours:
        if not is_wet[i]:
            i += 1
            continue
        i_start = i
        while i + 1 < n and is_wet[i + 1]:
            i += 1
        i_end = i
        if i_end + 1 + min_post_dry_hours >= n:
            break

        # Check post-rain dry window [i_end + 1 .. i_end + min_post_dry_hours]
        post_slice = slice(i_end + 1, i_end + 1 + min_post_dry_hours)
        if (
            not np.all(~is_wet[post_slice])
            or not np.all(valid[i_end : i_end + 1 + min_post_dry_hours])
            or not np.isfinite(baseline_168h[i_end])  # fewer than 12 dry hours seen so far
            or np.any(filter_reset[i_end + 1 : i_end + 4])
        ):
            i = i_end + 1
            continue

        # Check peak excess at i_end (or i_end + 1 if filter accumulation peaks 1h after rain)
        dy_0 = float(gross[i_end] - baseline_168h[i_end])
        dy_1 = float(gross[i_end + 1] - baseline_168h[i_end + 1])
        # Use peak hour as t_end reference if lag=1h has higher excess due to hourly integration
        if dy_1 > dy_0 and (i_end + 1 + min_post_dry_hours < n) and np.all(~is_wet[i_end + 1 : i_end + 1 + min_post_dry_hours]):
            ref_idx = i_end + 1
        else:
            ref_idx = i_end

        dy_ref = float(gross[ref_idx] - baseline_168h[ref_idx])
        if dy_ref < min_initial_excess_cpm or ref_idx + 3 >= n:
            i = i_end + 1
            continue

        dy_raw_1 = float(gross[ref_idx + 1] - baseline_168h[ref_idx + 1])
        dy_raw_2 = float(gross[ref_idx + 2] - baseline_168h[ref_idx + 2])
        dy_raw_3 = float(gross[ref_idx + 3] - baseline_168h[ref_idx + 3])

        dy_t1 = max(1.0, dy_raw_1)
        dy_t2 = max(1.0, dy_raw_2)
        dy_t3 = max(1.0, dy_raw_3)

        # 1. Unbiased nonlinear least-squares fit of Delta Y(t) = Delta Y(0) * exp(-lambda * t)
        #    over t in {0, 1, 2, 3} hours under additive background fluctuations
        t_vec = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
        y_raw_vec = np.array([dy_ref, dy_raw_1, dy_raw_2, dy_raw_3], dtype=float)
        lam_grid = np.linspace(-0.20, 3.00, 641)
        pred_curves = dy_ref * np.exp(-np.outer(lam_grid, t_vec))
        sse_grid = np.sum((pred_curves - y_raw_vec[None, :]) ** 2, axis=1)
        best_lam_idx = int(np.argmin(sse_grid))
        lam_nls = float(lam_grid[best_lam_idx])

        # 2. Point estimates of lambda_obs(t) = -(1/t) ln(Delta Y(t) / Delta Y(0))
        lam_1h = float(-np.log(dy_t1 / dy_ref) / 1.0)
        lam_2h = float(-np.log(dy_t2 / dy_ref) / 2.0)
        lam_3h = float(-np.log(dy_t3 / dy_ref) / 3.0)

        # 3. Log-linear least-squares fit over t = 0, 1, 2, 3 h
        y_vec = np.log(np.array([dy_ref, dy_t1, dy_t2, dy_t3], dtype=float))
        slope, intercept = np.polyfit(t_vec, y_vec, 1)
        lam_ols = float(-slope)
        y_hat = slope * t_vec + intercept
        residuals = y_vec - y_hat
        se_slope = float(np.sqrt(np.sum(residuals**2) / 2.0) / np.sqrt(np.sum((t_vec - np.mean(t_vec)) ** 2)))

        # Radon gamma window (R03+R05+R07+R08) decay constant
        drn_0 = max(5.0, float(rn_sum[ref_idx] - base_rn_168h[ref_idx]))
        drn_2 = max(0.5, float(rn_sum[ref_idx + 2] - base_rn_168h[ref_idx + 2]))
        lam_rn_2h = float(-np.log(drn_2 / drn_0) / 2.0)

        storm_precip_mm = float(np.sum(p1[i_start : i_end + 1]))
        storm_duration_h = int(i_end - i_start + 1)

        events.append({
            "station_id": station_id,
            "event_start_utc": str(sub.loc[i_start, "dt"]),
            "event_end_utc": str(sub.loc[i_end, "dt"]),
            "decay_ref_utc": str(sub.loc[ref_idx, "dt"]),
            "storm_duration_hours": storm_duration_h,
            "storm_total_precip_mm": round(storm_precip_mm, 2),
            "peak_precip_1h_mm": round(float(np.max(p1[i_start : i_end + 1])), 2),
            "baseline_168h_cpm": round(float(baseline_168h[ref_idx]), 2),
            "delta_y_t0_cpm": round(dy_ref, 2),
            "delta_y_t1_cpm": round(dy_raw_1, 2),
            "delta_y_t2_cpm": round(dy_raw_2, 2),
            "delta_y_t3_cpm": round(dy_raw_3, 2),
            "lambda_obs_nls_0_3h": round(lam_nls, 4),
            "lambda_obs_1h": round(lam_1h, 4),
            "lambda_obs_2h": round(lam_2h, 4),
            "lambda_obs_3h": round(lam_3h, 4),
            "lambda_obs_ols_0_3h": round(lam_ols, 4),
            "lambda_obs_ols_se": round(se_slope, 4),
            "lambda_radon_windows_2h": round(lam_rn_2h, 4),
            "in_theoretical_band_0p8_1p6": bool(0.8 <= lam_nls <= 1.6),
            "positive_clearance_decay": bool(lam_nls > 0.15),
        })
        i = i_end + min_post_dry_hours
    return events


def fit_station_scavenging_exponent_beta(
    df: pd.DataFrame,
    min_rain_mm: float = 0.1,
) -> dict[str, float]:
    """
    Fits the precipitation scavenging power-law exponent beta in S(t) = k * R(t)^beta
    strictly on 2017-2020 wet/post-wet hours (`hours_since_rain <= 6`) at a station by
    grid-searching beta in [0.20, 1.20] (step 0.05) to maximize the correlation / R^2
    between `solve_bateman_washout_ode(precip_1h_mm, beta)` and observed gross CPM excess.
    """
    sub = df.copy()
    dt_col = "dt" if "dt" in sub.columns else "utc_hour"
    sub["dt"] = pd.to_datetime(sub[dt_col])
    sub = sub[sub["dt"] < "2021-01-01"].sort_values("dt").reset_index(drop=True)

    p1 = sub["precip_1h_mm"].fillna(0.0).to_numpy(dtype=float)
    gross = sub["gross_cpm"].to_numpy(dtype=float)
    valid = (
        sub["has_radnet_obs"].astype(bool).to_numpy()
        & sub["rad_complete_channels"].astype(bool).to_numpy()
        & np.isfinite(gross)
    )

    p24 = pd.Series(p1).rolling(24, min_periods=1).sum().to_numpy(dtype=float)
    is_dry = (p1 < min_rain_mm) & (p24 < min_rain_mm) & valid
    dry_gross = pd.Series(np.where(is_dry, gross, np.nan))
    baseline_168h = dry_gross.rolling(168, min_periods=12).median().ffill().to_numpy(dtype=float)
    excess = np.maximum(0.0, gross - baseline_168h)

    # Evaluate on active washout + 4h clearance windows
    p6 = pd.Series(p1).rolling(5, min_periods=1).sum().to_numpy(dtype=float)
    eval_mask = valid & (p6 >= min_rain_mm) & np.isfinite(excess)
    if int(np.sum(eval_mask)) < 30:
        return {"best_beta": 0.65, "r_corr_at_best_beta": np.nan, "r_corr_at_0p65": np.nan, "scale_k_cpm": np.nan}

    y_obs = excess[eval_mask]
    beta_grid = np.round(np.arange(0.20, 1.25, 0.05), 2)
    best_beta = 0.65
    best_corr = -1.0
    corr_065 = np.nan
    best_k = 0.0

    for b in beta_grid:
        ode_res = solve_bateman_washout_ode(p1, beta=float(b), memory_hours=6)
        b_idx = ode_res["bateman_expected_index"][eval_mask]
        if np.std(b_idx) < 1e-9 or np.std(y_obs) < 1e-9:
            continue
        corr = float(np.corrcoef(b_idx, y_obs)[0, 1])
        if abs(b - 0.65) < 1e-6:
            corr_065 = corr
        if corr > best_corr:
            best_corr = corr
            best_beta = float(b)
            best_k = float(np.dot(b_idx, y_obs) / max(1e-9, np.dot(b_idx, b_idx)))

    return {
        "best_beta": round(best_beta, 2),
        "r_corr_at_best_beta": round(best_corr, 4),
        "r_corr_at_0p65": round(float(corr_065), 4),
        "scale_k_cpm": round(best_k, 2),
    }


def run_rain_event_decay_fitting() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs Task 1 across all available stations and writes CSV summaries."""
    theo = compute_theoretical_bateman_post_rain_lambda()
    print("=== Theoretical 3-Step Bateman Post-Rain Clearance (Po-218 -> Pb-214 -> Bi-214) ===")
    print(
        f"  Relative activity: 1h={theo['rel_activity_1h']*100:.1f}%, "
        f"2h={theo['rel_activity_2h']*100:.1f}%, 3h={theo['rel_activity_3h']*100:.1f}% | "
        f"lambda_Bateman: 1h={theo['lambda_bateman_1h']:.3f}/h, 2h={theo['lambda_bateman_2h']:.3f}/h, "
        f"3h={theo['lambda_bateman_3h']:.3f}/h, OLS(0-3h)={theo['lambda_bateman_ols_0_3h']:.3f}/h "
        f"(tau_eff={theo['tau_eff_bateman_h']:.3f} h)"
    )

    all_events: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []

    for st in EXTENDED_STATIONS:
        st_id = st["id"]
        path = PROJECT_ROOT / f"data/processed/merged_{st_id}_2017_2025.csv.gz"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        events = extract_and_fit_station_events_wrapper(df, st_id)
        beta_info = fit_station_scavenging_exponent_beta(df)
        all_events.extend(events)

        if len(events) > 0:
            edf = pd.DataFrame(events)
            lam_nls = edf["lambda_obs_nls_0_3h"].to_numpy(dtype=float)
            lam2 = edf["lambda_obs_2h"].to_numpy(dtype=float)
            lam_ols = edf["lambda_obs_ols_0_3h"].to_numpy(dtype=float)
            med_nls = float(np.median(lam_nls))
            q25_nls = float(np.quantile(lam_nls, 0.25))
            q75_nls = float(np.quantile(lam_nls, 0.75))
            med_lam2 = float(np.median(lam2))
            med_ols = float(np.median(lam_ols))
            tau_emp = float(1.0 / max(0.05, med_nls))
            frac_band = float(np.mean(edf["in_theoretical_band_0p8_1p6"])) * 100.0
            frac_pos = float(np.mean(edf["positive_clearance_decay"])) * 100.0
        else:
            med_nls = q25_nls = q75_nls = med_lam2 = med_ols = tau_emp = np.nan
            frac_band = frac_pos = 0.0

        row = {
            "station_id": st_id,
            "station_name": st["name"],
            "is_pilot_5": bool(st["is_pilot"]),
            "n_qualifying_rain_events_2017_2020": len(events),
            "median_lambda_obs_nls_0_3h": round(med_nls, 4) if np.isfinite(med_nls) else np.nan,
            "iqr25_lambda_obs_nls_0_3h": round(q25_nls, 4) if np.isfinite(q25_nls) else np.nan,
            "iqr75_lambda_obs_nls_0_3h": round(q75_nls, 4) if np.isfinite(q75_nls) else np.nan,
            "median_lambda_obs_2h": round(med_lam2, 4) if np.isfinite(med_lam2) else np.nan,
            "median_lambda_obs_ols_0_3h": round(med_ols, 4) if np.isfinite(med_ols) else np.nan,
            "empirical_tau_eff_hours": round(tau_emp, 4) if np.isfinite(tau_emp) else np.nan,
            "assumed_tau_eff_hours": 0.65,
            "theoretical_lambda_bateman_2h": theo["lambda_bateman_2h"],
            "pct_events_in_0p8_1p6_band": round(frac_band, 1),
            "pct_events_positive_clearance": round(frac_pos, 1),
            "fitted_scavenging_beta": beta_info["best_beta"],
            "assumed_scavenging_beta": 0.65,
            "bateman_corr_at_fitted_beta": beta_info["r_corr_at_best_beta"],
            "bateman_corr_at_assumed_0p65": beta_info["r_corr_at_0p65"],
            "fitted_washout_scale_k_cpm": beta_info["scale_k_cpm"],
        }
        station_rows.append(row)
        print(
            f"  {st['name']:<18} | N={len(events):3d} | "
            f"med(lam_NLS)={med_nls:5.3f}/h [{q25_nls:5.3f}-{q75_nls:5.3f}] (tau={tau_emp:4.2f}h) | "
            f"med(lam_OLS)={med_ols:5.3f}/h | in[0.8,1.6]={frac_band:4.1f}% | "
            f"pos_decay={frac_pos:4.1f}% | beta={beta_info['best_beta']:.2f} "
            f"(r={beta_info['r_corr_at_best_beta']:.3f} vs r_0.65={beta_info['r_corr_at_0p65']:.3f})"
        )

    df_events = pd.DataFrame(all_events)
    df_summary = pd.DataFrame(station_rows)

    out_events = PROJECT_ROOT / "data/processed/rain_event_decay_fits.csv"
    out_summary = PROJECT_ROOT / "data/processed/rain_event_decay_station_summary.csv"
    df_events.to_csv(out_events, index=False)
    df_summary.to_csv(out_summary, index=False)
    print(f"Saved {len(df_events)} event fits to {out_events} and {len(df_summary)} station rows to {out_summary}.")
    return df_events, df_summary


def extract_and_fit_station_events_wrapper(df: pd.DataFrame, station_id: str) -> list[dict[str, Any]]:
    """Wrapper using standard threshold, falling back to 8 CPM for low-surge maritime/arid stations."""
    events = extract_and_fit_station_rain_events(df, station_id, min_initial_excess_cpm=15.0)
    if len(events) < 5:
        events = extract_and_fit_station_rain_events(df, station_id, min_initial_excess_cpm=8.0)
    return events


if __name__ == "__main__":
    run_rain_event_decay_fitting()
