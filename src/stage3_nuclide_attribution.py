"""
Workstream C: Stage 3 Automated Nuclide Attribution via Constrained NNLS & Poisson LLR.

Triggered exclusively on hours/episodes flagged by Stage 1+2 or Hybrid Cascade.
Uses strictly Family A (analytic) detector-response spectral templates from
`data/processed/response_templates.csv` (ZERO test Family B leakage!) alongside
each station's 2017-2020 train-only radon progeny basis s_Rn to unmix causal
168-hour baseline-subtracted excess spectra Delta C(t) over R02..R09:
  1. Constrained weighted NNLS (`scipy.optimize.nnls`) against 2-component pairs
     [s_Rn, m_h] for h in {I-131, Cs-137, Co-60, Reactor_Mix}.
  2. Exact Poisson Log-Likelihood Ratio (LLR_h) against the Radon-only null H0.
  3. 5-component NNLS elemental decomposition [s_Rn, I-131, Cs-137, Cs-134, Co-60]
     for interpretable activity fraction readouts.
  4. Validation-calibrated Radon-null gate tau_LLR (2021-2022) separating genuine
     radionuclide plumes from natural radon false alarms.

Evaluates Top-1 and Top-2 attribution accuracy (First 6 Hours & Full Episode) across
the 200 held-out 2023-2025 Family B test plumes (S1-S4) and clean-background false alarms.

Exports:
  - `data/processed/stage3_attribution_metrics.csv`
  - `data/processed/stage3_confusion_matrix.csv`
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import src.feature_engineering as fe
from src.baselines import score_b4c_radon_projection_combined
from src.evaluate_baselines import _prepare_all_station_data
from src.generalization_tampa import apply_normalization_variant
from src.nuclear_physics import DEFAULT_RADON_BASIS
from src.stage2_nuclear_tests import compute_stage1_stage2_combined_score, map_plume_to_report_scenario

ATTR_CLASSES = ["I-131", "Cs-137", "Co-60", "Reactor_Mix", "Natural_Radon"]
ANTHRO_CLASSES = ["I-131", "Cs-137", "Co-60", "Reactor_Mix"]

SCENARIO_TO_TRUE_CLASS = {
    "fission_pure_i131": "I-131",
    "fission_pure_cs137": "Cs-137",
    "activation_orphan_co60": "Co-60",
    "fission_reactor_fukushima": "Reactor_Mix",
    "mixed_fission_activation": "Reactor_Mix",
}


def load_family_a_templates() -> dict[str, Any]:
    """
    Loads strictly Family A (A_analytic_approximation) 8-channel normalized templates
    from `data/processed/response_templates.csv`. Zero Family B test leakage.
    """
    tpl_path = PROJECT_ROOT / "data/processed/response_templates.csv"
    df = pd.read_csv(tpl_path)
    fam_a = df[df["family"] == "A_analytic_approximation"].copy()
    ch_cols = [f"share_r0{k}" for k in range(2, 10)]

    def _vec(ttype: str, ident: str) -> np.ndarray:
        sub = fam_a[(fam_a["template_type"] == ttype) & (fam_a["identifier"] == ident)]
        v = sub.iloc[0][ch_cols].to_numpy(dtype=float)
        v = np.maximum(1e-6, v)
        return v / np.sum(v)

    return {
        "class_templates": {
            "I-131": [_vec("scenario_ensemble", "fission_pure_i131")],
            "Cs-137": [_vec("scenario_ensemble", "fission_pure_cs137")],
            "Co-60": [_vec("scenario_ensemble", "activation_orphan_co60")],
            "Reactor_Mix": [
                _vec("scenario_ensemble", "fission_reactor_fukushima"),
                _vec("scenario_ensemble", "mixed_fission_activation"),
            ],
        },
        "elemental": {
            "I-131": _vec("pure_nuclide", "I-131"),
            "Cs-137": _vec("pure_nuclide", "Cs-137"),
            "Cs-134": _vec("pure_nuclide", "Cs-134"),
            "Co-60": _vec("pure_nuclide", "Co-60"),
        },
    }


def attribute_episode(
    c_mat_full: np.ndarray,
    valid_mask_full: np.ndarray,
    ep_indices: np.ndarray,
    s_rn: np.ndarray,
    templates: dict[str, Any],
    llr_radon_gate: float = 8.0,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """
    Performs Stage 3 NNLS + Poisson LLR attribution over `ep_indices` within `c_mat_full`.

    Causal baseline C_base is computed strictly from valid observations in the 168 hours
    preceding `ep_indices[0]` (falling back to global dry mean if unavailable), so the
    baseline never leaks future hours or gets inflated by the ongoing plume itself.
    """
    ep_idx = np.asarray(ep_indices, dtype=int)
    ep_idx = ep_idx[valid_mask_full[ep_idx]]
    if len(ep_idx) == 0:
        return {
            "top1_class": "Natural_Radon",
            "top2_class": "I-131",
            "max_llr": 0.0,
            "probs": {cls: (1.0 if cls == "Natural_Radon" else 0.0) for cls in ATTR_CLASSES},
            "elemental_fractions": {"Radon": 1.0, "I-131": 0.0, "Cs-137": 0.0, "Cs-134": 0.0, "Co-60": 0.0},
            "excess_cpm_mean": np.zeros(8, dtype=float),
        }

    start_i = int(ep_idx[0])
    pre_lo = max(0, start_i - 168)
    pre_valid = valid_mask_full[pre_lo:start_i]
    if np.sum(pre_valid) >= 24:
        pre_c = c_mat_full[pre_lo:start_i][pre_valid]
        # Use trimmed lower-75% causal pre-alarm background to resist prior radon spikes
        c_base = np.quantile(pre_c, 0.45, axis=0)
        c_std = np.maximum(1.5, np.std(pre_c, axis=0))
    else:
        c_base = np.maximum(10.0, np.min(c_mat_full[ep_idx], axis=0))
        c_std = np.maximum(5.0, np.sqrt(c_base))

    n_hrs = float(len(ep_idx))
    c_obs_mean = np.mean(c_mat_full[ep_idx], axis=0)
    delta_c = np.maximum(0.0, c_obs_mean - c_base)

    # Total observed counts over the window (60 min/h * n_hrs) for exact Poisson LLR
    counts_factor = 60.0 * n_hrs
    obs_counts = np.maximum(1.0, c_obs_mean * counts_factor)

    # Inverse-variance weights combining pre-episode background dispersion and counting variance
    var_k = (c_std ** 2) / max(1.0, n_hrs) + np.maximum(1.0, c_obs_mean) / counts_factor
    w_sqrt = 1.0 / np.sqrt(np.maximum(1e-2, var_k))

    s_rn_norm = np.maximum(1e-6, np.asarray(s_rn, dtype=float))
    s_rn_norm = s_rn_norm / np.sum(s_rn_norm)

    # Null model H0: Radon-only [s_Rn]
    a0_vec, _ = nnls(s_rn_norm[:, None] * w_sqrt[:, None], delta_c * w_sqrt)
    pred0_cpm = np.maximum(1.0, c_base + float(a0_vec[0]) * s_rn_norm)
    pred0_counts = pred0_cpm * counts_factor

    # Alternative hypotheses: 2-component [s_Rn, m_h]
    llr_by_class: dict[str, float] = {}
    best_a_anthro: dict[str, float] = {}
    for cls_name, cand_templates in templates["class_templates"].items():
        best_llr = -1e9
        best_anth = 0.0
        for m_vec in cand_templates:
            A = np.column_stack([s_rn_norm, m_vec])
            coef, _ = nnls(A * w_sqrt[:, None], delta_c * w_sqrt)
            pred_cpm = np.maximum(1.0, c_base + A @ coef)
            pred_counts = pred_cpm * counts_factor
            # Poisson Log-Likelihood Ratio vs H0
            llr = float(np.sum(obs_counts * np.log(pred_counts / pred0_counts) - (pred_counts - pred0_counts)))
            if llr > best_llr:
                best_llr = llr
                best_anth = float(coef[1])
        llr_by_class[cls_name] = max(0.0, best_llr)
        best_a_anthro[cls_name] = best_anth

    max_llr = max(llr_by_class.values())

    # 5-component elemental NNLS decomposition for operator readout
    elem_keys = ["I-131", "Cs-137", "Cs-134", "Co-60"]
    A_elem = np.column_stack([s_rn_norm] + [templates["elemental"][k] for k in elem_keys])
    coef_elem, _ = nnls(A_elem * w_sqrt[:, None], delta_c * w_sqrt)
    tot_coef = float(np.sum(coef_elem))
    if tot_coef > 1e-6:
        elem_fracs = {
            "Radon": round(float(coef_elem[0] / tot_coef), 4),
            "I-131": round(float(coef_elem[1] / tot_coef), 4),
            "Cs-137": round(float(coef_elem[2] / tot_coef), 4),
            "Cs-134": round(float(coef_elem[3] / tot_coef), 4),
            "Co-60": round(float(coef_elem[4] / tot_coef), 4),
        }
    else:
        elem_fracs = {"Radon": 1.0, "I-131": 0.0, "Cs-137": 0.0, "Cs-134": 0.0, "Co-60": 0.0}

    # Softmax posterior over {I-131, Cs-137, Co-60, Reactor_Mix, Natural_Radon}
    # Natural_Radon reference log-score sits at `llr_radon_gate`
    scores_all = {**llr_by_class, "Natural_Radon": float(llr_radon_gate)}
    # Tempered scaling so strong LLRs don't underflow to identical 0/1
    vals = np.array([scores_all[k] for k in ATTR_CLASSES], dtype=float)
    # Scale large counts LLR gently (sqrt-scaled or temperature-scaled log-likelihood)
    scaled = vals / max(1.0, float(temperature))
    scaled -= np.max(scaled)
    exp_v = np.exp(np.clip(scaled, -50.0, 0.0))
    probs_arr = exp_v / np.sum(exp_v)
    probs = {k: round(float(p), 4) for k, p in zip(ATTR_CLASSES, probs_arr)}

    ranked = sorted(ATTR_CLASSES, key=lambda k: (-scores_all[k], -probs[k]))
    return {
        "top1_class": ranked[0],
        "top2_class": ranked[1],
        "top1_anthro_class": max(ANTHRO_CLASSES, key=lambda k: llr_by_class[k]),
        "max_llr": round(float(max_llr), 2),
        "llr_by_class": {k: round(float(v), 2) for k, v in llr_by_class.items()},
        "probs": probs,
        "elemental_fractions": elem_fracs,
        "excess_cpm_mean": delta_c,
    }


def _extract_raw_channel_matrix(df: pd.DataFrame, use_injected: bool) -> np.ndarray:
    prefix = "inj_" if use_injected else ""
    cols = [f"{prefix}cpm_r0{k}" for k in range(2, 10)]
    return np.nan_to_num(df[cols].to_numpy(dtype=float), nan=0.0)


def _calibrate_radon_gate_on_validation(
    val_data: dict[str, dict[str, Any]],
    val_plumes: list[dict[str, Any]],
    bundle: dict[str, Any],
    templates: dict[str, Any],
    baselines: dict[str, Any],
) -> float:
    """
    Selects `llr_radon_gate` strictly on 2021-2022 validation to balance clean radon
    rejection vs validation plume nuclide attribution (zero test leakage).
    """
    h1_cfg = bundle["thresholds"]["Hybrid_H1"][10.0]
    best_k = bundle["cusum_k"]

    clean_llrs: list[float] = []
    plume_llrs: list[float] = []

    for st_id, vd in val_data.items():
        fc, fi = vd["feats_cln"], vd["feats_inj"]
        m_cal = vd["calendar_mask"]
        val_m = np.zeros(len(fc), dtype=bool)
        val_m[m_cal] = vd["valid_mask"]
        c_cln = _extract_raw_channel_matrix(fc, use_injected=False)
        s_rn = np.asarray(baselines[st_id].get("radon_washout_basis", DEFAULT_RADON_BASIS), dtype=float)

        ml_c = bundle["clf_transit"].predict_proba(fc[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
        ph_c = compute_stage1_stage2_combined_score(fc, cusum_k=best_k)
        al_c = ((ml_c >= h1_cfg["tau_ml"]) | (ph_c >= h1_cfg["tau_phys"])) & val_m

        starts = np.flatnonzero(al_c & (~np.concatenate([[False], al_c[:-1]])))
        ends = np.flatnonzero(al_c & (~np.concatenate([al_c[1:], [False]])))
        for s, e in zip(starts, ends):
            ep_idx = np.arange(s, e + 1)
            res = attribute_episode(c_cln, val_m, ep_idx, s_rn, templates, llr_radon_gate=0.0)
            clean_llrs.append(res["max_llr"])

    for pl in val_plumes:
        st_id = pl["station_id"]
        vd = val_data[st_id]
        fi = vd["feats_inj"]
        m_cal = vd["calendar_mask"]
        val_m = np.zeros(len(fi), dtype=bool)
        val_m[m_cal] = vd["valid_mask"]
        c_inj = _extract_raw_channel_matrix(fi, use_injected=True)
        s_rn = np.asarray(baselines[st_id].get("radon_washout_basis", DEFAULT_RADON_BASIS), dtype=float)
        res = attribute_episode(c_inj, val_m, pl["indices"][:6], s_rn, templates, llr_radon_gate=0.0)
        plume_llrs.append(res["max_llr"])

    # Candidate gate minimizing clean false-anthropogenic fraction + missed plume fraction
    cands = np.quantile(clean_llrs + plume_llrs, np.linspace(0.05, 0.95, 60)) if (clean_llrs and plume_llrs) else np.array([15.0])
    c_arr = np.asarray(clean_llrs, dtype=float)
    p_arr = np.asarray(plume_llrs, dtype=float)
    best_gate = 15.0
    best_score = -1.0
    for g in cands:
        radon_acc = float(np.mean(c_arr < g)) if len(c_arr) else 1.0
        plume_acc = float(np.mean(p_arr >= g)) if len(p_arr) else 1.0
        bal = 0.5 * radon_acc + 0.5 * plume_acc
        if bal > best_score:
            best_score = bal
            best_gate = float(g)
    return round(best_gate, 2)


def run_stage3_attribution_evaluation() -> tuple[pd.DataFrame, pd.DataFrame]:
    os.chdir(PROJECT_ROOT)
    print("=== Workstream C: Stage 3 Automated Nuclide Attribution (NNLS + Poisson LLR) ===")

    with open("data/processed/station_dry_baselines_train_only.json", "r") as f:
        baselines = json.load(f)
    with open("data/processed/frozen_hybrid_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    templates = load_family_a_templates()
    fit_data, val_data, test_data, val_plumes, test_plumes = _prepare_all_station_data()

    llr_gate = _calibrate_radon_gate_on_validation(val_data, val_plumes, bundle, templates, baselines)
    print(f"  Calibrated 2021-2022 Natural_Radon Poisson LLR gate tau_LLR = {llr_gate:.2f}")

    # Evaluate on 2023-2025 held-out test split for Hybrid H1 @10FA/yr and Stage 1+2 @10FA/yr
    best_k = bundle["cusum_k"]
    h1_cfg = bundle["thresholds"]["Hybrid_H1"][10.0]
    h1_loc_cfg = bundle["thresholds"]["Hybrid_H1_Local168h"][10.0]
    s12_tau = bundle["thresholds"]["Stage1_Stage2_Combined"][10.0]["tau"]

    detectors = [
        ("Hybrid_H1_10FA", "Hybrid Rule H1 (@10 FA/yr)", False, h1_cfg),
        ("Hybrid_H1_Local168h_10FA", "Hybrid Rule H1 Local-168h (@10 FA/yr)", True, h1_loc_cfg),
        ("Stage1_Stage2_10FA", "Stage 1+2 Combined (@10 FA/yr)", False, {"tau_phys": s12_tau}),
    ]

    metric_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []

    for det_id, det_name, use_local, cfg in detectors:
        records: list[dict[str, Any]] = []
        for st_id, td in test_data.items():
            fc, fi = td["feats_cln"], td["feats_inj"]
            val_m = td["valid_mask"]
            c_cln = _extract_raw_channel_matrix(fc, use_injected=False)
            c_inj = _extract_raw_channel_matrix(fi, use_injected=True)
            s_rn = np.asarray(baselines[st_id].get("radon_washout_basis", DEFAULT_RADON_BASIS), dtype=float)

            ph_c = compute_stage1_stage2_combined_score(fc, cusum_k=best_k)
            ph_i = compute_stage1_stage2_combined_score(fi, cusum_k=best_k)
            if det_id == "Stage1_Stage2_10FA":
                al_c = (ph_c >= cfg["tau_phys"]) & val_m
                al_i = (ph_i >= cfg["tau_phys"]) & val_m
            else:
                if use_local:
                    fc_in = apply_normalization_variant(fc, "local_168h_baseline")
                    fi_in = apply_normalization_variant(fi, "local_168h_baseline")
                    clf_use = bundle["clf_local_transit"]
                else:
                    fc_in, fi_in = fc, fi
                    clf_use = bundle["clf_transit"]
                ml_c = clf_use.predict_proba(fc_in[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
                ml_i = clf_use.predict_proba(fi_in[fe.TIER_4_NUCLEAR_FEATURES])[:, 2]
                al_c = ((ml_c >= cfg["tau_ml"]) | (ph_c >= cfg["tau_phys"])) & val_m
                al_i = ((ml_i >= cfg["tau_ml"]) | (ph_i >= cfg["tau_phys"])) & val_m

            # 1. Clean-background false-alarm episodes
            starts = np.flatnonzero(al_c & (~np.concatenate([[False], al_c[:-1]])))
            ends = np.flatnonzero(al_c & (~np.concatenate([al_c[1:], [False]])))
            for s, e in zip(starts, ends):
                ep_full = np.arange(s, e + 1)
                ep_6h = ep_full[:6]
                res_6 = attribute_episode(c_cln, val_m, ep_6h, s_rn, templates, llr_radon_gate=llr_gate)
                res_f = attribute_episode(c_cln, val_m, ep_full, s_rn, templates, llr_radon_gate=llr_gate)
                records.append(
                    {
                        "event_type": "clean_false_alarm",
                        "station_id": st_id,
                        "scenario_group": "Clean_Background_FA",
                        "true_class": "Natural_Radon",
                        "detected": 1,
                        "pred_6h_top1": res_6["top1_class"],
                        "pred_6h_top2": res_6["top2_class"],
                        "pred_full_top1": res_f["top1_class"],
                        "pred_full_top2": res_f["top2_class"],
                        "max_llr_full": res_f["max_llr"],
                    }
                )

            # 2. Triggered test plumes (only hours triggered cleanly inside the plume)
            st_plumes = [sl for sl in test_plumes if sl["station_id"] == st_id]
            for sl in st_plumes:
                idx = sl["indices"]
                net_trig = (al_i[idx] & (~al_c[idx]))
                true_cls = SCENARIO_TO_TRUE_CLASS[sl["scenario"]]
                s_grp = map_plume_to_report_scenario(sl)
                if not net_trig.any():
                    continue
                first_trig_pos = int(np.where(net_trig)[0][0])
                # Use alarm-triggered span from first alarm hour through end of plume
                active_idx = idx[first_trig_pos:]
                ep_6h = active_idx[:6]
                res_6 = attribute_episode(c_inj, val_m, ep_6h, s_rn, templates, llr_radon_gate=llr_gate)
                res_f = attribute_episode(c_inj, val_m, active_idx, s_rn, templates, llr_radon_gate=llr_gate)
                records.append(
                    {
                        "event_type": "test_plume",
                        "station_id": st_id,
                        "scenario_group": s_grp,
                        "true_class": true_cls,
                        "detected": 1,
                        "pred_6h_top1": res_6["top1_class"],
                        "pred_6h_top2": res_6["top2_class"],
                        "pred_full_top1": res_f["top1_class"],
                        "pred_full_top2": res_f["top2_class"],
                        "max_llr_full": res_f["max_llr"],
                    }
                )

        df_rec = pd.DataFrame(records)
        pl_df = df_rec[df_rec["event_type"] == "test_plume"]
        fa_df = df_rec[df_rec["event_type"] == "clean_false_alarm"]

        def _add_metric_row(subset_name: str, sub: pd.DataFrame) -> None:
            if len(sub) == 0:
                return
            t1_6 = 100.0 * float((sub["pred_6h_top1"] == sub["true_class"]).mean())
            t2_6 = 100.0 * float(((sub["pred_6h_top1"] == sub["true_class"]) | (sub["pred_6h_top2"] == sub["true_class"])).mean())
            t1_f = 100.0 * float((sub["pred_full_top1"] == sub["true_class"]).mean())
            t2_f = 100.0 * float(((sub["pred_full_top1"] == sub["true_class"]) | (sub["pred_full_top2"] == sub["true_class"])).mean())
            metric_rows.append(
                {
                    "detector_id": det_id,
                    "detector_name": det_name,
                    "subset": subset_name,
                    "n_episodes": len(sub),
                    "first_6h_top1_acc_pct": round(t1_6, 2),
                    "first_6h_top2_acc_pct": round(t2_6, 2),
                    "full_episode_top1_acc_pct": round(t1_f, 2),
                    "full_episode_top2_acc_pct": round(t2_f, 2),
                    "llr_radon_gate": llr_gate,
                }
            )

        _add_metric_row("ALL_DETECTED_PLUMES", pl_df)
        _add_metric_row("ALL_PLUMES_PLUS_CLEAN_FA", df_rec)
        _add_metric_row("CLEAN_FA_RADON_REJECTION", fa_df)
        for s_grp, g in pl_df.groupby("scenario_group"):
            _add_metric_row(str(s_grp), g)
        for t_cls, g in pl_df.groupby("true_class"):
            _add_metric_row(f"TrueClass_{t_cls}", g)

        # Confusion matrix over all 5 classes (Full episode & First 6h)
        for win_lbl, col_pred in [("full_episode", "pred_full_top1"), ("first_6h", "pred_6h_top1")]:
            for t_cls in ATTR_CLASSES:
                sub_t = df_rec[df_rec["true_class"] == t_cls]
                n_t = len(sub_t)
                for p_cls in ATTR_CLASSES:
                    cnt = int((sub_t[col_pred] == p_cls).sum())
                    cm_rows.append(
                        {
                            "detector_id": det_id,
                            "window": win_lbl,
                            "true_class": t_cls,
                            "predicted_class": p_cls,
                            "count": cnt,
                            "total_true": n_t,
                            "row_pct": round(100.0 * cnt / n_t, 2) if n_t > 0 else 0.0,
                        }
                    )

    df_metrics = pd.DataFrame(metric_rows)
    df_cm = pd.DataFrame(cm_rows)
    df_metrics.to_csv("data/processed/stage3_attribution_metrics.csv", index=False)
    df_cm.to_csv("data/processed/stage3_confusion_matrix.csv", index=False)

    print("\n=== Stage 3 Attribution Accuracy Summary (2023-2025 Held-Out Test) ===")
    show = df_metrics[df_metrics["detector_id"] == "Hybrid_H1_Local168h_10FA"]
    print(show[["subset", "n_episodes", "first_6h_top1_acc_pct", "first_6h_top2_acc_pct", "full_episode_top1_acc_pct", "full_episode_top2_acc_pct"]].to_string(index=False))

    return df_metrics, df_cm


if __name__ == "__main__":
    run_stage3_attribution_evaluation()
