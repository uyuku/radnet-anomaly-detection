"""End-to-end pipeline runner.

Runs every stage from the raw downloads to the dashboard data in dependency order,
checks prerequisites and outputs, and stops at the first failure.

    python run_pipeline.py --dry-run --resume   show the plan and which stages are up to date
    python run_pipeline.py --jobs 2 --resume    run it, skipping stages that are up to date
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
EXTENDED_IDS = ("az_phoenix", "ne_omaha", "hi_honolulu", "ak_anchorage", "la_baton_rouge", "vt_burlington")
STATION_IDS = ("al_birmingham", "dc_washington", "ca_san_diego", "tx_dallas", "fl_tampa")


def processed(*names):
    return tuple(f"data/processed/{name}" for name in names)


MERGED = processed(*(f"merged_{s}_2017_2025.csv.gz" for s in STATION_IDS))
LABELED = processed(*(f"labeled_{s}_{split}.csv.gz" for s in STATION_IDS for split in ("train", "test")))
BASELINES = processed("station_dry_baselines_train_only.json")
CATALOG = processed("synthetic_injection_catalog.csv")
RADNET = tuple(f"data/raw/{name}.zip" for name in (
    "al_birmingham_2025-2007", "dc_washington_2025-2006", "ca_san_diego_2025-2006",
    "tx_dallas_2025-2007", "fl_tampa_2025-2008",
))
CANDIDATES = RADNET + tuple(f"data/raw/{name}.zip" for name in (
    "al_montgomery_2025-2006", "il_chicago_2025-2006", "tx_austin_2025-2007",
))
NOAA = tuple(f"data/raw/noaa_{s}_{y}.csv" for s in ("kbhm", "kdca", "ksan", "kdfw", "ktpa") for y in range(2017, 2026))
MERGED_EXT = processed(*(f"merged_{s}_2017_2025.csv.gz" for s in EXTENDED_IDS))
PROSPECTIVE_IDS = tuple(s for s in STATION_IDS + EXTENDED_IDS if s != "tx_dallas")  # Dallas was offline in 2026
MERGED_2026 = processed(*(f"merged_{s}_2026_prospective.csv.gz" for s in PROSPECTIVE_IDS))
DOSE = processed("dose_rate_cpm_regression_summary.csv")
TEMPLATES = processed("response_templates.csv")
BUNDLE = processed("frozen_hybrid_bundle.pkl")
BASELINES_EXT = processed("extended_station_dry_baselines_2017_2020.json")
MODEL_INPUTS = MERGED + LABELED + CATALOG + BASELINES
MODEL_TABLES = processed(*(f"model_{name}.csv" for name in (
    "feature_importance", "feature_importance_tier4", "roc_curve_data", "operating_points_summary",
    "stratified_evaluation_summary", "loso_evaluation_summary",
)))
RIGOROUS_TABLES = processed(*(f"rigorous_{name}.csv" for name in (
    "baseline_continuous_roc", "seed_level_results", "seed_statistical_tests",
    "continuous_roc_all_tiers", "benchmark_summary", "matched_detection_comparison",
    "loso_summary", "loso_stratified_detection", "template_sensitivity",
    "gain_drift_evaluation", "stratified_deadlines",
)))
EVAL_TABLES = processed(*(f"eval_{name}.csv" for name in (
    "benchmark_uncertainty_summary", "bootstrap_distributions", "detection_delay_summary",
    "empirical_delays", "confusion_matrices", "mlp_comparison_summary",
)))
ARTIFACT_TABLES = processed(
    "artifact_counting_noise.csv", "artifact_dose_circularity.csv", "artifact_filter_age_leakage.csv",
    "artifact_snr_stratification.csv", "benchmark_holdout_templates.csv", "benchmark_realism_comparison.csv",
    "plume_timing_comparison.csv",
)
BASELINE_TABLES = processed(
    "baseline_matched_detection_table.csv", "baseline_matched_fa_table.csv", "baseline_per_month.csv",
    "baseline_per_plume.csv", "baseline_roc_curve_points.csv", "ml_ablation_summary.csv",
)
THRESHOLD_TABLES = processed(
    "benchmark_fa_budget_operating_points.csv", "threshold_calibration_diagnostics.csv",
    "threshold_calibration_fa_budget_comparison.csv", "threshold_class_weight_sensitivity.csv",
    "threshold_event_metrics_and_delays.csv", "threshold_label_window_sensitivity.csv",
    "threshold_paired_vs_unpaired.csv", "threshold_saturation_by_seed.csv", "threshold_saturation_summary.csv",
    "tier_per_month.csv", "tier_per_plume.csv",
)
UNCERTAINTY_TABLES = processed(*(f"uncertainty_{name}.csv" for name in (
    "single_detector_intervals", "paired_comparisons", "week_vs_month_block_sensitivity",
    "matched_operating_point_resampled", "catalog_seed_runs", "catalog_seed_variance", "coverage_simulation",
)))
GENERALIZATION_TABLES = processed(
    "all_stations_yearly_baseline_drift.csv", "extended_loco_climate_summary.csv", "extended_loso_11station_summary.csv",
    "generalization_loso_per_month.csv", "generalization_loso_per_plume.csv", "loso_high_fa_stations_diagnosis.csv",
    "loso_local_calibration_results.csv", "loso_normalization_variants.csv", "loso_tampa_episode_category_summary.csv",
    "loso_tampa_false_alarms.csv", "tampa_channel_share_comparison.csv", "tampa_gain_drift_hypothesis_test.csv",
    "tampa_raw_data_quality_audit.csv", "temporal_generalization_by_station_year.csv", "temporal_generalization_by_year.csv",
) + BASELINES_EXT
STAGE2_TABLES = processed("stage2_scenario_breakdown.csv", "stage2_test_evaluation.csv", "stage2_threshold_calibration.csv")
STAGE3_TABLES = processed("stage3_attribution_metrics.csv", "stage3_confusion_matrix.csv")
DECAY_TABLES = processed("rain_event_decay_fits.csv", "rain_event_decay_station_summary.csv")
FUKUSHIMA_TABLES = processed("real_event_fukushima_evaluation.csv", "real_event_fukushima_station_summary.csv")
AKKUYU_TABLES = processed("akkuyu_mersin_case_study.csv", "akkuyu_mersin_storm_replay.csv")
DRIFT_TABLES = processed("gain_drift_monitor_results.csv", "gain_drift_tampa_timeseries.csv")


@dataclass(frozen=True)
class Step:
    script: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    folder: str = "src"
    exclusive: bool = False  # needs about 3 GB of memory: never runs next to another stage
    download: bool = False  # fetches raw files; up to date as soon as the files exist
    updates: tuple[str, ...] = ()  # inputs that the stage itself extends; ignored when its age is checked


def build_plan(script_filter: str | None = None) -> list[Step]:
    steps = [
        # Raw data. A fresh checkout must download the index before parsing it.
        Step("download_pilot_data.py", outputs=CANDIDATES + ("data/raw/radnet_csv_file_downloads.html",), download=True),
        Step("parse_stations.py", ("data/raw/radnet_csv_file_downloads.html",), processed("radnet_station_inventory.csv")),
        Step("analyze_pilot_stations.py", CANDIDATES, processed("pilot_station_metrics.csv", "pilot_station_channel_missingness.csv", "candidate_pilot_stations_comparison.csv")),
        Step("download_noaa_data.py", outputs=NOAA, download=True),
        Step("audit_noaa_precipitation.py", NOAA, processed("noaa_precipitation_audit.csv", "noaa_station_summary.csv")),
        Step("merge_radnet_weather.py", RADNET + NOAA, MERGED + processed("merge_audit_summary.csv")),
        Step("prepare_extended_stations.py", MERGED, MERGED_EXT + processed("extended_station_coverage_audit.csv")),
        Step("download_prospective_2026.py", MERGED, MERGED_2026, download=True),
        Step("summarize_station_hours.py", MERGED + MERGED_EXT + MERGED_2026, processed("station_hours_summary.csv"), folder="scripts"),
        # Descriptive statistics.
        Step("plot_rain_events.py", MERGED),
        Step("characterize_baseline_cycles.py", MERGED, processed("diurnal_cycle_summary.csv", "filter_cycle_summary.csv")),
        Step("analyze_filter_cycles_multi_station.py", MERGED, processed("multi_station_filter_cycle_summary.csv")),
        Step("analyze_timestamp_lags.py", MERGED, processed("lag_cross_correlation.csv")),
        Step("analyze_rain_washout_distribution.py", MERGED, processed("rain_washout_surge_distribution.csv")),
        Step("evaluate_baseline.py", MERGED, processed("baseline_threshold_evaluation.csv")),
        Step("plot_baseline_timeline.py", MERGED),
        Step("analyze_washout_spectrum.py", MERGED, processed("rain_washout_spectral_shares.csv")),
        Step("fit_rain_event_decay.py", MERGED + MERGED_EXT, DECAY_TABLES),
        # Calibration on 2017-2020 only, then the plume catalog and the labelled series.
        Step("compute_train_only_baselines.py", MERGED, BASELINES),
        Step("calibrate_dose_coupling.py", MERGED + BASELINES, DOSE),
        Step("artifact_tests.py", MERGED + BASELINES + DOSE + ("configs/config.yaml",), LABELED + CATALOG + TEMPLATES + ARTIFACT_TABLES + processed("labeled_dataset_reconciliation_summary.csv")),
        Step("verify_detector_response.py", TEMPLATES, processed("detector_response_verification.csv", "detector_response_662kev.json"), folder="scripts"),
        Step("audit_injection_catalog.py", MERGED + LABELED + CATALOG, processed("injection_catalog_audit_summary.csv", "injection_catalog_audit_verification.csv")),
        Step("plot_synthetic_injections.py", LABELED + CATALOG + BASELINES + processed("rain_washout_spectral_shares.csv")),
        # Model training and evaluation.
        Step("train_and_evaluate_models.py", LABELED + CATALOG + BASELINES, MODEL_TABLES),
        Step("train_and_evaluate_rigorous.py", LABELED + CATALOG + BASELINES, RIGOROUS_TABLES + processed("eval_mlp_calibration_comparison.csv")),
        Step("evaluate_rain_masked_baseline.py", LABELED + CATALOG + BASELINES + processed("rigorous_baseline_continuous_roc.csv"), processed("rain_masked_baseline_roc.csv")),
        Step("evaluate_baselines.py", MODEL_INPUTS, BASELINE_TABLES),
        Step("evaluate_threshold_diagnosis.py", MODEL_INPUTS + processed("rigorous_benchmark_summary.csv"), THRESHOLD_TABLES, updates=processed("rigorous_benchmark_summary.csv")),
        Step("evaluate_uncertainty_protocol.py", LABELED + CATALOG + BASELINES, EVAL_TABLES),
        Step("plot_uncertainty_evaluation.py", EVAL_TABLES),
        Step("evaluate_uncertainty.py", MODEL_INPUTS + EVAL_TABLES + processed("baseline_per_plume.csv", "baseline_per_month.csv", "tier_per_plume.csv", "tier_per_month.csv", "rigorous_seed_statistical_tests.csv"), UNCERTAINTY_TABLES, updates=processed("rigorous_seed_statistical_tests.csv")),
        Step("evaluate_generalization.py", MODEL_INPUTS + MERGED_EXT + processed("baseline_matched_detection_table.csv", "baseline_matched_fa_table.csv"), GENERALIZATION_TABLES, exclusive=True),
        # Real event check and alarm review.
        Step("evaluate_real_event.py", LABELED + CATALOG + BASELINES + processed("benchmark_fa_budget_operating_points.csv"), FUKUSHIMA_TABLES),
        Step("compute_fukushima_physics.py", FUKUSHIMA_TABLES + DOSE, processed("fukushima_physics_recomputation.json"), folder="scripts"),
        Step("adjudicate_clean_alarms.py", LABELED + CATALOG + BASELINES + processed("benchmark_fa_budget_operating_points.csv"), ("docs/rule_categorized_test_alarms.csv",) + processed("rule_categorized_test_alarms_summary.csv")),
        Step("generate_alarm_review_sheet.py", LABELED + ("docs/rule_categorized_test_alarms.csv",), ("docs/alarm_review_sheet.csv",), folder="scripts"),
        # Stage 2 rules, hybrid cascade, Stage 3 attribution.
        Step("stage2_nuclear_tests.py", MODEL_INPUTS + DECAY_TABLES, STAGE2_TABLES),
        Step("evaluate_hybrid_cascade.py", MODEL_INPUTS + STAGE2_TABLES, BUNDLE + processed("hybrid_cascade_evaluation.csv", "hybrid_ood_holdout.csv")),
        Step("stage3_nuclide_attribution.py", MODEL_INPUTS + BUNDLE + TEMPLATES, STAGE3_TABLES),
        # Frozen models on 2026 data, drift monitor, Akkuyu case study, exploratory engines.
        Step("evaluate_prospective_2026.py", BUNDLE + MERGED_2026 + MERGED + MERGED_EXT + BASELINES + BASELINES_EXT, processed("prospective_2026_storms.csv", "prospective_2026_summary.csv", "prospective_2026_weather_comparison.csv")),
        Step("online_gain_drift_monitor.py", BUNDLE + LABELED + MERGED_2026 + MERGED_EXT + BASELINES_EXT, DRIFT_TABLES),
        Step("evaluate_akkuyu_mersin_resa.py", BUNDLE + BASELINES + STAGE3_TABLES + DECAY_TABLES, AKKUYU_TABLES),
        Step("adaptive_stage12_engine.py", BUNDLE + MODEL_INPUTS + MERGED_EXT + MERGED_2026 + BASELINES_EXT, processed("operational_adaptive_stage12_benchmark.csv")),
        Step("spectroscopic_probe_adapter.py", outputs=processed("spectroscopic_probe_comparison.csv")),
        # Matched post hoc analysis, dashboard data and overview plots.
        Step("export_test_scores.py", MODEL_INPUTS + BASELINE_TABLES, processed("test_scores_hourly.csv.gz", "test_scores_manifest.json", "test_scores_per_plume.csv.gz", "test_scores_thresholds.csv"), folder="scripts"),
        Step("generate_post_hoc_matched_analysis.py", processed("test_scores_hourly.csv.gz", "test_scores_per_plume.csv.gz"), processed("post_hoc_matched_test_curves.csv", "post_hoc_matched_test_table.csv"), folder="scripts"),
        Step("summarize_false_alarm_cluster.py", MERGED + processed("test_scores_hourly.csv.gz", "baseline_per_month.csv", "baseline_matched_fa_table.csv"), processed("false_alarm_cluster_san_diego_2025.csv"), folder="scripts"),
        Step("diagnose_val_test_gap.py", processed("baseline_matched_detection_table.csv", "baseline_per_plume.csv"), processed("val_test_gap_diagnosis.csv"), folder="scripts"),
        Step("export_dashboard_replays.py", BUNDLE + MODEL_INPUTS + MERGED_2026 + AKKUYU_TABLES + STAGE3_TABLES + DRIFT_TABLES + BASELINES_EXT, ("dashboard/replay_data.json", "dashboard/replay_data.js")),
        Step("plot_model_evaluation.py", MODEL_TABLES + LABELED + BASELINES + processed("rigorous_baseline_continuous_roc.csv")),
        Step("plot_rigorous_evaluation.py", RIGOROUS_TABLES),
        Step("plot_environmental_engineering_synthesis.py", LABELED + processed("diurnal_cycle_summary.csv", "rigorous_baseline_continuous_roc.csv", "rigorous_benchmark_summary.csv")),
    ]
    return [step for step in steps if script_filter is None or step.script == script_filter]


def missing_inputs(steps: list[Step], root: Path = ROOT) -> dict[str, list[str]]:
    """Check prerequisites, accounting for outputs of earlier planned steps."""
    produced = set()
    missing = {}
    for step in steps:
        absent = [name for name in step.inputs if name not in produced and not (root / name).is_file()]
        if absent:
            missing[step.script] = absent
        produced.update(step.outputs)
    return missing


def dependencies(steps: list[Step]) -> dict[int, set[int]]:
    """Map each step to the earlier steps that write its inputs."""
    writers: dict[str, list[int]] = {}
    deps: dict[int, set[int]] = {}
    for idx, step in enumerate(steps):
        deps[idx] = {w for name in step.inputs for w in writers.get(name, [])}
        for name in step.outputs:
            writers.setdefault(name, []).append(idx)
    return deps


def is_up_to_date(step: Step, root: Path = ROOT) -> bool:
    """True when all outputs exist and are newer than the stage script and all inputs.

    Changes in shared modules are not tracked; delete the outputs after editing one.
    """
    if not step.outputs or not all((root / name).is_file() for name in step.outputs):
        return False
    if step.download:
        return True
    sources = [root / step.folder / step.script] + [root / name for name in step.inputs if name not in step.updates]
    if not all(path.is_file() for path in sources):
        return False
    oldest_output = min((root / name).stat().st_mtime for name in step.outputs)
    return oldest_output >= max(path.stat().st_mtime for path in sources)


def _run_step(step: Step, root: Path, env: dict[str, str], log_dir: Path | None = None) -> int:
    command = [sys.executable, str(root / step.folder / step.script)]
    start = time.monotonic()
    if log_dir is None:
        result = subprocess.run(command, cwd=root, env=env)
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / f"{Path(step.script).stem}.log", "w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"  {step.script}: exit {result.returncode} after {time.monotonic() - start:.0f} s", flush=True)
    if result.returncode:
        print(f"FAILED: {step.script} (exit {result.returncode})", file=sys.stderr)
        return result.returncode if result.returncode > 0 else 1
    absent = [name for name in step.outputs if not (root / name).is_file()]
    if absent:
        print(f"FAILED: {step.script} did not produce {', '.join(absent)}", file=sys.stderr)
        return 1
    return 0


def execute_plan(
    steps: list[Step], root: Path = ROOT, jobs: int = 1, resume: bool = False, log_dir: Path | None = None
) -> int:
    missing = missing_inputs(steps, root)
    if missing:
        print("Missing prerequisites. Run earlier pipeline steps first:", file=sys.stderr)
        for script, names in missing.items():
            print(f"  {script}: {', '.join(names)}", file=sys.stderr)
        return 2
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])))
    env.setdefault("MPLBACKEND", "Agg")
    deps = dependencies(steps)
    waiting, done, running = list(range(len(steps))), set(), {}
    exit_code = 0
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        while running or (waiting and exit_code == 0):
            # In plan order; with one job this is the plan order itself.
            for idx in list(waiting) if exit_code == 0 else []:
                if len(running) >= max(1, jobs) or any(steps[i].exclusive for i in running.values()):
                    break
                if deps[idx] - done or (steps[idx].exclusive and running):
                    if jobs <= 1:
                        break
                    continue
                waiting.remove(idx)
                if resume and is_up_to_date(steps[idx], root):
                    print(f"[{idx + 1}/{len(steps)}] {steps[idx].script}: up to date", flush=True)
                    done.add(idx)
                    continue
                print(f"[{idx + 1}/{len(steps)}] {steps[idx].script}", flush=True)
                running[pool.submit(_run_step, steps[idx], root, env, log_dir)] = idx
            if not running:
                continue
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                idx = running.pop(future)
                code = future.result()
                if code and not exit_code:
                    exit_code = code
                done.add(idx)
    if exit_code:
        return exit_code
    print(f"Pipeline complete: {len(steps)} steps succeeded.")
    return 0


def main(argv=None) -> int:
    valid_scripts = [step.script for step in build_plan()]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", choices=valid_scripts, help="Run only a specific script step (all steps by default)")
    parser.add_argument("--jobs", type=int, default=1, help="Independent stages to run at the same time (about 1 GB of memory each)")
    parser.add_argument("--log-dir", type=Path, help="Write the output of each stage to its own file in this folder")
    parser.add_argument("--resume", action="store_true", help="Skip stages whose outputs are newer than their script and inputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Show every command without executing or downloading")
    mode.add_argument("--check", action="store_true", help="Check prerequisites for the selected plan without running it")
    args = parser.parse_args(argv)
    steps = build_plan(args.script)
    if args.dry_run:
        for idx, step in enumerate(steps, start=1):
            command = subprocess.list2cmdline([sys.executable, str(ROOT / step.folder / step.script)])
            print(f"[{idx}/{len(steps)}] {command}" + (" (up to date)" if args.resume and is_up_to_date(step) else ""))
        print("Plan only; no scripts were run. Use --check to validate prerequisites.")
        return 0
    if args.check:
        missing = missing_inputs(steps)
        for script, names in missing.items():
            print(f"MISSING {script}: {', '.join(names)}")
        if not missing:
            print(f"Prerequisites satisfied for {len(steps)} steps (including outputs of preceding planned steps).")
        return 2 if missing else 0
    try:
        return execute_plan(steps, jobs=args.jobs, resume=args.resume, log_dir=args.log_dir)
    except KeyboardInterrupt:
        print("Pipeline interrupted.", file=sys.stderr)
        return 130
    except OSError as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
