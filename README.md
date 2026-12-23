# Weather-aware radiation anomaly detection

MÜH401 multidisciplinary project, Group 7, Hacettepe University (Nuclear Engineering and Environmental Engineering).

Rain washes radon progeny out of the air and raises outdoor gamma count rates. Alarm rules based on the total count rate cannot tell this from a release of fission products. This repository contains the data pipeline, the detectors, the tests and the final report of a project that separates the two with the eight-channel gamma spectra of the US EPA RadNet network and airport weather data.

**Start here:** [final report (PDF)](report_work/final/report.pdf) · [Word version](report_work/final/report.docx) · [replay dashboard](dashboard/index.html) (open by double-click, no server or internet needed) · [live operations console](dashboard/ops.html) (`python src/ops_server.py`)

<p align="center">
  <a href="docs/screenshots/01_ops_network_overview.png"><img src="docs/screenshots/01_ops_network_overview.png" width="880" alt="RadNet Live Multi-Station Operations Console showing 10/11 active US EPA RadNet stations, 2026 KPIs, K-40 drift correction status, and 168h count-rate and 8-channel spectral charts."></a>
</p>

## Inside the consoles

Click any screenshot to open it full-size.

<table>
<tr>
  <td width="50%"><a href="docs/screenshots/02_ops_alert_triage.png"><img src="docs/screenshots/02_ops_alert_triage.png" alt="Alert triage queue showing 27 washout-suppressed episodes, open K-40 drift and radon alerts, operator notes, and IRIX XML export."></a></td>
  <td width="50%"><a href="docs/screenshots/03_ops_probe_lab.png"><img src="docs/screenshots/03_ops_probe_lab.png" alt="ANSI N42.42 / IEC 62755 spectroscopic probe lab identifying Ba-140/La-140 and comparing NaI(Tl), LaBr3(Ce), and HPGe detectors during rain."></a></td>
</tr>
<tr>
  <td align="center">Live Operations: Alert triage queue &amp; IRIX XML export</td>
  <td align="center">Probe Lab: ANSI N42.42 spectrum analyzer &amp; probe benchmarks</td>
</tr>
<tr>
  <td><a href="docs/screenshots/04_replay_birmingham_washout.png"><img src="docs/screenshots/04_replay_birmingham_washout.png" alt="Offline spectral replay of the April 2023 Birmingham thunderstorm (8,844 CPM): rolling 3-sigma triggers false alarms while Stage 1+2 and Hybrid H1 stay clear."></a></td>
  <td><a href="docs/screenshots/05_replay_rain_plus_plume.png"><img src="docs/screenshots/05_replay_rain_plus_plume.png" alt="Offline spectral replay of simulated fission-product plume S2 arriving during rain, detected via 8-channel spectral excess and Stage 3 Poisson LLR."></a></td>
</tr>
<tr>
  <td align="center">Replay: Birmingham storm washout (3-sigma false alarm vs. Hybrid Clear)</td>
  <td align="center">Replay: Simulated plume S2 detected during active rain</td>
</tr>
</table>

## Results

Models and background statistics are fitted on 2017–2020, thresholds are set on 2021–2022, and results are for 2023–2025 at five stations unless noted. False alarms are counted on real measurements. **All plumes are simulated** and added to real measurements, because no confirmed release reached these monitors in the study period.

<!-- results:start -->
| Detector | 2023–2025: plumes detected (%) | False alarms per station-year | 2026: plumes detected (%) | False alarms per station-year |
|---|---:|---:|---:|---:|
| Rolling 7-day 3-sigma rule | 48.0 | 82.6 | 70.0 | 80.5 |
| Stages 1 and 2 (physical rules) | 95.5 | 12.17 | 99.0 | 14.1 |
| Tier 4, passage labels, 168 h normalised | 99.0 | 9.04 | 99.0 | 9.50 |
| Hybrid H1 (either of the two) | 99.0 | 9.45 | 99.0 | 10.2 |

2023–2025: five stations and 200 synthetic plumes. 2026: 1 January to 24 November, ten stations and 100 synthetic plumes, without the weakest class. Except for the first row, thresholds were set to ten false alarms per station-year on 2021–2022. More results, confidence intervals and the limits of the method are in Section 4 of the report.
<!-- results:end -->

What the numbers do not show:

- Detection rates hold for the simulated plume sizes. They are not detection probabilities for a real accident.
- 2023–2025 results were seen during development, and program errors were corrected in December 2026 after the 2026 results of the earlier version were known. Neither period is a strictly blind test.
- The background in the Akkuyu case study is synthetic. No RESA measurements were used.
- The check with data from March 2011 (Fukushima) proves nothing about the detectors: the concentration at the fixed stations is not known hour by hour. Alarms in that period are not counted as detections.

## Figures from the report

<table>
<tr>
  <td width="50%"><a href="report_work/final/figures/fig1_flowchart.png"><img src="report_work/final/figures/fig1_flowchart.png" alt="End-to-end weather-aware radiation anomaly detection architecture flowchart (Stages 1, 2, 3 and Hybrid H1)."></a></td>
  <td width="50%"><a href="report_work/final/figures/fig2_washout_problem.png"><img src="report_work/final/figures/fig2_washout_problem.png" alt="Radon progeny washout surges during rainfall causing false alarms in gross-count detectors."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 1:</strong> System architecture &amp; causal evaluation pipeline</td>
  <td align="center"><strong>Fig. 2:</strong> Rain-induced radon washout vs. gross-count alarms</td>
</tr>
<tr>
  <td><a href="report_work/final/figures/fig12_hybrid_and_stage3_attribution.png"><img src="report_work/final/figures/fig12_hybrid_and_stage3_attribution.png" alt="Hybrid H1 cascade performance and Stage 3 nuclide attribution confusion matrix."></a></td>
  <td><a href="report_work/final/figures/fig14_akkuyu_resa_case_study.png"><img src="report_work/final/figures/fig14_akkuyu_resa_case_study.png" alt="Akkuyu / Mersin synthetic background case study with rainfall replay."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 12:</strong> Hybrid H1 cascade &amp; Stage 3 nuclide attribution</td>
  <td align="center"><strong>Fig. 14:</strong> Akkuyu / Mersin rainfall case study (synthetic background)</td>
</tr>
</table>

<details>
<summary>View all 11 additional report figures (Fig. 0, Fig. 3–11, Fig. 13)</summary>

<table>
<tr>
  <td width="50%"><a href="report_work/final/figures/fig0_rn222_bateman_chain.png"><img src="report_work/final/figures/fig0_rn222_bateman_chain.png" alt="Rn-222 Bateman decay chain and progeny gamma emissions."></a></td>
  <td width="50%"><a href="report_work/final/figures/fig3_detector_templates.png"><img src="report_work/final/figures/fig3_detector_templates.png" alt="Analytic vs. Monte Carlo 8-channel NaI(Tl) detector response templates."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 0:</strong> Rn-222 Bateman decay chain &amp; gamma lines</td>
  <td align="center"><strong>Fig. 3:</strong> Analytic vs. Monte Carlo 8-channel detector templates</td>
</tr>
<tr>
  <td><a href="report_work/final/figures/fig4_baseline_comparison.png"><img src="report_work/final/figures/fig4_baseline_comparison.png" alt="Baseline detector comparison across false-alarm budgets."></a></td>
  <td><a href="report_work/final/figures/fig5_ml_ablation_importance.png"><img src="report_work/final/figures/fig5_ml_ablation_importance.png" alt="Tier 1–4 feature ablation and importance rankings."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 4:</strong> Stage 1 baseline detector comparison</td>
  <td align="center"><strong>Fig. 5:</strong> Tier 1–4 ML feature ablation &amp; importance</td>
</tr>
<tr>
  <td><a href="report_work/final/figures/fig6_calibration_val_test_gap.png"><img src="report_work/final/figures/fig6_calibration_val_test_gap.png" alt="Probability calibration and validation-to-test gap diagnostics."></a></td>
  <td><a href="report_work/final/figures/fig7_uncertainty_deadlines.png"><img src="report_work/final/figures/fig7_uncertainty_deadlines.png" alt="Block-bootstrap uncertainty intervals and detection delay distributions."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 6:</strong> Calibration &amp; validation-to-test gap</td>
  <td align="center"><strong>Fig. 7:</strong> Bootstrap uncertainty &amp; detection delays</td>
</tr>
<tr>
  <td><a href="report_work/final/figures/fig8_loso_generalization.png"><img src="report_work/final/figures/fig8_loso_generalization.png" alt="11-station LOSO and 7-climate LOCO generalization results."></a></td>
  <td><a href="report_work/final/figures/fig9_tampa_step_change.png"><img src="report_work/final/figures/fig9_tampa_step_change.png" alt="Tampa 2022–2023 PMT gain-drift step change and SHAP counterfactual analysis."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 8:</strong> 11-station LOSO &amp; 7-climate generalization</td>
  <td align="center"><strong>Fig. 9:</strong> Tampa 2022–2023 gain-drift step change</td>
</tr>
<tr>
  <td><a href="report_work/final/figures/fig10_fukushima_and_alarm_audit.png"><img src="report_work/final/figures/fig10_fukushima_and_alarm_audit.png" alt="March 2011 Fukushima benchmark and N=100 clean-background alarm audit."></a></td>
  <td><a href="report_work/final/figures/fig11_nuclear_rules_and_decay.png"><img src="report_work/final/figures/fig11_nuclear_rules_and_decay.png" alt="Stage 2 physical nuclear rules: post-rain decay, window ratio, and filter-reset CUSUM."></a></td>
</tr>
<tr>
  <td align="center"><strong>Fig. 10:</strong> Fukushima 2011 check &amp; N=100 alarm audit</td>
  <td align="center"><strong>Fig. 11:</strong> Stage 2 nuclear rules &amp; post-rain decay</td>
</tr>
<tr>
  <td colspan="2" align="center"><a href="report_work/final/figures/fig13_prospective_2026_and_drift.png"><img src="report_work/final/figures/fig13_prospective_2026_and_drift.png" width="760" alt="2026 prospective evaluation and online Page–Hinkley gain-drift monitoring."></a><br><strong>Fig. 13:</strong> 2026 prospective evaluation &amp; online gain-drift monitoring</td>
</tr>
</table>

</details>

## Methods in brief

| Part | What it does | Code |
|---|---|---|
| Stage 1, B4c | Subtracts the station's radon spectrum from the excess over the last 168 h and scores what remains | `src/baselines.py` |
| Stage 2 | Physical rules: decay after rain, window ratio, cumulative sum | `src/stage2_nuclear_tests.py` |
| Tier 1–4 | Gradient-boosted trees with 12, 29, 30, 48 and 59 causal features | `src/feature_engineering.py`, `src/train_and_evaluate_rigorous.py` |
| Hybrid H1 | Alarm if either Tier 4 (168 h normalised) or the physical rules exceed their thresholds | `src/evaluate_hybrid_cascade.py` |
| Stage 3 | Names the most likely nuclide of an alarm by non-negative least squares | `src/stage3_nuclide_attribution.py` |
| Drift monitor | Page–Hinkley test on channel shares in dry hours | `src/online_gain_drift_monitor.py` |
| Plume simulation | Analytic detector response for fitting, own Monte Carlo response for testing | `src/detector_response.py`, `src/synthetic_injection.py` |

## Installation

Python 3.12 or newer, on Windows, macOS or Linux.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-lock.txt        # Windows: .venv\Scripts\pip
```

`requirements-lock.txt` holds the versions used for the reported results. `requirements.txt` gives minimum versions. A `Dockerfile` is included but the image has not been built or tested.

## Reproducing the results

```bash
python run_pipeline.py --check                  # list the stages and check their inputs
python run_pipeline.py --jobs 2 --resume        # run everything that is not up to date
python report_work/build_final_report.py        # figures must exist; writes report.tex, .pdf, .docx
python recompute_claims.py                      # check every number in the report and this file
python -m pytest --require-data                 # tests; --require-data fails instead of skipping when data are missing
```

- The first stages download about 1.2 GB from the public servers of EPA RadNet, NOAA NCEI, the Iowa Environmental Mesonet and Open-Meteo. Existing files are kept.
- A full run takes several hours. `RADNET_N_JOBS` sets the threads per model fit (default 2), `RADNET_SEED_WORKERS` the number of models fitted at the same time (default 1), and `RADNET_MODEL_CACHE` a folder in which fitted models are kept. None of them changes a result. If other programs use the processor, one thread per fit and several fits at a time (`RADNET_N_JOBS=1`, `RADNET_SEED_WORKERS=4`) is much faster. With 4 threads the largest stage needs about 2 GB of memory; feature tables are kept in temporary files (`src/frame_store.py`).
- Building the PDF needs `pdflatex` or `tectonic`; the builder uses the one it finds, or the program named in `RADNET_LATEX`.
- The Word file needs no other program. Word fills the page numbers of its lists when it asks to update the fields. If `RADNET_OFFICE_PYTHON` names the Python of a LibreOffice installation, the builder stores the page numbers for other viewers.
- The plume catalog `data/processed/synthetic_injection_catalog.csv` is generated with fixed seeds and is the same after every run. Other seeds or detector templates give other plumes and change all detection results.

### Where the numbers come from

`docs/report_values.csv` lists every number printed in the report with its source file. `docs/drift_table.csv` compares them with the November 2026 draft and gives the reason for each change. Both are written by the report builder; no result is typed by hand.

## Repository layout

| Path | Content |
|---|---|
| `run_pipeline.py` | Runs all stages in order |
| `src/`, `scripts/` | Data preparation, models, evaluation |
| `data/raw/`, `data/processed/` | Downloads and results; `data/DATA_MANIFEST.csv` holds checksums |
| `report_work/` | Report builder, figures, final report; `interim/` is the submitted interim report and is no longer updated |
| `dashboard/` | `index.html`: offline replays. `ops.html`: operator console, needs the local server |
| `docs/` | Analysis plan, protocols, notes, claim lists |
| `tests/` | Unit and integration tests |

`python src/ops_server.py` starts the operator console on `127.0.0.1`. Its "Poll live RadNet" button contacts EPA and Open-Meteo; nothing is contacted without it.

## Corrections in December 2026

The code was audited before submission. The main errors found and corrected are listed in the report (Section 5.2) and in `CHANGELOG.md`: a dose calibration that used test years, a filter-change reset that never took effect, silent replacement values for missing dose data, backward filling of missing values, and result figures typed by hand. The models were fitted again on 2017–2020 and the thresholds set again on 2021–2022.

## Data sources and licence

EPA RadNet and NOAA data are public domain. Terms of all sources are in [docs/data_licenses_and_terms.md](docs/data_licenses_and_terms.md). The code is under the MIT licence, the derived data sets and plume catalogs under CC BY 4.0.
