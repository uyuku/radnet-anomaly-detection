"""
Builds the MUH401 Interim Report (report_work/interim/report.docx and report_work/interim/report.pdf).

Strictly enforces all Interim Report and user formatting rules:
- CEV309 / MUH401 Hacettepe University cover page with the official Hacettepe emblem logo,
  Supervisor (Prof. Dr. Şule Ergün), Student Name & ID table (Necdet Ömer BARUT | 2230867059),
  Academic Year/Semester (2026-2027 Fall Semester), and Submission Date (November 2026).
- Times New Roman font throughout text, tables, headings, and figures.
- Centered "Abstract" heading (150-200 words, zero citations/figures/tables/performance numbers).
- Black Table of Contents, List of Tables, and List of Figures links, plus a single-page
  4-column List of Abbreviations.
- Sub-items and procedures formatted as a. b. c. instead of bullets or dots.
- Clickable numbered references [1], [2], ... in order of appearance jumping directly to the References list,
  with every cited reference individually discussed in context and compared in Table 1.
- Eight clear figures and flowcharts (Figures 1 to 8) distributed across Sections 1, 2, and 3,
  placed strictly in-place ([H]) so floats never split sentences across pages.
- Proper LaTeX inline math ($...$) and multi-line aligned equations (\\begin{aligned}...\\end{aligned})
  so no formula or symbol ever overflows or prints raw underscores/carets.
- Concise Section 4 Conclusion summarizing the established framework and upcoming final evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report_work"))

from doc_builder import build_docx_and_pdf, load_reference_pool


def get_interim_spec() -> dict:
    pool = load_reference_pool()
    cited_keys_list: list[str] = []

    def _register_key(k: str) -> None:
        if k not in cited_keys_list:
            cited_keys_list.append(k)

    def c(*keys: str) -> str:
        for k in keys:
            _register_key(k)
        joined = ",".join(keys)
        return f"[[CITE:{joined}]]"

    def c_inline(key: str) -> str:
        _register_key(key)
        author = pool[key]["intext_author"]
        return f"{author} [[CITE:{key}]]"

    # Abstract: strictly 150-200 words, zero citations, zero figures/tables, zero performance numbers, zero parentheses
    abstract_text = (
        "Continuous gamma-ray air-particulate monitoring networks operate across continental scales to provide early "
        "warning of atmospheric radionuclide releases. In the United States Environmental Protection Agency RadNet "
        "monitoring system, airborne particulate beta-gamma activity is collected on moving or fixed filter media "
        "and measured hourly across eight sodium iodide scintillation energy windows. A fundamental operational "
        "confounder in these measurements is wet deposition of short-lived natural radon progeny during precipitation. "
        "Rainfall scavenges atmospheric lead-214 and bismuth-214 aerosols onto the ground and filter media, producing "
        "transient count-rate surges that overlap the photon energy windows of anthropogenic fission and activation "
        "products such as iodine-131, cesium-137, and cobalt-60. Because no radiological release occurred across the "
        "monitoring network during the 2017 to 2025 study period, this project formulates a controlled computational "
        "benchmark that evaluates false alarms on real multi-station background observations and evaluates plume "
        "detectability through physics-based synthetic radionuclide injections. The methodology integrates causal "
        "spectral radon-basis projection, coupled Bateman wet-deposition kinetics, ambient dose-rate consistency "
        "modeling, and gradient-boosted decision trees across eleven monitoring stations. The expected contribution "
        "is a reproducible benchmark framework and quantitative characterization of spectral and meteorological "
        "radon-washout suppression methods."
    )

    abbreviations = [
        ["CPM", "Counts per minute"],
        ["CZT", "Cadmium zinc telluride"],
        ["ENSDF", "Evaluated Nuclear Structure Data File"],
        ["EPA", "United States Environmental Protection Agency"],
        ["FWHM", "Full width at half maximum"],
        ["G-GBDT", "Gross Count Gradient Boosting"],
        ["GRP", "Global Radon Projection"],
        ["GW-GBDT", "Gross and Weather Gradient Boosting"],
        ["ICRP", "International Commission on Radiological Protection"],
        ["ISD", "Integrated Surface Database"],
        ["LOSO", "Leave-one-station-out"],
        ["LRP", "Local Radon Projection"],
        ["LWR", "Linear Weather Regression"],
        ["NaI(Tl)", "Thallium-activated sodium iodide"],
        ["NIST", "National Institute of Standards and Technology"],
        ["NMS", "Non-Negative Matrix Subspace"],
        ["NOAA", "National Oceanic and Atmospheric Administration"],
        ["NP-GBDT", "Nuclear-Physics Gradient Boosting"],
        ["NW-ABL", "Nuclear-Without-Weather Ablation"],
        ["ODE", "Ordinary differential equation"],
        ["OSA", "Operational Screening Approximation"],
        ["PCA", "Principal component analysis"],
        ["PCS", "Principal Component Subspace"],
        ["RGZ", "Rolling 7-Day Gross Z-Score"],
        ["RMZ", "Rain-Masked Dry Gross Z-Score"],
        ["SDT", "Supervised Shallow Decision Tree"],
        ["SDZ", "Static Dry Gross Z-Score"],
        ["S-GBDT", "Spectral Gradient Boosting"],
        ["SLR", "Supervised Logistic Regression"],
        ["SNR", "Signal-to-noise ratio"],
        ["SRP", "Spectral Radon Projection"],
        ["SWR", "Spline Weather Regression"],
        ["UIF", "Unsupervised Isolation Forest"],
        ["USVM", "Unsupervised One-Class Support Vector Machine"],
        ["UTC", "Coordinated Universal Time"],
        ["WSB-ABL", "Weather-Spectral Plus Washout Kinetics Ablation"],
        ["WS-GBDT", "Weather-Spectral Gradient Boosting"],
        ["WS-MLP", "Weather-Spectral Neural Network"],
        ["WSS-ABL", "Weather-Spectral Plus Stripping Ablation"],
    ]

    # Table 1 (in Section 2.4): Synthesis and Comparison of Representative Literature Approaches
    table_lit_headers = [
        "Study and Reference",
        "Sensor or Network Type",
        "Methodological Approach",
        "Treatment of Radon Washout and Weather",
        "Key Limitation Relative to Present Study",
    ]
    table_lit_rows = [
        [
            f"Currie (1968) {c('Currie1968')}",
            "Single-channel radiochemical and gross counters",
            "Parametric Poisson critical level and detection limit",
            "Assumes stationary Gaussian or Poisson background",
            "Fails when precipitation washout violates background stationarity",
        ],
        [
            f"Takeuchi & Katase (1982) {c('Takeuchi1982')}; Mercier et al. (2009) {c('Mercier2009')}",
            "Stationary outdoor gamma dose-rate monitors",
            "Bateman rainout-washout ODEs and air-mass rain regression",
            "Models surface dose surges from wet-deposited Pb-214 and Bi-214",
            "Does not perform multi-channel spectral stripping or plume detection",
        ],
        [
            f"Detwiler et al. (2015) {c('Detwiler2015')}; Bilton et al. (2019) {c('Bilton2019')}",
            "Multi-channel NaI(Tl) aerial and mobile spectrometers",
            "Spectral nuisance rejection and non-negative matrix factorization (NMF)",
            "Projects K-40, U, and Th background components into low-rank subspaces",
            "Developed for short-integration full spectra rather than hourly 8-bin filter telemetry",
        ],
        [
            f"Bandstra et al. (2023) {c('Bandstra2023')}; Alamaniotis (2024) {c('Alamaniotis2024')}",
            "High-resolution gamma spectroscopy benchmarks",
            "Explainable machine learning and mode-driven background estimation",
            "Focuses on spectral feature attribution under stationary background",
            "Does not incorporate precipitation washout kinetics or surface weather",
        ],
        [
            f"Breitkreutz et al. (2023) {c('Breitkreutz2023')}; Frankemölle et al. (2025) {c('Frankemolle2025')}",
            "European ambient gamma dose-rate networks",
            "Neural time-series anomaly detection and Bayesian spatial prediction",
            "Uses meteorological covariates to predict ambient dose rate",
            "Univariate dose-rate telemetry cannot separate spectrally overlapping nuclides",
        ],
        [
            f"Karafasoulis & Kyriakis (2026) {c('Karafasoulis2026')}; Lalor et al. (2026) {c('Lalor2026')}",
            "CZT and NaI(Tl) spectral detectors",
            "Autoencoder anomaly detection and sim-to-real domain adaptation",
            "Addresses synthetic-to-real spectral mismatch across standoff distances",
            "Not benchmarked across multi-year rain washout regimes or filter tape cycles",
        ],
        [
            "Present MUH 401 Study",
            "11-station EPA RadNet 8-channel NaI(Tl) + NOAA ISD weather",
            "Spectral radon projection (SRP), Bateman ODE kinetics, ICRP-74 dose check, and LightGBM",
            "Couples high-energy Bi-214 stripping (R07–R08) with causal weather and washout kinetics",
            "Evaluated on 8-channel hourly bins using synthetic plumes injected into real background",
        ],
    ]

    # Table 2 (in Section 3.2): Monitoring Station Registry and Meteorological Regimes
    table1_headers = [
        "Station Name",
        "Call Sign",
        "Climate Regime",
        "Study Cohort",
        "Valid Hours",
        "Sync. Hours",
        "Rain Hours",
        "Dry Gross CPM",
    ]
    table1_rows = [
        ["Birmingham, AL", "KBHM", "Humid Subtropical", "Primary 5-Station", "67,065", "64,468", "4,104", "3,885.2"],
        ["Washington, DC", "KDCA", "Temperate Maritime", "Primary 5-Station", "67,886", "64,865", "4,575", "2,031.6"],
        ["San Diego, CA", "KSAN", "Coastal Semi-Arid", "Primary 5-Station", "73,821", "70,844", "1,452", "6,940.7"],
        ["Dallas, TX", "KDFW", "Subtropical Plains", "Primary 5-Station", "61,870", "61,865", "2,718", "2,918.7"],
        ["Tampa, FL", "KTPA", "Humid Gulf Coastal", "Primary 5-Station", "63,925", "62,508", "2,757", "2,081.5"],
        ["Phoenix, AZ", "KPHX", "Arid Hot Desert", "Extended 11-Station", "65,128", "65,128", "612", "6,184.2"],
        ["Omaha, NE", "KOMA", "Cold Continental", "Extended 11-Station", "66,892", "66,892", "2,894", "4,247.8"],
        ["Honolulu, HI", "PHNL", "Tropical Trade-Wind", "Extended 11-Station", "60,081", "60,081", "2,145", "1,982.0"],
        ["Anchorage, AK", "PANC", "Subarctic Coastal", "Extended 11-Station", "62,829", "62,829", "3,120", "1,651.4"],
        ["Baton Rouge, LA", "KBTR", "High-Rain Gulf Coast", "Extended 11-Station", "64,681", "64,681", "4,380", "2,888.5"],
        ["Burlington, VT", "KBTV", "Northern Continental", "Extended 11-Station", "54,268", "54,268", "3,610", "3,332.7"],
    ]

    # Table 3 (in Section 3.2): Detector Energy Channel Specifications
    table2_headers = [
        "Channel",
        "Configured Window (keV)",
        "Centroid (keV)",
        "Primary Natural Background Contributors",
        "Primary Anthropogenic Plume Contributors",
    ]
    table2_rows = [
        ["R02", "101 to 200", "150", "Compton backscatter and terrestrial skyshine", "Low-energy Compton continuum of fission gamma rays"],
        ["R03", "201 to 400", "300", "Lead-214 photopeaks at 295 keV and 352 keV", "Iodine-131 at 364 keV and Tellurium-132 at 228 keV"],
        ["R04", "401 to 600", "500", "Compton continuum of Bismuth-214", "Ruthenium-103 at 497 keV, Iodine-132 at 523 keV, Barium-140 at 537 keV"],
        ["R05", "601 to 800", "700", "Bismuth-214 photopeak at 609 keV", "Cesium-137 at 662 keV, Cesium-134 at 605 and 796 keV, Zirconium-95 at 724 keV"],
        ["R06", "801 to 1000", "900", "Thallium-208 at 861 keV and Actinium-228 at 911 keV", "Compton continuum of Cobalt-60 and Lanthanum-140"],
        ["R07", "1001 to 1400", "1200", "Bismuth-214 at 1120, 1238, and 1378 keV", "Cobalt-60 photopeaks at 1173 and 1332 keV, Cesium-134 at 1365 keV"],
        ["R08", "1401 to 1800", "1600", "Potassium-40 at 1461 keV and Bismuth-214 at 1764 keV", "Lanthanum-140 photopeak at 1596 keV"],
        ["R09", "1801 to 2200", "2000", "Bismuth-214 at 2204 keV and cosmic muon continuum", "High-energy summing and cosmic-ray background"],
    ]

    # Table 4 (in Section 3.4): Canonical Method Naming Registry and Input Feature Groups
    table3_headers = [
        "Abbr.",
        "Canonical Method Name",
        "Method Paradigm",
        "Input Feature Group and Dimensionality",
        "Training Requirement",
    ]
    table3_rows = [
        ["RGZ", "Rolling 7-Day Gross Z-Score", "Parametric rolling threshold", "168 h trailing gross count rate mean and standard deviation, 1 input", "Clean background only"],
        ["SDZ", "Static Dry Gross Z-Score", "Parametric static threshold", "2017 to 2020 fit-fold dry gross count mean and standard deviation, 1 input", "Fit-fold dry background"],
        ["RMZ", "Rain-Masked Dry Gross Z-Score", "Weather-gated static threshold", "Static dry Z-score masked during rainfall and for 6 h or 12 h after rain, 2 inputs", "Fit-fold dry background"],
        ["LWR", "Linear Weather Regression", "Parametric linear residual", "Ridge regression on meteorological variables and diurnal harmonics, 10 inputs", "Fit-fold clean background"],
        ["SWR", "Spline Weather Regression", "Semiparametric additive residual", "B-spline regression on meteorological variables and diurnal harmonics, 18 inputs", "Fit-fold clean background"],
        ["GRP", "Global Radon Projection", "Static spectral subspace", "Orthogonal L2 residual from static dry 8-channel radon basis vector, 8 inputs", "Fit-fold dry background"],
        ["LRP", "Local Radon Projection", "Adaptive spectral subspace", "Orthogonal L2 residual from 168 h causal 8-channel radon basis vector, 8 inputs", "Causal 168 h background"],
        ["SRP", "Spectral Radon Projection", "Spectral stripping + peak Z-score", "6 h smoothed local L2 residual plus maximum stripped channel Z-score, 8 inputs", "Fit-fold dry background"],
        ["PCS", "Principal Component Subspace", "Unsupervised linear subspace", "3-component PCA reconstruction error and Mahalanobis distance, 16 inputs", "Fit-fold clean background"],
        ["NMS", "Non-Negative Matrix Subspace", "Unsupervised conical subspace", "2-component NMF positive channel reconstruction residual, 8 inputs", "Fit-fold clean background"],
        ["UIF", "Unsupervised Isolation Forest", "Unsupervised tree ensemble", "150-tree Isolation Forest on weather-spectral or nuclear feature sets, 48 or 59 inputs", "Fit-fold clean background"],
        ["USVM", "Unsupervised One-Class Support Vector Machine", "Unsupervised kernel boundary", "Nystroem radial basis kernel one-class boundary with $\\nu = 0.02$, 59 inputs", "Fit-fold clean background"],
        ["SLR", "Supervised Logistic Regression", "Supervised linear model", "L2-regularized multinomial logistic classifier on weather-spectral features, 48 inputs", "Synthetic plumes + background"],
        ["SDT", "Supervised Shallow Decision Tree", "Supervised rule tree", "Depth-3 classification tree on weather-spectral features, 48 inputs", "Synthetic plumes + background"],
        ["OSA", "Operational Screening Approximation", "Heuristic screening rule", "Equal-weighted gross Z-score and dose Z-score minus high-energy share Z-score, 3 inputs", "Fit-fold dry background"],
        ["G-GBDT", "Gross Count Gradient Boosting", "Supervised tree ensemble", "150-tree LightGBM classifier on gross count and dose rate statistics, 12 inputs", "Synthetic plumes + background"],
        ["GW-GBDT", "Gross and Weather Gradient Boosting", "Supervised tree ensemble", "150-tree LightGBM classifier on gross radiation and weather variables, 29 inputs", "Synthetic plumes + background"],
        ["S-GBDT", "Spectral Gradient Boosting", "Supervised tree ensemble", "150-tree LightGBM classifier on gross counts, channel shares, and ratios, 30 inputs", "Synthetic plumes + background"],
        ["WS-GBDT", "Weather-Spectral Gradient Boosting", "Supervised tree ensemble", "150-tree LightGBM classifier on spectral and meteorological features, 48 inputs", "Synthetic plumes + background"],
        ["WS-MLP", "Weather-Spectral Neural Network", "Supervised neural network", "Two-layer 64-unit and 32-unit ReLU multilayer perceptron, 48 inputs", "Synthetic plumes + background"],
        ["NP-GBDT", "Nuclear-Physics Gradient Boosting", "Supervised physics-guided tree", "150-tree LightGBM adding stripping, Bateman kinetics, and dose residuals, 59 inputs", "Synthetic plumes + background"],
        ["NW-ABL", "Nuclear-Without-Weather Ablation", "Supervised ablation model", "150-tree LightGBM using spectral, stripping, and dose features without weather, 39 inputs", "Synthetic plumes + background"],
        ["WSS-ABL", "Weather-Spectral Plus Stripping Ablation", "Supervised ablation model", "150-tree LightGBM adding spectral stripping and dose residuals to WS-GBDT, 57 inputs", "Synthetic plumes + background"],
        ["WSB-ABL", "Weather-Spectral Plus Washout Kinetics Ablation", "Supervised ablation model", "150-tree LightGBM adding Bateman washout kinetics to WS-GBDT, 50 inputs", "Synthetic plumes + background"],
    ]

    # Table 5 (in Section 3.4): Synthetic Plume Injection Parameter Grid and Scenario Ensembles
    table4_headers = [
        "Parameter or Scenario Category",
        "Symbol",
        "Configured Value or Range",
        "Physical Role in Benchmark Protocol",
    ]
    table4_rows = [
        ["Total primary catalog size", "$N_{\\text{total}}$", "450 synthetic plumes across 5 stations", "169 fit-fold, 81 validation-fold, and 200 held-out test plumes"],
        ["Atmospheric passage duration", "$t_{\\text{passage}}$", "3 to 28 hours", "Active airborne plume transit across the sampling intake"],
        ["Total filter-retention duration", "$D$", "8 to 164 hours", "Combined airborne passage and particulate retention before tape advance"],
        ["Minimum inter-plume buffer", "$\\Delta t_{\\text{sep}}$", "48 hours", "Prevents trailing window overlap between consecutive synthetic injections"],
        ["Standard test peak intensity", "$A_{\\text{std}}$", "700 to 1,200 gross CPM", "20 plumes per station with total duration between 36 and 80 hours"],
        ["Stress-test peak intensity", "$A_{\\text{stress}}$", "250 to 600 gross CPM", "20 short or low-intensity plumes per station for sensitivity analysis"],
        ["Primary release scenarios", "$S_{1} \\dots S_{5}$", "Cs-137, I-131, Reactor mix, Mixed, Co-60", "Five balanced scenarios at 20.0% proportion each across dry and rain hours"],
        ["Unseen hold-out test scenarios", "$S_{6} \\dots S_{8}$", "Ru-103, Zr-95/Nb-95, Ba-140/La-140", "Three out-of-distribution radionuclide templates evaluated on test data"],
        ["Validation detector transport", "$T_{\\text{val}}$", "Analytic disk-to-cylinder integration", "6.8% to 8.8% FWHM resolution at 662 keV, 1.4 cm filter-to-crystal standoff"],
        ["Held-out test detector transport", "$T_{\\text{test}}$", "3D Monte Carlo multi-scatter transport", "Up to 4 Compton scatters, 7.5% to 10.0% FWHM, 1.8 cm standoff, 3.0% gain drift"],
    ]

    sections = [
        {
            "number": "1.",
            "title": "Introduction",
            "subsections": [
                {
                    "number": "1.1",
                    "title": "Background and Operational Context",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Continuous environmental radiation monitoring networks provide real-time surveillance of atmospheric "
                                "radioactivity to protect public health during nuclear reactor accidents, radiological dispersal events, "
                                f"and transboundary plume transport {c('Masson2011', 'Stohl2012', 'Breitkreutz2023')}. In the United States, the "
                                "United States Environmental Protection Agency (EPA) operates the RadNet national monitoring system, "
                                f"which encompasses 146 stationary air monitoring stations across continental, coastal, subarctic, and "
                                f"insular regions {c('USEPA2021')}. Each near-real-time air monitor draws ambient air through a particulate filter medium "
                                "positioned above a 5.08 cm diameter by 5.08 cm height thallium-activated sodium iodide (NaI(Tl)) "
                                "scintillation crystal and records integrated gamma-ray count rates in counts per minute (CPM) across "
                                "discrete energy windows alongside ambient dose equivalent rate in nanosieverts per hour."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "Under routine environmental conditions, the gamma-ray spectrum recorded by a near-surface scintillation "
                                "detector is dominated by terrestrial potassium-40, thorium-232 series nuclides, cosmic-ray secondaries, "
                                f"and airborne decay products of radon-222 {c('Knoll2010', 'Burnett2010')}. Radon-222 exhales continuously "
                                "from soil pore spaces into the atmospheric boundary layer with a radioactive half-life of 3.82 days and "
                                "decays into short-lived particulate progeny: polonium-218 with a half-life of 3.10 minutes, lead-214 "
                                "with a half-life of 26.8 minutes, and bismuth-214 with a half-life of 19.9 minutes "
                                f"{c('Cetnar2006', 'Melintescu2018', 'NNDC2023')}. These progeny attach to sub-micron ambient aerosols that accumulate "
                                "both on the monitor filter tape and on surrounding ground surfaces."
                            ),
                        },
                    ],
                },
                {
                    "number": "1.2",
                    "title": "Problem Statement",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "A central operational challenge in outdoor air-particulate gamma monitoring is that precipitation "
                                "alters the local radiation field through below-cloud wet scavenging, also termed rainout and washout "
                                f"{c('Minato1980', 'Sportisse2007', 'Mercier2009', 'Hsieh2026')}. Falling rain droplets capture aerosol-bound "
                                "lead-214 and bismuth-214 from the atmospheric column and deposit them onto the ground and air-intake "
                                "structure, generating rapid gross gamma count-rate surges that persist for several hours until the "
                                "deposited daughters decay through their 26.8-minute and 19.9-minute half-lives "
                                f"{c('Takeuchi1982', 'Melintescu2018')}. Because conventional alarm systems rely on univariate gross count "
                                "thresholds above a rolling or static dry baseline "
                                f"{c('Currie1968', 'Mercier2009')}, they face an unavoidable sensitivity-specificity dilemma during rainfall: "
                                "setting a sensitive threshold produces frequent false alarms during rain events, whereas raising the "
                                "threshold or masking rain hours renders the monitor blind to anthropogenic releases that coincide with "
                                "precipitation."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig0_problem_concept.png"),
                            "tex_width": "0.93\\textwidth",
                            "caption": (
                                "Conceptual overview of the radon washout confounding problem showing Panel a. for the physical pathways "
                                "contrasting dry-weather radon exhalation, precipitation washout surges, and anthropogenic release plumes, "
                                "and Panel b. for the spectral energy overlap across the eight RadNet NaI(Tl) channels R02 through R09."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As illustrated in Figure 1, the confounding problem is compounded by spectral overlap inside low-resolution "
                                "scintillation detectors. Lead-214 emits primary gamma photons at 295 keV and 352 keV in Channel R03, "
                                "which directly overlaps the 364 keV photopeak of iodine-131 and the 228 keV photopeak of tellurium-132. "
                                "Simultaneously, bismuth-214 emits photons at 609 keV in Channel R05 and at 1,120 keV and 1,238 keV in "
                                "Channel R07, overlapping cesium-137 at 662 keV and cobalt-60 at 1,173 keV and 1,332 keV "
                                f"{c('Detwiler2015', 'Bandstra2023')}. However, Panel b. of Figure 1 also highlights a physical asymmetry "
                                "that enables separation: natural bismuth-214 washout always populates the high-energy windows R07 and "
                                "R08 (1,001 to 1,800 keV) in a fixed equilibrium ratio with R03 and R05, whereas low-energy and "
                                "medium-energy fission products such as iodine-131 and cesium-137 produce zero counts above 1,000 keV."
                            ),
                        },
                    ],
                },
                {
                    "number": "1.3",
                    "title": "Aims, Objectives, and Positioning",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "This study is formulated as a methodological benchmark and physical analysis of the precipitation-induced "
                                "radon progeny washout confounder in multi-channel RadNet gamma-ray monitoring data, rather than a certified "
                                "operational release detector. False-alarm rates are evaluated strictly on real multi-year clean background "
                                "observations from the monitoring network. Because no confirmed fission or activation product release "
                                "occurred across the monitored United States stations during the 2017 to 2025 study period, plume "
                                "detection capability is evaluated by injecting physics-based synthetic radionuclide plumes into the real "
                                "background time series. The specific objectives of the project are organized as follows:"
                            ),
                        },
                        {
                            "type": "procedure",
                            "items": [
                                f"Assemble and audit a quality-controlled, hourly synchronized radiation and surface meteorology dataset spanning 2017 to 2025 across five primary benchmark stations and six extended climate-transfer stations, supplemented by a March to April 2011 historical dataset covering the Fukushima Daiichi trans-Pacific transport window {c('Smith2011', 'Thakur2012')}.",
                                "Formulate causal physical features that separate natural radon progeny washout from anthropogenic gamma emissions using non-negative spectral subspace projection, coupled Bateman wet-deposition differential equations, and ambient dose equivalent conversion factors.",
                                "Design a leak-free synthetic plume injection and detector-response simulation framework incorporating analytic training templates and three-dimensional Monte Carlo test templates.",
                                "Establish chronological validation protocols, spatial leave-one-station-out (LOSO) transfer tests, and clean-background alarm categorization procedures.",
                            ],
                        },
                    ],
                },
                {
                    "number": "1.4",
                    "title": "Scope and Boundaries",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "The scope of the study is bounded by the physical instrumentation and public telemetry structure of "
                                "the EPA RadNet air-particulate monitoring network. Specifically, the public telemetry stream provides "
                                "hourly integrated counts across eight energy regions of interest from 101 keV to 2,200 keV rather "
                                "than full 1,024-channel pulse-height spectra, and does not include automated filter-change timestamps "
                                "or continuous photomultiplier gain-calibration logs. All data preprocessing, baseline estimation, "
                                "spectral stripping, and threshold calibration procedures are restricted to causal trailing windows so "
                                "that no future observations leak into any hourly anomaly score."
                            ),
                        },
                    ],
                },
            ],
        },
        {
            "number": "2.",
            "title": "Theoretical Background and Literature Review",
            "subsections": [
                {
                    "number": "2.1",
                    "title": "Radon Progeny Dynamics and Precipitation Washout Physics",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Atmospheric radon-222 and its short-lived decay chain govern the temporal variability of natural "
                                f"gamma-ray background near the Earth surface {c('Burnett2010', 'Melintescu2018')}. During rainfall, "
                                "hydrometeors scavenge unattached and aerosol-attached polonium-218, lead-214, and bismuth-214 from "
                                "the cloud and sub-cloud column and deposit them onto the surface "
                                f"{c('Minato1980', 'Takeuchi1982', 'Sportisse2007')}. Because the parent noble gas radon-222 is sparingly soluble in "
                                "water, wet deposition selectively concentrates the short-lived particulate daughters without "
                                "depositing radon-222 itself. Once deposited, the surface activity evolves according to the coupled "
                                "Bateman radioactive decay differential equations governed by the 3.10-minute, 26.8-minute, and "
                                f"19.9-minute half-lives of the three daughters {c('Cetnar2006')}. Figure 2 illustrates this wet-scavenging "
                                "phenomenon on real RadNet telemetry during a convective storm at Birmingham, AL and across all 15,602 "
                                "rain hours in the five-station primary network."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig3_washout_problem.png"),
                            "tex_width": "0.91\\textwidth",
                            "caption": (
                                "Precipitation-induced radon progeny washout on real monitoring data showing Panel a. for a convective rainfall "
                                "episode at Birmingham, AL on April 29 to 30, 2023 with simultaneous surges in gross counts, Channel R03, "
                                "and Channel R05, and Panel b. for the empirical percentile distribution of relative gross count-rate increases "
                                "across 15,602 rain hours."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As shown in Panel a. of Figure 2, a precipitation rate of 15.7 mm/h at Birmingham, AL drives the gross "
                                "gamma count rate from a dry baseline of 3,900 CPM to 8,844 CPM (+105% above dry baseline), while "
                                "Channels R03 (lead-214) and R05 (bismuth-214) rise in locked proportion and decay over the subsequent "
                                "four hours. Panel b. of Figure 2 shows that across the five primary stations, 95th-percentile rain surges "
                                "reach +37.0% at Birmingham, +38.1% at Tampa, +70.0% at Washington, and +76.8% at Dallas, with 99th-percentile "
                                "surges reaching +97.9% pooled across all 15,602 rain hours. Empirical and analytical studies confirm "
                                "that surface gamma dose and count rates scale nonlinearly with rainfall intensity due to progressive "
                                f"depletion of below-cloud aerosols during sustained storms {c('Mercier2009', 'Hsieh2026', 'Paatero2000')}. "
                                "Consequently, meteorological regression models driven solely by surface rain-gauge observations explain "
                                "only part of the variance because point rain gauges cannot observe vertical convective updraft depth or "
                                f"upstream air-mass radon history {c('Frankemolle2025', 'Ayoub2024a')}."
                            ),
                        },
                    ],
                },
                {
                    "number": "2.2",
                    "title": "Scintillation Spectroscopy and Dry-Weather Background Confounders",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Sodium iodide scintillation detectors convert incident gamma-ray photon energy into visible light "
                                "pulses via photoelectric absorption, Compton scattering, and pair production inside the high-atomic-number "
                                f"iodine crystal lattice {c('Knoll2010', 'ICRP74', 'Eckerman1993')}. Because a 5.08 cm by 5.08 cm "
                                "NaI(Tl) crystal exhibits a moderate full-width at half-maximum (FWHM) energy resolution of 7.0% to 7.5% at "
                                "662 keV, higher-energy photons frequently undergo partial energy deposition via Compton scattering and "
                                "escape the crystal, populating lower-energy windows with a continuous Compton continuum "
                                f"{c('Meng2000', 'Fjeldsted2024', 'Buckton2025')}. Furthermore, outdoor NaI(Tl) photomultiplier assemblies "
                                "experience temperature-dependent light-yield variations and calibration gain drift that shift photopeak "
                                f"positions across bin boundaries unless stabilized against background reference peaks {c('Moszynski2006', 'Wen2024')}."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "Even in the absence of rainfall, routine RadNet telemetry exhibits two systematic dry-weather variations "
                                "that must be accounted for in baseline modeling: diurnal boundary-layer radon oscillations and "
                                "mechanical filter tape replacement drops. Under dry conditions, nocturnal radiative cooling forms a "
                                "stable temperature inversion that traps soil-exhaled radon-222 near the ground, producing a count-rate "
                                "maximum between 07:00 and 08:00 local time and a convective dilution minimum between 18:00 and 21:00 "
                                "local time. In addition, when operators advance the particulate filter tape every 4 to 5 days, accumulated "
                                "radon daughters and thoron progeny (lead-212 and thallium-208) are removed from the detector head, "
                                "creating an immediate negative step drop in count rate. Figure 3 quantifies both dry-weather processes "
                                "across the five primary benchmark stations."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig4_diurnal_and_filter_cycles.png"),
                            "tex_width": "0.91\\textwidth",
                            "caption": (
                                "Dry-weather background dynamics across the five primary stations showing Panel a. for the diurnal boundary-layer "
                                "radon oscillation amplitude, peak and trough local hours, and mean ambient dose equivalent rate, and Panel b. "
                                "for the mechanical particulate filter replacement count-rate step drops and replacement cycle intervals."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As shown in Figure 3, diurnal peak-to-trough swings range from 150.6 CPM (7.41% of dry mean) at "
                                "Washington, DC to 451.2 CPM (6.50% of dry mean) at San Diego, CA, with relative diurnal amplitudes "
                                "reaching 10.28% at Dallas, TX and 12.27% at Tampa, FL. Panel b. of Figure 3 shows that mechanical "
                                "filter tape advances generate abrupt negative count drops averaging $-342.6$ CPM at Washington, DC to "
                                "$-716.9$ CPM at San Diego, CA at mean intervals of 3.97 to 5.43 days."
                            ),
                        },
                    ],
                },
                {
                    "number": "2.3",
                    "title": "Anomaly Detection Approaches in Radiation Sensor Networks",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Published anomaly detection methods for environmental gamma-ray monitoring evolve across four "
                                "methodological paradigms. The first paradigm comprises univariate statistical decision limits derived "
                                f"from Poisson counting statistics by {c_inline('Currie1968')}, which define critical levels under stationary "
                                "background variance. While effective in laboratory counting, univariate thresholds fail in outdoor air "
                                "monitoring because precipitation washout and diurnal inversions violate stationarity."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "The second paradigm uses meteorological regression and spatio-temporal Bayesian filtering to predict "
                                "expected background radiation from rainfall, barometric pressure, temperature, and humidity. "
                                f"{c_inline('Mercier2009')} demonstrated that precipitation dose surges correlate with air-mass trajectories, "
                                f"while {c_inline('Frankemolle2025')} developed a Bayesian local-network predictor and {c_inline('Ayoub2024a')} "
                                "and "
                                f"{c_inline('Ayoub2024b')} introduced machine-learning weather surrogates and Fourier neural operators for "
                                "radioactive plume transport. Although weather regression reduces baseline drift during stratiform rain, "
                                "large residuals remain during convective storms and post-rain daughter decay periods when rain gauges "
                                "read zero."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "The third paradigm exploits multi-channel spectral subspace projection and spectral stripping. "
                                f"{c_inline('Detwiler2015')} formulated potassium-uranium-thorium (KUT) spectral nuisance rejection for "
                                f"aerial NaI(Tl) surveys, and {c_inline('Bilton2019')} applied non-negative matrix factorization (NMF) to "
                                "decompose background gamma spectra into low-rank natural components. At continental network scales, "
                                f"{c_inline('Sangiorgi2020')} documented the European Radiological Data Exchange Platform (EURDEP) "
                                "surveillance architecture. Because lead-214 and bismuth-214 maintain transient secular equilibrium "
                                "during rainfall, high-energy bismuth-214 counts in Channels R07 and R08 provide an internal spectral "
                                "anchor to strip radon progeny from lower-energy fission windows."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "The fourth paradigm applies supervised and unsupervised machine learning to spectral and time-series "
                                f"telemetry. {c_inline('Breitkreutz2023')} trained artificial intelligence models to detect and quantify "
                                f"anomalies in environmental gamma dose-rate time series, while {c_inline('Bandstra2023')} and "
                                f"{c_inline('Alamaniotis2024')} developed explainable machine-learning and mode-driven approaches for "
                                f"gamma-ray background estimation and source identification. More recently, {c_inline('Sun2024')} and "
                                f"{c_inline('Abdelhakim2025')} applied self-attention and ant-colony-optimized neural networks to rapid "
                                f"nuclide identification, {c_inline('Karafasoulis2026')} used autoencoders for spectral anomaly detection "
                                f"in cadmium zinc telluride (CZT) detectors, {c_inline('Lalor2026')} addressed synthetic-to-real spectral "
                                f"domain adaptation, and {c_inline('Lye2025')} reviewed physics-enhanced machine learning for nuclear "
                                "safety systems. For tabular multi-domain feature sets, gradient-boosted decision trees implemented in "
                                f"LightGBM by {c_inline('Ke2017')} provide fast non-linear classification across mixed spectral and "
                                "meteorological inputs."
                            ),
                        },
                    ],
                },
                {
                    "number": "2.4",
                    "title": "Synthesis of Literature Gaps and Project Alignment",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Table 1 synthesizes representative studies from the literature and compares their sensor configurations, "
                                "methodological paradigms, treatment of precipitation washout, and limitations relative to the present "
                                "MUH 401 project."
                            ),
                        },
                        {
                            "type": "table",
                            "caption": (
                                "Comparison of representative anomaly detection and background modeling studies in environmental gamma-ray "
                                "monitoring against the present study."
                            ),
                            "headers": table_lit_headers,
                            "rows": table_lit_rows,
                            "col_pcts": [0.19, 0.17, 0.21, 0.21, 0.22],
                            "tex_col_spec": "@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}>{\\raggedright\\arraybackslash}p{0.15\\textwidth}>{\\raggedright\\arraybackslash}p{0.19\\textwidth}>{\\raggedright\\arraybackslash}p{0.20\\textwidth}>{\\raggedright\\arraybackslash}p{0.21\\textwidth}@{}",
                        },
                        {
                            "type": "p",
                            "text": (
                                "As summarized in Table 1, three methodological gaps directly motivate the present study. First, most "
                                "spectral anomaly detectors are designed for high-resolution 1,024-channel spectra rather than the coarse "
                                "eight-channel hourly public telemetry archived by continental air-particulate networks. Second, prior "
                                "machine-learning studies frequently evaluate synthetic plumes generated with the exact same analytic "
                                "detector template used during training and use random cross-validation splits that permit temporal "
                                "autocorrelation leakage. Third, existing benchmarks rarely compare supervised ensembles against closed-form "
                                "physical spectral stripping baselines under identical chronological, spatial leave-one-station-out, and "
                                "hardware-drift conditions. Section 3 details the methodology designed to resolve these three gaps."
                            ),
                        },
                    ],
                },
            ],
        },
        {
            "number": "3.",
            "title": "Methodology",
            "subsections": [
                {
                    "number": "3.1",
                    "title": "System Description, Assumptions, and Boundaries",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "The computational methodology processes continuous hourly gamma-ray spectroscopy and surface weather "
                                "records through a nine-stage pipeline illustrated in Figure 4. Figure 4 presents the end-to-end "
                                "computational workflow from raw data ingestion and quality control through chronological partitioning, "
                                "causal feature construction, synthetic plume injection, model training, threshold calibration, and "
                                "out-of-sample evaluation."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig1_flowchart.png"),
                            "tex_width": "0.92\\textwidth",
                            "caption": (
                                "Computational methodology flowchart illustrating the nine sequential stages (a. to i.) grouped into data ingestion "
                                "and quality control, physical feature and plume modeling, model training and calibration, and out-of-sample "
                                "evaluation."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As shown in Figure 4, the workflow enforces a strict separation between clean-background false-alarm "
                                "accounting and synthetic-plume detection evaluation. Four methodological assumptions govern the system "
                                "boundaries:"
                            ),
                        },
                        {
                            "type": "procedure",
                            "items": [
                                "All historical background hours from 2017 to 2025 are treated as free of anthropogenic fission releases, so any alarm triggered on the unmodified background series constitutes a false alarm.",
                                "Synthetic radionuclide count vectors add linearly to the observed background count vector inside each energy window prior to feature recomputation.",
                                "All rolling statistics, spectral basis vectors, and meteorological regressions use strictly causal trailing windows so that future observations never enter the calculation at hour $t$.",
                                "All model parameters and operating thresholds are frozen on pre-2023 data prior to evaluating the 2023 to 2025 held-out test period.",
                            ],
                        },
                    ],
                },
                {
                    "number": "3.2",
                    "title": "Input Data and Monitoring Station Network",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Hourly gamma-ray telemetry from the EPA RadNet archive is paired with hourly surface meteorological "
                                "observations from co-located National Oceanic and Atmospheric Administration (NOAA) Integrated Surface "
                                "Database (ISD) airport weather stations. Table 2 lists the eleven monitoring stations, their NOAA call "
                                "signs, climate regimes, study cohorts, valid observation counts, rain hours, and mean dry gross count rates."
                            ),
                        },
                        {
                            "type": "table",
                            "caption": (
                                "Monitoring station registry, climate classifications, study cohort assignments, and descriptive sample "
                                "counts from 2017 to 2025."
                            ),
                            "headers": table1_headers,
                            "rows": table1_rows,
                            "col_pcts": [0.16, 0.08, 0.16, 0.14, 0.11, 0.11, 0.10, 0.14],
                            "tex_col_spec": "@{}>{\\raggedright\\arraybackslash}p{0.15\\textwidth}>{\\raggedright\\arraybackslash}p{0.07\\textwidth}>{\\raggedright\\arraybackslash}p{0.15\\textwidth}>{\\raggedright\\arraybackslash}p{0.13\\textwidth}>{\\raggedright\\arraybackslash}p{0.09\\textwidth}>{\\raggedright\\arraybackslash}p{0.09\\textwidth}>{\\raggedright\\arraybackslash}p{0.08\\textwidth}>{\\raggedright\\arraybackslash}p{0.10\\textwidth}@{}",
                        },
                        {
                            "type": "p",
                            "text": (
                                "Table 2 shows that the five primary benchmark stations span 394,440 total calendar grid hours from "
                                "January 1, 2017 00:00 Coordinated Universal Time (UTC) to December 31, 2025 23:00 UTC, corresponding to "
                                "78,888 hours per station. Of these, 334,567 station-hours contain complete eight-channel RadNet observations "
                                "and 324,550 station-hours contain synchronous radiation and meteorological records. Across all eleven "
                                "stations combined, the dataset encompasses 691,825 synchronous hourly observations. Figure 5 illustrates "
                                "the continental and insular geographic distribution of the eleven monitoring stations across the Primary "
                                "Benchmark and Extended Spatial-Transfer cohorts together with their synchronous observation coverage and "
                                "mean dry background count rates."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig2_station_network.png"),
                            "tex_width": "0.91\\textwidth",
                            "caption": (
                                "Monitoring station network overview showing Panel a. for the geographic coordinates and mean dry gross "
                                "count rates across the five Primary Benchmark stations and six Extended Spatial-Transfer stations, and "
                                "Panel b. for the synchronous observation hours, rain hours, and dry background count rates from 2017 to 2025."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As shown in Figure 5, mean dry gross count rates vary more than fourfold across the eleven stations, from "
                                "1,651.4 CPM at Anchorage, AK and 1,982.0 CPM at Honolulu, HI to 6,184.2 CPM at Phoenix, AZ and 6,940.7 CPM "
                                "at San Diego, CA, reflecting differences in local granitic soil uranium and thorium concentrations. "
                                "Table 3 details the eight active NaI(Tl) energy channels R02 through R09 alongside their configured "
                                "energy boundaries, window centroids, and primary natural and anthropogenic photon contributors. Channel R01 "
                                "spans 0 to 100 keV as an electronic noise discriminator and is excluded from analysis."
                            ),
                        },
                        {
                            "type": "table",
                            "caption": (
                                "NaI(Tl) scintillation detector energy channel specifications, window centroids, and dominant natural "
                                "and anthropogenic gamma-ray photon contributors."
                            ),
                            "headers": table2_headers,
                            "rows": table2_rows,
                            "col_pcts": [0.09, 0.14, 0.10, 0.33, 0.34],
                            "tex_col_spec": "@{}>{\\raggedright\\arraybackslash}p{0.08\\textwidth}>{\\raggedright\\arraybackslash}p{0.13\\textwidth}>{\\raggedright\\arraybackslash}p{0.09\\textwidth}>{\\raggedright\\arraybackslash}p{0.30\\textwidth}>{\\raggedright\\arraybackslash}p{0.31\\textwidth}@{}",
                        },
                    ],
                },
                {
                    "number": "3.3",
                    "title": "Mathematical Formulation of Causal Physical Features",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "To transform raw telemetry into physical anomaly indicators while maintaining strict temporal causality, "
                                "fifty-nine features are organized across four modular groups illustrated in Figure 6. Figure 6 presents "
                                "the causal feature extraction architecture alongside the empirical eight-channel natural radon washout "
                                "spectral basis vector $\\mathbf{s}_{\\text{Rn}}$ estimated across 5,494 rain hours."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig5_feature_architecture.png"),
                            "tex_width": "0.92\\textwidth",
                            "caption": (
                                "Causal feature engineering framework showing Panel a. for the four physical feature extraction modules "
                                "(a. to d.) feeding the 59-dimensional feature vector $x(t)$, and Panel b. for the empirical eight-channel "
                                "radon washout spectral basis vector $\\mathbf{s}_{\\text{Rn}}$ and dose coupling regression constants."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As illustrated in Figure 6, nine mathematical relationships govern the feature extraction modules. "
                                "The causal rolling gross count Z-score is defined in Equation 1:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "Z_W(t) = [ G(t) - μ_W(t) ] / [ σ_W(t) + ε_0 ]",
                            "latex_formula": "Z_{W}(t) = \\frac{G(t) - \\mu_{W}(t)}{\\sigma_{W}(t) + \\epsilon_{0}}",
                            "where": (
                                "where $G(t)$ is the gross gamma count rate at hour $t$ in CPM, $\\mu_{W}(t)$ and $\\sigma_{W}(t)$ are the "
                                "causal trailing mean and standard deviation computed over a window of length $W \\in \\{24, 168, 720\\}$ hours "
                                "requiring at least 24 valid observations, and $\\epsilon_{0} = 10^{-5}$ CPM prevents division by zero."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "To measure absolute excursions relative to stationary dry-weather conditions at each station, the static "
                                "dry baseline Z-score is defined in Equation 2:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "Z_dry(t) = [ G(t) - μ_dry ] / σ_dry",
                            "latex_formula": "Z_{\\text{dry}}(t) = \\frac{G(t) - \\mu_{\\text{dry}}}{\\sigma_{\\text{dry}}}",
                            "where": (
                                "where $\\mu_{\\text{dry}}$ and $\\sigma_{\\text{dry}}$ are the station-specific dry background gross count "
                                "rate mean and standard deviation in CPM estimated exclusively from dry hours during the pre-test fit period."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "Spectral composition is represented by normalizing each energy channel by the gross count rate and "
                                "computing pairwise photopeak ratios as given in Equation 3:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "S_k(t) = C_k(t) / G(t),    R_{k,m}(t) = C_k(t) / [ C_m(t) + ε_0 ]",
                            "latex_formula": "S_{k}(t) = \\frac{C_{k}(t)}{G(t)}, \\qquad R_{k,m}(t) = \\frac{C_{k}(t)}{C_{m}(t) + \\epsilon_{0}}",
                            "where": (
                                "where $C_{k}(t)$ is the count rate in energy channel $k \\in \\{2, \\dots, 9\\}$ in CPM, $G(t) = \\sum_{k=2}^{9} C_{k}(t)$ "
                                "is the gross count rate in CPM, $S_{k}(t)$ is the dimensionless fractional channel share, and $R_{k,m}(t)$ is "
                                "the dimensionless count ratio between channels $k$ and $m$."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "To separate natural wet-scavenged radon progeny from non-radon spectral anomalies without relying on "
                                "rain-gauge completeness, the eight-channel count excess vector above background is projected onto the "
                                "unit-sum natural radon washout basis vector according to Equation 4:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "α̂_Rn(t) = max(0, [ ΔC(t) · s_Rn ] / ||s_Rn||_2^2 ),    L_Rn(t) = || ΔC(t) - α̂_Rn(t) s_Rn ||_2 / [ G_base(t) + 1.0 ]",
                            "latex_formula": "\\begin{aligned} \\hat{\\alpha}_{\\text{Rn}}(t) &= \\max\\left(0, \\frac{\\Delta \\mathbf{C}(t) \\cdot \\mathbf{s}_{\\text{Rn}}}{\\|\\mathbf{s}_{\\text{Rn}}\\|_{2}^{2}}\\right), \\\\ L_{\\text{Rn}}(t) &= \\frac{\\|\\Delta \\mathbf{C}(t) - \\hat{\\alpha}_{\\text{Rn}}(t)\\mathbf{s}_{\\text{Rn}}\\|_{2}}{G_{\\text{base}}(t) + 1.0} \\end{aligned}",
                            "where": (
                                "where $\\Delta \\mathbf{C}(t)$ is the eight-channel non-negative count excess vector in CPM above either the "
                                "static dry baseline or the 168-hour causal rolling baseline $G_{\\text{base}}(t)$, $\\mathbf{s}_{\\text{Rn}}$ is "
                                "the eight-channel radon washout basis vector shown in Panel b. of Figure 6, $\\hat{\\alpha}_{\\text{Rn}}(t)$ is "
                                "the estimated radon washout amplitude in CPM, and $L_{\\text{Rn}}(t)$ is the dimensionless baseline-normalized "
                                "orthogonal Euclidean residual norm."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "In addition to full-vector orthogonal projection, high-energy bismuth-214 counts in Channels R07 and R08 "
                                "are used to strip expected natural radon progeny contributions from the primary fission photopeak "
                                "channels R03 and R05 via Equation 5:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "Z_strip,k(t) = [ ΔC_k(t) - (s_Rn,k / (s_Rn,7 + s_Rn,8)) (ΔC_7(t) + ΔC_8(t)) ] / [ σ_strip,k(t) + 1.0 ]",
                            "latex_formula": "Z_{\\text{strip}, k}(t) = \\frac{\\Delta C_{k}(t) - \\frac{s_{\\text{Rn}, k}}{s_{\\text{Rn}, 7} + s_{\\text{Rn}, 8}}\\left[\\Delta C_{7}(t) + \\Delta C_{8}(t)\\right]}{\\sigma_{\\text{strip}, k}(t) + 1.0}",
                            "where": (
                                "where $k \\in \\{3, 5\\}$ indexes the low-energy and medium-energy photopeak channels, $\\Delta C_{7}(t) + \\Delta C_{8}(t)$ "
                                "is the high-energy bismuth-214 reference excess in CPM, and $\\sigma_{\\text{strip}, k}(t)$ is the 168-hour causal "
                                "rolling standard deviation of the stripped channel residual in CPM."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "Combining Equations 4 and 5 yields the parameter-free Spectral Radon Projection (SRP) anomaly score "
                                "defined in Equation 6:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "U_SRP(t) = 0.5 · L̄_Rn,6h^loc(t) + 0.5 · max(0, Z̄_peak,6h^loc(t))",
                            "latex_formula": "U_{\\text{SRP}}(t) = \\frac{1}{2}\\bar{L}_{\\text{Rn}, 6\\text{h}}^{\\text{loc}}(t) + \\frac{1}{2}\\max\\left(0, \\bar{Z}_{\\text{peak}, 6\\text{h}}^{\\text{loc}}(t)\\right)",
                            "where": (
                                "where $\\bar{L}_{\\text{Rn}, 6\\text{h}}^{\\text{loc}}(t)$ is the 6-hour causal trailing mean of the local-baseline "
                                "orthogonal residual norm and $\\bar{Z}_{\\text{peak}, 6\\text{h}}^{\\text{loc}}(t)$ is the 6-hour causal trailing "
                                "mean of the maximum stripped Z-score across Channels R03 and R05."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "To capture the physical rise and post-rain decay kinetics of wet-deposited radon daughters, the "
                                "three-stage Bateman differential equation system is integrated causally from hourly precipitation "
                                "according to Equation 7:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "dN_1/dt = Φ_rain(t) - λ_1 N_1(t),    dN_2/dt = Φ_rain(t) + λ_1 N_1(t) - λ_2 N_2(t),    dN_3/dt = Φ_rain(t) + λ_2 N_2(t) - λ_3 N_3(t)",
                            "latex_formula": "\\begin{aligned} \\frac{dN_{1}}{dt} &= \\Phi_{\\text{rain}}(t) - \\lambda_{1}N_{1}(t), \\\\ \\frac{dN_{2}}{dt} &= \\Phi_{\\text{rain}}(t) + \\lambda_{1}N_{1}(t) - \\lambda_{2}N_{2}(t), \\\\ \\frac{dN_{3}}{dt} &= \\Phi_{\\text{rain}}(t) + \\lambda_{2}N_{2}(t) - \\lambda_{3}N_{3}(t) \\end{aligned}",
                            "where": (
                                "where $N_{1}(t)$, $N_{2}(t)$, and $N_{3}(t)$ are the deposited surface atom inventories of polonium-218, "
                                "lead-214, and bismuth-214 in arbitrary activity units, $\\lambda_{i} = \\ln(2)/T_{1/2,i}$ is the decay constant "
                                "in $\\text{h}^{-1}$, and $\\Phi_{\\text{rain}}(t) = P(t)^{0.65}$ is the nonlinear wet-scavenging source flux "
                                "driven by hourly precipitation $P(t)$ in mm/h integrated over a 6-hour causal memory."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "Finally, physical consistency between the eight-channel pulse-height spectrum and the reported ambient "
                                "dose equivalent rate is enforced using International Commission on Radiological Protection (ICRP) "
                                "Publication 74 conversion coefficients in Equation 8:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "D̂_spec(t) = α_geom · Σ_{k=2..9} [ h*(10, E_k) / ε_int(E_k) ] C_k(t),    Z_dose(t) = [ (D_obs(t) - D̂_spec(t)) - μ_r,168h(t) ] / [ σ_r,168h(t) + 0.1 ]",
                            "latex_formula": "\\begin{aligned} \\hat{D}_{\\text{spec}}(t) &= \\alpha_{\\text{geom}}\\sum_{k=2}^{9}\\frac{h^{*}(10, E_{k})}{\\epsilon_{\\text{int}}(E_{k})}C_{k}(t), \\\\ Z_{\\text{dose}}(t) &= \\frac{\\left[D_{\\text{obs}}(t) - \\hat{D}_{\\text{spec}}(t)\\right] - \\mu_{r, 168\\text{h}}(t)}{\\sigma_{r, 168\\text{h}}(t) + 0.1} \\end{aligned}",
                            "where": (
                                "where $E_{k}$ is the centroid energy of channel $k$ in keV, $h^{*}(10, E_{k})$ is the ICRP-74 ambient dose "
                                "conversion coefficient in $\\text{pSv}\\cdot\\text{cm}^{2}$, $\\epsilon_{\\text{int}}(E_{k})$ is the intrinsic "
                                "NaI(Tl) crystal interaction efficiency, $\\alpha_{\\text{geom}}$ is the station geometry factor calibrated on dry "
                                "background, $D_{\\text{obs}}(t)$ is the observed ambient dose rate in nSv/h, and $Z_{\\text{dose}}(t)$ is the "
                                "168-hour standardized dose-to-spectrum consistency Z-score."
                            ),
                        },
                    ],
                },
                {
                    "number": "3.4",
                    "title": "Baseline Detectors, Machine-Learning Models, and Synthetic Plume Protocol",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "Twenty-four anomaly detection methods spanning statistical Z-scores, meteorological regressions, "
                                "spectral subspace projections, unsupervised anomaly detectors, and supervised machine-learning "
                                "architectures are defined under a unified naming registry in Table 4. Every method is referenced "
                                "identically by its canonical name or abbreviation across all subsequent analyses."
                            ),
                        },
                        {
                            "type": "table",
                            "caption": (
                                "Canonical method naming registry, detector paradigms, input feature dimensionalities, and training "
                                "data requirements."
                            ),
                            "headers": table3_headers,
                            "rows": table3_rows,
                            "col_pcts": [0.10, 0.24, 0.18, 0.31, 0.17],
                            "tex_col_spec": "@{}>{\\raggedright\\arraybackslash}p{0.09\\textwidth}>{\\raggedright\\arraybackslash}p{0.23\\textwidth}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}>{\\raggedright\\arraybackslash}p{0.28\\textwidth}>{\\raggedright\\arraybackslash}p{0.15\\textwidth}@{}",
                        },
                        {
                            "type": "p",
                            "text": (
                                "Table 4 shows that the detector hierarchy progresses from 1-variable gross count thresholds such as "
                                "Rolling 7-Day Gross Z-Score (RGZ), Static Dry Gross Z-Score (SDZ), and Rain-Masked Dry Gross Z-Score "
                                "(RMZ) to meteorological regressions including Linear Weather Regression (LWR) and Spline Weather "
                                "Regression (SWR), eight-channel analytical radon stripping including Global Radon Projection (GRP), "
                                "Local Radon Projection (LRP), and SRP, unsupervised learners including Principal Component Subspace "
                                "(PCS), Non-Negative Matrix Subspace (NMS), Unsupervised Isolation Forest (UIF), and Unsupervised "
                                "One-Class Support Vector Machine (USVM), simple supervised models including Supervised Logistic "
                                "Regression (SLR), Supervised Shallow Decision Tree (SDT), and Operational Screening Approximation "
                                "(OSA), and gradient-boosted decision trees implemented in LightGBM "
                                f"{c('Ke2017')}. Each LightGBM classifier is configured with 150 trees, a learning rate of 0.05, a "
                                "maximum depth of 6, 31 leaves per tree, a minimum of 50 samples per leaf, 80% row and feature "
                                "subsampling, and balanced class weights across three training classes: normal background, precipitation "
                                "radon washout, and synthetic radionuclide plume."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "To train supervised models and evaluate detection sensitivity without real release events during "
                                "2017 to 2025, synthetic radionuclide plumes are generated by integrating aerosol filter accumulation "
                                "and radioactive decay on the filter tape according to Equation 9:"
                            ),
                        },
                        {
                            "type": "equation",
                            "docx_formula": "dA_i,filter(t)/dt = F_air · C_i,air(t) - λ_i A_i,filter(t) + Σ_{p ≠ i} b_{p→i} λ_p A_p,filter(t)",
                            "latex_formula": "\\frac{dA_{i,\\text{filter}}(t)}{dt} = F_{\\text{air}}C_{i,\\text{air}}(t) - \\lambda_{i}A_{i,\\text{filter}}(t) + \\sum_{p \\neq i} b_{p \\to i}\\lambda_{p}A_{p,\\text{filter}}(t)",
                            "where": (
                                "where $A_{i,\\text{filter}}(t)$ is the accumulated filter activity of nuclide $i$ in Bq, $F_{\\text{air}}$ is "
                                "the volumetric air sampling flow rate in $\\text{m}^{3}/\\text{h}$, $C_{i,\\text{air}}(t)$ is the airborne "
                                "activity concentration of nuclide $i$ in $\\text{Bq/m}^{3}$ during atmospheric plume passage, $\\lambda_{i}$ "
                                "is the decay constant of nuclide $i$ in $\\text{h}^{-1}$, and $b_{p \\to i}$ is the branching fraction from "
                                "parent nuclide $p$ to daughter nuclide $i$."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "Figure 7 illustrates the chronological data-partitioning timeline across the three station cohorts "
                                "together with the normalized eight-channel spectral share profiles of the natural radon progeny basis "
                                "versus synthetic radionuclide templates."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig6_study_design.png"),
                            "tex_width": "0.91\\textwidth",
                            "caption": (
                                "Study design and spectral template framework showing Panel a. for the chronological data partitioning "
                                "across the fit period, validation period, held-out test period, and March 2011 historical window, and "
                                "Panel b. for the normalized eight-channel spectral signatures of the natural radon progeny basis versus "
                                "synthetic radionuclide templates."
                            ),
                        },
                        {
                            "type": "p",
                            "text": (
                                "As shown in Figure 7, the 2017 to 2025 timeline is partitioned chronologically into a fit period from "
                                "2017 to 2020 comprising 35,064 grid hours per station, a validation period from 2021 to 2022 comprising "
                                "17,520 grid hours per station and 74,199 valid clean hours across the five primary stations, and a "
                                "held-out test period from 2023 to 2025 comprising 26,304 grid hours per station and 106,628 valid clean "
                                "hours, equivalent to 12.16 station-years. Table 5 summarizes the synthetic plume injection parameter "
                                "grid, scenario ensembles, and detector transport configurations used across the fit, validation, and "
                                "held-out test splits."
                            ),
                        },
                        {
                            "type": "table",
                            "caption": (
                                "Synthetic radionuclide plume injection parameters, release scenario ensembles, and detector transport "
                                "configurations."
                            ),
                            "headers": table4_headers,
                            "rows": table4_rows,
                            "col_pcts": [0.24, 0.11, 0.28, 0.37],
                            "tex_col_spec": "@{}>{\\raggedright\\arraybackslash}p{0.22\\textwidth}>{\\raggedright\\arraybackslash}p{0.10\\textwidth}>{\\raggedright\\arraybackslash}p{0.26\\textwidth}>{\\raggedright\\arraybackslash}p{0.34\\textwidth}@{}",
                        },
                        {
                            "type": "p",
                            "text": (
                                "As listed in Table 5, a key anti-overfitting design feature is the decoupling of training and testing "
                                "detector-response physics. Training and validation plumes use analytic disk-to-cylinder solid-angle "
                                "integration with Evaluated Nuclear Structure Data File (ENSDF) branching ratios and National Institute "
                                "of Standards and Technology (NIST) XCOM attenuation coefficients, whereas held-out test plumes use a "
                                "three-dimensional Monte Carlo photon-transport code simulating up to four sequential Compton scatters "
                                "inside the NaI(Tl) crystal with wider resolution spread and $\\pm 3.0\\%$ gain drift. Figure 8 "
                                "illustrates this detector-response decoupling alongside the three-axis out-of-sample evaluation protocol."
                            ),
                        },
                        {
                            "type": "figure",
                            "png_path": str(ROOT / "report_work/interim/figures/fig7_detector_and_validation.png"),
                            "tex_width": "0.92\\textwidth",
                            "caption": (
                                "Detector transport decoupling and validation architecture showing Panel a. for the separation between "
                                "analytic training templates and three-dimensional Monte Carlo test templates with Gamma-Poisson Fano noise, "
                                "and Panel b. for the three-axis evaluation protocol spanning temporal holdout, spatial leave-one-station-out "
                                "transfer, and the March 2011 real-event window."
                            ),
                        },
                    ],
                },
                {
                    "number": "3.5",
                    "title": "Calculation Procedure and Planned Sensitivity Studies",
                    "blocks": [
                        {
                            "type": "p",
                            "text": (
                                "The end-to-end computational analysis is executed according to the following nine-stage sequential "
                                "procedure:"
                            ),
                        },
                        {
                            "type": "procedure",
                            "items": [
                                "Ingest raw hourly EPA RadNet eight-channel count files and NOAA ISD surface weather archives across all eleven stations and align timestamps onto a uniform hourly UTC grid.",
                                "Apply quality-control filters to verify complete eight-channel reporting, identify dry-spell particulate filter replacement drops, and forward-fill meteorological observations across gaps of up to 6 hours.",
                                "Partition each station record chronologically into the 2017 to 2020 fit period, the 2021 to 2022 validation period, and the 2023 to 2025 held-out test period.",
                                "Estimate station-specific dry baseline parameters and empirical eight-channel radon washout basis vectors exclusively on fit-period dry and rain hours.",
                                "Generate 250 training and validation plumes using analytic detector templates and 200 held-out test plumes using three-dimensional Monte Carlo photon-transport templates, superimposing Gamma-Poisson counting noise onto clean background records.",
                                "Compute all 59 causal statistical, meteorological, spectral stripping, Bateman kinetic, and dose-consistency features across both unmodified clean background series and plume-injected series.",
                                "Fit all statistical, meteorological, subspace, unsupervised, and supervised gradient-boosted models on the 2017 to 2020 fit period across 20 random initialization seeds.",
                                f"Calibrate operating thresholds on the 2021 to 2022 validation period using target detection rates of 80%, 90%, and 95%, clean-background false-alarm budgets of 1, 5, 10, and 50 alarms per station-year, and two-fold cross-fitted probability scaling.",
                                "Evaluate frozen models on the 2023 to 2025 held-out test period, execute eleven-station leave-one-station-out spatial transfer and local calibration studies, evaluate the March 2011 Fukushima historical window, and audit 100 stratified clean-background alarm hours.",
                            ],
                        },
                        {
                            "type": "p",
                            "text": (
                                "To test the sensitivity of the methodology against physical and operational perturbations, six "
                                "diagnostic studies are planned for the final evaluation:"
                            ),
                        },
                        {
                            "type": "procedure",
                            "items": [
                                "An ablation study isolating spectral stripping features from Bateman wet-deposition kinetic features across the boosted decision tree hierarchy.",
                                "An out-of-distribution radionuclide hold-out study withholding iodine-131 or cobalt-60 during training and evaluating unseen ruthenium-103, zirconium-95/niobium-95, and barium-140/lanthanum-140 templates.",
                                "A two-way variance decomposition partitioning detection and false-alarm uncertainty across 10 independent synthetic plume catalogs and 3 solver seeds.",
                                "An eleven-station spatial transfer and local calibration window study evaluating 0, 3, 6, and 12 months of target-station background data.",
                                "A counterfactual diagnostic investigating hardware baseline and gain shifts at Tampa, FL during May 2023.",
                                "A first-principles physical detectability derivation evaluating signal-to-noise ratio (SNR) scaling for the March 2011 Fukushima Daiichi plume at United States West Coast monitors.",
                            ],
                        },
                    ],
                },
            ],
        },
        {
            "number": "4.",
            "title": "Conclusion",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        "This interim report has established the physical formulation, dataset architecture, and leak-free computational "
                        "methodology required to address precipitation-induced radon progeny washout in the EPA RadNet gamma-ray "
                        "monitoring network. By synchronizing 691,825 hourly eight-channel NaI(Tl) spectra and NOAA ISD meteorological "
                        "observations across eleven monitoring stations from 2017 to 2025, the study characterizes the three dominant "
                        "natural background confounders: wet-scavenged lead-214 and bismuth-214 surges during rainfall, dry-weather "
                        "diurnal boundary-layer radon oscillations, and abrupt negative step drops during mechanical filter tape advances."
                    ),
                },
                {
                    "type": "p",
                    "text": (
                        "To separate these natural background variations from anthropogenic fission and activation releases without "
                        "temporal or physical data leakage, a 59-feature causal extraction pipeline and a 24-method benchmark hierarchy "
                        "have been implemented. The methodology pairs closed-form high-energy bismuth-214 spectral stripping, coupled "
                        "Bateman wet-deposition differential equations, and ICRP-74 dose-rate consistency checks with gradient-boosted "
                        "decision trees, while decoupling analytic training templates from three-dimensional Monte Carlo test templates. "
                        "In the final project phase, this frozen pipeline will be executed across the 2023 to 2025 held-out test split, "
                        "the eleven-station spatial transfer cohort, and the March 2011 Fukushima Daiichi historical window to quantify "
                        "false-alarm suppression, plume detection sensitivity, threshold calibration transferability, and hardware-drift "
                        "remediation."
                    ),
                },
            ],
            "subsections": [],
        },
    ]

    import re as _re
    appearance_order: list[str] = []
    cite_re = _re.compile(r"\[\[CITE:([A-Za-z0-9_,\s]+)\]\]")

    def _scan_text(s: str) -> None:
        for m in cite_re.finditer(str(s)):
            for k in m.group(1).split(","):
                ks = k.strip()
                if ks and ks not in appearance_order:
                    appearance_order.append(ks)

    for sec in sections:
        for blk in sec.get("blocks", []):
            if blk["type"] == "p":
                _scan_text(blk["text"])
            elif blk["type"] == "procedure":
                for it in blk["items"]:
                    _scan_text(it)
            elif blk["type"] == "equation":
                _scan_text(blk["where"])
            elif blk["type"] == "table":
                for r in blk["rows"]:
                    for cell in r:
                        _scan_text(cell)
        for sub in sec.get("subsections", []):
            for blk in sub.get("blocks", []):
                if blk["type"] == "p":
                    _scan_text(blk["text"])
                elif blk["type"] == "procedure":
                    for it in blk["items"]:
                        _scan_text(it)
                elif blk["type"] == "equation":
                    _scan_text(blk["where"])
                elif blk["type"] == "table":
                    for r in blk["rows"]:
                        for cell in r:
                            _scan_text(cell)

    ordered_refs = [pool[k]["full_ref"] for k in appearance_order]

    return {
        "cover": {
            "logo_path": str(ROOT / "report_work/hacettepe_logo.png"),
            "report_type": "Interim Report",
            "title": "Spectral Anomaly Detection and Radon Washout Suppression in Multi-Channel Gamma-Ray Monitoring Networks",
            "course": "MUH 401 Graduation Project",
            "department": "Department of Environmental Engineering, Faculty of Engineering, Hacettepe University",
            "student": "Necdet Ömer BARUT",
            "student_id": "2230867059",
            "supervisor": "Prof. Dr. Şule Ergün",
            "semester": "2026–2027 Fall Semester",
            "date": "November 2026",
        },
        "abstract": abstract_text,
        "abbreviations": abbreviations,
        "sections": sections,
        "references": ordered_refs,
        "cited_keys": appearance_order,
    }


def main() -> None:
    spec = get_interim_spec()
    out_dir = ROOT / "report_work/interim"
    docx_p, pdf_p = build_docx_and_pdf(spec, out_dir)
    words_abs = len(spec["abstract"].split())
    print(f"Interim Report built successfully:\n  DOCX: {docx_p}\n  PDF:  {pdf_p}\n  Abstract word count: {words_abs} words\n  Cited references: {len(spec['references'])}")


if __name__ == "__main__":
    main()
