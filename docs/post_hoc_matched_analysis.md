# Post-Hoc Matched Test Operating Analysis

> **Important Protocol Notice:** Thresholds chosen directly from out-of-sample test scores represent theoretical performance ceilings, not deployable operational operating points. In prospective field deployments, thresholds must be frozen on training/validation data prior to deployment without test data exposure.

## 1. Detection at Matched Test False-Alarm Budgets

| False-Alarm Budget | Detector | Threshold | Realized FA / yr (95% Block-CI) | Test Detection % (95% Cluster-CI) |
| :--- | :--- | :--- | :--- | :--- |
| 5.0 FA/yr | Tier 4: Physics-Motivated Nuclear GBDT | 0.9885 | 4.93 [2.78, 7.5] | 94.0% [91.0%, 97.0%] |
| 10.0 FA/yr | Tier 4: Physics-Motivated Nuclear GBDT | 0.9813 | 10.19 [6.18, 14.97] | 97.0% [94.5%, 99.0%] |
| 50.0 FA/yr | Tier 4: Physics-Motivated Nuclear GBDT | 0.8365 | 49.90 [34.6, 67.67] | 99.5% [98.5%, 100.0%] |
| 5.0 FA/yr | Tier 3: Weather Fusion GBDT | 0.9941 | 4.85 [2.56, 7.53] | 84.0% [80.0%, 88.0%] |
| 10.0 FA/yr | Tier 3: Weather Fusion GBDT | 0.9889 | 10.19 [5.63, 15.21] | 88.0% [84.5%, 91.5%] |
| 50.0 FA/yr | Tier 3: Weather Fusion GBDT | 0.9077 | 49.82 [30.97, 69.92] | 96.5% [94.0%, 98.5%] |
| 5.0 FA/yr | Tier 2: Spectral GBDT | 0.9896 | 4.93 [2.53, 7.75] | 89.5% [86.0%, 93.0%] |
| 10.0 FA/yr | Tier 2: Spectral GBDT | 0.9797 | 10.11 [5.95, 14.79] | 92.5% [89.5%, 95.5%] |
| 50.0 FA/yr | Tier 2: Spectral GBDT | 0.9370 | 49.98 [33.95, 67.54] | 96.5% [94.0%, 98.5%] |
| 5.0 FA/yr | Non-ML Radon Stripping (B4c) | 0.9507 | 5.01 [2.2, 8.7] | 92.0% [88.5%, 95.5%] |
| 10.0 FA/yr | Non-ML Radon Stripping (B4c) | 0.7615 | 10.03 [5.97, 15.12] | 94.5% [91.5%, 97.0%] |
| 50.0 FA/yr | Non-ML Radon Stripping (B4c) | 0.4378 | 50.15 [42.16, 59.03] | 99.0% [97.5%, 100.0%] |
| 5.0 FA/yr | Tier 1: Gross Only GBDT | 0.9220 | 5.18 [3.74, 6.73] | 48.5% [43.5%, 53.5%] |
| 10.0 FA/yr | Tier 1: Gross Only GBDT | 0.9011 | 10.19 [7.97, 12.68] | 56.0% [51.0%, 61.01%] |
| 50.0 FA/yr | Tier 1: Gross Only GBDT | 0.8024 | 49.82 [42.62, 57.73] | 74.0% [69.0%, 79.0%] |
| 5.0 FA/yr | Baseline: Global Dry 3-sigma (B1b) | 8.0410 | 4.85 [3.32, 6.54] | 9.5% [6.5%, 12.5%] |
| 10.0 FA/yr | Baseline: Global Dry 3-sigma (B1b) | 6.3133 | 10.03 [7.54, 12.69] | 17.0% [13.0%, 21.0%] |
| 50.0 FA/yr | Baseline: Global Dry 3-sigma (B1b) | 3.1788 | 49.90 [41.74, 58.57] | 53.0% [48.0%, 58.0%] |
| 5.0 FA/yr | Baseline: Rolling 7d 3-sigma (B1a) | 7.8138 | 4.93 [3.56, 6.45] | 1.5% [0.0%, 3.5%] |
| 10.0 FA/yr | Baseline: Rolling 7d 3-sigma (B1a) | 6.5054 | 10.19 [8.36, 12.14] | 6.5% [4.0%, 9.5%] |
| 50.0 FA/yr | Baseline: Rolling 7d 3-sigma (B1a) | 3.7695 | 50.15 [45.63, 54.85] | 30.0% [24.0%, 36.0%] |

## 2. Methodology & Statistical Rigor
- **Detection CIs:** Stratified cluster bootstrap over test plumes stratified by station and environment ($B = 2{,}000$).
- **False-Alarm Rate CIs:** Station-month block bootstrap on continuous clean test observations ($B = 2{,}000$), counting discrete episode starts before monthly aggregation.
- **Detection rule:** paired, as in the main tables: at least one plume hour alarms with the plume and does not alarm without it. Data: `data/processed/test_scores_hourly.csv.gz` and `data/processed/test_scores_per_plume.csv.gz`.
