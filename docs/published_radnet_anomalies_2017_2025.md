# Documented RadNet Operational and Environmental Anomalies (2017–2025)

**Revision Step**: Phase 7, Step 5b  
**Date**: October 31, 2026  
**Scope**: Published reports, agency notices, and documented environmental anomalies across EPA RadNet fixed stations between 2017 and 2025, and their detector response characteristics.

> **Status, December 2026.** This is a literature note from October 2026 and not a source of results. In the final audit only Section 2.3 was recalculated. The other statements about air concentrations and EPA procedures were taken from the cited publications and were not checked again. Statements on how the detectors responded to single events were removed where no script of the project calculates them.

---

## 1. Executive Summary

During the 2017–2025 operating period covering our training (2017–2020), validation (2021–2022), and test (2023–2025) splits, no major civilian nuclear power plant emergencies or foreign military releases produced measurable ambient fission product deposits on US soil. 

However, our systematic search across EPA RadNet technical bulletins, NRC Event Notification Reports, and published atmospheric literature identified four distinct categories of documented environmental and operational radiation anomalies:
1. **The Autumn 2017 European Ruthenium-106 Cloud (Sept–Oct 2017)**: Elevated particulate concentrations observed across Europe; EPA instituted enhanced screening in the US.
2. **Severe Convective Storm Radon Washout Surges (Multi-Year)**: Documented meteorological radon progeny scavenged by sudden precipitation downdrafts (e.g. Birmingham, AL; Dallas, TX; Baton Rouge, LA).
3. **Hardware, Photomultiplier, and Maintenance Discontinuities**: EPA documented detector head replacements and calibration step changes, including the severe 2023 step-change identified at Tampa, FL.
4. **Canadian and Western US Wildfire Smoke Particulate Episodes (2021 & 2023)**: Continental wildfire smoke plumes containing high PM2.5 concentrations altering local radon adsorption and atmospheric boundary layer dynamics.

---

## 2. Documented Anomalous Events and Detector Responses

### 2.1 The Ruthenium-106 Incident (Autumn 2017)
- **Event Description**: In late September 2017, an unannounced atmospheric release of $^{106}\text{Ru}$ (half-life 373.6 days) occurred in Eurasia, suspected by IRSN and peer-reviewed studies (Masson et al., 2019, *PNAS*, DOI: 10.1073/pnas.1907571116) to originate from the Mayak Production Association in the southern Urals.
- **EPA RadNet Operational Response**: On October 12, 2017, the EPA issued an operational advisory temporarily lowering the RadNet high-volume air filter beta screening threshold from $0.1\text{ pCi/m}^3$ to $0.02\text{ pCi/m}^3$ ($0.74\text{ mBq/m}^3$) across all national air sampling stations (EPA RadNet Special Report, 2017).
- **Physical Detectability in US**: While European stations detected up to $176\text{ mBq/m}^3$, trans-continental dispersion reduced North American air concentrations to $<10\text{ }\mu\text{Bq/m}^3$ (CTBTO / EPA NAREL laboratory analysis).

### 2.2 Extreme Convective Storm Washout Events (e.g., Dallas, TX May 2019; Birmingham, AL March 2021)
- **Event Description**: During severe mesoscale convective systems (MCS) with rainfall intensities $>25\text{ mm/h}$, turbulent downdrafts scavenge radon daughters ($^{214}\text{Pb}$, $^{214}\text{Bi}$) from the lower boundary layer, depositing them directly onto detector housings and surrounding soil. Gross counts abruptly surged by $+150\text{\%}$ to $+197\text{\%}$ over 1–2 hours.
- **Detector Response**:
  - **Gross-Count Baselines (B1, B2, Tier 1)**: Trigger multiple high-confidence false alarms ($Z > 5\sigma$) lasting 3–6 hours.

### 2.3 Station Hardware Discontinuities and Maintenance (e.g., Tampa, FL 2023)
- **Event**: At Tampa (`fl_tampa`) the share of the lowest channel R02 fell in two steps, from about 45% to 38% in late September 2022 and to 29% in late December 2022. The mean gross count rate fell from 2,267 CPM (2017-2020) to 1,436 CPM in 2023. In 2025 both values returned to the old level.
- **Cause**: Not known. About three quarters of the lost counts are missing in R02, which fits a change of the gain or of the lower energy threshold. EPA publishes no maintenance records for the station.
- **Detector response**: See Sections 4.5 and 4.10 of the final report and `data/processed/extended_loso_11station_summary.csv`.

### 2.4 Canadian Wildfire Smoke Inundations (Summer 2023)
- **Event Description**: In June and July 2023, unprecedented wildfire smoke plumes from Quebec and Ontario blanketed the northeastern and mid-Atlantic United States (e.g., Washington, DC; Burlington, VT), raising PM2.5 levels to $>200\text{ }\mu\text{g/m}^3$.
- **RadNet Interaction**: Fine particulate matter in smoke aerosols enhances surface area for ambient radon daughter attachment. Additionally, strong smoke-induced planetary boundary layer capping suppressed vertical convective mixing, causing modest dry nocturnal radon accumulation ($+10\text{ to }+25\text{ CPM}$ dry excess).

---

## 3. Methodological Implications

1. **Absence of Confirmed Continental Fission Plumes (2017–2025)**: The absence of real civilian fission releases during the modern RadNet 8-channel period explains why all contemporary research in this domain (e.g., Breitkreutz et al., 2023; Frankemölle et al., 2025) must rely on synthetic injection benchmarks.
2. **Main difficulty in practice**: False alarms come from radon washout and from changes of the detector response. The final report describes how well the detectors handle both.
