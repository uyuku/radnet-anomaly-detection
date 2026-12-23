# Detector Response & NNDC NuDat 3.0 Verification Note

## 1. Executive Summary
- **Nuclides Verified:** 13 radionuclides (56 gamma-ray lines) cross-checked against NNDC NuDat 3.0 / ENSDF.
- **Half-lives:** the 14 decay constants in `src/nuclear_physics.py` differ from the NuDat 3.0 values by at most 0.30%.
- **Channel Assignment Check (`Cs-134` 795.864 keV):** Assigned to **R05** (`600-800 keV`), correcting an earlier prose comment that listed R06 (`800-1000 keV`). Note that the minor 801.953 keV line (8.69% intensity) falls in `R06`.
- **662 keV Hand-Calculation vs. Code:** Hand-calculated total geometric $\times$ attenuation efficiency is **16.96%** vs. **16.96%** (Family A analytic) and **9.16%** (Family B 3D Monte Carlo). The R05 photopeak fraction is **53.5%** (Family A) and **34.4%** (Family B); Knoll (2010) gives about 49% for a $2''\times 2''$ $\mathrm{NaI(Tl)}$ crystal at 662 keV. The hand calculation shares its solid-angle formula and mean chord with Family A, so it checks the arithmetic of Family A, not its physics. Family B traces individual photons and loses more of them at the crystal edge.

## 2. Analytical Hand-Calculation at 661.657 keV ($^{137}\mathrm{Cs}$)
| Quantity | Hand Calculation | Family A (`A_analytic`) | Family B (`B_monte_carlo`) |
| :--- | :---: | :---: | :---: |
| Disk-to-crystal solid angle $\Omega / 4\pi$ ($d=1.50\text{ cm}, R_s=2.0\text{ cm}, R_c=2.54\text{ cm}$) | 0.2597 | 0.2597 | 0.2597 (cone MC) |
| Al entrance window transmission ($0.80\text{ mm}$) | 0.9840 | 0.9840 | 0.9840 (oblique MC) |
| Intrinsic $\mathrm{NaI(Tl)}$ interaction probability ($\mu_{\mathrm{tot}}=0.2617\text{ cm}^{-1}$) | 0.6638 | 0.6638 | 3D ray-traced |
| **Total detection efficiency $\varepsilon_{\mathrm{tot}}(662\text{ keV})$** | **0.1696** | **0.1696** | **0.0916** |
| **R05 Photopeak window share (600–800 keV)** | **~0.4900 (Knoll 2010)** | **0.5349** | **0.3441** |
| **Compton continuum share (R01–R04, $<600\text{ keV}$)** | **~0.5100** | **0.4651** | **0.6559** |
| **Absolute FEP efficiency $\varepsilon_{\mathrm{FEP}}(662\text{ keV})$** | **0.0831** | **0.0907** | **0.0315** |

## 3. Radionuclide Spectral Share & Compton Fraction Summary (R02–R09)
| Nuclide | Half-Life (NNDC) | Dominant Window (A / B) | Photopeak Share (A / B) | Compton Share Below Peak (A / B) | L1 Diff (A vs B) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cs-137` | 30.08 y | `cpm_r05` / `cpm_r05` | 0.575 / 0.392 | 0.425 / 0.608 | 0.407 | **PASS** |
| `Cs-134` | 2.0652 y | `cpm_r05` / `cpm_r03` | 0.312 / 0.214 | 0.588 / 0.716 | 0.383 | **PASS** |
| `I-131` | 8.0252 d | `cpm_r03` / `cpm_r03` | 0.825 / 0.716 | 0.114 / 0.237 | 0.245 | **PASS** |
| `Co-60` | 5.2714 y | `cpm_r07` / `cpm_r07` | 0.498 / 0.314 | 0.500 / 0.684 | 0.369 | **PASS** |
| `Te-132` | 3.204 d (76.90 h) | `cpm_r03` / `cpm_r03` | 0.926 / 0.867 | 0.074 / 0.133 | 0.118 | **PASS** |
| `I-132` | 2.295 h | `cpm_r05` / `cpm_r05` | 0.520 / 0.352 | 0.465 / 0.637 | 0.370 | **PASS** |
| `Ru-103` | 39.247 d | `cpm_r04` / `cpm_r04` | 0.705 / 0.525 | 0.272 / 0.458 | 0.372 | **PASS** |
| `Zr-95` | 64.032 d | `cpm_r05` / `cpm_r05` | 0.558 / 0.368 | 0.434 / 0.626 | 0.383 | **PASS** |
| `Nb-95` | 34.991 d | `cpm_r05` / `cpm_r05` | 0.532 / 0.345 | 0.433 / 0.631 | 0.396 | **PASS** |
| `Ba-140` | 12.7527 d | `cpm_r04` / `cpm_r02` | 0.688 / 0.552 | 0.312 / 0.448 | 0.297 | **PASS** |
| `La-140` | 1.6781 d (40.27 h) | `cpm_r04` / `cpm_r03` | 0.511 / 0.388 | 0.342 / 0.459 | 0.257 | **PASS** |
| `Pb-214` | 26.8 min | `cpm_r03` / `cpm_r03` | 0.896 / 0.790 | 0.095 / 0.203 | 0.216 | **PASS** |
| `Bi-214` | 19.9 min | `cpm_r05` / `cpm_r03` | 0.488 / 0.365 | 0.433 / 0.565 | 0.331 | **PASS** |
