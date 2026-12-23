# Clean-Background Test Alarm Audit: Author Review Sheet

This review sheet contains a stratified random sample of 100 clean-background alarms raised during the 2023–2025 held-out test split across the five pilot stations.
Each alarm includes synchronous multi-channel scintillation spectrometry, surface meteorology, and step continuity context.

## Categorization Guidelines for the Author
Please inspect each alarm's diagnostic plot (`reports/figures/alarm_review/alarm_ALM-XXX.png`) and assign one of the following candidate categories in the `assigned_category` column, along with a confidence rating (1 = Low to 5 = High) and explanatory rationale:

1. `rain_coincident`: Active rainfall at or immediately preceding the alarm ($P_{\text{1h}} \ge 0.1\text{ mm/h}$), accompanied by characteristic radon progeny gamma surges ($^{214}\text{Pb}$ and $^{214}\text{Bi}$).
2. `post_rain_washout`: Dry at the alarm timestamp ($P_{\text{1h}} = 0\text{ mm}$), but occurring within 6 hours of rain cessation with residual elevated $^{214}\text{Bi}$ ($R_{05}$) and $^{214}\text{Pb}$ ($R_{03}$).
3. `filter_change_artifact`: Discontinuity coincident with particulate filter tape advancement or maintenance cycle (sharp baseline step $\ge 25\%$).
4. `instrument_step_drift`: Lasting change of the count rate or the channel shares, such as the Tampa gain shift of late 2022.
5. `other_natural`: Non-precipitation atmospheric phenomena, such as strong nocturnal temperature inversions trapping terrestrial radon, or barometric pressure front passages.
6. `unexplained`: Pure statistical counting fluctuation or Poisson noise without identifiable environmental or technical cause.

## Review Table

| Alarm ID | Station | Timestamp (UTC) | Gross CPM | Rain (mm/h) | Triggering Models | Diagnostic Plot | Assigned Category | Confidence (1-5) | Author Rationale |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| ALM-001 | Tampa, FL | 2024-07-22 10:00:00 | 2128 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-001 Plot](../reports/figures/alarm_review/alarm_ALM-001.png) | | | |
| ALM-002 | San Diego, CA | 2025-06-14 23:00:00 | 6798 | 0.0 | Tier 4 Nuclear | [ALM-002 Plot](../reports/figures/alarm_review/alarm_ALM-002.png) | | | |
| ALM-003 | Washington, DC | 2025-07-29 11:00:00 | 2467 | no data | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-003 Plot](../reports/figures/alarm_review/alarm_ALM-003.png) | | | |
| ALM-004 | San Diego, CA | 2025-08-08 22:00:00 | 6669 | 0.0 | Tier 4 Nuclear | [ALM-004 Plot](../reports/figures/alarm_review/alarm_ALM-004.png) | | | |
| ALM-005 | San Diego, CA | 2025-06-14 20:00:00 | 6823 | 0.0 | Tier 4 Nuclear; Tier 2 Spectral | [ALM-005 Plot](../reports/figures/alarm_review/alarm_ALM-005.png) | | | |
| ALM-006 | Tampa, FL | 2023-07-25 12:00:00 | 2210 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-006 Plot](../reports/figures/alarm_review/alarm_ALM-006.png) | | | |
| ALM-007 | San Diego, CA | 2025-07-09 23:00:00 | 6576 | 0.0 | Tier 4 Nuclear | [ALM-007 Plot](../reports/figures/alarm_review/alarm_ALM-007.png) | | | |
| ALM-008 | Tampa, FL | 2023-06-18 08:00:00 | 2052 | 2.3 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-008 Plot](../reports/figures/alarm_review/alarm_ALM-008.png) | | | |
| ALM-009 | Tampa, FL | 2023-04-04 09:00:00 | 2099 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-009 Plot](../reports/figures/alarm_review/alarm_ALM-009.png) | | | |
| ALM-010 | Tampa, FL | 2024-07-04 01:00:00 | 1855 | 2.5 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-010 Plot](../reports/figures/alarm_review/alarm_ALM-010.png) | | | |
| ALM-011 | San Diego, CA | 2025-07-05 01:00:00 | 6660 | 0.0 | Tier 4 Nuclear | [ALM-011 Plot](../reports/figures/alarm_review/alarm_ALM-011.png) | | | |
| ALM-012 | San Diego, CA | 2025-07-12 22:00:00 | 6734 | 0.0 | Tier 4 Nuclear | [ALM-012 Plot](../reports/figures/alarm_review/alarm_ALM-012.png) | | | |
| ALM-013 | Tampa, FL | 2024-07-20 11:00:00 | 2492 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-013 Plot](../reports/figures/alarm_review/alarm_ALM-013.png) | | | |
| ALM-014 | Tampa, FL | 2024-07-22 12:00:00 | 2126 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-014 Plot](../reports/figures/alarm_review/alarm_ALM-014.png) | | | |
| ALM-015 | Washington, DC | 2025-09-24 10:00:00 | 2538 | no data | Tier 4 Nuclear | [ALM-015 Plot](../reports/figures/alarm_review/alarm_ALM-015.png) | | | |
| ALM-016 | Tampa, FL | 2024-05-18 10:00:00 | 2616 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-016 Plot](../reports/figures/alarm_review/alarm_ALM-016.png) | | | |
| ALM-017 | Tampa, FL | 2023-12-11 05:00:00 | 1583 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-017 Plot](../reports/figures/alarm_review/alarm_ALM-017.png) | | | |
| ALM-018 | San Diego, CA | 2024-11-07 23:00:00 | 6866 | 0.0 | Tier 4 Nuclear | [ALM-018 Plot](../reports/figures/alarm_review/alarm_ALM-018.png) | | | |
| ALM-019 | San Diego, CA | 2025-08-03 00:00:00 | 6679 | 0.0 | Tier 4 Nuclear | [ALM-019 Plot](../reports/figures/alarm_review/alarm_ALM-019.png) | | | |
| ALM-020 | Tampa, FL | 2023-01-02 12:00:00 | 2861 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-020 Plot](../reports/figures/alarm_review/alarm_ALM-020.png) | | | |
| ALM-021 | San Diego, CA | 2025-07-08 21:00:00 | 6804 | 0.0 | Tier 4 Nuclear | [ALM-021 Plot](../reports/figures/alarm_review/alarm_ALM-021.png) | | | |
| ALM-022 | San Diego, CA | 2025-06-10 23:00:00 | 6760 | 0.0 | Tier 4 Nuclear | [ALM-022 Plot](../reports/figures/alarm_review/alarm_ALM-022.png) | | | |
| ALM-023 | San Diego, CA | 2025-06-28 21:00:00 | 6750 | 0.0 | Tier 4 Nuclear; Tier 2 Spectral | [ALM-023 Plot](../reports/figures/alarm_review/alarm_ALM-023.png) | | | |
| ALM-024 | San Diego, CA | 2025-07-04 19:00:00 | 6787 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-024 Plot](../reports/figures/alarm_review/alarm_ALM-024.png) | | | |
| ALM-025 | San Diego, CA | 2025-08-07 02:00:00 | 6629 | 0.0 | Tier 4 Nuclear | [ALM-025 Plot](../reports/figures/alarm_review/alarm_ALM-025.png) | | | |
| ALM-026 | Tampa, FL | 2025-03-26 22:00:00 | 1980 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-026 Plot](../reports/figures/alarm_review/alarm_ALM-026.png) | | | |
| ALM-027 | Tampa, FL | 2023-02-15 12:00:00 | 1943 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-027 Plot](../reports/figures/alarm_review/alarm_ALM-027.png) | | | |
| ALM-028 | San Diego, CA | 2025-07-08 19:00:00 | 7000 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-028 Plot](../reports/figures/alarm_review/alarm_ALM-028.png) | | | |
| ALM-029 | Tampa, FL | 2023-02-18 07:00:00 | 1499 | 0.0 | Tier 3 WeatherFusion | [ALM-029 Plot](../reports/figures/alarm_review/alarm_ALM-029.png) | | | |
| ALM-030 | Tampa, FL | 2024-02-19 03:00:00 | 1515 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-030 Plot](../reports/figures/alarm_review/alarm_ALM-030.png) | | | |
| ALM-031 | Tampa, FL | 2023-07-27 05:00:00 | 1642 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-031 Plot](../reports/figures/alarm_review/alarm_ALM-031.png) | | | |
| ALM-032 | Tampa, FL | 2023-03-15 12:00:00 | 1673 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-032 Plot](../reports/figures/alarm_review/alarm_ALM-032.png) | | | |
| ALM-033 | Tampa, FL | 2023-09-15 13:00:00 | 1920 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-033 Plot](../reports/figures/alarm_review/alarm_ALM-033.png) | | | |
| ALM-034 | Tampa, FL | 2023-05-21 08:00:00 | 1597 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-034 Plot](../reports/figures/alarm_review/alarm_ALM-034.png) | | | |
| ALM-035 | Tampa, FL | 2024-05-22 10:00:00 | 1561 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-035 Plot](../reports/figures/alarm_review/alarm_ALM-035.png) | | | |
| ALM-036 | Tampa, FL | 2024-05-05 15:00:00 | 1628 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-036 Plot](../reports/figures/alarm_review/alarm_ALM-036.png) | | | |
| ALM-037 | Tampa, FL | 2023-05-25 02:00:00 | 1711 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-037 Plot](../reports/figures/alarm_review/alarm_ALM-037.png) | | | |
| ALM-038 | Tampa, FL | 2024-07-08 05:00:00 | 1674 | 1.8 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-038 Plot](../reports/figures/alarm_review/alarm_ALM-038.png) | | | |
| ALM-039 | Tampa, FL | 2023-06-20 19:00:00 | 1245 | 0.7 | Tier 3 WeatherFusion | [ALM-039 Plot](../reports/figures/alarm_review/alarm_ALM-039.png) | | | |
| ALM-040 | Tampa, FL | 2024-07-18 04:00:00 | 1630 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-040 Plot](../reports/figures/alarm_review/alarm_ALM-040.png) | | | |
| ALM-041 | Tampa, FL | 2024-08-03 12:00:00 | 1753 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-041 Plot](../reports/figures/alarm_review/alarm_ALM-041.png) | | | |
| ALM-042 | Tampa, FL | 2023-08-21 10:00:00 | 1479 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-042 Plot](../reports/figures/alarm_review/alarm_ALM-042.png) | | | |
| ALM-043 | Tampa, FL | 2023-05-16 20:00:00 | 1479 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-043 Plot](../reports/figures/alarm_review/alarm_ALM-043.png) | | | |
| ALM-044 | Tampa, FL | 2024-03-07 06:00:00 | 1304 | no data | Tier 3 WeatherFusion | [ALM-044 Plot](../reports/figures/alarm_review/alarm_ALM-044.png) | | | |
| ALM-045 | Tampa, FL | 2023-12-09 10:00:00 | 1949 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-045 Plot](../reports/figures/alarm_review/alarm_ALM-045.png) | | | |
| ALM-046 | Tampa, FL | 2023-11-23 15:00:00 | 1809 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-046 Plot](../reports/figures/alarm_review/alarm_ALM-046.png) | | | |
| ALM-047 | Tampa, FL | 2024-04-24 08:00:00 | 1858 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-047 Plot](../reports/figures/alarm_review/alarm_ALM-047.png) | | | |
| ALM-048 | Tampa, FL | 2023-04-07 09:00:00 | 1751 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-048 Plot](../reports/figures/alarm_review/alarm_ALM-048.png) | | | |
| ALM-049 | Tampa, FL | 2023-08-26 20:00:00 | 1391 | 0.5 | Tier 3 WeatherFusion | [ALM-049 Plot](../reports/figures/alarm_review/alarm_ALM-049.png) | | | |
| ALM-050 | Tampa, FL | 2023-04-09 16:00:00 | 1497 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-050 Plot](../reports/figures/alarm_review/alarm_ALM-050.png) | | | |
| ALM-051 | San Diego, CA | 2024-12-20 16:00:00 | 8840 | no data | Global 3-sigma | [ALM-051 Plot](../reports/figures/alarm_review/alarm_ALM-051.png) | | | |
| ALM-052 | Washington, DC | 2025-01-03 22:00:00 | 3221 | 0.3 | Rolling 3-sigma; Rolling 4-sigma; G... | [ALM-052 Plot](../reports/figures/alarm_review/alarm_ALM-052.png) | | | |
| ALM-053 | Washington, DC | 2024-03-09 23:00:00 | 2290 | 3.3 | Rolling 3-sigma; Rolling 4-sigma | [ALM-053 Plot](../reports/figures/alarm_review/alarm_ALM-053.png) | | | |
| ALM-054 | Birmingham, AL | 2023-10-06 10:00:00 | 4862 | 0.0 | Global 3-sigma | [ALM-054 Plot](../reports/figures/alarm_review/alarm_ALM-054.png) | | | |
| ALM-055 | Birmingham, AL | 2023-06-08 13:00:00 | 4908 | 0.0 | Rolling 3-sigma; Global 3-sigma | [ALM-055 Plot](../reports/figures/alarm_review/alarm_ALM-055.png) | | | |
| ALM-056 | San Diego, CA | 2025-12-18 14:00:00 | 9162 | no data | Global 3-sigma | [ALM-056 Plot](../reports/figures/alarm_review/alarm_ALM-056.png) | | | |
| ALM-057 | San Diego, CA | 2024-12-22 18:00:00 | 8675 | no data | Global 3-sigma | [ALM-057 Plot](../reports/figures/alarm_review/alarm_ALM-057.png) | | | |
| ALM-058 | San Diego, CA | 2024-10-27 14:00:00 | 8667 | 0.0 | Global 3-sigma | [ALM-058 Plot](../reports/figures/alarm_review/alarm_ALM-058.png) | | | |
| ALM-059 | Tampa, FL | 2024-12-05 14:00:00 | 3119 | no data | Rolling 3-sigma; Rolling 4-sigma; G... | [ALM-059 Plot](../reports/figures/alarm_review/alarm_ALM-059.png) | | | |
| ALM-060 | Tampa, FL | 2023-12-25 16:00:00 | 1970 | 1.5 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-060 Plot](../reports/figures/alarm_review/alarm_ALM-060.png) | | | |
| ALM-061 | Birmingham, AL | 2023-08-26 14:00:00 | 5793 | 0.0 | Global 3-sigma | [ALM-061 Plot](../reports/figures/alarm_review/alarm_ALM-061.png) | | | |
| ALM-062 | Birmingham, AL | 2025-09-19 12:00:00 | 5116 | no data | Global 3-sigma | [ALM-062 Plot](../reports/figures/alarm_review/alarm_ALM-062.png) | | | |
| ALM-063 | Birmingham, AL | 2023-09-17 02:00:00 | 5467 | 0.0 | Global 3-sigma | [ALM-063 Plot](../reports/figures/alarm_review/alarm_ALM-063.png) | | | |
| ALM-064 | Tampa, FL | 2023-10-07 15:00:00 | 1691 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-064 Plot](../reports/figures/alarm_review/alarm_ALM-064.png) | | | |
| ALM-065 | Tampa, FL | 2023-03-15 16:00:00 | 1982 | 0.5 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-065 Plot](../reports/figures/alarm_review/alarm_ALM-065.png) | | | |
| ALM-066 | Birmingham, AL | 2024-10-21 13:00:00 | 3817 | 0.0 | Rolling 3-sigma | [ALM-066 Plot](../reports/figures/alarm_review/alarm_ALM-066.png) | | | |
| ALM-067 | Birmingham, AL | 2024-02-12 13:00:00 | 4899 | 0.7 | Global 3-sigma | [ALM-067 Plot](../reports/figures/alarm_review/alarm_ALM-067.png) | | | |
| ALM-068 | Tampa, FL | 2023-06-01 00:00:00 | 1983 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-068 Plot](../reports/figures/alarm_review/alarm_ALM-068.png) | | | |
| ALM-069 | Washington, DC | 2024-09-20 10:00:00 | 2418 | 0.0 | Rolling 3-sigma; Rolling 4-sigma | [ALM-069 Plot](../reports/figures/alarm_review/alarm_ALM-069.png) | | | |
| ALM-070 | Dallas, TX | 2024-12-09 18:00:00 | 3964 | 0.0 | Global 3-sigma | [ALM-070 Plot](../reports/figures/alarm_review/alarm_ALM-070.png) | | | |
| ALM-071 | Washington, DC | 2024-07-05 00:00:00 | 2894 | 0.0 | Rolling 3-sigma; Rolling 4-sigma; G... | [ALM-071 Plot](../reports/figures/alarm_review/alarm_ALM-071.png) | | | |
| ALM-072 | Washington, DC | 2024-10-20 14:00:00 | 2759 | 0.0 | Rolling 3-sigma; Global 3-sigma | [ALM-072 Plot](../reports/figures/alarm_review/alarm_ALM-072.png) | | | |
| ALM-073 | Washington, DC | 2023-12-03 06:00:00 | 2772 | 2.0 | Global 3-sigma | [ALM-073 Plot](../reports/figures/alarm_review/alarm_ALM-073.png) | | | |
| ALM-074 | San Diego, CA | 2024-11-10 17:00:00 | 8779 | 0.0 | Global 3-sigma | [ALM-074 Plot](../reports/figures/alarm_review/alarm_ALM-074.png) | | | |
| ALM-075 | Washington, DC | 2024-10-26 13:00:00 | 2748 | 0.0 | Global 3-sigma | [ALM-075 Plot](../reports/figures/alarm_review/alarm_ALM-075.png) | | | |
| ALM-076 | Birmingham, AL | 2025-10-29 04:00:00 | 4300 | no data | Rolling 3-sigma | [ALM-076 Plot](../reports/figures/alarm_review/alarm_ALM-076.png) | | | |
| ALM-077 | San Diego, CA | 2024-07-19 16:00:00 | 7023 | 0.0 | Rolling 3-sigma | [ALM-077 Plot](../reports/figures/alarm_review/alarm_ALM-077.png) | | | |
| ALM-078 | Birmingham, AL | 2023-11-26 03:00:00 | 4833 | 0.0 | Global 3-sigma | [ALM-078 Plot](../reports/figures/alarm_review/alarm_ALM-078.png) | | | |
| ALM-079 | San Diego, CA | 2024-12-06 18:00:00 | 9359 | no data | Global 3-sigma | [ALM-079 Plot](../reports/figures/alarm_review/alarm_ALM-079.png) | | | |
| ALM-080 | Birmingham, AL | 2025-05-03 01:00:00 | 4692 | 4.8 | Rolling 3-sigma; Rolling 4-sigma | [ALM-080 Plot](../reports/figures/alarm_review/alarm_ALM-080.png) | | | |
| ALM-081 | Tampa, FL | 2024-03-19 02:00:00 | 1523 | 0.0 | Tier 3 WeatherFusion | [ALM-081 Plot](../reports/figures/alarm_review/alarm_ALM-081.png) | | | |
| ALM-082 | San Diego, CA | 2024-08-14 10:00:00 | 8337 | 0.0 | Rolling 3-sigma | [ALM-082 Plot](../reports/figures/alarm_review/alarm_ALM-082.png) | | | |
| ALM-083 | Tampa, FL | 2023-11-23 05:00:00 | 1615 | 0.0 | Tier 2 Spectral | [ALM-083 Plot](../reports/figures/alarm_review/alarm_ALM-083.png) | | | |
| ALM-084 | Tampa, FL | 2024-01-24 09:00:00 | 1494 | 0.0 | Tier 2 Spectral | [ALM-084 Plot](../reports/figures/alarm_review/alarm_ALM-084.png) | | | |
| ALM-085 | Birmingham, AL | 2023-08-07 21:00:00 | 5199 | 11.4 | Rolling 3-sigma; Global 3-sigma | [ALM-085 Plot](../reports/figures/alarm_review/alarm_ALM-085.png) | | | |
| ALM-086 | Washington, DC | 2025-11-26 21:00:00 | 1913 | no data | Tier 2 Spectral | [ALM-086 Plot](../reports/figures/alarm_review/alarm_ALM-086.png) | | | |
| ALM-087 | Tampa, FL | 2023-11-11 14:00:00 | 2263 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-087 Plot](../reports/figures/alarm_review/alarm_ALM-087.png) | | | |
| ALM-088 | Dallas, TX | 2024-10-23 16:00:00 | 4102 | 0.0 | Rolling 3-sigma; Global 3-sigma | [ALM-088 Plot](../reports/figures/alarm_review/alarm_ALM-088.png) | | | |
| ALM-089 | Tampa, FL | 2023-03-08 20:00:00 | 1419 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-089 Plot](../reports/figures/alarm_review/alarm_ALM-089.png) | | | |
| ALM-090 | Tampa, FL | 2025-03-12 20:00:00 | 1934 | 0.0 | Tier 2 Spectral | [ALM-090 Plot](../reports/figures/alarm_review/alarm_ALM-090.png) | | | |
| ALM-091 | San Diego, CA | 2025-06-01 21:00:00 | 6602 | 0.0 | Tier 4 Nuclear | [ALM-091 Plot](../reports/figures/alarm_review/alarm_ALM-091.png) | | | |
| ALM-092 | San Diego, CA | 2023-04-22 13:00:00 | 7372 | 0.0 | Rolling 3-sigma | [ALM-092 Plot](../reports/figures/alarm_review/alarm_ALM-092.png) | | | |
| ALM-093 | Tampa, FL | 2023-03-10 05:00:00 | 1630 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-093 Plot](../reports/figures/alarm_review/alarm_ALM-093.png) | | | |
| ALM-094 | Tampa, FL | 2024-01-04 04:00:00 | 1629 | 2.7 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-094 Plot](../reports/figures/alarm_review/alarm_ALM-094.png) | | | |
| ALM-095 | Tampa, FL | 2024-11-03 05:00:00 | 1970 | 0.0 | Tier 2 Spectral | [ALM-095 Plot](../reports/figures/alarm_review/alarm_ALM-095.png) | | | |
| ALM-096 | Dallas, TX | 2023-10-21 12:00:00 | 4105 | 0.0 | Global 3-sigma | [ALM-096 Plot](../reports/figures/alarm_review/alarm_ALM-096.png) | | | |
| ALM-097 | Washington, DC | 2025-09-03 13:00:00 | 2568 | no data | Rolling 3-sigma | [ALM-097 Plot](../reports/figures/alarm_review/alarm_ALM-097.png) | | | |
| ALM-098 | San Diego, CA | 2025-08-02 22:00:00 | 6679 | 0.0 | Tier 4 Nuclear; Tier 3 WeatherFusio... | [ALM-098 Plot](../reports/figures/alarm_review/alarm_ALM-098.png) | | | |
| ALM-099 | Birmingham, AL | 2023-11-06 20:00:00 | 4593 | 0.0 | Tier 3 WeatherFusion | [ALM-099 Plot](../reports/figures/alarm_review/alarm_ALM-099.png) | | | |
| ALM-100 | Tampa, FL | 2024-05-28 14:00:00 | 1401 | 0.0 | Tier 3 WeatherFusion; Tier 2 Spectr... | [ALM-100 Plot](../reports/figures/alarm_review/alarm_ALM-100.png) | | | |
