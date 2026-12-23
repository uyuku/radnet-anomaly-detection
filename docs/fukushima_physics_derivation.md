# Expected signal of the Fukushima plume at a RadNet station

Written by `scripts/compute_fukushima_physics.py`. Do not edit by hand.

## 1. Passing cloud

The highest particulate I-131 concentration in the United States was 31 mBq/m³ (Thakur et al., 2012). With the coefficient of Federal Guidance Report 12
for submersion (1.82e-14 Sv m³ Bq⁻¹ s⁻¹) the dose rate is 2.03 pSv/h. At 0.0135 nSv/h per CPM
(washout regression, 2017–2020) this is 0.15 CPM and cannot be measured.

## 2. Activity on the filter

- Air flow 60 m³/h (range 51–68). This is an assumption; EPA does not publish the value.
- Retention of particles 0.95 (range 0.90–1.00), also an assumption. The concentration above is already the particulate part, so gaseous iodine is not included.
- Activity after 24 hours at the highest concentration: 42.4 Bq (decay during collection neglected, 4%).
- Counts per decay in R03: 0.170 (family A) and 0.057 (family B).
- Signal in R03: 288 CPM (range 116–515); in R02–R09: 362 CPM (range 162–624).

The November version assumed a photopeak efficiency of 2.5% and multiplied the particulate concentration again by a particulate fraction of 25%. The first value
contradicts the detector model of this project and the second counts the same loss twice.

## 3. Comparison with Honolulu, January 1 to March 10, 2011 (1529 dry hours)

| | R03 (CPM) | R02–R09 (CPM) |
|---|---:|---:|
| Mean | 690 | 2421 |
| Counting noise of one hour | 3.4 | 6.3 |
| Natural spread (standard deviation) | 33 | 110 |

A signal of three standard deviations in R03 after 24 hours needs about 10.6 mBq/m³. The concentration at Honolulu was not measured by the station itself, so
the absence or presence of an alarm does not test the detectors.

## 4. Tier 4 at Honolulu during the event

Threshold 0.9483 (5 false alarms per station-year on 2021–2022). Alarm hours between March 11 and April 30, 2011: 1.

| Hour (UTC) | Tier 4 score | Gross (CPM) | Rain (mm) | Hours since rain | Tier 1, 2, 3 or B4c also in alarm |
|---|---:|---:|---:|---:|---|
| 2011-03-21 08:00:00 | 0.9622 | 2452 | 0.0 | nan | no |
