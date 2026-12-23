"""Sections 1 to 3 of the final report: introduction, literature review and methodology."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from report_values import ROOT, ReportValues, document, row, table

FIGURES = ROOT / "report_work/final/figures"

PB214, BI214, RN222 = r"$^{214}\text{Pb}$", r"$^{214}\text{Bi}$", r"$^{222}\text{Rn}$"
I131, CS134, CS137, CO60 = r"$^{131}\text{I}$", r"$^{134}\text{Cs}$", r"$^{137}\text{Cs}$", r"$^{60}\text{Co}$"
TE132, I132, RU103 = r"$^{132}\text{Te}$", r"$^{132}\text{I}$", r"$^{103}\text{Ru}$"
ZR95, NB95, BA140, LA140 = r"$^{95}\text{Zr}$", r"$^{95}\text{Nb}$", r"$^{140}\text{Ba}$", r"$^{140}\text{La}$"
K40, XE133 = r"$^{40}\text{K}$", r"$^{133}\text{Xe}$"
PRIMARY = ("al_birmingham", "dc_washington", "ca_san_diego", "tx_dallas", "fl_tampa")

Block = dict[str, Any]
Cite = Callable[..., str]


def p(text: str) -> Block:
    """One paragraph."""
    return {"type": "p", "text": text}


def figure(name: str, caption: str, width: str = "0.92") -> Block:
    """One figure from report_work/final/figures."""
    return {"type": "figure", "png_path": str(FIGURES / f"{name}.png"), "tex_width": rf"{width}\textwidth", "caption": caption}


def table_block(caption: str, headers: list[str], rows: list[list[str]], widths: list[float], center: int = 99) -> Block:
    """One table. `widths` are column shares; columns from index `center` on are centred."""
    total = sum(widths)
    usable = 1.0 - 0.0225 * (len(widths) - 1)
    columns = [
        r">{\centering\arraybackslash}" if i >= center else r">{\raggedright\arraybackslash}" for i in range(len(widths))
    ]
    spec = "".join(rf"{align}p{{{w / total * usable:.3f}\textwidth}}" for align, w in zip(columns, widths))
    return {
        "type": "table",
        "caption": caption,
        "headers": headers,
        "rows": rows,
        "col_pcts": [w / total for w in widths],
        "center_from": center,
        "tex_col_spec": "@{}" + spec + "@{}",
    }


def equation(latex: str, where: str) -> Block:
    """One numbered equation followed by its symbol definitions."""
    return {"type": "equation", "latex_formula": latex, "where": where}


def section_1(V: ReportValues, c: Cite, c_inline: Cite) -> Block:
    """Introduction."""
    surge = "rain_washout_surge_distribution.csv"
    pooled = row(surge, Group="All Stations Pooled", Category="All Rain")
    delta = row(surge, Group="All Stations Pooled (Delta CPM)", Category="All Rain")
    san_diego = row(surge, Group="San Diego, CA", Category="All Rain")
    hours = "station_hours_summary.csv"
    primary = table(hours).query("period == '2017_2025' and station_id in @PRIMARY")
    all_stations = table(hours).query("period == '2017_2025'")
    rolling = row("rigorous_baseline_continuous_roc.csv", baseline_type="rolling_7d_local_z", k_multiplier=3.0)
    rolling5 = row("rigorous_baseline_continuous_roc.csv", baseline_type="rolling_7d_local_z", k_multiplier=5.0)
    roc = "rigorous_baseline_continuous_roc.csv"

    V.section = "1.1"
    background = [
        p(
            f"Rain is the main natural cause of short-term changes in outdoor gamma count rates. It washes the decay "
            f"products of radon-222 out of the air, above all lead-214 ({PB214}) and bismuth-214 ({BI214}), and deposits "
            f"them on the ground and on the filters of air monitors "
            f"{c('Minato1980', 'Takeuchi1982', 'Sportisse2007', 'Mercier2009', 'Burnett2010', 'Livesay2014')}. "
            f"We measured this effect in {V('rain hours at five primary stations', pooled['Rain_Hours'], ',d', surge, '15,602')} "
            f"rain hours at five stations of the US RadNet network between 2017 and 2025. The median change of the gross count "
            f"rate against dry weather is {V('median rain surge (%)', pooled['p50_Median'], '+.1f', surge, '+6.90')}%, but the tail is "
            f"long: the 90th percentile is {V('90th percentile rain surge (%)', pooled['p90'], '+.1f', surge, '+41.40')}%, the 99th "
            f"percentile {V('99th percentile rain surge (%)', pooled['p99'], '+.1f', surge, '+97.88')}% "
            f"({V('99th percentile rain surge (CPM)', delta['p99'], '+,.0f', surge, '+2,544.10')} counts per minute, CPM), and the "
            f"largest storm reached {V('largest rain surge (%)', pooled['Max'], '+.1f', surge, '+196.72')}%. The effect is not "
            f"universal. In San Diego, where rain arrives with marine air that carries little radon, the median change is "
            f"{V('median rain surge in San Diego (%)', san_diego['p50_Median'], '+.1f', surge, '-8.65')}%."
        ),
        p(
            f"Automated stations usually raise an alarm when the count rate exceeds its recent mean by three or five standard "
            f"deviations {c('Currie1968', 'Mercier2009')}. Such a rule cannot tell radon progeny from fission products. On our "
            f"2023–2025 test data, a rolling 7-day $3\\sigma$ rule gives "
            f"{V('false alarms, rolling 7-day 3 sigma (per station-year)', rolling['false_alarms_per_year'], '.1f', roc, '82.62')} false "
            f"alarms per station-year (FA/yr) and detects only "
            f"{V('detection, rolling 7-day 3 sigma (%)', rolling['detection_rate_pct'], '.1f', roc, '52.50')}% of simulated releases. "
            f"A $5\\sigma$ rule lowers the false alarms to "
            f"{V('false alarms, rolling 7-day 5 sigma (per station-year)', rolling5['false_alarms_per_year'], '.1f', roc, '23.51')} FA/yr, but "
            f"its detection falls to {V('detection, rolling 7-day 5 sigma (%)', rolling5['detection_rate_pct'], '.1f', roc, '6.00')}%. "
            f"Operators who see an alarm every few days stop trusting the system. This project therefore asks: how can radon "
            f"signals caused by rain be told apart from releases of fission products, using the gamma spectrum, decay kinetics "
            f"and weather data together?"
        ),
    ]

    V.section = "1.2"
    purpose = [
        p(
            "The project builds and tests a detection method that suppresses rain-induced false alarms while keeping its "
            "sensitivity to releases. False alarms are counted on real measurements. Detection has to be measured on simulated "
            "plumes added to real measurements, because no confirmed release reached these monitors between 2017 and 2025. The "
            "nuclear and environmental engineering teams set the following objectives:"
        ),
        {
            "type": "procedure",
            "items": [
                f"Nuclear 1: verify gamma energies, emission intensities and half-lives of the radon progeny and of the fission "
                f"and activation products used in the model against NNDC NuDat 3.0.",
                "Nuclear 2: model wet deposition and decay with the Bateman equations, fit the decay rate after rain "
                "($\\lambda_{\\text{obs}}$) and the scavenging exponent ($\\beta$) to real storms, and compute the response of a "
                "$2'' \\times 2''$ NaI(Tl) detector in two independent ways.",
                "Nuclear 3: define release scenarios S1–S4 and calibrate physical discrimination rules (post-rain decay, window "
                "ratio, cumulative sum) on validation data only.",
                "Environmental 1: collect, check and synchronise EPA RadNet spectra with NOAA weather observations for eleven "
                "stations, plus the March 2011 records of the Fukushima period.",
                "Environmental 2: describe rain surges, the daily radon cycle, filter changes and detector drift.",
                "Environmental 3: compute 59 causal features in four cumulative tiers.",
                "Environmental 4: compare weather regression, spectral stripping and gradient-boosted trees over 20 random seeds, "
                "test transfer to unseen stations and climates, calibrate the scores and review 100 false alarms.",
            ],
        },
    ]

    V.section = "1.3"
    scope = [
        p(
            f"The main data set covers 1 January 2017 to 31 December 2025 at five primary stations: Birmingham (AL), Washington (DC), "
            f"San Diego (CA), Dallas (TX) and Tampa (FL). It spans "
            f"{V('calendar hours at five primary stations', primary['grid_hours'].sum(), ',d', hours, '394,440')} calendar hours, of which "
            f"{V('valid RadNet hours at five primary stations', primary['valid_hours'].sum(), ',d', hours, '334,567')} have a complete "
            f"spectrum and {V('synchronous radiation and weather hours at five primary stations', primary['synchronous_hours'].sum(), ',d', hours, '324,550')} "
            f"also have weather data. Six further stations (Phoenix, Omaha, Honolulu, Anchorage, Baton Rouge and Burlington) test "
            f"transfer to other climates and raise the total to "
            f"{V('synchronous hours at eleven stations', all_stations['synchronous_hours'].sum(), ',d', hours, '691,825')} synchronous hours. "
            f"Records from January to April 2011 cover the arrival of Fukushima fallout in the United States. Data from 1 January to "
            f"24 November 2026 serve as a later test with frozen models."
        ),
        p(
            "All rolling statistics use only past values. The method was developed for these stations and this detector type. The case "
            "study for Akkuyu in Section 4.11 uses real weather but a synthetic radiation background, because no hourly spectra from "
            "Turkish stations were available to us."
        ),
    ]
    return {
        "number": "1.",
        "title": "Introduction",
        "subsections": [
            {"number": "1.1", "title": "Background and Problem", "blocks": background},
            {"number": "1.2", "title": "Purpose and Objectives", "blocks": purpose},
            {"number": "1.3", "title": "Scope", "blocks": scope},
        ],
    }


def table_gamma_lines() -> Block:
    """Table 1: gamma lines and windows of the modelled nuclides."""
    return table_block(
        "Main gamma-ray lines, half-lives (NNDC NuDat 3.0) and RadNet energy windows of the radon progeny and of the fission and "
        "activation products considered in this study. Hold-out nuclides are never used for training.",
        ["Nuclide", "Origin", r"$E_{\gamma}$ (keV)", r"$T_{1/2}$", "RadNet window"],
        [
            [PB214, "Radon progeny", "295.2, 351.9", "26.8 min", "R03"],
            [BI214, "Radon progeny", "609.3, 1120.3, 1764.5", "19.9 min", "R05, R07, R08"],
            [XE133, "Fission (noble gas)", "81.0", "5.25 d", "Below R02 (not analysed)"],
            [I131, "Fission", "364.5", "8.025 d", "R03"],
            [CS134, "Activation of fission product", "604.7, 795.9 (802.0 minor)", "2.065 y", "R05"],
            [CS137, "Fission", "661.7", "30.08 y", "R05"],
            [CO60, "Activation", "1173.2, 1332.5", "5.271 y", "R07"],
            [f"{TE132} / {I132}", "Fission chain", "228.2 / 667.7, 772.6", "3.204 d / 2.295 h", "R03, R05"],
            [RU103, "Fission (hold-out)", "497.1", "39.25 d", "R04"],
            [f"{ZR95} / {NB95}", "Fission (hold-out)", "724.2, 756.7 / 765.8", "64.03 d / 34.99 d", "R05"],
            [f"{BA140} / {LA140}", "Fission (hold-out)", "537.3 / 1596.2", "12.75 d / 40.27 h", "R04, R08"],
        ],
        [0.16, 0.24, 0.24, 0.17, 0.19],
    )


def table_windows() -> Block:
    """Table 2: RadNet energy windows."""
    return table_block(
        "The eight RadNet NaI(Tl) energy windows used in this study, with natural lines and possible fission or activation signals.",
        ["Window", "Range (keV)", "Natural lines and background", "Fission and activation products"],
        [
            ["R02", "101–200", "Scattered low-energy photons", "Backscatter and Compton continuum"],
            ["R03", "201–400", f"{PB214} (295.2, 351.9 keV)", f"{I131} (364.5 keV), {TE132} (228.2 keV)"],
            ["R04", "401–600", f"Compton continuum of {BI214}", f"{RU103} (497.1 keV), {I132} (522.6 keV), {BA140} (537.3 keV)"],
            ["R05", "601–800", f"{BI214} (609.3 keV)", f"{CS137} (661.7 keV), {CS134} (604.7, 795.9 keV), {ZR95}/{NB95}"],
            ["R06", "801–1000", r"$^{208}\text{Tl}$ (861 keV), $^{228}\text{Ac}$ (911 keV)", f"{CS134} (802.0 keV, minor)"],
            ["R07", "1001–1400", f"{BI214} (1120.3, 1238.1, 1377.7 keV)", f"{CO60} (1173.2, 1332.5 keV), {CS134} (1365.2 keV)"],
            ["R08", "1401–1800", f"{BI214} (1764.5 keV), {K40} (1460.8 keV)", f"{LA140} (1596.2 keV)"],
            ["R09", "1801–2200", "Cosmic radiation, summing", "None of the modelled nuclides"],
        ],
        [0.10, 0.14, 0.37, 0.39],
    )


def section_2(V: ReportValues, c: Cite, c_inline: Cite) -> Block:
    """Literature review."""
    decay = [
        p(
            f"{RN222} is a radioactive noble gas produced in soil and rock by the decay of radium-226. Its half-life of 3.82 days lets it "
            f"leave the soil and mix into the lower atmosphere, where it decays through a chain of short-lived products that attach to "
            f"aerosols within minutes {c('Porstendorfer1994', 'Melintescu2018')}. Two of them dominate the short-term gamma signal "
            f"(Figure 1a): {PB214} (half-life 26.8 min, lines at 295.2 and 351.9 keV) and {BI214} (19.9 min, lines at 609.3, 1120.3 "
            f"and 1764.5 keV) {c('NNDC2023')}."
        ),
        p(
            f"Rain removes the aerosols, and with them the attached progeny, inside and below the clouds, while the poorly soluble radon "
            f"gas stays in the air {c('Sportisse2007', 'Takeuchi1982')}. {c_inline('Paatero2000')} measured radon progeny in rainwater in "
            f"northern Finland, {c_inline('Livesay2014')} showed that their deposition causes most of the background surges in radiation "
            f"portal monitors, and {c_inline('Das2025')} separated the rain component in an urban network of NaI(Tl) sensors. "
            f"The Bateman equations show why the timing after rain is useful (Figure 1b): {BI214}, which is fed by {PB214}, falls below 5% "
            f"of its initial activity after about 2.8 hours, while {I131} still has 98% after five hours and {CS137} does not change "
            f"noticeably {c('Cetnar2006', 'Melintescu2018')}."
        ),
        figure(
            "fig0_rn222_bateman_chain",
            f"Radon progeny: (a) the short-lived part of the {RN222} decay chain with the main gamma emitters {PB214} and {BI214}; "
            f"(b) calculated activity after the end of rain for {PB214} and {BI214}, compared with {I131}.",
        ),
    ]

    surge = "rain_washout_surge_distribution.csv"
    diurnal = table("diurnal_cycle_summary.csv")
    amplitude = diurnal["Diurnal Amplitude (%)"]
    V.section = "2.2"
    weather = [
        p(
            f"Weather changes the gamma background in three ways. First, rain scavenges aerosols, and the effect grows less than in "
            f"proportion to the rain rate: light rain removes progeny efficiently at the start, long rain depletes the air, and convective "
            f"storms draw in radon-rich air {c('Paatero2000', 'Mercier2009', 'Hsieh2026')}. Marine air at coastal sites carries little "
            f"radon {c('Burnett2010')}. Second, falling pressure draws radon out of the soil, while wet soil holds it back "
            f"{c('Minato1980', 'Melintescu2018')}. Third, calm nights trap radon near the ground. At our five primary stations this "
            f"gives a maximum at 07:00–08:00 local time and a minimum between 18:00 and 21:00, with a peak-to-trough difference of "
            f"{V('smallest diurnal amplitude (%)', amplitude.min(), '.1f', 'diurnal_cycle_summary.csv', '6.50')}% to "
            f"{V('largest diurnal amplitude (%)', amplitude.max(), '.1f', 'diurnal_cycle_summary.csv', '12.27')}% of the dry mean. "
            f"Temperature also shifts the gain of the photomultiplier {c('Moszynski2006', 'Wen2024')}. Figure 2 shows one storm at "
            f"Birmingham and the distribution of surges over all rain hours."
        ),
        figure(
            "fig2_washout_problem",
            "Rain-induced surges in RadNet data: (a) storm at Birmingham on 29–30 April 2023 with gross count rate, windows R03 and R05 "
            "and hourly rain; (b) percentiles of the relative change of the gross count rate in rain hours.",
            "0.91",
        ),
    ]

    fission = [
        p(
            f"In a severe reactor accident, noble gases, iodine, tellurium and caesium dominate long-range transport, as seen after "
            f"Chernobyl and Fukushima {c('UNSCEAR2000', 'UNSCEAR2014', 'Stohl2012', 'Steinhauser2014')}. Table 1 lists the gamma lines used "
            f"in this study and Table 2 the energy windows of the RadNet monitors."
        ),
        p(
            f"Natural and artificial lines overlap closely. {PB214} (351.9 keV) and {I131} (364.5 keV) are only 12.6 keV apart, both in R03. "
            f"{BI214} (609.3 keV) and {CS134} (604.7 keV) are 4.6 keV apart, both in R05. A $2'' \\times 2''$ NaI(Tl) crystal has a "
            f"resolution of about 7% at 662 keV, or 46 keV, so it cannot separate these pairs; a cooled germanium detector can "
            f"{c('Knoll2010')}. With eight broad windows, discrimination has to rely on ratios between windows. The high-energy lines of "
            f"{BI214} in R07 and R08, where {I131} and {CS137} emit almost nothing, act as a reference for the radon contribution. The "
            f"decay after rain provides a second, independent criterion."
        ),
        table_gamma_lines(),
        table_windows(),
    ]

    methods = [
        p(
            f"Earlier work follows three directions. Statistical and meteorological methods range from counting limits {c('Currie1968')} and "
            f"rules that ignore rain periods {c('Burnett2010')} to neural forecasts of the dose rate {c('Breitkreutz2023')}, Bayesian "
            f"prediction of the local background {c('Frankemolle2025')} and fast transport models coupled to weather forecasts "
            f"{c('Ayoub2024a', 'Ayoub2024b')}. They reduce the weather-related variance but do not use the spectrum. Spectral methods include "
            f"deconvolution {c('Meng2000')}, comparison ratios of potassium, uranium and thorium windows {c('Detwiler2015', 'Pfund2016')} "
            f"and non-negative matrix factorisation {c('Bilton2019')}. Machine learning on gamma spectra uses explainable tree ensembles "
            f"{c('Bandstra2023', 'Ke2017')}, mode-based explanation {c('Alamaniotis2024')}, neural networks {c('Abdelhakim2025')}, "
            f"self-attention {c('Sun2024')} and autoencoders for CZT spectra {c('Karafasoulis2026')}. Several groups train on simulated "
            f"spectra and test the transfer to measured ones {c('Fjeldsted2024', 'Buckton2025', 'Lalor2026', 'Lye2025')}."
        ),
        p(
            "Three questions remain open. Most spectral studies use static spectra and do not model how activity builds up on an air "
            "filter that is changed every few days. Supervised classifiers are seldom compared with a strong spectral method that needs no "
            "training on plumes, at the same false-alarm budget. Transfer between climates and robustness against gain changes have "
            "rarely been measured on several years of network data."
        ),
    ]
    return {
        "number": "2.",
        "title": "Literature Review",
        "subsections": [
            {"number": "2.1", "title": "Radon Decay Products and Rain", "blocks": decay},
            {"number": "2.2", "title": "Weather Effects on the Gamma Background", "blocks": weather},
            {"number": "2.3", "title": "Fission-Product Signatures and Detector Limits", "blocks": fission},
            {"number": "2.4", "title": "Anomaly Detection Methods", "blocks": methods},
        ],
    }


STATION_NOTES = {
    "al_birmingham": ("KBHM", "Humid subtropical", "Primary"),
    "dc_washington": ("KDCA", "Humid subtropical, northern edge", "Primary"),
    "ca_san_diego": ("KSAN", "Coastal Mediterranean", "Primary"),
    "tx_dallas": ("KDFW", "Continental, convective", "Primary"),
    "fl_tampa": ("KTPA", "Subtropical, convective", "Primary"),
    "az_phoenix": ("KPHX", "Hot desert", "Transfer"),
    "ne_omaha": ("KOMA", "Cold continental", "Transfer"),
    "hi_honolulu": ("PHNL", "Tropical, trade winds", "Transfer"),
    "ak_anchorage": ("PANC", "Subarctic coastal", "Transfer"),
    "la_baton_rouge": ("KBTR", "Humid Gulf coast", "Transfer"),
    "vt_burlington": ("KBTV", "Cold continental", "Transfer"),
}
STATION_DRAFT = {  # valid, synchronous, rain hours and dry CPM as printed in the November draft
    "al_birmingham": ("67,065", "64,468", "4,104", "3,885.2"),
    "dc_washington": ("67,886", "64,865", "4,575", "2,031.6"),
    "ca_san_diego": ("73,821", "70,844", "1,452", "6,940.7"),
    "tx_dallas": ("61,870", "61,865", "2,718", "2,918.7"),
    "fl_tampa": ("63,925", "62,508", "2,757", "2,081.5"),
    "az_phoenix": ("65,128", "65,128", "612", "6,184.2"),
    "ne_omaha": ("66,892", "66,892", "2,894", "4,247.8"),
    "hi_honolulu": ("60,081", "60,081", "2,145", "1,982.0"),
    "ak_anchorage": ("62,829", "62,829", "3,120", "1,651.4"),
    "la_baton_rouge": ("64,681", "64,681", "4,380", "2,888.5"),
    "vt_burlington": ("54,268", "54,268", "3,610", "3,332.7"),
}


def table_stations(V: ReportValues) -> Block:
    """Table 3: stations with hour counts."""
    source = "station_hours_summary.csv"
    rows = []
    for station, (call, climate, role) in STATION_NOTES.items():
        r = row(source, station_id=station, period="2017_2025")
        old = STATION_DRAFT[station]
        name = r["station_name"]
        rows.append([
            name, call, climate, role,
            V(f"{name}: valid hours 2017-2025", r["valid_hours"], ",d", source, old[0]),
            V(f"{name}: synchronous hours 2017-2025", r["synchronous_hours"], ",d", source, old[1]),
            V(f"{name}: rain hours 2017-2025", r["rain_hours"], ",d", source, old[2]),
            V(f"{name}: mean dry gross count rate (CPM)", r["dry_gross_mean_cpm"], ",.0f", source, old[3]),
        ])
    return table_block(
        "Monitoring stations, airport weather stations and hours available from 2017 to 2025. Valid hours have all eight energy windows; "
        "synchronous hours also have weather data. The dry count rate is the mean over hours without rain in the preceding 24 hours.",
        ["Station", "Airport", "Climate", "Role", "Valid hours", "Synchr. hours", "Rain hours", "Dry CPM"],
        rows,
        [0.17, 0.09, 0.22, 0.10, 0.11, 0.11, 0.10, 0.10],
        center=4,
    )


def table_sources(V: ReportValues, c: Cite) -> Block:
    """Table 4: data sources."""
    source = "station_hours_summary.csv"
    hours_2026 = table(source).query("period == '2026'")
    s662 = "detector_response_662kev.json"
    d662 = document(s662)
    return table_block(
        "Data sources and their use in this project.",
        ["Source", "Content", "Use"],
        [
            [
                "EPA RadNet fixed monitors",
                f"Hourly gross count rate, dose rate and eight energy windows; eleven stations 2017–2025, ten stations in 2026 "
                f"({V('valid hours at ten stations in 2026', hours_2026['valid_hours'].sum(), ',d', source, '71,826')} valid hours), four stations in "
                f"January–April 2011",
                f"Real background, filter changes, rain response, 2011 check {c('USEPA2021')}",
            ],
            [
                "NOAA NCEI Integrated Surface Database (ISD)",
                "Hourly rain, pressure, temperature, dew point and humidity from the nearest airport, 2017–2025 and 2011",
                f"Weather regression and weather features {c('Smith2011')}",
            ],
            [
                "IEM airport data (ASOS)",
                "Hourly weather for the ten stations active in 2026, from the Iowa Environmental Mesonet",
                "Main weather input for 2026",
            ],
            [
                "NOAA GHCNh and Open-Meteo ERA5",
                "Station reports and hourly reanalysis for 2026; ERA5 also for the Akkuyu coast 2023–2026",
                f"Comparison of weather sources; weather of the Akkuyu case study {c('Hersbach2020')}",
            ],
            [
                "NNDC NuDat 3.0 (ENSDF)",
                f"Gamma energies and emission probabilities of {V('nuclides with gamma lines', d662['n_nuclides'], 'd', s662, '13')} nuclides, "
                f"half-lives of {V('nuclides with half-lives', d662['n_decay_constants'], 'd', s662)}",
                f"Decay kinetics and detector response {c('NNDC2023')}",
            ],
            [
                "NIST XCOM, ICRP 74, FGR 12",
                "Attenuation coefficients in NaI and aluminium; dose conversion and air submersion coefficients",
                f"Detector response, dose coupling, 2011 estimate {c('Berger1987', 'ICRP74', 'Eckerman1993')}",
            ],
            [
                "UNSCEAR reports and Fukushima studies",
                "Released nuclides and air concentrations measured in the United States",
                f"Release scenarios and 2011 estimate {c('UNSCEAR2000', 'UNSCEAR2014', 'Thakur2012')}",
            ],
        ],
        [0.25, 0.43, 0.32],
    )


def table_662(V: ReportValues) -> Block:
    """Table 5: detector response at 661.7 keV."""
    source = "detector_response_662kev.json"
    d = document(source)

    def v(name: str, key: str, spec: str, old: str, scale: float = 1.0) -> str:
        return V(f"662 keV response: {name}", d[key] * scale, spec, source, old)

    return table_block(
        f"Response of the $2'' \\times 2''$ NaI(Tl) detector at 661.7 keV ({CS137}): hand calculation, analytic model (family A) and Monte "
        f"Carlo model (family B). Shares refer to all counts above 0 keV; the reference photofraction is from Knoll.",
        ["Quantity", "Hand calculation", "Family A", "Family B"],
        [
            [
                r"Solid angle $\Omega / 4\pi$ (source 1.5 cm from the crystal, 2.0 cm radius)",
                v("solid angle fraction", "omega_disk_frac", ".4f", "0.2597"), "same", "sampled",
            ],
            ["Transmission of the 0.8 mm aluminium window", v("aluminium transmission", "al_transmission_hand", ".4f", "0.9840"), "same", "sampled"],
            [
                r"Interaction probability in NaI ($\mu = 0.2617\;\text{cm}^{-1}$)",
                v("interaction probability", "intrinsic_interaction_prob_hand", ".4f", "0.6638"), "same", "traced",
            ],
            [
                "Total efficiency (%)",
                v("total efficiency, hand (%)", "total_efficiency_hand", ".2f", "16.96", 100),
                v("total efficiency, family A (%)", "total_efficiency_family_a", ".2f", "16.96", 100),
                v("total efficiency, family B (%)", "total_efficiency_family_b", ".2f", "9.16", 100),
            ],
            [
                "Share of counts in the photopeak window R05 (%)",
                "49 (reference)",
                v("photopeak share, family A (%)", "r05_photopeak_fraction_family_a", ".1f", "53.49", 100),
                v("photopeak share, family B (%)", "r05_photopeak_fraction_family_b", ".1f", "34.41", 100),
            ],
            [
                "Share of counts below 600 keV (%)",
                "51 (reference)",
                v("continuum share, family A (%)", "compton_continuum_fraction_family_a", ".1f", "46.51", 100),
                v("continuum share, family B (%)", "compton_continuum_fraction_family_b", ".1f", "65.59", 100),
            ],
            [
                "Photopeak efficiency",
                v("photopeak efficiency, hand", "fep_absolute_efficiency_hand", ".4f", "0.0442"),
                v("photopeak efficiency, family A", "fep_absolute_efficiency_family_a", ".4f", "0.0907"),
                v("photopeak efficiency, family B", "fep_absolute_efficiency_family_b", ".4f", "0.0315"),
            ],
        ],
        [0.46, 0.19, 0.17, 0.18],
        center=1,
    )


def table_catalog(V: ReportValues) -> Block:
    """Table 6: plume catalog and realism checks."""
    catalog = table("synthetic_injection_catalog.csv")
    year = catalog["start_utc"].str[:4].astype(int)
    test = catalog[catalog["split"] == "test"]
    weak = test[test["peak_snr_168h"] < 1.0]
    cat = "synthetic_injection_catalog.csv"
    leak = table("artifact_filter_age_leakage.csv")
    noise = table("artifact_counting_noise.csv")
    leak_new = leak[leak["timing_variant"].str.contains("continuous")].iloc[0]
    leak_old = leak[leak["timing_variant"].str.contains("legacy")].iloc[0]
    dose = table("artifact_dose_circularity.csv")
    ratio = noise["new_to_target_variance_ratio"]
    return table_block(
        "The catalog of synthetic plumes and the checks for artefacts that a classifier could exploit.",
        ["Item", "Value", "Meaning"],
        [
            [
                "Plumes in the fit, validation and test periods",
                f"{V('plumes in the fit period', (year <= 2020).sum(), 'd', cat, '169')} / "
                f"{V('plumes in the validation period', year.between(2021, 2022).sum(), 'd', cat, '81')} / "
                f"{V('plumes in the test period', (year >= 2023).sum(), 'd', cat, '200')}",
                "Each plume belongs to one period; at least 48 h lie between plumes at the same station",
            ],
            [
                "Passage and total duration (h)",
                f"{V('shortest plume passage (h)', catalog['t_passage_hours'].min(), 'd', cat, '3')}–{V('longest plume passage (h)', catalog['t_passage_hours'].max(), 'd', cat, '28')}; "
                f"{V('shortest plume duration (h)', catalog['duration_hours'].min(), 'd', cat, '8')}–{V('longest plume duration (h)', catalog['duration_hours'].max(), 'd', cat, '164')}",
                "Passage of the cloud; total time with activity on the filter",
            ],
            [
                "Test plumes interrupted by a filter change",
                f"{V('test plumes crossing a filter change', (test['n_filter_resets_crossed'] > 0).sum(), 'd', cat, '62')} of "
                f"{V('test plumes', len(test), 'd', cat, '200')}",
                "Activity on the old filter is lost; later deposition continues on the new one",
            ],
            [
                "Test plumes weaker than one standard deviation of the background",
                f"{V('test plumes below 1 sigma', len(weak), 'd', cat, '18')}, mean "
                f"{V('mean peak of plumes below 1 sigma (sigma)', weak['peak_snr_168h'].mean(), '.2f', cat, '0.79')}$\\sigma$",
                "Not visible in the gross count rate",
            ],
            [
                "Classifier that sees only filter age and hour of day",
                f"AUC {V('test AUC, filter age only, first catalog', leak_old['test_auc_filter_age_only'], '.3f', 'artifact_filter_age_leakage.csv', '0.6249')} "
                f"(first version), "
                f"{V('test AUC, filter age only, final catalog', leak_new['test_auc_filter_age_only'], '.3f', 'artifact_filter_age_leakage.csv', '0.5061')} (final)",
                "0.5 means that plume timing carries no hint",
            ],
            [
                "Added counting noise relative to the measured channel noise",
                f"{V('smallest noise ratio', ratio.min(), '.2f', 'artifact_counting_noise.csv', '0.933')}–"
                f"{V('largest noise ratio', ratio.max(), '.2f', 'artifact_counting_noise.csv', '1.033')}",
                "The noise model was set to the measured values, so agreement is expected",
            ],
            [
                "Tier 4 detection with and without the dose residual (%)",
                _dose_row(V, dose),
                "The model does not depend on a shortcut between counts and dose",
            ],
        ],
        [0.34, 0.27, 0.39],
    )


def _dose_row(V: ReportValues, dose: pd.DataFrame) -> str:
    """Detection of Tier 4 with and without the dose feature."""
    source = "artifact_dose_circularity.csv"
    kept = dose[dose["condition"].str.startswith("b_")].iloc[0]
    removed = dose[dose["condition"].str.startswith("a_")].iloc[0]
    return (
        f"{V('Tier 4 detection with the dose residual (%)', kept['det_pct_mean'], '.1f', source, '93.60')} / "
        f"{V('Tier 4 detection without the dose residual (%)', removed['det_pct_mean'], '.1f', source, '93.75')}"
    )


def table_rules() -> Block:
    """Table 7: Stage 2 rules."""
    return table_block(
        "Physical rules of Stage 2: what each rule measures and what it expects from radon progeny and from long-lived nuclides.",
        ["Rule", "Quantity", "Radon progeny", "Long-lived nuclides"],
        [
            [
                "Post-rain decay",
                "Excess count rate in the hours after rain, compared with the expected decay",
                "Excess decays within a few hours",
                "Excess stays",
            ],
            [
                "Window ratio (1 h or 6 h mean)",
                "Excess in R03, R05 and R07 after subtracting the radon share given by the reference windows",
                "Close to zero",
                "Clearly positive",
            ],
            [
                "Cumulative sum (CUSUM)",
                "Sum of the Stage 1 score above an allowance $k$, reset at filter changes",
                "Returns to zero",
                "Grows until it crosses the limit $h$",
            ],
            [
                "Combined rules",
                "Fixed weighted sum of the B4c score (0.50), window ratio (0.30), CUSUM (0.12) and post-rain persistence (0.08)",
                "Below the threshold",
                "Above the threshold",
            ],
        ],
        [0.20, 0.42, 0.18, 0.20],
    )


def section_3(V: ReportValues, c: Cite, c_inline: Cite) -> Block:
    """Methodology."""
    hours = "station_hours_summary.csv"
    primary = table(hours).query("period == '2017_2025' and station_id in @PRIMARY")
    val_hours, test_hours = int(primary["validation_valid_hours"].sum()), int(primary["test_valid_hours"].sum())

    V.section = "3.1"
    design = [
        p(
            f"The nuclear part of the study covers decay chains, the detector response, the release scenarios and the physical rules. The "
            f"environmental part covers data collection, filter and rain analysis, feature calculation, weather and spectral baselines "
            f"and the transfer tests. All steps are Python programs in the group repository {c('Barut2026')} and run from one pipeline "
            f"script. Figure 3 shows the workflow."
        ),
        figure(
            "fig1_flowchart",
            "Workflow of the study: data and quality control, feature calculation and plume simulation, training and calibration, and the "
            "tests on later years, other stations, 2011 and 2026.",
            "0.80",
        ),
        p(
            f"Table 3 lists the stations and Table 4 the data sources. Every time series is split by date. Models and background "
            f"statistics are fitted on 2017–2020, thresholds are chosen on 2021–2022 "
            f"({V('validation hours', val_hours, ',d', hours, '74,199')} valid hours, "
            f"{V('validation station-years', val_hours / 8766, '.2f', hours, '8.46')} station-years), and results are reported for 2023–2025 "
            f"({V('test hours', test_hours, ',d', hours, '106,628')} hours, {V('test station-years', test_hours / 8766, '.2f', hours, '12.16')} "
            f"station-years). The data of 2026 form a further test period that was not used for any fit or threshold."
        ),
        p(
            "The project went through several versions, and results for 2023–2025 were seen during development. This period is therefore a "
            "held-out test in the sense that no model or threshold was fitted to it, but not a blind test. While preparing this report "
            "we also corrected program errors that affect the models (Section 5.2). The models were refitted on 2017–2020 and the "
            "thresholds chosen again on 2021–2022. Because the 2026 results of the earlier version were already known, the 2026 "
            "test is no longer strictly blind either."
        ),
        table_stations(V),
        table_sources(V, c),
    ]

    literature = [
        p(
            "Literature was searched in Scopus, Web of Science, IEEE Xplore and ScienceDirect, together with reports from UNSCEAR, ICRP, EPA "
            "and NOAA. Search terms combined radon progeny washout, rain-induced gamma dose rate, spectral anomaly detection, NaI(Tl) "
            "environmental spectrometry, fission-product deposition, wet scavenging and physics-informed machine learning. We kept studies "
            "with quantitative transport models, detector response data or multi-channel monitoring results and left out qualitative reviews "
            "and studies of indoor radon."
        )
    ]

    V.section = "3.3"
    cycles = table("multi_station_filter_cycle_summary.csv")
    cyc = "multi_station_filter_cycle_summary.csv"
    kinetics = [
        p(
            f"The deposited radon progeny ($^{{218}}\\text{{Po}}$, {PB214} and {BI214} for $i = 1, 2, 3$) follow the Bateman equations "
            f"{c('Bateman1910', 'Cetnar2006')}:"
        ),
        equation(
            r"\frac{dN_{i}}{dt} = S_{i}(t) + \lambda_{i-1}N_{i-1}(t) - \lambda_{i}N_{i}(t), \qquad i = 1, 2, 3",
            r"where $N_{i}(t)$ is the number of atoms of nuclide $i$ per unit area, $\lambda_{i} = \ln(2)/T_{1/2,i}$ its decay constant "
            r"($\lambda_{0}N_{0} = 0$) and $S_{i}(t)$ the deposition by rain. The deposition depends on the hourly rain rate $R(t)$ in mm/h:",
        ),
        equation(
            r"S_{i}(t) = k_{i}\,R(t)^{\beta}",
            f"where $k_{{i}}$ scales with the progeny concentration in the air and $\\beta < 1$ describes the saturation of scavenging. "
            f"The features use a fixed value $\\beta = 0.65$; Section 4.1 compares it with fitted values. The filters of the monitors are "
            f"changed every few days. We found the changes as sudden drops of the count rate; the median interval is "
            f"{V('shortest median filter interval (days)', cycles['Median_Interval_Days'].min(), '.1f', cyc, '2.92')} to "
            f"{V('longest median filter interval (days)', cycles['Median_Interval_Days'].max(), '.1f', cyc, '4.54')} days depending on the station, "
            f"and the mean drop {V('smallest mean filter drop (CPM)', cycles['Mean_Step_Drop_CPM'].min(), '.0f', cyc, '342.6')} to "
            f"{V('largest mean filter drop (CPM)', cycles['Mean_Step_Drop_CPM'].max(), '.0f', cyc, '716.9')} CPM. When a plume passes for "
            f"$t_{{\\text{{passage}}}}$ hours, activity builds up on the filter as",
        ),
        equation(
            r"A_{\text{filter}}(i) = \sum_{u=0}^{\min(i,\, t_{\text{passage}}-1)} c_{\text{dep}}(u)\,e^{-\lambda(i - u)}",
            r"where $c_{\text{dep}}(u)$ is the deposition in hour $u$. A filter change removes the activity collected so far.",
        ),
    ]

    V.section = "3.4"
    d662 = document("detector_response_662kev.json")
    s662 = "detector_response_662kev.json"
    response = [
        p(
            r"The count rate $C_{k}(t)$ in energy window $k$ caused by the activity $A_{j}(t)$ (Bq) of the nuclides $j$ on the filter is"
        ),
        equation(
            r"C_{k}(t) = 60\sum_{j} A_{j}(t)\sum_{m} I_{\gamma,jm}\,\varepsilon_{k}(E_{jm})",
            r"where $I_{\gamma,jm}$ and $E_{jm}$ are the emission probability and energy of line $m$, and $\varepsilon_{k}(E)$ is the "
            r"probability that a photon of energy $E$ is counted in window $k$, in the photopeak or in the Compton continuum. The factor 60 "
            r"converts counts per second to CPM.",
        ),
        p(
            f"A classifier could learn the peculiarities of one simulation instead of the physics {c('Lalor2026')}. We therefore wrote two "
            f"response models with NIST cross sections {c('Berger1987')}. Family A, used for the plumes of the fit and validation periods, is "
            f"analytic: solid angle, attenuation in the aluminium window, a single Compton scatter and a resolution of 6.8–8.8% at 662 keV. "
            f"Family B, used for the test plumes, follows single photons through the crystal with up to four Compton scatters, "
            f"backscatter from the housing, 7.5–10.0% resolution and random gain shifts (standard deviation 3%). It is our own "
            f"Python Monte Carlo program, not a general-purpose transport code such as MCNP or Geant4. The distance between filter and "
            f"crystal, the size of the active area and the window thickness are not published by EPA; we drew them from assumed ranges."
        ),
        p(
            f"The decay constants of the {V('decay constants compared with NuDat', d662['n_decay_constants'], 'd', s662, '14')} nuclides in the program "
            f"agree with NuDat 3.0 within {V('largest decay constant deviation from NuDat (%)', d662['max_decay_constant_error_pct'], '.2f', s662, '0.30')}% "
            f"{c('NNDC2023')}. Table 5 compares both models with a hand calculation for {CS137}. The hand calculation uses the same solid angle and "
            f"mean path length as family A, so it checks the arithmetic of family A but is not an independent test. Family B gives a lower "
            f"efficiency and a smaller photopeak share because many photons cross only an edge of the crystal. {c_inline('Knoll2010')} gives a "
            f"photofraction near 49% for this crystal size, between our two models. The true response of the RadNet detectors is unknown to "
            f"us, so the difference between the families serves as a rough measure of this uncertainty (Figure 4)."
        ),
        table_662(V),
        figure(
            "fig3_detector_templates",
            f"Share of counts per energy window: (a) {I131}, {CS137} and {CO60} for family A (fit and validation) and family B (test, "
            f"with the spread caused by geometry); (b) nuclide mixtures compared with the measured spectrum of rain-induced radon "
            f"progeny.",
            "0.91",
        ),
    ]

    V.section = "3.5"
    shares = "rain_washout_spectral_shares.csv"
    pooled = row(shares, Station_ID="pooled_all")
    features = [
        p(
            "RadNet samples and airport weather reports are aligned to full hours in UTC. Weather reports are assigned to the nearest full "
            "hour, so a report can be up to about 45 minutes later than the radiation sample it is paired with. Missing weather values are not "
            "filled: "
            "a feature that needs them is marked as missing, and the tree model handles missing inputs."
        ),
        p(
            f"Fifty-nine features are computed from present and past values only, in four cumulative tiers. Tier 1 (12 features) uses the "
            f"gross count rate and dose rate: deviations from the 24-hour and 168-hour means, from the 2017–2020 dry mean, and short-term "
            f"differences. Tier 1b (29) adds weather to Tier 1. Tier 2 (30) adds the shares $S_{{k}} = C_{{k}}/G$ of the energy windows and "
            f"their ratios. Tier 3 (48) combines Tier 2 with weather: rain sums over 1 to 24 hours, hours since rain, pressure and its "
            f"changes, temperature, dew point and humidity. Tier 4 (59) adds eleven physical features: the residuals after radon "
            f"stripping, the agreement of dose and spectrum using ICRP 74 coefficients {c('ICRP74')}, and the deviation from the Bateman "
            f"model of rain deposition. The most important ratios are"
        ),
        equation(
            r"s_{\text{high}} = \frac{\text{R07} + \text{R08}}{G}, \qquad R_{5/7} = \frac{\text{R05}}{\text{R07} + 10^{-4}}, "
            r"\qquad R_{3/7} = \frac{\text{R03}}{\text{R07} + 10^{-4}}",
            r"where $G(t) = \sum_{k=2}^{9} C_{k}(t)$ is the gross count rate in CPM. The two ratios compare the windows of $^{137}\text{Cs}$ "
            r"and $^{131}\text{I}$ with a window dominated by $^{214}\text{Bi}$.",
        ),
    ]

    V.section = "3.6"
    cat = "synthetic_injection_catalog.csv"
    catalog = table(cat)
    test, older = catalog[catalog["split"] == "test"], catalog[catalog["split"] == "train"]
    scenarios = [
        p(
            "The benchmark contains 450 synthetic plumes: 250 in 2017–2022 with the response of family A and 200 in 2023–2025 with family B. "
            "Five nuclide compositions occur equally often: pure "
            f"{I131}, pure {CS137}, pure {CO60}, a reactor mixture ({CS137}, {CS134}, {I131}, {TE132}/{I132}) and a mixture of fission and "
            "activation products. For the evaluation the test plumes are grouped into four scenarios. S2 contains all releases during rain, "
            "the hardest case in practice. The dry plumes are divided into S3, weak releases with a peak below $2.5\\sigma$ of the "
            "background; S4, stronger mixtures; and S1, stronger single nuclides."
        ),
        p(
            "Simulated plumes can contain artefacts that make detection easier than in reality. In a first version plumes always ended at a "
            "filter change, had no counting noise, and used the same dose factors as a feature of the model. These artefacts "
            "were removed; Table 6 lists the checks. The size of the plumes is an assumption and not derived from a dispersion model: the peak "
            f"lies between {V('smallest plume peak (CPM)', catalog['peak_cpm'].min(), '.0f', cat)} and "
            f"{V('largest plume peak, fit and validation (CPM)', older['peak_cpm'].max(), ',.0f', cat)} CPM in the fit and validation periods and "
            f"reaches at most {V('largest plume peak, test (CPM)', test['peak_cpm'].max(), ',.0f', cat)} CPM in the test period, so the test plumes are "
            f"weaker (median peak {V('median peak of the test plumes (sigma)', test['peak_snr_168h'].median(), '.1f', cat)}$\\sigma$ against "
            f"{V('median peak of the fit and validation plumes (sigma)', older['peak_snr_168h'].median(), '.1f', cat)}$\\sigma$). Detection rates "
            f"describe plumes of this size and must not be read as detection probabilities for a real accident."
        ),
        table_catalog(V),
    ]

    V.section = "3.7"
    detector = [
        p(
            f"The physical path of the detector is fitted without plumes; only its thresholds use the plumes of 2021–2022. Stage 1 removes the weather and radon signal; Stage 2 tests what remains. "
            f"We compare two forms of Stage 1. Baseline B3b is a weather regression with smooth functions of the weather variables,"
        ),
        equation(
            r"\hat{Y}_{\text{weather}}(t) = \sum_{m} f_{m}\left(x_{m}(t)\right)",
            f"where $f_{{m}}$ are B-spline functions fitted per station on clean data of 2017–2020 and $x_{{m}}$ are the rain sums, hours since "
            f"rain, pressure, temperature and hour of day. Baseline B4c, which we call spectral radon projection (SRP), uses the spectrum "
            f"instead. Rain adds counts with a stable spectral shape $\\mathbf{{s}}_{{\\text{{Rn}}}}$, measured per station in rain hours of "
            f"2017–2020 ({V('rain hours used for the radon spectrum', pooled['Rain_Hours_Analyzed'], ',d', shares, '5,494')} hours in total; R07 and R08 "
            f"together hold {V('share of R07 and R08 in the radon spectrum (%)', pooled['r07_plus_r08_ratio_of_sums_pct'], '.1f', shares, '5.60')}% of the "
            f"added counts). The method subtracts this shape from the excess $\\Delta\\mathbf{{C}}(t)$ over the mean of the last 168 hours:",
        ),
        equation(
            r"\begin{aligned} \hat{\alpha}_{\text{Rn}}(t) &= \max\left(0,\, \frac{\Delta \mathbf{C}(t)\cdot\mathbf{s}_{\text{Rn}}}"
            r"{\|\mathbf{s}_{\text{Rn}}\|_{2}^{2}}\right), \\ Z_{\text{strip},k}(t) &= \frac{\Delta C_{k}(t) - \frac{s_{\text{Rn},k}}"
            r"{s_{\text{Rn},7}+s_{\text{Rn},8}}\left[\Delta C_{7}(t)+\Delta C_{8}(t)\right]}{\sigma_{k}(t) + 1} \end{aligned}",
            f"where $\\sigma_{{k}}(t)$ is the standard deviation of window $k$ over the last 168 hours. The B4c score is the mean of two terms, "
            f"each averaged over six hours: the size of the residual after subtracting $\\hat{{\\alpha}}_{{\\text{{Rn}}}}\\mathbf{{s}}_{{\\text{{Rn}}}}$, and "
            f"the largest positive $Z_{{\\text{{strip}},k}}$ of R03, R05 and R07. For R07 ({CO60}) the windows R02 and R03 are used as reference "
            f"instead of R07 and R08. Stage 2 contains three rules (Table 7). The first uses the apparent decay rate after "
            f"the end of rain at $t_{{\\text{{end}}}}$,",
        ),
        equation(
            r"\lambda_{\text{obs}}(t) = -\frac{1}{t - t_{\text{end}}}\ln\left(\frac{\Delta Y(t)}{\Delta Y(t_{\text{end}})}\right)",
            f"where $\\Delta Y(t)$ is the excess of the gross count rate. The second is the window ratio $Z_{{\\text{{strip}},k}}$ itself. The third is "
            f"a one-sided cumulative sum {c('Montgomery2019')} that collects small lasting deviations of the Stage 1 score $Z$:",
        ),
        equation(
            r"S_{H}(t) = \max\left[0,\; S_{H}(t - 1) + Z(t) - k\right]",
            "where the allowance $k$ and the limit $h$ are chosen on 2021–2022 and $S_{H}$ is set to zero at each detected filter change.",
        ),
        table_rules(),
        p(
            f"The supervised path is a gradient-boosted tree classifier (LightGBM, 150 trees, depth 6, learning rate 0.05) "
            f"{c('Ke2017')} that separates normal background, radon washout and fission products. It is trained once per tier and random "
            f"seed on 2017–2020 with the synthetic plumes of that period. The seeds change only the random choice of 80% of the "
            f"features per tree, so the spread over 20 seeds shows the solver's randomness and not the uncertainty of the data."
        ),
        p(
            "An alarm episode starts when the score reaches the threshold and ends when it falls below it. False alarms are episodes on "
            "the unmodified measurements. A plume counts as detected if the score with the plume reaches the threshold in at least one hour in "
            "which the score without the plume does not; alarms that would have occurred anyway do not count. Thresholds are set on "
            "2021–2022 in one of two ways. With a detection target we take the threshold with the fewest false alarms among those that detect "
            "90% or 95% of the validation plumes. With a false-alarm budget we take the threshold with the highest detection of validation plumes "
            "among those that give at most 5 or 10 false alarms per station-year on validation data. We prefer the budget, because it limits "
            "the false alarms on real background directly."
        ),
    ]
    return {
        "number": "3.",
        "title": "Methodology",
        "subsections": [
            {"number": "3.1", "title": "Study Design, Stations and Data", "blocks": design},
            {"number": "3.2", "title": "Literature Search", "blocks": literature},
            {"number": "3.3", "title": "Decay of Radon Products and Build-up on the Filter", "blocks": kinetics},
            {"number": "3.4", "title": "Detector Response", "blocks": response},
            {"number": "3.5", "title": "Weather Data and Features", "blocks": features},
            {"number": "3.6", "title": "Release Scenarios and Checks of the Simulation", "blocks": scenarios},
            {"number": "3.7", "title": "Two-Stage Detector and Evaluation", "blocks": detector},
        ],
    }
