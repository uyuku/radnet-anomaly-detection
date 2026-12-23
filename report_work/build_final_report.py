"""
Builds the final report (report.tex, report.pdf, report.docx) from the outputs of the pipeline.

The text is in report_sections_method.py (Sections 1-3) and report_sections_results.py
(Sections 4-5). Every result is read from data/processed at build time; the list of printed
numbers goes to docs/report_values.csv, the comparison with the November 2026 draft to
docs/drift_table.csv, and the results block of README.md is rewritten.

    python report_work/build_final_report.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report_work"))

from doc_builder import build_docx_and_pdf, load_reference_pool  # noqa: E402
from report_sections_method import section_1, section_2, section_3  # noqa: E402
from report_sections_results import abstract, readme_results, section_4, section_5  # noqa: E402
from report_values import ReportValues, plain  # noqa: E402

FINAL = ROOT / "report_work/final"
README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"

COVER = {
    "logo_path": str(ROOT / "report_work/hacettepe_logo.png"),
    "departments": "Department of Nuclear Engineering & Department of Environmental Engineering",
    "course": "MÜH401 Multidisciplinary Project Work",
    "report_type": "Final Report",
    "title": "Weather-Aware Radiation Anomaly Detection: Discrimination of Natural Radon and Anthropogenic Fission-Product Signals",
    "group_name": "Group 7",
    "group_members": [
        ["Cem Kandemir", "2210386024", "Nuclear Engineering"],
        ["Mustafa Punar", "2210386025", "Nuclear Engineering"],
        ["Furkan Soğukpınar", "2210386029", "Nuclear Engineering"],
        ["Batuhan Günel", "2220386047", "Nuclear Engineering"],
        ["Necdet Ömer Barut", "2230867059", "Environmental Engineering"],
        ["Eren Ügünük", "2230867069", "Environmental Engineering"],
        ["Heval Armutçuoğlu", "2220867019", "Environmental Engineering"],
        ["Boran Dinlergüler", "2220867035", "Environmental Engineering"],
        ["Berkin Sarp Erkan", "2220867064", "Environmental Engineering"],
    ],
    "date": "November 2026",
}

KEYWORDS = (
    "environmental radiation monitoring, EPA RadNet, RESA, radon washout, gamma spectrometry, anomaly detection, "
    "gradient-boosted trees, cumulative sum, nuclide identification, detector drift."
)

ABBREVIATIONS = [
    ["ASOS", "Automated Surface Observing System"],
    ["AUC", "Area under the receiver operating characteristic curve"],
    ["CI", "Confidence interval"],
    ["CPM", "Counts per minute"],
    ["CUSUM", "Cumulative sum"],
    ["ENSDF", "Evaluated Nuclear Structure Data File"],
    ["EPA", "U.S. Environmental Protection Agency"],
    ["ERA5", "Fifth-generation global reanalysis of ECMWF"],
    ["FA/yr", "False-alarm episodes per station-year"],
    ["FGR", "Federal Guidance Report"],
    ["FWHM", "Full width at half maximum"],
    ["GHCNh", "Global Historical Climatology Network, hourly"],
    ["GM", "Geiger–Müller"],
    ["ICRP", "International Commission on Radiological Protection"],
    ["IEM", "Iowa Environmental Mesonet"],
    ["ISD", "Integrated Surface Database"],
    ["LOSO", "Leave one station out"],
    ["NaI(Tl)", "Thallium-activated sodium iodide"],
    ["NCEI", "National Centers for Environmental Information"],
    ["NIST", "National Institute of Standards and Technology"],
    ["NNDC", "National Nuclear Data Center"],
    ["NNLS", "Non-negative least squares"],
    ["NOAA", "National Oceanic and Atmospheric Administration"],
    ["RESA", "Turkish Radiation Early Warning System Network"],
    ["SD", "Standard deviation"],
    ["SRP", "Spectral radon projection (baseline B4c)"],
    ["UNSCEAR", "United Nations Scientific Committee on the Effects of Atomic Radiation"],
    ["UTC", "Coordinated Universal Time"],
]

TASKS = {
    "intro": "The report was prepared jointly by the Nuclear Engineering and Environmental Engineering members of Group 7. The table shows who was responsible for which parts.",
    "caption": "Task distribution of Group 7.",
    "headers": ["Team member", "Sections", "Content and responsibilities"],
    "col_pcts": [0.22, 0.18, 0.60],
    "tex_col_spec": r"@{}>{\raggedright\arraybackslash}p{0.20\textwidth}>{\raggedright\arraybackslash}p{0.16\textwidth}>{\raggedright\arraybackslash}p{0.56\textwidth}@{}",
    "rows": [
        ["SUBHEADER:Nuclear Engineering"],
        ["Cem Kandemir", "1.1, 1.2, 2.1, 2.3, 4.8, 5.1", "Introduction; literature on the radon decay chain and fission products; interpretation of the nuclide attribution; conclusions."],
        ["Batuhan Günel", "3.1, 3.2, 4.6, 4.7, 4.11", "Joint study design and data sources; detectability of the March 2011 Fukushima plume; use in RESA and RadNet operation; release scenarios of the Akkuyu case study."],
        ["Mustafa Punar", "3.3, 3.4, 4.1, 4.8", "Bateman decay model; detector response and check of the nuclear data against NuDat 3.0; decay rates after real storms; spectra of the withheld nuclides."],
        ["Furkan Soğukpınar", "3.6, 3.7, 4.3, 4.8, 5.2", "Release scenarios S1–S4; calibration and evaluation of the Stage 2 rules; hybrid rules H1 and H2; limitations and future work."],
        ["SUBHEADER:Environmental Engineering"],
        ["Necdet Ömer Barut", "Abstract, 1–5", "Software and repository [[CITE:Barut2026]]; RadNet and weather data for 2017–2026; hybrid detector, nuclide attribution, drift monitor, Akkuyu case study and dashboard; integration of the report."],
        ["Eren Ügünük", "1.1, 2.2, 3.5, 4.1, 4.9", "Weather effects on the gamma background; processing of rain data from ISD, GHCNh and ERA5; comparison of weather sources."],
        ["Heval Armutçuoğlu", "1.2, 2.4, 3.2, 4.2, 4.9", "Environmental objectives; review of weather-aware and learned methods; literature search; comparison of baselines and models, including 2026."],
        ["Boran Dinlergüler", "3.3, 3.5, 4.2, 4.6, 4.9", "Filter changes of the monitors; rain-masked control experiment; review of 100 test alarms; catalog of the 2026 storms."],
        ["Berkin Sarp Erkan", "1.3, 3.1, 4.5, 4.7, 4.10", "Scope and climate of the stations; transfer between climates; review of the drift monitor; summary of the work plan."],
    ],
}


def _strings(node: Any) -> list[str]:
    """All text of a section in reading order."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        order = ["text", "items", "where", "caption", "headers", "rows", "blocks", "subsections"]
        return [s for key in order if key in node for s in _strings(node[key])]
    if isinstance(node, (list, tuple)):
        return [s for item in node for s in _strings(item)]
    return []


def get_final_spec() -> tuple[dict[str, Any], ReportValues]:
    """The complete report and the list of numbers printed in it."""
    pool = load_reference_pool()
    values = ReportValues()

    def c(*keys: str) -> str:
        missing = [k for k in keys if k not in pool]
        if missing:
            raise KeyError(f"Unknown citation keys: {missing}")
        return f"[[CITE:{','.join(keys)}]]"

    def c_inline(key: str) -> str:
        return f"{pool[key]['intext_author']} {c(key)}"

    values.section = "Abstract"
    abstract_text = abstract(values)
    sections = [build(values, c, c_inline) for build in (section_1, section_2, section_3, section_4, section_5)]
    text = " ".join(_strings(sections) + _strings(TASKS))
    cited = list(dict.fromkeys(k for keys in re.findall(r"\[\[CITE:([^\]]+)\]\]", text) for k in keys.split(",")))
    spec = {
        "header_left": "",
        "header_right": "",
        "cover": COVER,
        "abstract": abstract_text,
        "keywords": KEYWORDS,
        "abbreviations": ABBREVIATIONS,
        "sections": sections,
        "references": [pool[k]["full_ref"] for k in cited],
        "cited_keys": cited,
        "task_distribution": TASKS,
        "readme_results": readme_results(values),
    }
    return spec, values


def write_values(values: ReportValues) -> pd.DataFrame:
    """Writes the list of printed numbers and the comparison with the draft."""
    from drift_causes import drift_table

    frame = values.frame()
    frame.to_csv(ROOT / "docs/report_values.csv", index=False, encoding="utf-8", lineterminator="\n")
    drift = drift_table(frame)
    drift.to_csv(ROOT / "docs/drift_table.csv", index=False, encoding="utf-8", lineterminator="\n")
    return drift


def write_readme(results: str) -> None:
    """Replaces the results block of README.md."""
    path = ROOT / "README.md"
    before, _, rest = path.read_text(encoding="utf-8").partition(README_START)
    after = rest.partition(README_END)[2]
    if not after:
        raise ValueError("README.md has no results block")
    path.write_text(f"{before}{README_START}\n{results}\n{README_END}{after}", encoding="utf-8", newline="\n")


def main() -> None:
    spec, values = get_final_spec()
    drift = write_values(values)
    write_readme(spec["readme_results"])
    docx_path, pdf_path = build_docx_and_pdf(spec, FINAL)
    print(f"Word: {docx_path}\nPDF:  {pdf_path}")
    print(f"Abstract: {len(plain(spec['abstract']).split())} words; references: {len(spec['references'])}")
    print(f"Numbers printed: {len(values.frame())}; compared with the draft: {len(drift)}, changed: {(drift['status'] == 'changed').sum()}")


if __name__ == "__main__":
    main()
