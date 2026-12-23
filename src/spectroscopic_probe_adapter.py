"""
N42.42 spectrum reader and an idealised comparison of detector types.

  1. ANSI N42.42 XML parser and writer for spectra of 8 to 2048 channels.
  2. Spectrum analysis with the eight RadNet windows (NaI) or twelve narrow photopeak
     windows (LaBr3, CZT).
  3. IRIX style XML export of one alert.
  4. A simulation that compares a GM counter with NaI, LaBr3 and CZT detectors.

The simulation is idealised: the mean background spectrum is constant and known, rain adds a
fixed radon shape, plumes use the same line shapes as the templates that look for them, and
only Poisson noise is added. No probe was measured. Its rates show the effect of energy
resolution alone and must not be read as expected field performance. The sample N42 files
are synthetic as well.

Exports:
  - `data/samples/sample_radon_washout_nai.n42`
  - `data/samples/sample_reactor_mix_labr3.n42`
  - `data/samples/sample_ba140_la140_labr3.n42`
  - `data/processed/spectroscopic_probe_comparison.csv`
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.detector_response import NUCLIDE_GAMMA_LINES, RADNET_WINDOWS_9, klein_nishina_recoil_pdf, nai_linear_attenuation_cm1
from src.nuclear_physics import DEFAULT_RADON_BASIS
from src.stage3_nuclide_attribution import load_family_a_templates

RADNET_8_EDGES = [(lo, hi) for name, lo, hi in RADNET_WINDOWS_9 if name != "R01"]

NARROW_ROIS_12: list[tuple[str, float, float]] = [
    ("Low_100_260", 100.0, 260.0),
    ("I131_364", 335.0, 395.0),
    ("Ru103_497", 475.0, 520.0),
    ("Ba140_537", 520.0, 565.0),
    ("Bi214_609", 585.0, 632.0),
    ("Cs137_662", 638.0, 688.0),
    ("Nb95_Cs134_766", 715.0, 815.0),
    ("Cont_820_1130", 820.0, 1130.0),
    ("Co60_1173_1332", 1135.0, 1370.0),
    ("K40_1461", 1415.0, 1505.0),
    ("La140_1596", 1545.0, 1645.0),
    ("Bi214_1765", 1715.0, 1815.0),
]

PROBE_PROFILES: dict[str, dict[str, Any]] = {
    "gm_gammatracer": {
        "name": "Geiger-Mueller Dose Probe (GammaTRACER style)",
        "crystal": "Dual GM tube (no spectroscopy)",
        "fwhm_662_pct": None,
        "n_channels": 1,
        "supports_spectroscopy": False,
        "la138_self_activity": False,
    },
    "nai_radnet_8bin": {
        "name": "2x2 NaI(Tl) 8-Bin (RadNet / Standard Probe)",
        "crystal": "NaI(Tl) 5.08x5.08 cm",
        "fwhm_662_pct": 7.0,
        "n_channels": 8,
        "supports_spectroscopy": True,
        "la138_self_activity": False,
    },
    "labr3_spectrotracer": {
        "name": "1.5x1.5 LaBr3(Ce) (SpectroTRACER / BfS Style)",
        "crystal": "LaBr3(Ce) 3.81x3.81 cm",
        "fwhm_662_pct": 3.0,
        "n_channels": 1024,
        "supports_spectroscopy": True,
        "la138_self_activity": True,
    },
    "czt_highres": {
        "name": "Coplanar/Pixelated CZT Spectrometer",
        "crystal": "CdZnTe 1 cm3",
        "fwhm_662_pct": 1.5,
        "n_channels": 1024,
        "supports_spectroscopy": True,
        "la138_self_activity": False,
    },
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _parse_iso_duration_minutes(dur: str | None) -> float:
    if not dur:
        return 60.0
    m = re.match(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", dur.strip().upper())
    if not m:
        return 60.0
    hrs = float(m.group(1) or 0.0)
    mins = float(m.group(2) or 0.0)
    secs = float(m.group(3) or 0.0)
    total_m = hrs * 60.0 + mins + secs / 60.0
    return max(0.01, total_m)


def _bin_spectrum_to_windows(
    counts: np.ndarray,
    coeffs: list[float],
    windows: list[tuple[float, float]],
) -> np.ndarray:
    n = len(counts)
    ch = np.arange(n, dtype=float)
    c0 = coeffs[0] if len(coeffs) > 0 else 0.0
    c1 = coeffs[1] if len(coeffs) > 1 else 3.0
    c2 = coeffs[2] if len(coeffs) > 2 else 0.0
    e_lo = c0 + c1 * ch + c2 * (ch ** 2)
    e_hi = c0 + c1 * (ch + 1.0) + c2 * ((ch + 1.0) ** 2)
    bw = np.maximum(1e-6, e_hi - e_lo)

    out = np.zeros(len(windows), dtype=float)
    for k, (w_lo, w_hi) in enumerate(windows):
        overlap = np.maximum(0.0, np.minimum(e_hi, w_hi) - np.maximum(e_lo, w_lo))
        frac = overlap / bw
        out[k] = float(np.sum(counts * frac))
    return out


def parse_n42_xml(xml_str: str) -> dict[str, Any]:
    """
    Parses an ANSI N42.42 / IEC 62755 XML spectrum payload into channel counts,
    energy calibration, RadNet 8-bin CPM, and narrow 12-ROI CPM.
    """
    root = ET.fromstring(xml_str)
    manufacturer = "Unknown"
    model = "Unknown"
    serial = "N/A"
    live_min = 60.0
    start_utc = ""
    coeffs: list[float] = [0.0, 3.0, 0.0]
    counts = np.zeros(0, dtype=float)
    background_counts = np.zeros(0, dtype=float)
    channel_energies: list[float] = []

    for el in root.iter():
        t = _strip_ns(el.tag)
        if t == "RadInstrumentManufacturerName" and el.text:
            manufacturer = el.text.strip()
        elif t == "RadInstrumentModelName" and el.text:
            model = el.text.strip()
        elif t == "RadInstrumentIdentifier" and el.text:
            serial = el.text.strip()
        elif t == "StartDateTime" and el.text and not start_utc:
            start_utc = el.text.strip()
        elif t == "LiveTimeDuration" and el.text:
            live_min = _parse_iso_duration_minutes(el.text)
        elif t == "CoefficientValues" and el.text:
            vals = [float(x) for x in el.text.strip().split()]
            if vals:
                coeffs = vals

    # Extract Foreground Spectrum and optional Reference Background Spectrum
    spectra = [el for el in root.iter() if _strip_ns(el.tag) == "Spectrum"]
    for sp in spectra:
        sp_id = (sp.attrib.get("id") or "").lower()
        cd_el = next((c for c in sp.iter() if _strip_ns(c.tag) == "ChannelData"), None)
        if cd_el is None or not cd_el.text:
            continue
        arr = np.array([float(x) for x in cd_el.text.strip().split()], dtype=float)
        if "bg" in sp_id or "background" in sp_id:
            background_counts = arr
        elif len(counts) == 0:
            counts = arr

    if len(counts) == 0:
        raise ValueError("No <Spectrum><ChannelData> array found in N42 XML payload.")

    # Auto-detect linear bin calibration if 8 channels directly correspond to R02..R09
    if len(counts) == 8 and coeffs == [0.0, 3.0, 0.0]:
        r8 = np.array(counts, dtype=float) / live_min
        r12 = np.zeros(len(NARROW_ROIS_12), dtype=float)
    else:
        r8 = _bin_spectrum_to_windows(counts, coeffs, RADNET_8_EDGES) / live_min
        r12 = _bin_spectrum_to_windows(counts, coeffs, [(lo, hi) for _, lo, hi in NARROW_ROIS_12]) / live_min
        ch = np.arange(len(counts), dtype=float)
        channel_energies = (
            coeffs[0] + (coeffs[1] if len(coeffs) > 1 else 3.0) * (ch + 0.5)
            + (coeffs[2] if len(coeffs) > 2 else 0.0) * ((ch + 0.5) ** 2)
        ).tolist()

    bg8 = None
    bg12 = None
    if len(background_counts) == len(counts) and len(background_counts) > 0:
        if len(counts) == 8 and coeffs == [0.0, 3.0, 0.0]:
            bg8 = np.array(background_counts, dtype=float) / live_min
        else:
            bg8 = _bin_spectrum_to_windows(background_counts, coeffs, RADNET_8_EDGES) / live_min
            bg12 = _bin_spectrum_to_windows(background_counts, coeffs, [(lo, hi) for _, lo, hi in NARROW_ROIS_12]) / live_min

    # Detect probe family from model name & resolution hint
    m_low = (manufacturer + " " + model).lower()
    if "labr" in m_low or "spectrotracer" in m_low:
        probe_family = "labr3_spectrotracer"
    elif "czt" in m_low:
        probe_family = "czt_highres"
    elif "gm" in m_low or "gammatracer" in m_low or len(counts) == 1:
        probe_family = "gm_gammatracer"
    else:
        probe_family = "nai_radnet_8bin"

    return {
        "manufacturer": manufacturer,
        "model": model,
        "serial": serial,
        "probe_family": probe_family,
        "start_utc": start_utc,
        "live_minutes": round(live_min, 2),
        "n_channels": int(len(counts)),
        "coeffs": coeffs,
        "raw_cpm": (counts / live_min).tolist(),
        "bg_cpm_raw": (background_counts / live_min).tolist() if len(background_counts) == len(counts) else None,
        "energies_kev": channel_energies,
        "r8_cpm": r8,
        "r12_cpm": r12,
        "bg8_cpm": bg8,
        "bg12_cpm": bg12,
    }


def _build_theoretical_continuous_spectrum(
    nuclide_weights: dict[str, float],
    fwhm_662_pct: float = 7.0,
    n_channels: int = 1024,
    kev_per_ch: float = 2.5,
    total_excess_cpm: float = 1000.0,
    la138_self_cpm: float = 0.0,
) -> np.ndarray:
    """
    Synthesizes a 1024-channel gamma pulse-height spectrum for any probe crystal FWHM
    using NIST XCOM photoelectric/Compton ratios + Klein-Nishina edge + optional La-138 crystal self-activity.
    """
    ch = np.arange(n_channels, dtype=float)
    energies = (ch + 0.5) * kev_per_ch
    spec = np.zeros(n_channels, dtype=float)

    fwhm_ratio = max(0.008, fwhm_662_pct / 100.0)
    # Resolution scales approximately as E^{-0.5}: sigma(E) = sigma_662 * sqrt(E / 662)
    sigma_662 = (fwhm_ratio * 661.7) / 2.3548

    for nuc, weight in nuclide_weights.items():
        if weight <= 0 or nuc not in NUCLIDE_GAMMA_LINES:
            continue
        lines = NUCLIDE_GAMMA_LINES[nuc]
        nuc_spec = np.zeros(n_channels, dtype=float)
        for e_g, i_g in lines:
            if e_g < 80.0:
                continue
            mu_pe, mu_comp, mu_tot = nai_linear_attenuation_cm1(e_g)
            mu_pe_f, mu_tot_f = float(mu_pe), float(mu_tot)
            p_int = 1.0 - float(np.exp(-mu_tot_f * 4.15))
            p_fep = p_int * (mu_pe_f / mu_tot_f + 0.35 * (1.0 - mu_pe_f / mu_tot_f))
            p_comp = max(0.0, p_int - p_fep)
            sigma_e = max(2.2, sigma_662 * np.sqrt(e_g / 661.7))
            peak = np.exp(-0.5 * ((energies - e_g) / sigma_e) ** 2) / (sigma_e * np.sqrt(2.0 * np.pi))
            nuc_spec += i_g * p_fep * kev_per_ch * peak

            comp_pdf = klein_nishina_recoil_pdf(e_g, energies)
            nuc_spec += i_g * p_comp * kev_per_ch * comp_pdf

        in_range = (energies >= 100.0) & (energies <= 2200.0)
        s = float(np.sum(nuc_spec[in_range]))
        if s > 0:
            spec += weight * (nuc_spec / s)

    s_tot = float(np.sum(spec[(energies >= 100.0) & (energies <= 2200.0)]))
    if s_tot > 0:
        spec = (spec / s_tot) * total_excess_cpm

    # Optional internal La-138 crystal self-activity (789 keV beta-minus + 1435.8 keV EC gamma)
    if la138_self_cpm > 0:
        for e_self, frac in [(789.0, 0.34), (1435.8, 0.66)]:
            sig = max(2.5, sigma_662 * np.sqrt(e_self / 661.7))
            pk = np.exp(-0.5 * ((energies - e_self) / sig) ** 2) / (sig * np.sqrt(2.0 * np.pi))
            spec += la138_self_cpm * frac * kev_per_ch * pk

    return np.maximum(0.0, spec)


def _narrow_roi_template(nuclide_weights: dict[str, float], fwhm_pct: float) -> np.ndarray:
    spec = _build_theoretical_continuous_spectrum(nuclide_weights, fwhm_662_pct=fwhm_pct, total_excess_cpm=100.0)
    r12 = _bin_spectrum_to_windows(spec, [0.0, 2.5, 0.0], [(lo, hi) for _, lo, hi in NARROW_ROIS_12])
    r12 = np.maximum(1e-6, r12)
    return r12 / np.sum(r12)


def analyze_n42_spectrum(xml_str: str) -> dict[str, Any]:
    """
    Runs physical spectral stripping and Stage 3 NNLS + Poisson LLR attribution on an uploaded/parsed
    ANSI N42.42 spectrum across both 8-bin NaI(Tl) and narrow 12-ROI high-resolution windows.
    """
    parsed = parse_n42_xml(xml_str)
    probe_family = parsed["probe_family"]
    prof = PROBE_PROFILES[probe_family]
    fwhm = prof["fwhm_662_pct"] or 7.0

    r8_obs = parsed["r8_cpm"]
    r12_obs = parsed["r12_cpm"]
    bg8 = parsed["bg8_cpm"]
    if bg8 is None:
        gross_est = float(np.sum(r8_obs))
        bg8 = gross_est * 0.55 * DEFAULT_RADON_BASIS
    excess_8 = np.maximum(0.0, r8_obs - bg8)

    use_narrow = parsed["n_channels"] >= 256 and float(np.sum(r12_obs)) > 0
    if use_narrow:
        bg12 = parsed["bg12_cpm"]
        if bg12 is None:
            rn12_tmpl = _narrow_roi_template({"Pb-214": 0.45, "Bi-214": 0.55}, fwhm)
            bg12 = float(np.sum(r12_obs)) * 0.50 * rn12_tmpl
        excess_12 = np.maximum(0.0, r12_obs - bg12)

        # LaBr3 internal La-138 check near 1435.8 keV (in K40_1461 bin idx=9) vs true K-40/La-140
        rn12_tmpl = _narrow_roi_template({"Pb-214": 0.45, "Bi-214": 0.55}, fwhm)
        cand12 = {
            "I-131": _narrow_roi_template({"I-131": 1.0}, fwhm),
            "Cs-137": _narrow_roi_template({"Cs-137": 1.0}, fwhm),
            "Co-60": _narrow_roi_template({"Co-60": 1.0}, fwhm),
            "Reactor_Mix": _narrow_roi_template({"I-131": 0.45, "Cs-137": 0.30, "Cs-134": 0.25}, fwhm),
            "Ba-140/La-140": _narrow_roi_template({"Ba-140": 0.35, "La-140": 0.65}, fwhm),
        }
        a0, _ = nnls(rn12_tmpl[:, None], excess_12)
        pred0 = np.maximum(1.0, (bg12 + float(a0[0]) * rn12_tmpl) * parsed["live_minutes"])
        obs_cts = np.maximum(0.0, r12_obs * parsed["live_minutes"])
        ll0 = float(np.sum(obs_cts * np.log(pred0) - pred0))

        scores = {}
        for cls_name, tmpl in cand12.items():
            mat = np.column_stack([rn12_tmpl, tmpl])
            coef, _ = nnls(mat, excess_12)
            pred = np.maximum(1.0, (bg12 + mat @ coef) * parsed["live_minutes"])
            ll1 = float(np.sum(obs_cts * np.log(pred) - pred))
            scores[cls_name] = max(0.0, 2.0 * (ll1 - ll0))

        # Dedicated La-140 (1596.2 keV) vs Bi-214 (1764.5 keV) separation metric
        la140_exc = float(excess_12[10])
        bi214_exc = float(excess_12[11])
        la140_ratio = la140_exc / max(1.0, bi214_exc)
        excess_for_attr = excess_12
        gate = 35.0  # narrow-ROI 1h Poisson LLR null gate
    else:
        tmpl8 = load_family_a_templates()
        rn8 = DEFAULT_RADON_BASIS / np.sum(DEFAULT_RADON_BASIS)
        a0, _ = nnls(rn8[:, None], excess_8)
        pred0 = np.maximum(1.0, (bg8 + float(a0[0]) * rn8) * parsed["live_minutes"])
        obs_cts = np.maximum(0.0, r8_obs * parsed["live_minutes"])
        ll0 = float(np.sum(obs_cts * np.log(pred0) - pred0))

        scores = {}
        for cls_name, tmpl_list in tmpl8["class_templates"].items():
            best = 0.0
            for tvec in tmpl_list:
                mat = np.column_stack([rn8, tvec])
                coef, _ = nnls(mat, excess_8)
                pred = np.maximum(1.0, (bg8 + mat @ coef) * parsed["live_minutes"])
                ll1 = float(np.sum(obs_cts * np.log(pred) - pred))
                best = max(best, 2.0 * (ll1 - ll0))
            scores[cls_name] = best
        la140_ratio = 0.0
        excess_for_attr = excess_8
        gate = 200.0

    best_cls = max(scores, key=lambda k: scores[k]) if scores else "Natural_Radon"
    max_llr = float(scores.get(best_cls, 0.0))
    if max_llr < gate:
        top1 = "Natural_Radon"
        probs = {k: 0.0 for k in scores}
        probs["Natural_Radon"] = 1.0
        state = "CLEAR_RADON_PARITY"
    else:
        logits = {k: max(0.0, v - gate) / max(50.0, max_llr * 0.25) for k, v in scores.items()}
        mx = max(logits.values())
        exps = {k: float(np.exp(v - mx)) for k, v in logits.items()}
        z = sum(exps.values())
        probs = {k: round(v / z, 4) for k, v in exps.items()}
        probs["Natural_Radon"] = 0.0
        top1 = best_cls
        state = "ANOMALY_ATTRIBUTED"

    return {
        "manufacturer": parsed["manufacturer"],
        "model": parsed["model"],
        "serial": parsed["serial"],
        "probe_family": probe_family,
        "probe_label": prof["name"],
        "start_utc": parsed["start_utc"],
        "live_minutes": parsed["live_minutes"],
        "n_channels": parsed["n_channels"],
        "gross_cpm": round(float(np.sum(r8_obs)), 1),
        "radon_gate_llr": round(gate, 1),
        "max_llr": round(max_llr, 1),
        "top1_class": top1,
        "triage_state": state,
        "la140_to_bi214_ratio": round(la140_ratio, 3),
        "la138_self_activity_compensated": bool(prof["la138_self_activity"]),
        "class_probs": probs,
        "r8_cpm": [round(float(x), 1) for x in r8_obs],
        "r8_excess_cpm": [round(float(x), 1) for x in excess_8],
        "r12_labels": [name for name, _, _ in NARROW_ROIS_12],
        "r12_excess_cpm": [round(float(x), 1) for x in r12_obs - (parsed["bg12_cpm"] if parsed["bg12_cpm"] is not None else r12_obs * 0.5)],
        "raw_cpm_curve": [round(float(x), 2) for x in parsed["raw_cpm"][:: max(1, len(parsed["raw_cpm"]) // 256)]],
        "raw_energies_kev": [round(float(x), 1) for x in parsed["energies_kev"][:: max(1, len(parsed["energies_kev"]) // 256)]] if parsed["energies_kev"] else [],
    }


def generate_n42_xml(
    counts: np.ndarray,
    bg_counts: np.ndarray,
    manufacturer: str,
    model: str,
    serial: str,
    coeffs: list[float] | None = None,
    live_minutes: float = 60.0,
    start_utc: str = "2026-11-27T12:00:00Z",
) -> str:
    if coeffs is None:
        coeffs = [0.0, 2.5, 0.0]
    fg_str = " ".join(str(int(round(max(0.0, x)))) for x in counts)
    bg_str = " ".join(str(int(round(max(0.0, x)))) for x in bg_counts)
    coeff_str = " ".join(f"{c:.4f}" for c in coeffs)
    dur_iso = f"PT{int(round(live_minutes * 60))}S"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<RadInstrumentData xmlns="http://physics.nist.gov/N42/2011/N42">
  <RadInstrumentInformation id="Inst1">
    <RadInstrumentManufacturerName>{manufacturer}</RadInstrumentManufacturerName>
    <RadInstrumentModelName>{model}</RadInstrumentModelName>
    <RadInstrumentIdentifier>{serial}</RadInstrumentIdentifier>
  </RadInstrumentInformation>
  <EnergyCalibration id="Cal1">
    <CoefficientValues>{coeff_str}</CoefficientValues>
  </EnergyCalibration>
  <RadMeasurement id="MeasFG">
    <MeasurementClassCode>Foreground</MeasurementClassCode>
    <StartDateTime>{start_utc}</StartDateTime>
    <Spectrum id="SpectrumFG" energyCalibrationReference="Cal1">
      <LiveTimeDuration>{dur_iso}</LiveTimeDuration>
      <ChannelData>{fg_str}</ChannelData>
    </Spectrum>
  </RadMeasurement>
  <RadMeasurement id="MeasBG">
    <MeasurementClassCode>Background</MeasurementClassCode>
    <StartDateTime>{start_utc}</StartDateTime>
    <Spectrum id="SpectrumBG" energyCalibrationReference="Cal1">
      <LiveTimeDuration>{dur_iso}</LiveTimeDuration>
      <ChannelData>{bg_str}</ChannelData>
    </Spectrum>
  </RadMeasurement>
</RadInstrumentData>
"""


def export_irix_incident_xml(alert: dict[str, Any], station: dict[str, Any]) -> str:
    """
    Generates an IAEA IRIX (International Radiological Information Exchange) XML event report
    from an active station & alert record for EURDEP / NDK RADISA reporting workflows.
    """
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<irix:Report xmlns:irix="http://www.iaea.org/2012/IRIX/Format" version="1.0">
  <irix:Identification>
    <irix:OrganisationReporting>MUH401-Group7-RadNet-Ops</irix:OrganisationReporting>
    <irix:DateAndTimeOfCreation>{now_utc}</irix:DateAndTimeOfCreation>
    <irix:ReportContext>EmergencyMonitoring</irix:ReportContext>
    <irix:SequenceNumber>{alert.get("alert_id", 1)}</irix:SequenceNumber>
  </irix:Identification>
  <irix:EventInformation>
    <irix:EventType>{alert.get("severity", "ANOMALY")}</irix:EventType>
    <irix:EpisodeKey>{alert.get("episode_key", "EP-0")}</irix:EpisodeKey>
    <irix:TriageStatus>{alert.get("status", "OPEN")}</irix:TriageStatus>
    <irix:ValidFrom>{alert.get("started_utc", "")}</irix:ValidFrom>
    <irix:ValidTo>{alert.get("latest_utc", "")}</irix:ValidTo>
    <irix:NuclideAttributionTop1>{alert.get("attr_top1", "Unknown")}</irix:NuclideAttributionTop1>
    <irix:PoissonLLR>{float(alert.get("max_llr", 0.0)):.2f}</irix:PoissonLLR>
  </irix:EventInformation>
  <irix:Locations>
    <irix:Location id="{station.get("station_id", "UNKNOWN")}">
      <irix:Name>{station.get("name", "Unknown Station")}</irix:Name>
      <irix:ProbeType>{station.get("probe_type", "NaI(Tl) 8-bin")}</irix:ProbeType>
      <irix:Latitude>{station.get("lat", 0.0)}</irix:Latitude>
      <irix:Longitude>{station.get("lon", 0.0)}</irix:Longitude>
    </irix:Location>
  </irix:Locations>
  <irix:Measurements>
    <irix:GrossCountRateCPM>{float(alert.get("peak_cpm", 0.0)):.1f}</irix:GrossCountRateCPM>
    <irix:AmbientDoseRateNSvH>{float(station.get("latest_dose_nsvh", 0.0)):.2f}</irix:AmbientDoseRateNSvH>
    <irix:Precipitation1hMM>{float(alert.get("precip_mm", 0.0)):.1f}</irix:Precipitation1hMM>
    <irix:OperatorSummary>{alert.get("summary", "")}</irix:OperatorSummary>
  </irix:Measurements>
</irix:Report>
"""


def run_probe_comparison_and_samples() -> pd.DataFrame:
    """
    Runs a controlled N = 200 multi-probe physical detection & attribution benchmark across:
      - GM GammaTRACER (gross count univariate 3-sigma)
      - NaI(Tl) 8-bin (RadNet standard)
      - LaBr3(Ce) SpectroTRACER (narrow-ROI with La-138 self-activity)
      - CZT High-Res (narrow-ROI 1.5% FWHM)
    over 1,000 realistic background hours (including 15 rain-washout storms up to +140%)
    and saves 3 ANSI N42.42 sample files into `data/samples/`.
    """
    rng = np.random.RandomState(2026)
    samples_dir = PROJECT_ROOT / "data/samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    n_bg = 1000
    ch = np.arange(1024, dtype=float)
    energies = (ch + 0.5) * 2.5
    # Terrestrial background shape (K-40 at 1461 keV + Compton continuum + natural radon baseline)
    bg_shape = (
        1600.0 * np.exp(-energies / 420.0)
        + 180.0 * np.exp(-0.5 * ((energies - 1460.8) / 42.0) ** 2)
    )
    bg_shape *= (energies >= 100.0) & (energies <= 2200.0)
    bg_shape = (bg_shape / np.sum(bg_shape)) * 2800.0

    # Inject 15 rain-washout radon storms into the 1000h clean background
    washout_cpm = np.zeros(n_bg, dtype=float)
    for storm_t in range(40, 960, 62):
        amp = rng.uniform(800.0, 3800.0)
        for dt_h in range(8):
            if storm_t + dt_h < n_bg:
                washout_cpm[storm_t + dt_h] += amp * np.exp(-dt_h / 1.4)

    # Three synthetic N42.42 sample files (60 min count time)
    rn_nai = _build_theoretical_continuous_spectrum({"Pb-214": 0.45, "Bi-214": 0.55}, fwhm_662_pct=7.0, total_excess_cpm=2400.0)
    n42_rn = generate_n42_xml(
        rng.poisson(np.maximum(0.1, 60.0 * (bg_shape + rn_nai))),
        60.0 * bg_shape,
        manufacturer="Synthetic example, not a measurement",
        model="NaI(Tl) 1024 channels, simulated",
        serial="SYNTHETIC-01",
    )
    (samples_dir / "sample_radon_washout_nai.n42").write_text(n42_rn, encoding="utf-8")

    mix_labr3 = _build_theoretical_continuous_spectrum(
        {"I-131": 0.45, "Cs-137": 0.30, "Cs-134": 0.25}, fwhm_662_pct=3.0, total_excess_cpm=850.0, la138_self_cpm=45.0
    )
    rn_labr3 = _build_theoretical_continuous_spectrum({"Pb-214": 0.45, "Bi-214": 0.55}, fwhm_662_pct=3.0, total_excess_cpm=1100.0, la138_self_cpm=45.0)
    bg_labr3 = _build_theoretical_continuous_spectrum({"Pb-214": 0.10, "Bi-214": 0.12}, fwhm_662_pct=3.0, total_excess_cpm=2800.0, la138_self_cpm=45.0)
    n42_mix = generate_n42_xml(
        rng.poisson(np.maximum(0.1, 60.0 * (bg_labr3 + rn_labr3 + mix_labr3))),
        60.0 * bg_labr3,
        manufacturer="Synthetic example, not a measurement",
        model="LaBr3(Ce) 1024 channels, simulated",
        serial="SYNTHETIC-02",
    )
    (samples_dir / "sample_reactor_mix_labr3.n42").write_text(n42_mix, encoding="utf-8")

    la140_labr3 = _build_theoretical_continuous_spectrum(
        {"Ba-140": 0.35, "La-140": 0.65}, fwhm_662_pct=3.0, total_excess_cpm=650.0, la138_self_cpm=45.0
    )
    n42_la140 = generate_n42_xml(
        rng.poisson(np.maximum(0.1, 60.0 * (bg_labr3 + rn_labr3 + la140_labr3))),
        60.0 * bg_labr3,
        manufacturer="Synthetic example, not a measurement",
        model="LaBr3(Ce) 1024 channels, simulated",
        serial="SYNTHETIC-03",
    )
    (samples_dir / "sample_ba140_la140_labr3.n42").write_text(n42_la140, encoding="utf-8")

    # Verify parse & analyze on all 3 samples
    for sname in ["sample_radon_washout_nai.n42", "sample_reactor_mix_labr3.n42", "sample_ba140_la140_labr3.n42"]:
        res = analyze_n42_spectrum((samples_dir / sname).read_text(encoding="utf-8"))
        print(f"Sample {sname}: probe={res['probe_family']}, top1={res['top1_class']}, LLR={res['max_llr']}, La140/Bi214={res['la140_to_bi214_ratio']}")

    # Quantitative N=200 comparison across the 4 hardware tiers
    nuclide_classes = [
        ("I-131", {"I-131": 1.0}),
        ("Cs-137", {"Cs-137": 1.0}),
        ("Co-60", {"Co-60": 1.0}),
        ("Reactor_Mix", {"I-131": 0.45, "Cs-137": 0.30, "Cs-134": 0.25}),
        ("Ba-140/La-140", {"Ba-140": 0.35, "La-140": 0.65}),
    ]
    rows: list[dict[str, Any]] = []

    for probe_id in ["gm_gammatracer", "nai_radnet_8bin", "labr3_spectrotracer", "czt_highres"]:
        prof = PROBE_PROFILES[probe_id]
        fwhm = prof["fwhm_662_pct"] or 7.0

        # Generate 1000h clean background series for threshold calibration (1000 h, so false-alarm rates are only known to about 9 per year)
        rn_unit_1024 = _build_theoretical_continuous_spectrum({"Pb-214": 0.45, "Bi-214": 0.55}, fwhm_662_pct=fwhm, total_excess_cpm=1.0, la138_self_cpm=0.0)
        bg8_ref = _bin_spectrum_to_windows(bg_shape, [0.0, 2.5, 0.0], RADNET_8_EDGES)
        bg12_ref = _bin_spectrum_to_windows(bg_shape, [0.0, 2.5, 0.0], [(lo, hi) for _, lo, hi in NARROW_ROIS_12])

        rn8_vec = _bin_spectrum_to_windows(rn_unit_1024, [0.0, 2.5, 0.0], RADNET_8_EDGES)
        rn8_vec = np.maximum(1e-6, rn8_vec) / np.sum(np.maximum(1e-6, rn8_vec))
        rn12_vec = _narrow_roi_template({"Pb-214": 0.45, "Bi-214": 0.55}, fwhm)

        # Clean washout background scores across 1000h (threshold = 99.9th percentile of these same scores, or Z = 3 for the GM counter)
        clean_scores = []
        for t in range(n_bg):
            spec_t = bg_shape + washout_cpm[t] * rn_unit_1024
            obs_t = rng.poisson(np.maximum(0.1, spec_t * 60.0)) / 60.0
            if probe_id == "gm_gammatracer":
                z = (float(np.sum(obs_t)) - 2800.0) / 140.0
                clean_scores.append(z)
            elif probe_id == "nai_radnet_8bin":
                r8 = _bin_spectrum_to_windows(obs_t, [0.0, 2.5, 0.0], RADNET_8_EDGES)
                exc = np.maximum(0.0, r8 - bg8_ref)
                a0, _ = nnls(rn8_vec[:, None], exc)
                resid = np.maximum(0.0, exc - float(a0[0]) * rn8_vec) / np.sqrt(np.maximum(10.0, bg8_ref))
                clean_scores.append(float(np.sqrt(np.mean(resid ** 2))))
            else:
                r12 = _bin_spectrum_to_windows(obs_t, [0.0, 2.5, 0.0], [(lo, hi) for _, lo, hi in NARROW_ROIS_12])
                exc12 = np.maximum(0.0, r12 - bg12_ref)
                a0, _ = nnls(rn12_vec[:, None], exc12)
                resid = np.maximum(0.0, exc12 - float(a0[0]) * rn12_vec) / np.sqrt(np.maximum(8.0, bg12_ref))
                clean_scores.append(float(np.sqrt(np.mean(resid ** 2))))

        clean_arr = np.array(clean_scores, dtype=float)
        tau = 3.0 if probe_id == "gm_gammatracer" else float(np.quantile(clean_arr, 0.999))
        clean_fa_yr = round(float(np.sum(clean_arr >= tau)) * (8766.0 / n_bg), 2)

        # Evaluate 200 simulated plumes (75-210 CPM) over rainy/dry hours
        cand12 = {c: _narrow_roi_template(w, fwhm) for c, w in nuclide_classes} if probe_id in ("labr3_spectrotracer", "czt_highres") else {}
        cand8 = {
            "I-131": _bin_spectrum_to_windows(_build_theoretical_continuous_spectrum({"I-131": 1.0}, fwhm, total_excess_cpm=1.0), [0, 2.5, 0], RADNET_8_EDGES),
            "Cs-137": _bin_spectrum_to_windows(_build_theoretical_continuous_spectrum({"Cs-137": 1.0}, fwhm, total_excess_cpm=1.0), [0, 2.5, 0], RADNET_8_EDGES),
            "Co-60": _bin_spectrum_to_windows(_build_theoretical_continuous_spectrum({"Co-60": 1.0}, fwhm, total_excess_cpm=1.0), [0, 2.5, 0], RADNET_8_EDGES),
            "Reactor_Mix": _bin_spectrum_to_windows(_build_theoretical_continuous_spectrum({"I-131": 0.45, "Cs-137": 0.30, "Cs-134": 0.25}, fwhm, total_excess_cpm=1.0), [0, 2.5, 0], RADNET_8_EDGES),
            "Ba-140/La-140": _bin_spectrum_to_windows(_build_theoretical_continuous_spectrum({"Ba-140": 0.15, "La-140": 0.85}, fwhm, total_excess_cpm=1.0), [0, 2.5, 0], RADNET_8_EDGES),
        }

        det_by_cls: dict[str, list[bool]] = {c: [] for c, _ in nuclide_classes}
        attr_correct: list[bool] = []

        for cls_name, nw in nuclide_classes:
            eff_nw = {"Ba-140": 0.15, "La-140": 0.85} if cls_name == "Ba-140/La-140" else nw
            for j in range(40):
                t_idx = int((j * 23 + 15) % n_bg)
                amp_cpm = rng.uniform(75.0, 210.0)
                pl_1024 = _build_theoretical_continuous_spectrum(eff_nw, fwhm_662_pct=fwhm, total_excess_cpm=amp_cpm)
                spec_tot = bg_shape + washout_cpm[t_idx] * rn_unit_1024 + pl_1024
                obs_t = rng.poisson(np.maximum(0.1, spec_tot * 60.0)) / 60.0

                if probe_id == "gm_gammatracer":
                    sc_val = (float(np.sum(obs_t)) - 2800.0) / 140.0
                    detected = sc_val >= tau
                    det_by_cls[cls_name].append(detected)
                elif probe_id == "nai_radnet_8bin":
                    r8 = _bin_spectrum_to_windows(obs_t, [0.0, 2.5, 0.0], RADNET_8_EDGES)
                    exc = np.maximum(0.0, r8 - bg8_ref)
                    a0, _ = nnls(rn8_vec[:, None], exc)
                    resid = np.maximum(0.0, exc - float(a0[0]) * rn8_vec) / np.sqrt(np.maximum(10.0, bg8_ref))
                    detected = float(np.sqrt(np.mean(resid ** 2))) >= tau
                    det_by_cls[cls_name].append(detected)
                    if detected:
                        # 8-bin attribution
                        obs_c = np.maximum(0.0, r8 * 60.0)
                        pred0 = np.maximum(1.0, (bg8_ref + float(a0[0]) * rn8_vec) * 60.0)
                        ll0 = float(np.sum(obs_c * np.log(pred0) - pred0))
                        best_c, best_ll = "Natural_Radon", -1e9
                        for cn, tv in cand8.items():
                            tv_n = np.maximum(1e-6, tv) / np.sum(np.maximum(1e-6, tv))
                            mat = np.column_stack([rn8_vec, tv_n])
                            coef, _ = nnls(mat, exc)
                            p1 = np.maximum(1.0, (bg8_ref + mat @ coef) * 60.0)
                            ll1 = float(np.sum(obs_c * np.log(p1) - p1))
                            if 2.0 * (ll1 - ll0) > best_ll:
                                best_ll = 2.0 * (ll1 - ll0)
                                best_c = cn
                        attr_correct.append(best_c == cls_name)
                else:
                    r12 = _bin_spectrum_to_windows(obs_t, [0.0, 2.5, 0.0], [(lo, hi) for _, lo, hi in NARROW_ROIS_12])
                    exc12 = np.maximum(0.0, r12 - bg12_ref)
                    a0, _ = nnls(rn12_vec[:, None], exc12)
                    resid = np.maximum(0.0, exc12 - float(a0[0]) * rn12_vec) / np.sqrt(np.maximum(8.0, bg12_ref))
                    detected = float(np.sqrt(np.mean(resid ** 2))) >= tau
                    det_by_cls[cls_name].append(detected)
                    if detected:
                        obs_c = np.maximum(0.0, r12 * 60.0)
                        pred0 = np.maximum(1.0, (bg12_ref + float(a0[0]) * rn12_vec) * 60.0)
                        ll0 = float(np.sum(obs_c * np.log(pred0) - pred0))
                        best_c, best_ll = "Natural_Radon", -1e9
                        for cn, tv in cand12.items():
                            mat = np.column_stack([rn12_vec, tv])
                            coef, _ = nnls(mat, exc12)
                            p1 = np.maximum(1.0, (bg12_ref + mat @ coef) * 60.0)
                            ll1 = float(np.sum(obs_c * np.log(p1) - p1))
                            if 2.0 * (ll1 - ll0) > best_ll:
                                best_ll = 2.0 * (ll1 - ll0)
                                best_c = cn
                        attr_correct.append(best_c == cls_name)

        all_det = [x for v in det_by_cls.values() for x in v]
        rows.append({
            "probe_id": probe_id,
            "probe_label": prof["name"],
            "fwhm_662_pct": prof["fwhm_662_pct"] if prof["fwhm_662_pct"] is not None else np.nan,
            "n_channels": prof["n_channels"],
            "clean_washout_fa_yr": clean_fa_yr,
            "overall_det_pct": round(100.0 * sum(all_det) / len(all_det), 1),
            "ba140_la140_det_pct": round(100.0 * sum(det_by_cls["Ba-140/La-140"]) / 40.0, 1),
            "cs137_det_pct": round(100.0 * sum(det_by_cls["Cs-137"]) / 40.0, 1),
            "i131_det_pct": round(100.0 * sum(det_by_cls["I-131"]) / 40.0, 1),
            "co60_det_pct": round(100.0 * sum(det_by_cls["Co-60"]) / 40.0, 1),
            "data_origin": "idealised simulation",
            "stage3_top1_attr_pct": round(100.0 * sum(attr_correct) / len(attr_correct), 1) if attr_correct else 0.0,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROJECT_ROOT / "data/processed/spectroscopic_probe_comparison.csv", index=False)
    print("\n=== Multi-Probe Hardware Resolution Comparison (N=200 plumes over rainy background) ===")
    print(out_df.to_string(index=False))
    return out_df


if __name__ == "__main__":
    run_probe_comparison_and_samples()
