"""
Download and verification utility for RadNet and NOAA data.
Ensures files are saved to data/raw/, made read-only (chmod 444),
hashed (full SHA-256), recorded in data/raw/MANIFEST.sha256,
and logged in DATA_LOG.md per Section 2 Operating Rules.
"""

import hashlib
import os
import stat
import threading
import time
from pathlib import Path
from datetime import datetime
import requests

# Generic client identification: no names, course codes or contact details are sent to the data servers.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; python-requests)"}
MAX_ATTEMPTS = 5


def _reject_unexpected_html(temp_path: Path, target_path: Path) -> None:
    """Moved archives often answer HTTP 200 with a web page; that must never be saved as data."""
    with open(temp_path, "rb") as f:
        head = f.read(64).lstrip().lower()
    if target_path.suffix != ".html" and head.startswith((b"<!doctype", b"<html", b"<?xml")):
        raise OSError(f"server returned a web page instead of {target_path.suffix} data")


def fetch_to_file(url: str, target_path: Path, timeout: int = 90) -> str:
    """Stream `url` to `target_path` atomically with exponential backoff; return the SHA-256."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(f"{target_path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            hasher = hashlib.sha256()
            with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with open(temp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            hasher.update(chunk)
            _reject_unexpected_html(temp_path, target_path)
            if target_path.exists():
                os.chmod(target_path, stat.S_IRUSR | stat.S_IWUSR)
            os.replace(temp_path, target_path)
            os.chmod(target_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            time.sleep(0.5)  # stay polite between consecutive requests
            return hasher.hexdigest()
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            temp_path.unlink(missing_ok=True)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                break  # a missing file will not appear on retry
            if attempt < MAX_ATTEMPTS - 1:
                wait = 2.0 ** (attempt + 1)
                print(f"  Attempt {attempt + 1} failed for {url}: {exc}; retrying in {wait:.0f} s")
                time.sleep(wait)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def format_size(path: Path) -> str:
    size = path.stat().st_size
    return f"{size / (1024 * 1024):.2f} MB" if size >= 1024 * 1024 else f"{size / 1024:.1f} KB"


# Master inventory of raw data targets
DOWNLOAD_TARGETS = [
    # Station index HTML
    {
        "station": "All Stations (EPA Page)",
        "url": "https://www.epa.gov/radnet/radnet-csv-file-downloads",
        "filename": "radnet_csv_file_downloads.html",
        "notes": "RadNet official CSV downloads index page with all stations, start dates, and ZIP/CSV links",
    },
    # 2026 YTD CSV for Birmingham
    {
        "station": "AL: BIRMINGHAM",
        "url": "https://radnet.epa.gov/cdx-radnet-rest/api/rest/csv/2026/fixed/AL/BIRMINGHAM",
        "filename": "AL_BIRMINGHAM_2026.csv",
        "notes": "2026 YTD hourly near-real-time observations",
    },
    # Historical archives for pilot / candidate stations
    {
        "station": "Birmingham, AL",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/al_birmingham_2025-2007.zip",
        "filename": "al_birmingham_2025-2007.zip",
        "notes": "Complete historical archive 2007-2025 (19 annual CSV files)",
    },
    {
        "station": "Washington, DC",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/dc_washington_2025-2006.zip",
        "filename": "dc_washington_2025-2006.zip",
        "notes": "Historical archive 2006-2025 (20 annual CSVs)",
    },
    {
        "station": "San Diego, CA",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/ca_san_diego_2025-2006.zip",
        "filename": "ca_san_diego_2025-2006.zip",
        "notes": "Historical archive 2006-2025 (20 annual CSVs)",
    },
    {
        "station": "Dallas, TX",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/tx_dallas_2025-2007.zip",
        "filename": "tx_dallas_2025-2007.zip",
        "notes": "Historical archive 2007-2025 (19 annual CSVs)",
    },
    {
        "station": "Tampa, FL",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/fl_tampa_2025-2008.zip",
        "filename": "fl_tampa_2025-2008.zip",
        "notes": "Historical archive 2008-2025 (18 annual CSVs)",
    },
    {
        "station": "Montgomery, AL",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/al_montgomery_2025-2006.zip",
        "filename": "al_montgomery_2025-2006.zip",
        "notes": "Historical archive 2006-2025 (20 annual CSVs)",
    },
    {
        "station": "Chicago, IL",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/il_chicago_2025-2006.zip",
        "filename": "il_chicago_2025-2006.zip",
        "notes": "Historical archive 2006-2025 (20 annual CSVs)",
    },
    {
        "station": "Austin, TX",
        "url": "https://www.epa.gov/system/files/other-files/2026-02/tx_austin_2025-2007.zip",
        "filename": "tx_austin_2025-2007.zip",
        "notes": "Historical archive 2007-2025 (19 annual CSVs)",
    },
    # NOAA verification file
    {
        "station": "Birmingham, AL (NOAA KBHM)",
        "url": "https://noaa-global-hourly-pds.s3.amazonaws.com/2024/72228013876.csv",
        "filename": "noaa_kbhm_2024.csv",
        "notes": "NOAA NCEI Global-Hourly 2024 for KBHM (72228013876)",
    },
]


def update_manifest(filename: str, sha256_hash: str):
    manifest_path = Path("data/raw/MANIFEST.sha256")
    manifest = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    manifest[parts[1]] = parts[0]

    manifest[filename] = sha256_hash
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# SHA256 Manifest of Raw Downloaded Files\n")
        for fn in sorted(manifest.keys()):
            f.write(f"{manifest[fn]}  {fn}\n")


def log_download(station: str, url: str, filename: str, file_hash: str, file_size_str: str, notes: str):
    log_file = Path("data/raw/DATA_LOG.md")
    today = datetime.now().strftime("%Y-%m-%d")
    short_hash = f"{file_hash[:8]}..."
    entry = f"| {today} | {station} | {url} | {filename} | {short_hash} ({file_size_str}) | {notes} |\n"

    if log_file.exists():
        content = log_file.read_text(encoding="utf-8")
        if filename in content:
            return
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(entry)
    else:
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("# Data Download Log\n\nFull SHA256 hashes are recorded in `data/raw/MANIFEST.sha256`.\n\n| Date Retrieved | Station | URL | File Name | SHA256 Prefix (Size) | Notes |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n")
            f.write(entry)


def download_raw_file(station: str, url: str, target_filename: str, notes: str) -> Path:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / target_filename

    if target_path.exists():
        os.chmod(target_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        sha256 = hashlib.sha256(target_path.read_bytes()).hexdigest()
        size_str = format_size(target_path)
        update_manifest(target_filename, sha256)
        log_download(station, url, target_filename, sha256, size_str, notes)
        return target_path

    print(f"Downloading {url} to {target_path}...")
    file_hash = fetch_to_file(url, target_path)
    update_manifest(target_filename, file_hash)
    log_download(station, url, target_filename, file_hash, format_size(target_path), notes)
    return target_path


def download_all_targets():
    for target in DOWNLOAD_TARGETS:
        download_raw_file(target["station"], target["url"], target["filename"], target["notes"])


if __name__ == "__main__":
    download_all_targets()
    print("All raw targets verified, hashed, and logged.")
