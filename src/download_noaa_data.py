"""
Downloads NOAA NCEI Global-Hourly observation CSVs for the 5 pilot airport stations
from 2017 through 2025.
Enforces read-only permissions (chmod 444), full SHA-256 hashing in MANIFEST.sha256,
and logging in DATA_LOG.md.
"""

import hashlib
import os
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.download_pilot_data import fetch_to_file, format_size, log_download, update_manifest


NOAA_PILOT_STATIONS = {
    "KBHM": {"station_id": "72228013876", "name": "Birmingham-Shuttlesworth Int'l, AL"},
    "KDCA": {"station_id": "72405013743", "name": "Reagan National, Washington DC"},
    "KSAN": {"station_id": "72290023188", "name": "San Diego Int'l, CA"},
    "KDFW": {"station_id": "72259003927", "name": "Dallas/Fort Worth Int'l, TX"},
    "KTPA": {"station_id": "72211012842", "name": "Tampa Int'l, FL"},
}

YEARS = list(range(2017, 2026))
BASE_URL = "https://noaa-global-hourly-pds.s3.amazonaws.com"


def download_noaa_file(call_sign: str, station_info: dict, year: int) -> Path:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    station_id = station_info["station_id"]
    filename = f"noaa_{call_sign.lower()}_{year}.csv"
    target_path = raw_dir / filename
    url = f"{BASE_URL}/{year}/{station_id}.csv"
    notes = f"NOAA NCEI Global-Hourly {year} for {call_sign} ({station_id})"

    if target_path.exists():
        os.chmod(target_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        sha256 = hashlib.sha256(target_path.read_bytes()).hexdigest()
        size_str = format_size(target_path)
        update_manifest(filename, sha256)
        log_download(station_info["name"], url, filename, sha256, size_str, notes)
        return target_path

    print(f"Downloading {call_sign} {year} from {url}...")
    file_hash = fetch_to_file(url, target_path)
    size_str = format_size(target_path)
    update_manifest(filename, file_hash)
    log_download(station_info["name"], url, filename, file_hash, size_str, notes)
    print(f"Saved {filename} ({size_str})")
    return target_path


def download_all_noaa():
    for call_sign, info in NOAA_PILOT_STATIONS.items():
        print(f"\n=== Processing {call_sign} ({info['name']}) ===")
        for year in YEARS:
            download_noaa_file(call_sign, info, year)


if __name__ == "__main__":
    download_all_noaa()
    print("\nAll NOAA pilot files downloaded and verified.")
