"""
Download all raw data files required for Month 1.

Data sources:
    1. StatsCan Health Region 2018 Cartographic Boundary File (ArcGIS shapefile)
    2. OpenFlights routes and airports data
    3. CCODWG COVID-19 Canada time series (health region level)

Usage:
    python scripts/01_download_raw_data.py
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Download URLs
# ---------------------------------------------------------------------------
DOWNLOADS = {
    # ── StatsCan Health Region Boundaries (2018, Cartographic, ArcGIS) ──
    "health_region_boundaries": {
        "url": "https://www150.statcan.gc.ca/pub/82-402-x/2018001/data-donnees/boundary-limites/arcinfo/HR_000b18a-eng.zip",
        "filename": "HR_000b18a-eng.zip",
        "description": "StatsCan Health Region 2018 Cartographic Boundary File (ArcGIS shapefile)",
    },
    # ── OpenFlights: airports ──
    "openflights_airports": {
        "url": "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat",
        "filename": "airports.dat",
        "description": "OpenFlights airports database",
    },
    # ── OpenFlights: routes ──
    "openflights_routes": {
        "url": "https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat",
        "filename": "routes.dat",
        "description": "OpenFlights routes database",
    },
    # ── CCODWG COVID-19 Canada: cases time series by health region ──
    "covid19_cases_hr": {
        "url": "https://raw.githubusercontent.com/ccodwg/Covid19Canada/master/timeseries_hr/cases_timeseries_hr.csv",
        "filename": "cases_timeseries_hr.csv",
        "description": "CCODWG COVID-19 Canada - cases time series by health region",
    },
    # ── CCODWG COVID-19 Canada: mortality time series by health region ──
    "covid19_mortality_hr": {
        "url": "https://raw.githubusercontent.com/ccodwg/Covid19Canada/master/timeseries_hr/mortality_timeseries_hr.csv",
        "filename": "mortality_timeseries_hr.csv",
        "description": "CCODWG COVID-19 Canada - mortality time series by health region",
    },
}


def download_file(url: str, dest: Path, description: str = "") -> bool:
    """Download a file with progress bar. Returns True on success."""
    if dest.exists():
        print(f"  [SKIP] {dest.name} already exists")
        return True

    print(f"  [DOWNLOAD] {description}")
    print(f"    URL: {url}")
    print(f"    -> {dest}")

    try:
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(dest, "wb") as f:
            with tqdm(total=total_size, unit="B", unit_scale=True, desc=dest.name) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

        print(f"    [OK] Downloaded {dest.stat().st_size:,} bytes")
        return True

    except requests.exceptions.RequestException as e:
        print(f"    [ERROR] Failed to download: {e}")
        if dest.exists():
            dest.unlink()
        return False


def extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """Extract a zip file. Returns True on success."""
    print(f"  [EXTRACT] {zip_path.name} -> {extract_to}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_to)
        print(f"    [OK] Extracted {len(list(extract_to.rglob('*')))} files")
        return True
    except zipfile.BadZipFile as e:
        print(f"    [ERROR] Bad zip file: {e}")
        return False


def main():
    print("=" * 70)
    print("Epidemic-Aware Synthetic Mobility Generation")
    print("Data Download Script — Month 1")
    print("=" * 70)
    print(f"\nTarget directory: {RAW_DIR}\n")

    results = {}

    for key, info in DOWNLOADS.items():
        print(f"\n--- {key} ---")
        dest = RAW_DIR / info["filename"]
        success = download_file(info["url"], dest, info["description"])
        results[key] = success

        # Extract zip files
        if success and dest.suffix == ".zip":
            extract_dir = RAW_DIR / dest.stem
            if not extract_dir.exists():
                extract_zip(dest, extract_dir)
            else:
                print(f"  [SKIP] {extract_dir.name}/ already extracted")

    # ── Summary ──
    print("\n" + "=" * 70)
    print("Download Summary")
    print("=" * 70)
    for key, success in results.items():
        status = "[OK]" if success else "[FAIL]"
        print(f"  {status}  {key}")

    failed = [k for k, v in results.items() if not v]
    if failed:
        print(f"\n[WARNING] {len(failed)} download(s) failed. Re-run this script to retry.")
        sys.exit(1)
    else:
        print("\n[SUCCESS] All downloads complete!")


if __name__ == "__main__":
    main()
