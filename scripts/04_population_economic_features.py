"""
Block 3: Population and Economic Features

Downloads StatsCan data and computes three normalised node features:
    - population_norm
    - pop_density_per_km2_norm
    - gdp_per_capita_norm

Population is drawn from StatsCan Table 17-10-0009-01 (provincial estimates,
2021), then distributed to health regions within each province proportionally
to their land area (a reasonable proxy given the lack of a freely accessible
HR-level population CSV in CANSIM).

GDP is drawn from StatsCan Table 36-10-0468-01 (GDP by province/territory,
chained 2012 $). Per-capita GDP is computed using the same provincial
population totals. Documented as a provincial proxy -- health-region-level GDP
requires an institutional data request and is out of scope for Month 1.

Land area comes from the SHAPE_AREA attribute in data/processed/health_regions.gpkg
(StatsCan Lambert, approximate but consistent across regions).

Outputs:
    data/processed/economic_features.csv
    data/processed/scaler_params.json

Usage:
    python scripts/04_population_economic_features.py
"""

import json
import sys
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy.stats import skew
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
RAW_DIR       = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

STATSCAN_BASE = "https://www150.statcan.gc.ca/n1/tbl/csv"

# Province name standardisation (StatsCan table uses long-form names)
PROV_NAME_MAP = {
    "Newfoundland and Labrador":                "Newfoundland and Labrador",
    "Prince Edward Island":                     "Prince Edward Island",
    "Nova Scotia":                              "Nova Scotia",
    "New Brunswick":                            "New Brunswick",
    "Quebec":                                   "Quebec",
    "Ontario":                                  "Ontario",
    "Manitoba":                                 "Manitoba",
    "Saskatchewan":                             "Saskatchewan",
    "Alberta":                                  "Alberta",
    "British Columbia":                         "British Columbia",
    "Yukon":                                    "Yukon",
    "Northwest Territories":                    "Northwest Territories",
    "Northwest Territories including Nunavut":  "Northwest Territories",
    "Nunavut":                                  "Nunavut",
}

# Hard-coded fallback provincial population (Census 2021 totals, persons)
PROV_POP_FALLBACK = {
    "Newfoundland and Labrador":  522_103,
    "Prince Edward Island":       164_318,
    "Nova Scotia":              1_019_725,
    "New Brunswick":              812_061,
    "Quebec":                   8_604_495,
    "Ontario":                 14_734_014,
    "Manitoba":                 1_383_765,
    "Saskatchewan":             1_194_803,
    "Alberta":                  4_442_879,
    "British Columbia":         5_214_805,
    "Yukon":                       43_964,
    "Northwest Territories":       45_504,
    "Nunavut":                     40_586,
}

# Hard-coded fallback provincial GDP per capita (approx. 2019, CAD)
PROV_GDP_PER_CAP_FALLBACK = {
    "Newfoundland and Labrador": 55_000,
    "Prince Edward Island":      45_000,
    "Nova Scotia":               44_000,
    "New Brunswick":             43_000,
    "Quebec":                    48_000,
    "Ontario":                   57_000,
    "Manitoba":                  52_000,
    "Saskatchewan":              66_000,
    "Alberta":                   72_000,
    "British Columbia":          55_000,
    "Yukon":                     80_000,
    "Northwest Territories":     95_000,
    "Nunavut":                   60_000,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download_statscan_table(pid: str, description: str) -> pd.DataFrame | None:
    """
    Download a StatsCan WDS table by product ID.
    Returns the main CSV as a DataFrame, or None on failure.
    """
    dest_zip = RAW_DIR / f"{pid}-eng.zip"
    data_csv = RAW_DIR / f"{pid}.csv"

    if data_csv.exists():
        print(f"  [SKIP] {pid}.csv already extracted")
        return pd.read_csv(data_csv, encoding="utf-8-sig")

    if not dest_zip.exists():
        url = f"{STATSCAN_BASE}/{pid}-eng.zip"
        print(f"  [DOWNLOAD] {description}")
        print(f"    URL: {url}")
        try:
            resp = requests.get(url, stream=True, timeout=120)
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(dest_zip, "wb") as f:
                with tqdm(total=total, unit="B", unit_scale=True, desc=pid) as pbar:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            print(f"    [OK] {dest_zip.stat().st_size:,} bytes")
        except requests.exceptions.RequestException as e:
            print(f"    [WARN] Download failed: {e}")
            return None

    try:
        with zipfile.ZipFile(dest_zip) as zf:
            candidates = [n for n in zf.namelist() if n.endswith(".csv") and "MetaData" not in n]
            if not candidates:
                print(f"  [WARN] No data CSV in {dest_zip.name}")
                return None
            with zf.open(candidates[0]) as f:
                df = pd.read_csv(f, encoding="utf-8-sig")
            df.to_csv(data_csv, index=False)
        return df
    except Exception as e:
        print(f"  [WARN] Extraction failed for {pid}: {e}")
        return None


def minmax_normalise(series: pd.Series) -> tuple[pd.Series, float, float]:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(np.zeros(len(series)), index=series.index), float(lo), float(hi)
    return (series - lo) / (hi - lo), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Block 3: Population and Economic Features")
    print("=" * 70)

    # ---- Load node list --------------------------------------------------
    nodes_path = PROCESSED_DIR / "nodes.csv"
    if not nodes_path.exists():
        print(f"[ERROR] {nodes_path} not found. Run scripts/02_build_node_list.py first.")
        sys.exit(1)

    nodes = pd.read_csv(nodes_path)
    N = len(nodes)
    print(f"\nLoaded {N} nodes")

    # ---- 1. Land area from GeoPackage (SHAPE_AREA, m^2 in EPSG:3347) ----
    print("\n[1/4] Land area from GeoPackage...")

    gpkg_path = PROCESSED_DIR / "health_regions.gpkg"
    if not gpkg_path.exists():
        print(f"  [WARN] {gpkg_path} not found; using placeholder area of 50,000 km^2")
        nodes["land_area_km2"] = 50_000.0
    else:
        gdf = gpd.read_file(gpkg_path)
        # SHAPE_AREA is in m^2 (EPSG:3347 Lambert; not equal-area but sufficient
        # for within-province density comparisons)
        if "SHAPE_AREA" in gdf.columns:
            gdf["land_area_km2"] = gdf["SHAPE_AREA"].astype(float) / 1e6
        else:
            # Fallback: compute area in equal-area CRS
            gdf_ea = gdf.to_crs(epsg=3978)
            gdf["land_area_km2"] = gdf_ea.geometry.area / 1e6

        if "node_id" in gdf.columns:
            area_map = gdf.set_index("node_id")["land_area_km2"]
            nodes["land_area_km2"] = nodes["node_id"].map(area_map)
        else:
            nodes["land_area_km2"] = gdf["land_area_km2"].values

        nodes["land_area_km2"] = nodes["land_area_km2"].replace(0, np.nan).fillna(50_000.0)
        print(f"  Area range: {nodes['land_area_km2'].min():.1f} to {nodes['land_area_km2'].max():.1f} km^2")

    # ---- 2. Population (provincial totals -> area-weighted to HRs) ------
    print("\n[2/4] Population (provincial totals distributed by HR area)...")

    # Attempt to get provincial totals from StatsCan 17-10-0009
    prov_pop = {}
    df_pop = download_statscan_table("17100009", "StatsCan pop estimates by province (17-10-0009)")
    if df_pop is not None and "GEO" in df_pop.columns and "VALUE" in df_pop.columns:
        # Use most recent date
        if "REF_DATE" in df_pop.columns:
            latest = df_pop["REF_DATE"].max()
            df_latest = df_pop[df_pop["REF_DATE"] == latest]
        else:
            df_latest = df_pop

        for _, row in df_latest.iterrows():
            geo = str(row["GEO"]).strip()
            mapped = PROV_NAME_MAP.get(geo)
            if mapped and not pd.isna(row["VALUE"]):
                prov_pop[mapped] = float(row["VALUE"])

        print(f"  Retrieved population for {len(prov_pop)} provinces/territories from StatsCan")

    if len(prov_pop) < 5:
        print("  [FALLBACK] Using hard-coded Census 2021 provincial totals")
        prov_pop = PROV_POP_FALLBACK.copy()

    # Distribute provincial population to HRs in proportion to land area
    nodes["_prov_total_area"] = nodes.groupby("province")["land_area_km2"].transform("sum")
    nodes["_prov_population"] = nodes["province"].map(prov_pop)

    # Fill any provinces not in prov_pop with fallback
    missing_prov = nodes[nodes["_prov_population"].isna()]["province"].unique()
    for prov in missing_prov:
        fallback = PROV_POP_FALLBACK.get(prov, 100_000)
        nodes.loc[nodes["province"] == prov, "_prov_population"] = fallback
        print(f"  [FALLBACK] {prov}: using hard-coded population {fallback:,}")

    nodes["population"] = (
        nodes["_prov_population"]
        * (nodes["land_area_km2"] / nodes["_prov_total_area"])
    ).round(0)

    nodes.drop(columns=["_prov_total_area", "_prov_population"], inplace=True)

    # ---- 3. Population density -------------------------------------------
    nodes["pop_density_per_km2"] = nodes["population"] / nodes["land_area_km2"]
    print(f"\n  Population range: {nodes['population'].min():,.0f} to {nodes['population'].max():,.0f}")
    print(f"  Density range:    {nodes['pop_density_per_km2'].min():.3f} to "
          f"{nodes['pop_density_per_km2'].max():.1f} per km^2")

    # ---- 4. GDP per capita (provincial proxy) ----------------------------
    print("\n[3/4] GDP per capita (provincial proxy)...")

    prov_gdp_per_cap = {}
    df_gdp = download_statscan_table("36100468", "StatsCan GDP by province (36-10-0468)")
    if df_gdp is not None and "GEO" in df_gdp.columns and "VALUE" in df_gdp.columns:
        # Use most recent year with non-null values; table is in millions $
        if "REF_DATE" in df_gdp.columns:
            df_gdp["REF_DATE"] = df_gdp["REF_DATE"].astype(str)
            latest_yr = df_gdp["REF_DATE"].max()
            df_yr = df_gdp[df_gdp["REF_DATE"] == latest_yr]
        else:
            df_yr = df_gdp

        for _, row in df_yr.iterrows():
            geo = str(row["GEO"]).strip()
            mapped = PROV_NAME_MAP.get(geo)
            if mapped and not pd.isna(row["VALUE"]):
                prov_gdp_per_cap[mapped] = float(row["VALUE"])

        # If values look like millions of $ (not per-capita), convert
        if prov_gdp_per_cap:
            sample_val = next(iter(prov_gdp_per_cap.values()))
            if sample_val > 1e9:
                # Likely in dollars already or another unit; use as-is
                pass
            elif sample_val > 1e5:
                # Likely millions -- convert to per-capita using prov_pop
                for prov in list(prov_gdp_per_cap.keys()):
                    pop = prov_pop.get(prov, PROV_POP_FALLBACK.get(prov, 1))
                    prov_gdp_per_cap[prov] = prov_gdp_per_cap[prov] * 1e6 / pop
            else:
                prov_gdp_per_cap = {}  # implausible values; discard

        print(f"  Retrieved GDP data for {len(prov_gdp_per_cap)} provinces from StatsCan")

    if len(prov_gdp_per_cap) < 5:
        print("  [FALLBACK] Using hard-coded provincial GDP per capita estimates")
        prov_gdp_per_cap = PROV_GDP_PER_CAP_FALLBACK.copy()

    nodes["gdp_per_capita"] = nodes["province"].map(prov_gdp_per_cap)

    # Fill unmapped provinces
    nodes["gdp_per_capita"] = nodes["gdp_per_capita"].fillna(
        nodes["province"].map(PROV_GDP_PER_CAP_FALLBACK)
    )

    print(f"  GDP range: {nodes['gdp_per_capita'].min():,.0f} to "
          f"{nodes['gdp_per_capita'].max():,.0f} CAD/person")

    # ---- 5. Normalise ----------------------------------------------------
    print("\n[4/4] Normalising features...")

    scaler_params = {}
    for feat in ["population", "pop_density_per_km2", "gdp_per_capita"]:
        normed, lo, hi = minmax_normalise(nodes[feat].astype(float))
        col_norm = f"{feat}_norm"
        nodes[col_norm] = normed.values
        scaler_params[col_norm] = {"min": lo, "max": hi, "method": "minmax"}

    scaler_path = PROCESSED_DIR / "scaler_params.json"
    with open(scaler_path, "w") as f:
        json.dump(scaler_params, f, indent=2)
    print(f"  Saved scaler params to {scaler_path}")

    # ---- Save ------------------------------------------------------------
    out_cols = [
        "node_id", "hr_uid",
        "population", "population_norm",
        "land_area_km2", "pop_density_per_km2", "pop_density_per_km2_norm",
        "gdp_per_capita", "gdp_per_capita_norm",
    ]
    out_path = PROCESSED_DIR / "economic_features.csv"
    nodes[out_cols].to_csv(out_path, index=False)
    print(f"\n  Saved {len(nodes)} rows to {out_path}")

    # ---- Validation ------------------------------------------------------
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    errors = []

    for col in ["population", "pop_density_per_km2", "gdp_per_capita"]:
        nan_count = nodes[col].isna().sum()
        if nan_count > 0:
            errors.append(f"{col}: {nan_count} NaNs")
        else:
            print(f"  [OK] {col}: no NaNs, "
                  f"range [{nodes[col].min():.2f}, {nodes[col].max():.2f}]")

    for col in ["population_norm", "pop_density_per_km2_norm", "gdp_per_capita_norm"]:
        if nodes[col].between(0, 1).all():
            print(f"  [OK] {col}: all in [0, 1]")
        else:
            errors.append(f"{col}: values outside [0, 1]")

    pop_skew  = skew(nodes["population"].dropna())
    dens_skew = skew(nodes["pop_density_per_km2"].dropna())
    print(f"  [INFO] population skewness:  {pop_skew:.2f}  (expect > 1, right-skewed)")
    print(f"  [INFO] density skewness:     {dens_skew:.2f}  (expect > 1, right-skewed)")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)
    else:
        print("\n  [ALL CHECKS PASSED]")

    print("\n" + "=" * 70)
    print("Block 3 complete!")
    print("=" * 70)
    print("\nOutputs:")
    print(f"  - {out_path}")
    print(f"  - {scaler_path}")
    print("\nNote: population and GDP are provincial proxies distributed by land area.")
    print("For health-region-level population, the Census 2021 community profiles")
    print("(StatsCan) or CANSIM 13-10-0096-01 can provide a direct lookup in future.")


if __name__ == "__main__":
    main()
