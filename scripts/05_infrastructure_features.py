"""
Block 4: Hotels and Infrastructure Features

Computes three node features:
    - hotels_log          : log1p of traveller-accommodation business count
    - airport_class_enc   : 0 (none) / 1 (small) / 2 (regional) / 3 (international)
    - highway_access_enc  : 0 / 1 / 2  -- proxy from population density tier

Hotels: StatsCan Canadian Business Counts (NAICS 7211) would ideally come from
Table 33-10-0235-01, which requires a web scrape or institutional access. As a
transparent proxy we use log1p(population / 5000), which is proportional to
lodging demand. Replace with the actual business counts if access is obtained.

Airport class: derived from Canadian domestic route count in OpenFlights data
already present in data/raw/airports.dat + routes.dat.

Highway access: population density tier proxy (0/1/2). Can be re-derived from
the OSRM road graph once Block 6 runs.

Outputs:
    data/processed/infrastructure_features.csv

Usage:
    python scripts/05_infrastructure_features.py
"""

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
RAW_DIR       = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Airport class thresholds (Canadian domestic route count, one direction)
# Distribution: YVR=125, YYZ=110, YYC=99, YUL=88, YEG=84 -> class 3 (>=50)
#               YWG=69, YZF=58 -> class 3; YOW=51 -> class 3
#               YHZ=46, YQB=42 -> class 2; ...
AIRPORT_TIERS = [
    (50, 3),  # >=50 routes: international / major hub
    (15, 2),  # 15-49 routes: regional
    ( 1, 1),  # 1-14 routes: small
    ( 0, 0),  # 0 routes / no airport: none
]

MAJOR_HUBS = {
    "YYZ": "Toronto",
    "YUL": "Montreal",
    "YVR": "Vancouver",
    "YYC": "Calgary",
    "YEG": "Edmonton",
    "YOW": "Ottawa",
}


def classify_airport(n_routes: int) -> int:
    for threshold, cls in AIRPORT_TIERS:
        if n_routes >= threshold:
            return cls
    return 0


def haversine_dist(lat1: float, lon1: float, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    """Great-circle distances (km) from one point to an array of points."""
    R = 6371.0
    lat1_r = np.radians(lat1)
    lats2_r = np.radians(lats2)
    dlat = lats2_r - lat1_r
    dlon = np.radians(lons2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lats2_r) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def main():
    print("=" * 70)
    print("Block 4: Hotels and Infrastructure Features")
    print("=" * 70)

    # ---- Load dependencies -----------------------------------------------
    nodes_path = PROCESSED_DIR / "nodes.csv"
    if not nodes_path.exists():
        print(f"[ERROR] {nodes_path} not found. Run scripts/02_build_node_list.py first.")
        sys.exit(1)

    nodes = pd.read_csv(nodes_path)
    N = len(nodes)
    print(f"\nLoaded {N} nodes")

    gpkg_path = PROCESSED_DIR / "health_regions.gpkg"
    if not gpkg_path.exists():
        print(f"[ERROR] {gpkg_path} not found. Run scripts/02_build_node_list.py first.")
        sys.exit(1)

    gdf = gpd.read_file(gpkg_path)  # WGS84

    # ---- 1. Hotels (proxy) -----------------------------------------------
    print("\n[1/3] Hotels (population proxy: log1p(pop / 5000))...")
    print("  Note: StatsCan Business Counts (NAICS 7211, Table 33-10-0235-01)")
    print("  requires institutional access. Proxy documented; replace if obtained.")

    econ_path = PROCESSED_DIR / "economic_features.csv"
    if econ_path.exists():
        econ = pd.read_csv(econ_path)
        pop_series = econ.set_index("node_id")["population"].reindex(nodes["node_id"])
    else:
        print("  [WARN] economic_features.csv not found; using uniform proxy")
        pop_series = pd.Series(50_000.0, index=nodes["node_id"])

    hotels_count = (pop_series / 5000).clip(lower=1)
    nodes["hotels_log"] = np.log1p(hotels_count.values)
    print(f"  hotels_log range: [{nodes['hotels_log'].min():.2f}, {nodes['hotels_log'].max():.2f}]")

    # ---- 2. Airport class -----------------------------------------------
    print("\n[2/3] Airport classification from OpenFlights data...")

    airports_path = RAW_DIR / "airports.dat"
    routes_path   = RAW_DIR / "routes.dat"

    if not airports_path.exists() or not routes_path.exists():
        print(f"[ERROR] OpenFlights data not found. Run scripts/01_download_raw_data.py first.")
        sys.exit(1)

    airports = pd.read_csv(
        airports_path, header=None,
        names=["id","name","city","country","iata","icao","lat","lon",
               "alt","tz","dst","tz_name","type","source"],
        na_values=["\\N"],
    )
    routes = pd.read_csv(
        routes_path, header=None,
        names=["airline","airline_id","src","src_id","dst","dst_id",
               "codeshare","stops","equipment"],
        na_values=["\\N"],
    )

    # Canadian airports with valid IATA codes and coordinates
    ca_ap = airports[
        (airports["country"] == "Canada")
        & airports["iata"].notna()
        & airports["lat"].notna()
        & airports["lon"].notna()
    ].copy()
    ca_iata = set(ca_ap["iata"].tolist())

    # Domestic route counts (count each route once in each direction)
    dom = routes[(routes["src"].isin(ca_iata)) & (routes["dst"].isin(ca_iata))]
    rc = (
        pd.concat([dom["src"], dom["dst"]])
        .value_counts()
        .rename("n_routes")
    )
    rc.index.name = "iata"
    rc = rc.reset_index()
    if rc.columns[0] != "iata":  # pandas API variation
        rc.columns = ["iata", "n_routes"]

    ca_ap = ca_ap.merge(rc, on="iata", how="left")
    ca_ap["n_routes"] = ca_ap["n_routes"].fillna(0).astype(int)
    ca_ap["airport_class"] = ca_ap["n_routes"].apply(classify_airport)

    # Spatial join: airport point -> health region polygon
    ap_gdf = gpd.GeoDataFrame(
        ca_ap,
        geometry=gpd.points_from_xy(ca_ap["lon"], ca_ap["lat"]),
        crs="EPSG:4326",
    )

    hr_uid_col = next(
        (c for c in gdf.columns if c.upper() in ("HR_UID", "HRUID")),
        gdf.columns[0],
    )

    joined = gpd.sjoin(
        ap_gdf, gdf[["node_id", hr_uid_col, "geometry"]],
        how="left", predicate="within",
    )

    # For airports that didn't land inside any polygon, assign to nearest centroid
    unmatched_mask = joined["node_id"].isna()
    if unmatched_mask.any():
        node_lats = nodes["centroid_lat"].values
        node_lons = nodes["centroid_lon"].values
        for idx in joined[unmatched_mask].index:
            ap_lat = float(joined.loc[idx, "lat"])
            ap_lon = float(joined.loc[idx, "lon"])
            dists = haversine_dist(ap_lat, ap_lon, node_lats, node_lons)
            nearest_nid = int(nodes.iloc[np.argmin(dists)]["node_id"])
            joined.loc[idx, "node_id"] = nearest_nid

    joined["node_id"] = joined["node_id"].astype(int)

    # Assign highest class in each HR
    best_class = (
        joined.groupby("node_id")["airport_class"]
        .max()
        .reindex(nodes["node_id"])
        .fillna(0)
        .astype(int)
    )
    nodes["airport_class_enc"] = best_class.values

    # Report major hub assignments
    print("\n  Airport class assignments for major hubs:")
    for iata, city in MAJOR_HUBS.items():
        ap_rows = joined[joined["iata"] == iata]
        if len(ap_rows) > 0:
            nid     = int(ap_rows.iloc[0]["node_id"])
            cls     = int(nodes.loc[nodes["node_id"] == nid, "airport_class_enc"].values[0])
            region  = str(nodes.loc[nodes["node_id"] == nid, "region_name"].values[0])
            n_rt    = int(ap_rows.iloc[0]["n_routes"])
            print(f"    {iata} ({city}) -> node {nid} [{region}]: class {cls} ({n_rt} routes)")
        else:
            print(f"    {iata} ({city}): not found in airports data")

    # ---- 3. Highway access (density proxy) --------------------------------
    print("\n[3/3] Highway access (population density proxy)...")

    if econ_path.exists():
        econ = pd.read_csv(econ_path)
        density = econ.set_index("node_id")["pop_density_per_km2"].reindex(nodes["node_id"]).values
    else:
        density = np.ones(N) * 10.0

    def density_to_highway(d: float) -> int:
        if d >= 100:
            return 2  # major interchange (urban core)
        if d >= 1:
            return 1  # highway access
        return 0     # remote / no highway

    nodes["highway_access_enc"] = [density_to_highway(d) for d in density]

    # ---- Save ------------------------------------------------------------
    out_cols = ["node_id", "hr_uid", "hotels_log", "airport_class_enc", "highway_access_enc"]
    out_path = PROCESSED_DIR / "infrastructure_features.csv"
    nodes[out_cols].to_csv(out_path, index=False)
    print(f"\n  Saved {len(nodes)} rows to {out_path}")

    # ---- Validation ------------------------------------------------------
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    errors = []

    for col in ["hotels_log", "airport_class_enc", "highway_access_enc"]:
        nan_count = nodes[col].isna().sum()
        if nan_count > 0:
            errors.append(f"{col}: {nan_count} NaNs")
        else:
            print(f"  [OK] {col}: no NaNs, range [{nodes[col].min():.2f}, {nodes[col].max():.2f}]")

    # Major hubs must be class 3
    hub_fails = []
    for iata, city in MAJOR_HUBS.items():
        ap_rows = joined[joined["iata"] == iata]
        if len(ap_rows) > 0:
            nid = int(ap_rows.iloc[0]["node_id"])
            cls = int(nodes.loc[nodes["node_id"] == nid, "airport_class_enc"].values[0])
            if cls < 3:
                hub_fails.append(f"{city} ({iata}): class {cls}, expected 3")

    if hub_fails:
        errors.extend(hub_fails)
    else:
        print("  [OK] All 6 major hubs classified as international (class 3)")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)
    else:
        print("\n  [ALL CHECKS PASSED]")

    print(f"\n  Airport class distribution:")
    print(nodes["airport_class_enc"].value_counts().sort_index().to_string())
    print(f"\n  Highway access distribution:")
    print(nodes["highway_access_enc"].value_counts().sort_index().to_string())

    print("\n" + "=" * 70)
    print("Block 4 complete!")
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"  - {out_path}")


if __name__ == "__main__":
    main()
