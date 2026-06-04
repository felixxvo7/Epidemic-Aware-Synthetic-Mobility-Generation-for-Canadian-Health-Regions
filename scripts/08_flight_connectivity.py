"""
Block 7: Flight Connectivity (Edge Attributes)

Builds a directed binary flight-availability matrix between health regions
from OpenFlights domestic Canada routes (data/raw/routes.dat, airports.dat).

Outputs:
    data/processed/flight_availability_matrix.npy   (N x N, 0/1)
    data/processed/flight_availability_matrix.parquet  (long form)

Usage:
    python scripts/08_flight_connectivity.py
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MAJOR_HUB_ROUTES = [
    ("YYZ", "YVR"),
    ("YYZ", "YYC"),
    ("YUL", "YYZ"),
]


def haversine_dist(lat1: float, lon1: float, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    R = 6371.0
    lat1_r = np.radians(lat1)
    lats2_r = np.radians(lats2)
    dlat = lats2_r - lat1_r
    dlon = np.radians(lons2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lats2_r) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def map_airports_to_nodes(nodes: pd.DataFrame, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return airports with node_id (spatial join + nearest-centroid fallback)."""
    airports_path = RAW_DIR / "airports.dat"
    if not airports_path.exists():
        raise FileNotFoundError(f"{airports_path} not found. Run scripts/01_download_raw_data.py first.")

    airports = pd.read_csv(
        airports_path,
        header=None,
        names=[
            "id", "name", "city", "country", "iata", "icao", "lat", "lon",
            "alt", "tz", "dst", "tz_name", "type", "source",
        ],
        na_values=["\\N"],
    )
    ca_ap = airports[
        (airports["country"] == "Canada")
        & airports["iata"].notna()
        & airports["lat"].notna()
        & airports["lon"].notna()
    ].copy()

    ap_gdf = gpd.GeoDataFrame(
        ca_ap,
        geometry=gpd.points_from_xy(ca_ap["lon"], ca_ap["lat"]),
        crs="EPSG:4326",
    )

    hr_uid_col = next(
        (c for c in gdf.columns if c.upper() in ("HR_UID", "HRUID")),
        "hr_uid",
    )
    joined = gpd.sjoin(
        ap_gdf,
        gdf[["node_id", hr_uid_col, "geometry"]],
        how="left",
        predicate="within",
    )

    node_lats = nodes["centroid_lat"].values
    node_lons = nodes["centroid_lon"].values
    for idx in joined[joined["node_id"].isna()].index:
        ap_lat = float(joined.loc[idx, "lat"])
        ap_lon = float(joined.loc[idx, "lon"])
        dists = haversine_dist(ap_lat, ap_lon, node_lats, node_lons)
        joined.loc[idx, "node_id"] = int(nodes.iloc[np.argmin(dists)]["node_id"])

    joined["node_id"] = joined["node_id"].astype(int)
    return joined[["iata", "node_id", "name", "city"]].drop_duplicates(subset=["iata"])


def main():
    print("=" * 70)
    print("Block 7: Flight Connectivity")
    print("=" * 70)

    nodes_path = PROCESSED_DIR / "nodes.csv"
    gpkg_path = PROCESSED_DIR / "health_regions.gpkg"
    routes_path = RAW_DIR / "routes.dat"

    for p in (nodes_path, gpkg_path, routes_path):
        if not p.exists():
            print(f"[ERROR] Missing {p}")
            sys.exit(1)

    nodes = pd.read_csv(nodes_path)
    N = len(nodes)
    gdf = gpd.read_file(gpkg_path)
    print(f"\nLoaded {N} nodes")

    airport_nodes = map_airports_to_nodes(nodes, gdf)
    iata_to_node = airport_nodes.set_index("iata")["node_id"].to_dict()
    ca_iata = set(iata_to_node.keys())
    print(f"  Mapped {len(ca_iata)} Canadian airports to nodes")

    routes = pd.read_csv(
        routes_path,
        header=None,
        names=[
            "airline", "airline_id", "src", "src_id", "dst", "dst_id",
            "codeshare", "stops", "equipment",
        ],
        na_values=["\\N"],
    )

    dom = routes[
        routes["src"].isin(ca_iata) & routes["dst"].isin(ca_iata)
    ].copy()
    print(f"  Domestic Canada route records: {len(dom):,}")

    flight_matrix = np.zeros((N, N), dtype=np.int8)
    for src, dst in zip(dom["src"], dom["dst"]):
        i = iata_to_node.get(src)
        j = iata_to_node.get(dst)
        if i is not None and j is not None and i != j:
            flight_matrix[i, j] = 1

    np.fill_diagonal(flight_matrix, 0)
    n_pairs = int(flight_matrix.sum())
    print(f"  Directed connected pairs: {n_pairs:,}")

    npy_path = PROCESSED_DIR / "flight_availability_matrix.npy"
    np.save(npy_path, flight_matrix)
    print(f"  Saved matrix to {npy_path}")

    rows = [
        {
            "origin_node_id": i,
            "dest_node_id": j,
            "origin_hr_uid": int(nodes.iloc[i]["hr_uid"]),
            "dest_hr_uid": int(nodes.iloc[j]["hr_uid"]),
            "flight_available": int(flight_matrix[i, j]),
        }
        for i in range(N)
        for j in range(N)
        if i != j
    ]
    parquet_path = PROCESSED_DIR / "flight_availability_matrix.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    print(f"  Saved long-form parquet to {parquet_path}")

    # Validation
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    errors = []
    for src_iata, dst_iata in MAJOR_HUB_ROUTES:
        if src_iata not in iata_to_node or dst_iata not in iata_to_node:
            errors.append(f"{src_iata}-{dst_iata}: airport not mapped")
            continue
        i, j = iata_to_node[src_iata], iata_to_node[dst_iata]
        if flight_matrix[i, j] == 1:
            print(f"  [OK]   {src_iata} -> {dst_iata}: connected")
        else:
            errors.append(f"{src_iata} -> {dst_iata}: not connected")

    out_degree = flight_matrix.sum(axis=1)
    n_isolated = int((out_degree == 0).sum())
    print(f"  [INFO] Regions with no outbound flights: {n_isolated}")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)

    print("\n  [ALL CHECKS PASSED]")
    print("\n" + "=" * 70)
    print("Block 7 complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
