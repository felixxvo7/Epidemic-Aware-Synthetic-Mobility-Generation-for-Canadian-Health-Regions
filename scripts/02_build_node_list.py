"""
Block 2: Health Region Boundaries and Node List

Loads the StatsCan Health Region 2018 boundary shapefile, computes centroids,
assigns clean node IDs, and produces:
    - data/processed/nodes.csv
    - data/processed/distance_matrix.npy
    - data/processed/health_regions.gpkg  (GeoPackage for easy re-use)

Usage:
    python scripts/02_build_node_list.py
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union

# Suppress pandas future warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# The shapefile is inside the extracted zip
SHAPEFILE_DIR = RAW_DIR / "HR_000b18a-eng"


def find_shapefile(directory: Path) -> Path:
    """Recursively find the .shp file inside the extracted directory."""
    shp_files = list(directory.rglob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(
            f"No .shp file found in {directory}. "
            "Run scripts/01_download_raw_data.py first."
        )
    if len(shp_files) > 1:
        print(f"  [INFO] Found {len(shp_files)} shapefiles, using: {shp_files[0].name}")
    return shp_files[0]


def haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """
    Compute pairwise great-circle distances (km) using the Haversine formula.

    Parameters:
        lats: 1-D array of latitudes in degrees  (N,)
        lons: 1-D array of longitudes in degrees (N,)

    Returns:
        dist_matrix: (N, N) symmetric matrix of distances in km
    """
    R = 6371.0  # Earth radius in km

    lat_rad = np.radians(lats)
    lon_rad = np.radians(lons)

    # Broadcasting for pairwise differences
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]

    a = np.sin(dlat / 2) ** 2 + (
        np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2) ** 2
    )
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def main():
    print("=" * 70)
    print("Block 2: Health Region Boundaries and Node List")
    print("=" * 70)

    # ── 1. Load shapefile ──
    print("\n[1/5] Loading shapefile...")
    shp_path = find_shapefile(SHAPEFILE_DIR)
    print(f"  Shapefile: {shp_path}")

    gdf = gpd.read_file(shp_path)
    print(f"  Loaded {len(gdf)} features")
    print(f"  CRS: {gdf.crs}")
    print(f"  Columns: {list(gdf.columns)}")

    # ── 2. Inspect and clean columns ──
    print("\n[2/5] Inspecting columns...")
    # StatsCan HR boundary files typically have these columns:
    #   HR_UID (health region unique ID), ENG_LABEL / HRNAME_ENG (English name),
    #   PRNAME (province name), geometry
    # Column names vary between vintages, so we detect them.

    # Print sample to help debug
    print(f"\n  Column names: {list(gdf.columns)}")
    print(f"\n  First 3 rows (non-geometry):")
    print(gdf.drop(columns="geometry").head(3).to_string(index=False))

    # Identify the key columns
    col_map = {}

    # HR_UID — the health region unique identifier
    for candidate in ["HR_UID", "HRUID", "hr_uid", "HRID"]:
        if candidate in gdf.columns:
            col_map["hr_uid"] = candidate
            break
    if "hr_uid" not in col_map:
        # Fallback: look for any column containing 'UID' or 'HR'
        uid_cols = [c for c in gdf.columns if "UID" in c.upper() or c.upper().startswith("HR")]
        if uid_cols:
            col_map["hr_uid"] = uid_cols[0]
        else:
            raise ValueError(f"Cannot find HR_UID column. Available: {list(gdf.columns)}")

    # English region name
    for candidate in ["ENG_LABEL", "ENGNAME", "HRNAME_ENG", "HR_ENAME", "HRENAME"]:
        if candidate in gdf.columns:
            col_map["region_name"] = candidate
            break
    if "region_name" not in col_map:
        name_cols = [c for c in gdf.columns if "ENG" in c.upper() or "NAME" in c.upper() or "LABEL" in c.upper()]
        if name_cols:
            col_map["region_name"] = name_cols[0]
        else:
            col_map["region_name"] = None
            print("  [WARN] No English name column found; will use HR_UID as name")

    # Province name or code
    for candidate in ["PRNAME", "PRENAME", "PRUID", "PR_UID"]:
        if candidate in gdf.columns:
            col_map["province"] = candidate
            break
    if "province" not in col_map:
        prov_cols = [c for c in gdf.columns if "PR" in c.upper()]
        if prov_cols:
            col_map["province"] = prov_cols[0]
        else:
            col_map["province"] = None

    print(f"\n  Detected column mapping: {col_map}")

    # ── 3. Reproject to WGS84 and compute centroids ──
    print("\n[3/5] Computing centroids in WGS84...")

    # Reproject to WGS84 (EPSG:4326) for centroid lat/lon
    gdf_wgs84 = gdf.to_crs(epsg=4326)

    # Use representative_point() instead of centroid to ensure point is inside polygon
    # (some irregular shapes have centroids outside their boundary)
    gdf_wgs84["rep_point"] = gdf_wgs84.geometry.representative_point()
    gdf_wgs84["centroid_lon"] = gdf_wgs84["rep_point"].x
    gdf_wgs84["centroid_lat"] = gdf_wgs84["rep_point"].y

    # ── 4. Build the node list ──
    print("\n[4/5] Building node list...")

    nodes = pd.DataFrame()
    nodes["node_id"] = range(len(gdf_wgs84))
    nodes["hr_uid"] = gdf_wgs84[col_map["hr_uid"]].values

    if col_map.get("region_name"):
        nodes["region_name"] = gdf_wgs84[col_map["region_name"]].values
    else:
        nodes["region_name"] = nodes["hr_uid"].astype(str)

    if col_map.get("province"):
        nodes["province"] = gdf_wgs84[col_map["province"]].values
    else:
        # Derive province from first 2 digits of HR_UID (StatsCan convention)
        prov_lookup = {
            "10": "Newfoundland and Labrador",
            "11": "Prince Edward Island",
            "12": "Nova Scotia",
            "13": "New Brunswick",
            "24": "Quebec",
            "35": "Ontario",
            "46": "Manitoba",
            "47": "Saskatchewan",
            "48": "Alberta",
            "59": "British Columbia",
            "60": "Yukon",
            "61": "Northwest Territories",
            "62": "Nunavut",
        }
        nodes["province"] = nodes["hr_uid"].astype(str).str[:2].map(prov_lookup)

    nodes["centroid_lat"] = gdf_wgs84["centroid_lat"].values
    nodes["centroid_lon"] = gdf_wgs84["centroid_lon"].values

    # Sort by hr_uid for deterministic ordering
    nodes = nodes.sort_values("hr_uid").reset_index(drop=True)
    nodes["node_id"] = range(len(nodes))

    # Save
    nodes_path = PROCESSED_DIR / "nodes.csv"
    nodes.to_csv(nodes_path, index=False)
    print(f"  Saved {len(nodes)} nodes to {nodes_path}")

    # Print summary
    print(f"\n  Node count: {len(nodes)}")
    print(f"  Provinces represented: {nodes['province'].nunique()}")
    province_counts = nodes.groupby("province").size().sort_values(ascending=False)
    print(f"\n  Regions per province:")
    for prov, count in province_counts.items():
        print(f"    {prov}: {count}")

    # ── 5. Compute distance matrix ──
    print("\n[5/5] Computing pairwise great-circle distance matrix...")

    lats = nodes["centroid_lat"].values
    lons = nodes["centroid_lon"].values
    dist_matrix = haversine_matrix(lats, lons)

    # Save
    dist_path = PROCESSED_DIR / "distance_matrix.npy"
    np.save(dist_path, dist_matrix)
    print(f"  Saved {dist_matrix.shape} distance matrix to {dist_path}")
    print(f"  Min distance (non-zero): {dist_matrix[dist_matrix > 0].min():.1f} km")
    print(f"  Max distance: {dist_matrix.max():.1f} km")
    print(f"  Mean distance: {dist_matrix.mean():.1f} km")

    # Save the GeoDataFrame with node_id mapping for later use
    gdf_out = gdf_wgs84.copy()
    # Reorder to match nodes ordering
    gdf_out = gdf_out.sort_values(col_map["hr_uid"]).reset_index(drop=True)
    gdf_out["node_id"] = range(len(gdf_out))
    gpkg_path = PROCESSED_DIR / "health_regions.gpkg"
    gdf_out.drop(columns=["rep_point"]).to_file(gpkg_path, driver="GPKG")
    print(f"  Saved GeoPackage to {gpkg_path}")

    # ── Validation checks ──
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    errors = []

    # Check: no duplicate HR_UIDs
    dupes = nodes["hr_uid"].duplicated().sum()
    if dupes > 0:
        errors.append(f"Found {dupes} duplicate HR_UIDs!")
    else:
        print("  [OK] No duplicate HR_UIDs")

    # Check: no NaN centroids
    nan_centroids = nodes[["centroid_lat", "centroid_lon"]].isna().any(axis=1).sum()
    if nan_centroids > 0:
        errors.append(f"Found {nan_centroids} regions with NaN centroids!")
    else:
        print("  [OK] All centroids populated")

    # Check: centroids within Canada bounding box (roughly lat 41-84, lon -141 to -52)
    out_of_bounds = nodes[
        (nodes["centroid_lat"] < 41)
        | (nodes["centroid_lat"] > 84)
        | (nodes["centroid_lon"] < -141)
        | (nodes["centroid_lon"] > -52)
    ]
    if len(out_of_bounds) > 0:
        errors.append(f"Found {len(out_of_bounds)} centroids outside Canada bounding box!")
    else:
        print("  [OK] All centroids within Canada bounding box")

    # Check: node count in expected range
    if 85 <= len(nodes) <= 120:
        print(f"  [OK] Node count ({len(nodes)}) in expected range [85, 120]")
    else:
        errors.append(f"Node count ({len(nodes)}) outside expected range [85, 120]")

    # Check: distance matrix is symmetric
    if np.allclose(dist_matrix, dist_matrix.T, atol=0.01):
        print("  [OK] Distance matrix is symmetric")
    else:
        errors.append("Distance matrix is not symmetric!")

    # Check: diagonal is zero
    if np.allclose(np.diag(dist_matrix), 0):
        print("  [OK] Distance matrix diagonal is zero")
    else:
        errors.append("Distance matrix diagonal is not zero!")

    if errors:
        print("\n  [ERRORS]")
        for e in errors:
            print(f"    [FAIL] {e}")
        sys.exit(1)
    else:
        print("\n  [ALL CHECKS PASSED]")

    print("\n" + "=" * 70)
    print("Block 2 complete!")
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"  - {nodes_path}")
    print(f"  - {dist_path}")
    print(f"  - {gpkg_path}")


if __name__ == "__main__":
    main()
