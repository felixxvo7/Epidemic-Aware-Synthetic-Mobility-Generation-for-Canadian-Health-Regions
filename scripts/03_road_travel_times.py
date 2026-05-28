"""
Block 6 Prep: OSRM Setup and Road Travel Time Computation

This script handles:
    1. Instructions for setting up a local OSRM instance with Canada data
    2. Computing centroid-to-centroid road travel times for all health region pairs
    3. Fallback to OpenRouteService API if OSRM is not available

Prerequisites:
    - Docker installed (for OSRM backend)
    - data/processed/nodes.csv (from Block 2)

Usage:
    # Step 1: Set up OSRM (see setup_osrm() instructions)
    # Step 2: Run this script
    python scripts/03_road_travel_times.py --mode osrm
    # OR with OpenRouteService API:
    python scripts/03_road_travel_times.py --mode ors --api-key YOUR_KEY
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Maximum road time threshold (hours) — beyond this, mark as disconnected
MAX_ROAD_TIME_HOURS = 48.0


def print_osrm_setup_instructions():
    """Print step-by-step instructions for setting up a local OSRM instance."""
    instructions = """
================================================================================
OSRM Local Setup Instructions (Docker)
================================================================================

1. INSTALL DOCKER
   - Windows: Install Docker Desktop from https://www.docker.com/products/docker-desktop
   - Make sure Docker is running before proceeding.

2. DOWNLOAD CANADA OSM DATA
   Open PowerShell and run:

   cd "{raw_dir}"
   curl -L -o canada-latest.osm.pbf https://download.geofabrik.de/north-america/canada-latest.osm.pbf

   NOTE: This file is ~2-3 GB. Download may take 10-30 minutes.

3. PRE-PROCESS THE OSM DATA (run these in order)

   # Extract
   docker run -t -v "{raw_dir}:/data" ghcr.io/project-osrm/osrm-backend osrm-extract -p /opt/car.lua /data/canada-latest.osm.pbf

   # Partition
   docker run -t -v "{raw_dir}:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/canada-latest.osrm

   # Customise
   docker run -t -v "{raw_dir}:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/canada-latest.osrm

   NOTE: These steps may take 30-60 minutes total. Let them run.

4. START THE OSRM SERVER

   docker run -t -d -p 5000:5000 -v "{raw_dir}:/data" ghcr.io/project-osrm/osrm-backend osrm-routed --algorithm mld /data/canada-latest.osrm

5. TEST IT

   curl "http://localhost:5000/route/v1/driving/-75.6972,45.4215;-79.3832,43.6532?overview=false"

   This should return a JSON response with route duration for Ottawa -> Toronto.

6. RUN THIS SCRIPT

   python scripts/03_road_travel_times.py --mode osrm

================================================================================
""".format(
        raw_dir=str(RAW_DIR).replace("\\", "/")
    )
    print(instructions)


def query_osrm_table(coords: list, osrm_url: str = "http://localhost:5000") -> dict:
    """
    Query OSRM Table service for a batch of coordinates.

    The Table service computes duration matrices efficiently.
    OSRM limits table queries to ~100 coordinates per request.

    Parameters:
        coords: list of (lon, lat) tuples
        osrm_url: base URL of the OSRM instance

    Returns:
        dict with 'durations' (N x N matrix in seconds) and 'sources'/'destinations'
    """
    # Format coordinates as "lon,lat;lon,lat;..."
    coord_str = ";".join(f"{lon},{lat}" for lon, lat in coords)
    url = f"{osrm_url}/table/v1/driving/{coord_str}"
    params = {"annotations": "duration"}

    response = requests.get(url, params=params, timeout=300)
    response.raise_for_status()

    data = response.json()
    if data.get("code") != "Ok":
        raise ValueError(f"OSRM error: {data.get('message', 'unknown')}")

    return data


def query_osrm_table_chunked(
    coords: list, osrm_url: str = "http://localhost:5000", chunk_size: int = 80
) -> np.ndarray:
    """
    Query OSRM for the full N x N travel time matrix, handling the
    per-request coordinate limit by chunking.

    Returns:
        duration_matrix: (N, N) numpy array in seconds, NaN for unreachable pairs
    """
    N = len(coords)
    duration_matrix = np.full((N, N), np.nan)

    # If N is small enough, do it in one call
    if N <= chunk_size:
        print(f"  Querying OSRM for {N}x{N} matrix in single request...")
        data = query_osrm_table(coords, osrm_url)
        durations = np.array(data["durations"])
        # OSRM returns null for unreachable pairs
        durations = np.where(durations is None, np.nan, durations).astype(float)
        return durations

    # Otherwise, use sources/destinations approach with chunking
    # Format all coordinates for the URL
    coord_str = ";".join(f"{lon},{lat}" for lon, lat in coords)

    print(f"  Querying OSRM for {N}x{N} matrix in chunks of {chunk_size}...")

    # We'll query rows in chunks (sources) against all destinations
    for src_start in tqdm(range(0, N, chunk_size), desc="  OSRM chunks"):
        src_end = min(src_start + chunk_size, N)
        src_indices = list(range(src_start, src_end))

        # Build the URL with sources parameter
        src_param = ";".join(str(i) for i in src_indices)
        url = f"{osrm_url}/table/v1/driving/{coord_str}"
        params = {
            "annotations": "duration",
            "sources": src_param,
        }

        try:
            response = requests.get(url, params=params, timeout=600)
            response.raise_for_status()
            data = response.json()

            if data.get("code") != "Ok":
                print(f"    [WARN] OSRM error for chunk {src_start}-{src_end}: {data.get('message')}")
                continue

            chunk_durations = np.array(data["durations"], dtype=float)
            # Replace None with NaN
            chunk_durations = np.where(chunk_durations == None, np.nan, chunk_durations)
            duration_matrix[src_start:src_end, :] = chunk_durations

        except requests.exceptions.RequestException as e:
            print(f"    [WARN] Request failed for chunk {src_start}-{src_end}: {e}")
            continue

        # Small delay to be nice to the local server
        time.sleep(0.1)

    return duration_matrix


def query_ors_matrix(
    coords: list, api_key: str, chunk_size: int = 50
) -> np.ndarray:
    """
    Query OpenRouteService Matrix API for travel times.
    Free tier: 2,000 requests/day, 50 coordinates per request.

    Returns:
        duration_matrix: (N, N) numpy array in seconds
    """
    N = len(coords)
    duration_matrix = np.full((N, N), np.nan)

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }
    url = "https://api.openrouteservice.org/v2/matrix/driving-car"

    print(f"  Querying ORS for {N}x{N} matrix in chunks of {chunk_size}...")
    print(f"  WARNING: Free tier is limited to 2,000 requests/day.")
    print(f"  This will require ~{(N // chunk_size + 1) * (N // chunk_size + 1)} requests.")

    for src_start in tqdm(range(0, N, chunk_size), desc="  ORS source chunks"):
        src_end = min(src_start + chunk_size, N)
        src_coords = coords[src_start:src_end]

        for dst_start in range(0, N, chunk_size):
            dst_end = min(dst_start + chunk_size, N)
            dst_coords = coords[dst_start:dst_end]

            # Combine source and destination coordinates
            all_coords = src_coords + dst_coords
            n_src = len(src_coords)
            n_dst = len(dst_coords)

            body = {
                "locations": [[lon, lat] for lon, lat in all_coords],
                "sources": list(range(n_src)),
                "destinations": list(range(n_src, n_src + n_dst)),
                "metrics": ["duration"],
            }

            try:
                response = requests.post(url, json=body, headers=headers, timeout=120)
                response.raise_for_status()
                data = response.json()

                chunk_durations = np.array(data["durations"], dtype=float)
                duration_matrix[src_start:src_end, dst_start:dst_end] = chunk_durations

            except requests.exceptions.RequestException as e:
                print(f"    [WARN] ORS request failed: {e}")

            # Respect rate limits (40 requests/minute on free tier)
            time.sleep(1.5)

    return duration_matrix


def main():
    parser = argparse.ArgumentParser(description="Compute road travel times between health region centroids")
    parser.add_argument(
        "--mode",
        choices=["osrm", "ors", "setup"],
        default="setup",
        help="'osrm' for local OSRM, 'ors' for OpenRouteService API, 'setup' to print OSRM setup instructions",
    )
    parser.add_argument("--osrm-url", default="http://localhost:5000", help="OSRM server URL")
    parser.add_argument("--api-key", default=None, help="OpenRouteService API key (for --mode ors)")
    args = parser.parse_args()

    if args.mode == "setup":
        print_osrm_setup_instructions()
        return

    # ── Load nodes ──
    nodes_path = PROCESSED_DIR / "nodes.csv"
    if not nodes_path.exists():
        print(f"[ERROR] {nodes_path} not found. Run scripts/02_build_node_list.py first.")
        sys.exit(1)

    nodes = pd.read_csv(nodes_path)
    N = len(nodes)
    print(f"Loaded {N} nodes from {nodes_path}")

    # Prepare coordinates as (lon, lat) tuples
    coords = list(zip(nodes["centroid_lon"].values, nodes["centroid_lat"].values))

    # ── Query travel times ──
    print(f"\nComputing {N}x{N} = {N*N:,} road travel times...")

    if args.mode == "osrm":
        # Test OSRM connectivity first
        try:
            test_response = requests.get(f"{args.osrm_url}/health", timeout=5)
            print(f"  OSRM server at {args.osrm_url} is reachable")
        except requests.exceptions.ConnectionError:
            print(f"  [ERROR] Cannot connect to OSRM at {args.osrm_url}")
            print(f"  Run: python scripts/03_road_travel_times.py --mode setup")
            sys.exit(1)

        duration_matrix = query_osrm_table_chunked(coords, args.osrm_url)

    elif args.mode == "ors":
        if not args.api_key:
            print("[ERROR] --api-key required for ORS mode")
            sys.exit(1)
        duration_matrix = query_ors_matrix(coords, args.api_key)

    # ── Post-process ──
    print("\nPost-processing...")

    # Convert seconds to hours
    time_matrix_hours = duration_matrix / 3600.0

    # Flag disconnected pairs (> MAX_ROAD_TIME_HOURS or NaN)
    disconnected = np.isnan(time_matrix_hours) | (time_matrix_hours > MAX_ROAD_TIME_HOURS)
    n_disconnected = disconnected.sum() - N  # subtract diagonal
    n_total = N * (N - 1)
    print(f"  Disconnected pairs: {n_disconnected:,} / {n_total:,} ({100*n_disconnected/n_total:.1f}%)")

    # Save raw results
    raw_path = RAW_DIR / "road_times_raw_seconds.npy"
    np.save(raw_path, duration_matrix)
    print(f"  Saved raw durations (seconds) to {raw_path}")

    # Save processed matrix (hours, NaN for disconnected)
    time_matrix_hours[disconnected] = np.nan
    np.fill_diagonal(time_matrix_hours, 0.0)

    processed_path = PROCESSED_DIR / "road_time_matrix_hours.npy"
    np.save(processed_path, time_matrix_hours)
    print(f"  Saved processed matrix (hours) to {processed_path}")

    # Also save as a parquet for easier inspection
    # Create a long-form dataframe
    rows = []
    for i in range(N):
        for j in range(N):
            if i != j:
                rows.append({
                    "origin_node_id": i,
                    "dest_node_id": j,
                    "origin_hr_uid": nodes.iloc[i]["hr_uid"],
                    "dest_hr_uid": nodes.iloc[j]["hr_uid"],
                    "road_time_hours": time_matrix_hours[i, j],
                    "is_connected": not np.isnan(time_matrix_hours[i, j]),
                })
    df_road = pd.DataFrame(rows)
    parquet_path = PROCESSED_DIR / "road_time_matrix.parquet"
    df_road.to_parquet(parquet_path, index=False)
    print(f"  Saved long-form parquet to {parquet_path}")

    # ── Validation ──
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    # Known route checks (approximate expected times)
    known_routes = {
        # (origin_name_contains, dest_name_contains, expected_hours_range)
        "Toronto-Ottawa": ("Toronto", "Ottawa", 4.0, 6.0),
        "Vancouver-Calgary": ("Vancouver", "Calgary", 9.0, 12.0),
        "Montreal-Quebec": ("Montr", "Québec", 2.5, 4.0),
    }

    for label, (orig_substr, dest_substr, min_h, max_h) in known_routes.items():
        orig_matches = nodes[nodes["region_name"].str.contains(orig_substr, case=False, na=False)]
        dest_matches = nodes[nodes["region_name"].str.contains(dest_substr, case=False, na=False)]

        if len(orig_matches) > 0 and len(dest_matches) > 0:
            i = orig_matches.iloc[0]["node_id"]
            j = dest_matches.iloc[0]["node_id"]
            actual = time_matrix_hours[int(i), int(j)]
            if np.isnan(actual):
                print(f"  ✗ {label}: DISCONNECTED (expected {min_h}-{max_h} hours)")
            elif min_h <= actual <= max_h:
                print(f"  ✓ {label}: {actual:.1f} hours (expected {min_h}-{max_h})")
            else:
                print(f"  ? {label}: {actual:.1f} hours (expected {min_h}-{max_h})")
        else:
            print(f"  - {label}: regions not found in node list")

    print("\n" + "=" * 70)
    print("Block 6 complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
