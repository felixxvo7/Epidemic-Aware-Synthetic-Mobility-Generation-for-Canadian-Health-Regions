"""
Block 6: Road Travel Times (Edge Attributes)

Computes centroid-to-centroid road travel times for all health region pairs.

Two backends:
    --mode osrm   Local OSRM instance (recommended; accurate, free, fast).
                  Requires Docker; run scripts/setup_osrm.bat first.
    --mode ors    OpenRouteService free API (fallback; 2,000 req/day limit).

The Canada OSM PBF (data/raw/canada-latest.osm.pbf) must already be present
(downloaded by scripts/01_download_raw_data.py).

Outputs:
    data/raw/road_times_raw_seconds.npy
    data/processed/road_time_matrix_hours.npy
    data/processed/road_time_matrix.parquet

Usage:
    python scripts/07_road_travel_times.py --mode setup   # print OSRM instructions
    python scripts/07_road_travel_times.py --mode osrm
    python scripts/07_road_travel_times.py --mode ors --api-key YOUR_KEY
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR       = PROJECT_ROOT / "data" / "raw"

MAX_ROAD_TIME_HOURS = 48.0


# ---------------------------------------------------------------------------
# OSRM helpers
# ---------------------------------------------------------------------------

def _probe_osrm(osrm_url: str) -> bool:
    """Return True if the OSRM server is reachable and returning valid JSON."""
    # Use a lightweight /nearest query rather than a non-standard /health endpoint
    probe_url = f"{osrm_url}/nearest/v1/driving/-75.6972,45.4215"
    try:
        resp = requests.get(probe_url, timeout=10)
        data = resp.json()
        return data.get("code") == "Ok"
    except Exception:
        return False


def _nulls_to_nan(raw) -> np.ndarray:
    """
    Convert an OSRM durations list-of-lists (which may contain Python None for
    unreachable pairs) into a float64 numpy array with NaN for None entries.
    The naive np.array(raw, dtype=float) crashes on None; we go via object first.
    """
    arr = np.array(raw, dtype=object)
    result = np.where(arr == None, np.nan, arr)  # noqa: E711 — intentional identity/value check on object dtype
    return result.astype(float)


def query_osrm_table_chunked(
    coords: list, osrm_url: str = "http://localhost:5000", chunk_size: int = 80
) -> np.ndarray:
    """
    Query OSRM Table service for the full N×N travel-time matrix.
    Handles the practical coordinate-per-request limit by chunking sources.

    Returns:
        (N, N) float64 array in seconds; NaN for unreachable pairs.
    """
    N = len(coords)
    duration_matrix = np.full((N, N), np.nan)
    coord_str = ";".join(f"{lon},{lat}" for lon, lat in coords)

    if N <= chunk_size:
        print(f"  Querying OSRM for {N}×{N} matrix in single request…")
        resp = requests.get(
            f"{osrm_url}/table/v1/driving/{coord_str}",
            params={"annotations": "duration"},
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "Ok":
            raise ValueError(f"OSRM error: {data.get('message', 'unknown')}")
        return _nulls_to_nan(data["durations"])

    print(f"  Querying OSRM for {N}×{N} matrix in chunks of {chunk_size}…")
    for src_start in tqdm(range(0, N, chunk_size), desc="  OSRM chunks"):
        src_end   = min(src_start + chunk_size, N)
        src_param = ";".join(str(i) for i in range(src_start, src_end))

        try:
            resp = requests.get(
                f"{osrm_url}/table/v1/driving/{coord_str}",
                params={"annotations": "duration", "sources": src_param},
                timeout=600,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") != "Ok":
                print(f"    [WARN] OSRM error chunk {src_start}-{src_end}: {data.get('message')}")
                continue
            duration_matrix[src_start:src_end, :] = _nulls_to_nan(data["durations"])
        except requests.exceptions.RequestException as e:
            print(f"    [WARN] Request failed chunk {src_start}-{src_end}: {e}")

        time.sleep(0.05)

    return duration_matrix


# ---------------------------------------------------------------------------
# ORS helper
# ---------------------------------------------------------------------------

def query_ors_matrix(coords: list, api_key: str, chunk_size: int = 50) -> np.ndarray:
    """
    Query OpenRouteService Matrix API in chunks.
    Free tier: 2,000 requests/day, ≤50 locations per request.

    Returns:
        (N, N) float64 array in seconds.
    """
    N = len(coords)
    duration_matrix = np.full((N, N), np.nan)

    n_src_chunks = math.ceil(N / chunk_size)
    n_total_req  = n_src_chunks * n_src_chunks
    print(f"  Querying ORS for {N}×{N} matrix in chunks of {chunk_size}…")
    print(f"  Estimated requests: ~{n_total_req} (free tier: 2,000/day)")

    headers = {"Authorization": api_key, "Content-Type": "application/json"}
    url = "https://api.openrouteservice.org/v2/matrix/driving-car"

    for src_start in tqdm(range(0, N, chunk_size), desc="  ORS source chunks"):
        src_end   = min(src_start + chunk_size, N)
        src_coords = coords[src_start:src_end]

        for dst_start in range(0, N, chunk_size):
            dst_end   = min(dst_start + chunk_size, N)
            dst_coords = coords[dst_start:dst_end]

            all_coords = src_coords + dst_coords
            n_src = len(src_coords)
            n_dst = len(dst_coords)

            body = {
                "locations":    [[lon, lat] for lon, lat in all_coords],
                "sources":      list(range(n_src)),
                "destinations": list(range(n_src, n_src + n_dst)),
                "metrics":      ["duration"],
            }

            try:
                resp = requests.post(url, json=body, headers=headers, timeout=120)
                resp.raise_for_status()
                chunk = np.array(resp.json()["durations"], dtype=float)
                duration_matrix[src_start:src_end, dst_start:dst_end] = chunk
            except requests.exceptions.RequestException as e:
                print(f"    [WARN] ORS request failed: {e}")

            time.sleep(1.5)  # ~40 req/min on free tier

    return duration_matrix


# ---------------------------------------------------------------------------
# Setup instructions
# ---------------------------------------------------------------------------

def print_osrm_setup_instructions():
    raw = str(RAW_DIR).replace("\\", "/")
    print(f"""
================================================================================
OSRM Local Setup Instructions (Docker)
================================================================================

1. INSTALL DOCKER DESKTOP
   https://www.docker.com/products/docker-desktop
   Ensure Docker is running before proceeding.

2. CANADA OSM DATA
   Already downloaded: data/raw/canada-latest.osm.pbf  (~1.4 GB present)

3. PRE-PROCESS (run once; takes ~30–60 minutes)

   # Extract
   docker run -t -v "{raw}:/data" ghcr.io/project-osrm/osrm-backend \\
       osrm-extract -p /opt/car.lua /data/canada-latest.osm.pbf

   # Partition
   docker run -t -v "{raw}:/data" ghcr.io/project-osrm/osrm-backend \\
       osrm-partition /data/canada-latest.osrm

   # Customise
   docker run -t -v "{raw}:/data" ghcr.io/project-osrm/osrm-backend \\
       osrm-customize /data/canada-latest.osrm

4. START SERVER
   docker run -t -d -p 5000:5000 --name osrm-canada \\
       -v "{raw}:/data" ghcr.io/project-osrm/osrm-backend \\
       osrm-routed --algorithm mld /data/canada-latest.osrm

5. TEST (Ottawa → Toronto, expect ~4.5 h / ~16,200 s)
   curl "http://localhost:5000/nearest/v1/driving/-75.6972,45.4215"

6. RUN THIS SCRIPT
   python scripts/07_road_travel_times.py --mode osrm

   Or use the batch script (Windows):
   scripts\\setup_osrm.bat

================================================================================
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Block 6: compute road travel times between health region centroids"
    )
    parser.add_argument(
        "--mode", choices=["osrm", "ors", "setup"], default="setup",
        help="'osrm' for local OSRM, 'ors' for OpenRouteService API, 'setup' for instructions",
    )
    parser.add_argument("--osrm-url", default="http://localhost:5000")
    parser.add_argument("--api-key",  default=None, help="ORS API key (--mode ors only)")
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
    N     = len(nodes)
    print(f"Loaded {N} nodes from {nodes_path}")

    coords = list(zip(nodes["centroid_lon"].values, nodes["centroid_lat"].values))

    # ── Query ──
    print(f"\nComputing {N}×{N} = {N*N:,} road travel times…")

    if args.mode == "osrm":
        if not _probe_osrm(args.osrm_url):
            print(f"[ERROR] Cannot reach OSRM at {args.osrm_url}")
            print("  Run: python scripts/07_road_travel_times.py --mode setup")
            sys.exit(1)
        print(f"  OSRM server at {args.osrm_url} is reachable")
        duration_matrix = query_osrm_table_chunked(coords, args.osrm_url)

    elif args.mode == "ors":
        if not args.api_key:
            print("[ERROR] --api-key required for ORS mode")
            sys.exit(1)
        duration_matrix = query_ors_matrix(coords, args.api_key)

    # ── Post-process ──
    print("\nPost-processing…")

    time_matrix_hours = duration_matrix / 3600.0

    disconnected = np.isnan(time_matrix_hours) | (time_matrix_hours > MAX_ROAD_TIME_HOURS)
    n_disconnected = int(disconnected.sum()) - N   # exclude diagonal
    n_total = N * (N - 1)
    print(f"  Disconnected pairs: {n_disconnected:,} / {n_total:,} "
          f"({100 * n_disconnected / n_total:.1f}%)")

    # Save raw (seconds)
    raw_path = RAW_DIR / "road_times_raw_seconds.npy"
    np.save(raw_path, duration_matrix)
    print(f"  Saved raw durations to {raw_path}")

    # Processed matrix: NaN for disconnected, 0 on diagonal
    time_matrix_hours[disconnected] = np.nan
    np.fill_diagonal(time_matrix_hours, 0.0)

    proc_path = PROCESSED_DIR / "road_time_matrix_hours.npy"
    np.save(proc_path, time_matrix_hours)
    print(f"  Saved processed matrix (hours) to {proc_path}")

    # Long-form parquet
    rows = [
        {
            "origin_node_id":  i,
            "dest_node_id":    j,
            "origin_hr_uid":   nodes.iloc[i]["hr_uid"],
            "dest_hr_uid":     nodes.iloc[j]["hr_uid"],
            "road_time_hours": time_matrix_hours[i, j],
            "is_connected":    not np.isnan(time_matrix_hours[i, j]),
        }
        for i in range(N)
        for j in range(N)
        if i != j
    ]
    df_road = pd.DataFrame(rows)
    parquet_path = PROCESSED_DIR / "road_time_matrix.parquet"
    df_road.to_parquet(parquet_path, index=False)
    print(f"  Saved long-form parquet to {parquet_path}")

    # ── Validation ──
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    known_routes = {
        "Toronto-Ottawa":    ("Toronto",  "Ottawa",  4.0,  6.0),
        "Vancouver-Calgary": ("Vancouver", "Calgary", 9.0, 12.0),
        "Montreal-Quebec":   ("Montr",    "Québec",  2.5,  4.0),
    }

    for label, (orig, dest, lo, hi) in known_routes.items():
        o_match = nodes[nodes["region_name"].str.contains(orig, case=False, na=False)]
        d_match = nodes[nodes["region_name"].str.contains(dest, case=False, na=False)]
        if len(o_match) and len(d_match):
            i = int(o_match.iloc[0]["node_id"])
            j = int(d_match.iloc[0]["node_id"])
            t = time_matrix_hours[i, j]
            if np.isnan(t):
                print(f"  [FAIL] {label}: DISCONNECTED (expected {lo}–{hi} h)")
            elif lo <= t <= hi:
                print(f"  [OK]   {label}: {t:.1f} h (expected {lo}–{hi} h)")
            else:
                print(f"  [WARN] {label}: {t:.1f} h (expected {lo}–{hi} h)")
        else:
            print(f"  [INFO] {label}: region names not found in node list")

    print("\n" + "=" * 70)
    print("Block 6 complete!")
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"  - {raw_path}")
    print(f"  - {proc_path}")
    print(f"  - {parquet_path}")


if __name__ == "__main__":
    main()
