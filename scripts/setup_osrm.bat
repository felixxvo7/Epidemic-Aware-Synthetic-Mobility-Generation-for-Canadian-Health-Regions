@echo off
REM ============================================================================
REM OSRM Setup Script for Canada
REM 
REM Prerequisites: Docker Desktop must be installed and running
REM 
REM This script:
REM   1. Downloads the Canada OSM extract from Geofabrik (~2-3 GB)
REM   2. Pre-processes it for OSRM routing (extract, partition, customise)
REM   3. Starts the OSRM routing server on port 5000
REM
REM Estimated time: 1-2 hours total (download + processing)
REM ============================================================================

set RAW_DIR=%~dp0..\data\raw
echo.
echo ============================================================
echo OSRM Setup for Canada - Road Travel Time Computation
echo ============================================================
echo.
echo Target directory: %RAW_DIR%
echo.

REM ── Step 1: Download Canada OSM data ──
echo [1/5] Downloading Canada OSM extract from Geofabrik...
if exist "%RAW_DIR%\canada-latest.osm.pbf" (
    echo   [SKIP] canada-latest.osm.pbf already exists
) else (
    echo   This is ~2-3 GB, may take 10-30 minutes...
    curl -L -o "%RAW_DIR%\canada-latest.osm.pbf" https://download.geofabrik.de/north-america/canada-latest.osm.pbf
    if errorlevel 1 (
        echo   [ERROR] Download failed!
        exit /b 1
    )
    echo   [OK] Download complete
)

REM Convert Windows path to Docker-compatible format
set DOCKER_RAW_DIR=%RAW_DIR:\=/%
REM Remove drive letter colon for Docker volume
set DOCKER_RAW_DIR=/%DOCKER_RAW_DIR::=%

echo.
echo [2/5] OSRM Extract (processing road network)...
echo   This may take 15-30 minutes...
docker run -t -v "%RAW_DIR%:/data" ghcr.io/project-osrm/osrm-backend osrm-extract -p /opt/car.lua /data/canada-latest.osm.pbf
if errorlevel 1 (
    echo   [ERROR] Extract failed! Is Docker running?
    exit /b 1
)

echo.
echo [3/5] OSRM Partition...
docker run -t -v "%RAW_DIR%:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/canada-latest.osrm
if errorlevel 1 (
    echo   [ERROR] Partition failed!
    exit /b 1
)

echo.
echo [4/5] OSRM Customise...
docker run -t -v "%RAW_DIR%:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/canada-latest.osrm
if errorlevel 1 (
    echo   [ERROR] Customise failed!
    exit /b 1
)

echo.
echo [5/5] Starting OSRM server on port 5000...
docker run -t -d -p 5000:5000 --name osrm-canada -v "%RAW_DIR%:/data" ghcr.io/project-osrm/osrm-backend osrm-routed --algorithm mld /data/canada-latest.osrm
if errorlevel 1 (
    echo   [ERROR] Failed to start server. Is port 5000 already in use?
    echo   Try: docker rm osrm-canada
    exit /b 1
)

echo.
echo ============================================================
echo OSRM Setup Complete!
echo ============================================================
echo.
echo Server running at: http://localhost:5000
echo Test with: curl "http://localhost:5000/route/v1/driving/-75.6972,45.4215;-79.3832,43.6532?overview=false"
echo.
echo To compute travel times, run:
echo   .venv\Scripts\python.exe scripts\07_road_travel_times.py --mode osrm
echo.
echo To stop the server later:
echo   docker stop osrm-canada
echo   docker rm osrm-canada
