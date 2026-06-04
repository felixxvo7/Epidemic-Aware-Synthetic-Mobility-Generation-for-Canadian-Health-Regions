# OSRM setup using D:\epidemic-mobility-osrm (use when C: is low on space)
# Prerequisites: Docker Desktop running, canada-latest.osm.pbf on D:

$ErrorActionPreference = "Stop"
$WORK = "D:\epidemic-mobility-osrm"
$PBF = "$WORK\canada-latest.osm.pbf"
$OSRM = "$WORK\canada-latest.osrm"
$EXPECTED_BYTES = 6356570534

Write-Host "OSRM setup (work dir: $WORK)"

if (-not (Test-Path $PBF)) {
    Write-Host "Missing $PBF"
    Write-Host "Download: curl.exe -L -o `"$PBF`" https://download.geofabrik.de/north-america/canada-latest.osm.pbf"
    exit 1
}

$size = (Get-Item $PBF).Length
if ($size -ne $EXPECTED_BYTES) {
    Write-Host "[ERROR] PBF size $size != expected $EXPECTED_BYTES (file incomplete/corrupt)"
    exit 1
}
Write-Host "[OK] PBF size verified"

if (-not (Test-Path $OSRM)) {
    Write-Host "[1/3] osrm-extract (15-45 min)..."
    docker run --rm -t -v "${WORK}:/data" ghcr.io/project-osrm/osrm-backend `
        osrm-extract -p /opt/car.lua /data/canada-latest.osm.pbf
    Write-Host "[2/3] osrm-partition..."
    docker run --rm -t -v "${WORK}:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/canada-latest.osrm
    Write-Host "[3/3] osrm-customize..."
    docker run --rm -t -v "${WORK}:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/canada-latest.osrm
} else {
    Write-Host "[SKIP] $OSRM already exists"
}

docker rm -f osrm-canada 2>$null | Out-Null
Write-Host "Starting osrm-canada on port 5000..."
docker run -t -d -p 5000:5000 --name osrm-canada -v "${WORK}:/data" `
    ghcr.io/project-osrm/osrm-backend osrm-routed --algorithm mld /data/canada-latest.osrm

$probe = Invoke-RestMethod -Uri "http://localhost:5000/nearest/v1/driving/-75.6972,45.4215" -TimeoutSec 15
if ($probe.code -ne "Ok") { throw "OSRM probe failed" }
Write-Host "[OK] OSRM server ready at http://localhost:5000"

$root = (Resolve-Path "$PSScriptRoot\..").Path
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "Running Block 6 road travel times..."
& $py (Join-Path $root "scripts\07_road_travel_times.py") --mode osrm
