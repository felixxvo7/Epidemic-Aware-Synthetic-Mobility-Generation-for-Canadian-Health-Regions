# Month 1 Specific Plan
## Epidemic-Aware Synthetic Mobility Generation for Canadian Health Regions

Working plan, MSc Data Science thesis. Personal planning document.

**Goal by end of Month 1:** a clean, validated, analysis-ready dataset where every health region node has its full feature vector, every region pair has its road and flight edge attributes, and PHAC COVID-19 case counts are aligned to the same node index. Everything locked before Stage 1 coding begins.

---

## Block 1: Environment and Repository Setup
**Estimated effort: 2 to 3 hours**

Tasks:
- Create project repository with the following structure:

```
/data/raw/          raw downloads, never modified
/data/processed/    cleaned outputs
/notebooks/         EDA notebooks
/src/               reusable modules
/configs/           region lists, parameter files
```

- Set up `requirements.txt` with: geopandas, shapely, pandas, numpy, networkx, openrouteservice, requests, matplotlib, seaborn, scipy, pyarrow.
- Lock Python version and create a virtual environment.
- Write a `README.md` with project description and data sources.

**Checkpoint:** repo pushed, environment reproducible on a fresh clone.

---

## Block 2: Health Region Boundaries and Node List
**Estimated effort: 4 to 6 hours**

Tasks:
- Download StatsCan Health Region 2018 cartographic boundary file (shapefile, EPSG:3347 or 4326).
- Load with GeoPandas, inspect region count (expect roughly 92 to 104 depending on the vintage).
- Compute region centroids in WGS84.
- Assign a clean integer node index 0 to N-1 and a human-readable region name and province code.
- Export the master node list as `nodes.csv` with columns: `node_id, hr_uid, region_name, province, centroid_lat, centroid_lon`.
- Compute the full pairwise great-circle distance matrix. Save as a compressed NumPy array or parquet.

**Checkpoint:** `nodes.csv` exists, centroid map renders correctly with GeoPandas `plot()`, no duplicate or missing region IDs.

---

## Block 3: Population and Economic Features
**Estimated effort: 4 to 5 hours**

Tasks:
- Pull population per health region from StatsCan Census 2021. Use CANSIM Table 17-10-0009-01 or the health region population estimates table.
- Pull land area from the same boundary file to compute `pop_density_per_km2`.
- Pull GDP by census metropolitan area or economic region from StatsCan Table 36-10-0468. Map CMA or economic region to health region using a crosswalk. Where a health region spans multiple CMAs, use a population-weighted average.
- Normalise all three: `population_norm`, `pop_density_norm`, `gdp_per_capita_norm` using min-max or standard scaling. Save the scaler parameters so the same transform applies at inference time.

**Known friction point:** the GDP table is at CMA or economic region level, not health region level. You will need to build or find a crosswalk table. Budget extra time here. StatsCan has a geographic correspondence file (PCCF) that helps.

**Checkpoint:** all three features populated for every node, no NaNs, histograms look reasonable (population right-skewed, density right-skewed, GDP roughly normal or bimodal urban-rural).

---

## Block 4: Hotels and Infrastructure Features
**Estimated effort: 3 to 4 hours**

Tasks:
- Hotels capacity (`hotels_log`): pull from the Canadian Business Counts (StatsCan Table 17-10-0008) filtered to NAICS code 7211 (traveller accommodation). Aggregate to health region. Apply log1p transform.
- Airport class (`airport_class_enc`): download Transport Canada airport registry. Classify airports into 3 or 4 tiers (international, regional, small, none). Map each airport to its health region. Assign the highest-class airport in each region. Encode as integer 0 to 3.
- Highway access (`highway_access_enc`): use OpenStreetMap or Natural Resources Canada highway network. Classify each region as 0 (no highway), 1 (highway access), 2 (major interchange). Can also derive from the road routing step in Block 6.

**Checkpoint:** all three features populated, airport map shows major hubs (Toronto, Montreal, Vancouver, Calgary, Edmonton, Ottawa) classified as international (class 3), smaller cities as regional (class 2).

---

## Block 5: Temporal Features
**Estimated effort: 2 to 3 hours**

Tasks:
- Generate a weekly date index covering your target period (COVID-19 wave 1 is roughly March 2020 to September 2020, but consider extending to wave 2 for robustness).
- Compute `week_sin = sin(2 * pi * week_of_year / 52)` and `week_cos = cos(2 * pi * week_of_year / 52)`.
- Build a Canadian statutory holiday table (federal holidays plus major provincial ones) and flag each week as `is_holiday`.
- Build a school vacation table (Christmas, March break, summer) and flag each week as `is_school_vacation`. Use approximate Canada-wide dates; provincial variation is a minor concern at this stage.
- Export as `temporal_features.csv` with columns: `week_start_date, week_sin, week_cos, is_holiday, is_school_vacation`.

**Checkpoint:** the sinusoid pair completes a full cycle over 52 weeks, holiday and school flags fire on the right weeks.

---

## Block 6: Road Travel Times (Edge Attributes)
**Estimated effort: 6 to 8 hours**

Tasks:
- For all approximately 92 x 91 directed region pairs (roughly 8,372 pairs), compute road travel time centroid to centroid.
- Use OpenRouteService free API (up to 2,000 requests per day on free tier) or set up a local OSRM instance with the Canada OSM extract from Geofabrik.
- Local OSRM is strongly recommended for this volume. Download the Canada PBF file, build the OSRM graph, and run the table service for batch queries.
- Store raw results in `/data/raw/road_times_raw.parquet` and the cleaned matrix in `/data/processed/road_time_matrix.parquet`.
- Flag pairs where the road time is above a reasonable national threshold (say 48 hours) as effectively disconnected. Set their road flow availability to 0.

**Known friction point:** OSRM setup takes 2 to 3 hours the first time. The Canada PBF file is large (roughly 2 to 3 GB). Plan for this.

**Checkpoint:** road time matrix has no NaN for connected pairs, travel times for known routes (Toronto to Ottawa approximately 4.5 hours, Vancouver to Calgary approximately 10 hours) fall within expected ranges.

---

## Block 7: Flight Connectivity (Edge Attributes)
**Estimated effort: 3 to 4 hours**

Tasks:
- Download OpenFlights routes database (routes.dat, free).
- Filter to Canadian airport pairs where both endpoints are in Canada.
- Map each airport IATA code to its health region node using the airport registry from Block 4.
- Build a binary directed flight availability matrix: 1 if a scheduled route exists between the regions, 0 otherwise.
- For the seasonal modifier, OpenFlights does not have seasonal data. Use a flat availability matrix for now and rely on the temporal features to capture seasonality in the GNN.
- Store as `flight_availability_matrix.parquet`.

**Checkpoint:** major hub-to-hub routes are present (Toronto to Vancouver, Toronto to Calgary, Montreal to Toronto, etc.), remote northern regions show limited or no connectivity.

---

## Block 8: PHAC COVID-19 Case Data
**Estimated effort: 3 to 4 hours**

Tasks:
- Download PHAC COVID-19 case data from the Government of Canada open data portal. The health-region-level file is available as a CSV.
- Filter to the wave 1 period (approximately epidemiological week 10 of 2020 to week 36 of 2020).
- Aggregate daily counts to weekly counts aligned to your temporal index from Block 5.
- Map PHAC health region codes to your node IDs using the `hr_uid` field from Block 2.
- Handle missing weeks (some regions report late or inconsistently): flag but do not impute at this stage.
- Output: `phac_cases_weekly.parquet` with shape (num_weeks, num_regions).

**Checkpoint:** total national case counts per week match published PHAC summary numbers, no region has all-zero counts for the full wave 1 period (some remote regions will have near-zero but not structurally zero).

---

## Block 9: Master Dataset Assembly and EDA
**Estimated effort: 4 to 5 hours**

Tasks:
- Assemble the master node feature matrix: shape (num_regions, num_features). Confirm no NaNs.
- Assemble the edge attribute matrices: road time matrix (N x N), flight availability matrix (N x N), great-circle distance matrix (N x N).
- Merge all temporal features with PHAC case counts into a single panel: shape (num_weeks, num_regions, num_features).
- Run EDA:
  - Histogram of each node feature.
  - Heatmap of road time matrix (should show clear geographic structure).
  - Time series plot of total national weekly cases.
  - Choropleth map of cumulative wave 1 cases per capita by health region.
  - Distribution of pairwise distances (sanity check for gravity model).

**Checkpoint:** EDA notebook renders without errors, choropleth shows urban regions leading the outbreak, no structural anomalies in any feature distribution.

---

## Block 10: Node List Lock and Documentation
**Estimated effort: 2 to 3 hours**

Tasks:
- Finalise the node list. Remove any health regions with incomplete features or missing PHAC case data that cannot be resolved. Document any exclusions.
- Write a data dictionary: one row per feature, describing source, units, transform applied, and known limitations.
- Commit the full clean dataset to `/data/processed/` and tag it as `v1.0-month1-complete`.
- Write a brief data quality report (1 to 2 pages) summarising: node count, edge count, feature completeness, PHAC coverage, known gaps.

**Checkpoint:** locked node count is confirmed (target: 85 to 95 regions), dataset is fully reproducible from raw downloads plus a single build script.

---

## Effort Summary

| Block | Task | Hours |
|---|---|---|
| 1 | Repo and environment | 2 to 3 |
| 2 | Boundaries and node list | 4 to 6 |
| 3 | Population and economic features | 4 to 5 |
| 4 | Hotels and infrastructure | 3 to 4 |
| 5 | Temporal features | 2 to 3 |
| 6 | Road travel times | 6 to 8 |
| 7 | Flight connectivity | 3 to 4 |
| 8 | PHAC case data | 3 to 4 |
| 9 | Assembly and EDA | 4 to 5 |
| 10 | Lock and document | 2 to 3 |
| **Total** | | **33 to 45 hours** |

This fits comfortably within one full-time month with buffer for unexpected friction.

---

## Top Three Friction Points to Anticipate

**1. GDP to health region crosswalk.** This is the hardest mapping. Budget a full day if the StatsCan geographic correspondence file does not have a clean match. Fallback: use provincial GDP per capita as a rough proxy for regions that cannot be matched.

**2. OSRM local setup.** First-time setup on the Canada extract takes time. Do this on day 1 of Block 6, let it build overnight, and test queries the next morning.

**3. PHAC health region codes.** PHAC has changed region coding between waves. Wave 1 and wave 2 may use different HR UIDs for some provinces, especially Quebec and Ontario. Check the PHAC data dictionary carefully before mapping to your node list.
