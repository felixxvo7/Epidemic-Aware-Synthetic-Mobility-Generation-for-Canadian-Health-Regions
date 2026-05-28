---
editor_options: 
  markdown: 
    wrap: sentence
---

# Full Research Plan

## Epidemic-Aware Synthetic Mobility Generation for Canadian Health Regions

### A Hybrid Gravity-GNN Framework Validated Through Metapopulation Disease Simulation

------------------------------------------------------------------------

## 1. Overview

This project builds a synthetic inter-region mobility generator for Canada and validates it through epidemic simulation.
The core premise is that real mobility data is often unavailable during an outbreak, so modellers fall back on the gravity model.
The thesis asks whether a graph neural network, refining a gravity baseline and coupled with epidemic feedback, produces mobility flows that lead to more accurate epidemic simulations than gravity alone, measured against real PHAC COVID-19 data.

The spatial unit is the set of approximately 92 Canadian health regions defined by the Statistics Canada Health Region 2018 boundaries.
This matches the resolution of the PHAC case data exactly, so no city-to-region aggregation is required.

The pipeline has three stages: a mechanistic gravity baseline, a GNN residual refiner trained without real mobility labels, and a metapopulation SEIR that consumes the generated flows and is scored against real outbreak curves.

------------------------------------------------------------------------

## 2. Research Gap and Novelty

Canadian public health agencies and epidemic modellers need inter-region mobility data to simulate how diseases spread.
Real mobility data, such as anonymised mobile phone GPS or airline passenger records, is expensive, privacy-restricted, or unavailable during a novel outbreak.
The standard fallback is the gravity model, a mathematically elegant but linear formulation that ignores nonlinear effects such as tourism asymmetry, hub connectivity, and epidemic-driven travel suppression.

Three lines of recent research approach but do not close this gap.
Deep Gravity (Simini et al., 2021) introduced a deep learning generator for mobility flows but never validated its output on downstream epidemic simulation accuracy.
DEFSI and TDEFSI (Wang et al., 2019, 2020) showed synthetic epidemic corpora can pretrain forecasting models, but used agent-based simulators rather than explicit mobility generators.
MepoGNN (Cao et al., 2022) coupled metapopulation SEIR with spatiotemporal GNNs but assumed real mobility data exists.

The specific gap is that no published work demonstrates that a GNN-refined synthetic mobility generator produces flows that improve epidemic simulation accuracy compared to a gravity model baseline, measured against a real outbreak.
This thesis closes that gap on Canadian health regions using PHAC COVID-19 data as ground truth.
The contribution is methodological, the validation loop, rather than purely architectural.

The novelty has three layers.
First, the multi-modal angle (flight and road) extends Deep Gravity, which treats mobility as mode-agnostic.
Second, the epidemic coupling integrates an SEIR-driven flow modifier directly into the generative process.
Third, the validation protocol measures success in epidemiological terms, not just statistical realism.

------------------------------------------------------------------------

## 3. Research Questions

RQ1 (primary).
Does a hybrid gravity-GNN generator produce inter-region mobility flows that improve metapopulation SEIR simulation accuracy, compared against a gravity model baseline, on Canadian PHAC COVID-19 data?

RQ2 (ablation).
Does separating flight and road into mode-specific GNN refinements improve epidemic simulation accuracy compared to a mode-agnostic synthetic mobility input?

RQ3 (ablation).
Does coupling SEIR feedback, that is travel suppression in high-incidence regions, during mobility generation produce more accurate outbreak curves than feeding static mobility into a downstream SEIR?

------------------------------------------------------------------------

## 4. Conceptual Framework

The pipeline is a chain of three modules with a single end-to-end evaluation signal.

```         
Node + edge features
        |
        v
[Stage 1] Gravity baseline  ->  F0 (structural flows)
        |
        v
[Stage 2] GATv2 + GRU refiner  ->  F_hat (refined flows)
        |
        v
[Stage 3] Metapopulation SEIR  ->  simulated epidemic curves
        |
        v
Compare against real PHAC COVID-19 curves  ->  RQ1 metric
```

The gravity baseline provides structure and prevents the GNN from drifting into implausible flows.
The GNN learns nonlinear residual corrections.
The SEIR converts mobility into an epidemic outcome that can be scored against reality.

------------------------------------------------------------------------

## 5. Stage 1: Mechanistic Mobility Baseline

For each region pair (i, j) and mode m in {flight, road} at week t:

```         
F0(i,j,m,t) = k_m * (P_i^a1 * A_j^b) / (tau_ijm^g_m) * S_m(t) * Avail_ijm
```

Terms: - P_i: origin population (Census 2021).
- A_j: destination attraction score (see Section 8 feature set).
- tau_ijm: travel time from i to j by mode m.
Road from OpenRouteService or OSRM, flight from scheduled connection plus a fixed access penalty.
- g_m: mode-specific distance/time decay.
Flights decay slowly with distance, roads decay quickly.
- S_m(t): seasonal multiplier from week_sin, week_cos, holiday and school-vacation flags.
- Avail_ijm: binary or soft availability.
Flight availability requires both endpoints to map to an airport of sufficient class.
- k_m: mode normalisation constant.

Calibration.
Parameters a1, b, g_m, k_m are set from published Canadian transport and tourism literature, then lightly tuned so the baseline reproduces known stylised facts: a heavy-tailed flow distribution, a negative distance-decay slope, and a flight share of roughly 15 to 30 percent for long-distance pairs.

------------------------------------------------------------------------

## 6. Stage 2: GNN Residual Refiner

Graph.
A heterogeneous, directed, two-layer multigraph.
Nodes are the approximately 92 health regions.
Edges are mode-specific (a flight layer and a road layer).
Edge attributes include distance, travel time, and the Stage 1 baseline flow.

Architecture.
- Spatial encoder: GATv2 (Brody et al., 2022), one attention stack per mode, to capture asymmetric and hub-driven connectivity.
- Temporal encoder: GRU over the weekly sequence, to capture seasonality and holiday effects.
- Output head: a residual term Delta_F added to the log of the baseline, passed through Softplus to keep flows non-negative:

```         
F_hat(i,j,m,t) = Softplus( log F0(i,j,m,t) + Delta_F(i,j,m,t) )
```

Training without ground truth.
Because real flow labels are not used, the model is trained on distributional realism objectives rather than supervised error: - Tail loss: match the heavy-tailed (log-normal or power-law) shape of the flow magnitude distribution.
- Distance-decay loss: keep the fitted decay slope within the empirical range from transport literature.
- Seasonality loss: match the expected Fourier spectrum of weekly flows.
- Anchor loss: a soft penalty keeping F_hat close to F0, so the GNN corrects rather than replaces the mechanistic prior.

This anchor term is the safeguard against the central risk of label-free training, namely that the network produces plausible-looking but arbitrary flows.

------------------------------------------------------------------------

## 7. Stage 3: SEIR Coupling and Downstream Validation

Metapopulation SEIR over the approximately 92 regions.
For region i:

```         
dS_i/dt = -beta * S_i * I_i / N_i + mobility terms
dE_i/dt =  beta * S_i * I_i / N_i - sigma * E_i + mobility terms
dI_i/dt =  sigma * E_i - gamma * I_i + sum_j mu_ji(F_hat) I_j - sum_j mu_ij(F_hat) I_i
dR_i/dt =  gamma * I_i + mobility terms
```

The coupling rates mu_ij are derived by normalising F_hat into transition probabilities.
The same structure runs with gravity-only flows F0 to form the baseline comparison.

Epidemic feedback variant (RQ3).
When the local infectious fraction I_i / N_i is high, outgoing flows are downscaled by a suppression factor exp(-kappa \* I_i / N_i), simulating behavioural travel reduction.
This closes the loop between epidemic state and mobility.

Calibration.
The SEIR transmission and progression parameters are calibrated to PHAC COVID-19 wave 1 data using a small number of free parameters, following the parsimonious approach of Chang et al. (2021).
Mobility is held fixed per scenario so that differences in the fitted curves are attributable to the mobility input, not to re-fitting.

------------------------------------------------------------------------

## 8. Feature Specification (Lean Set)

The feature list has been pruned to remove collinearity and low-variance items.
Redundant economic features (wage index, cost of living) and near-constant features (UNESCO heritage) are dropped.
Tourism is represented by a single proxy (hotels) by default.
Cyclic time is encoded once via sine and cosine, so raw week-of-year and a separate season encoding are dropped.

Node features (static or slowly varying): - population_norm - pop_density_per_km2_norm - gdp_per_capita_norm - hotels_log (single attraction or tourism proxy) - airport_class_enc (flight availability) - highway_access_enc (road availability)

Temporal features (per week): - week_sin - week_cos - is_holiday - is_school_vacation

Optional tourism extension.
If a tourism-driven spread claim becomes central to the analysis, add one activity feature such as nature_outdoor_log or museums_culture_log and justify it explicitly.
This is not part of the default plan.

------------------------------------------------------------------------

## 9. Data Plan

### Tier 1: Core Data (public, required)

| Data | Source | Use |
|----|----|----|
| Health region boundaries | StatsCan Health Region 2018 file | Define \~92 nodes |
| Population per health region | StatsCan Census 2021 | Gravity mass term |
| Region centroids and distance | Derived from boundary file | Distance decay term |
| Road travel time | OpenRouteService or OSRM | Road mode cost |
| Flight connectivity | OpenFlights plus nearest airport mapping | Flight availability |
| GDP or economic proxy | StatsCan GDP by region (Table 36-10-0468) | Attraction score |
| Hotels capacity | StatsCan or open business registries | Tourism proxy |
| COVID-19 cases by health region | PHAC open data | Validation ground truth |
| SEIR parameters | Published COVID-19 literature | SEIR calibration |

### Tier 2: Optional Data (strengthens validation, may need institutional access)

| Data | Source | Why it helps |
|----|----|----|
| Aggregate air passenger O-D | StatsCan Air Passenger O-D, or institution subscription | Real mobility ceiling |
| Inter-regional commuting flows | StatsCan Census Journey to Work | Real road mobility reference |
| Highway traffic counts | Provincial transport ministries (access pending) | Direct road flow validation |
| Tourism flows | Destination Canada or StatsCan surveys | Seasonal calibration |

### Tier 3: Out of Scope (future work)

| Data | Source | What it would enable |
|----|----|----|
| Mobile phone GPS mobility | Telus Insights, Google, commercial | Gold-standard validation |
| Real-time flight passenger volumes | IATA, commercial | Dynamic flight ground truth |
| Vaccination and NPI timing | Provincial health authorities | Richer SEIR scenarios |
| Genomic and variant data | GISAID, PHAC genomics | Multi-variant simulation |

Tier 1 alone is sufficient to complete the full thesis.
Tier 2 upgrades validation from indirect to direct where access permits.

------------------------------------------------------------------------

## 10. Evaluation Plan

Baselines, in increasing strength: 1.
Last-value persistence (the SpatialEpiBench reference baseline).
2.
Gravity-only flows into SEIR.
3.
GNN flows without epidemic feedback.
4.
Mode-agnostic GNN flows.
5.
Full pipeline (mode-specific GNN plus epidemic feedback).

Primary metric (RQ1).
MAE and Pearson correlation between SEIR-simulated and real PHAC weekly case curves, aggregated across regions, comparing gravity-only against GNN-refined flows.

Secondary metric.
Spatial ordering accuracy.
Spearman rank correlation between simulated and observed region-level peak-timing order, focusing on whether major urban regions (Toronto, Montreal, Vancouver) peak in the right sequence.

Mobility-side sanity checks.
Heavy-tailed flow distribution, distance-decay slope within literature range, flight share 15 to 30 percent for long-distance pairs.

Ablation matrix.
Two axes crossed: mode-specific versus mode-agnostic (RQ2), and with versus without epidemic feedback (RQ3).

Failure modes acknowledged in advance.
If GNN flows do not beat gravity, the finding is that gravity is sufficient at this scale, which is still publishable.
If neither beats reality, the SEIR calibration is the limiting factor, which is itself a useful result for modellers.

------------------------------------------------------------------------

## 11. Implementation Stack

-   Language: Python.
-   Geospatial: GeoPandas, Shapely for boundaries and centroids.
-   Routing: OpenRouteService API or a local OSRM instance for road travel times.
-   Graph learning: PyTorch Geometric (GATv2Conv) plus PyTorch GRU.
-   ODE simulation: SciPy or a vectorised NumPy integrator for the metapopulation SEIR.
-   Calibration: a small optimiser (least squares or Optuna) for the few SEIR free parameters.
-   Experiment tracking and reproducibility: a config-driven run setup with fixed seeds.

------------------------------------------------------------------------

## 12. Six-Month Timeline

| Month | Focus | Key deliverable |
|----|----|----|
| 1 | Data collection. Boundaries, centroids, OpenFlights, road times, StatsCan features, PHAC cases. Lock the node list and feature set. | Clean dataset, exploratory analysis |
| 2 | Stage 1. Gravity calibration, modal split, seasonal terms. Reproduce stylised facts. | Working gravity baseline |
| 3 | Stage 2. Graph construction, GATv2 + GRU, realism and anchor losses. | Trained GNN producing refined flows |
| 4 | Stage 3. SEIR coupling, calibration to PHAC, primary RQ1 evaluation. | Gravity-versus-GNN result |
| 5 | Ablations (RQ2, RQ3), sensitivity analysis, sanity checks, optional Tier 2 validation. | Full ablation table |
| 6 | Writing, figures, code release, optional workshop submission. | Thesis draft, GitHub repository |

Pivot thresholds.
If by end of month 3 the GNN cannot match gravity on basic distributional realism, revert to gravity-only and reframe as a Canadian metapopulation modelling study.
If by end of month 4 GNN flows offer no measurable improvement on PHAC fit, foreground RQ3 (epidemic feedback) as the primary contribution.

------------------------------------------------------------------------

## 13. Risks and Mitigations

| Risk | Likelihood | Mitigation |
|----|----|----|
| Label-free GNN produces arbitrary flows | High | Anchor loss to gravity baseline; strict distributional sanity checks |
| PHAC region case data is sparse or noisy | Medium | Weekly aggregation, rolling smoothing, focus on wave 1 |
| \~92 nodes too few for GNN to add value | Medium | Report adjacency-versus-mobility ablation as a finding either way |
| SEIR calibration dominates the signal | Medium | Hold mobility fixed per scenario; isolate the mobility contribution |
| Flight and road decoupling adds complexity without payoff | Low | RQ2 ablation directly tests this; drop to mode-agnostic if so |
| Tier 2 data access falls through | Low | Tier 1 is fully sufficient; Tier 2 framed as a bonus |

------------------------------------------------------------------------

## 14. Expected Contributions

1.  A reusable, open-source synthetic inter-region mobility generator for Canadian health regions, requiring only public data.
2.  The first formal downstream epidemic validation of a GNN mobility generator, measured against real PHAC COVID-19 outbreak curves.
3.  Empirical evidence on whether GNN refinement closes the gap between gravity flows and real mobility, specifically for epidemic simulation, plus a clean ablation isolating the value of mode separation and epidemic feedback.

------------------------------------------------------------------------

## 15. Key References

Simini, F., Barlacchi, G., Luca, M., and Pappalardo, L.
(2021).
A Deep Gravity model for mobility flows generation.
Nature Communications, 12, 6576.

Chang, S., Pierson, E., Koh, P. W., Gerardin, J., Redbird, B., Grusky, D., and Leskovec, J.
(2021).
Mobility network models of COVID-19 explain inequities and inform reopening.
Nature, 589, 82 to 87.

Cao, Q., Jiang, R., Yang, C., Fan, Z., Song, X., and Shibasaki, R.
(2022).
MepoGNN: Metapopulation epidemic forecasting with graph neural networks.
ECML-PKDD.

Wang, L., Chen, J., and Marathe, M.
(2019).
DEFSI: Deep learning based epidemic forecasting with synthetic information.
AAAI, 33, 9607 to 9612.

Balcan, D., Colizza, V., Goncalves, B., Hu, H., Ramasco, J., and Vespignani, A.
(2009).
Multiscale mobility networks and the spatial spreading of infectious diseases.
PNAS.

Kraemer, M. U. G., et al. (2019).
Utilizing general human movement models to predict the spread of emerging infectious diseases in resource poor settings.
Scientific Reports, 9, 5151.

Brody, S., Alon, U., and Yahav, E.
(2022).
How attentive are graph attention networks?
ICLR.

Rodriguez, A., Cui, J., Ramakrishnan, N., Adhikari, B., and Prakash, B. A.
(2023).
EINNs: Epidemiologically informed neural networks.
AAAI, 37, 14453 to 14460.

Lyu, X., Turcan, E., and Wilder, B.
(2026).
SpatialEpiBench: Benchmarking spatial information and epidemic priors in forecasting.
arXiv:2605.06530.
