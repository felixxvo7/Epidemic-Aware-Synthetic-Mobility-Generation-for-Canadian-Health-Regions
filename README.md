# Epidemic-Aware Synthetic Mobility Generation for Canadian Health Regions

**A Hybrid Gravity-GNN Framework Validated Through Metapopulation Disease Simulation**

MSc Data Science Thesis Project

---

## Overview

This project builds a synthetic inter-region mobility generator for Canada's ~92 health regions and validates it through epidemic simulation against real PHAC COVID-19 data.

The pipeline has three stages:
1. **Gravity Baseline** — mechanistic mobility model using population, distance, and travel time
2. **GNN Residual Refiner** — GATv2 + GRU that learns nonlinear corrections on top of gravity
3. **Metapopulation SEIR** — epidemic simulator consuming generated flows, scored against real outbreak curves

## Research Questions

- **RQ1:** Does a hybrid gravity-GNN generator improve SEIR simulation accuracy vs. gravity alone?
- **RQ2:** Does separating flight/road into mode-specific GNN refinements help?
- **RQ3:** Does coupling SEIR feedback (travel suppression) during mobility generation improve accuracy?

## Project Structure

```
├── data/
│   ├── raw/              # Raw downloads, never modified
│   └── processed/        # Cleaned, analysis-ready outputs
├── notebooks/            # EDA and analysis notebooks
├── src/                  # Reusable Python modules
├── configs/              # Region lists, parameter files
├── scripts/              # Data download and setup scripts
├── requirements.txt      # Python dependencies
└── README.md
```

## Data Sources

| Data | Source | Status |
|---|---|---|
| Health region boundaries | StatsCan Health Region 2018 | Tier 1 (public) |
| Population | StatsCan Census 2021 | Tier 1 (public) |
| GDP by region | StatsCan Table 36-10-0468 | Tier 1 (public) |
| Hotels capacity | StatsCan Business Counts | Tier 1 (public) |
| Road travel times | OpenRouteService / OSRM | Tier 1 (public) |
| Flight connectivity | OpenFlights routes.dat | Tier 1 (public) |
| COVID-19 cases | PHAC open data | Tier 1 (public) |

## Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## License

TBD
