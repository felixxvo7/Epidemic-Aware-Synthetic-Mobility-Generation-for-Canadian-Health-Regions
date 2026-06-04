"""
Block 8: PHAC / CCODWG COVID-19 Case Data (Weekly Panel)

Maps CCODWG health-region case time series to StatsCan node IDs, aggregates
daily counts to epidemiological weeks aligned with temporal_features.csv, and
exports a weekly case panel for wave 1 validation.

Outputs:
    configs/covid_region_crosswalk.csv
    data/processed/phac_cases_weekly.parquet       (long: week x node)
    data/processed/phac_cases_weekly_wide.parquet    (wide: week x node_id columns)

Usage:
    python scripts/09_phac_cases_weekly.py
"""

import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_PATH = CONFIG_DIR / "project_config.toml"

CASES_PROVINCE_TO_FULL = {
    "BC": "British Columbia",
    "NL": "Newfoundland and Labrador",
    "NWT": "Northwest Territories",
    "PEI": "Prince Edward Island",
}

# Saskatchewan RHA -> COVID reporting zone (CCODWG labels)
SK_RHA_TO_ZONE = {
    "Athabasca Health Authority": "Far North",
    "Mamawetan Churchill River Regional Health Authority": "Far North",
    "Keewatin Yatthe Regional Health Authority": "Far North",
    "Kelsey Trail Regional Health Authority": "North",
    "Prairie North Regional Health Authority": "North",
    "Prince Albert Parkland Regional Health Authority": "North",
    "Heartland Regional Health Authority": "Central",
    "Five Hills Regional Health Authority": "Central",
    "Sunrise Regional Health Authority": "Central",
    "Cypress Regional Health Authority": "South",
    "Sun Country Regional Health Authority": "South",
    "Saskatoon Regional Health Authority": "Saskatoon",
    "Regina Qu'Appelle Regional Health Authority": "Regina",
}

# node_id -> CCODWG health_region label (manual fixes)
MANUAL_NODE_TO_CASE = {
    4: "PEI",
    54: "Perth",
    67: "Oxford",
}

BC_HSDA_KEYWORDS = [
    ("fraser east", "Fraser"),
    ("fraser north", "Fraser"),
    ("fraser south", "Fraser"),
    ("richmond", "Vancouver Coastal"),
    ("vancouver health", "Vancouver Coastal"),
    ("north shore", "Vancouver Coastal"),
    ("garibaldi", "Vancouver Coastal"),
    ("south vancouver island", "Island"),
    ("central vancouver island", "Island"),
    ("north vancouver island", "Island"),
    ("kootenay", "Interior"),
    ("okanagan", "Interior"),
    ("thompson", "Interior"),
    ("cariboo", "Interior"),
    ("northern interior", "Interior"),
    ("northeast", "Northern"),
    ("northwest", "Northern"),
]


def ascii_fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    return text.encode("ascii", "ignore").decode("ascii")


def norm_key(text: str) -> str:
    text = ascii_fold(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_study_period() -> tuple[pd.Timestamp, pd.Timestamp]:
    if CONFIG_PATH.exists() and tomllib is not None:
        with open(CONFIG_PATH, "rb") as f:
            sp = tomllib.load(f).get("study_period", {})
        return pd.Timestamp(sp.get("wave1_start", "2020-03-01")), pd.Timestamp(
            sp.get("wave1_end", "2020-09-30")
        )
    return pd.Timestamp("2020-03-01"), pd.Timestamp("2020-09-30")


def map_bc_region(region_name: str) -> str | None:
    n = norm_key(region_name)
    for keyword, zone in BC_HSDA_KEYWORDS:
        if keyword in n:
            return zone
    return None


def map_quebec_region(region_name: str) -> str | None:
    s = ascii_fold(region_name)
    for prefix in (
        "Region du ",
        "Region de la ",
        "Region de l'",
        "Region des ",
        "Region de ",
    ):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    s = s.replace("Saguenay-Lac-Saint-Jean", "Saguenay")
    s = s.replace("Mauricie et du Centre-du-Quebec", "Mauricie")
    s = s.replace("Gaspesie-Iles-de-la-Madeleine", "Gaspesie-iles-de-la-Madeleine")
    s = s.replace("Terres-Cries-de-la-Baie-James", "Terres-Cries-de-la-Baie-James")
    return s.strip()


def map_nl_region(region_name: str) -> str | None:
    mapping = {
        "Eastern Regional Health Authority": "Eastern",
        "Central Regional Health Authority": "Central",
        "Western Regional Health Authority": "Western",
        "Labrador-Grenfell Regional Health Authority": "Labrador-Grenfell",
    }
    return mapping.get(region_name)


def map_manitoba_region(region_name: str) -> str | None:
    if "Winnipeg" in region_name:
        return "Winnipeg"
    if "Interlake" in region_name:
        return "Interlake-Eastern"
    if "Prairie Mountain" in region_name:
        return "Prairie Mountain"
    if region_name.startswith("Northern"):
        return "Northern"
    if "Southern" in region_name:
        return "Southern Health"
    return None


def map_alberta_region(region_name: str) -> str | None:
    return region_name.replace(" Zone", "").strip()


def map_nb_ns_region(region_name: str) -> str:
    return region_name


def fuzzy_match_case_region(
    province: str, region_name: str, case_regions: list[str], min_ratio: float = 0.55
) -> str | None:
    """Best fuzzy match for Ontario and fallback provinces."""
    node_key = norm_key(region_name)
    node_key = node_key.replace("health unit", "").replace("regional", "")
    node_key = re.sub(r"\s+", " ", node_key).strip()

    best_name = None
    best_score = 0.0
    for cr in case_regions:
        ck = norm_key(cr)
        score = SequenceMatcher(None, node_key, ck).ratio()
        if node_key in ck or ck in node_key:
            score = max(score, 0.85)
        if score > best_score:
            best_score = score
            best_name = cr
    return best_name if best_score >= min_ratio else None


def map_node_to_case_region(
    province: str, region_name: str, case_lookup: dict[tuple[str, str], str]
) -> str | None:
    pkey = norm_key(province)
    case_regions = sorted({v for (pk, _), v in case_lookup.items() if pk == pkey})

    if province == "British Columbia":
        z = map_bc_region(region_name)
        return case_lookup.get((pkey, norm_key(z))) if z else None
    if province == "Alberta":
        z = map_alberta_region(region_name)
        return case_lookup.get((pkey, norm_key(z))) if z else None
    if province == "Manitoba":
        z = map_manitoba_region(region_name)
        return case_lookup.get((pkey, norm_key(z))) if z else None
    if province == "Newfoundland and Labrador":
        z = map_nl_region(region_name)
        return case_lookup.get((pkey, norm_key(z))) if z else None
    if province == "Quebec":
        qc = map_quebec_region(region_name)
        key = (pkey, norm_key(qc or region_name))
        if key in case_lookup:
            return case_lookup[key]
        return fuzzy_match_case_region(province, qc or region_name, case_regions, 0.5)
    if province == "Saskatchewan":
        z = SK_RHA_TO_ZONE.get(region_name)
        if z is None and "keewatin" in norm_key(region_name):
            z = "Far North"
        return case_lookup.get((pkey, norm_key(z))) if z else None
    if province in ("New Brunswick", "Nova Scotia"):
        cr = map_nb_ns_region(region_name)
        return case_lookup.get((pkey, norm_key(cr)))
    if province == "Northwest Territories":
        return case_lookup.get((pkey, norm_key("NWT")))
    if province == "Prince Edward Island":
        return case_lookup.get((norm_key("PEI"), norm_key("PEI")))
    if province == "Yukon":
        return case_lookup.get((pkey, norm_key("Yukon")))
    if province == "Nunavut":
        return case_lookup.get((pkey, norm_key("Nunavut")))
    if province == "Ontario":
        return fuzzy_match_case_region(province, region_name, case_regions, 0.52)

    return fuzzy_match_case_region(province, region_name, case_regions, 0.6)


def parse_case_dates(series: pd.Series) -> pd.Series:
    """Parse CCODWG day-month-year strings (e.g. 25-01-2020)."""
    return pd.to_datetime(series, format="%d-%m-%Y", errors="coerce")


def main():
    print("=" * 70)
    print("Block 8: PHAC / CCODWG Weekly Case Panel")
    print("=" * 70)

    nodes_path = PROCESSED_DIR / "nodes.csv"
    temporal_path = PROCESSED_DIR / "temporal_features.csv"
    cases_path = RAW_DIR / "cases_timeseries_hr.csv"

    for p in (nodes_path, temporal_path, cases_path):
        if not p.exists():
            print(f"[ERROR] Missing {p}")
            sys.exit(1)

    nodes = pd.read_csv(nodes_path)
    temporal = pd.read_csv(temporal_path, parse_dates=["week_start_date"])
    wave_start, wave_end = load_study_period()

    cases = pd.read_csv(cases_path)
    cases["province_full"] = cases["province"].replace(CASES_PROVINCE_TO_FULL)
    cases["date"] = parse_case_dates(cases["date_report"])
    if cases["date"].isna().any():
        n_bad = int(cases["date"].isna().sum())
        print(f"  [WARN] Dropping {n_bad} rows with unparseable dates")
        cases = cases[cases["date"].notna()].copy()

    case_keys = cases[["province_full", "health_region"]].drop_duplicates()
    case_lookup = {
        (norm_key(r.province_full), norm_key(r.health_region)): r.health_region
        for r in case_keys.itertuples()
    }

    # Build crosswalk
    manual_by_node = MANUAL_NODE_TO_CASE

    crosswalk_rows = []
    for row in nodes.itertuples():
        if row.node_id in manual_by_node:
            case_region = manual_by_node[row.node_id]
        else:
            case_region = map_node_to_case_region(row.province, row.region_name, case_lookup)
        crosswalk_rows.append(
            {
                "node_id": row.node_id,
                "hr_uid": row.hr_uid,
                "province": row.province,
                "region_name": row.region_name,
                "case_province": row.province,
                "case_health_region": case_region,
            }
        )

    crosswalk = pd.DataFrame(crosswalk_rows)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    crosswalk_path = CONFIG_DIR / "covid_region_crosswalk.csv"
    crosswalk.to_csv(crosswalk_path, index=False)
    print(f"\nSaved crosswalk to {crosswalk_path}")

    unmapped = crosswalk[crosswalk["case_health_region"].isna()]
    if len(unmapped) > 0:
        print(f"  [WARN] {len(unmapped)} nodes without case-region mapping:")
        for _, r in unmapped.iterrows():
            print(f"    node {r['node_id']}: {r['province']} / {r['region_name']}")
    else:
        print("  [OK] All nodes mapped to a case reporting region")

    mapped = crosswalk[crosswalk["case_health_region"].notna()].copy()

    # Filter cases to study window and mapped regions
    cases = cases[
        (cases["date"] >= wave_start)
        & (cases["date"] <= wave_end)
        & (cases["health_region"] != "Not Reported")
    ].copy()

    cases["_prov_key"] = cases["province_full"].map(norm_key)
    cases["_hr_key"] = cases["health_region"].map(norm_key)
    mapped["_prov_key"] = mapped["case_province"].map(norm_key)
    mapped["_hr_key"] = mapped["case_health_region"].map(norm_key)

    cases = cases.merge(
        mapped[["node_id", "hr_uid", "_prov_key", "_hr_key"]],
        on=["_prov_key", "_hr_key"],
        how="inner",
    )

    # Aggregate daily -> weekly (week starts Monday, aligned to temporal index)
    cases["week_start"] = cases["date"] - pd.to_timedelta(cases["date"].dt.weekday, unit="D")
    weekly = (
        cases.groupby(["week_start", "node_id", "hr_uid"], as_index=False)["cases"]
        .sum()
        .rename(columns={"week_start": "week_start_date", "cases": "weekly_cases"})
    )
    weekly["week_start_date"] = pd.to_datetime(weekly["week_start_date"])

    # Full panel: every week x every node
    week_index = temporal["week_start_date"]
    node_ids = nodes["node_id"].values
    full_index = pd.MultiIndex.from_product(
        [week_index, node_ids], names=["week_start_date", "node_id"]
    )
    panel = (
        pd.DataFrame(index=full_index)
        .reset_index()
        .merge(weekly, on=["week_start_date", "node_id"], how="left")
    )
    panel["weekly_cases"] = panel["weekly_cases"].fillna(0).astype(int)
    panel = panel.merge(
        nodes[["node_id", "hr_uid", "region_name", "province"]],
        on="node_id",
        how="left",
    )
    panel["has_reporting"] = panel["node_id"].isin(mapped["node_id"])

    long_path = PROCESSED_DIR / "phac_cases_weekly.parquet"
    panel.to_parquet(long_path, index=False)
    print(f"  Saved long panel ({len(panel):,} rows) to {long_path}")

    wide = panel.pivot(index="week_start_date", columns="node_id", values="weekly_cases")
    wide_path = PROCESSED_DIR / "phac_cases_weekly_wide.parquet"
    wide.to_parquet(wide_path)
    print(f"  Saved wide panel {wide.shape} to {wide_path}")

    # Validation
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    errors = []
    national = panel.groupby("week_start_date")["weekly_cases"].sum()
    print(f"  Weeks in panel: {len(national)}")
    print(f"  National weekly cases — min: {national.min():,.0f}, max: {national.max():,.0f}")

    if national.max() == 0:
        errors.append("All national weekly case totals are zero")
    else:
        print("  [OK] Non-zero national case totals in study window")

    reporting_nodes = panel[panel["has_reporting"]]["node_id"].nunique()
    print(f"  Nodes with case mapping: {reporting_nodes} / {len(nodes)}")

    zero_reporting = panel[panel["has_reporting"]].groupby("node_id")["weekly_cases"].sum()
    all_zero = (zero_reporting == 0).sum()
    if all_zero > reporting_nodes * 0.5:
        errors.append(f"{all_zero} mapped nodes have zero cases over wave 1 (suspicious)")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)

    print("\n  [ALL CHECKS PASSED]")
    print("\n" + "=" * 70)
    print("Block 8 complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
