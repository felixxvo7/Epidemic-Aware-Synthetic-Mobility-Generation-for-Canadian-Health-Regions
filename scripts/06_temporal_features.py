"""
Block 5: Temporal Features

Generates a weekly date index over the study period and computes:
    - week_sin, week_cos   (cyclic encoding of week-of-year)
    - is_holiday           (Canadian federal + major provincial statutory holidays)
    - is_school_vacation   (Christmas break, March break, summer break)

The study period is read from configs/project_config.toml; the default covers
COVID-19 wave 1 (2020-03-01 to 2020-09-30) but extending to a full year (or
multiple years) requires only a config change.

Outputs:
    data/processed/temporal_features.csv

Usage:
    python scripts/06_temporal_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import tomllib  # stdlib Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # backport
    except ImportError:
        tomllib = None

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_PATH   = PROJECT_ROOT / "configs" / "project_config.toml"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Canadian 2020 statutory holiday dates (federal + major provincial)
# ---------------------------------------------------------------------------
# Dates are the *observed* dates (Monday substitution where applicable).
# We flag any week whose Monday falls on or within 3 days of a holiday.

CANADA_HOLIDAYS_2020 = [
    "2020-01-01",  # New Year's Day
    "2020-02-17",  # Family Day (ON/BC/AB/SK) / Louis Riel Day (MB)
    "2020-04-10",  # Good Friday
    "2020-04-13",  # Easter Monday
    "2020-05-18",  # Victoria Day
    "2020-07-01",  # Canada Day
    "2020-08-03",  # Civic Holiday (first Monday of August — most provinces)
    "2020-09-07",  # Labour Day
    "2020-10-12",  # Thanksgiving
    "2020-11-11",  # Remembrance Day
    "2020-12-25",  # Christmas Day
    "2020-12-28",  # Boxing Day (observed, Monday)
]

# ---------------------------------------------------------------------------
# School vacation windows (approximate Canada-wide dates)
# ---------------------------------------------------------------------------
# Each tuple: (start_date_inclusive, end_date_inclusive)

SCHOOL_VACATIONS_2020 = [
    ("2020-01-01", "2020-01-05"),   # New Year's break carry-over
    ("2020-03-14", "2020-03-22"),   # March break (varies by province; mid-March is modal)
    ("2020-06-27", "2020-09-07"),   # Summer break
    ("2020-12-19", "2020-12-31"),   # Christmas break
]


def load_study_period() -> tuple[str, str]:
    """Read wave1_start / wave1_end from project_config.toml."""
    if CONFIG_PATH.exists() and tomllib is not None:
        with open(CONFIG_PATH, "rb") as f:
            config = tomllib.load(f)
        sp = config.get("study_period", {})
        return sp.get("wave1_start", "2020-01-06"), sp.get("wave1_end", "2020-12-28")

    # Fallback: full 2020 year so temporal features cover any study window
    print("  [WARN] Could not read config; using full 2020 as study period")
    return "2020-01-06", "2020-12-28"


def is_in_vacation(date: pd.Timestamp, vacations: list[tuple[str, str]]) -> bool:
    for start, end in vacations:
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return True
    return False


def main():
    print("=" * 70)
    print("Block 5: Temporal Features")
    print("=" * 70)

    wave_start, wave_end = load_study_period()
    print(f"\nStudy period: {wave_start} -> {wave_end}")

    # ── 1. Build weekly date index ──
    # Use ISO week start (Monday) anchored at the first Monday ≥ wave_start
    start = pd.Timestamp(wave_start)
    end   = pd.Timestamp(wave_end)

    # Snap to the nearest Monday on or after start
    if start.weekday() != 0:
        start = start + pd.Timedelta(days=(7 - start.weekday()) % 7)

    week_starts = pd.date_range(start=start, end=end, freq="W-MON")
    print(f"  {len(week_starts)} weeks from {week_starts[0].date()} to {week_starts[-1].date()}")

    # ── 2. Cyclic week-of-year encoding ──
    week_of_year = week_starts.isocalendar().week.astype(float)
    week_sin = np.sin(2 * np.pi * week_of_year / 52.0)
    week_cos = np.cos(2 * np.pi * week_of_year / 52.0)

    # ── 3. Holiday flags ──
    holiday_dates = {pd.Timestamp(d) for d in CANADA_HOLIDAYS_2020}

    def flag_holiday(week_monday: pd.Timestamp) -> int:
        # Flag week if any day Mon–Sun falls on a holiday
        for day_offset in range(7):
            if (week_monday + pd.Timedelta(days=day_offset)) in holiday_dates:
                return 1
        return 0

    is_holiday = [flag_holiday(d) for d in week_starts]

    # ── 4. School vacation flags ──
    vac_windows = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in SCHOOL_VACATIONS_2020]

    def flag_vacation(week_monday: pd.Timestamp) -> int:
        # Flag week if any day Mon–Sun falls inside a vacation window
        for day_offset in range(7):
            day = week_monday + pd.Timedelta(days=day_offset)
            for vac_start, vac_end in vac_windows:
                if vac_start <= day <= vac_end:
                    return 1
        return 0

    is_school_vacation = [flag_vacation(d) for d in week_starts]

    # ── 5. Assemble and save ──
    df = pd.DataFrame({
        "week_start_date":    week_starts.strftime("%Y-%m-%d"),
        "week_of_year":       week_of_year.astype(int),
        "week_sin":           week_sin,
        "week_cos":           week_cos,
        "is_holiday":         is_holiday,
        "is_school_vacation": is_school_vacation,
    })

    out_path = PROCESSED_DIR / "temporal_features.csv"
    df.to_csv(out_path, index=False)
    print(f"\n  Saved {len(df)} rows to {out_path}")

    # ── Validation ──
    print("\n" + "=" * 70)
    print("Validation Checks")
    print("=" * 70)

    errors = []

    # No NaNs
    if df.isna().any().any():
        errors.append("NaNs found in temporal features")
    else:
        print("  [OK] No NaNs")

    # sin/cos in [-1, 1]
    if df["week_sin"].between(-1, 1).all() and df["week_cos"].between(-1, 1).all():
        print("  [OK] week_sin and week_cos in [-1, 1]")
    else:
        errors.append("week_sin or week_cos out of [-1, 1]")

    # sin/cos complete a cycle: check that the range spans close to [-1, 1]
    if len(df) >= 52:
        if df["week_sin"].max() > 0.9 and df["week_sin"].min() < -0.9:
            print("  [OK] week_sin spans a full cycle (range ≈ [-1, 1])")
        else:
            errors.append(f"week_sin range [{df['week_sin'].min():.2f}, {df['week_sin'].max():.2f}] — shorter than one cycle")
    else:
        sin_range = df["week_sin"].max() - df["week_sin"].min()
        print(f"  [INFO] Partial year ({len(df)} weeks): week_sin range = {sin_range:.2f}")

    # Holiday flags fire on known dates
    # Canada Day (2020-07-01) falls in the week starting 2020-06-29
    canada_day_week = "2020-06-29"
    if canada_day_week in df["week_start_date"].values:
        flag = df.loc[df["week_start_date"] == canada_day_week, "is_holiday"].values[0]
        if flag == 1:
            print("  [OK] Canada Day week correctly flagged as holiday")
        else:
            errors.append("Canada Day week (2020-06-29) not flagged as holiday")

    # Summer vacation: week starting 2020-07-06 should be school vacation
    summer_week = "2020-07-06"
    if summer_week in df["week_start_date"].values:
        flag = df.loc[df["week_start_date"] == summer_week, "is_school_vacation"].values[0]
        if flag == 1:
            print("  [OK] Summer vacation week correctly flagged")
        else:
            errors.append("Summer week (2020-07-06) not flagged as school vacation")

    # Holiday and vacation summary
    print(f"\n  Holiday weeks:           {sum(is_holiday)} / {len(df)}")
    print(f"  School vacation weeks:   {sum(is_school_vacation)} / {len(df)}")

    # Print flagged weeks for spot-check
    flagged = df[(df["is_holiday"] == 1) | (df["is_school_vacation"] == 1)]
    print(f"\n  Flagged weeks (holiday or vacation):")
    for _, row in flagged.iterrows():
        tags = []
        if row["is_holiday"]:
            tags.append("HOLIDAY")
        if row["is_school_vacation"]:
            tags.append("SCHOOL_VAC")
        print(f"    {row['week_start_date']}  {', '.join(tags)}")

    if errors:
        for e in errors:
            print(f"\n  [FAIL] {e}")
        sys.exit(1)
    else:
        print("\n  [ALL CHECKS PASSED]")

    print("\n" + "=" * 70)
    print("Block 5 complete!")
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"  - {out_path}")


if __name__ == "__main__":
    main()
