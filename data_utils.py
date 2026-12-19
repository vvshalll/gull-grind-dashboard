"""Loading and cleaning helpers for the Gull & Grind dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# Friendly names for the measures the user can pick (column name -> label).
MEASURES = {
    "total_sales": "Total sales ($)",
    "customers": "Customers (transactions)",
    "coffee_sales": "Coffee sales ($)",
    "ice_cream_sales": "Ice-cream sales ($)",
    "food_sales": "Food sales ($)",
}
SALES_COLUMNS = ["customers", "coffee_sales", "ice_cream_sales", "food_sales", "total_sales"]


def load_stores() -> pd.DataFrame:
    """One row per store (name, type, seats, map coordinates)."""
    return pd.read_csv(DATA_DIR / "gull_grind_stores.csv", parse_dates=["opened"])


def load_calendar() -> pd.DataFrame:
    """The 2026 plan: which days each store is open, promotions, holidays, events."""
    cal = pd.read_csv(DATA_DIR / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    cal["holiday"] = cal["holiday"].fillna("")
    cal["event"] = cal["event"].fillna("")
    return cal


def load_sales_raw() -> pd.DataFrame:
    """Daily sales exactly as in the file (no cleaning)."""
    return pd.read_csv(DATA_DIR / "gull_grind_daily_sales.csv", parse_dates=["date"])


def clean_sales(raw: pd.DataFrame):
    """Clean the daily sales and report what was done.

    Rules:
    - Closed days (open == 0) are zeros in the file. We turn their sales and
      customers into blanks (NaN) so they never drag an average down.
    - Open days with blank sales/customers stay blank (NaN): a missing value
      is not a zero. Charts and averages skip them.
    - Missing temperatures: weather is one regional series, so a missing
      temperature is filled by interpolating between the neighbouring days.
    Returns (clean_df, notes) where notes is a dict of counts for the About page.
    """
    df = raw.copy()
    df["holiday"] = df["holiday"].fillna("")
    df["event"] = df["event"].fillna("")

    notes = {}
    notes["rows"] = len(df)
    notes["closed_days"] = int((df["open"] == 0).sum())
    notes["closed_by_store"] = df[df["open"] == 0].groupby("store_name").size().to_dict()
    open_mask = df["open"] == 1
    notes["missing_sales_rows"] = df[open_mask & df["total_sales"].isna()][
        ["date", "store_name"]
    ].reset_index(drop=True)

    # Missing temperature: one regional series, so fill by date.
    region_temp = df.groupby("date")["temp_high_c"].first().sort_index()
    notes["missing_temp_dates"] = int(region_temp.isna().sum())
    notes["missing_temp_rows"] = int(df["temp_high_c"].isna().sum())
    region_temp = region_temp.interpolate(limit_direction="both")
    df["temp_high_c"] = df["date"].map(region_temp)

    # Closed days -> blanks instead of zeros.
    df.loc[~open_mask, SALES_COLUMNS + ["staff_hours"]] = np.nan

    # Derived measures (only meaningful on open days with data).
    df["sales_per_customer"] = df["total_sales"] / df["customers"]
    df["customers_per_staff_hour"] = df["customers"] / df["staff_hours"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["weekday"] = df["date"].dt.day_name()
    df["is_open_with_data"] = open_mask & df["total_sales"].notna()
    return df, notes


def open_days(df: pd.DataFrame) -> pd.DataFrame:
    """Rows to use for averages: open days that have sales recorded."""
    return df[df["is_open_with_data"]]
