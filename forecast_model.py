"""2026 sales forecast for Gull & Grind.

Method (one pair of regressions per store):
  1. customers          -> log(customers)            ~ calendar + weather + promo + year level
  2. spend per customer -> log(total sales/customer) ~ calendar + weather + promo + year level
  Forecast sales = predicted customers x predicted spend per customer.

Why split it this way? Prices change in steps (they rose around each January),
so "spend per customer" carries the price level and "customers" carries traffic.
For 2026 we hold spend per customer at its 2025 level and multiply by 1.03 from
2026-04-01 (the announced increase). Traffic growth is estimated separately, so
the price increase is never counted twice.

Run `python forecast_model.py` to rebuild forecast_2026.csv.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

import data_utils as du

PRICE_INCREASE_DATE = pd.Timestamp("2026-04-01")
PRICE_INCREASE = 0.03
EVENTS = ["Henley Regatta", "Grape & Wine Festival", "Icewine Festival"]
# Share of last year's traffic growth that we assume continues (backtest-chosen).
GROWTH_DAMPING = 0.5
WINTER_LEVELS = True      # let Jan-Mar traffic levels differ from the rest of each year
GROWTH_YEARS = 1          # past years of traffic growth to average (backtest-chosen)


# ---------------------------------------------------------------- weather ---
def typical_weather(history: pd.DataFrame, year: int = 2026) -> pd.DataFrame:
    """Typical temperature and chance of rain for each calendar day of `year`.

    Temperature: average high for the same calendar day (+/- 7 days) over all
    years of history. Rain: the share of days in that window with more than
    1 mm of precipitation (so 0.25 means "one day in four is rainy").
    """
    region = history.groupby("date").agg(temp=("temp_high_c", "first"), precip=("precip_mm", "first"))
    region["rainy"] = (region["precip"] > 1).astype(float)
    region["doy"] = np.minimum(region.index.dayofyear, 365)
    by_day = region.groupby("doy")[["temp", "rainy"]].mean()
    wrapped = pd.concat([by_day.iloc[-7:], by_day, by_day.iloc[:7]])
    smooth = wrapped.rolling(15, center=True).mean().iloc[7:-7]
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    out = pd.DataFrame({"date": dates})
    doy = np.minimum(dates.dayofyear, 365)
    out["temp_high_c"] = smooth.loc[doy, "temp"].values
    out["rain_prob"] = smooth.loc[doy, "rainy"].values
    return out


def apply_weather_scenario(weather: pd.DataFrame, temp_shift: float = 0.0, rain_factor: float = 1.0,
                           months=tuple(range(1, 13))) -> pd.DataFrame:
    """What-if: warm/cool the chosen months by `temp_shift` degrees and scale the chance of rain."""
    w = weather.copy()
    in_months = w["date"].dt.month.isin(months)
    w.loc[in_months, "temp_high_c"] += temp_shift
    w.loc[in_months, "rain_prob"] = (w.loc[in_months, "rain_prob"] * rain_factor).clip(0, 1)
    return w


# --------------------------------------------------------------- features ---
def make_features(d: pd.DataFrame) -> pd.DataFrame:
    """Turn calendar + weather columns into regression inputs (dummy variables)."""
    f = pd.DataFrame(index=d.index)
    for k in range(1, 7):                                  # Mon is the baseline
        f[f"dow{k}"] = (d["date"].dt.dayofweek == k).astype(float)
    for m in range(2, 13):                                 # Jan is the baseline
        f[f"month{m}"] = (d["date"].dt.month == m).astype(float)
    f["holiday"] = (d["holiday"] != "").astype(float)
    for e in EVENTS:
        f[e] = (d["event"] == e).astype(float)
    f["promo"] = d["promo"].astype(float)
    for s in ["exams", "reading_week", "summer_session", "break"]:   # classes is baseline
        f[f"brock_{s}"] = (d["brock_session"] == s).astype(float)
    f["temp"] = d["temp_high_c"]
    f["temp_sq"] = d["temp_high_c"] ** 2 / 100
    f["rainy"] = d["rain_prob"] if "rain_prob" in d else (d["precip_mm"] > 1).astype(float)
    return f


def independent_columns(X: pd.DataFrame) -> list:
    """Keep only columns that add new information (drops all-zero and duplicate dummies)."""
    kept, rank = [], 0
    for c in X.columns:
        if X[c].abs().sum() == 0:
            continue
        new_rank = np.linalg.matrix_rank(X[kept + [c]].values)
        if new_rank > rank:
            kept.append(c)
            rank = new_rank
    return kept


class StoreModel:
    """Customers and spend-per-customer regressions for one store."""

    def __init__(self, store_id: str, train: pd.DataFrame, level_year: int):
        self.store_id = store_id
        self.level_year = level_year
        t = train[train["is_open_with_data"] & (train["customers"] > 0)].copy()
        self.n_obs = len(t)
        years = sorted(t["year"].unique())
        self.years = years
        X = self._design(t)
        self.cols = independent_columns(X)       # drop unused / perfectly overlapping dummies
        X = X[self.cols]
        self.cust_fit = sm.OLS(np.log(t["customers"]), X).fit()
        self.spc_fit = sm.OLS(np.log(t["total_sales"] / t["customers"]), X).fit()
        # Smearing factor: undoes the bias from predicting in logs.
        self.cust_smear = float(np.exp(self.cust_fit.resid).mean())
        self.spc_smear = float(np.exp(self.spc_fit.resid).mean())
        # Year effects in the customers model show how traffic has moved.
        self.cust_year_effect = {y: float(self.cust_fit.params.get(f"year{y}", 0.0)) for y in years}

    def _design(self, d, force_year=None):
        X = make_features(d)
        yr = force_year if force_year is not None else d["year"]
        winter = d["date"].dt.month.isin([1, 2, 3]).astype(float)
        for y in self.years:
            X[f"year{y}"] = (yr == y).astype(float)
            if WINTER_LEVELS and y != self.years[0]:
                X[f"winter_year{y}"] = X[f"year{y}"] * winter   # winter can grow at its own pace
        X.insert(0, "const", 1.0)
        # first year is the baseline for the year dummies; keep const for it
        X = X.drop(columns=[f"year{self.years[0]}"])
        return X

    def growth(self) -> float:
        """Traffic growth assumed for the forecast year.

        Takes the average yearly change in customers over the last two years
        of history (in logs) and keeps GROWTH_DAMPING of it going.
        """
        if len(self.years) < 3:
            return 0.0                      # new store (S05): not enough years to measure growth
        eff = [self.cust_year_effect[y] for y in self.years]
        changes = np.diff(eff)[-GROWTH_YEARS:]
        return float(np.exp(GROWTH_DAMPING * changes.mean()) - 1)

    def predict(self, future: pd.DataFrame, price_multiplier=None, growth=None) -> pd.DataFrame:
        """Forecast one row per day of `future` (columns of the calendar + weather)."""
        force = pd.Series(self.level_year, index=future.index)
        g = self.growth() if growth is None else growth
        if "rain_prob" in future:
            # Expected value over "rainy" and "dry": p x (rainy forecast) + (1-p) x (dry forecast)
            p_rain = future["rain_prob"].clip(0, 1).values
            cust = spc = 0.0
            for rainy, weight in [(1.0, p_rain), (0.0, 1 - p_rain)]:
                f = future.assign(rain_prob=rainy)
                X = self._design(f, force_year=force).reindex(columns=self.cols, fill_value=0.0)
                cust = cust + weight * np.exp(self.cust_fit.predict(X).values)
                spc = spc + weight * np.exp(self.spc_fit.predict(X).values)
        else:
            X = self._design(future, force_year=force).reindex(columns=self.cols, fill_value=0.0)
            cust = np.exp(self.cust_fit.predict(X).values)
            spc = np.exp(self.spc_fit.predict(X).values)
        cust = cust * self.cust_smear * (1 + g)
        spc = spc * self.spc_smear
        if price_multiplier is not None:
            spc = spc * price_multiplier.values
        is_open = future["open"].values == 1
        out = pd.DataFrame({"customers": cust * is_open, "sales_per_customer": spc}, index=future.index)
        out["total_sales"] = out["customers"] * out["sales_per_customer"]
        return out


# --------------------------------------------------------------- pipeline ---
def fit_models(history: pd.DataFrame, last_year: int | None = None) -> dict:
    """Fit one StoreModel per store using years up to `last_year`."""
    last_year = last_year or int(history["year"].max())
    h = history[history["year"] <= last_year]
    models = {}
    for sid, d in h.groupby("store_id"):
        d = d.copy()
        if sid == "S05":                          # opened mid-2024; only 2025 looks like a normal year
            d = d[d["year"] >= 2025]
        if d["is_open_with_data"].sum() < 100:    # not enough history to fit this store
            continue
        models[sid] = StoreModel(sid, d, level_year=last_year)
    return models


def price_multiplier_for(dates: pd.Series) -> pd.Series:
    """1.00 before the price increase, 1.03 from 2026-04-01 on."""
    return pd.Series(np.where(dates >= PRICE_INCREASE_DATE, 1 + PRICE_INCREASE, 1.0), index=dates.index)


def build_forecast(models: dict, calendar: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Forecast every store and day in `calendar` given a weather table."""
    cal = calendar.merge(weather, on="date", how="left")
    parts = []
    for sid, d in cal.groupby("store_id"):
        pm = price_multiplier_for(d["date"])
        p = models[sid].predict(d, price_multiplier=pm)
        p["date"] = d["date"].values
        p["store_id"] = sid
        p["open"] = d["open"].values
        parts.append(p)
    out = pd.concat(parts, ignore_index=True)
    return out


def model_fit_table(models: dict, stores: pd.DataFrame) -> pd.DataFrame:
    """R-squared for each regression, for the dashboard and README."""
    names = stores.set_index("store_id")["store_name"].to_dict()
    rows = []
    for sid, m in models.items():
        rows.append({"Store": names[sid], "Days used": m.n_obs,
                     "R-squared: customers": round(m.cust_fit.rsquared, 3),
                     "R-squared: spend per customer": round(m.spc_fit.rsquared, 3)})
    return pd.DataFrame(rows)


def weekly_error(actual_forecast: pd.DataFrame, value_col_actual="actual", value_col_fc="forecast") -> float:
    """Course score: mean of |actual - forecast| / actual x 100 over store-weeks (Mon-Sun)."""
    d = actual_forecast.copy()
    d["week"] = d["date"].dt.to_period("W-SUN")
    w = d.groupby(["store_id", "week"])[[value_col_actual, value_col_fc]].sum()
    w = w[w[value_col_actual] > 0]
    return float((abs(w[value_col_actual] - w[value_col_fc]) / w[value_col_actual]).mean() * 100)


def backtest(history: pd.DataFrame, target_year: int = 2025) -> pd.DataFrame:
    """Honest accuracy check: forecast `target_year` using only earlier years.

    Customers come from a model fitted on data before `target_year`, with
    typical (not actual) weather. Spend per customer uses the price level of
    `target_year`, because for 2026 we also know the price level in advance.
    Returns the average weekly % error for each store (the course score).
    """
    before = fit_models(history, target_year - 1)
    during = fit_models(history, target_year)
    actual_year = history[history["year"] == target_year]
    weather = typical_weather(history[history["year"] < target_year], target_year)
    rows = []
    for sid, d in actual_year.groupby("store_id"):
        if sid not in before or sid == "S05":      # S05 has no earlier full year to learn from
            continue
        d = d.drop(columns=["temp_high_c"]).merge(weather, on="date", how="left")
        customers = before[sid].predict(d)["customers"]
        spend = during[sid].predict(d)["sales_per_customer"]
        d["forecast"] = (customers * spend).values
        d["actual"] = d["total_sales"].fillna(0).values
        rows.append({"store_id": sid, "weekly_error_pct": weekly_error(d)})
    return pd.DataFrame(rows)


def main():
    raw = du.load_sales_raw()
    history, _ = du.clean_sales(raw)
    cal = du.load_calendar()
    models = fit_models(history)
    weather = typical_weather(history)
    fc = build_forecast(models, cal, weather)
    out = fc[["date", "store_id", "total_sales"]].rename(columns={"total_sales": "forecast_total_sales"})
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["forecast_total_sales"] = out["forecast_total_sales"].round(2)
    out = out.sort_values(["date", "store_id"])
    out.to_csv("forecast_2026.csv", index=False)
    print(f"Wrote forecast_2026.csv with {len(out)} rows")


if __name__ == "__main__":
    main()
