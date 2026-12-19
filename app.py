"""Gull & Grind sales dashboard (Streamlit).

Run with:  streamlit run app.py
Pages: Overview, Trends, Patterns, Weather, Efficiency, 2026 forecast, About the data.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import data_utils as du
import forecast_model as fm

st.set_page_config(page_title="Gull & Grind dashboard", page_icon="☕", layout="wide")
alt.data_transformers.disable_max_rows()

PAGES = ["Overview", "Trends", "Patterns", "Weather", "Efficiency", "2026 forecast", "About the data"]
# One fixed colour per store, so a store keeps its colour on every chart.
STORE_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BROCK_LABELS = {"classes": "Classes", "reading_week": "Reading week", "exams": "Exams",
                "summer_session": "Summer session", "break": "Break"}
PRODUCT_LABELS = {"customers": "Customers", "coffee_sales": "Coffee", "ice_cream_sales": "Ice cream",
                  "food_sales": "Food", "total_sales": "Total sales"}


# ------------------------------------------------------------------ data ---
@st.cache_data
def get_data():
    """Load and clean everything once."""
    stores = du.load_stores()
    history, notes = du.clean_sales(du.load_sales_raw())
    calendar = du.load_calendar()
    return stores, history, calendar, notes


@st.cache_resource
def get_models(_history):
    return fm.fit_models(_history)


@st.cache_data
def get_backtest(_history):
    return fm.backtest(_history, 2025)


def money(x):
    return f"${x:,.0f}"


def pct_text(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:+.1f}%"


def store_color_scale(names):
    return alt.Scale(domain=names, range=STORE_PALETTE[:len(names)])


def period_start(dates, freq):
    """First day of the day/week (Monday)/month that each date falls in."""
    if freq == "Daily":
        return dates
    code = "W-SUN" if freq == "Weekly" else "M"
    return dates.dt.to_period(code).dt.start_time


def safe_ratio(num, den):
    return np.nan if den in (0, None) or pd.isna(den) else num / den


def kpis(d):
    """The four headline numbers for a set of daily rows (open days with data only)."""
    d = du.open_days(d)
    sales, cust, hours = d["total_sales"].sum(), d["customers"].sum(), d["staff_hours"].sum()
    return {"sales": sales, "customers": cust,
            "per_customer": safe_ratio(sales, cust), "per_hour": safe_ratio(cust, hours)}


def change(new, old):
    return np.nan if pd.isna(old) or old == 0 else (new / old - 1) * 100


# --------------------------------------------------------------- sidebar ---
stores_df, history, calendar, notes = get_data()
store_names = stores_df["store_name"].tolist()
name_by_id = stores_df.set_index("store_id")["store_name"].to_dict()
history["store_name"] = history["store_id"].map(name_by_id)
color_scale = store_color_scale(store_names)

st.sidebar.title("☕ Gull & Grind")
page = st.sidebar.radio("Page", PAGES)
st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
chosen_stores = st.sidebar.multiselect("Stores", store_names, default=store_names,
                                       help="Pick one or more stores. Every chart updates.")
min_date, max_date = history["date"].min().date(), history["date"].max().date()
date_range = st.sidebar.date_input("Dates", value=(pd.Timestamp("2025-01-01").date(), max_date),
                                   min_value=min_date, max_value=max_date,
                                   help="Pick a start and an end date. History runs 2022 to 2025.")
measure = st.sidebar.selectbox("What to measure", list(du.MEASURES), format_func=du.MEASURES.get)
measure_label = du.MEASURES[measure]
if page == "2026 forecast":
    st.sidebar.caption("The date range and measure do not change the forecast page. "
                       "Pick stores here and use the controls on the page.")

if not chosen_stores:
    st.warning("Pick at least one store in the sidebar.")
    st.stop()
if not (isinstance(date_range, tuple) and len(date_range) == 2):
    st.info("Pick an end date in the sidebar to continue.")
    st.stop()

start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
chosen_ids = stores_df[stores_df["store_name"].isin(chosen_stores)]["store_id"].tolist()
mine = history[history["store_id"].isin(chosen_ids)]                      # chosen stores, all dates
view = mine[(mine["date"] >= start) & (mine["date"] <= end)]              # chosen stores and dates
open_view = du.open_days(view)

st.title(page)


# -------------------------------------------------------------- overview ---
def page_overview():
    prior_start, prior_end = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    prior = mine[(mine["date"] >= prior_start) & (mine["date"] <= prior_end)]
    # Only compare stores that were already open at the start of the earlier period.
    comparable = stores_df[(stores_df["opened"] <= prior_start) &
                           stores_df["store_id"].isin(chosen_ids)]["store_id"].tolist()
    now_all = kpis(view)
    now_cmp = kpis(view[view["store_id"].isin(comparable)])
    before = kpis(prior[prior["store_id"].isin(comparable)])
    st.caption(f"{start:%b %d, %Y} to {end:%b %d, %Y}. Arrows compare with the same dates a year earlier.")

    c1, c2, c3, c4 = st.columns(4)
    deltas = {k: change(now_cmp[k], before[k]) for k in now_cmp}

    def show(col, label, value, key, help_text):
        d = deltas[key]
        col.metric(label, value, None if pd.isna(d) else f"{d:+.1f}% vs year earlier", help=help_text)

    show(c1, "Total sales", money(now_all["sales"]), "sales", "Sales on open days, in Canadian dollars.")
    show(c2, "Customers", f"{now_all['customers']:,.0f}", "customers", "Number of customer transactions.")
    show(c3, "Sales per customer", f"${now_all['per_customer']:.2f}", "per_customer",
         "Total sales divided by customers.")
    show(c4, "Customers per staff hour", f"{now_all['per_hour']:.2f}", "per_hour",
         "How many customers each paid staff hour serves.")
    missing_cmp = [name_by_id[s] for s in chosen_ids if s not in comparable]
    if missing_cmp:
        st.caption("Not in the year-earlier comparison (not open a year before the start date): "
                   + ", ".join(missing_cmp) + ".")

    left, right = st.columns([3, 2])
    with left:
        # Bar chart: selected measure by store, this period vs a year earlier.
        cur = view.groupby("store_name")[measure].sum(min_count=1).rename("This period")
        prv = prior[prior["store_id"].isin(comparable)].groupby("store_name")[measure].sum(min_count=1)
        tbl = pd.concat([cur, prv.rename("Year earlier")], axis=1).reset_index()
        long = tbl.melt("store_name", var_name="Period", value_name="value").dropna()
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("store_name:N", title=None, sort=store_names),
            x=alt.X("value:Q", title=measure_label),
            yOffset=alt.YOffset("Period:N", sort=["This period", "Year earlier"]),
            color=alt.Color("Period:N", title=None, sort=["This period", "Year earlier"],
                            scale=alt.Scale(domain=["This period", "Year earlier"], range=["#257de0", "#b7c4d6"])),
            tooltip=["store_name", "Period", alt.Tooltip("value:Q", format=",.0f", title=measure_label)],
        ).properties(title=f"{measure_label} by store, this period and a year earlier", height=300)
        st.altair_chart(chart, width="stretch")
        st.caption("Longer bars mean more. The grey bar is the same dates one year earlier "
                   "(missing for stores that were not yet open).")
    with right:
        coords = stores_df[stores_df["store_id"].isin(chosen_ids)].copy()
        sales_by_store = view.groupby("store_id")["total_sales"].sum()
        coords["size"] = 400 + 2600 * coords["store_id"].map(sales_by_store).fillna(0) / max(sales_by_store.max(), 1)
        coords["color"] = coords["store_name"].map(dict(zip(store_names, STORE_PALETTE)))
        st.subheader("Where the stores are")
        st.map(coords, latitude="latitude", longitude="longitude", size="size", color="color")
        st.caption("Bigger circles are stores with more total sales in the selected dates.")

    # Summary table by store.
    rows = []
    for sid in chosen_ids:
        a = kpis(view[view["store_id"] == sid])
        p = kpis(prior[prior["store_id"] == sid]) if sid in comparable else None
        rows.append({"Store": name_by_id[sid], "Total sales ($)": a["sales"], "Customers": a["customers"],
                     "Sales per customer ($)": a["per_customer"], "Customers per staff hour": a["per_hour"],
                     "Sales vs year earlier (%)": change(a["sales"], p["sales"]) if p else np.nan})
    st.subheader("Each store at a glance")
    st.dataframe(pd.DataFrame(rows).set_index("Store"), width="stretch", column_config={
        "Total sales ($)": st.column_config.NumberColumn(format="$%,d"),
        "Customers": st.column_config.NumberColumn(format="%,d"),
        "Sales per customer ($)": st.column_config.NumberColumn(format="$%.2f"),
        "Customers per staff hour": st.column_config.NumberColumn(format="%.2f"),
        "Sales vs year earlier (%)": st.column_config.NumberColumn(format="%+.1f%%"),
    })
    st.caption("Read across a row to see how one store is doing. A dash or None means there is no year-earlier data to compare with.")


# ---------------------------------------------------------------- trends ---
def page_trends():
    c1, c2 = st.columns(2)
    freq = c1.radio("Group the days into", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    how = c2.radio("Show", ["Total", "Average per open day"], horizontal=True)
    d = view.assign(period=period_start(view["date"], freq))
    if how == "Total":
        g = d.groupby(["period", "store_name"])[measure].sum(min_count=1).reset_index()
    else:
        g = du.open_days(d).groupby(["period", "store_name"])[measure].mean().reset_index()
    g = g.dropna()
    x_title = {"Daily": "Date", "Weekly": "Week starting (Monday)", "Monthly": "Month"}[freq]
    y_title = measure_label if how == "Total" else f"{measure_label}, average per open day"
    chart = alt.Chart(g).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=20) if freq == "Monthly" else False).encode(
        x=alt.X("period:T", title=x_title),
        y=alt.Y(f"{measure}:Q", title=y_title, scale=alt.Scale(zero=True)),
        color=alt.Color("store_name:N", title="Store", scale=color_scale),
        tooltip=[alt.Tooltip("store_name:N", title="Store"), alt.Tooltip("period:T", title=x_title),
                 alt.Tooltip(f"{measure}:Q", title=y_title, format=",.0f")],
    ).properties(title=f"{y_title}, {freq.lower()}", height=420).interactive(bind_y=False)
    st.altair_chart(chart, width="stretch")
    st.caption("Each line is one store; look for seasons (hills in summer), steady growth, or gaps "
               "where a store was closed. Drag to zoom in, double-click to reset.")


# -------------------------------------------------------------- patterns ---
def category_column(d, by):
    if by == "Day of week":
        return d["weekday"], WEEKDAYS
    if by == "Month":
        return d["month_name"], MONTHS
    if by == "Holiday":
        names = sorted(d.loc[d["holiday"] != "", "holiday"].unique(),
                       key=lambda h: d.loc[d["holiday"] == h, "date"].dt.dayofyear.mean())
        return d["holiday"].replace("", "Ordinary day"), ["Ordinary day"] + names
    if by == "Festival":
        names = sorted(d.loc[d["event"] != "", "event"].unique(),
                       key=lambda e: d.loc[d["event"] == e, "date"].dt.dayofyear.mean())
        return d["event"].replace("", "No festival"), ["No festival"] + names
    labels = d["brock_session"].map(BROCK_LABELS)
    return labels, list(BROCK_LABELS.values())


def page_patterns():
    c1, c2 = st.columns(2)
    by = c1.radio("Compare the average day by", ["Day of week", "Month", "Holiday", "Festival", "Brock calendar"],
                  horizontal=True)
    show_as = c2.radio("Show as", ["Average per open day", "Index (100 = the store's typical day)"], horizontal=True)
    d = open_view
    if d.empty:
        st.info("No open days with data for these filters.")
        return
    cat, order = category_column(d, by)
    d = d.assign(category=cat)
    g = d.groupby(["store_name", "category"])[measure].mean().reset_index()
    overall = d.groupby("store_name")[measure].mean()
    g["index"] = g[measure] / g["store_name"].map(overall) * 100
    value, y_title = (measure, f"{measure_label}, average per open day") if show_as.startswith("Average") \
        else ("index", f"{measure_label}, index (100 = typical day)")
    order = [o for o in order if o in set(g["category"])]
    chart = alt.Chart(g).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("category:N", sort=order, title=by if by != "Brock calendar" else "Brock University calendar",
                axis=alt.Axis(labelAngle=-35 if len(order) > 7 else 0)),
        xOffset=alt.XOffset("store_name:N", sort=store_names),
        y=alt.Y(f"{value}:Q", title=y_title),
        color=alt.Color("store_name:N", title="Store", scale=color_scale),
        tooltip=[alt.Tooltip("store_name:N", title="Store"), alt.Tooltip("category:N", title=by),
                 alt.Tooltip(f"{value}:Q", title=y_title, format=",.1f")],
    ).properties(title=f"{y_title}, by {by.lower()}", height=420)
    st.altair_chart(chart, width="stretch")
    st.caption("Taller bars are busier days. Only days the store was open are counted, "
               "so closed days never make a period look slow.")
    idx = g.groupby("category")["index"].mean()
    if len(idx) > 1:
        st.info(f"On average across the selected stores, **{idx.idxmax()}** is the busiest group "
                f"({idx.max():.0f}) and **{idx.idxmin()}** the quietest ({idx.min():.0f}), "
                f"where 100 is a typical day.")


# --------------------------------------------------------------- weather ---
def weather_effect_table(all_open, rainy_mm, warm_c, lo, hi):
    """% difference from a typical day (same store, weekday, month) on rainy / warm days."""
    d = all_open.copy()
    cols = ["customers", "coffee_sales", "ice_cream_sales", "food_sales", "total_sales"]
    key = ["store_id", "month", "weekday"]
    for c in cols:
        d[c + "_ratio"] = d[c] / d.groupby(key)[c].transform("mean")
    d = d[(d["date"] >= lo) & (d["date"] <= hi)]
    rainy, warm = d[d["precip_mm"] > rainy_mm], d[d["temp_high_c"] >= warm_c]
    out = {}
    for label, sub in [("rain", rainy), ("warm", warm)]:
        t = sub.groupby("store_name")[[c + "_ratio" for c in cols]].mean() - 1
        t.columns = [PRODUCT_LABELS[c] for c in cols]
        out[label] = (t * 100).round(1)
    return out


def page_weather():
    if open_view.empty:
        st.info("No open days with data for these filters.")
        return
    t_min, t_max = int(np.floor(history["temp_high_c"].min())), int(np.ceil(history["temp_high_c"].max()))
    c1, c2, c3 = st.columns(3)
    t_range = c1.slider("Temperatures to show (°C)", t_min, t_max, (t_min, t_max))
    rainy_mm = c2.slider("A day counts as rainy above (mm of rain or snow)", 0.0, 10.0, 1.0, 0.5)
    warm_c = c3.slider("A day counts as warm from (°C)", 10, 35, 25)

    d = open_view[open_view["temp_high_c"].between(*t_range)]
    base = alt.Chart(d)
    points = base.mark_circle(size=18, opacity=0.35).encode(
        x=alt.X("temp_high_c:Q", title="Daily high temperature (°C)"),
        y=alt.Y(f"{measure}:Q", title=measure_label),
        color=alt.Color("store_name:N", legend=None, scale=color_scale),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("store_name:N", title="Store"),
                 alt.Tooltip("temp_high_c:Q", title="High (°C)", format=".1f"),
                 alt.Tooltip(f"{measure}:Q", title=measure_label, format=",.0f")])
    trend = base.mark_line(strokeWidth=3, color="#222222").transform_regression(
        "temp_high_c", measure, method="poly", order=2, groupby=["store_name"]).encode(
        x="temp_high_c:Q", y=f"{measure}:Q")
    scatter = alt.layer(points, trend, data=d).facet(
        facet=alt.Facet("store_name:N", title=None, sort=store_names), columns=3
    ).properties(title=f"{measure_label} against the day's high temperature, store by store")
    st.altair_chart(scatter, width="stretch")
    st.caption("Each dot is one open day; the dark line is the typical pattern. A line that climbs "
               "to the right means the store sells more when it is warm.")

    # Rainy vs dry averages.
    dd = open_view.assign(Weather=np.where(open_view["precip_mm"] > rainy_mm, "Rainy or snowy day", "Dry day"))
    g = dd.groupby(["store_name", "Weather"])[measure].mean().reset_index()
    bars = alt.Chart(g).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("store_name:N", title=None, sort=store_names, axis=alt.Axis(labelAngle=0, labelLimit=140)),
        xOffset=alt.XOffset("Weather:N", sort=["Dry day", "Rainy or snowy day"]),
        y=alt.Y(f"{measure}:Q", title=f"{measure_label}, average per open day"),
        color=alt.Color("Weather:N", title=None, sort=["Dry day", "Rainy or snowy day"],
                        scale=alt.Scale(domain=["Dry day", "Rainy or snowy day"], range=["#f2a600", "#257de0"])),
        tooltip=[alt.Tooltip("store_name:N", title="Store"), "Weather",
                 alt.Tooltip(f"{measure}:Q", title=measure_label, format=",.1f")],
    ).properties(title=f"{measure_label} on rainy and dry days (average open day)", height=340)
    st.altair_chart(bars, width="stretch")
    st.caption("Compare the two bars for each store: a big gap means rain matters a lot there. "
               "This raw comparison also reflects the season, so see the tables below for a fairer one.")

    st.subheader("How much does weather matter, by store and product?")
    all_open = du.open_days(mine)
    eff = weather_effect_table(all_open, rainy_mm, warm_c, start, end)
    cfg = {c: st.column_config.NumberColumn(format="%+.0f%%") for c in PRODUCT_LABELS.values()}
    left, right = st.columns(2)
    left.markdown(f"**Rainy days** (more than {rainy_mm:g} mm)")
    left.dataframe(eff["rain"], width="stretch", column_config=cfg)
    right.markdown(f"**Warm days** ({warm_c} °C or hotter)")
    right.dataframe(eff["warm"], width="stretch", column_config=cfg)
    st.caption("Each number compares those days with a typical day at the same store on the same weekday "
               "and month, so seasons and weekends do not distort it. For example -30% means 30% lower.")


# ------------------------------------------------------------ efficiency ---
def promo_lift(d):
    """Promotion days vs ordinary days of the same weekday, per store (% difference)."""
    d = d.copy()
    d["Customers"] = d["customers"]
    d["Coffee sales"] = d["coffee_sales"]
    d["Total sales"] = d["total_sales"]
    d["Sales per customer"] = d["sales_per_customer"]
    cols = ["Customers", "Coffee sales", "Total sales", "Sales per customer"]
    rows = []
    for sid, s in d.groupby("store_id"):
        normal = s[s["promo"] == 0].groupby("weekday")[cols].mean()
        promo = s[s["promo"] == 1]
        if promo.empty or normal.empty:
            continue
        base = normal.reindex(promo["weekday"]).set_axis(promo.index)
        lift = (promo[cols] / base - 1).mean() * 100
        rows.append({"Store": name_by_id[sid], "Promotion days": len(promo), **lift.to_dict()})
    return pd.DataFrame(rows)


def page_efficiency():
    if open_view.empty:
        st.info("No open days with data for these filters.")
        return
    metric = st.radio("Efficiency measure", ["Sales per customer ($)", "Customers per staff hour"], horizontal=True)
    d = open_view.assign(month_start=open_view["date"].dt.to_period("M").dt.start_time)
    agg = d.groupby(["month_start", "store_name"]).agg(sales=("total_sales", "sum"), cust=("customers", "sum"),
                                                       hours=("staff_hours", "sum")).reset_index()
    agg["value"] = np.where(metric.startswith("Sales"), agg["sales"] / agg["cust"], agg["cust"] / agg["hours"])
    chart = alt.Chart(agg.dropna()).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=20)).encode(
        x=alt.X("month_start:T", title="Month"),
        y=alt.Y("value:Q", title=metric, scale=alt.Scale(zero=False)),
        color=alt.Color("store_name:N", title="Store", scale=color_scale),
        tooltip=[alt.Tooltip("store_name:N", title="Store"), alt.Tooltip("month_start:T", title="Month", format="%b %Y"),
                 alt.Tooltip("value:Q", title=metric, format=".2f")],
    ).properties(title=f"{metric}, by month", height=380)
    st.altair_chart(chart, width="stretch")
    st.caption("Higher is better for both measures. Sales per customer rises when prices go up or customers "
               "buy more; customers per staff hour falls when a store is overstaffed for its traffic.")

    st.subheader("Do promotion days pay off?")
    lift = promo_lift(open_view)
    if lift.empty:
        st.info("There are no promotion days in these filters. Widen the dates.")
        return
    long = lift.melt(["Store", "Promotion days"], var_name="Measure", value_name="pct")
    measures = ["Customers", "Coffee sales", "Total sales", "Sales per customer"]
    mchart = alt.Chart(long).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("Store:N", sort=store_names, title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
        xOffset=alt.XOffset("Measure:N", sort=measures),
        y=alt.Y("pct:Q", title="Difference from ordinary same-weekday days (%)"),
        color=alt.Color("Measure:N", title=None, sort=measures,
                        scale=alt.Scale(domain=measures, range=STORE_PALETTE[:4])),
        tooltip=["Store", "Promotion days", "Measure", alt.Tooltip("pct:Q", title="Difference (%)", format="+.1f")],
    ).properties(title="Promotion days compared with ordinary days of the same weekday", height=340)
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#666666").encode(y="y:Q")
    st.altair_chart(mchart + zero, width="stretch")
    st.caption("Bars above zero mean promotion days did better than ordinary days of the same weekday. "
               "Sales are recorded after the 10% coffee discount, so a positive total-sales bar means the "
               "promotion more than paid for itself in revenue (profit also depends on costs).")
    best = lift.loc[lift["Total sales"].idxmax()]
    worst = lift.loc[lift["Total sales"].idxmin()]
    st.info(f"Promotions lifted total sales most at **{best['Store']}** ({best['Total sales']:+.1f}%) "
            f"and least at **{worst['Store']}** ({worst['Total sales']:+.1f}%).")
    st.dataframe(lift.set_index("Store").round(1), width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%+.1f%%") for c in measures})


# -------------------------------------------------------------- forecast ---
def aggregate_period(df, value, freq):
    """Sum a daily table into full weeks (Mon-Sun) or months."""
    d = df.copy()
    d["period"] = period_start(d["date"], freq)
    return d.groupby(["period", "store_id"])[value].sum().reset_index()


def full_periods(freq, year):
    """Period start dates for `year` that are complete (full Mon-Sun weeks, or all months)."""
    if freq == "Monthly":
        return pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS")
    first = pd.Timestamp(f"{year}-01-01")
    mondays = pd.date_range(first, f"{year}-12-31", freq="W-MON")
    return mondays[mondays + pd.Timedelta(days=6) <= pd.Timestamp(f"{year}-12-31")]


def page_forecast():
    models = get_models(history)
    weather_typical = fm.typical_weather(history, 2026)

    st.markdown("Pick a weather scenario, then see the forecast next to last year. "
                "The default settings (no change) give the **typical-weather forecast** that is saved in `forecast_2026.csv`.")
    c1, c2, c3 = st.columns([2, 2, 2])
    month_pick = c1.multiselect("Months the weather change applies to", MONTHS, default=["Jun", "Jul", "Aug"])
    shift = c2.slider("Warmer or cooler than usual (°C)", -5.0, 5.0, 0.0, 0.5,
                      help="0 = typical temperatures. +3 means highs are 3 degrees warmer every day in those months.")
    rain = c3.slider("How often it rains (1.0 = typical)", 0.5, 2.0, 1.0, 0.1,
                     help="2.0 means twice as many rainy days as usual; 0.5 means half as many.")
    c4, c5 = st.columns(2)
    freq = c4.radio("Group the days into", ["Monthly", "Weekly"], horizontal=True)
    what = c5.radio("Forecast", ["Total sales ($)", "Customers"], horizontal=True)
    value = "total_sales" if what.startswith("Total") else "customers"

    months = [MONTHS.index(m) + 1 for m in month_pick]
    scenario = fm.apply_weather_scenario(weather_typical, shift, rain, months)
    fc = fm.build_forecast(models, calendar, scenario)
    fc_typical = fm.build_forecast(models, calendar, weather_typical)
    fc = fc[fc["store_id"].isin(chosen_ids)]
    fc_typical = fc_typical[fc_typical["store_id"].isin(chosen_ids)]

    # Headline numbers.
    actual_2025 = history[(history["year"] == 2025) & history["store_id"].isin(chosen_ids)]
    tot_fc, tot_typ, tot_act = fc[value].sum(), fc_typical[value].sum(), actual_2025[value].sum()
    fmt = money if value == "total_sales" else (lambda x: f"{x:,.0f}")
    m1, m2, m3 = st.columns(3)
    m1.metric(f"2026 forecast ({what.split(' (')[0].lower()})", fmt(tot_fc), f"{change(tot_fc, tot_act):+.1f}% vs 2025 actual")
    m2.metric("2025 actual", fmt(tot_act))
    m3.metric("This scenario vs typical weather", fmt(tot_fc - tot_typ), f"{change(tot_fc, tot_typ):+.1f}%")
    st.caption("2026 includes the 3% price increase on April 1. Totals cover the stores selected in the sidebar.")

    # Chart: 2025 actual and 2026 forecast on one timeline.
    act = aggregate_period(actual_2025.assign(customers=actual_2025["customers"]), value, freq)
    act = act[act["period"].isin(full_periods(freq, 2025))].assign(kind="2025 actual")
    fct = aggregate_period(fc, value, freq)
    fct = fct[fct["period"].isin(full_periods(freq, 2026))].assign(kind="2026 forecast")
    both = pd.concat([act, fct]).assign(store_name=lambda d: d["store_id"].map(name_by_id))
    y_title = f"{what.split(' (')[0]}{' ($ CAD)' if value == 'total_sales' else ' (transactions)'} per {freq.lower()[:-2]}"
    chart = alt.Chart(both).mark_line(strokeWidth=2).encode(
        x=alt.X("period:T", title=f"{'Month' if freq == 'Monthly' else 'Week starting (Monday)'}"),
        y=alt.Y("value_:Q", title=y_title, scale=alt.Scale(zero=True)),
        color=alt.Color("store_name:N", title="Store", scale=color_scale),
        strokeDash=alt.StrokeDash("kind:N", title=None, sort=["2025 actual", "2026 forecast"],
                                  scale=alt.Scale(domain=["2025 actual", "2026 forecast"], range=[[1, 0], [6, 4]])),
        tooltip=[alt.Tooltip("store_name:N", title="Store"), alt.Tooltip("kind:N", title="Series"),
                 alt.Tooltip("period:T", title="Period starting"), alt.Tooltip("value_:Q", title=y_title, format=",.0f")],
    ).transform_calculate(value_=f"datum.{value}").properties(
        title=f"2025 actual and 2026 forecast, {freq.lower()} ({what.split(' (')[0].lower()})", height=420)
    st.altair_chart(chart, width="stretch")
    st.caption("Solid lines are what happened in 2025; dashed lines are the 2026 forecast. "
               + ("Only full Monday-to-Sunday weeks are shown." if freq == "Weekly" else
                  "A flat zero stretch means the store is planned to be closed."))

    # Table with the numbers.
    prior = aggregate_period(history[history["store_id"].isin(chosen_ids)], value, freq)
    fcast = aggregate_period(fc, value, freq)
    fcast = fcast[fcast["period"].isin(full_periods(freq, 2026))].copy()
    shift_by = pd.DateOffset(years=1) if freq == "Monthly" else pd.Timedelta(days=364)
    fcast["prior_period"] = fcast["period"] - shift_by
    tab = fcast.merge(prior.rename(columns={"period": "prior_period", value: "actual_2025"}),
                      on=["prior_period", "store_id"], how="left")
    tab["Change (%)"] = (tab[value] / tab["actual_2025"].replace(0, np.nan) - 1) * 100
    tab["Store"] = tab["store_id"].map(name_by_id)
    label = "Month" if freq == "Monthly" else "Week starting"
    tab[label] = tab["period"].dt.strftime("%b %Y" if freq == "Monthly" else "%b %d, %Y")
    tab = tab.rename(columns={"actual_2025": "2025 actual", value: "2026 forecast"})
    tab = tab[[label, "Store", "2025 actual", "2026 forecast", "Change (%)"]]
    st.subheader("The numbers")
    nf = "$%,d" if value == "total_sales" else "%,d"
    st.dataframe(tab, width="stretch", hide_index=True, column_config={
        "2025 actual": st.column_config.NumberColumn(format=nf),
        "2026 forecast": st.column_config.NumberColumn(format=nf),
        "Change (%)": st.column_config.NumberColumn(format="%+.1f%%")})
    st.caption("Each row compares one period with the same period a year earlier "
               "(weeks line up by weekday). 'Change' is blank where a store was closed last year.")

    # Method, fit and price increase.
    st.subheader("How the forecast is made")
    st.markdown(
        "**Method.** Each store has its own pair of regressions on its daily history. One explains "
        "**customers** and the other **spend per customer**, using day of week, month, holidays, festivals, "
        "promotions, the Brock calendar, temperature and whether it rained. Forecast sales = customers x spend per customer. "
        "Closed days in the 2026 plan are forecast at zero. By default the weather is the average for that date in 2022-2025.")
    st.markdown(
        "**Price increase.** Menu prices went up in steps in past years, and those steps live in spend per customer. "
        "We hold spend per customer at its 2025 level and multiply it by 1.03 from April 1, 2026. Customer traffic is "
        "forecast separately (2025 level plus half of its recent growth; Jan-Mar gets its own yearly level because winter has been "
        "growing faster), so the 3% is counted once.")
    fit = fm.model_fit_table(models, stores_df)
    st.markdown("**How well does it fit the past?**")
    st.dataframe(fit.set_index("Store"), width="stretch")
    st.caption("R-squared runs from 0 to 1. For example 0.90 means the model explains about 90% of the day-to-day "
               "ups and downs in that store's history; the rest is random noise it cannot predict.")
    bt = get_backtest(history)
    if not bt.empty:
        bt["Store"] = bt["store_id"].map(name_by_id)
        st.markdown(f"**Test on last year.** Using only data up to 2024 and typical weather, the model's average weekly "
                    f"error for 2025 was **{bt['weekly_error_pct'].mean():.1f}%** across four stores "
                    f"({', '.join(f'{r.Store}: {r.weekly_error_pct:.1f}%' for r in bt.itertuples())}). "
                    "Part of that error is real weather, which no forecast knows in advance. "
                    "Niagara Falls is left out of the test because it opened in mid-2024.")


# ----------------------------------------------------------------- about ---
def page_about():
    n_closed = notes["closed_days"]
    st.markdown(
        "Four years of daily sales for five stores, 2022 to 2025 (simulated data). "
        f"There are **{notes['rows']:,} store-days** in total.")
    st.subheader("Closed days")
    closed = pd.Series(notes["closed_by_store"]).rename("Closed days").to_frame()
    st.dataframe(closed, width="stretch")
    st.markdown(
        f"**{n_closed:,} store-days were closed.** Port Dalhousie closes every November to March, the Brock store "
        "closes most weekends and holidays, and the other stores close a few days a year (mostly Christmas). "
        "The file records closed days as zero sales. **What we did:** a closed day is not a slow day, so we "
        "treat its sales, customers and staff hours as blank and leave it out of every average and chart. "
        "In the 2026 forecast, planned closed days get a forecast of zero.")
    st.subheader("Missing values")
    miss = notes["missing_sales_rows"].copy()
    miss["date"] = miss["date"].dt.strftime("%b %d, %Y")
    miss.columns = ["Date", "Store"]
    st.markdown(
        f"**Sales and customers: {len(miss)} open days have no value** (all five numbers are blank together; "
        "staff hours are present). A blank is not a zero, so these days are left out of averages and totals. "
        "Each is one day among thousands, so leaving them out changes nothing noticeable.")
    st.dataframe(miss, width="stretch", hide_index=True)
    st.markdown(
        f"**Temperature: {notes['missing_temp_rows']} store-days have no high temperature**, which is "
        f"{notes['missing_temp_dates']} calendar dates (weather is one regional series, so every store is missing the "
        "same dates). **What we did:** filled each date by drawing a straight line between the days before and after.")
    st.markdown("Holiday and festival columns are blank on ordinary days. That is normal, not missing data.")
    st.subheader("Things to keep in mind")
    st.markdown(
        "- **Niagara Falls Clifton Hill** opened on May 17, 2024, so it has less history. The forecast uses only its 2025 "
        "full year, because 2024 was a start-up year that does not look like 2026.\n"
        "- **Port Dalhousie** is seasonal (April to October), so its yearly comparisons use only open months.\n"
        "- Prices rose in steps in earlier years, so sales per customer drifts up over time; the 2026 forecast adds the announced "
        "3% on April 1, 2026.\n"
        "- The date range in the sidebar starts at 2025 by default so the year-earlier comparison has a full year behind it.")


PAGE_FUNCS = {"Overview": page_overview, "Trends": page_trends, "Patterns": page_patterns,
              "Weather": page_weather, "Efficiency": page_efficiency, "2026 forecast": page_forecast,
              "About the data": page_about}
PAGE_FUNCS[page]()
