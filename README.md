# Gull & Grind Sales Dashboard

ECON 2P36 final project. A Streamlit dashboard for exploring four years (2022-2025) of daily sales at the five Gull & Grind Café & Creamery stores, plus a sales forecast for every store and day of 2026. The data are simulated.

## What the app does

The dashboard is built for an operations analyst who does not write code. Everything is done by clicking, choosing from menus and moving sliders:

- See how each store is doing and how it compares with a year earlier.
- Find the busy and quiet days, months, holidays, festivals and parts of the Brock calendar.
- See how much temperature and rain matter, by store and by product.
- Check efficiency (sales per customer, customers per staff hour) and whether promotion days pay off.
- Forecast 2026 by store, by week or month, and try a hotter, cooler, wetter or drier summer.

## How to run it

```
pip install -r requirements.txt
streamlit run app.py
```

The data are read from the `data/` folder. `forecast_2026.csv` is rebuilt by running `python forecast_model.py`.

## How to use each page

Use the left sidebar to choose the **page**, then the **stores**, the **dates** and **what to measure** (customers, total sales, or coffee, ice-cream or food sales). Every chart except the forecast page follows these filters.

- **Overview**: four headline numbers (total sales, customers, sales per customer, customers per staff hour), each compared with the same dates a year earlier. Below are a bar chart by store, a map of the stores and a summary table. Stores that were not open a year earlier are left out of the comparison.
- **Trends**: your chosen measure over time as daily, weekly or monthly totals (or averages per open day), with the stores on one chart.
- **Patterns**: the average open day by day of week, month, holiday, festival or Brock calendar. Switch to an index where 100 is that store's typical day.
- **Weather**: a scatter chart of the measure against the day's high temperature for each store, a rainy-versus-dry comparison, and tables showing how much rain and warm days change each product's sales. Three sliders set the temperature range and what counts as a rainy or a warm day.
- **Efficiency**: sales per customer and customers per staff hour by month, and a comparison of promotion days with ordinary days of the same weekday.
- **2026 forecast**: 2025 actual and 2026 forecast on one chart (weekly or monthly) with a table of the numbers. Sliders let you make the weather warmer or cooler (in chosen months) and rainier or drier. You can forecast total sales or customers (useful for staffing). The page also shows how well the model fits.
- **About the data**: closed days, missing values and what was done about them.

## Forecast method and model fit

Each store gets its own pair of regressions, because the stores behave like different businesses. One regression explains the log of **daily customers** and the other the log of **spend per customer** (sales divided by customers). Forecast sales = predicted customers x predicted spend per customer. The inputs are day of week, month, holidays, the three festivals, promotion days, the Brock calendar session, the day's high temperature (and its square) and whether it rained, plus a level for each year of history.

Key choices:

- **Closed days.** A day the 2026 calendar marks as closed is forecast at exactly zero.
- **Default weather.** Typical weather for each 2026 date is the average high temperature for that calendar date (plus or minus a week) over 2022-2025. For rain we use the share of days in that window with more than 1 mm of precipitation, and blend the rainy and dry forecasts by that probability. (Using average rainfall would have wrongly treated every day as rainy.)
- **Levels.** Stores have grown at different speeds, and Downtown fell in 2025, so older years do not describe 2026. The model uses the 2025 level and keeps half of the last year's customer growth going. January to March gets its own level for each year because winter traffic has grown faster. Niagara Falls opened in May 2024, so only its 2025 full year is used and no growth is assumed.
- **Price increase.** Menu prices rose in steps in earlier years, and those steps show up in spend per customer. We hold spend per customer at its 2025 level and multiply it by 1.03 from April 1, 2026. Customer growth is forecast separately, so the 3% is counted once.

**Model fit (R-squared).** R-squared shows the share of the day-to-day ups and downs in a store's history that the model explains.

| Store | Customers | Spend per customer |
| --- | --- | --- |
| Downtown St. Catharines | 0.80 | 0.85 |
| Port Dalhousie Waterfront | 0.91 | 0.91 |
| Niagara-on-the-Lake | 0.92 | 0.91 |
| Brock University Campus | 0.96 | 0.79 |
| Niagara Falls Clifton Hill | 0.94 | 0.93 |

**Out-of-sample test.** Using only data up to 2024 and typical weather, the average weekly percentage error for 2025 was about 8.3% across the four stores that had history (Downtown 8.1%, Port Dalhousie 11.1%, Niagara-on-the-Lake 7.4%, Brock 6.7%). Much of that error is real weather, which no forecast knows in advance. The test assumes the price level is known, as it is for 2026. Niagara Falls is left out because it had no earlier full year.

`forecast_2026.csv` holds the default (typical-weather) forecast: 1,825 rows, one per row of the 2026 calendar.

## Closed days and missing values

- **Closed days.** 1,111 store-days were closed (Port Dalhousie 605, Brock 478, Downtown 22, Niagara-on-the-Lake 4, Niagara Falls 2). The file records them as zeros, but a closed day is not a slow day, so they are turned into blanks and left out of every average and chart.
- **Missing sales.** 8 open days have no customers or sales. A missing value is not a zero, so they are left out of averages and totals and are listed on the About the data page.
- **Missing temperature.** 30 store-days (7 calendar dates, the same for every store because weather is regional) are filled by interpolating between the neighbouring days.
- Blank holiday and festival cells on ordinary days are normal and not treated as missing.

## AI-use statement

*(Edit this so it is true for you.)* I used **Claude (Sonnet 5.5, Claude desktop app)** as a coding assistant. It helped me plan the project, wrote first drafts of the code in `app.py`, `data_utils.py` and `forecast_model.py`, and drafted this README. I ran the app in GitHub Codespaces, reviewed and tested the code, and can explain how each part works.
