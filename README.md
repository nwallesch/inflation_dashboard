# Eurostat HICP Inflation Dashboard

An interactive Python web dashboard built with **Streamlit** and **Plotly** that pulls live Harmonised Index of Consumer Prices (HICP) data directly from the **Eurostat Dissemination Statistics API v1.0** (`prc_hicp_minr` and `prc_hicp_iw`).

## Features

- **Direct Eurostat API Integration (`eurostat_client.py`):** Queries Eurostat's JSON-stat 2.0 endpoints live, parses multi-dimensional observations into tidy `pandas` DataFrames, and preserves official Eurostat flags (such as `e` for flash estimates).
- **Interactive On-Page Filtering:** Select custom time periods, focus region/country (Euro area `EA`, `EU27`, or any individual country), country presets (EA21, Big 4, EU27, DACH, Nordics), metrics (Annual rate, Monthly rate, 12-month moving average, Index 2025=100, Index 2015=100), and COICOP 2018 categories.
- **Eurostat Release View:** Mirrors Eurostat's Euro indicators flash estimate layout with KPI cards, headline vs. main-component horizontal bar chart, Table 1 (components & item weights in ‰), and Table 2 (country comparison).
- **Time Series & Weighted Contributions:** Multi-country and multi-component trend lines (with optional 2.0% ECB target reference line) plus a stacked percentage-point contribution chart computed from HICP item weights.
- **Country Ranking, Momentum & Heatmap:** Sorted country rankings, an Annual vs. Monthly momentum scatter plot, and a Countries × Months heatmap.
- **CSV Export & API Transparency:** One-click CSV downloads for tables and raw filtered data, plus exact reproducible Eurostat API query URLs.

## Project Structure

```text
inflation_dashboard/
├── app.py                  # Streamlit + Plotly interactive dashboard
├── eurostat_client.py      # Eurostat JSON-stat 2.0 API client & table builders
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Eurostat-inspired light theme
└── .gitignore
```

## Quick Start

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the dashboard:**
   ```bash
   streamlit run app.py
   ```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repository, and set the main file path to `app.py`.
3. Streamlit Cloud will automatically install packages from `requirements.txt` and launch the app.

## Data Sources

- **HICP monthly data (rates & indices):** [`prc_hicp_minr`](https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table?lang=en)
- **HICP item weights (‰):** [`prc_hicp_iw`](https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_iw/default/table?lang=en)
