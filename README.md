# Eurostat Macroeconomic Dashboard

An interactive Python web dashboard built with **Streamlit** and **Plotly** that pulls live European macroeconomic indicators directly from the **Eurostat Dissemination Statistics API v1.0** (JSON-stat 2.0 format).

## Dashboard Sections

1. **📊 Inflation (HICP)** — `prc_hicp_minr` & `prc_hicp_iw`
   - Eurostat Euro-indicators release view (headline KPIs, component bar chart, Table 1 with item weights in ‰, Table 2 country comparison with `e` estimated flags).
   - Multi-country & component time-series trends (Annual, Monthly, 12-month moving average, Index `2025=100` / `2015=100`), COICOP 2018 divisions (`CP01`–`CP13`), weighted percentage-point contributions, country rankings, momentum scatter plot, and heatmap.
2. **🏛️ GDP & Growth** — `namq_10_gdp`, `nasa_10_nf_tr`, `gov_10a_main`, & `gov_10dd_edpt1`
   - Seasonally & calendar adjusted (`SCA`) quarterly Real GDP growth (YoY & QoQ), expenditure components (Household Consumption, Government Consumption, Investment/GFCF, Inventories `P52_P53`, Exports, Imports), and GDP Deflator.
   - **Contributions to GDP Growth:** Dedicated YoY & QoQ percentage-point decomposition using official Eurostat contributions (`CON_PPCH_SM` / `CON_PPCH_PRE`) with automatic lagged nominal-share × real-growth fallback for countries that omit official contributions (e.g., Germany `DE`, Netherlands `NL`), plus a toggle between Net Exports (`P6X7`) and gross Exports/Imports (`P6`/`P7`).
   - **Sectoral & Financial Balances (Godley Identity):** Annual net lending/borrowing (`B9` in `% of GDP`) from `nasa_10_nf_tr` verifying Private (`S11` + `S12` + `S14_S15`) + General Government (`S13`) + Rest of World (`S2`) = `0`, with 3-sector and 5-sector stacked decompositions and cross-country comparison.
   - **Fiscal Balances & Public Debt:** General Government (`S13`) fiscal balance (`B9`), primary balance (`B9 + D41PAY`), interest expenditure (`D41PAY`), revenue vs. expenditure (`TR` / `TE`), public investment (`P51G`), and Maastricht gross debt (`GD`) with 3% deficit / 60% debt reference bands.
   - Country rankings, YoY vs. QoQ momentum scatter plot, and Country × Quarter heatmap.
3. **💼 Wages & Labour Costs** — `lc_lci_r2_q` + `prc_hicp_minr`
   - Quarterly Wages & Salaries (`D11`), Total Labour Cost (`D1_D4_MD5`), and Non-Wage Labour Costs (`D12_D4_MD5`) across NACE Rev. 2 economic sectors (`B-S`, `B-N`, `B-E`, `C`, `F`, `G-N`, `O-S`).
   - **Estimated Real Wage Growth** computed in Python by matching quarterly nominal wage growth against quarterly-averaged HICP inflation.
4. **⚙️ Productivity & Income Shares** — `namq_10_lp_ulc`, `namq_10_gdp` (`PC_GDP`), `namq_10_a10_e`, & `nasq_10_ki`
   - **Adjusted & Unadjusted Wage / Profit Share:** Computes the **AMECO / European Commission standard Adjusted Wage Share** (`[D1 / (D1 + B2A3G)] × (Total Employment / Employees) × 100`) and Adjusted Profit Share (`100% − Adjusted Wage Share`) using quarterly employment (`EMP_DC`, `SAL_DC`) from `namq_10_a10_e` (selectable by **Persons** or **Hours worked**), with sidebar toggles to switch between *Adjusted (factor cost)*, *Adjusted (market prices)*, and *Unadjusted (% of GDP)*, plus Eurostat's Non-Financial Corporations Gross Profit Share (`B2G_B3G_RAT_S11`, % of GVA).
   - **Labour Productivity & Unit Labour Costs:** Real labour productivity per person (`RLPR_PER`) and per hour worked (`RLPR_HW`) alongside Nominal Unit Labour Costs (`NULC_PER`, `NULC_HW`), plus a cross-country **Competitiveness Quadrant** (Productivity vs. ULC).
5. **🏷️ Markups & Sellers' Inflation** — `nama_10_a64`, `nama_10_a64_e`, & `nasa_10_nf_tr` (`S11`)
   - **Kaleckian Markup & Counterfactual Decomposition:** Computes pure Non-Financial Corporate (`S11`) markups (`m = B2G / (D1 + P2)`) and self-employment-adjusted NACE A*64 sectoral markups (`1995–latest`), plus the exact Kaleckian constant-markup counterfactual (`h_const_m = m_base(1+j) / [1 + m_base(1+j)]`) separating **Cost-Ratio Pass-Through** (`Δh_cost_ratio`) from **Pure Markup Expansion** (`Δh_markup`).
   - Includes `TOTAL ex-Real Estate (L68)` series, sectoral markup shift rankings (`All Clean Sectors` vs. `Systemically Significant Upstream/Distribution`), and a collapsible **Methodology & Data Quality Audit** drawer.
6. **📈 Financial Markets, Spreads & Commodities** — `irt_lt_mcby_m`, Bundesbank `BBSSY`/`BBSDI`/`BBIG1`, ECB `YC`/`EST`/`FM`, FRED, & `yfinance`
   - 10Y sovereign yields & spreads vs. German Bund (`BTP–Bund`, `OAT–Bund`, `Bono–Bund`, daily `US–Bund`), term-structure curves (`ECB AAA`, `All-Issuer`, `US Treasury`, monthly EOM `EUR Swap Curve`), `2s10s` slopes, money-market & central bank policy corridors (`€STR`, `ECB DFR`, daily `Euribor`, `SOFR`, `Fed Funds`), and energy/metals/agriculture commodities (`TTF`, `Brent`, `WTI`, `Copper`, `Gold`, `Wheat`).
7. **🧭 Macro Overview (Cross-Indicators)** — Combines Inflation, GDP, Wages, Productivity, Income Shares, and Monthly Unemployment (`une_rt_m`)
   - 4-pillar macro scorecard & synchronized 2×2 macro monitor.
   - **Growth vs. Inflation Quadrant** and **Empirical Phillips Curve Explorer** (over time & cross-country).
   - Unified cross-country macroeconomic scorecard with CSV export and full API URL reproducibility.
8. **🤖 AI Macro Assistant** — Multi-provider (**Google Gemini** & **OpenAI**) with live data tool calling
   - Dedicated full-page multi-turn chat section plus a compact **"Ask AI about this view"** expander at the bottom of every other dashboard section.
   - Calls live dashboard data tools (`HICP`, `GDP & Sectoral/Fiscal Balances`, `Wages & Productivity`, `Kaleckian Markups`, `Financial Markets & Commodities`, and `Methodology`) and displays transparent tool-call traces on every reply.
   - Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in Streamlit Secrets (`.streamlit/secrets.toml` locally or **App Settings → Secrets** on Streamlit Community Cloud), or enter a key directly in the UI.

## Project Structure

```text
inflation_dashboard/
├── app.py                  # Main Streamlit entry point & sidebar filters
├── eurostat_client.py      # Eurostat JSON-stat 2.0 API client & data processors
├── views/
│   ├── shared.py           # Shared Eurostat theme palette & cached API wrappers
│   ├── inflation.py        # Inflation (HICP) section
│   ├── gdp.py              # GDP & Economic Growth section
│   ├── wages.py            # Wages & Labour Costs section
│   ├── productivity.py     # Productivity, ULC & Profit/Wage Share section
│   ├── markups.py          # Kaleckian Markups & Sellers' Inflation charts & audit
│   ├── markups_explainer.py# Detailed Theory, Data & Calculations Explainer page
│   └── macro.py            # Macro Overview & Cross-Indicators section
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

## Eurostat Data Sources

| Indicator | Eurostat Dataset | Frequency |
| :--- | :--- | :--- |
| HICP inflation rates & indices | [`prc_hicp_minr`](https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table?lang=en) | Monthly |
| HICP item weights (‰) | [`prc_hicp_iw`](https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_iw/default/table?lang=en) | Annual |
| GDP, expenditure & income shares | [`namq_10_gdp`](https://ec.europa.eu/eurostat/databrowser/view/namq_10_gdp/default/table?lang=en) | Quarterly |
| Wages & labour cost index | [`lc_lci_r2_q`](https://ec.europa.eu/eurostat/databrowser/view/lc_lci_r2_q/default/table?lang=en) | Quarterly |
| Labour productivity & unit labour costs | [`namq_10_lp_ulc`](https://ec.europa.eu/eurostat/databrowser/view/namq_10_lp_ulc/default/table?lang=en) | Quarterly |
| Employment & self-employment ratio | [`namq_10_a10_e`](https://ec.europa.eu/eurostat/databrowser/view/namq_10_a10_e/default/table?lang=en) | Quarterly |
| Corporate profit share (sector accounts) | [`nasq_10_ki`](https://ec.europa.eu/eurostat/databrowser/view/nasq_10_ki/default/table?lang=en) | Quarterly |
| Industry accounts by NACE A*64 | [`nama_10_a64`](https://ec.europa.eu/eurostat/databrowser/view/nama_10_a64/default/table?lang=en) | Annual |
| Industry employment by NACE A*64 | [`nama_10_a64_e`](https://ec.europa.eu/eurostat/databrowser/view/nama_10_a64_e/default/table?lang=en) | Annual |
| Non-financial sector accounts (`S11` markups & Godley sectoral balances `B9`) | [`nasa_10_nf_tr`](https://ec.europa.eu/eurostat/databrowser/view/nasa_10_nf_tr/default/table?lang=en) | Annual |
| General government revenue, expenditure & fiscal balance (`S13`) | [`gov_10a_main`](https://ec.europa.eu/eurostat/databrowser/view/gov_10a_main/default/table?lang=en) | Annual |
| General government Maastricht gross debt (`GD`, `% of GDP`) | [`gov_10dd_edpt1`](https://ec.europa.eu/eurostat/databrowser/view/gov_10dd_edpt1/default/table?lang=en) | Annual |
| Unemployment rates (total & youth) | [`une_rt_m`](https://ec.europa.eu/eurostat/databrowser/view/une_rt_m/default/table?lang=en) | Monthly |
