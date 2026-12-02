"""Multi-provider AI Macro Assistant engine (Google Gemini & OpenAI) with live data tools.

Pure-Python module (no Streamlit imports) using standard ``requests`` REST calls so no
heavy provider SDKs are required. Both Gemini and OpenAI receive the exact same tool
schemas and execute a bounded tool-calling loop against the dashboard's live Eurostat,
ECB, Bundesbank, FRED, and yfinance data functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Literal

import pandas as pd
import requests

from eurostat_client import (
    GEO_LABELS,
    compute_adjusted_income_shares,
    compute_gdp_growth_contributions,
    fetch_employment_data,
    fetch_fiscal_accounts_data,
    fetch_gdp_data,
    fetch_hicp_rates,
    fetch_income_shares_data,
    fetch_productivity_data,
    fetch_sectoral_balances_data,
    fetch_unemployment_data,
    fetch_wages_data,
    month_to_quarter,
)
from kalecki_markups import (
    compute_kaleckian_counterfactual,
    compute_s11_markups,
    fetch_nasa_s11,
)
from markets_analysis import (
    compute_cross_atlantic_spread,
    compute_money_market_spread,
    compute_sovereign_spreads,
    compute_yield_curve_slope,
)
from markets_data import (
    fetch_bundesbank_bund_10y,
    fetch_bundesbank_euribor,
    fetch_ecb_estr_and_policy,
    fetch_ecb_yield_curves,
    fetch_eurostat_sovereign_yields,
    fetch_fred_money_market,
    fetch_fred_yields,
    fetch_yfinance_commodities,
)

ProviderName = Literal["gemini", "openai"]

PROVIDER_MODELS: dict[ProviderName, list[str]] = {
    "gemini": ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"],
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
}

GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"


def list_gemini_models(api_key: str, timeout: int = 10) -> list[str]:
    """Fetch live ``generateContent``-capable Gemini model IDs for the given API key.

    Falls back to ``PROVIDER_MODELS['gemini']`` on any error or empty response.
    """
    if not api_key or not api_key.strip():
        return list(PROVIDER_MODELS["gemini"])
    try:
        resp = requests.get(
            GEMINI_MODELS_URL,
            params={"key": api_key.strip(), "pageSize": 100},
            timeout=timeout,
        )
        if not resp.ok:
            return list(PROVIDER_MODELS["gemini"])
        models = resp.json().get("models") or []
        excluded_tokens = ("embedding", "imagen", "veo", "aqa", "tts", "audio", "robotics", "computer-use")
        found: list[str] = []
        for m in models:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            raw_name = str(m.get("name", ""))
            short = raw_name.removeprefix("models/")
            low = short.lower()
            if not low.startswith("gemini-"):
                continue
            if any(tok in low for tok in excluded_tokens):
                continue
            found.append(short)
        if not found:
            return list(PROVIDER_MODELS["gemini"])
        # Prioritize recommended defaults at the top if present in the live list
        preferred = [m for m in PROVIDER_MODELS["gemini"] if m in found]
        rest = sorted((m for m in found if m not in preferred), reverse=True)
        return preferred + rest
    except Exception:
        return list(PROVIDER_MODELS["gemini"])

SYSTEM_PROMPT = """You are an expert European & global macroeconomic analyst embedded inside the Eurostat Macroeconomic Dashboard.
Your job is to answer user questions accurately, concisely, and rigorously using the live data tools provided to you.

Rules:
1. ALWAYS call the appropriate live data tool(s) before citing specific numbers, dates, spreads, growth rates, or markups. Never invent or guess figures.
2. State the exact reference period (month, quarter, year, or date) and units (%, pp, bps, % of GDP, EUR/MWh, USD/bbl) for every number you quote.
3. If a tool returns an error or missing country/period, state that transparently instead of guessing.
4. Distinguish clearly between:
   - Adjusted vs. unadjusted wage/profit shares (AMECO/EC factor-cost self-employment adjustment).
   - Kaleckian constant-markup cost-ratio pass-through (Δh_cost_ratio) vs. pure markup expansion (Δh_markup).
   - Wynne Godley's sectoral balances identity (Private + Government + Rest of World = 0).
5. Keep answers well-structured with concise bullet points or small markdown tables when comparing countries.
"""


# ---------------------------------------------------------------------------
# Tool Call Result & Chat Turn Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ToolTrace:
    """Record of a single live data tool invocation during an assistant turn."""

    name: str
    arguments: dict[str, Any]
    result_summary: str


@dataclass
class ChatReply:
    """Assistant response including transparent tool execution traces."""

    text: str
    tool_traces: list[ToolTrace] = field(default_factory=list)
    provider: str = ""
    model: str = ""


# ---------------------------------------------------------------------------
# Tool Definitions (provider-agnostic JSON Schema)
# ---------------------------------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_inflation_summary",
        "description": (
            "Fetch live HICP inflation rates (YoY % for Headline TOTAL, Core TOT_X_NRG_FOOD, "
            "Energy NRG, Food FOOD, Services SERV) from Eurostat prc_hicp_minr for given countries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "geos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Eurostat geo codes, e.g. ['EA', 'DE', 'FR', 'IT', 'ES']. Max 6.",
                },
                "since_month": {
                    "type": "string",
                    "description": "Start month YYYY-MM (default '2023-01').",
                },
                "until_month": {
                    "type": "string",
                    "description": "End month YYYY-MM (optional; omit for latest available).",
                },
            },
            "required": ["geos"],
        },
    },
    {
        "name": "get_gdp_and_balances_summary",
        "description": (
            "Fetch live Real GDP growth (YoY & QoQ %), expenditure contributions to GDP growth "
            "(Households, Government, Investment, Inventories, Net Exports), Godley Sectoral "
            "Financial Balances (Private, General Government, Rest of World in % of GDP), "
            "and Fiscal Balances & Maastricht Gross Debt (% of GDP)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "geos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Eurostat geo codes, e.g. ['EA', 'DE', 'FR', 'IT']. Max 5.",
                },
                "since_quarter": {
                    "type": "string",
                    "description": "Start quarter YYYY-Q# (default '2022-Q1').",
                },
            },
            "required": ["geos"],
        },
    },
    {
        "name": "get_wages_productivity_summary",
        "description": (
            "Fetch live quarterly nominal wage growth (D11), labour productivity, nominal unit "
            "labour costs (NULC), AMECO-adjusted wage & profit shares, and latest monthly "
            "unemployment rate for given countries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "geos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Eurostat geo codes, e.g. ['EA', 'DE', 'FR']. Max 5.",
                },
                "since_quarter": {
                    "type": "string",
                    "description": "Start quarter YYYY-Q# (default '2022-Q1').",
                },
            },
            "required": ["geos"],
        },
    },
    {
        "name": "get_markups_sellers_inflation_summary",
        "description": (
            "Fetch annual Non-Financial Corporations (S11) Kaleckian markup m = B2G/(D1+P2), "
            "gross profit share h, cost ratio j = P2/D1, and exact constant-markup counterfactual "
            "decomposition separating cost-ratio pass-through (delta_h_cost_ratio) from pure "
            "markup expansion (delta_h_markup) relative to a base year."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "geo": {
                    "type": "string",
                    "description": "Single Eurostat geo code, e.g. 'EA20', 'DE', 'FR', 'IT', 'ES'.",
                },
                "base_year": {
                    "type": "integer",
                    "description": "Baseline year for counterfactual decomposition (default 2019).",
                },
            },
            "required": ["geo"],
        },
    },
    {
        "name": "get_financial_markets_summary",
        "description": (
            "Fetch live financial market indicators: 10Y sovereign yields & spreads vs. German Bund "
            "(BTP-Bund, OAT-Bund, Bono-Bund, US-Bund), 2s10s yield curve slopes (EA AAA & US), "
            "ECB DFR, €STR, daily Euribor (1M/3M/6M/12M), SOFR, Fed Funds target range, and "
            "commodities (Dutch TTF gas, Brent, WTI, Henry Hub, Copper, Gold, Wheat)."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_dashboard_methodology",
        "description": (
            "Return concise technical documentation on formulas, accounting identities, and data "
            "sources used in this dashboard (topics: 'markups', 'wage_share', 'sectoral_balances', "
            "'gdp_contributions', 'markets', 'all')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Methodology topic: 'markups', 'wage_share', 'sectoral_balances', 'gdp_contributions', 'markets', or 'all'.",
                },
            },
            "required": ["topic"],
        },
    },
]


# ---------------------------------------------------------------------------
# Live Data Tool Implementations
# ---------------------------------------------------------------------------


def _safe_round(val: Any, ndigits: int = 2) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), ndigits)


def tool_get_inflation_summary(
    geos: list[str],
    since_month: str = "2023-01",
    until_month: str | None = None,
) -> dict[str, Any]:
    geos_clean = [g.upper() for g in geos[:6]]
    components = ["TOTAL", "TOT_X_NRG_FOOD", "NRG", "FOOD", "SERV"]
    resp = fetch_hicp_rates(
        geos=geos_clean,
        components=components,
        units=["RCH_A"],
        since=since_month,
        until=until_month or "2030-12",
    )
    df = resp.data
    if df.empty:
        return {"error": f"No HICP data returned for {geos_clean}."}

    out: dict[str, Any] = {"dataset": "prc_hicp_minr", "unit": "Annual rate of change (%, YoY)", "countries": {}}
    for g in geos_clean:
        sub = df[df["geo"] == g].sort_values("time")
        if sub.empty:
            continue
        latest_m = str(sub["time"].max())
        latest_rows = sub[sub["time"] == latest_m]
        comp_vals = {
            row["coicop18"]: _safe_round(row["value"], 2)
            for _, row in latest_rows.iterrows()
        }
        tot_hist = sub[sub["coicop18"] == "TOTAL"].tail(6)
        out["countries"][g] = {
            "name": GEO_LABELS.get(g, g),
            "latest_month": latest_m,
            "latest_yoy_pct": comp_vals,
            "recent_6m_headline": {
                str(r["time"]): _safe_round(r["value"], 2) for _, r in tot_hist.iterrows()
            },
        }
    return out


def tool_get_gdp_and_balances_summary(
    geos: list[str],
    since_quarter: str = "2022-Q1",
) -> dict[str, Any]:
    geos_clean = [g.upper() for g in geos[:5]]
    out: dict[str, Any] = {"countries": {g: {"name": GEO_LABELS.get(g, g)} for g in geos_clean}}

    # 1. Quarterly GDP growth & contributions
    try:
        items = ["B1GQ", "P31_S14_S15", "P3_S13", "P51G", "P52_P53", "P6X7", "P6", "P7"]
        units = ["CLV_PCH_SM", "CLV_PCH_PRE", "CON_PPCH_SM", "CP_MEUR"]
        gdp_resp = fetch_gdp_data(
            geos=geos_clean,
            na_items=items,
            units=units,
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        gdf = gdp_resp.data
        if not gdf.empty:
            contrib_df = compute_gdp_growth_contributions(gdf, geos=geos_clean, basis="YoY")
            for g in geos_clean:
                sub_yoy = gdf[(gdf["geo"] == g) & (gdf["na_item"] == "B1GQ") & (gdf["unit"] == "CLV_PCH_SM")].sort_values("time")
                sub_qoq = gdf[(gdf["geo"] == g) & (gdf["na_item"] == "B1GQ") & (gdf["unit"] == "CLV_PCH_PRE")].sort_values("time")
                gdp_info: dict[str, Any] = {}
                if not sub_yoy.empty:
                    gdp_info["latest_quarter"] = str(sub_yoy["time"].iloc[-1])
                    gdp_info["real_gdp_yoy_pct"] = _safe_round(sub_yoy["value"].iloc[-1], 2)
                if not sub_qoq.empty:
                    gdp_info["real_gdp_qoq_pct"] = _safe_round(sub_qoq["value"].iloc[-1], 2)
                if not contrib_df.empty:
                    cg = contrib_df[contrib_df["geo"] == g].sort_values("time")
                    if not cg.empty:
                        lq = str(cg["time"].max())
                        cg_l = cg[cg["time"] == lq]
                        gdp_info["latest_yoy_contributions_pp"] = {
                            str(r["na_item"]): _safe_round(r["value"], 2)
                            for _, r in cg_l.iterrows()
                        }
                out["countries"][g]["gdp"] = gdp_info
    except Exception as exc:
        out["gdp_error"] = str(exc)

    # 2. Godley Sectoral Balances
    try:
        sb_resp = fetch_sectoral_balances_data(geos=geos_clean, since_year=2018)
        sb = sb_resp.data
        if not sb.empty:
            for g in geos_clean:
                sg = sb[sb["geo"] == g].sort_values("time")
                if not sg.empty:
                    last = sg.iloc[-1]
                    out["countries"][g]["sectoral_balances_pct_gdp"] = {
                        "year": str(last["time"]),
                        "private_pct": _safe_round(last.get("private_pct"), 2),
                        "households_S14_S15_pct": _safe_round(last.get("S14_S15_pct"), 2),
                        "nfc_S11_pct": _safe_round(last.get("S11_pct"), 2),
                        "fc_S12_pct": _safe_round(last.get("S12_pct"), 2),
                        "government_S13_pct": _safe_round(last.get("gov_pct"), 2),
                        "rest_of_world_S2_pct": _safe_round(last.get("row_pct"), 2),
                        "godley_residual_pct": _safe_round(last.get("godley_residual_pct"), 3),
                    }
    except Exception as exc:
        out["sectoral_balances_error"] = str(exc)

    # 3. Fiscal Balances & Maastricht Debt
    try:
        f_resp = fetch_fiscal_accounts_data(geos=geos_clean, since_year=2018)
        fdf = f_resp.data
        if not fdf.empty:
            for g in geos_clean:
                fg = fdf[fdf["geo"] == g].sort_values("time")
                if not fg.empty:
                    last = fg.iloc[-1]
                    out["countries"][g]["fiscal_pct_gdp"] = {
                        "year": str(last["time"]),
                        "fiscal_balance_B9": _safe_round(last.get("B9"), 2),
                        "primary_balance": _safe_round(last.get("primary_balance"), 2),
                        "interest_D41PAY": _safe_round(last.get("D41PAY"), 2),
                        "revenue_TR": _safe_round(last.get("TR"), 2),
                        "expenditure_TE": _safe_round(last.get("TE"), 2),
                        "public_investment_P51G": _safe_round(last.get("P51G"), 2),
                        "maastricht_gross_debt_GD": _safe_round(last.get("GD"), 2),
                    }
    except Exception as exc:
        out["fiscal_error"] = str(exc)

    return out


def tool_get_wages_productivity_summary(
    geos: list[str],
    since_quarter: str = "2022-Q1",
) -> dict[str, Any]:
    geos_clean = [g.upper() for g in geos[:5]]
    out: dict[str, Any] = {"countries": {g: {"name": GEO_LABELS.get(g, g)} for g in geos_clean}}

    try:
        w_resp = fetch_wages_data(
            geos=geos_clean,
            lcstructs=["D11", "D1_D4_MD5"],
            nace_sectors=["B-S"],
            units=["PCH_SM"],
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        wdf = w_resp.data
        if not wdf.empty:
            for g in geos_clean:
                sub = wdf[(wdf["geo"] == g) & (wdf["lcstruct"] == "D11")].sort_values("time")
                if not sub.empty:
                    out["countries"][g]["nominal_wage_yoy_pct"] = {
                        "quarter": str(sub["time"].iloc[-1]),
                        "value": _safe_round(sub["value"].iloc[-1], 2),
                    }
    except Exception as exc:
        out["wages_error"] = str(exc)

    try:
        inc_resp = fetch_income_shares_data(
            geos=geos_clean,
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        emp_resp = fetch_employment_data(
            geos=geos_clean,
            unit="THS_PER",
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        adj = compute_adjusted_income_shares(inc_resp.data, emp_resp.data, basis="factor_cost")
        if not adj.empty:
            for g in geos_clean:
                sub = adj[adj["geo"] == g].sort_values("time")
                if not sub.empty:
                    last = sub.iloc[-1]
                    out["countries"][g]["adjusted_income_shares_pct"] = {
                        "quarter": str(last["time"]),
                        "adjusted_wage_share": _safe_round(last.get("adj_wage_share"), 2),
                        "adjusted_profit_share": _safe_round(last.get("adj_profit_share"), 2),
                    }
    except Exception as exc:
        out["income_shares_error"] = str(exc)

    try:
        p_resp = fetch_productivity_data(
            geos=geos_clean,
            na_items=["RLPR_PER", "NULC_PER"],
            units=["PCH_SM"],
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        pdf = p_resp.data
        if not pdf.empty:
            for g in geos_clean:
                pinfo: dict[str, Any] = {}
                for item in ["RLPR_PER", "NULC_PER"]:
                    sub = pdf[(pdf["geo"] == g) & (pdf["na_item"] == item)].sort_values("time")
                    if not sub.empty:
                        pinfo[item] = {
                            "quarter": str(sub["time"].iloc[-1]),
                            "yoy_pct": _safe_round(sub["value"].iloc[-1], 2),
                        }
                out["countries"][g]["productivity_ulc"] = pinfo
    except Exception as exc:
        out["productivity_error"] = str(exc)

    try:
        u_resp = fetch_unemployment_data(
            geos=geos_clean,
            ages=["TOTAL"],
            since_month="2024-01",
            until_month="2030-12",
        )
        udf = u_resp.data
        if not udf.empty:
            for g in geos_clean:
                sub = udf[udf["geo"] == g].sort_values("time")
                if not sub.empty:
                    out["countries"][g]["unemployment_pct"] = {
                        "month": str(sub["time"].iloc[-1]),
                        "value": _safe_round(sub["value"].iloc[-1], 2),
                    }
    except Exception as exc:
        out["unemployment_error"] = str(exc)

    return out


def tool_get_markups_sellers_inflation_summary(
    geo: str = "EA20",
    base_year: int = 2019,
) -> dict[str, Any]:
    geo_code = "EA20" if geo.upper() in ("EA", "EA21") else geo.upper()
    resp, _meta = fetch_nasa_s11(geo=geo_code, since_year=2010)
    if resp.data.empty:
        return {"error": f"No nasa_10_nf_tr S11 data returned for {geo_code}."}

    s11_m = compute_s11_markups(resp.data)
    if s11_m.empty:
        return {"error": f"Could not compute S11 corporate markup metrics for {geo_code}."}

    s11 = compute_kaleckian_counterfactual(s11_m, base_year=base_year)
    if s11.empty:
        return {"error": f"Could not compute S11 corporate markup metrics for {geo_code}."}

    recent = s11[s11["year"] >= max(base_year, 2019)].sort_values("year")
    rows = []
    for _, r in recent.iterrows():
        rows.append(
            {
                "year": int(r["year"]),
                "markup_m_pct": _safe_round(r["m_corp_s11"] * 100.0, 2),
                "profit_share_h_pct": _safe_round(r["h_actual"] * 100.0, 2),
                "const_m_profit_share_pct": _safe_round(r["h_const_m"] * 100.0, 2),
                "cost_ratio_j": _safe_round(r["j_corp_s11"], 3),
                "delta_h_total_pp": _safe_round(r["delta_h_total"] * 100.0, 2),
                "delta_h_cost_ratio_pp": _safe_round(r["delta_h_cost_ratio"] * 100.0, 2),
                "delta_h_markup_pp": _safe_round(r["delta_h_markup"] * 100.0, 2),
            }
        )
    return {
        "geo": geo_code,
        "dataset": "nasa_10_nf_tr (S11 Non-Financial Corporations)",
        "base_year": base_year,
        "series": rows,
    }


def tool_get_financial_markets_summary() -> dict[str, Any]:
    summary: dict[str, Any] = {}

    res_eu = fetch_eurostat_sovereign_yields(since_month="2024-01")
    res_de = fetch_bundesbank_bund_10y(start_date="2024-01-01")
    res_fred_y = fetch_fred_yields(start_date="2024-01-01")
    res_ecb_yc = fetch_ecb_yield_curves(start_date="2024-01-01")
    res_eur = fetch_bundesbank_euribor(start_date="2024-01-01")
    res_pol = fetch_ecb_estr_and_policy(start_date="2024-01-01")
    res_fmm = fetch_fred_money_market(start_date="2024-01-01")
    res_yf = fetch_yfinance_commodities(period="6mo")

    if res_eu.status == "OK" and not res_eu.data.empty:
        sp = compute_sovereign_spreads(res_eu.data, benchmark_col="DE")
        latest_dt = res_eu.latest
        summary["ea_sovereign_10y_monthly"] = {
            "date": latest_dt,
            "yields_pct": {c: _safe_round(res_eu.data[c].dropna().iloc[-1], 2) for c in ["DE", "FR", "IT", "ES", "EL"] if c in res_eu.data.columns and res_eu.data[c].notna().any()},
            "spreads_vs_bund_bps": {c: _safe_round(sp[c].dropna().iloc[-1], 1) for c in ["FR", "IT", "ES", "EL"] if c in sp.columns and sp[c].notna().any()},
        }

    if res_fred_y.status == "OK" and res_de.status == "OK" and "DGS10" in res_fred_y.data.columns:
        us_de = compute_cross_atlantic_spread(res_fred_y.data["DGS10"], res_de.data["DE"])
        if not us_de.empty:
            summary["us_vs_bund_10y_daily"] = {
                "date": us_de.index[-1].strftime("%Y-%m-%d"),
                "us_10y_pct": _safe_round(res_fred_y.data["DGS10"].dropna().iloc[-1], 2),
                "de_10y_bund_pct": _safe_round(res_de.data["DE"].dropna().iloc[-1], 2),
                "us_bund_spread_bps": _safe_round(us_de.iloc[-1], 1),
            }

    slopes: dict[str, Any] = {}
    if res_fred_y.status == "OK" and {"DGS10", "DGS2"}.issubset(res_fred_y.data.columns):
        s_us = compute_yield_curve_slope(res_fred_y.data["DGS10"], res_fred_y.data["DGS2"])
        if not s_us.empty:
            slopes["US_2s10s_bps"] = _safe_round(s_us.iloc[-1], 1)
    if res_ecb_yc.status == "OK" and {"AAA_10Y", "AAA_2Y"}.issubset(res_ecb_yc.data.columns):
        s_ea = compute_yield_curve_slope(res_ecb_yc.data["AAA_10Y"], res_ecb_yc.data["AAA_2Y"])
        if not s_ea.empty:
            slopes["EA_AAA_2s10s_bps"] = _safe_round(s_ea.iloc[-1], 1)
    if slopes:
        summary["yield_curve_slopes"] = slopes

    mm: dict[str, Any] = {}
    if res_pol.status == "OK":
        for col in ["DFR", "MRO", "MLF", "ESTR"]:
            if col in res_pol.data.columns and res_pol.data[col].notna().any():
                mm[f"ECB_{col}_pct"] = _safe_round(res_pol.data[col].dropna().iloc[-1], 3)
    if res_eur.status == "OK":
        for col in ["Euribor_1M", "Euribor_3M", "Euribor_6M", "Euribor_12M"]:
            if col in res_eur.data.columns and res_eur.data[col].notna().any():
                mm[f"{col}_pct"] = _safe_round(res_eur.data[col].dropna().iloc[-1], 3)
    if res_eur.status == "OK" and res_pol.status == "OK" and "Euribor_3M" in res_eur.data.columns and "ESTR" in res_pol.data.columns:
        e_sp = compute_money_market_spread(res_eur.data["Euribor_3M"], res_pol.data["ESTR"])
        if not e_sp.empty:
            mm["Euribor3M_minus_ESTR_bps"] = _safe_round(e_sp.iloc[-1], 1)
    if res_fmm.status == "OK":
        for col in ["SOFR", "EFFR", "DFEDTARL", "DFEDTARU"]:
            if col in res_fmm.data.columns and res_fmm.data[col].notna().any():
                mm[f"US_{col}_pct"] = _safe_round(res_fmm.data[col].dropna().iloc[-1], 3)
    if mm:
        summary["money_markets_and_policy"] = mm

    if res_yf.status == "OK" and not res_yf.data.empty:
        cmd: dict[str, Any] = {"latest_date": res_yf.latest}
        units = {
            "TTF=F": "EUR/MWh", "BZ=F": "USD/bbl", "CL=F": "USD/bbl",
            "NG=F": "USD/MMBtu", "HG=F": "USD/lb", "GC=F": "USD/oz", "ZW=F": "USc/bu",
        }
        for tkr, u in units.items():
            if tkr in res_yf.data.columns and res_yf.data[tkr].notna().any():
                cmd[tkr] = {"price": _safe_round(res_yf.data[tkr].dropna().iloc[-1], 2), "unit": u}
        summary["commodities"] = cmd

    return summary


def tool_get_dashboard_methodology(topic: str = "all") -> dict[str, Any]:
    docs = {
        "markups": (
            "Kaleckian gross markup m = B2G / (D1 + P2) for Non-Financial Corporations (S11, nasa_10_nf_tr). "
            "Gross profit share h = B2G / (D1 + B2G) = m(1+j) / [1 + m(1+j)], where j = P2/D1 is the "
            "intermediate-input-to-wage cost ratio. Holding m fixed at m_base gives the constant-markup "
            "counterfactual h_const_m = m_base(1+j)/[1 + m_base(1+j)]. Cumulative profit-share change "
            "decomposes exactly: delta_h_total = (h_const_m - h_base) [cost-ratio pass-through] + "
            "(h_actual - h_const_m) [pure markup expansion/compression]. For NACE A*64 sectors (nama_10_a64), "
            "self-employment is adjusted via D1_adj = D1 * (EMP_DC / SAL_DC) and B2G_adj = B2A3G - (D1_adj - D1)."
        ),
        "wage_share": (
            "AMECO / European Commission standard Adjusted Wage Share (factor cost) = "
            "[D1 / (D1 + B2A3G)] * (EMP_DC / SAL_DC) * 100, imputing average employee compensation to "
            "self-employed workers. Adjusted Profit Share = 100% - Adjusted Wage Share."
        ),
        "sectoral_balances": (
            "Wynne Godley's Sectoral Financial Balances identity from Eurostat nasa_10_nf_tr (B9 net "
            "lending/borrowing divided by nominal GDP B1GQ in CP_MEUR): Private (S11 + S12 + S14_S15) + "
            "General Government (S13) + Rest of World (S2) = 0% of GDP. Fiscal accounts use gov_10a_main "
            "(B9, TR, TE, D41PAY, P51G; Primary Balance = B9 + D41PAY) and gov_10dd_edpt1 (Maastricht Debt GD)."
        ),
        "gdp_contributions": (
            "Expenditure contributions to Real GDP growth (namq_10_gdp) use official Eurostat CON_PPCH_SM "
            "(YoY) / CON_PPCH_PRE (QoQ) where published, and fall back automatically to lagged nominal GDP "
            "share (CP_MEUR) * real volume growth (CLV_PCH_*) for countries that omit official contributions "
            "(e.g. Germany DE, Netherlands NL), with Inventories P52_P53 closing the exact GDP identity."
        ),
        "markets": (
            "Euro Area 10Y sovereign yields use Eurostat irt_lt_mcby_m (monthly EMU convergence); daily "
            "German 10Y Bund uses Bundesbank BBSSY; US Treasury yields/SOFR/Fed Funds/spot oil use FRED CSV; "
            "EA AAA & All-Issuer yield curves use ECB YC; monthly EOM EUR swap curve uses Bundesbank BBSDI; "
            "daily Euribor uses Bundesbank BBIG1; €STR & ECB policy rates use ECB EST/FM; continuous futures "
            "(TTF, Brent, WTI, Gold, Copper, Wheat) use yfinance."
        ),
    }
    key = topic.lower().strip()
    if key in docs:
        return {key: docs[key]}
    return docs


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_inflation_summary": tool_get_inflation_summary,
    "get_gdp_and_balances_summary": tool_get_gdp_and_balances_summary,
    "get_wages_productivity_summary": tool_get_wages_productivity_summary,
    "get_markups_sellers_inflation_summary": tool_get_markups_sellers_inflation_summary,
    "get_financial_markets_summary": tool_get_financial_markets_summary,
    "get_dashboard_methodology": tool_get_dashboard_methodology,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered live data tool safely and return a JSON-serializable dict."""
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**(arguments or {}))
    except Exception as exc:
        return {"error": f"Tool '{name}' failed: {exc}"}


# ---------------------------------------------------------------------------
# Provider-Specific Tool-Calling Loops (Gemini & OpenAI)
# ---------------------------------------------------------------------------


def _build_system_prompt(view_context: dict[str, Any] | None) -> str:
    if not view_context:
        return SYSTEM_PROMPT
    ctx_lines = [f"- {k}: {v}" for k, v in view_context.items() if v is not None]
    if not ctx_lines:
        return SYSTEM_PROMPT
    return (
        SYSTEM_PROMPT
        + "\nCurrent Dashboard View Context (use this when the user says 'here', 'this country', or 'this chart'):\n"
        + "\n".join(ctx_lines)
    )


def _summarize_tool_result(result: dict[str, Any], max_chars: int = 240) -> str:
    raw = json.dumps(result, ensure_ascii=False)
    return raw if len(raw) <= max_chars else raw[: max_chars - 3] + "..."


def _run_gemini_turn(
    messages: list[dict[str, str]],
    api_key: str,
    model: str,
    system_prompt: str,
    max_tool_rounds: int = 4,
    timeout: int = 45,
) -> ChatReply:
    """Execute a multi-step Gemini generateContent conversation with native function calling."""
    url = GEMINI_API_URL.format(model=model)
    gemini_tools = [
        {
            "functionDeclarations": [
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                }
                for spec in TOOL_SPECS
            ]
        }
    ]

    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    traces: list[ToolTrace] = []

    for _round in range(max_tool_rounds + 1):
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "tools": gemini_tools,
            "generationConfig": {"temperature": 0.2},
        }
        resp = requests.post(
            url,
            params={"key": api_key},
            json=payload,
            timeout=timeout,
        )
        if not resp.ok:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text[:300])
            except Exception:
                err_msg = resp.text[:300]
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {err_msg}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")

        model_content = candidates[0].get("content", {})
        parts = model_content.get("parts") or []
        contents.append({"role": "model", "parts": parts})

        fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not fn_calls:
            text_parts = [p.get("text", "") for p in parts if "text" in p]
            return ChatReply(
                text="\n".join(t for t in text_parts if t).strip() or "(Empty response)",
                tool_traces=traces,
                provider="gemini",
                model=model,
            )

        # Execute requested function calls and return functionResponse parts
        response_parts: list[dict[str, Any]] = []
        for fc in fn_calls:
            fn_name = fc["name"]
            fn_args = fc.get("args") or {}
            tool_out = execute_tool(fn_name, fn_args)
            traces.append(
                ToolTrace(
                    name=fn_name,
                    arguments=fn_args,
                    result_summary=_summarize_tool_result(tool_out),
                )
            )
            response_parts.append(
                {
                    "functionResponse": {
                        "name": fn_name,
                        "response": {"result": tool_out},
                    }
                }
            )
        contents.append({"role": "user", "parts": response_parts})

    return ChatReply(
        text="Reached maximum tool-calling steps before generating a final answer. Please narrow your question.",
        tool_traces=traces,
        provider="gemini",
        model=model,
    )


def _run_openai_turn(
    messages: list[dict[str, str]],
    api_key: str,
    model: str,
    system_prompt: str,
    max_tool_rounds: int = 4,
    timeout: int = 45,
) -> ChatReply:
    """Execute a multi-step OpenAI Chat Completions conversation with native tool calling."""
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in TOOL_SPECS
    ]

    conv: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        conv.append({"role": msg["role"], "content": msg["content"]})

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    traces: list[ToolTrace] = []

    for _round in range(max_tool_rounds + 1):
        payload: dict[str, Any] = {
            "model": model,
            "messages": conv,
            "tools": openai_tools,
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        resp = requests.post(
            OPENAI_API_URL,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        if not resp.ok:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text[:300])
            except Exception:
                err_msg = resp.text[:300]
            raise RuntimeError(f"OpenAI API error ({resp.status_code}): {err_msg}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI returned no choices.")

        assistant_msg = choices[0]["message"]
        conv.append(assistant_msg)
        tool_calls = assistant_msg.get("tool_calls") or []

        if not tool_calls:
            return ChatReply(
                text=(assistant_msg.get("content") or "").strip() or "(Empty response)",
                tool_traces=traces,
                provider="openai",
                model=model,
            )

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                fn_args = {}
            tool_out = execute_tool(fn_name, fn_args)
            traces.append(
                ToolTrace(
                    name=fn_name,
                    arguments=fn_args,
                    result_summary=_summarize_tool_result(tool_out),
                )
            )
            conv.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(tool_out, ensure_ascii=False),
                }
            )

    return ChatReply(
        text="Reached maximum tool-calling steps before generating a final answer. Please narrow your question.",
        tool_traces=traces,
        provider="openai",
        model=model,
    )


def ask_macro_assistant(
    messages: list[dict[str, str]],
    provider: ProviderName,
    api_key: str,
    model: str | None = None,
    view_context: dict[str, Any] | None = None,
    max_tool_rounds: int = 4,
) -> ChatReply:
    """Send a conversation turn to Gemini or OpenAI with live macro data tool calling."""
    if not api_key or not api_key.strip():
        raise ValueError(f"Missing API key for provider '{provider}'.")

    chosen_model = model or PROVIDER_MODELS[provider][0]
    sys_prompt = _build_system_prompt(view_context)

    if provider == "gemini":
        return _run_gemini_turn(
            messages=messages,
            api_key=api_key.strip(),
            model=chosen_model,
            system_prompt=sys_prompt,
            max_tool_rounds=max_tool_rounds,
        )
    if provider == "openai":
        return _run_openai_turn(
            messages=messages,
            api_key=api_key.strip(),
            model=chosen_model,
            system_prompt=sys_prompt,
            max_tool_rounds=max_tool_rounds,
        )
    raise ValueError(f"Unsupported provider: {provider!r}. Choose 'gemini' or 'openai'.")
