"""Shared styling, cached Eurostat API calls, and UI helpers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from eurostat_client import (
    fetch_available_months,
    fetch_corp_profit_share_data,
    fetch_employment_data,
    fetch_fiscal_accounts_data,
    fetch_gdp_data,
    fetch_hicp_rates,
    fetch_hicp_weights,
    fetch_income_shares_data,
    fetch_productivity_data,
    fetch_sectoral_balances_data,
    fetch_unemployment_data,
    fetch_wages_data,
)
from kalecki_markups import (
    fetch_nama_a64,
    fetch_nama_a64_employment,
    fetch_nasa_s11,
)

# ---------------------------------------------------------------------------
# Eurostat color palette
# ---------------------------------------------------------------------------

EUROSTAT_BLUE = "#0E47CB"
EUROSTAT_GOLD = "#CCA300"
EUROSTAT_GREEN = "#2E8B57"
EUROSTAT_TEAL = "#208486"
EUROSTAT_ORANGE = "#D96B27"
EUROSTAT_RED = "#D9534F"
EUROSTAT_PURPLE = "#6C3EB8"
EUROSTAT_SLATE = "#4A5568"

COMPONENT_COLORS: dict[str, str] = {
    "TOTAL": EUROSTAT_GOLD,
    "NRG": EUROSTAT_RED,
    "SERV": EUROSTAT_BLUE,
    "FOOD": EUROSTAT_GREEN,
    "IGD_NNRG": EUROSTAT_TEAL,
    "TOT_X_NRG_FOOD": EUROSTAT_PURPLE,
    "TOT_X_NRG": "#388AE2",
    "FOOD_NP": "#68A357",
    "FOOD_P": "#AA5F18",
}

GDP_CONTRIB_COLORS: dict[str, str] = {
    "P31_S14_S15": EUROSTAT_BLUE,
    "P3_S13": EUROSTAT_TEAL,
    "P51G": EUROSTAT_ORANGE,
    "P52_P53": "#94A3B8",
    "P6X7": EUROSTAT_GREEN,
    "P6": "#2E8B57",
    "P7": EUROSTAT_RED,
}

SECTORAL_BALANCE_COLORS: dict[str, str] = {
    "private_pct": EUROSTAT_BLUE,
    "S14_S15_pct": EUROSTAT_BLUE,
    "S11_pct": EUROSTAT_TEAL,
    "S12_pct": "#7C9CE6",
    "gov_pct": EUROSTAT_RED,
    "S13_pct": EUROSTAT_RED,
    "row_pct": EUROSTAT_GOLD,
    "S2_pct": EUROSTAT_GOLD,
}


# ---------------------------------------------------------------------------
# Cached Eurostat API wrappers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner="Loading available time periods from Eurostat...")
def cached_available_months() -> list[str]:
    return fetch_available_months(geo="EA")


@st.cache_data(ttl=3600, show_spinner="Fetching HICP rates from Eurostat API...")
def cached_hicp_rates(
    geos: tuple[str, ...],
    components: tuple[str, ...],
    units: tuple[str, ...],
    since: str,
    until: str,
):
    return fetch_hicp_rates(
        geos=geos,
        components=components,
        units=units,
        since=since,
        until=until,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching HICP item weights from Eurostat API...")
def cached_hicp_weights(
    geos: tuple[str, ...],
    components: tuple[str, ...],
    years: tuple[str, ...],
):
    return fetch_hicp_weights(geos=geos, components=components, years=years)


@st.cache_data(ttl=3600, show_spinner="Fetching quarterly GDP data from Eurostat API...")
def cached_gdp_data(
    geos: tuple[str, ...],
    na_items: tuple[str, ...],
    units: tuple[str, ...],
    since_quarter: str,
    until_quarter: str,
):
    return fetch_gdp_data(
        geos=geos,
        na_items=na_items,
        units=units,
        since_quarter=since_quarter,
        until_quarter=until_quarter,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching quarterly wages & labour costs from Eurostat API...")
def cached_wages_data(
    geos: tuple[str, ...],
    lcstructs: tuple[str, ...],
    sectors: tuple[str, ...],
    units: tuple[str, ...],
    since_quarter: str,
    until_quarter: str,
):
    return fetch_wages_data(
        geos=geos,
        lcstructs=lcstructs,
        sectors=sectors,
        units=units,
        since_quarter=since_quarter,
        until_quarter=until_quarter,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching monthly unemployment data from Eurostat API...")
def cached_unemployment_data(
    geos: tuple[str, ...],
    ages: tuple[str, ...],
    since: str,
    until: str,
):
    return fetch_unemployment_data(
        geos=geos,
        ages=ages,
        since=since,
        until=until,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching productivity & ULC data from Eurostat API...")
def cached_productivity_data(
    geos: tuple[str, ...],
    na_items: tuple[str, ...],
    units: tuple[str, ...],
    since_quarter: str,
    until_quarter: str,
):
    return fetch_productivity_data(
        geos=geos,
        na_items=na_items,
        units=units,
        since_quarter=since_quarter,
        until_quarter=until_quarter,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching GDP income shares (wage/profit share) from Eurostat API...")
def cached_income_shares_data(
    geos: tuple[str, ...],
    since_quarter: str,
    until_quarter: str,
):
    return fetch_income_shares_data(
        geos=geos,
        since_quarter=since_quarter,
        until_quarter=until_quarter,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching corporate profit share from Eurostat API...")
def cached_corp_profit_share_data(
    geos: tuple[str, ...],
    since_quarter: str,
    until_quarter: str,
):
    return fetch_corp_profit_share_data(
        geos=geos,
        since_quarter=since_quarter,
        until_quarter=until_quarter,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching quarterly employment data (self-employment ratio)...")
def cached_employment_data(
    geos: tuple[str, ...],
    units: tuple[str, ...],
    since_quarter: str,
    until_quarter: str,
):
    return fetch_employment_data(
        geos=geos,
        units=units,
        since_quarter=since_quarter,
        until_quarter=until_quarter,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching annual industry accounts (nama_10_a64) from Eurostat...")
def cached_nama_a64(geo: str, since_year: int = 1995):
    return fetch_nama_a64(geo=geo, since_year=since_year)


@st.cache_data(ttl=3600, show_spinner="Fetching annual industry employment (nama_10_a64_e) from Eurostat...")
def cached_nama_a64_employment(geo: str, since_year: int = 1995):
    return fetch_nama_a64_employment(geo=geo, since_year=since_year)


@st.cache_data(ttl=3600, show_spinner="Fetching Non-Financial Corporate accounts (nasa_10_nf_tr, S11) from Eurostat...")
def cached_nasa_s11(geo: str, since_year: int = 1995):
    return fetch_nasa_s11(geo=geo, since_year=since_year)


@st.cache_data(ttl=3600, show_spinner="Fetching institutional sectoral balances (nasa_10_nf_tr) from Eurostat...")
def cached_sectoral_balances(geos: tuple[str, ...], since_year: int = 1999):
    return fetch_sectoral_balances_data(geos=geos, since_year=since_year)


@st.cache_data(ttl=3600, show_spinner="Fetching government fiscal accounts & debt (gov_10a_main / gov_10dd_edpt1)...")
def cached_fiscal_accounts(geos: tuple[str, ...], since_year: int = 1999):
    return fetch_fiscal_accounts_data(geos=geos, since_year=since_year)


# ---------------------------------------------------------------------------
# Formatting & Banner UI helpers
# ---------------------------------------------------------------------------


def format_month_long(ym: str) -> str:
    dt = pd.to_datetime(ym, format="%Y-%m", errors="coerce")
    return dt.strftime("%B %Y") if pd.notna(dt) else ym


def prev_month_str(ym: str) -> str:
    dt = pd.to_datetime(ym, format="%Y-%m") - pd.DateOffset(months=1)
    return dt.strftime("%Y-%m")


def prev_quarter_str(yq: str) -> str:
    p = pd.Period(yq.replace("-", ""), freq="Q") - 1
    return f"{p.year}-Q{p.quarter}"


def format_updated(ts: str | None) -> str:
    if not ts:
        return "N/A"
    return ts.replace("T", " ").replace("Z", " UTC")


def render_banner(kicker: str, headline: str, subtitle_html: str) -> None:
    st.markdown(
        f"""
        <div class="euro-banner">
            <div class="euro-kicker">{kicker}</div>
            <div class="euro-headline">{headline}</div>
            <p class="euro-sub">{subtitle_html}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
