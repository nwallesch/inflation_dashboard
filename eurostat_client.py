"""Eurostat Macroeconomic API client and data processing utilities.

Fetches live data directly from Eurostat's Dissemination Statistics API v1.0
(JSON-stat 2.0 format) across four flagship Euro-indicator datasets:

- **Inflation (HICP):** ``prc_hicp_minr`` (monthly rates & indices) and
  ``prc_hicp_iw`` (annual item weights in ‰)
- **GDP & National Accounts:** ``namq_10_gdp`` (quarterly GDP & expenditure components)
- **Wages & Labour Costs:** ``lc_lci_r2_q`` (quarterly labour cost index by NACE sector)
- **Unemployment:** ``une_rt_m`` (monthly seasonally adjusted unemployment rates)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
from urllib.parse import urlencode

import pandas as pd
import requests

EUROSTAT_API_BASE = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
)

# ---------------------------------------------------------------------------
# Shared Geography Codebooks
# ---------------------------------------------------------------------------

# Euro area 21 countries (from 1 January 2026, including Bulgaria) in Eurostat order
EA21_COUNTRIES: list[str] = [
    "BE", "BG", "DE", "EE", "IE", "EL", "ES", "FR", "HR", "IT",
    "CY", "LV", "LT", "LU", "MT", "NL", "AT", "PT", "SI", "SK", "FI",
]

NON_EURO_EU_COUNTRIES: list[str] = ["CZ", "DK", "HU", "PL", "RO", "SE"]
EU27_COUNTRIES: list[str] = EA21_COUNTRIES + NON_EURO_EU_COUNTRIES
OTHER_COUNTRIES: list[str] = ["IS", "NO", "CH", "UK", "TR", "RS", "US"]

GEO_LABELS: dict[str, str] = {
    "EA": "Euro area (EA)",
    "EA21": "Euro area - 21 countries",
    "EA20": "Euro area - 20 countries",
    "EU27_2020": "European Union (EU27)",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "CZ": "Czechia",
    "DK": "Denmark",
    "DE": "Germany",
    "EE": "Estonia",
    "IE": "Ireland",
    "EL": "Greece",
    "ES": "Spain",
    "FR": "France",
    "HR": "Croatia",
    "IT": "Italy",
    "CY": "Cyprus",
    "LV": "Latvia",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "HU": "Hungary",
    "MT": "Malta",
    "NL": "Netherlands",
    "AT": "Austria",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SI": "Slovenia",
    "SK": "Slovakia",
    "FI": "Finland",
    "SE": "Sweden",
    "IS": "Iceland",
    "NO": "Norway",
    "CH": "Switzerland",
    "UK": "United Kingdom",
    "TR": "Türkiye",
    "RS": "Serbia",
    "US": "United States",
}

GEO_PRESETS: dict[str, list[str]] = {
    "Euro area (EA21)": ["EA"] + EA21_COUNTRIES,
    "Big 4 + Euro area": ["EA", "DE", "FR", "IT", "ES"],
    "EU27 + Aggregates": ["EA", "EU27_2020"] + EU27_COUNTRIES,
    "DACH + Euro area": ["EA", "DE", "AT", "CH"],
    "Nordics + Euro area": ["EA", "FI", "SE", "DK", "NO", "IS"],
}

# ---------------------------------------------------------------------------
# Inflation (HICP) Codebooks (prc_hicp_minr / prc_hicp_iw)
# ---------------------------------------------------------------------------

UNITS: dict[str, str] = {
    "RCH_A": "Annual rate of change (%)",
    "RCH_M": "Monthly rate of change (%)",
    "RCH_MV12MAVR": "12-month moving average rate (%)",
    "I25": "Index (2025 = 100)",
    "I15": "Index (2015 = 100)",
}

# Exact 10 rows shown in Eurostat's Euro area flash-estimate Table 1
FLASH_TABLE_COMPONENTS: dict[str, str] = {
    "TOTAL": "All-items HICP",
    "TOT_X_NRG": "All-items excl. energy",
    "TOT_X_NRG_FOOD_NP": "All-items excl. energy & unprocessed food",
    "TOT_X_NRG_FOOD": "All-items excl. energy, food, alcohol & tobacco (Core)",
    "FOOD": "Food, alcohol & tobacco",
    "FOOD_P": "Processed food, alcohol & tobacco",
    "FOOD_NP": "Unprocessed food",
    "NRG": "Energy",
    "IGD_NNRG": "Non-energy industrial goods",
    "SERV": "Services",
}

MAIN_FOUR_COMPONENTS: list[str] = ["NRG", "SERV", "FOOD", "IGD_NNRG"]

COICOP_DIVISIONS: dict[str, str] = {
    "CP01": "01 - Food & non-alcoholic beverages",
    "CP02": "02 - Alcoholic beverages, tobacco & narcotics",
    "CP03": "03 - Clothing & footwear",
    "CP04": "04 - Housing, water, electricity, gas & fuels",
    "CP05": "05 - Furnishings & household equipment",
    "CP06": "06 - Health",
    "CP07": "07 - Transport",
    "CP08": "08 - Information & communication",
    "CP09": "09 - Recreation, sport & culture",
    "CP10": "10 - Education services",
    "CP11": "11 - Restaurants & accommodation services",
    "CP12": "12 - Insurance & financial services",
    "CP13": "13 - Personal care, social protection & misc.",
}

ALL_COMPONENTS: dict[str, str] = {
    **FLASH_TABLE_COMPONENTS,
    **COICOP_DIVISIONS,
}

# ---------------------------------------------------------------------------
# GDP Codebooks (namq_10_gdp)
# ---------------------------------------------------------------------------

GDP_UNITS: dict[str, str] = {
    "CLV_PCH_SM": "Real GDP growth YoY (% vs. same quarter prev. year)",
    "CLV_PCH_PRE": "Real GDP growth QoQ (% vs. previous quarter)",
    "CLV_I20": "Real GDP index (chain-linked, 2020 = 100)",
    "CLV20_MEUR": "Real GDP volume (2020 chain-linked, million EUR)",
    "CP_MEUR": "Nominal GDP (current prices, million EUR)",
    "PD_PCH_SM_EUR": "GDP price deflator YoY (%)",
}

GDP_CONTRIBUTION_UNITS: dict[str, str] = {
    "CON_PPCH_SM": "Contribution to YoY GDP growth (percentage points)",
    "CON_PPCH_PRE": "Contribution to QoQ GDP growth (percentage points)",
}

GDP_ITEMS: dict[str, str] = {
    "B1GQ": "Gross domestic product (GDP)",
    "P31_S14_S15": "Household & NPISH consumption",
    "P3_S13": "Government final consumption",
    "P51G": "Gross fixed capital formation (Investment)",
    "P52_P53": "Changes in inventories & valuables",
    "P6": "Exports of goods & services",
    "P7": "Imports of goods & services",
    "P6X7": "Net exports (Exports minus imports)",
    "D1": "Compensation of employees",
}

GDP_EXPENDITURE_CONTRIB_ITEMS: list[str] = [
    "P31_S14_S15",
    "P3_S13",
    "P51G",
    "P52_P53",
    "P6X7",
]

GDP_EXPENDITURE_CONTRIB_GROSS_TRADE: list[str] = [
    "P31_S14_S15",
    "P3_S13",
    "P51G",
    "P52_P53",
    "P6",
    "P7",
]

# ---------------------------------------------------------------------------
# Sectoral Financial Balances & Fiscal Codebooks (nasa_10_nf_tr / gov_10*)
# ---------------------------------------------------------------------------

SECTORAL_BALANCE_SECTORS: dict[str, str] = {
    "S14_S15": "Households & NPISH",
    "S11": "Non-Financial Corporations",
    "S12": "Financial Corporations",
    "S13": "General Government (Fiscal)",
    "S2": "Rest of the World (−External Balance)",
    "S1": "Total Domestic Economy (External Balance)",
}

FISCAL_ITEMS: dict[str, str] = {
    "B9": "Fiscal balance (Net lending/borrowing, % of GDP)",
    "TR": "Total government revenue (% of GDP)",
    "TE": "Total government expenditure (% of GDP)",
    "D41PAY": "Interest expenditure (% of GDP)",
    "P51G": "Public investment / GFCF (% of GDP)",
    "GD": "Government consolidated gross debt (% of GDP)",
}

# ---------------------------------------------------------------------------
# Wages & Labour Costs Codebooks (lc_lci_r2_q)
# ---------------------------------------------------------------------------

WAGE_UNITS: dict[str, str] = {
    "PCH_SM": "Annual change YoY (% vs. same quarter prev. year)",
    "PCH_PRE": "Quarterly change QoQ (% vs. previous quarter)",
    "I20": "Labour cost index (2020 = 100)",
}

# Recommended seasonal/calendar adjustment for each LCI unit
WAGE_UNIT_SADJ: dict[str, str] = {
    "PCH_SM": "CA",    # Eurostat headline release: Calendar adjusted YoY
    "PCH_PRE": "SCA",  # Seasonally & calendar adjusted QoQ
    "I20": "SCA",      # Seasonally & calendar adjusted Index
}

WAGE_COMPONENTS: dict[str, str] = {
    "D11": "Wages and salaries",
    "D1_D4_MD5": "Total labour cost",
    "D12_D4_MD5": "Non-wage labour costs",
    "D1_D4_MD5_XB": "Total labour cost excl. bonuses",
}

WAGE_SECTORS: dict[str, str] = {
    "B-S": "Whole economy (Industry, construction & services)",
    "B-N": "Business economy",
    "B-E": "Industry (excl. construction)",
    "C": "Manufacturing",
    "F": "Construction",
    "G-N": "Business services",
    "O-S": "Non-business / public services (Admin, Education, Health)",
}

# ---------------------------------------------------------------------------
# Unemployment Codebooks (une_rt_m)
# ---------------------------------------------------------------------------

UNEMPLOYMENT_AGES: dict[str, str] = {
    "TOTAL": "Total unemployment rate (% of labour force)",
    "Y_LT25": "Youth unemployment rate (< 25 years, %)",
    "Y25-74": "Adult unemployment rate (25–74 years, %)",
}

# ---------------------------------------------------------------------------
# Productivity, ULC & Profit/Wage Share Codebooks
# ---------------------------------------------------------------------------

PRODUCTIVITY_ITEMS: dict[str, str] = {
    "RLPR_PER": "Real labour productivity per person",
    "RLPR_HW": "Real labour productivity per hour worked",
    "NULC_PER": "Nominal unit labour cost (per person)",
    "NULC_HW": "Nominal unit labour cost (per hour worked)",
}

PRODUCTIVITY_UNITS: dict[str, str] = {
    "PCH_SM": "Annual change YoY (% vs. same quarter prev. year)",
    "PCH_PRE": "Quarterly change QoQ (% vs. previous quarter)",
    "I20": "Index (2020 = 100)",
    "I15": "Index (2015 = 100)",
}

INCOME_SHARE_ITEMS: dict[str, str] = {
    "D1": "Wage share (Compensation of employees, % of GDP)",
    "B2A3G": "Profit share (Gross operating surplus & mixed income, % of GDP)",
    "D2X3": "Net taxes on production & imports (% of GDP)",
}

INCOME_SHARE_MODES: dict[str, str] = {
    "adj_fc": "Adjusted — at factor cost (AMECO standard, % of GDP at factor cost)",
    "adj_mp": "Adjusted — at market prices (% of GDP)",
    "unadj_mp": "Unadjusted — at market prices (D1 & B2A3G, % of GDP)",
}

EMP_ADJUSTMENT_UNITS: dict[str, str] = {
    "THS_PER": "Persons (headcount, AMECO standard)",
    "THS_HW": "Hours worked",
}

CORP_PROFIT_ITEM = "B2G_B3G_RAT_S11"
CORP_PROFIT_LABEL = "Non-financial corporations gross profit share (% of GVA)"


# ---------------------------------------------------------------------------
# Core API container & JSON-stat 2.0 parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EurostatResponse:
    """Container for parsed Eurostat data and API metadata."""

    data: pd.DataFrame
    dataset: str
    updated: str | None
    label: str | None
    request_url: str


def build_query_url(dataset: str, params: Sequence[tuple[str, str]]) -> str:
    """Build a reproducible Eurostat API URL for display or debugging."""
    return f"{EUROSTAT_API_BASE}/{dataset}?{urlencode(params)}"


def parse_eurostat_time(series: pd.Series) -> pd.Series:
    """Parse Eurostat time strings (``YYYY-MM``, ``YYYY-Q#``, or ``YYYY``) to timestamps."""
    if series.empty:
        return pd.Series(dtype="datetime64[ns]")
    sample = str(series.dropna().iloc[0]) if not series.dropna().empty else ""
    if "-Q" in sample:
        # Quarter-end timestamps so quarterly & monthly lines align cleanly
        return (
            pd.PeriodIndex(series.str.replace("-", "", regex=False), freq="Q")
            .to_timestamp(how="end")
            .normalize()
        )
    if "-" in sample:
        if len(sample) == 10 and sample.count("-") == 2:
            return pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
        return pd.to_datetime(series, format="%Y-%m", errors="coerce")
    return pd.to_datetime(series, format="%Y", errors="coerce")


def month_to_quarter(ym: str) -> str:
    """Convert ``YYYY-MM`` to ``YYYY-Q#``."""
    year, month = int(ym[:4]), int(ym[5:7])
    q = (month - 1) // 3 + 1
    return f"{year}-Q{q}"


def _map_ea_to_ea21_params(geos: Iterable[str]) -> tuple[list[str], bool]:
    """For datasets where the latest Euro area aggregate is ``EA21`` rather than ``EA``.

    Returns the deduplicated geo list to send to Eurostat and whether ``EA`` was requested.
    """
    raw = list(dict.fromkeys(geos))
    has_ea = "EA" in raw
    mapped: list[str] = []
    for g in raw:
        mapped.append("EA21" if g == "EA" else g)
    return list(dict.fromkeys(mapped)), has_ea


def _restore_ea_alias(df: pd.DataFrame, requested_geos: Sequence[str]) -> pd.DataFrame:
    """If the user selected ``EA`` (not ``EA21``), relabel ``EA21`` rows as ``EA`` for consistency."""
    if df.empty or "geo" not in df.columns:
        return df
    if "EA" in requested_geos and "EA21" not in requested_geos:
        df = df.copy()
        mask = df["geo"] == "EA21"
        df.loc[mask, "geo"] = "EA"
        df.loc[mask, "geo_name"] = GEO_LABELS["EA"]
    return df


def _select_best_sadj(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    priority: Sequence[str] = ("SCA", "SA", "NSA"),
) -> pd.DataFrame:
    """For each series/period, keep the highest-priority seasonal adjustment available.

    Many countries publish national accounts under ``SCA``, while e.g. Germany and France
    publish quarterly income components (``D1``, ``B2A3G``) and French employment under
    ``SA`` (and some smaller countries only under ``NSA``).
    """
    if df.empty or "s_adj" not in df.columns:
        return df
    rank_map = {code: idx for idx, code in enumerate(priority)}
    work = df[df["s_adj"].isin(rank_map)].copy()
    if work.empty:
        return df
    work["_sadj_rank"] = work["s_adj"].map(rank_map)
    work = (
        work.sort_values("_sadj_rank")
        .drop_duplicates(subset=list(group_cols), keep="first")
        .drop(columns=["_sadj_rank"])
    )
    return work


def parse_jsonstat(payload: dict) -> pd.DataFrame:
    """Decode a Eurostat JSON-stat 2.0 response into a tidy pandas DataFrame.

    Preserves both numeric ``value`` and Eurostat status ``flag`` (e.g. ``'e'`` for
    estimated values, ``'p'`` for provisional).
    """
    dim_ids: list[str] = payload.get("id", [])
    sizes: list[int] = payload.get("size", [])
    dimensions: dict = payload.get("dimension", {})
    raw_values = payload.get("value", {})
    raw_status = payload.get("status", {})

    if not dim_ids or not sizes:
        return pd.DataFrame()

    dim_codes: list[list[str]] = []
    dim_labels: list[dict[str, str]] = []
    for dim_id in dim_ids:
        cat = dimensions[dim_id]["category"]
        index_obj = cat.get("index", {})
        if isinstance(index_obj, dict):
            ordered_codes = [
                code for code, _ in sorted(index_obj.items(), key=lambda kv: kv[1])
            ]
        else:
            ordered_codes = list(index_obj)
        dim_codes.append(ordered_codes)
        dim_labels.append(cat.get("label", {}))

    if isinstance(raw_values, list):
        val_map = {i: v for i, v in enumerate(raw_values) if v is not None}
    elif isinstance(raw_values, dict):
        val_map = {int(k): v for k, v in raw_values.items() if v is not None}
    else:
        val_map = {}

    if isinstance(raw_status, list):
        status_map = {i: s for i, s in enumerate(raw_status) if s}
    elif isinstance(raw_status, dict):
        status_map = {int(k): s for k, s in raw_status.items() if s}
    else:
        status_map = {}

    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    label_dims = {"geo", "coicop18", "unit", "na_item", "lcstruct", "nace_r2", "age"}
    records: list[dict] = []
    for flat_idx, val in val_map.items():
        rem = flat_idx
        row: dict = {}
        for i, dim_id in enumerate(dim_ids):
            pos = rem // strides[i]
            rem = rem % strides[i]
            code = dim_codes[i][pos]
            row[dim_id] = code
            if dim_id in label_dims:
                row[f"{dim_id}_label"] = dim_labels[i].get(code, code)
        row["value"] = float(val)
        row["flag"] = status_map.get(flat_idx, "")
        records.append(row)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    if "geo" in df.columns:
        df["geo_name"] = df["geo"].map(lambda c: GEO_LABELS.get(c, c))
    if "coicop18" in df.columns:
        df["component_name"] = df["coicop18"].map(
            lambda c: ALL_COMPONENTS.get(c, c)
        )
        if "coicop18_label" in df.columns:
            mask = df["component_name"] == df["coicop18"]
            df.loc[mask, "component_name"] = df.loc[mask, "coicop18_label"]
    if "na_item" in df.columns:
        all_na_items = {
            **GDP_ITEMS,
            **PRODUCTIVITY_ITEMS,
            **INCOME_SHARE_ITEMS,
            **FISCAL_ITEMS,
            CORP_PROFIT_ITEM: CORP_PROFIT_LABEL,
        }
        df["item_name"] = df["na_item"].map(lambda c: all_na_items.get(c, c))
    if "sector" in df.columns:
        df["sector_label_short"] = df["sector"].map(
            lambda c: SECTORAL_BALANCE_SECTORS.get(c, c)
        )
    if "lcstruct" in df.columns:
        df["lcstruct_name"] = df["lcstruct"].map(lambda c: WAGE_COMPONENTS.get(c, c))
    if "nace_r2" in df.columns:
        df["sector_name"] = df["nace_r2"].map(lambda c: WAGE_SECTORS.get(c, c))
    if "age" in df.columns:
        df["age_name"] = df["age"].map(lambda c: UNEMPLOYMENT_AGES.get(c, c))
    if "time" in df.columns:
        df["date"] = parse_eurostat_time(df["time"])

    return df


def _request_eurostat(
    dataset: str,
    params: list[tuple[str, str]],
    timeout: int = 45,
) -> EurostatResponse:
    """Execute a GET request to the Eurostat JSON-stat API and parse the result."""
    url = f"{EUROSTAT_API_BASE}/{dataset}"
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code == 404:
        return EurostatResponse(
            data=pd.DataFrame(),
            dataset=dataset,
            updated=None,
            label=None,
            request_url=build_query_url(dataset, params),
        )
    resp.raise_for_status()
    payload = resp.json()
    df = parse_jsonstat(payload)
    return EurostatResponse(
        data=df,
        dataset=dataset,
        updated=payload.get("updated"),
        label=payload.get("label"),
        request_url=build_query_url(dataset, params),
    )


# ---------------------------------------------------------------------------
# 1. Inflation (HICP) API Fetchers
# ---------------------------------------------------------------------------


def fetch_hicp_rates(
    geos: Iterable[str],
    components: Iterable[str],
    units: Iterable[str] = ("RCH_A", "RCH_M"),
    since: str | None = None,
    until: str | None = None,
) -> EurostatResponse:
    """Fetch monthly HICP inflation rates or indices from ``prc_hicp_minr``."""
    params: list[tuple[str, str]] = [("lang", "EN")]
    for g in dict.fromkeys(geos):
        params.append(("geo", g))
    for c in dict.fromkeys(components):
        params.append(("coicop18", c))
    for u in dict.fromkeys(units):
        params.append(("unit", u))
    if since:
        params.append(("sinceTimePeriod", since))
    if until:
        params.append(("untilTimePeriod", until))

    res = _request_eurostat("prc_hicp_minr", params)
    if not res.data.empty and "date" in res.data.columns:
        res = EurostatResponse(
            data=res.data.sort_values(["geo", "coicop18", "unit", "date"]).reset_index(
                drop=True
            ),
            dataset=res.dataset,
            updated=res.updated,
            label=res.label,
            request_url=res.request_url,
        )
    return res


def fetch_hicp_weights(
    geos: Iterable[str],
    components: Iterable[str],
    years: Iterable[int | str],
) -> EurostatResponse:
    """Fetch annual HICP item weights (in parts per thousand, ‰) from ``prc_hicp_iw``."""
    params: list[tuple[str, str]] = [("lang", "EN")]
    for g in dict.fromkeys(geos):
        params.append(("geo", g))
    for c in dict.fromkeys(components):
        params.append(("coicop18", c))
    for y in dict.fromkeys(str(yr) for yr in years):
        params.append(("time", y))

    return _request_eurostat("prc_hicp_iw", params)


def fetch_available_months(geo: str = "EA") -> list[str]:
    """Fetch the sorted list of available ``YYYY-MM`` periods in ``prc_hicp_minr``."""
    params = [
        ("lang", "EN"),
        ("geo", geo),
        ("coicop18", "TOTAL"),
        ("unit", "RCH_A"),
    ]
    res = _request_eurostat("prc_hicp_minr", params)
    if res.data.empty:
        return []
    return sorted(res.data["time"].dropna().unique().tolist())


# ---------------------------------------------------------------------------
# 2. GDP API Fetchers (namq_10_gdp)
# ---------------------------------------------------------------------------


def fetch_gdp_data(
    geos: Iterable[str],
    na_items: Iterable[str] = ("B1GQ",),
    units: Iterable[str] = ("CLV_PCH_SM", "CLV_PCH_PRE"),
    since_quarter: str | None = None,
    until_quarter: str | None = None,
    s_adj: str = "SCA",
) -> EurostatResponse:
    """Fetch quarterly GDP and national accounts components from ``namq_10_gdp``."""
    params: list[tuple[str, str]] = [("lang", "EN"), ("s_adj", s_adj)]
    for g in dict.fromkeys(geos):
        params.append(("geo", g))
    for item in dict.fromkeys(na_items):
        params.append(("na_item", item))
    for u in dict.fromkeys(units):
        params.append(("unit", u))
    if since_quarter:
        params.append(("sinceTimePeriod", since_quarter))
    if until_quarter:
        params.append(("untilTimePeriod", until_quarter))

    res = _request_eurostat("namq_10_gdp", params)
    if not res.data.empty and "date" in res.data.columns:
        res = EurostatResponse(
            data=res.data.sort_values(["geo", "na_item", "unit", "date"]).reset_index(
                drop=True
            ),
            dataset=res.dataset,
            updated=res.updated,
            label=res.label,
            request_url=res.request_url,
        )
    return res


# ---------------------------------------------------------------------------
# 3. Wages & Labour Cost API Fetchers (lc_lci_r2_q)
# ---------------------------------------------------------------------------


def fetch_wages_data(
    geos: Iterable[str],
    lcstructs: Iterable[str] = ("D11", "D1_D4_MD5", "D12_D4_MD5"),
    sectors: Iterable[str] = ("B-S",),
    units: Iterable[str] = ("PCH_SM", "PCH_PRE", "I20"),
    since_quarter: str | None = None,
    until_quarter: str | None = None,
) -> EurostatResponse:
    """Fetch quarterly wages & labour cost index from ``lc_lci_r2_q``.

    Automatically selects Eurostat's headline adjustment per unit:
    - ``CA`` (Calendar adjusted) for YoY rates (``PCH_SM``)
    - ``SCA`` (Seasonally & calendar adjusted) for QoQ rates (``PCH_PRE``) and Index (``I20``)

    Maps ``EA`` to ``EA21`` when querying so the latest Euro area quarter is included,
    and restores the ``EA`` code for seamless alignment with HICP data.
    """
    req_geos = list(dict.fromkeys(geos))
    api_geos, _ = _map_ea_to_ea21_params(req_geos)

    # Fetch both CA and SCA so we pick the right adjustment per unit in one API call
    needed_sadj = sorted({WAGE_UNIT_SADJ.get(u, "SCA") for u in units})
    params: list[tuple[str, str]] = [("lang", "EN")]
    for sa in needed_sadj:
        params.append(("s_adj", sa))
    for g in api_geos:
        params.append(("geo", g))
    for lc in dict.fromkeys(lcstructs):
        params.append(("lcstruct", lc))
    for sec in dict.fromkeys(sectors):
        params.append(("nace_r2", sec))
    for u in dict.fromkeys(units):
        params.append(("unit", u))
    if since_quarter:
        params.append(("sinceTimePeriod", since_quarter))
    if until_quarter:
        params.append(("untilTimePeriod", until_quarter))

    res = _request_eurostat("lc_lci_r2_q", params)
    df = res.data
    if not df.empty:
        # Keep the canonical s_adj for each unit (e.g., CA for PCH_SM, SCA for PCH_PRE/I20)
        keep_mask = df.apply(
            lambda r: r["s_adj"] == WAGE_UNIT_SADJ.get(r["unit"], "SCA"), axis=1
        )
        df = df[keep_mask].copy()
        df = _restore_ea_alias(df, req_geos)
        if not df.empty and "date" in df.columns:
            df = df.sort_values(
                ["geo", "nace_r2", "lcstruct", "unit", "date"]
            ).reset_index(drop=True)

    return EurostatResponse(
        data=df,
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


# ---------------------------------------------------------------------------
# 4. Unemployment API Fetcher (une_rt_m)
# ---------------------------------------------------------------------------


def fetch_unemployment_data(
    geos: Iterable[str],
    ages: Iterable[str] = ("TOTAL", "Y_LT25"),
    since: str | None = None,
    until: str | None = None,
) -> EurostatResponse:
    """Fetch monthly seasonally adjusted unemployment rate (%) from ``une_rt_m``.

    Maps ``EA`` to ``EA21`` because ``une_rt_m`` publishes the Euro area series under
    ``EA21``.
    """
    req_geos = list(dict.fromkeys(geos))
    api_geos, _ = _map_ea_to_ea21_params(req_geos)

    params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("s_adj", "SA"),
        ("sex", "T"),
        ("unit", "PC_ACT"),
    ]
    for g in api_geos:
        params.append(("geo", g))
    for a in dict.fromkeys(ages):
        params.append(("age", a))
    if since:
        params.append(("sinceTimePeriod", since))
    if until:
        params.append(("untilTimePeriod", until))

    res = _request_eurostat("une_rt_m", params)
    df = _restore_ea_alias(res.data, req_geos)
    if not df.empty and "date" in df.columns:
        df = df.sort_values(["geo", "age", "date"]).reset_index(drop=True)

    return EurostatResponse(
        data=df,
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


# ---------------------------------------------------------------------------
# 5. Productivity, ULC & Profit/Wage Share API Fetchers
# ---------------------------------------------------------------------------


def fetch_productivity_data(
    geos: Iterable[str],
    na_items: Iterable[str] = ("RLPR_PER", "RLPR_HW", "NULC_PER", "NULC_HW"),
    units: Iterable[str] = ("PCH_SM", "PCH_PRE", "I20"),
    since_quarter: str | None = None,
    until_quarter: str | None = None,
) -> EurostatResponse:
    """Fetch quarterly labour productivity and unit labour costs from ``namq_10_lp_ulc``.

    Uses ``SCA`` where published, falling back to ``SA`` or ``NSA`` per country.
    """
    params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("s_adj", "SCA"),
        ("s_adj", "SA"),
        ("s_adj", "NSA"),
    ]
    for g in dict.fromkeys(geos):
        params.append(("geo", g))
    for item in dict.fromkeys(na_items):
        params.append(("na_item", item))
    for u in dict.fromkeys(units):
        params.append(("unit", u))
    if since_quarter:
        params.append(("sinceTimePeriod", since_quarter))
    if until_quarter:
        params.append(("untilTimePeriod", until_quarter))

    res = _request_eurostat("namq_10_lp_ulc", params)
    df = _select_best_sadj(res.data, group_cols=("geo", "na_item", "unit", "time"))
    if not df.empty and "date" in df.columns:
        df = df.sort_values(["geo", "na_item", "unit", "date"]).reset_index(drop=True)
    return EurostatResponse(
        data=df,
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


def fetch_income_shares_data(
    geos: Iterable[str],
    since_quarter: str | None = None,
    until_quarter: str | None = None,
) -> EurostatResponse:
    """Fetch total-economy wage share (``D1``), profit share (``B2A3G``), and net taxes
    (``D2X3``) as ``% of GDP`` (``PC_GDP``) from ``namq_10_gdp``.

    Automatically falls back from ``SCA`` to ``SA`` (used by Germany & France) and ``NSA``.
    """
    params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("s_adj", "SCA"),
        ("s_adj", "SA"),
        ("s_adj", "NSA"),
        ("unit", "PC_GDP"),
        ("na_item", "D1"),
        ("na_item", "B2A3G"),
        ("na_item", "D2X3"),
    ]
    for g in dict.fromkeys(geos):
        params.append(("geo", g))
    if since_quarter:
        params.append(("sinceTimePeriod", since_quarter))
    if until_quarter:
        params.append(("untilTimePeriod", until_quarter))

    res = _request_eurostat("namq_10_gdp", params)
    df = _select_best_sadj(res.data, group_cols=("geo", "na_item", "unit", "time"))
    if not df.empty and "date" in df.columns:
        df = df.sort_values(["geo", "na_item", "unit", "date"]).reset_index(drop=True)
    return EurostatResponse(
        data=df,
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


def fetch_corp_profit_share_data(
    geos: Iterable[str],
    since_quarter: str | None = None,
    until_quarter: str | None = None,
) -> EurostatResponse:
    """Fetch non-financial corporations gross profit share (``B2G_B3G_RAT_S11``, % of GVA)
    from ``nasq_10_ki``. Maps ``EA`` to ``EA21`` and falls back ``SCA -> SA -> NSA``.
    """
    req_geos = list(dict.fromkeys(geos))
    api_geos, _ = _map_ea_to_ea21_params(req_geos)

    params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("s_adj", "SCA"),
        ("s_adj", "SA"),
        ("s_adj", "NSA"),
        ("unit", "PC"),
        ("sector", "S11"),
        ("na_item", CORP_PROFIT_ITEM),
    ]
    for g in api_geos:
        params.append(("geo", g))
    if since_quarter:
        params.append(("sinceTimePeriod", since_quarter))
    if until_quarter:
        params.append(("untilTimePeriod", until_quarter))

    res = _request_eurostat("nasq_10_ki", params)
    df = _restore_ea_alias(res.data, req_geos)
    df = _select_best_sadj(df, group_cols=("geo", "na_item", "time"))
    if not df.empty and "date" in df.columns:
        df = df.sort_values(["geo", "date"]).reset_index(drop=True)

    return EurostatResponse(
        data=df,
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


def fetch_employment_data(
    geos: Iterable[str],
    units: Iterable[str] = ("THS_PER", "THS_HW"),
    since_quarter: str | None = None,
    until_quarter: str | None = None,
) -> EurostatResponse:
    """Fetch total employment (``EMP_DC``) and employees (``SAL_DC``) from ``namq_10_a10_e``.

    Used to compute the self-employment adjustment ratio (``EMP_DC / SAL_DC``)
    for the adjusted wage share and adjusted profit share. Falls back ``SCA -> SA -> NSA``
    (e.g. France publishes quarterly employment under ``SA``).
    """
    params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("s_adj", "SCA"),
        ("s_adj", "SA"),
        ("s_adj", "NSA"),
        ("nace_r2", "TOTAL"),
        ("na_item", "EMP_DC"),
        ("na_item", "SAL_DC"),
    ]
    for g in dict.fromkeys(geos):
        params.append(("geo", g))
    for u in dict.fromkeys(units):
        params.append(("unit", u))
    if since_quarter:
        params.append(("sinceTimePeriod", since_quarter))
    if until_quarter:
        params.append(("untilTimePeriod", until_quarter))

    res = _request_eurostat("namq_10_a10_e", params)
    df = _select_best_sadj(res.data, group_cols=("geo", "unit", "na_item", "time"))
    if not df.empty and "date" in df.columns:
        df = df.sort_values(["geo", "unit", "na_item", "date"]).reset_index(drop=True)
    return EurostatResponse(
        data=df,
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


def compute_adjusted_income_shares(
    shares_df: pd.DataFrame,
    emp_df: pd.DataFrame,
    emp_unit: str = "THS_PER",
) -> pd.DataFrame:
    """Compute adjusted and unadjusted wage & profit shares from ``namq_10_gdp`` + ``namq_10_a10_e``.

    Formulas (AMECO / European Commission standard):
    - ``emp_ratio = EMP_DC / SAL_DC`` (using persons ``THS_PER`` or hours ``THS_HW``)
    - **Adjusted wage share (factor cost):** ``(D1 / (D1 + B2A3G)) * emp_ratio * 100``
    - **Adjusted profit share (factor cost):** ``100 - adj_wage_share_fc``
    - **Adjusted wage share (market prices):** ``D1 * emp_ratio``
    - **Adjusted profit share (market prices):** ``B2A3G - D1 * (emp_ratio - 1)``
    - **Unadjusted wage / profit share (market prices):** ``D1`` / ``B2A3G`` (% of GDP)
    """
    if shares_df.empty:
        return pd.DataFrame()

    sh_piv = shares_df.pivot_table(
        index=["geo", "geo_name", "time", "date"],
        columns="na_item",
        values="value",
        aggfunc="first",
    ).reset_index()
    if not {"D1", "B2A3G"}.issubset(sh_piv.columns):
        return pd.DataFrame()

    sh_piv["unadj_wage_share"] = sh_piv["D1"]
    sh_piv["unadj_profit_share"] = sh_piv["B2A3G"]
    sh_piv["net_taxes_share"] = sh_piv["D2X3"] if "D2X3" in sh_piv.columns else pd.NA

    if not emp_df.empty:
        e_sub = emp_df[emp_df["unit"] == emp_unit]
        if not e_sub.empty:
            e_piv = e_sub.pivot_table(
                index=["geo", "time"],
                columns="na_item",
                values="value",
                aggfunc="first",
            ).reset_index()
            if {"EMP_DC", "SAL_DC"}.issubset(e_piv.columns):
                e_piv = e_piv[e_piv["SAL_DC"] > 0].copy()
                e_piv["emp_ratio"] = e_piv["EMP_DC"] / e_piv["SAL_DC"]
                e_piv["self_employed_pct"] = (
                    (e_piv["EMP_DC"] - e_piv["SAL_DC"]) / e_piv["EMP_DC"] * 100.0
                )
                sh_piv = sh_piv.merge(
                    e_piv[["geo", "time", "emp_ratio", "self_employed_pct"]],
                    on=["geo", "time"],
                    how="left",
                )

    if "emp_ratio" in sh_piv.columns:
        fc_denom = sh_piv["D1"] + sh_piv["B2A3G"]
        sh_piv["adj_wage_share_fc"] = (sh_piv["D1"] / fc_denom) * sh_piv["emp_ratio"] * 100.0
        sh_piv["adj_profit_share_fc"] = 100.0 - sh_piv["adj_wage_share_fc"]
        sh_piv["adj_wage_share_mp"] = sh_piv["D1"] * sh_piv["emp_ratio"]
        sh_piv["adj_profit_share_mp"] = sh_piv["B2A3G"] - sh_piv["D1"] * (
            sh_piv["emp_ratio"] - 1.0
        )
    else:
        sh_piv["emp_ratio"] = pd.NA
        sh_piv["self_employed_pct"] = pd.NA
        sh_piv["adj_wage_share_fc"] = pd.NA
        sh_piv["adj_profit_share_fc"] = pd.NA
        sh_piv["adj_wage_share_mp"] = pd.NA
        sh_piv["adj_profit_share_mp"] = pd.NA

    return sh_piv.sort_values(["geo", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Sectoral Financial Balances (Godley Identity) & Fiscal Accounts
# ---------------------------------------------------------------------------


def fetch_sectoral_balances_data(
    geos: Iterable[str],
    since_year: int = 1999,
) -> EurostatResponse:
    """Fetch annual institutional sector net lending/borrowing (``B9``) and nominal GDP
    (``B1GQ`` under ``S1``) from ``nasa_10_nf_tr`` and compute exact sectoral balances as
    ``% of GDP``.

    Maps ``EA`` to ``EA21`` (Eurostat's current aggregate in ``nasa_10_nf_tr``) and
    restores ``EA`` alias for consistent UI alignment. Uses ``CP_MEUR`` so ratios
    ``B9 / B1GQ * 100`` are currency-invariant within each year.
    """
    req_geos = list(dict.fromkeys(geos))
    api_geos, _ = _map_ea_to_ea21_params(req_geos)

    params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("unit", "CP_MEUR"),
        ("direct", "PAID"),
        ("na_item", "B9"),
        ("na_item", "B1GQ"),
        ("sector", "S1"),
        ("sector", "S11"),
        ("sector", "S12"),
        ("sector", "S13"),
        ("sector", "S14_S15"),
        ("sector", "S2"),
        ("sinceTimePeriod", str(since_year)),
    ]
    for g in api_geos:
        params.append(("geo", g))

    res = _request_eurostat("nasa_10_nf_tr", params, timeout=60)
    df = _restore_ea_alias(res.data, req_geos)
    if df.empty:
        return EurostatResponse(
            data=pd.DataFrame(),
            dataset=res.dataset,
            updated=res.updated,
            label=res.label,
            request_url=res.request_url,
        )

    # Extract nominal GDP (B1GQ under S1)
    gdp = (
        df[(df["na_item"] == "B1GQ") & (df["sector"] == "S1")][["geo", "time", "value"]]
        .rename(columns={"value": "gdp_meur"})
        .drop_duplicates(["geo", "time"])
    )
    b9 = df[df["na_item"] == "B9"].copy()
    if b9.empty or gdp.empty:
        return EurostatResponse(
            data=pd.DataFrame(),
            dataset=res.dataset,
            updated=res.updated,
            label=res.label,
            request_url=res.request_url,
        )

    piv = b9.pivot_table(
        index=["geo", "geo_name", "time", "date"],
        columns="sector",
        values="value",
        aggfunc="first",
    ).reset_index()
    piv.columns.name = None
    piv = piv.merge(gdp, on=["geo", "time"], how="inner")
    piv = piv[piv["gdp_meur"] > 0].copy()

    for sec in ("S1", "S11", "S12", "S13", "S14_S15", "S2"):
        if sec not in piv.columns:
            piv[sec] = pd.NA
        piv[f"{sec}_pct"] = (piv[sec] / piv["gdp_meur"]) * 100.0

    # Wynne Godley 3-sector aggregation:
    # Private = Households (S14_S15) + Non-Financial Corp (S11) + Financial Corp (S12)
    piv["private_pct"] = (
        piv["S14_S15_pct"].fillna(0.0)
        + piv["S11_pct"].fillna(0.0)
        + piv["S12_pct"].fillna(0.0)
    )
    # Mark private_pct NaN if all 3 private components are missing
    all_priv_na = (
        piv["S14_S15_pct"].isna() & piv["S11_pct"].isna() & piv["S12_pct"].isna()
    )
    piv.loc[all_priv_na, "private_pct"] = pd.NA

    piv["gov_pct"] = piv["S13_pct"]
    piv["row_pct"] = piv["S2_pct"]
    piv["external_pct"] = piv["S1_pct"]  # Domestic net lending = -RoW
    piv["godley_residual_pct"] = (
        piv["private_pct"] + piv["gov_pct"] + piv["row_pct"]
    )
    piv["year"] = piv["time"].astype(str).str[:4].astype(int)

    return EurostatResponse(
        data=piv.sort_values(["geo", "year"]).reset_index(drop=True),
        dataset=res.dataset,
        updated=res.updated,
        label=res.label,
        request_url=res.request_url,
    )


def fetch_fiscal_accounts_data(
    geos: Iterable[str],
    since_year: int = 1999,
) -> tuple[EurostatResponse, EurostatResponse]:
    """Fetch annual General Government fiscal indicators (``gov_10a_main``: ``B9``, ``TR``,
    ``TE``, ``D41PAY``, ``P51G``) and Maastricht Gross Debt (``gov_10dd_edpt1``: ``GD``)
    in ``% of GDP`` (``PC_GDP``), computing Primary Balance ``= B9 + D41PAY``.
    """
    req_geos = list(dict.fromkeys(geos))
    api_geos, _ = _map_ea_to_ea21_params(req_geos)

    main_params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("unit", "PC_GDP"),
        ("sector", "S13"),
        ("na_item", "B9"),
        ("na_item", "TR"),
        ("na_item", "TE"),
        ("na_item", "D41PAY"),
        ("na_item", "P51G"),
        ("sinceTimePeriod", str(since_year)),
    ]
    debt_params: list[tuple[str, str]] = [
        ("lang", "EN"),
        ("unit", "PC_GDP"),
        ("sector", "S13"),
        ("na_item", "GD"),
        ("sinceTimePeriod", str(since_year)),
    ]
    for g in api_geos:
        main_params.append(("geo", g))
        debt_params.append(("geo", g))

    main_res = _request_eurostat("gov_10a_main", main_params, timeout=60)
    debt_res = _request_eurostat("gov_10dd_edpt1", debt_params, timeout=60)

    df_m = _restore_ea_alias(main_res.data, req_geos)
    df_d = _restore_ea_alias(debt_res.data, req_geos)

    frames = [f for f in (df_m, df_d) if not f.empty]
    if not frames:
        return main_res, debt_res

    combined = pd.concat(frames, ignore_index=True)
    piv = combined.pivot_table(
        index=["geo", "geo_name", "time", "date"],
        columns="na_item",
        values="value",
        aggfunc="first",
    ).reset_index()
    piv.columns.name = None
    for col in ("B9", "TR", "TE", "D41PAY", "P51G", "GD"):
        if col not in piv.columns:
            piv[col] = pd.NA

    piv["primary_balance"] = piv["B9"] + piv["D41PAY"]
    piv["year"] = piv["time"].astype(str).str[:4].astype(int)
    piv = piv.sort_values(["geo", "year"]).reset_index(drop=True)

    merged_main_res = EurostatResponse(
        data=piv,
        dataset=main_res.dataset,
        updated=main_res.updated,
        label=main_res.label,
        request_url=main_res.request_url,
    )
    return merged_main_res, debt_res


def compute_gdp_growth_contributions(
    gdp_df: pd.DataFrame,
    geos: Sequence[str],
    basis: str = "YoY",
) -> pd.DataFrame:
    """Return quarterly expenditure contributions to real GDP growth (percentage points)
    for all requested ``geos``.

    - Uses Eurostat's official ``CON_PPCH_SM`` (YoY) / ``CON_PPCH_PRE`` (QoQ) directly
      whenever published (40+ geos including ``EA``, ``FR``, ``IT``, ``ES``, etc.).
    - For countries that omit ``CON_PPCH_*`` in Eurostat (notably Germany ``DE`` and
      Netherlands ``NL``), automatically computes nominal-share-weighted real contributions:
      ``contrib(X_t) = (CP_{X, t-lag} / CP_{GDP, t-lag}) * RealGrowth(X_t)`` (negated
      for Imports ``P7``), with ``P6X7 = P6 + P7`` and ``P52_P53 = B1GQ - (C + G + I + NX)``.
    """
    if gdp_df.empty:
        return pd.DataFrame()

    is_yoy = basis.upper() == "YOY"
    con_unit = "CON_PPCH_SM" if is_yoy else "CON_PPCH_PRE"
    pch_unit = "CLV_PCH_SM" if is_yoy else "CLV_PCH_PRE"
    lag = 4 if is_yoy else 1

    target_items = ["B1GQ", "P31_S14_S15", "P3_S13", "P51G", "P52_P53", "P6", "P7", "P6X7"]
    out_frames: list[pd.DataFrame] = []

    for g in dict.fromkeys(geos):
        g_df = gdp_df[gdp_df["geo"] == g]
        if g_df.empty:
            continue

        official = g_df[
            (g_df["unit"] == con_unit) & (g_df["na_item"].isin(target_items))
        ].copy()

        # Check whether official contributions cover core expenditure items
        has_official = (
            not official.empty
            and {"P31_S14_S15", "P3_S13", "P51G"}.issubset(set(official["na_item"]))
        )
        if has_official:
            official["contrib_source"] = f"Official Eurostat ({con_unit})"
            out_frames.append(
                official[
                    ["geo", "geo_name", "time", "date", "na_item", "item_name", "value", "contrib_source"]
                ]
            )
            continue

        # Fallback: compute from CP_MEUR lagged nominal shares * CLV_PCH real growth
        cp = g_df[g_df["unit"] == "CP_MEUR"].pivot_table(
            index=["time", "date"], columns="na_item", values="value", aggfunc="first"
        ).sort_index()
        pch = g_df[g_df["unit"] == pch_unit].pivot_table(
            index=["time", "date"], columns="na_item", values="value", aggfunc="first"
        ).sort_index()

        if cp.empty or pch.empty or "B1GQ" not in cp.columns or "B1GQ" not in pch.columns:
            continue

        cp_lag = cp.shift(lag)
        common_idx = cp_lag.index.intersection(pch.index)
        if common_idx.empty:
            continue

        geo_name = str(g_df["geo_name"].iloc[0])
        recs: list[dict] = []
        for idx in common_idx:
            time_str, dt_val = idx
            gdp_cp_prev = cp_lag.loc[idx, "B1GQ"]
            gdp_g = pch.loc[idx, "B1GQ"]
            if pd.isna(gdp_cp_prev) or gdp_cp_prev <= 0 or pd.isna(gdp_g):
                continue

            comp_vals: dict[str, float] = {"B1GQ": float(gdp_g)}
            for item in ("P31_S14_S15", "P3_S13", "P51G", "P6", "P7"):
                if item in cp_lag.columns and item in pch.columns:
                    x_cp = cp_lag.loc[idx, item]
                    x_g = pch.loc[idx, item]
                    if pd.notna(x_cp) and pd.notna(x_g):
                        sign = -1.0 if item == "P7" else 1.0
                        comp_vals[item] = sign * float((x_cp / gdp_cp_prev) * x_g)

            if "P6" in comp_vals and "P7" in comp_vals:
                comp_vals["P6X7"] = comp_vals["P6"] + comp_vals["P7"]

            if all(k in comp_vals for k in ("P31_S14_S15", "P3_S13", "P51G", "P6X7")):
                comp_vals["P52_P53"] = comp_vals["B1GQ"] - (
                    comp_vals["P31_S14_S15"]
                    + comp_vals["P3_S13"]
                    + comp_vals["P51G"]
                    + comp_vals["P6X7"]
                )

            for item, val in comp_vals.items():
                recs.append(
                    {
                        "geo": g,
                        "geo_name": geo_name,
                        "time": time_str,
                        "date": dt_val,
                        "na_item": item,
                        "item_name": GDP_ITEMS.get(item, item),
                        "value": val,
                        "contrib_source": f"Computed (CP_MEUR share × {pch_unit})",
                    }
                )
        if recs:
            out_frames.append(pd.DataFrame(recs))

    if not out_frames:
        return pd.DataFrame()
    return (
        pd.concat(out_frames, ignore_index=True)
        .sort_values(["geo", "na_item", "date"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Derived Macro Calculations (Real Wages & Quarterly HICP)
# ---------------------------------------------------------------------------


def compute_real_wage_growth(
    wages_df: pd.DataFrame,
    hicp_df: pd.DataFrame,
    lcstruct: str = "D11",
    sector: str = "B-S",
) -> pd.DataFrame:
    """Compute approximate quarterly real wage growth (% YoY).

    Averages monthly HICP annual rates (``RCH_A``, ``TOTAL``) by quarter and computes:
        ``real_wage_yoy = nominal_wage_yoy - hicp_quarterly_yoy``
    """
    if wages_df.empty or hicp_df.empty:
        return pd.DataFrame()

    w_sub = wages_df[
        (wages_df["unit"] == "PCH_SM")
        & (wages_df["lcstruct"] == lcstruct)
        & (wages_df["nace_r2"] == sector)
    ][["geo", "geo_name", "time", "date", "value"]].rename(
        columns={"value": "nominal_wage_yoy"}
    )

    h_sub = hicp_df[
        (hicp_df["unit"] == "RCH_A") & (hicp_df["coicop18"] == "TOTAL")
    ].copy()
    if w_sub.empty or h_sub.empty:
        return pd.DataFrame()

    h_sub["quarter"] = h_sub["time"].map(month_to_quarter)
    h_q = (
        h_sub.groupby(["geo", "quarter"], as_index=False)["value"]
        .mean()
        .rename(columns={"quarter": "time", "value": "hicp_yoy"})
    )

    merged = w_sub.merge(h_q, on=["geo", "time"], how="inner")
    if merged.empty:
        return pd.DataFrame()

    merged["real_wage_yoy"] = merged["nominal_wage_yoy"] - merged["hicp_yoy"]
    return merged.sort_values(["geo", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Formatting & Eurostat-style Table Builders
# ---------------------------------------------------------------------------


def format_rate(value: float | None, flag: str = "", decimals: int = 1) -> str:
    """Format a numeric rate with optional Eurostat flag (e.g. ``3.7e``)."""
    if value is None or pd.isna(value):
        return "—"
    suffix = flag if flag else ""
    return f"{value:.{decimals}f}{suffix}"


def _format_month_col(ym: str) -> str:
    """Convert ``YYYY-MM`` into Eurostat's short column header like ``Nov 26``."""
    dt = pd.to_datetime(ym, format="%Y-%m", errors="coerce")
    if pd.isna(dt):
        return ym
    return dt.strftime("%b %y")


def build_flash_components_table(
    rates_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    geo: str,
    ref_month: str,
    component_order: Sequence[str] | None = None,
    n_recent_months: int = 6,
) -> pd.DataFrame:
    """Build a Eurostat Table 1-style summary of inflation components & weights."""
    if rates_df.empty:
        return pd.DataFrame()

    sub = rates_df[rates_df["geo"] == geo].copy()
    if sub.empty:
        return pd.DataFrame()

    annual = sub[sub["unit"] == "RCH_A"]
    monthly = sub[sub["unit"] == "RCH_M"]

    avail_months = sorted(annual["time"].unique().tolist())
    avail_up_to_ref = [m for m in avail_months if m <= ref_month]
    if not avail_up_to_ref:
        return pd.DataFrame()

    ref_dt = pd.to_datetime(ref_month, format="%Y-%m")
    prev_year_month = (ref_dt - pd.DateOffset(years=1)).strftime("%Y-%m")

    recent_months = avail_up_to_ref[-n_recent_months:]
    display_months: list[str] = []
    if prev_year_month in avail_months and prev_year_month not in recent_months:
        display_months.append(prev_year_month)
    display_months.extend(recent_months)

    ref_year = str(ref_dt.year)
    w_lookup: dict[str, float] = {}
    if not weights_df.empty:
        w_sub = weights_df[
            (weights_df["geo"] == geo) & (weights_df["time"].astype(str) == ref_year)
        ]
        if w_sub.empty:
            w_geo = weights_df[weights_df["geo"] == geo]
            if not w_geo.empty:
                latest_yr = w_geo["time"].astype(str).max()
                w_sub = w_geo[w_geo["time"].astype(str) == latest_yr]
                ref_year = latest_yr
        w_lookup = dict(zip(w_sub["coicop18"], w_sub["value"]))

    if component_order is None:
        component_order = [
            c for c in FLASH_TABLE_COMPONENTS if c in annual["coicop18"].unique()
        ]
        extras = [
            c for c in annual["coicop18"].unique() if c not in component_order
        ]
        component_order = list(component_order) + extras

    ann_map = {
        (r.coicop18, r.time): (r.value, r.flag)
        for r in annual.itertuples(index=False)
    }
    mon_map = {
        (r.coicop18, r.time): (r.value, r.flag)
        for r in monthly.itertuples(index=False)
    }

    rows: list[dict] = []
    for comp in component_order:
        comp_label = ALL_COMPONENTS.get(comp, comp)
        if comp_label == comp:
            lbl_series = sub.loc[sub["coicop18"] == comp, "component_name"]
            if not lbl_series.empty:
                comp_label = str(lbl_series.iloc[0])

        row: dict[str, str] = {"Component": comp_label}
        w_val = w_lookup.get(comp)
        row[f"Weight (‰, {ref_year})"] = f"{w_val:.1f}" if w_val is not None else "—"

        for m in display_months:
            val, flag = ann_map.get((comp, m), (None, ""))
            row[_format_month_col(m)] = format_rate(val, flag)

        m_val, m_flag = mon_map.get((comp, ref_month), (None, ""))
        row[f"Monthly ({_format_month_col(ref_month)})"] = format_rate(m_val, m_flag)
        rows.append(row)

    return pd.DataFrame(rows)


def build_country_comparison_table(
    rates_df: pd.DataFrame,
    geos: Sequence[str],
    component: str,
    ref_month: str,
    n_recent_months: int = 6,
) -> pd.DataFrame:
    """Build a Eurostat Table 2-style comparison table across countries (HICP)."""
    if rates_df.empty:
        return pd.DataFrame()

    sub = rates_df[
        (rates_df["coicop18"] == component) & (rates_df["geo"].isin(geos))
    ].copy()
    if sub.empty:
        return pd.DataFrame()

    annual = sub[sub["unit"] == "RCH_A"]
    monthly = sub[sub["unit"] == "RCH_M"]

    avail_months = sorted(annual["time"].unique().tolist())
    avail_up_to_ref = [m for m in avail_months if m <= ref_month]
    if not avail_up_to_ref:
        return pd.DataFrame()

    ref_dt = pd.to_datetime(ref_month, format="%Y-%m")
    prev_year_month = (ref_dt - pd.DateOffset(years=1)).strftime("%Y-%m")

    recent_months = avail_up_to_ref[-n_recent_months:]
    display_months: list[str] = []
    if prev_year_month in avail_months and prev_year_month not in recent_months:
        display_months.append(prev_year_month)
    display_months.extend(recent_months)

    ann_map = {
        (r.geo, r.time): (r.value, r.flag)
        for r in annual.itertuples(index=False)
    }
    mon_map = {
        (r.geo, r.time): (r.value, r.flag)
        for r in monthly.itertuples(index=False)
    }

    rows: list[dict] = []
    for g in geos:
        if g not in set(sub["geo"]):
            continue
        row: dict[str, str] = {"Country / Area": GEO_LABELS.get(g, g)}
        for m in display_months:
            val, flag = ann_map.get((g, m), (None, ""))
            row[_format_month_col(m)] = format_rate(val, flag)
        m_val, m_flag = mon_map.get((g, ref_month), (None, ""))
        row[f"Monthly ({_format_month_col(ref_month)})"] = format_rate(m_val, m_flag)
        rows.append(row)

    return pd.DataFrame(rows)


def build_quarterly_table(
    df: pd.DataFrame,
    row_col: str,
    row_labels: dict[str, str],
    row_order: Sequence[str],
    yoy_unit: str,
    qoq_unit: str | None = None,
    ref_quarter: str | None = None,
    n_recent_quarters: int = 6,
    index_col_name: str = "Item",
) -> pd.DataFrame:
    """Build a Eurostat-style quarterly summary table (YoY across recent quarters + latest QoQ)."""
    if df.empty:
        return pd.DataFrame()

    yoy_df = df[df["unit"] == yoy_unit]
    if yoy_df.empty:
        return pd.DataFrame()

    avail_q = sorted(yoy_df["time"].unique().tolist())
    if ref_quarter:
        avail_q = [q for q in avail_q if q <= ref_quarter]
    if not avail_q:
        return pd.DataFrame()

    latest_q = avail_q[-1]
    display_q = avail_q[-n_recent_quarters:]

    yoy_map = {
        (getattr(r, row_col), r.time): (r.value, r.flag)
        for r in yoy_df.itertuples(index=False)
    }

    qoq_map: dict[tuple[str, str], tuple[float, str]] = {}
    if qoq_unit:
        qoq_df = df[df["unit"] == qoq_unit]
        qoq_map = {
            (getattr(r, row_col), r.time): (r.value, r.flag)
            for r in qoq_df.itertuples(index=False)
        }

    present_keys = set(df[row_col].unique())
    rows: list[dict] = []
    for key in row_order:
        if key not in present_keys:
            continue
        row: dict[str, str] = {index_col_name: row_labels.get(key, key)}
        for q in display_q:
            val, flag = yoy_map.get((key, q), (None, ""))
            row[q] = format_rate(val, flag)
        if qoq_unit:
            q_val, q_flag = qoq_map.get((key, latest_q), (None, ""))
            row[f"QoQ ({latest_q})"] = format_rate(q_val, q_flag)
        rows.append(row)

    return pd.DataFrame(rows)
