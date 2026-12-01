"""Eurostat HICP API client and data processing utilities.

Fetches inflation rates (``prc_hicp_minr``) and HICP item weights (``prc_hicp_iw``)
directly from the Eurostat Dissemination Statistics API v1.0 (JSON-stat 2.0 format)
and transforms them into tidy pandas DataFrames ready for visualization.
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
# Reference codebooks (aligned with Eurostat prc_hicp_minr / prc_hicp_iw)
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

# The 4 headline components + All-items HICP used in Eurostat's bar chart
MAIN_FOUR_COMPONENTS: list[str] = [
    "NRG",
    "SERV",
    "FOOD",
    "IGD_NNRG",
]

# Top-level COICOP 2018 divisions (2-digit)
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


def parse_jsonstat(payload: dict) -> pd.DataFrame:
    """Decode a Eurostat JSON-stat 2.0 response into a tidy pandas DataFrame.

    Preserves both numeric ``value`` and Eurostat status ``flag`` (e.g. ``'e'`` for
    estimated values).
    """
    dim_ids: list[str] = payload.get("id", [])
    sizes: list[int] = payload.get("size", [])
    dimensions: dict = payload.get("dimension", {})
    raw_values = payload.get("value", {})
    raw_status = payload.get("status", {})

    if not dim_ids or not sizes:
        return pd.DataFrame()

    # Build ordered category code & label lists for each dimension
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

    # Normalize values & status into dict keyed by integer flat index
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

    # Compute row-major strides for flat-index lookup
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    records: list[dict] = []
    for flat_idx, val in val_map.items():
        rem = flat_idx
        row: dict = {}
        for i, dim_id in enumerate(dim_ids):
            pos = rem // strides[i]
            rem = rem % strides[i]
            code = dim_codes[i][pos]
            row[dim_id] = code
            if dim_id in ("geo", "coicop18", "unit"):
                row[f"{dim_id}_label"] = dim_labels[i].get(code, code)
        row["value"] = float(val)
        row["flag"] = status_map.get(flat_idx, "")
        records.append(row)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Apply cleaner, human-friendly labels where available
    if "geo" in df.columns:
        df["geo_name"] = df["geo"].map(lambda c: GEO_LABELS.get(c, c))
    if "coicop18" in df.columns:
        df["component_name"] = df["coicop18"].map(
            lambda c: ALL_COMPONENTS.get(c, c)
        )
        # Fallback to Eurostat's label if not in our short-name map
        if "coicop18_label" in df.columns:
            mask = df["component_name"] == df["coicop18"]
            df.loc[mask, "component_name"] = df.loc[mask, "coicop18_label"]

    if "time" in df.columns:
        sample = str(df["time"].iloc[0])
        if "-" in sample:
            df["date"] = pd.to_datetime(df["time"], format="%Y-%m", errors="coerce")
        else:
            df["date"] = pd.to_datetime(df["time"], format="%Y", errors="coerce")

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


def fetch_hicp_rates(
    geos: Iterable[str],
    components: Iterable[str],
    units: Iterable[str] = ("RCH_A", "RCH_M"),
    since: str | None = None,
    until: str | None = None,
) -> EurostatResponse:
    """Fetch monthly HICP inflation rates or indices from ``prc_hicp_minr``.

    Parameters
    ----------
    geos:
        Eurostat geo codes (e.g. ``["EA", "DE", "FR"]``).
    components:
        COICOP 2018 codes (e.g. ``["TOTAL", "NRG", "SERV"]``).
    units:
        One or more unit codes from :data:`UNITS`.
    since:
        Start period in ``YYYY-MM`` format (inclusive).
    until:
        End period in ``YYYY-MM`` format (inclusive).
    """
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
# Formatting & Eurostat-style table builders
# ---------------------------------------------------------------------------

def format_rate(value: float | None, flag: str = "", decimals: int = 1) -> str:
    """Format a numeric inflation rate with optional Eurostat flag (e.g. ``3.7e``)."""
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
    """Build a Eurostat Table 1-style summary of inflation components & weights.

    Includes:
    - Component name
    - Item weight (‰) for the reference year
    - Year-ago month (same month previous year, if present in ``rates_df``)
    - Last ``n_recent_months`` annual rates up to ``ref_month``
    - Monthly rate for ``ref_month``
    """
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
            # Fall back to latest available weight year for this geo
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

    # Index lookup maps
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
    """Build a Eurostat Table 2-style comparison table across countries."""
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
