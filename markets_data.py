"""Data loaders and parsers for Financial Markets, Spreads & Commodities.

All external providers (Eurostat, ECB, Bundesbank, FRED, yfinance) are fetched
independently and wrapped in ``try/except`` blocks returning ``ProviderResult`` objects
so a timeout or rate limit in one API never crashes the rest of the dashboard.

No API keys are required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import re
from typing import Any, Sequence

import pandas as pd
import requests

from eurostat_client import _request_eurostat

# ---------------------------------------------------------------------------
# Constants & Codebooks
# ---------------------------------------------------------------------------

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
ECB_DATA_BASE = "https://data-api.ecb.europa.eu/service/data"
BBK_DATA_BASE = "https://api.statistiken.bundesbank.de/rest/data"

EA_SOVEREIGN_GEOS: list[str] = ["DE", "FR", "IT", "ES", "EL", "PT", "AT", "BE", "NL", "EA"]

SOVEREIGN_LABELS: dict[str, str] = {
    "DE": "Germany (Bund)",
    "FR": "France (OAT)",
    "IT": "Italy (BTP)",
    "ES": "Spain (Bono)",
    "EL": "Greece (GGB)",
    "PT": "Portugal (OT)",
    "AT": "Austria (RAGB)",
    "BE": "Belgium (OLO)",
    "NL": "Netherlands (DSL)",
    "EA": "Euro Area (EA)",
    "US": "United States (UST)",
}

# Canonical maturity map (in years) for term-structure charts
TENOR_TO_YEARS: dict[str, float] = {
    "3M": 0.25,
    "6M": 0.5,
    "1Y": 1.0,
    "2Y": 2.0,
    "3Y": 3.0,
    "5Y": 5.0,
    "7Y": 7.0,
    "10Y": 10.0,
    "15Y": 15.0,
    "20Y": 20.0,
    "30Y": 30.0,
}

ECB_YC_TENORS: list[str] = [
    "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y",
]

BBK_SWAP_TENOR_MAP: dict[str, str] = {
    "Z01": "1Y",
    "Z02": "2Y",
    "Z03": "3Y",
    "Z05": "5Y",
    "Z07": "7Y",
    "Z10": "10Y",
    "Z15": "15Y",
    "Z20": "20Y",
    "Z30": "30Y",
}

FRED_UST_TENOR_MAP: dict[str, str] = {
    "DGS3MO": "3M",
    "DGS1": "1Y",
    "DGS2": "2Y",
    "DGS5": "5Y",
    "DGS10": "10Y",
    "DGS20": "20Y",
    "DGS30": "30Y",
}

EURIBOR_TENOR_MAP: dict[str, str] = {
    "W01": "1W",
    "M01": "1M",
    "M03": "3M",
    "M06": "6M",
    "M12": "12M",
}

FRED_YIELD_SERIES: list[str] = [
    "DGS3MO", "DGS1", "DGS2", "DGS5", "DGS10", "DGS20", "DGS30", "T10Y2Y",
]
FRED_MM_SERIES: list[str] = ["SOFR", "EFFR", "DFEDTARU", "DFEDTARL"]
FRED_COMMODITY_SERIES: list[str] = ["DCOILBRENTEU", "DCOILWTICO", "DHHNGSP"]

YF_COMMODITY_TICKERS: dict[str, dict[str, str]] = {
    "TTF=F": {"name": "Dutch TTF Natural Gas", "unit": "EUR/MWh", "group": "energy"},
    "BZ=F": {"name": "Brent Crude Futures", "unit": "USD/bbl", "group": "energy"},
    "CL=F": {"name": "WTI Crude Futures", "unit": "USD/bbl", "group": "energy"},
    "NG=F": {"name": "Henry Hub Natural Gas", "unit": "USD/MMBtu", "group": "energy"},
    "HG=F": {"name": "Copper Futures", "unit": "USD/lb", "group": "metals_ag"},
    "GC=F": {"name": "Gold Futures", "unit": "USD/oz", "group": "metals_ag"},
    "ZW=F": {"name": "Wheat Futures", "unit": "USc/bu", "group": "metals_ag"},
}

FRED_COMMODITY_META: dict[str, dict[str, str]] = {
    "DCOILBRENTEU": {"name": "Brent Crude Spot (FRED)", "unit": "USD/bbl", "group": "energy"},
    "DCOILWTICO": {"name": "WTI Crude Spot (FRED)", "unit": "USD/bbl", "group": "energy"},
    "DHHNGSP": {"name": "Henry Hub Gas Spot (FRED)", "unit": "USD/MMBtu", "group": "energy"},
}

_HTTP_HEADERS = {
    "User-Agent": "EurostatMacroDashboard/1.0 (Academic Research)",
    "Accept": "text/csv, application/json, */*",
}


# ---------------------------------------------------------------------------
# Provider Result Container
# ---------------------------------------------------------------------------


@dataclass
class ProviderResult:
    """Standardized container for fault-isolated market data fetches."""

    provider: str
    dataset: str
    frequency: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    status: str = "OK"
    error: str | None = None
    earliest: str | None = None
    latest: str | None = None
    source_url: str | None = None
    notes: str | None = None

    def audit_row(self) -> dict[str, Any]:
        return {
            "Provider": self.provider,
            "Dataset": self.dataset,
            "Frequency": self.frequency,
            "Earliest": self.earliest or "—",
            "Latest": self.latest or "—",
            "Rows": int(len(self.data)) if isinstance(self.data, pd.DataFrame) else 0,
            "Status": self.status if self.status == "OK" else f"Error: {self.error}",
            "Notes": self.notes or "",
        }


def _date_bounds(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Extract earliest and latest YYYY-MM-DD dates from a DatetimeIndex DataFrame."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return None, None
    valid = df.dropna(how="all")
    if valid.empty:
        return None, None
    return (
        valid.index.min().strftime("%Y-%m-%d"),
        valid.index.max().strftime("%Y-%m-%d"),
    )


# ---------------------------------------------------------------------------
# Pure CSV Parsers (unit-tested independently)
# ---------------------------------------------------------------------------


def parse_fred_csv(csv_text: str, series_id: str | None = None) -> pd.Series:
    """Parse a FRED ``fredgraph.csv`` payload into a float Series indexed by date.

    Converts FRED's ``"."`` missing-value sentinel to ``NaN``.
    """
    if not csv_text or not csv_text.strip():
        return pd.Series(dtype=float, name=series_id)

    df = pd.read_csv(io.StringIO(csv_text), na_values=[".", "", "NA", "NaN"])
    if df.shape[1] < 2:
        return pd.Series(dtype=float, name=series_id)

    date_col = df.columns[0]
    val_col = df.columns[1]
    dates = pd.to_datetime(df[date_col], errors="coerce")
    vals = pd.to_numeric(df[val_col], errors="coerce")
    series = pd.Series(vals.values, index=dates, name=series_id or str(val_col))
    series = series[series.index.notna()].sort_index()
    series = series[~series.index.duplicated(keep="last")]
    return series


def parse_ecb_csv(csv_text: str) -> pd.DataFrame:
    """Parse an ECB Data Portal SDMX ``csvdata`` response into a clean DataFrame."""
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()

    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty:
        return df

    if "OBS_VALUE" in df.columns:
        df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    if "TIME_PERIOD" in df.columns:
        df["date"] = pd.to_datetime(df["TIME_PERIOD"], errors="coerce")
    return df


_BBK_DATE_RE = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?$")


def parse_bundesbank_csv(csv_text: str) -> pd.DataFrame:
    """Parse a Deutsche Bundesbank SDMX ``format=csv`` response into a wide DataFrame.

    Handles:
    - UTF-8 BOM (``\\ufeff``) and semicolon (``;``) delimiter
    - Variable number of metadata rows (``Dezimalstellen``, ``Dimension``, ``Einheit``,
      ``Kommentar``, ``Stand vom``, etc.) before data rows
    - Paired ``*_FLAGS`` columns (automatically dropped)
    - European decimal commas (``2,448``) and dot decimals (``2.448``)
    - Missing-value dots (``.``) -> ``NaN``
    - Daily (``YYYY-MM-DD``) and monthly end-of-month (``YYYY-MM`` -> month-end Timestamp)
    """
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()

    cleaned = csv_text.lstrip("\ufeff")
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame()

    # Row 0 contains the series keys separated by ';'
    raw_header = [col.strip().strip('"') for col in lines[0].split(";")]
    if len(raw_header) < 2:
        return pd.DataFrame()

    # Locate the first data row whose first field matches YYYY-MM-DD or YYYY-MM
    data_start = None
    for idx, ln in enumerate(lines[1:], start=1):
        first_token = ln.split(";", 1)[0].strip().strip('"')
        if _BBK_DATE_RE.match(first_token):
            data_start = idx
            break

    if data_start is None:
        return pd.DataFrame()

    # Identify value columns (skip index 0 which is date, and drop *_FLAGS or empty headers)
    value_col_indices: list[tuple[int, str]] = []
    for idx, col_name in enumerate(raw_header[1:], start=1):
        if col_name and not col_name.endswith("_FLAGS"):
            value_col_indices.append((idx, col_name))

    if not value_col_indices:
        return pd.DataFrame()

    dates: list[str] = []
    rows: list[dict[str, float]] = []
    is_monthly = False

    for ln in lines[data_start:]:
        parts = ln.split(";")
        if not parts:
            continue
        date_str = parts[0].strip().strip('"')
        if not _BBK_DATE_RE.match(date_str):
            continue
        if len(date_str) == 7:
            is_monthly = True
        dates.append(date_str)
        rec: dict[str, float] = {}
        for col_idx, col_name in value_col_indices:
            raw_val = parts[col_idx].strip().strip('"') if col_idx < len(parts) else ""
            if raw_val in ("", ".", "-", "NA", "NaN"):
                rec[col_name] = float("nan")
            else:
                # Handle European comma decimals safely (e.g., "2,448" -> "2.448")
                norm = raw_val.replace(",", ".")
                try:
                    rec[col_name] = float(norm)
                except ValueError:
                    rec[col_name] = float("nan")
        rows.append(rec)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if is_monthly:
        idx_dt = pd.PeriodIndex(dates, freq="M").to_timestamp(how="end").normalize()
    else:
        idx_dt = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")

    df.index = idx_dt
    df.index.name = "date"
    df = df[df.index.notna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


# ---------------------------------------------------------------------------
# Fault-Isolated Provider Fetchers
# ---------------------------------------------------------------------------


def _fetch_fred_series_batch(
    series_ids: Sequence[str],
    provider_label: str,
    dataset_label: str,
    start_date: str | None = None,
    timeout: int = 20,
) -> ProviderResult:
    """Fetch a batch of FRED CSV series over a single keep-alive session.

    Uses sequential keep-alive requests with ``cosd`` date filtering to avoid
    FRED's concurrent-connection throttling/resets.
    """
    series_map: dict[str, pd.Series] = {}
    errors: list[str] = []

    with requests.Session() as session:
        for sid in series_ids:
            params: dict[str, str] = {"id": sid}
            if start_date is not None:
                params["cosd"] = start_date
            last_exc: Exception | None = None
            for _attempt in range(2):
                try:
                    resp = session.get(FRED_CSV_URL, params=params, timeout=timeout)
                    resp.raise_for_status()
                    s = parse_fred_csv(resp.text, series_id=sid)
                    if start_date is not None and not s.empty:
                        s = s.loc[s.index >= pd.Timestamp(start_date)]
                    if not s.empty:
                        series_map[sid] = s
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                errors.append(f"{sid}: {last_exc}")

    if not series_map:
        return ProviderResult(
            provider=provider_label,
            dataset=dataset_label,
            frequency="Daily",
            status="Error",
            error="; ".join(errors) if errors else "No data returned",
            source_url=f"{FRED_CSV_URL}?id={series_ids[0]}",
        )

    df = pd.concat(series_map, axis=1).sort_index()
    df.index.name = "date"
    earliest, latest = _date_bounds(df)
    notes = f"Partial errors: {'; '.join(errors)}" if errors else None
    return ProviderResult(
        provider=provider_label,
        dataset=dataset_label,
        frequency="Daily",
        data=df,
        status="OK",
        earliest=earliest,
        latest=latest,
        source_url="https://fred.stlouisfed.org/",
        notes=notes,
    )


def fetch_eurostat_sovereign_yields(
    geos: Sequence[str] = EA_SOVEREIGN_GEOS,
    since_month: str = "2005-01",
) -> ProviderResult:
    """Fetch 10Y EMU convergence criterion sovereign bond yields from Eurostat.

    Note: Eurostat's Dissemination API returns HTTP 404 for ``irt_lt_mcby_d``;
    the official live dataset is ``irt_lt_mcby_m`` (monthly). Daily German 10Y Bund
    yields are supplemented separately via Bundesbank ``BBSSY`` for daily US–DE spreads.
    """
    try:
        params: list[tuple[str, str]] = [
            ("int_rt", "MCBY"),
            ("sinceTimePeriod", since_month),
        ]
        for g in geos:
            params.append(("geo", g))

        resp = _request_eurostat("irt_lt_mcby_m", params, timeout=30)
        raw = resp.data
        if raw.empty:
            return ProviderResult(
                provider="Eurostat",
                dataset="irt_lt_mcby_m",
                frequency="Monthly",
                status="Error",
                error="Empty response from Eurostat irt_lt_mcby_m",
                source_url=resp.request_url,
            )

        # Normalize monthly timestamps to month-end for clean alignment
        work = raw.copy()
        work["date"] = pd.PeriodIndex(work["time"], freq="M").to_timestamp(how="end").normalize()
        wide = work.pivot_table(index="date", columns="geo", values="value", aggfunc="last")
        wide = wide.sort_index()
        wide.index.name = "date"
        earliest, latest = _date_bounds(wide)
        return ProviderResult(
            provider="Eurostat",
            dataset="irt_lt_mcby_m",
            frequency="Monthly",
            data=wide,
            status="OK",
            earliest=earliest,
            latest=latest,
            source_url=resp.request_url,
            notes="EMU 10Y convergence yields (irt_lt_mcby_d is 404 on Eurostat API; using official irt_lt_mcby_m).",
        )
    except Exception as exc:
        return ProviderResult(
            provider="Eurostat",
            dataset="irt_lt_mcby_m",
            frequency="Monthly",
            status="Error",
            error=str(exc),
        )


def fetch_bundesbank_bund_10y(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily 10-year German Federal Bond (Bund) yield from Bundesbank ``BBSSY``."""
    key = "D.REN.EUR.A630.000000WT1010.A"
    url = f"{BBK_DATA_BASE}/BBSSY/{key}?startPeriod={start_date}&format=csv"
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=25)
        resp.raise_for_status()
        df = parse_bundesbank_csv(resp.text)
        if df.empty:
            return ProviderResult(
                provider="Bundesbank",
                dataset="BBSSY (DE 10Y Bund)",
                frequency="Daily",
                status="Error",
                error="No data parsed from BBSSY",
                source_url=url,
            )
        # Rename single column to "DE"
        df = df.iloc[:, [0]].rename(columns={df.columns[0]: "DE"}).dropna()
        earliest, latest = _date_bounds(df)
        return ProviderResult(
            provider="Bundesbank",
            dataset="BBSSY (DE 10Y Bund)",
            frequency="Daily",
            data=df,
            status="OK",
            earliest=earliest,
            latest=latest,
            source_url=url,
            notes="Daily 10Y German Bund yield (used for daily US–Bund spread).",
        )
    except Exception as exc:
        return ProviderResult(
            provider="Bundesbank",
            dataset="BBSSY (DE 10Y Bund)",
            frequency="Daily",
            status="Error",
            error=str(exc),
            source_url=url,
        )


def fetch_fred_yields(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily US Treasury constant-maturity yields and T10Y2Y from FRED."""
    return _fetch_fred_series_batch(
        series_ids=FRED_YIELD_SERIES,
        provider_label="FRED",
        dataset_label="US Treasury Yields (DGS* / T10Y2Y)",
        start_date=start_date,
    )


def fetch_ecb_yield_curves(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily ECB Euro Area AAA (``G_N_A``) and All-Issuer (``G_N_C``) spot curves.

    Returns a wide DataFrame with columns like ``AAA_3M``..``AAA_30Y`` and
    ``ALL_3M``..``ALL_30Y``.
    """
    sr_keys = "+".join(f"SR_{t}" for t in ECB_YC_TENORS)
    key = f"B.U2.EUR.4F.G_N_A+G_N_C.SV_C_YM.{sr_keys}"
    url = f"{ECB_DATA_BASE}/YC/{key}?startPeriod={start_date}&detail=dataonly&format=csvdata"
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=40)
        resp.raise_for_status()
        raw = parse_ecb_csv(resp.text)
        if raw.empty or "DATA_TYPE_FM" not in raw.columns:
            return ProviderResult(
                provider="ECB",
                dataset="YC (EA Spot Curves)",
                frequency="Daily",
                status="Error",
                error="Empty or unexpected ECB YC CSV response",
                source_url=url,
            )

        work = raw.dropna(subset=["date", "OBS_VALUE"]).copy()
        prefix_map = {"G_N_A": "AAA", "G_N_C": "ALL"}
        work["curve_prefix"] = work["INSTRUMENT_FM"].map(prefix_map)
        work["tenor"] = work["DATA_TYPE_FM"].str.replace("SR_", "", regex=False)
        work["col"] = work["curve_prefix"] + "_" + work["tenor"]
        work = work.dropna(subset=["col"])

        wide = work.pivot_table(index="date", columns="col", values="OBS_VALUE", aggfunc="last")
        wide = wide.sort_index()
        wide.index.name = "date"
        earliest, latest = _date_bounds(wide)
        return ProviderResult(
            provider="ECB",
            dataset="YC (EA Spot Curves)",
            frequency="Daily",
            data=wide,
            status="OK",
            earliest=earliest,
            latest=latest,
            source_url=url,
            notes="AAA (G_N_A) and All-Issuer (G_N_C) Euro Area spot curves (3M–30Y).",
        )
    except Exception as exc:
        return ProviderResult(
            provider="ECB",
            dataset="YC (EA Spot Curves)",
            frequency="Daily",
            status="Error",
            error=str(exc),
            source_url=url,
        )


def fetch_bundesbank_swap_curve(start_period: str = "2005-01") -> ProviderResult:
    """Fetch monthly end-of-month Zero-Coupon EUR Swap Curve from Bundesbank ``BBSDI``."""
    z_keys = "+".join(BBK_SWAP_TENOR_MAP.keys())
    key = f"M.SWAPBOOT.{z_keys}"
    url = f"{BBK_DATA_BASE}/BBSDI/{key}?startPeriod={start_period}&format=csv"
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=25)
        resp.raise_for_status()
        df = parse_bundesbank_csv(resp.text)
        if df.empty:
            return ProviderResult(
                provider="Bundesbank",
                dataset="BBSDI (EUR Swap Curve)",
                frequency="Monthly (EOM)",
                status="Error",
                error="No data parsed from BBSDI",
                source_url=url,
            )

        rename_map: dict[str, str] = {}
        for col in df.columns:
            code = col.split(".")[-1]
            if code in BBK_SWAP_TENOR_MAP:
                rename_map[col] = BBK_SWAP_TENOR_MAP[code]
        df = df.rename(columns=rename_map)
        keep = [t for t in BBK_SWAP_TENOR_MAP.values() if t in df.columns]
        df = df[keep].dropna(how="all")
        earliest, latest = _date_bounds(df)
        return ProviderResult(
            provider="Bundesbank",
            dataset="BBSDI (EUR Swap Curve)",
            frequency="Monthly (EOM)",
            data=df,
            status="OK",
            earliest=earliest,
            latest=latest,
            source_url=url,
            notes="Bootstrapped zero-coupon EUR swap curve (1Y–30Y, monthly end-of-month).",
        )
    except Exception as exc:
        return ProviderResult(
            provider="Bundesbank",
            dataset="BBSDI (EUR Swap Curve)",
            frequency="Monthly (EOM)",
            status="Error",
            error=str(exc),
            source_url=url,
        )


def fetch_bundesbank_euribor(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily Euribor rates (1W, 1M, 3M, 6M, 12M) from Bundesbank ``BBIG1`` (T+1)."""
    tenors = "+".join(EURIBOR_TENOR_MAP.keys())
    key = f"D.D0.EUR.MMKT.EURIBOR.{tenors}.BID._Z"
    url = f"{BBK_DATA_BASE}/BBIG1/{key}?startPeriod={start_date}&format=csv"
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=30)
        resp.raise_for_status()
        df = parse_bundesbank_csv(resp.text)
        if df.empty:
            return ProviderResult(
                provider="Bundesbank",
                dataset="BBIG1 (Daily Euribor)",
                frequency="Daily (T+1)",
                status="Error",
                error="No data parsed from BBIG1",
                source_url=url,
            )

        rename_map: dict[str, str] = {}
        for col in df.columns:
            for code, label in EURIBOR_TENOR_MAP.items():
                if f".{code}." in col:
                    rename_map[col] = f"Euribor_{label}"
                    break
        df = df.rename(columns=rename_map)
        keep = [f"Euribor_{lbl}" for lbl in EURIBOR_TENOR_MAP.values() if f"Euribor_{lbl}" in df.columns]
        df = df[keep].dropna(how="all")
        earliest, latest = _date_bounds(df)
        return ProviderResult(
            provider="Bundesbank",
            dataset="BBIG1 (Daily Euribor)",
            frequency="Daily (T+1)",
            data=df,
            status="OK",
            earliest=earliest,
            latest=latest,
            source_url=url,
            notes="EMMI daily Euribor (1W, 1M, 3M, 6M, 12M; published T+1 business day).",
        )
    except Exception as exc:
        return ProviderResult(
            provider="Bundesbank",
            dataset="BBIG1 (Daily Euribor)",
            frequency="Daily (T+1)",
            status="Error",
            error=str(exc),
            source_url=url,
        )


def fetch_ecb_estr_and_policy(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily €STR (ECB ``EST``, with Bundesbank ``BBMMB`` fallback) & ECB Policy Rates (``FM``).

    Returns a wide DataFrame with columns ``ESTR``, ``DFR``, ``MRO``, ``MLF``.
    """
    est_url = f"{ECB_DATA_BASE}/EST/B.EU000A2X2A25.WT?startPeriod={start_date}&detail=dataonly&format=csvdata"
    bbk_est_url = f"{BBK_DATA_BASE}/BBMMB/D.EU000A2X2A25.WT?startPeriod={start_date}&format=csv"
    fm_url = (
        f"{ECB_DATA_BASE}/FM/D.U2.EUR.4F.KR.DFR+MRR_FR+MLFR.LEV"
        f"?startPeriod={start_date}&detail=dataonly&format=csvdata"
    )

    parts: dict[str, pd.Series] = {}
    notes_list: list[str] = []
    errors: list[str] = []

    # 1. €STR from ECB EST (with Bundesbank BBMMB fallback)
    try:
        r_est = requests.get(est_url, headers=_HTTP_HEADERS, timeout=25)
        r_est.raise_for_status()
        df_est = parse_ecb_csv(r_est.text).dropna(subset=["date", "OBS_VALUE"])
        if not df_est.empty:
            s_est = df_est.set_index("date")["OBS_VALUE"].sort_index()
            parts["ESTR"] = s_est[~s_est.index.duplicated(keep="last")]
    except Exception as exc_ecb:
        try:
            r_bbk = requests.get(bbk_est_url, headers=_HTTP_HEADERS, timeout=25)
            r_bbk.raise_for_status()
            df_bbk = parse_bundesbank_csv(r_bbk.text)
            if not df_bbk.empty:
                parts["ESTR"] = df_bbk.iloc[:, 0].dropna()
                notes_list.append("€STR served via Bundesbank BBMMB fallback.")
        except Exception as exc_bbk:
            errors.append(f"€STR failed (ECB: {exc_ecb}; BBK: {exc_bbk})")

    # 2. ECB Policy Rates (DFR, MRO, MLF) from ECB FM
    try:
        r_fm = requests.get(fm_url, headers=_HTTP_HEADERS, timeout=25)
        r_fm.raise_for_status()
        df_fm = parse_ecb_csv(r_fm.text).dropna(subset=["date", "OBS_VALUE"])
        if not df_fm.empty and "PROVIDER_FM_ID" in df_fm.columns:
            fm_map = {"DFR": "DFR", "MRR_FR": "MRO", "MLFR": "MLF"}
            for raw_code, col_name in fm_map.items():
                sub = df_fm[df_fm["PROVIDER_FM_ID"] == raw_code]
                if not sub.empty:
                    s = sub.set_index("date")["OBS_VALUE"].sort_index()
                    parts[col_name] = s[~s.index.duplicated(keep="last")]
    except Exception as exc_fm:
        errors.append(f"ECB FM failed: {exc_fm}")

    if not parts:
        return ProviderResult(
            provider="ECB",
            dataset="EST (€STR) & FM (Policy Rates)",
            frequency="Daily",
            status="Error",
            error="; ".join(errors) if errors else "No data returned",
            source_url=fm_url,
        )

    df = pd.concat(parts, axis=1).sort_index()
    df.index.name = "date"
    earliest, latest = _date_bounds(df)
    if errors:
        notes_list.append("; ".join(errors))
    return ProviderResult(
        provider="ECB",
        dataset="EST (€STR) & FM (Policy Rates)",
        frequency="Daily",
        data=df,
        status="OK",
        earliest=earliest,
        latest=latest,
        source_url=fm_url,
        notes=" ".join(notes_list) if notes_list else "€STR + ECB DFR, MRO (MRR_FR), MLF (MLFR).",
    )


def fetch_fred_money_market(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily US money-market and Fed policy rates (SOFR, EFFR, DFEDTARU, DFEDTARL)."""
    return _fetch_fred_series_batch(
        series_ids=FRED_MM_SERIES,
        provider_label="FRED",
        dataset_label="US Policy & Money Market (SOFR/EFFR/Fed Funds)",
        start_date=start_date,
    )


def fetch_fred_commodities(start_date: str = "2005-01-01") -> ProviderResult:
    """Fetch daily official spot commodity benchmarks from FRED (Brent, WTI, Henry Hub)."""
    return _fetch_fred_series_batch(
        series_ids=FRED_COMMODITY_SERIES,
        provider_label="FRED",
        dataset_label="Commodity Spot Benchmarks (Brent/WTI/Henry Hub)",
        start_date=start_date,
    )


def fetch_yfinance_commodities(period: str = "10y") -> ProviderResult:
    """Fetch daily continuous commodity futures from Yahoo Finance via ``yfinance``."""
    tickers = list(YF_COMMODITY_TICKERS.keys())
    try:
        import yfinance as yf

        raw = yf.download(
            tickers=tickers,
            period=period,
            auto_adjust=False,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return ProviderResult(
                provider="yfinance",
                dataset="Commodity Futures (TTF/Brent/WTI/NG/HG/GC/ZW)",
                frequency="Daily (T+0)",
                status="Error",
                error="Empty DataFrame returned by yfinance",
                source_url="https://finance.yahoo.com/",
            )

        # Handle both MultiIndex (Price, Ticker) and single-ticker flat columns cleanly
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                close = raw["Close"].copy()
            elif "Close" in raw.columns.get_level_values(-1):
                close = raw.xs("Close", axis=1, level=-1).copy()
            else:
                close = raw.copy()
        else:
            if "Close" in raw.columns:
                close = raw[["Close"]].rename(columns={"Close": tickers[0]})
            else:
                close = raw.copy()

        close.index = pd.to_datetime(close.index).tz_localize(None)
        close = close.sort_index()
        close.index.name = "date"
        # Keep only requested tickers that returned at least 1 valid observation
        valid_cols = [c for c in tickers if c in close.columns and close[c].notna().any()]
        close = close[valid_cols].apply(pd.to_numeric, errors="coerce")
        earliest, latest = _date_bounds(close)
        missing = [t for t in tickers if t not in valid_cols]
        notes = f"Missing tickers: {', '.join(missing)}" if missing else "All 7 continuous futures loaded."
        return ProviderResult(
            provider="yfinance",
            dataset="Commodity Futures (TTF/Brent/WTI/NG/HG/GC/ZW)",
            frequency="Daily (T+0)",
            data=close,
            status="OK" if valid_cols else "Error",
            error=None if valid_cols else "All commodity tickers returned empty",
            earliest=earliest,
            latest=latest,
            source_url="https://finance.yahoo.com/",
            notes=notes,
        )
    except Exception as exc:
        return ProviderResult(
            provider="yfinance",
            dataset="Commodity Futures (TTF/Brent/WTI/NG/HG/GC/ZW)",
            frequency="Daily (T+0)",
            status="Error",
            error=str(exc),
            source_url="https://finance.yahoo.com/",
        )
