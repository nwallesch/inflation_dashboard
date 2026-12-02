"""Fault-isolated data loaders for the Wages & Productivity section.

Reuses the existing Eurostat client (``eurostat_client.py``) and ECB CSV parser
(``markets_data.py``) rather than duplicating HTTP clients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests

from eurostat_client import (
    EA21_COUNTRIES,
    _map_ea_to_ea21_params,
    _request_eurostat,
    _restore_ea_alias,
    _select_best_sadj,
    fetch_gdp_data,
    fetch_hicp_rates,
    fetch_wages_data,
)
from markets_data import ECB_DATA_BASE, parse_ecb_csv

_EUROZONE_GEOS: set[str] = set(EA21_COUNTRIES) | {"EA", "EA20", "EA21", "EA19"}

LCI_SECTOR_LABELS: dict[str, str] = {
    "B-S": "Total Economy (B-S)",
    "B-N": "Business Economy (B-N)",
    "B-E": "Industry (B-E)",
    "F": "Construction (F)",
    "G-N": "Market Services (G-N)",
    "O-S": "Public & Non-Market Services (O-S)",
}


@dataclass
class WagesDatasetResult:
    """Fault-isolated loader result carrying coverage and seasonal-adjustment metadata."""

    source: str
    dataset: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    status: str = "OK"
    error: str | None = None
    s_adj_used: str = "—"
    earliest: str | None = None
    latest: str | None = None
    notes: str = ""

    def audit_row(self) -> dict[str, Any]:
        return {
            "Source": self.source,
            "Dataset": self.dataset,
            "Adjustment": self.s_adj_used,
            "Earliest": self.earliest or "—",
            "Latest": self.latest or "—",
            "Rows": int(len(self.data)),
            "Status": self.status if self.status == "OK" else f"Error: {self.error}",
            "Notes": self.notes,
        }


def fetch_lp_ulc_indices(
    geo: str,
    since_quarter: str = "2015-Q1",
) -> WagesDatasetResult:
    """Fetch quarterly RLPR & NULC indices (``I20``) from ``namq_10_lp_ulc``.

    Prefers ``SCA`` (seasonally & calendar adjusted) and automatically falls back
    to ``NSA`` if ``SCA`` is unavailable for a given series/country.
    """
    try:
        mapped_geos, _ = _map_ea_to_ea21_params([geo])
        params: list[tuple[str, str]] = [
            ("sinceTimePeriod", since_quarter),
            ("unit", "I20"),
            ("s_adj", "SCA"),
            ("s_adj", "NSA"),
        ]
        for g in mapped_geos:
            params.append(("geo", g))
        for item in ("RLPR_HW", "RLPR_PER", "NULC_HW", "NULC_PER"):
            params.append(("na_item", item))

        resp = _request_eurostat("namq_10_lp_ulc", params, timeout=30)
        df = _restore_ea_alias(resp.data, [geo])
        if df.empty:
            return WagesDatasetResult(
                source="Eurostat",
                dataset="namq_10_lp_ulc",
                status="Error",
                error=f"No I20 index data returned for {geo}",
            )

        best = _select_best_sadj(df, group_cols=["geo", "na_item", "time"], priority=("SCA", "NSA"))
        s_adj_used = ", ".join(sorted(best["s_adj"].dropna().unique().tolist())) if "s_adj" in best.columns else "—"
        wide = best.pivot_table(index="time", columns="na_item", values="value", aggfunc="last").sort_index()
        earliest = str(wide.index.min()) if not wide.empty else None
        latest = str(wide.index.max()) if not wide.empty else None
        return WagesDatasetResult(
            source="Eurostat",
            dataset="namq_10_lp_ulc (I20)",
            data=wide,
            status="OK",
            s_adj_used=s_adj_used,
            earliest=earliest,
            latest=latest,
            notes="RLPR & NULC indices (2020=100); nominal compensation derived via NULC * RLPR / 100.",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="Eurostat",
            dataset="namq_10_lp_ulc (I20)",
            status="Error",
            error=str(exc),
        )


def fetch_gdp_deflator_index(
    geo: str,
    since_quarter: str = "2015-Q1",
) -> WagesDatasetResult:
    """Fetch quarterly GDP deflator index (``PD20_EUR`` for Eurozone, ``PD20_NAC`` otherwise)."""
    unit = "PD20_EUR" if geo in _EUROZONE_GEOS else "PD20_NAC"
    try:
        resp = fetch_gdp_data(
            geos=[geo],
            na_items=["B1GQ"],
            units=[unit],
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        df = resp.data
        if df.empty:
            return WagesDatasetResult(
                source="Eurostat",
                dataset=f"namq_10_gdp ({unit})",
                status="Error",
                error=f"No GDP deflator ({unit}) returned for {geo}",
            )
        best = _select_best_sadj(df, group_cols=["geo", "time"], priority=("SCA", "SA", "NSA"))
        s_adj_used = ", ".join(sorted(best["s_adj"].dropna().unique().tolist())) if "s_adj" in best.columns else "—"
        out = best[["time", "value"]].drop_duplicates(subset=["time"]).set_index("time").sort_index()
        return WagesDatasetResult(
            source="Eurostat",
            dataset=f"namq_10_gdp ({unit})",
            data=out,
            status="OK",
            s_adj_used=s_adj_used,
            earliest=str(out.index.min()),
            latest=str(out.index.max()),
            notes=f"Quarterly GDP price deflator (2020=100, {unit}).",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="Eurostat",
            dataset=f"namq_10_gdp ({unit})",
            status="Error",
            error=str(exc),
        )


def fetch_ecb_sa_hicp_monthly(
    geo: str,
    since_month: str = "2015-01",
) -> WagesDatasetResult:
    """Fetch official seasonally adjusted monthly HICP index from ECB ``ICP`` dataflow.

    Series key: ``ICP/M.U2.Y.000000.3.INX`` (Euro Area aggregate only).
    Returns clean ``N/A`` for individual member states where ECB does not publish SA HICP.
    """
    if geo not in ("EA", "EA20", "EA21", "EA19"):
        return WagesDatasetResult(
            source="ECB",
            dataset="ICP (Official SA HICP)",
            status="N/A",
            s_adj_used="SA",
            notes=f"ECB official SA HICP (ICP) is published for Euro Area only (Log-STL used for {geo}).",
        )

    url = (
        f"{ECB_DATA_BASE}/ICP/M.U2.Y.000000.3.INX"
        f"?startPeriod={since_month}&detail=dataonly&format=csvdata"
    )
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code in (400, 404):
            return WagesDatasetResult(
                source="ECB",
                dataset="ICP (Official SA HICP)",
                status="N/A",
                notes="ECB ICP SA HICP endpoint unavailable; falling back to Log-STL.",
            )
        resp.raise_for_status()
        raw = parse_ecb_csv(resp.text)
        if raw.empty or "TIME_PERIOD" not in raw.columns:
            return WagesDatasetResult(
                source="ECB",
                dataset="ICP (Official SA HICP)",
                status="Error",
                error="Empty response from ECB ICP SA HICP",
            )
        out = (
            raw[["TIME_PERIOD", "OBS_VALUE"]]
            .dropna()
            .rename(columns={"TIME_PERIOD": "time", "OBS_VALUE": "value"})
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True)
        )
        return WagesDatasetResult(
            source="ECB",
            dataset="ICP (Official SA HICP)",
            data=out,
            status="OK",
            s_adj_used="SA",
            earliest=str(out["time"].min()),
            latest=str(out["time"].max()),
            notes="ECB official seasonally adjusted monthly HICP index (M.U2.Y.000000.3.INX).",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="ECB",
            dataset="ICP (Official SA HICP)",
            status="Error",
            error=str(exc),
        )


def fetch_hicp_index_monthly(
    geo: str,
    since_month: str = "2015-01",
) -> WagesDatasetResult:
    """Fetch live monthly all-items HICP index (``I25``) from ``prc_hicp_minr``."""
    hicp_geo = "EA" if geo in ("EA", "EA20", "EA21") else geo
    try:
        resp = fetch_hicp_rates(
            geos=[hicp_geo],
            components=["TOTAL"],
            units=["I25"],
            since=since_month,
            until="2030-12",
        )
        df = resp.data
        if df.empty:
            return WagesDatasetResult(
                source="Eurostat",
                dataset="prc_hicp_minr (I25)",
                status="Error",
                error=f"No HICP index returned for {hicp_geo}",
            )
        out = df[["time", "value"]].drop_duplicates(subset=["time"]).sort_values("time")
        return WagesDatasetResult(
            source="Eurostat",
            dataset="prc_hicp_minr (I25)",
            data=out,
            status="OK",
            s_adj_used="NSA",
            earliest=str(out["time"].min()),
            latest=str(out["time"].max()),
            notes="Monthly All-items HICP index (2025=100), aggregated to quarterly means.",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="Eurostat",
            dataset="prc_hicp_minr (I25)",
            status="Error",
            error=str(exc),
        )


def fetch_lci_components_and_sectors(
    geo: str,
    since_quarter: str = "2015-Q1",
) -> WagesDatasetResult:
    """Fetch quarterly Labour Cost Index (``lc_lci_r2_q``, CA) across components & NACE sectors."""
    try:
        resp = fetch_wages_data(
            geos=[geo],
            lcstructs=["D1_D4_MD5", "D11", "D12_D4_MD5"],
            sectors=list(LCI_SECTOR_LABELS.keys()),
            units=["PCH_SM", "I20"],
            since_quarter=since_quarter,
            until_quarter="2030-Q4",
        )
        df = resp.data
        if df.empty:
            return WagesDatasetResult(
                source="Eurostat",
                dataset="lc_lci_r2_q",
                status="Error",
                error=f"No LCI data returned for {geo}",
            )
        s_adj_used = ", ".join(sorted(df["s_adj"].dropna().unique().tolist())) if "s_adj" in df.columns else "CA"
        return WagesDatasetResult(
            source="Eurostat",
            dataset="lc_lci_r2_q",
            data=df,
            status="OK",
            s_adj_used=s_adj_used,
            earliest=str(df["time"].min()),
            latest=str(df["time"].max()),
            notes="Calendar-adjusted (CA) LCI YoY % & I20 index across Total, Wages (D11), Non-Wage (D12) and NACE sectors.",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="Eurostat",
            dataset="lc_lci_r2_q",
            status="Error",
            error=str(exc),
        )


def fetch_ecb_negotiated_wages(
    geo: str,
    start_quarter: str = "2015-Q1",
) -> WagesDatasetResult:
    """Fetch Euro Area Indicator of Negotiated Wage Rates from ECB ``STS`` dataflow.

    Series key: ``STS/Q.I9.N.INWR.000000.3.ANR`` (Euro Area YoY %).
    Gracefully returns an empty ``Not applicable`` status when a single non-EA country
    is selected, since ECB publishes ``INWR`` only for the Euro Area aggregate.
    """
    if geo not in ("EA", "EA20", "EA21"):
        return WagesDatasetResult(
            source="ECB",
            dataset="STS (Negotiated Wages INWR)",
            status="N/A",
            s_adj_used="NSA",
            notes=f"ECB Negotiated Wages (INWR) is published for Euro Area aggregate only (not {geo}).",
        )

    url = (
        f"{ECB_DATA_BASE}/STS/Q.I9.N.INWR.000000.3.ANR"
        f"?startPeriod={start_quarter}&detail=dataonly&format=csvdata"
    )
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw = parse_ecb_csv(resp.text)
        if raw.empty or "TIME_PERIOD" not in raw.columns:
            return WagesDatasetResult(
                source="ECB",
                dataset="STS (Negotiated Wages INWR)",
                status="Error",
                error="Empty response from ECB STS INWR",
            )
        work = raw[["TIME_PERIOD", "OBS_VALUE"]].dropna().copy()
        work = work.rename(columns={"TIME_PERIOD": "quarter", "OBS_VALUE": "negotiated_yoy"})
        work = work.drop_duplicates(subset=["quarter"]).set_index("quarter").sort_index()
        return WagesDatasetResult(
            source="ECB",
            dataset="STS (Negotiated Wages INWR)",
            data=work,
            status="OK",
            s_adj_used="NSA",
            earliest=str(work.index.min()),
            latest=str(work.index.max()),
            notes="ECB Indicator of Negotiated Wage Rates (YoY %, Euro Area Q.I9.N.INWR.000000.3.ANR).",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="ECB",
            dataset="STS (Negotiated Wages INWR)",
            status="Error",
            error=str(exc),
        )


def fetch_ecb_wage_tracker(
    geo: str,
    start_quarter: str = "2020-Q1",
) -> WagesDatasetResult:
    """Attempt to fetch forward-looking ECB Wage Tracker (``EWT``) for Euro Area.

    Gracefully returns ``N/A`` when unavailable on the public SDMX endpoint or when
    a single country is selected.
    """
    if geo not in ("EA", "EA20", "EA21"):
        return WagesDatasetResult(
            source="ECB",
            dataset="EWT (ECB Wage Tracker)",
            status="N/A",
            notes=f"Forward-looking ECB Wage Tracker applies to Euro Area aggregate only (not {geo}).",
        )

    url = f"{ECB_DATA_BASE}/EWT/Q.U2.N.WT.T.ANR?startPeriod={start_quarter}&detail=dataonly&format=csvdata"
    try:
        resp = requests.get(url, timeout=12)
        if resp.status_code in (400, 404):
            return WagesDatasetResult(
                source="ECB",
                dataset="EWT (ECB Wage Tracker)",
                status="N/A",
                notes="ECB EWT dataflow is not exposed on the public SDMX REST endpoint; hidden gracefully.",
            )
        resp.raise_for_status()
        raw = parse_ecb_csv(resp.text)
        if raw.empty or "TIME_PERIOD" not in raw.columns:
            return WagesDatasetResult(
                source="ECB",
                dataset="EWT (ECB Wage Tracker)",
                status="N/A",
                notes="No EWT observations returned.",
            )
        work = raw[["TIME_PERIOD", "OBS_VALUE"]].dropna().copy()
        work = work.rename(columns={"TIME_PERIOD": "quarter", "OBS_VALUE": "ewt_yoy"})
        work = work.drop_duplicates(subset=["quarter"]).set_index("quarter").sort_index()
        return WagesDatasetResult(
            source="ECB",
            dataset="EWT (ECB Wage Tracker)",
            data=work,
            status="OK",
            s_adj_used="NSA",
            earliest=str(work.index.min()),
            latest=str(work.index.max()),
            notes="Forward-looking ECB Wage Tracker (YoY %).",
        )
    except Exception as exc:
        return WagesDatasetResult(
            source="ECB",
            dataset="EWT (ECB Wage Tracker)",
            status="Error",
            error=str(exc),
        )
