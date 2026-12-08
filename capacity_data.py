"""FRED data loaders for the Capacity Utilisation section.

Reuses the keep-alive FRED CSV batch loader and ``ProviderResult`` container from
``markets_data.py`` — no API key required and fully fault-isolated.
"""

from __future__ import annotations

from typing import Sequence

from eurostat_client import GEO_LABELS
from markets_data import ProviderResult, _fetch_fred_series_batch

# ---------------------------------------------------------------------------
# 1. European & Transatlantic Manufacturing Capacity Utilisation (Quarterly, %, SA)
#    Source on FRED: OECD / DG ECFIN Harmonised Business Surveys (BSCURT02*Q160S)
#    plus Federal Reserve Quarterly Manufacturing Capacity Utilisation for US.
# ---------------------------------------------------------------------------

FRED_EU_CAPUT_MAP: dict[str, str] = {
    "EA": "BSCURT02EZQ160S",  # Euro Area
    "DE": "BSCURT02DEQ160S",  # Germany
    "FR": "BSCURT02FRQ160S",  # France
    "IT": "BSCURT02ITQ160S",  # Italy
    "ES": "BSCURT02ESQ160S",  # Spain
    "NL": "BSCURT02NLQ160S",  # Netherlands
    "BE": "BSCURT02BEQ160S",  # Belgium
    "AT": "BSCURT02ATQ160S",  # Austria
    "PT": "BSCURT02PTQ160S",  # Portugal
    "EL": "BSCURT02GRQ160S",  # Greece (Eurostat EL -> FRED GR)
    "FI": "BSCURT02FIQ160S",  # Finland
    "IE": "BSCURT02IEQ160S",  # Ireland
    "LU": "BSCURT02LUQ160S",  # Luxembourg
    "SK": "BSCURT02SKQ160S",  # Slovakia
    "SI": "BSCURT02SIQ160S",  # Slovenia
    "EE": "BSCURT02EEQ160S",  # Estonia
    "PL": "BSCURT02PLQ160S",  # Poland
    "SE": "BSCURT02SEQ160S",  # Sweden
    "DK": "BSCURT02DKQ160S",  # Denmark
    "CZ": "BSCURT02CZQ160S",  # Czechia
    "HU": "BSCURT02HUQ160S",  # Hungary
    "NO": "BSCURT02NOQ160S",  # Norway
    "CH": "BSCURT02CHQ160S",  # Switzerland
    "US": "CAPUTLB50001SQ",   # United States (Fed G.17 Total/Mfg Quarterly SA, %)
}

# Reverse lookup: FRED series ID -> dashboard geo code
_FRED_TO_GEO: dict[str, str] = {v: k for k, v in FRED_EU_CAPUT_MAP.items()}

# ---------------------------------------------------------------------------
# 2. US Federal Reserve G.17 Industrial Capacity Utilisation Suite (Monthly, %, SA)
# ---------------------------------------------------------------------------

FRED_US_G17_BROAD: dict[str, str] = {
    "TCU": "Total Industry (Mfg, Mining & Utilities)",
    "MCUMFN": "Manufacturing (NAICS)",
    "CAPUTLG21S": "Mining (Oil, Gas & Minerals)",
    "CAPUTLG2211A2S": "Electric & Gas Utilities",
}

FRED_US_G17_STAGE: dict[str, str] = {
    "CAPUTLB5610CS": "Crude Processing (Upstream Raw Materials)",
    "CAPUTLB562A3CS": "Primary & Semifinished (Intermediate Inputs)",
    "CAPUTLB5640CS": "Finished Processing (Downstream Goods)",
}

FRED_US_G17_SUBSECTORS: dict[str, str] = {
    "CAPUTLG324S": "Petroleum & Coal Products (Refineries)",
    "CAPUTLG333S": "Machinery",
    "CAPUTLG311A2S": "Food, Beverage & Tobacco",
    "CAPUTLG334S": "Computer & Electronic Products (Tech/Semis)",
    "CAPUTLG325S": "Chemicals",
    "CAPUTLG331S": "Primary Metals",
    "CAPUTLG3361T3S": "Motor Vehicles & Parts",
}

FRED_US_G17_DECOMP: dict[str, str] = {
    "INDPRO": "Industrial Production Index (Output)",
    "CAPB50001S": "Installed Industrial Capacity Index",
}

ALL_US_G17_SERIES: dict[str, str] = {
    **FRED_US_G17_BROAD,
    **FRED_US_G17_STAGE,
    **FRED_US_G17_SUBSECTORS,
    **FRED_US_G17_DECOMP,
}


def get_supported_caput_geos() -> list[str]:
    """Return all dashboard geo codes supported by FRED Capacity Utilisation."""
    return list(FRED_EU_CAPUT_MAP.keys())


def geo_display_name(code: str) -> str:
    return GEO_LABELS.get(code, code)


def fetch_fred_eu_capacity(
    geos: Sequence[str] | None = None,
    start_date: str = "1995-01-01",
) -> ProviderResult:
    """Fetch quarterly Manufacturing Capacity Utilisation (%) from FRED across Europe & US.

    Columns in ``result.data`` are renamed back to canonical dashboard ``geo`` codes
    (``EA``, ``DE``, ``FR``, ``IT``, ``ES``, ``EL``, ..., ``US``).
    """
    target_geos = (
        [g for g in geos if g in FRED_EU_CAPUT_MAP]
        if geos is not None
        else list(FRED_EU_CAPUT_MAP.keys())
    )
    if not target_geos:
        return ProviderResult(
            provider="FRED",
            dataset="Manufacturing Capacity Utilisation (BSCURT02*Q160S)",
            frequency="Quarterly (SA)",
            status="Error",
            error="No requested countries have FRED capacity utilisation series.",
        )

    series_ids = [FRED_EU_CAPUT_MAP[g] for g in target_geos]
    res = _fetch_fred_series_batch(
        series_ids=series_ids,
        provider_label="FRED (OECD / Fed)",
        dataset_label="Manufacturing Capacity Utilisation (Europe & US)",
        start_date=start_date,
    )
    res.frequency = "Quarterly (SA)"
    if res.status == "OK" and not res.data.empty:
        res.data = res.data.rename(columns=_FRED_TO_GEO)
        if not res.notes:
            res.notes = f"Loaded {len(res.data.columns)}/{len(target_geos)} countries (% of capacity, SA)."
    return res


def fetch_fred_us_g17_capacity(start_date: str = "1995-01-01") -> ProviderResult:
    """Fetch monthly Federal Reserve G.17 Capacity Utilisation, Stage-of-Process & Capacity indices."""
    res = _fetch_fred_series_batch(
        series_ids=list(ALL_US_G17_SERIES.keys()),
        provider_label="FRED (Federal Reserve G.17)",
        dataset_label="US Industrial Capacity Utilisation, Stages & Physical Capacity",
        start_date=start_date,
    )
    res.frequency = "Monthly (SA)"
    if res.status == "OK" and not res.notes:
        res.notes = "Total, Mfg, Mining, Utilities, Stage-of-Process (Crude/Primary/Finished), 7 subsectors, INDPRO & CAPB50001S."
    return res
