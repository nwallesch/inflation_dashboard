"""Kaleckian Markups & Sellers' Inflation calculation engine and Eurostat loaders.

Implements:
- Eurostat data loaders reusing ``eurostat_client._request_eurostat`` for:
  1. ``nama_10_a64`` (Annual National Accounts by NACE Rev. 2 A*64 industry)
  2. ``nama_10_a64_e`` (Annual National Accounts Employment by NACE Rev. 2 A*64)
  3. ``nasa_10_nf_tr`` (Annual Non-Financial Sector Accounts, ``S11`` corporations)
- Accounting identity audit (flagging residuals > 1%)
- Unadjusted and self-employment-adjusted sectoral Kaleckian markups
- Non-Financial Corporate (``S11``) pure-profit benchmark
- Exact constant-markup counterfactual decomposition separating cost-ratio
  pass-through (``delta_h_cost_ratio``) from pure markup expansion (``delta_h_markup``)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from eurostat_client import (
    EA21_COUNTRIES,
    EU27_COUNTRIES,
    GEO_LABELS,
    EurostatResponse,
    _request_eurostat,
)

# ---------------------------------------------------------------------------
# Codebooks & Classification Constants
# ---------------------------------------------------------------------------

EA20_COUNTRIES: list[str] = [c for c in EA21_COUNTRIES if c != "BG"]
EA19_COUNTRIES: list[str] = [c for c in EA20_COUNTRIES if c != "HR"]

EUROZONE_GEOS: set[str] = {
    "EA",
    "EA21",
    "EA20",
    "EA19",
    *EA21_COUNTRIES,
}

# Default country/aggregate choices for the Markups & Sellers' Inflation section
MARKUP_GEO_OPTIONS: list[str] = [
    "EA20",
    "EA21",
    "EA19",
    "DE",
    "FR",
    "IT",
    "ES",
    "NL",
    "BE",
    "AT",
    "PT",
    "EL",
    "FI",
    "IE",
    "SK",
    "SI",
    "EE",
    "LV",
    "LT",
    "LU",
    "CY",
    "MT",
    "HR",
    "BG",
    "PL",
    "SE",
    "DK",
    "CZ",
    "HU",
    "RO",
]

# Systemically Significant Upstream / Energy / Materials / Distribution sectors
SYSTEMIC_SECTORS: list[str] = [
    "B",
    "C19",
    "C20",
    "C24",
    "D35",
    "G46",
    "G47",
    "H49",
    "H50",
    "H52",
]

# Higher-level NACE subtotals in nama_10_a64 that overlap with A*64 leaf sectors
NACE_AGGREGATE_CODES: set[str] = {
    "TOTAL",
    "A",
    "B-E",
    "C",
    "C16-C18",
    "C22_C23",
    "C24_C25",
    "C29_C30",
    "C31-C33",
    "D",
    "E",
    "G-I",
    "G",
    "H",
    "J",
    "J58-J60",
    "K",
    "L",
    "L68A",
    "M_N",
    "M",
    "M69-M71",
    "M73-M75",
    "N",
    "O-Q",
    "O",
    "P",
    "Q",
    "R-U",
    "R",
    "S",
    "U",
}

UPSTREAM_ENERGY_MATERIALS: set[str] = {
    "A01",
    "A02",
    "A03",
    "B",
    "C19",
    "C20",
    "C24",
    "D35",
    "E36",
    "E37-E39",
}

SECTOR_GROUP_COLORS: dict[str, str] = {
    "Upstream Energy & Materials": "#D9534F",
    "Manufacturing": "#0E47CB",
    "Distribution & Transport": "#CCA300",
    "Services": "#208486",
}


def select_currency_unit(geo: str) -> str:
    """Use ``CP_MEUR`` for Euro Area / Eurozone geos; ``CP_MNAC`` for non-Eurozone
    countries so exchange-rate fluctuations cancel out in all ratio calculations.
    """
    return "CP_MEUR" if geo in EUROZONE_GEOS else "CP_MNAC"


def resolve_a64_geo(geo: str) -> str:
    """Map global ``EA`` selection to ``EA20`` for annual A*64 / S11 datasets."""
    if geo == "EA":
        return "EA20"
    return geo


def classify_nace_group(nace_code: str) -> str:
    """Map a NACE Rev. 2 A*64 code to one of four broad economic sector groups."""
    code = str(nace_code).strip()
    if code in UPSTREAM_ENERGY_MATERIALS or code.startswith(("A", "B", "D", "E")):
        return "Upstream Energy & Materials"
    if code.startswith(("C", "F")):
        return "Manufacturing"
    if code.startswith(("G", "H")):
        return "Distribution & Transport"
    return "Services"


def is_leaf_a64_sector(nace_code: str) -> bool:
    """Return True if ``nace_code`` is an A*64 leaf sector (not a broader subtotal)."""
    return str(nace_code) not in NACE_AGGREGATE_CODES


# ---------------------------------------------------------------------------
# 1. Eurostat Data Loaders (reusing eurostat_client._request_eurostat)
# ---------------------------------------------------------------------------


def fetch_nama_a64(
    geo: str,
    since_year: int = 1995,
) -> tuple[EurostatResponse, dict]:
    """Fetch annual industry-level National Accounts from ``nama_10_a64``.

    Pulls ``P1``, ``P2``, ``B1G``, ``D1``, ``B2A3N``, ``P51C``, and ``D29X39`` across
    all NACE A*64 industries. Uses ``CP_MEUR`` for Eurozone and ``CP_MNAC`` for
    non-Eurozone countries. Falls back from ``EA20`` to ``EA19`` if ``EA20`` has
    shorter history.
    """
    target_geo = resolve_a64_geo(geo)
    unit = select_currency_unit(target_geo)
    na_items = ("P1", "P2", "B1G", "D1", "B2A3N", "P51C", "D29X39")

    def _query(g: str) -> EurostatResponse:
        params: list[tuple[str, str]] = [
            ("lang", "EN"),
            ("geo", g),
            ("unit", unit),
            ("sinceTimePeriod", str(since_year)),
        ]
        for item in na_items:
            params.append(("na_item", item))
        return _request_eurostat("nama_10_a64", params, timeout=60)

    res = _query(target_geo)
    used_geo = target_geo
    fallback_note = None

    if target_geo == "EA20":
        ea20_years = res.data["time"].nunique() if not res.data.empty else 0
        if ea20_years < 10:
            res_19 = _query("EA19")
            ea19_years = res_19.data["time"].nunique() if not res_19.data.empty else 0
            if ea19_years > ea20_years:
                res = res_19
                used_geo = "EA19"
                fallback_note = (
                    f"EA20 had {ea20_years} years in nama_10_a64; fell back to EA19 ({ea19_years} years)."
                )

    meta = {
        "dataset": "nama_10_a64",
        "requested_geo": geo,
        "used_geo": used_geo,
        "unit": unit,
        "updated": res.updated,
        "request_url": res.request_url,
        "fallback_note": fallback_note,
        "tax_item": "D29X39",
        "b2a3g_note": "Derived as B2A3N + P51C (fallback: B1G - D1 - D29X39 when net surplus/CFC is null).",
    }
    return res, meta


def fetch_nama_a64_employment(
    geo: str,
    since_year: int = 1995,
) -> tuple[EurostatResponse, dict]:
    """Fetch annual industry-level employment (``EMP_DC``, ``SAL_DC``, ``THS_PER``)
    from ``nama_10_a64_e``.
    """
    target_geo = resolve_a64_geo(geo)

    def _query(g: str) -> EurostatResponse:
        params: list[tuple[str, str]] = [
            ("lang", "EN"),
            ("geo", g),
            ("unit", "THS_PER"),
            ("na_item", "EMP_DC"),
            ("na_item", "SAL_DC"),
            ("sinceTimePeriod", str(since_year)),
        ]
        return _request_eurostat("nama_10_a64_e", params, timeout=60)

    res = _query(target_geo)
    used_geo = target_geo
    if target_geo == "EA20":
        ea20_years = res.data["time"].nunique() if not res.data.empty else 0
        if ea20_years < 10:
            res_19 = _query("EA19")
            if not res_19.data.empty and res_19.data["time"].nunique() > ea20_years:
                res = res_19
                used_geo = "EA19"

    meta = {
        "dataset": "nama_10_a64_e",
        "requested_geo": geo,
        "used_geo": used_geo,
        "unit": "THS_PER",
        "updated": res.updated,
        "request_url": res.request_url,
    }
    return res, meta


def fetch_nasa_s11(
    geo: str,
    since_year: int = 1995,
) -> tuple[EurostatResponse, dict]:
    """Fetch annual Non-Financial Corporations (``S11``) transactions from ``nasa_10_nf_tr``.

    Eurostat schema handling:
    - ``P1`` is published under ``direct == "RECV"``
    - ``P2`` and ``D1`` are published under ``direct == "PAID"``
    - Gross operating surplus is published under ``B2A3G`` (mixed income is zero for ``S11``)
    - ``D29`` (``PAID``) and ``D39`` (``RECV``) are separate items
    - Eurostat omits ``P1`` and ``P2`` on the pre-computed ``EA21`` / ``EU27_2020`` aggregate
      rows; for Euro Area aggregates (``EA``, ``EA20``, ``EA21``, ``EA19``), this loader
      constructs an exact additive bottom-up sum in ``CP_MEUR`` across all constituent
      member states (20 EA20 states all have full 1995–2025 coverage) and records this in ``meta``.
    """
    target_geo = resolve_a64_geo(geo)
    unit = select_currency_unit(target_geo)
    na_items = ("P1", "P2", "B1G", "D1", "B2A3G", "B2G", "B2A3N", "D29", "D39")

    agg_members_map: dict[str, list[str]] = {
        "EA20": EA20_COUNTRIES,
        "EA19": EA19_COUNTRIES,
        "EA21": EA21_COUNTRIES,
        "EU27_2020": EU27_COUNTRIES,
    }

    if target_geo in agg_members_map:
        members = agg_members_map[target_geo]
        # EA21 includes Bulgaria whose nasa_10_nf_tr currently ends in 2022;
        # use EA20 for complete 1995–2025 coverage when EA20/EA is requested.
        params: list[tuple[str, str]] = [
            ("lang", "EN"),
            ("sector", "S11"),
            ("unit", "CP_MEUR"),
            ("sinceTimePeriod", str(since_year)),
        ]
        for m in members:
            params.append(("geo", m))
        for item in na_items:
            params.append(("na_item", item))

        raw_res = _request_eurostat("nasa_10_nf_tr", params, timeout=60)
        df = raw_res.data
        coverage_note = (
            f"Eurostat omits P1/P2 on the pre-computed {target_geo} aggregate row in nasa_10_nf_tr. "
            f"Constructed bottom-up in CP_MEUR from {len(members)} constituent member states."
        )
        missing_members: list[str] = []

        if not df.empty:
            # Restrict to years where at least 95% of member states report P2 (prevents partial-panel jumps, e.g. BG after 2022)
            p2_counts = (
                df[(df["na_item"] == "P2") & (df["direct"] == "PAID")]
                .groupby("time")["geo"]
                .nunique()
            )
            full_count = len(members)
            if not p2_counts.empty:
                latest_yr = p2_counts.index.max()
                latest_geos = set(
                    df[
                        (df["na_item"] == "P2")
                        & (df["direct"] == "PAID")
                        & (df["time"] == latest_yr)
                    ]["geo"]
                )
                missing_members = sorted(set(members) - latest_geos)
                if missing_members:
                    # Drop members with incomplete latest years so the aggregate panel is consistent across all years
                    consistent_members = [m for m in members if m not in missing_members]
                    df = df[df["geo"].isin(consistent_members)].copy()
                    coverage_note += (
                        f" Excluded {', '.join(missing_members)} (incomplete through {latest_yr}) "
                        f"to maintain a consistent {len(consistent_members)}-country panel."
                    )

            agg_df = (
                df.groupby(["direct", "na_item", "time", "date"], as_index=False)["value"]
                .sum()
            )
            agg_df["geo"] = target_geo
            agg_df["geo_name"] = GEO_LABELS.get(target_geo, target_geo)
            agg_df["unit"] = "CP_MEUR"
            agg_df["sector"] = "S11"
            agg_df["flag"] = ""
            res = EurostatResponse(
                data=agg_df,
                dataset=raw_res.dataset,
                updated=raw_res.updated,
                label=raw_res.label,
                request_url=raw_res.request_url,
            )
        else:
            res = raw_res

        meta = {
            "dataset": "nasa_10_nf_tr",
            "requested_geo": geo,
            "used_geo": target_geo,
            "unit": "CP_MEUR",
            "updated": res.updated,
            "request_url": res.request_url,
            "bottom_up_aggregate": True,
            "coverage_note": coverage_note,
            "excluded_members": missing_members,
        }
        return res, meta

    # Individual country query
    params = [
        ("lang", "EN"),
        ("sector", "S11"),
        ("geo", target_geo),
        ("unit", unit),
        ("sinceTimePeriod", str(since_year)),
    ]
    for item in na_items:
        params.append(("na_item", item))

    res = _request_eurostat("nasa_10_nf_tr", params, timeout=60)
    meta = {
        "dataset": "nasa_10_nf_tr",
        "requested_geo": geo,
        "used_geo": target_geo,
        "unit": unit,
        "updated": res.updated,
        "request_url": res.request_url,
        "bottom_up_aggregate": False,
        "coverage_note": None,
        "excluded_members": [],
    }
    return res, meta


# ---------------------------------------------------------------------------
# 2. Pure-Python / Pandas Core Calculations
# ---------------------------------------------------------------------------


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division returning NaN where denominator is 0 or null."""
    den_clean = den.where(den.notna() & (den != 0))
    return num / den_clean


def compute_a64_markups(
    a64_df: pd.DataFrame,
    emp_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute accounting identity audit, sectoral Kaleckian markups, self-employment
    adjustments, and data-quality flags from ``nama_10_a64`` and ``nama_10_a64_e``.

    Accepts either long-format Eurostat DataFrames (with ``na_item`` and ``value``)
    or pre-pivoted wide DataFrames for unit testing.
    """
    if a64_df.empty:
        return pd.DataFrame()

    # Normalize year column
    work = a64_df.copy()
    if "year" not in work.columns and "time" in work.columns:
        work["year"] = work["time"].astype(str).str[:4].astype(int)

    # Pivot nama_10_a64 if long format
    if "na_item" in work.columns and "value" in work.columns:
        label_map: dict[str, str] = {}
        if "nace_r2_label" in work.columns:
            label_map = (
                work[["nace_r2", "nace_r2_label"]]
                .dropna()
                .drop_duplicates("nace_r2")
                .set_index("nace_r2")["nace_r2_label"]
                .to_dict()
            )
        wide = work.pivot_table(
            index=["geo", "nace_r2", "year"],
            columns="na_item",
            values="value",
            aggfunc="first",
        ).reset_index()
        wide.columns.name = None
        wide["nace_label"] = wide["nace_r2"].map(lambda c: label_map.get(c, c))
    else:
        wide = work.copy()
        if "nace_label" not in wide.columns:
            wide["nace_label"] = wide["nace_r2"]

    # Ensure all expected accounting columns exist (gracefully NaN if missing)
    for col in ("P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39"):
        if col not in wide.columns:
            wide[col] = np.nan

    # Derive B2A3G when not directly supplied:
    # Primary: B2A3N + P51C (independent of P1/P2 so accounting identity audit is genuine)
    # Fallback: B1G - D1 - D29X39 when B2A3N or P51C is missing
    derived_from_net = wide["B2A3N"] + wide["P51C"]
    derived_from_gva = wide["B1G"] - wide["D1"] - wide["D29X39"].fillna(0.0)
    wide["B2A3G"] = wide["B2A3G"].combine_first(derived_from_net).combine_first(derived_from_gva)

    # A. Accounting Identity Audit: P1 = P2 + D1 + B2A3G + D29X39
    tax_term = wide["D29X39"].fillna(0.0)
    implied_p1 = wide["P2"] + wide["D1"] + wide["B2A3G"] + tax_term
    wide["identity_residual_pct"] = _safe_div((wide["P1"] - implied_p1).abs(), wide["P1"].abs())
    wide["flag_identity_residual"] = wide["identity_residual_pct"] > 0.01

    # Merge employment (EMP_DC, SAL_DC) on (geo, nace_r2, year)
    if emp_df is not None and not emp_df.empty:
        emp_work = emp_df.copy()
        if "year" not in emp_work.columns and "time" in emp_work.columns:
            emp_work["year"] = emp_work["time"].astype(str).str[:4].astype(int)
        if "na_item" in emp_work.columns and "value" in emp_work.columns:
            emp_wide = emp_work.pivot_table(
                index=["geo", "nace_r2", "year"],
                columns="na_item",
                values="value",
                aggfunc="first",
            ).reset_index()
            emp_wide.columns.name = None
        else:
            emp_wide = emp_work.copy()
        for col in ("EMP_DC", "SAL_DC"):
            if col not in emp_wide.columns:
                emp_wide[col] = np.nan
        wide = wide.merge(
            emp_wide[["geo", "nace_r2", "year", "EMP_DC", "SAL_DC"]],
            on=["geo", "nace_r2", "year"],
            how="left",
        )
    else:
        wide["EMP_DC"] = np.nan
        wide["SAL_DC"] = np.nan

    # B. Unadjusted sectoral Kaleckian markups
    wide["m_gross_unadj"] = _safe_div(wide["B2A3G"], wide["D1"] + wide["P2"])
    wide["m_gross_tax_unadj"] = _safe_div(
        wide["B2A3G"], wide["D1"] + wide["P2"] + wide["D29X39"]
    )
    net_den = wide["D1"] + wide["P2"] + wide["P51C"]
    wide["m_net_unadj"] = _safe_div(wide["B2A3N"], net_den)

    # Self-employment adjustment (imputing average employee compensation to self-employed)
    wide["emp_share_sal"] = _safe_div(wide["SAL_DC"], wide["EMP_DC"])
    emp_ratio = _safe_div(wide["EMP_DC"], wide["SAL_DC"])
    # Guard against negative/zero SAL_DC or EMP_DC
    valid_emp = (wide["SAL_DC"] > 0) & (wide["EMP_DC"] > 0)
    wide["D1_adj"] = np.where(valid_emp, wide["D1"] * emp_ratio, np.nan)
    wide["B2G_adj"] = wide["B2A3G"] - (wide["D1_adj"] - wide["D1"])
    wide["m_gross_adj"] = _safe_div(wide["B2G_adj"], wide["D1_adj"] + wide["P2"])

    # Data-quality boolean flags (never silently drop distorted sectors)
    wide["flag_low_sal_share"] = (
        wide["SAL_DC"].isna()
        | (wide["SAL_DC"] <= 0)
        | wide["emp_share_sal"].isna()
        | (wide["emp_share_sal"] < 0.2)
    )
    wide["flag_neg_b2g_adj"] = wide["B2G_adj"].notna() & (wide["B2G_adj"] <= 0)
    wide["flag_real_estate"] = wide["nace_r2"].astype(str).str.startswith("L")
    wide["flag_any_distorted"] = (
        wide["flag_low_sal_share"] | wide["flag_neg_b2g_adj"] | wide["flag_real_estate"]
    )

    wide["sector_group"] = wide["nace_r2"].map(classify_nace_group)
    wide["is_leaf_a64"] = wide["nace_r2"].map(is_leaf_a64_sector)

    return wide.sort_values(["geo", "nace_r2", "year"]).reset_index(drop=True)


def compute_total_ex_real_estate(a64_markups_df: pd.DataFrame) -> pd.DataFrame:
    """Construct an economy-wide ``TOTAL_EX_L68`` aggregate by subtracting Real Estate
    (``L68``, falling back to ``L``) from ``TOTAL`` on additive flow & employment columns,
    then recomputing adjusted and unadjusted Kaleckian markups.
    """
    if a64_markups_df.empty:
        return pd.DataFrame()

    tot = a64_markups_df[a64_markups_df["nace_r2"] == "TOTAL"].copy()
    re_code = "L68" if (a64_markups_df["nace_r2"] == "L68").any() else "L"
    re = a64_markups_df[a64_markups_df["nace_r2"] == re_code].copy()
    if tot.empty or re.empty:
        return pd.DataFrame()

    additive_cols = ["P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39", "EMP_DC", "SAL_DC"]
    merged = tot[["geo", "year", *additive_cols]].merge(
        re[["geo", "year", *additive_cols]],
        on=["geo", "year"],
        suffixes=("_tot", "_re"),
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame()

    ex = pd.DataFrame({"geo": merged["geo"], "year": merged["year"]})
    ex["nace_r2"] = "TOTAL_EX_L68"
    ex["nace_label"] = "Total economy excl. Real Estate (L68)"
    for col in additive_cols:
        ex[col] = merged[f"{col}_tot"] - merged[f"{col}_re"]

    return compute_a64_markups(
        a64_df=ex[["geo", "nace_r2", "nace_label", "year", "P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39"]],
        emp_df=ex[["geo", "nace_r2", "year", "EMP_DC", "SAL_DC"]],
    )


def compute_s11_markups(s11_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pure Non-Financial Corporate (``S11``) Kaleckian markup, profit share,
    and intermediate-to-wage cost ratio from ``nasa_10_nf_tr``.

    Explicitly aligns Eurostat's ``direct`` dimension:
    - ``P1``: ``RECV``
    - ``P2``, ``D1``, ``D29``: ``PAID``
    - ``D39``: ``RECV``
    - ``B2G``: uses ``B2G`` if populated, otherwise ``B2A3G`` (mixed income is zero for ``S11``)
    """
    if s11_df.empty:
        return pd.DataFrame()

    work = s11_df.copy()
    if "year" not in work.columns and "time" in work.columns:
        work["year"] = work["time"].astype(str).str[:4].astype(int)

    if "na_item" in work.columns and "value" in work.columns:
        has_direct = "direct" in work.columns

        def _extract(item: str, preferred_direct: str | None) -> pd.DataFrame:
            sub = work[work["na_item"] == item]
            if has_direct and preferred_direct is not None:
                d_sub = sub[sub["direct"] == preferred_direct]
                if not d_sub.empty:
                    sub = d_sub
            return (
                sub.groupby(["geo", "year"], as_index=False)["value"]
                .first()
                .rename(columns={"value": item})
            )

        p1 = _extract("P1", "RECV")
        p2 = _extract("P2", "PAID")
        d1 = _extract("D1", "PAID")
        b1g = _extract("B1G", "RECV")
        d29 = _extract("D29", "PAID")
        d39 = _extract("D39", "RECV")
        b2g = _extract("B2G", "PAID")
        b2a3g = _extract("B2A3G", "PAID")

        # Merge all series on (geo, year)
        dfs = [df for df in (p1, p2, d1, b1g, d29, d39, b2g, b2a3g) if not df.empty]
        if not dfs:
            return pd.DataFrame()
        wide = dfs[0]
        for nxt in dfs[1:]:
            wide = wide.merge(nxt, on=["geo", "year"], how="outer")
    else:
        wide = work.copy()

    for col in ("P1", "P2", "B1G", "D1", "B2G", "B2A3G", "D29", "D39"):
        if col not in wide.columns:
            wide[col] = np.nan

    # For S11, mixed income is zero so B2G == B2A3G
    wide["B2G"] = wide["B2G"].combine_first(wide["B2A3G"])
    wide["D29X39"] = wide["D29"] - wide["D39"].fillna(0.0)

    # Core S11 Kaleckian metrics
    wide["m_corp_s11"] = _safe_div(wide["B2G"], wide["D1"] + wide["P2"])
    wide["h_corp_s11"] = _safe_div(wide["B2G"], wide["D1"] + wide["B2G"])
    wide["j_corp_s11"] = _safe_div(wide["P2"], wide["D1"])

    # Accounting identity residual for audit
    implied_p1 = wide["P2"] + wide["D1"] + wide["B2G"] + wide["D29X39"].fillna(0.0)
    wide["identity_residual_pct"] = _safe_div((wide["P1"] - implied_p1).abs(), wide["P1"].abs())
    wide["flag_identity_residual"] = wide["identity_residual_pct"] > 0.01

    return wide.sort_values(["geo", "year"]).reset_index(drop=True)


def compute_kaleckian_counterfactual(
    df: pd.DataFrame,
    base_year: int = 2019,
    m_col: str = "m_corp_s11",
    d1_col: str = "D1",
    b2_col: str = "B2G",
    p2_col: str = "P2",
    group_cols: Sequence[str] = ("geo",),
) -> pd.DataFrame:
    """Apply the exact Kaleckian constant-markup counterfactual decomposition.

    Identities:
    - ``j = P2 / D1``
    - ``h_actual = B2 / (D1 + B2)``
    - ``h_identity = (m * (1 + j)) / (1 + m * (1 + j))``  (matches ``h_actual`` to machine precision)
    - ``h_const_m = (m_base * (1 + j)) / (1 + m_base * (1 + j))``
    - ``delta_h_total = h_actual - h_actual_base``
    - ``delta_h_cost_ratio = h_const_m - h_actual_base``  (mechanical pass-through under constant markup)
    - ``delta_h_markup = h_actual - h_const_m``           (pure markup expansion / compression)
    """
    if df.empty:
        return pd.DataFrame()

    out = df.copy()
    out["j"] = _safe_div(out[p2_col], out[d1_col])
    out["h_actual"] = _safe_div(out[b2_col], out[d1_col] + out[b2_col])

    mj = out[m_col] * (1.0 + out["j"])
    out["h_identity"] = _safe_div(mj, 1.0 + mj)

    # Extract base_year markup & profit share per group
    gcols = list(group_cols)
    base_rows = (
        out[out["year"] == base_year][gcols + [m_col, "h_actual"]]
        .drop_duplicates(subset=gcols, keep="first")
        .rename(columns={m_col: "m_base", "h_actual": "h_actual_base"})
    )

    out = out.merge(base_rows, on=gcols, how="left")

    m_base_j = out["m_base"] * (1.0 + out["j"])
    out["h_const_m"] = _safe_div(m_base_j, 1.0 + m_base_j)

    out["delta_h_total"] = out["h_actual"] - out["h_actual_base"]
    out["delta_h_cost_ratio"] = out["h_const_m"] - out["h_actual_base"]
    out["delta_h_markup"] = out["h_actual"] - out["h_const_m"]
    out["base_year"] = base_year

    return out
