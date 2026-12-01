"""Kaleckian Markups & Sellers' Inflation calculation engine and Eurostat loaders.

Implements:
- Eurostat data loaders reusing ``eurostat_client._request_eurostat`` for:
  1. ``nama_10_a64`` (Annual National Accounts by NACE Rev. 2 A*64 industry)
  2. ``nama_10_a64_e`` (Annual National Accounts Employment by NACE Rev. 2 A*64)
  3. ``nasa_10_nf_tr`` (Annual Non-Financial Sector Accounts, ``S11`` corporations)
- Accounting identity audit (flagging residuals > 1%)
- Unadjusted and self-employment-adjusted sectoral Kaleckian markups
- Non-overlapping ``TOTAL ex-L68`` and **Market Economy** (``ex-L68, O–Q, T`` and
  optional ``ex-K``) aggregates
- Non-Financial Corporate (``S11``) pure-profit benchmark
- Exact constant-markup counterfactual decomposition (supporting both single-year
  baselines and pooled-flow ``2015–2019 Average`` baselines)
- Exact linear-interpolation crossover helper for two-color Chart 2 shading
- Sectoral markup shifts with Raw Δm (pp) and Size-Weighted Contribution (pp)
- Latest-year A*64 leaf-sector coverage & provisionality audit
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

BASELINE_AVG_2015_2019 = "2015–2019 Average"
BASELINE_AVG_YEARS: tuple[int, ...] = (2015, 2016, 2017, 2018, 2019)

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

NON_MARKET_PREFIXES: tuple[str, ...] = ("O", "P", "Q", "T", "U")
FINANCE_PREFIXES: tuple[str, ...] = ("K",)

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


def is_non_market_sector(nace_code: str) -> bool:
    """Return True for public/education/health/household-employer/extraterritorial sectors."""
    return str(nace_code).startswith(NON_MARKET_PREFIXES)


def is_finance_sector(nace_code: str) -> bool:
    """Return True for Financial and Insurance activities (NACE K / K64–K66)."""
    return str(nace_code).startswith(FINANCE_PREFIXES)


# ---------------------------------------------------------------------------
# 1. Eurostat Data Loaders (reusing eurostat_client._request_eurostat)
# ---------------------------------------------------------------------------


def fetch_nama_a64(
    geo: str,
    since_year: int = 1995,
) -> tuple[EurostatResponse, dict]:
    """Fetch annual industry-level National Accounts from ``nama_10_a64``."""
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
    """Fetch annual Non-Financial Corporations (``S11``) transactions from ``nasa_10_nf_tr``."""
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
            p2_counts = (
                df[(df["na_item"] == "P2") & (df["direct"] == "PAID")]
                .groupby("time")["geo"]
                .nunique()
            )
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
    """
    if a64_df.empty:
        return pd.DataFrame()

    work = a64_df.copy()
    if "year" not in work.columns and "time" in work.columns:
        work["year"] = work["time"].astype(str).str[:4].astype(int)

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

    for col in ("P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39"):
        if col not in wide.columns:
            wide[col] = np.nan

    derived_from_net = wide["B2A3N"] + wide["P51C"]
    derived_from_gva = wide["B1G"] - wide["D1"] - wide["D29X39"].fillna(0.0)
    wide["B2A3G"] = wide["B2A3G"].combine_first(derived_from_net).combine_first(derived_from_gva)

    tax_term = wide["D29X39"].fillna(0.0)
    implied_p1 = wide["P2"] + wide["D1"] + wide["B2A3G"] + tax_term
    wide["identity_residual_pct"] = _safe_div((wide["P1"] - implied_p1).abs(), wide["P1"].abs())
    wide["flag_identity_residual"] = wide["identity_residual_pct"] > 0.01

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

    wide["m_gross_unadj"] = _safe_div(wide["B2A3G"], wide["D1"] + wide["P2"])
    wide["m_gross_tax_unadj"] = _safe_div(
        wide["B2A3G"], wide["D1"] + wide["P2"] + wide["D29X39"]
    )
    wide["m_net_unadj"] = _safe_div(wide["B2A3N"], wide["D1"] + wide["P2"] + wide["P51C"])

    wide["emp_share_sal"] = _safe_div(wide["SAL_DC"], wide["EMP_DC"])
    emp_ratio = _safe_div(wide["EMP_DC"], wide["SAL_DC"])
    valid_emp = (wide["SAL_DC"] > 0) & (wide["EMP_DC"] > 0)
    wide["D1_adj"] = np.where(valid_emp, wide["D1"] * emp_ratio, np.nan)
    wide["B2G_adj"] = wide["B2A3G"] - (wide["D1_adj"] - wide["D1"])
    wide["m_gross_adj"] = _safe_div(wide["B2G_adj"], wide["D1_adj"] + wide["P2"])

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
    wide["is_non_market"] = wide["nace_r2"].map(is_non_market_sector)
    wide["is_finance"] = wide["nace_r2"].map(is_finance_sector)

    return wide.sort_values(["geo", "nace_r2", "year"]).reset_index(drop=True)


def _extract_non_overlapping_block(
    year_df: pd.DataFrame,
    preferred_code: str,
    fallback_codes: Sequence[str],
    additive_cols: Sequence[str],
) -> tuple[pd.Series | None, list[str]]:
    """Extract flows for a single NACE block without double-counting parent & child codes.

    Uses ``preferred_code`` (e.g. ``"O-Q"`` or ``"L68"``) if present with non-null
    ``P1``, ``P2``, ``D1``, ``B2A3G``; otherwise sums ``fallback_codes`` (e.g.
    ``("O84", "P85", "Q86", "Q87_Q88")``) if all are present.
    """
    core_req = ["P1", "P2", "D1", "B2A3G"]
    pref = year_df[year_df["nace_r2"] == preferred_code]
    if not pref.empty and pref[core_req].notna().all(axis=1).iloc[0]:
        return pref[list(additive_cols)].iloc[0], [preferred_code]

    if fallback_codes:
        fb = year_df[year_df["nace_r2"].isin(fallback_codes)]
        if len(fb) == len(fallback_codes) and fb[core_req].notna().all().all():
            return fb[list(additive_cols)].sum(min_count=1), list(fallback_codes)

    return None, []


def compute_total_ex_real_estate(a64_markups_df: pd.DataFrame) -> pd.DataFrame:
    """Construct ``TOTAL_EX_L68`` by subtracting Real Estate (``L68``, falling back
    per-year to ``L`` when ``L68`` is absent, e.g. provisional 2025 EA20) from ``TOTAL``.
    """
    if a64_markups_df.empty:
        return pd.DataFrame()

    additive_cols = [
        "P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39", "EMP_DC", "SAL_DC"
    ]
    rows: list[dict] = []
    for (geo, yr), grp in a64_markups_df.groupby(["geo", "year"]):
        tot_rows = grp[grp["nace_r2"] == "TOTAL"]
        if tot_rows.empty:
            continue
        re_ser, _ = _extract_non_overlapping_block(grp, "L68", ("L",), additive_cols)
        if re_ser is None:
            continue
        tot_ser = tot_rows[additive_cols].iloc[0]
        rec: dict = {
            "geo": geo,
            "year": int(yr),
            "nace_r2": "TOTAL_EX_L68",
            "nace_label": "Total economy excl. Real Estate (L68)",
        }
        for col in additive_cols:
            t_v, r_v = tot_ser[col], re_ser[col]
            rec[col] = (t_v - r_v) if (pd.notna(t_v) and pd.notna(r_v)) else np.nan
        rows.append(rec)

    if not rows:
        return pd.DataFrame()
    ex = pd.DataFrame(rows)
    return compute_a64_markups(
        a64_df=ex[["geo", "nace_r2", "nace_label", "year", "P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39"]],
        emp_df=ex[["geo", "nace_r2", "year", "EMP_DC", "SAL_DC"]],
    )


def compute_market_economy_aggregate(
    a64_markups_df: pd.DataFrame,
    exclude_finance: bool = False,
) -> pd.DataFrame:
    """Construct a Market Economy aggregate from ``nama_10_a64`` + ``nama_10_a64_e``
    by subtracting strictly non-overlapping non-market blocks from ``TOTAL``:

    - Real Estate: ``L68`` (fallback ``L``)
    - Public Admin, Education & Health: ``O-Q`` (fallback ``O84 + P85 + Q86 + Q87_Q88``)
    - Households as Employers: ``T`` (optional if missing/zero)
    - Financial & Insurance (when ``exclude_finance=True``): ``K`` (fallback ``K64 + K65 + K66``)

    Because each excluded block is disjoint (``L``, ``O–Q``, ``T``, ``K``), parent and
    child NACE codes are never double-counted.
    """
    if a64_markups_df.empty:
        return pd.DataFrame()

    additive_cols = [
        "P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39", "EMP_DC", "SAL_DC"
    ]
    rows: list[dict] = []
    for (geo, yr), grp in a64_markups_df.groupby(["geo", "year"]):
        tot_rows = grp[grp["nace_r2"] == "TOTAL"]
        if tot_rows.empty:
            continue
        tot_ser = tot_rows[additive_cols].iloc[0]

        re_ser, _ = _extract_non_overlapping_block(grp, "L68", ("L",), additive_cols)
        oq_ser, _ = _extract_non_overlapping_block(
            grp, "O-Q", ("O84", "P85", "Q86", "Q87_Q88"), additive_cols
        )
        if re_ser is None or oq_ser is None:
            continue

        blocks = [re_ser, oq_ser]

        # T (households as employers) is tiny and occasionally absent; subtract when present
        t_ser, _ = _extract_non_overlapping_block(grp, "T", (), additive_cols)
        if t_ser is not None:
            blocks.append(t_ser)

        if exclude_finance:
            k_ser, _ = _extract_non_overlapping_block(
                grp, "K", ("K64", "K65", "K66"), additive_cols
            )
            if k_ser is None:
                continue
            blocks.append(k_ser)

        rec: dict = {
            "geo": geo,
            "year": int(yr),
            "nace_r2": "MARKET_EX_FIN" if exclude_finance else "MARKET",
            "nace_label": (
                "Non-Financial Market Economy (ex-L68, O–Q, T, K)"
                if exclude_finance
                else "Market Economy (ex-L68, O–Q, T)"
            ),
        }
        for col in additive_cols:
            t_v = tot_ser[col]
            if pd.isna(t_v):
                rec[col] = np.nan
                continue
            sub_vals = [b[col] for b in blocks if pd.notna(b[col])]
            # Require all required blocks to have non-null values for core flows
            if col in ("P1", "P2", "D1", "B2A3G", "EMP_DC", "SAL_DC") and len(sub_vals) < len(blocks):
                rec[col] = np.nan
            else:
                rec[col] = t_v - sum(sub_vals)
        rows.append(rec)

    if not rows:
        return pd.DataFrame()
    mk = pd.DataFrame(rows)
    return compute_a64_markups(
        a64_df=mk[["geo", "nace_r2", "nace_label", "year", "P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39"]],
        emp_df=mk[["geo", "nace_r2", "year", "EMP_DC", "SAL_DC"]],
    )


def compute_s11_markups(s11_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pure Non-Financial Corporate (``S11``) Kaleckian markup, profit share,
    and intermediate-to-wage cost ratio from ``nasa_10_nf_tr``.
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

    wide["B2G"] = wide["B2G"].combine_first(wide["B2A3G"])
    wide["D29X39"] = wide["D29"] - wide["D39"].fillna(0.0)

    wide["m_corp_s11"] = _safe_div(wide["B2G"], wide["D1"] + wide["P2"])
    wide["h_corp_s11"] = _safe_div(wide["B2G"], wide["D1"] + wide["B2G"])
    wide["j_corp_s11"] = _safe_div(wide["P2"], wide["D1"])

    implied_p1 = wide["P2"] + wide["D1"] + wide["B2G"] + wide["D29X39"].fillna(0.0)
    wide["identity_residual_pct"] = _safe_div((wide["P1"] - implied_p1).abs(), wide["P1"].abs())
    wide["flag_identity_residual"] = wide["identity_residual_pct"] > 0.01

    return wide.sort_values(["geo", "year"]).reset_index(drop=True)


def compute_kaleckian_counterfactual(
    df: pd.DataFrame,
    base_year: int | str = 2019,
    m_col: str = "m_corp_s11",
    d1_col: str = "D1",
    b2_col: str = "B2G",
    p2_col: str = "P2",
    group_cols: Sequence[str] = ("geo",),
) -> pd.DataFrame:
    """Apply the exact Kaleckian constant-markup counterfactual decomposition.

    Supports both:
    - Single-year baseline (e.g., ``base_year=2019``)
    - Pooled-flow multi-year baseline (``base_year="2015–2019 Average"``), which sums
      nominal ``B2``, ``D1``, and ``P2`` across ``2015–2019`` first so that
      ``h_base == (m_base * (1 + j_base)) / (1 + m_base * (1 + j_base))`` and
      ``delta_h_total == delta_h_cost_ratio + delta_h_markup`` hold to machine precision.
    """
    if df.empty:
        return pd.DataFrame()

    out = df.copy()
    out["j"] = _safe_div(out[p2_col], out[d1_col])
    out["h_actual"] = _safe_div(out[b2_col], out[d1_col] + out[b2_col])

    mj = out[m_col] * (1.0 + out["j"])
    out["h_identity"] = _safe_div(mj, 1.0 + mj)

    gcols = list(group_cols)

    if str(base_year) == BASELINE_AVG_2015_2019:
        pool = out[out["year"].isin(BASELINE_AVG_YEARS)].dropna(
            subset=[d1_col, b2_col, p2_col]
        )
        if not pool.empty:
            summed = pool.groupby(gcols, as_index=False)[[d1_col, b2_col, p2_col]].sum()
            summed["m_base"] = _safe_div(
                summed[b2_col], summed[d1_col] + summed[p2_col]
            )
            summed["j_base"] = _safe_div(summed[p2_col], summed[d1_col])
            summed["h_actual_base"] = _safe_div(
                summed[b2_col], summed[d1_col] + summed[b2_col]
            )
            mj_base = summed["m_base"] * (1.0 + summed["j_base"])
            summed["h_base_identity"] = _safe_div(mj_base, 1.0 + mj_base)
            base_rows = summed[
                gcols + ["m_base", "j_base", "h_actual_base", "h_base_identity"]
            ]
        else:
            base_rows = pd.DataFrame(
                columns=gcols + ["m_base", "j_base", "h_actual_base", "h_base_identity"]
            )
    else:
        yr_int = int(base_year)
        base_rows = (
            out[out["year"] == yr_int][gcols + [m_col, "j", "h_actual", "h_identity"]]
            .drop_duplicates(subset=gcols, keep="first")
            .rename(
                columns={
                    m_col: "m_base",
                    "j": "j_base",
                    "h_actual": "h_actual_base",
                    "h_identity": "h_base_identity",
                }
            )
        )

    out = out.merge(base_rows, on=gcols, how="left")

    m_base_j = out["m_base"] * (1.0 + out["j"])
    out["h_const_m"] = _safe_div(m_base_j, 1.0 + m_base_j)

    out["delta_h_total"] = out["h_actual"] - out["h_actual_base"]
    out["delta_h_cost_ratio"] = out["h_const_m"] - out["h_actual_base"]
    out["delta_h_markup"] = out["h_actual"] - out["h_const_m"]
    out["base_year"] = str(base_year)

    return out


# ---------------------------------------------------------------------------
# 3. Chart 2 Crossover Interpolation & Chart 3 Sectoral Shift Helpers
# ---------------------------------------------------------------------------


def interpolate_counterfactual_crossovers(
    df: pd.DataFrame,
    x_col: str = "year",
    actual_col: str = "h_actual",
    const_col: str = "h_const_m",
) -> pd.DataFrame:
    """Insert exact linear-interpolation intersection points wherever
    ``(h_actual - h_const_m)`` changes sign between consecutive observations.

    Returns a chronologically sorted DataFrame with columns:
    ``[x_col, actual_col, const_col, "is_crossover", "y_exp_upper", "y_comp_lower"]``
    so Plotly can draw crisp, non-bleeding two-color ``fill="tonexty"`` polygons
    for markup expansion (``h_actual > h_const_m``) and compression (``h_actual < h_const_m``).
    """
    if df.empty:
        return pd.DataFrame(
            columns=[x_col, actual_col, const_col, "is_crossover", "y_exp_upper", "y_comp_lower"]
        )

    clean = df[[x_col, actual_col, const_col]].dropna().sort_values(x_col).reset_index(drop=True)
    if clean.empty:
        return pd.DataFrame(
            columns=[x_col, actual_col, const_col, "is_crossover", "y_exp_upper", "y_comp_lower"]
        )

    out_rows: list[dict] = []
    xs = clean[x_col].astype(float).to_numpy()
    acts = clean[actual_col].astype(float).to_numpy()
    consts = clean[const_col].astype(float).to_numpy()

    for i in range(len(clean)):
        out_rows.append(
            {
                x_col: xs[i],
                actual_col: acts[i],
                const_col: consts[i],
                "is_crossover": False,
            }
        )
        if i < len(clean) - 1:
            d0 = acts[i] - consts[i]
            d1 = acts[i + 1] - consts[i + 1]
            if d0 * d1 < 0.0:
                t = abs(d0) / (abs(d0) + abs(d1))
                x_cross = xs[i] + t * (xs[i + 1] - xs[i])
                y_cross = acts[i] + t * (acts[i + 1] - acts[i])
                out_rows.append(
                    {
                        x_col: x_cross,
                        actual_col: y_cross,
                        const_col: y_cross,
                        "is_crossover": True,
                    }
                )

    res = pd.DataFrame(out_rows)
    res["y_exp_upper"] = np.maximum(res[actual_col], res[const_col])
    res["y_comp_lower"] = np.minimum(res[actual_col], res[const_col])
    return res


def compute_sectoral_shifts(
    a64_markups_df: pd.DataFrame,
    base_year: int | str,
    end_year: int,
    use_adjusted: bool = True,
    exclude_flagged: bool = True,
    market_economy_only: bool = True,
    exclude_finance: bool = False,
    sector_preset: str = "Top/Bottom 15 Sectors",
) -> pd.DataFrame:
    """Compute NACE A*64 sectoral markup shifts and base-year prime-cost-weighted
    contributions from ``base_year`` (single year or ``2015–2019 Average``) to ``end_year``.

    Base-year ``cost_share_i`` is computed across the full filtered clean sector universe
    (summing to ``1.0``) before any Top/Bottom display slicing.
    """
    if a64_markups_df.empty:
        return pd.DataFrame()

    m_col = "m_gross_adj" if use_adjusted else "m_gross_unadj"
    d1_col = "D1_adj" if use_adjusted else "D1"
    b2_col = "B2G_adj" if use_adjusted else "B2A3G"

    # Build base-period sectoral values (single year OR pooled 2015–2019 flows)
    if str(base_year) == BASELINE_AVG_2015_2019:
        pool = a64_markups_df[a64_markups_df["year"].isin(BASELINE_AVG_YEARS)].copy()
        if pool.empty:
            return pd.DataFrame()
        valid_pool = pool.dropna(subset=[d1_col, b2_col, "P2"])
        if valid_pool.empty:
            return pd.DataFrame()
        base_agg = valid_pool.groupby("nace_r2", as_index=False).agg(
            nace_label=("nace_label", "first"),
            sector_group=("sector_group", "first"),
            is_leaf_a64=("is_leaf_a64", "first"),
            is_non_market=("is_non_market", "first"),
            is_finance=("is_finance", "first"),
            d1_base=(d1_col, "sum"),
            b2_base=(b2_col, "sum"),
            p2_base=("P2", "sum"),
            flag_base=("flag_any_distorted", "any"),
            emp_share_sal_base=("emp_share_sal", "mean"),
        )
        base_agg["prime_cost_base"] = base_agg["d1_base"] + base_agg["p2_base"]
        base_agg["m_base"] = _safe_div(base_agg["b2_base"], base_agg["prime_cost_base"])
    else:
        yr_int = int(base_year)
        sub_b = a64_markups_df[a64_markups_df["year"] == yr_int].copy()
        if sub_b.empty:
            return pd.DataFrame()
        base_agg = sub_b[
            [
                "nace_r2",
                "nace_label",
                "sector_group",
                "is_leaf_a64",
                "is_non_market",
                "is_finance",
                m_col,
                d1_col,
                "P2",
                "flag_any_distorted",
                "emp_share_sal",
            ]
        ].rename(
            columns={
                m_col: "m_base",
                d1_col: "d1_base",
                "P2": "p2_base",
                "flag_any_distorted": "flag_base",
                "emp_share_sal": "emp_share_sal_base",
            }
        )
        base_agg["prime_cost_base"] = base_agg["d1_base"] + base_agg["p2_base"]

    end_sub = a64_markups_df[a64_markups_df["year"] == int(end_year)][
        ["nace_r2", m_col, "flag_any_distorted", "emp_share_sal"]
    ].rename(
        columns={
            m_col: "m_end",
            "flag_any_distorted": "flag_end",
            "emp_share_sal": "emp_share_sal_end",
        }
    )

    merged = base_agg.merge(end_sub, on="nace_r2", how="inner")
    if merged.empty:
        return pd.DataFrame()

    merged["flagged"] = merged["flag_base"] | merged["flag_end"]
    merged["delta_m_pp"] = (merged["m_end"] - merged["m_base"]) * 100.0
    merged["emp_share_sal"] = merged["emp_share_sal_end"].combine_first(
        merged["emp_share_sal_base"]
    )
    merged["high_self_employment"] = merged["emp_share_sal"].notna() & (
        merged["emp_share_sal"] < 0.5
    )

    merged = merged.dropna(subset=["delta_m_pp", "prime_cost_base"])
    merged = merged[merged["prime_cost_base"] > 0]

    # Sector universe filters
    if sector_preset == "Systemically Significant Sectors":
        merged = merged[merged["nace_r2"].isin(SYSTEMIC_SECTORS)]
    else:
        merged = merged[merged["is_leaf_a64"]]

    if exclude_flagged:
        merged = merged[~merged["flagged"]]
    if market_economy_only:
        merged = merged[~merged["is_non_market"] & ~merged["nace_r2"].astype(str).str.startswith("L")]
    if exclude_finance:
        merged = merged[~merged["is_finance"]]

    if merged.empty:
        return pd.DataFrame()

    # Compute base-year prime-cost shares across the FULL filtered universe (sums to 1.0)
    total_prime_cost = merged["prime_cost_base"].sum()
    merged["cost_share"] = _safe_div(
        merged["prime_cost_base"], pd.Series(total_prime_cost, index=merged.index)
    )
    merged["weighted_contrib_pp"] = merged["delta_m_pp"] * merged["cost_share"]

    return merged.reset_index(drop=True)


def compute_a64_coverage_audit(
    a64_markups_df: pd.DataFrame,
    end_year: int,
    reference_year: int = 2019,
) -> dict:
    """Audit A*64 leaf-sector completeness for ``end_year`` relative to ``reference_year``."""
    if a64_markups_df.empty:
        return {
            "end_year": end_year,
            "reference_year": reference_year,
            "end_year_leaf_count": 0,
            "ref_year_leaf_count": 0,
            "coverage_pct": 0.0,
            "is_incomplete": True,
            "latest_full_year": None,
            "per_year_counts": pd.DataFrame(),
        }

    leaf = a64_markups_df[a64_markups_df["is_leaf_a64"]].copy()
    leaf["has_core"] = leaf[["P1", "P2", "D1", "B2A3G"]].notna().all(axis=1)
    per_yr = (
        leaf.groupby("year", as_index=False)
        .agg(
            leaf_rows=("nace_r2", "nunique"),
            complete_core=("has_core", "sum"),
            with_employment=("EMP_DC", lambda s: s.notna().sum()),
        )
        .sort_values("year")
    )

    ref_match = per_yr[per_yr["year"] == reference_year]
    ref_cnt = (
        int(ref_match["complete_core"].iloc[0])
        if not ref_match.empty
        else int(per_yr["complete_core"].max())
    )
    end_match = per_yr[per_yr["year"] == end_year]
    end_cnt = int(end_match["complete_core"].iloc[0]) if not end_match.empty else 0

    cov_pct = (end_cnt / ref_cnt * 100.0) if ref_cnt > 0 else 0.0
    full_years = per_yr[per_yr["complete_core"] >= max(1, int(0.8 * ref_cnt))]["year"].tolist()
    latest_full_year = int(max(full_years)) if full_years else None

    return {
        "end_year": int(end_year),
        "reference_year": int(reference_year),
        "end_year_leaf_count": end_cnt,
        "ref_year_leaf_count": ref_cnt,
        "coverage_pct": cov_pct,
        "is_incomplete": ref_cnt > 0 and (end_cnt < int(0.8 * ref_cnt)),
        "latest_full_year": latest_full_year,
        "per_year_counts": per_yr,
    }
