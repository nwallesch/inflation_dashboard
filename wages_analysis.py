"""Pure-Python/pandas calculations for the Wages & Productivity section.

All functions are stateless and independent of Streamlit or network I/O so they can be
unit-tested deterministically.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

BasisMode = Literal["hours", "persons"]


def aggregate_monthly_hicp_to_quarterly(hicp_df: pd.DataFrame) -> pd.Series:
    """Aggregate monthly HICP index (e.g. ``prc_hicp_minr``, ``I25``) to quarterly means.

    Expects columns ``['time', 'value']`` where ``time`` is ``YYYY-MM``.
    Returns a Series indexed by quarter string ``YYYY-Q#`` sorted chronologically.
    Only includes quarters with all 3 months present (or latest partial quarter if >= 2 months).
    """
    if hicp_df.empty:
        return pd.Series(dtype=float, name="hicp_q_raw")

    work = hicp_df[["time", "value"]].dropna().copy()
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["value"])
    if work.empty:
        return pd.Series(dtype=float, name="hicp_q_raw")

    dt = pd.to_datetime(work["time"], format="%Y-%m", errors="coerce")
    work = work[dt.notna()].copy()
    work["quarter"] = dt[dt.notna()].dt.to_period("Q").astype(str).str.replace("Q", "-Q", regex=False)
    grouped = work.groupby("quarter")["value"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= 2]
    s = grouped["mean"].sort_index()
    s.name = "hicp_q_raw"
    return s


def rebase_quarter_series(series: pd.Series, base_quarter: str, base: float = 100.0) -> pd.Series:
    """Rebase a quarter-indexed Series so ``series[base_quarter] == base`` (default 100).

    If ``base_quarter`` is missing or NaN, falls back to the first non-null quarter.
    """
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return s
    if base_quarter in s.index and pd.notna(s.loc[base_quarter]) and float(s.loc[base_quarter]) != 0.0:
        anchor = float(s.loc[base_quarter])
    else:
        anchor = float(s.dropna().iloc[0])
        if anchor == 0.0:
            return pd.Series(np.nan, index=s.index, name=s.name)
    return (s / anchor) * base


def compute_wages_productivity_panel(
    nulc_idx: pd.Series,
    rlpr_idx: pd.Series,
    hicp_q_idx: pd.Series,
    gdp_def_idx: pd.Series,
    base_quarter: str = "2019-Q4",
) -> pd.DataFrame:
    """Compute Consumer vs. Producer Real Wages, Real ULC, and exact ULC decompositions.

    Parameters
    ----------
    nulc_idx, rlpr_idx:
        Quarterly index series (e.g. ``I20``, ``2020=100``) indexed by ``YYYY-Q#``.
        Nominal compensation index is derived via ``w_nom_raw = (nulc_idx * rlpr_idx) / 100``.
    hicp_q_idx:
        Quarterly average HICP index indexed by ``YYYY-Q#``.
    gdp_def_idx:
        Quarterly GDP deflator index (``PD20_EUR`` / ``PD20_NAC``) indexed by ``YYYY-Q#``.
    base_quarter:
        Anchor quarter where all rebased indices equal ``100.0`` (default ``"2019-Q4"``).

    Returns
    -------
    pd.DataFrame
        Quarter-indexed DataFrame containing rebased indices, real wages, RULC,
        productivity gap, standard YoY % growth, and exact log-growth ULC decomposition.
    """
    df = pd.concat(
        [
            pd.to_numeric(nulc_idx, errors="coerce").rename("nulc_raw"),
            pd.to_numeric(rlpr_idx, errors="coerce").rename("rlpr_raw"),
            pd.to_numeric(hicp_q_idx, errors="coerce").rename("hicp_raw"),
            pd.to_numeric(gdp_def_idx, errors="coerce").rename("gdp_def_raw"),
        ],
        axis=1,
        sort=True,
    ).sort_index()

    if df.empty or df[["nulc_raw", "rlpr_raw"]].dropna().empty:
        return pd.DataFrame()

    # Exact identity: Nominal Compensation Index = (NULC * RLPR) / 100
    df["w_nom_raw"] = (df["nulc_raw"] * df["rlpr_raw"]) / 100.0

    # Rebase all series to 100.0 at base_quarter
    df["w_nom_idx"] = rebase_quarter_series(df["w_nom_raw"], base_quarter, base=100.0)
    df["prod_real_idx"] = rebase_quarter_series(df["rlpr_raw"], base_quarter, base=100.0)
    df["nulc_idx"] = rebase_quarter_series(df["nulc_raw"], base_quarter, base=100.0)
    df["hicp_q_idx"] = rebase_quarter_series(df["hicp_raw"], base_quarter, base=100.0)
    df["gdp_def_idx"] = rebase_quarter_series(df["gdp_def_raw"], base_quarter, base=100.0)

    # Consumer vs. Producer Real Wages (both == 100.0 at base_quarter)
    df["w_real_consumer"] = (df["w_nom_idx"] / df["hicp_q_idx"]) * 100.0
    df["w_real_producer"] = (df["w_nom_idx"] / df["gdp_def_idx"]) * 100.0

    # Terms-of-trade wedge, productivity gap & Real Unit Labour Cost (RULC)
    df["tot_wedge"] = df["w_real_producer"] - df["w_real_consumer"]
    df["real_wage_prod_gap"] = df["w_real_producer"] - df["prod_real_idx"]
    df["rulc_idx"] = (df["w_real_producer"] / df["prod_real_idx"]) * 100.0

    # Standard YoY % growth rates (4-quarter shift on contiguous quarterly index)
    df["comp_yoy"] = (df["w_nom_raw"] / df["w_nom_raw"].shift(4) - 1.0) * 100.0
    df["prod_yoy"] = (df["rlpr_raw"] / df["rlpr_raw"].shift(4) - 1.0) * 100.0
    df["prod_drag_yoy"] = -df["prod_yoy"]
    df["nulc_yoy"] = (df["nulc_raw"] / df["nulc_raw"].shift(4) - 1.0) * 100.0
    df["ulc_decomp_resid"] = df["nulc_yoy"] - (df["comp_yoy"] - df["prod_yoy"])

    df["w_real_consumer_yoy"] = (df["w_real_consumer"] / df["w_real_consumer"].shift(4) - 1.0) * 100.0
    df["w_real_producer_yoy"] = (df["w_real_producer"] / df["w_real_producer"].shift(4) - 1.0) * 100.0
    df["rulc_yoy"] = (df["rulc_idx"] / df["rulc_idx"].shift(4) - 1.0) * 100.0

    # Exact additive log-growth decomposition: Δln(NULC) == Δln(Comp) - Δln(Prod)
    df["comp_log_yoy"] = 100.0 * np.log(df["w_nom_raw"] / df["w_nom_raw"].shift(4))
    df["prod_log_yoy"] = 100.0 * np.log(df["rlpr_raw"] / df["rlpr_raw"].shift(4))
    df["prod_drag_log_yoy"] = -df["prod_log_yoy"]
    df["nulc_log_yoy"] = 100.0 * np.log(df["nulc_raw"] / df["nulc_raw"].shift(4))
    df["ulc_log_resid"] = df["nulc_log_yoy"] - (df["comp_log_yoy"] - df["prod_log_yoy"])

    # Quarter-end timestamp for clean Plotly x-axis rendering
    df["quarter"] = df.index.astype(str)
    df["date"] = pd.PeriodIndex(df["quarter"].str.replace("-", "", regex=False), freq="Q").to_timestamp(how="end").normalize()
    return df


def compute_wage_drift(
    realized_wage_yoy: pd.Series,
    negotiated_wage_yoy: pd.Series,
) -> pd.DataFrame:
    """Compute wage drift in percentage points: ``realized_wage_yoy - negotiated_wage_yoy``."""
    df = pd.concat(
        [
            pd.to_numeric(realized_wage_yoy, errors="coerce").rename("realized_yoy"),
            pd.to_numeric(negotiated_wage_yoy, errors="coerce").rename("negotiated_yoy"),
        ],
        axis=1,
        join="inner",
        sort=True,
    ).dropna()
    if df.empty:
        return pd.DataFrame(columns=["realized_yoy", "negotiated_yoy", "wage_drift_pp"])
    df["wage_drift_pp"] = df["realized_yoy"] - df["negotiated_yoy"]
    return df
