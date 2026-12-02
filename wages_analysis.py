"""Pure-Python/pandas calculations for the Wages & Productivity section.

All functions are stateless and independent of Streamlit or network I/O so they can be
unit-tested deterministically.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

BasisMode = Literal["hours", "persons"]


def seasonally_adjust_monthly_hicp(
    hicp_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Seasonally adjust a monthly HICP index via multiplicative Log-STL decomposition.

    Expects columns ``['time', 'value']`` where ``time`` is ``YYYY-MM``.
    Uses ``statsmodels.tsa.seasonal.STL(np.log(y), period=12, robust=True)`` when
    ``>= 24`` positive monthly observations are available, reconstructing
    ``np.exp(log_y - res.seasonal)``.

    Falls back gracefully if ``statsmodels`` is unavailable (centered 12-month
    ratio-to-moving-average seasonal adjustment) or if the series has ``< 24``
    observations (returns unadjusted series with clear method label).

    Returns ``(adjusted_df, method_label)`` with columns ``['time', 'value']``.
    """
    if hicp_df.empty:
        return pd.DataFrame(columns=["time", "value"]), "Unavailable"

    work = hicp_df[["time", "value"]].dropna().copy()
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["value"])
    work = work[work["value"] > 0].drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)

    if len(work) < 24:
        return work[["time", "value"]], "Raw NSA (<24 months; STL skipped)"

    log_y = np.log(work["value"].to_numpy(dtype=float))
    try:
        from statsmodels.tsa.seasonal import STL

        res = STL(log_y, period=12, robust=True).fit()
        sa_vals = np.exp(log_y - res.seasonal)
        work["value"] = sa_vals
        return work[["time", "value"]], "Eurostat HICP — Log-STL Seasonally Adjusted"
    except ImportError:
        # Clean ratio-to-moving-average fallback when statsmodels is not installed
        s = pd.Series(log_y)
        trend = s.rolling(12, center=True, min_periods=6).mean()
        detrended = s - trend
        months = pd.to_datetime(work["time"], format="%Y-%m").dt.month
        seasonal_means = detrended.groupby(months).transform("mean")
        seasonal_means = seasonal_means - seasonal_means.mean()
        work["value"] = np.exp(s - seasonal_means.fillna(0.0))
        return work[["time", "value"]], "Eurostat HICP — Ratio-to-MA Seasonally Adjusted (fallback)"


def chain_extend_sa_hicp(
    primary_sa_df: pd.DataFrame,
    extension_sa_df: pd.DataFrame,
) -> tuple[pd.DataFrame, bool]:
    """Chain-extend ``primary_sa_df`` beyond its latest month using ``extension_sa_df`` growth rates.

    Returns ``(combined_df, was_extended)``.
    """
    if primary_sa_df.empty:
        return extension_sa_df.copy(), False
    if extension_sa_df.empty:
        return primary_sa_df.copy(), False

    p = primary_sa_df[["time", "value"]].dropna().drop_duplicates(subset=["time"]).sort_values("time")
    e = extension_sa_df[["time", "value"]].dropna().drop_duplicates(subset=["time"]).sort_values("time")
    if p.empty or e.empty:
        return p if not p.empty else e, False

    last_p_time = str(p["time"].iloc[-1])
    ext_after = e[e["time"] > last_p_time]
    if ext_after.empty:
        return p.reset_index(drop=True), False

    # Anchor on the overlap month (last_p_time) if present in extension series
    overlap = e[e["time"] == last_p_time]
    if overlap.empty or float(overlap["value"].iloc[-1]) == 0.0:
        return p.reset_index(drop=True), False

    scale = float(p["value"].iloc[-1]) / float(overlap["value"].iloc[-1])
    ext_scaled = ext_after.copy()
    ext_scaled["value"] = ext_scaled["value"] * scale
    combined = pd.concat([p, ext_scaled], ignore_index=True).sort_values("time").reset_index(drop=True)
    return combined, True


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
    df["gdp_deflator_yoy"] = (df["gdp_def_raw"] / df["gdp_def_raw"].shift(4) - 1.0) * 100.0
    df["rulc_growth_pp"] = df["nulc_yoy"] - df["gdp_deflator_yoy"]

    # Exact additive log-growth decomposition: Δln(NULC) == Δln(Comp) - Δln(Prod)
    df["comp_log_yoy"] = 100.0 * np.log(df["w_nom_raw"] / df["w_nom_raw"].shift(4))
    df["prod_log_yoy"] = 100.0 * np.log(df["rlpr_raw"] / df["rlpr_raw"].shift(4))
    df["prod_drag_log_yoy"] = -df["prod_log_yoy"]
    df["nulc_log_yoy"] = 100.0 * np.log(df["nulc_raw"] / df["nulc_raw"].shift(4))
    df["ulc_log_resid"] = df["nulc_log_yoy"] - (df["comp_log_yoy"] - df["prod_log_yoy"])
    df["gdp_deflator_log_yoy"] = 100.0 * np.log(df["gdp_def_raw"] / df["gdp_def_raw"].shift(4))
    df["rulc_log_growth_pp"] = df["nulc_log_yoy"] - df["gdp_deflator_log_yoy"]

    # Quarter-end timestamp for clean Plotly x-axis rendering
    df["quarter"] = df.index.astype(str)
    df["date"] = pd.PeriodIndex(df["quarter"].str.replace("-", "", regex=False), freq="Q").to_timestamp(how="end").normalize()
    return df


def compute_cumulative_real_wage_gaps(
    panel_df: pd.DataFrame,
    cum_start_quarter: str = "2019-Q4",
) -> pd.DataFrame:
    """Compute cumulative real-wage gains/losses vs. labour productivity (% of 1 annual wage).

    Starting at ``0.0`` in ``cum_start_quarter`` (meaning accumulation begins in the
    first quarter strictly *after* ``cum_start_quarter``, or at ``0.0`` on ``cum_start_quarter``
    when the gap is anchored there; for arbitrary ``cum_start_quarter`` we compute
    ``cumsum(gap_t) / 4.0`` for ``t > cum_start_quarter`` so ``cum == 0.0`` at ``cum_start_quarter``):

    - ``gap_domestic_t = W_prod_t - Prod_t`` (domestic distribution: labour vs. capital)
    - ``gap_tot_t = W_cons_t - W_prod_t`` (terms-of-trade / import-price wedge)
    - ``gap_consumer_total_t = W_cons_t - Prod_t`` (total purchasing-power gap vs. productivity)
    - Dividing quarterly index-point sums by ``4.0`` expresses cumulative transfers in
      **% of one annual base-period wage** (100 index pts for 1 quarter = 25% of 1 annual wage).
    - ``equiv_months_pay = (cum_consumer_total_pct / 100.0) * 12.0``.

    Exact accounting identity:
    ``cum_consumer_total_pct == cum_domestic_pct + cum_tot_pct`` (within ``1e-9``).
    """
    required = ["w_real_consumer", "w_real_producer", "prod_real_idx"]
    if panel_df.empty or not all(c in panel_df.columns for c in required):
        return pd.DataFrame()

    work = panel_df.dropna(subset=required).copy()
    if work.empty:
        return pd.DataFrame()

    q_series = work["quarter"] if "quarter" in work.columns else work.index.astype(str)
    work = work.loc[q_series >= cum_start_quarter].copy()
    if work.empty:
        return pd.DataFrame()

    work["gap_domestic"] = work["w_real_producer"] - work["prod_real_idx"]
    work["gap_tot"] = work["w_real_consumer"] - work["w_real_producer"]
    work["gap_consumer_total"] = work["w_real_consumer"] - work["prod_real_idx"]

    # Anchor cum_start_quarter at 0.0 (only accumulate quarters strictly after cum_start_quarter
    # when cum_start_quarter is present in the slice; if cum_start_quarter is the exact base
    # quarter its gap is already 0.0, and for non-base starts like 2021-Q4 this sets 2021-Q4 = 0.0
    # so subsequent quarters measure cumulative gains/losses *since* cum_start_quarter).
    q_col = work["quarter"] if "quarter" in work.columns else work.index.astype(str)
    is_anchor = q_col == cum_start_quarter
    d_dom = work["gap_domestic"].where(~is_anchor, 0.0)
    d_tot = work["gap_tot"].where(~is_anchor, 0.0)
    d_all = work["gap_consumer_total"].where(~is_anchor, 0.0)

    work["cum_domestic_pct"] = d_dom.cumsum() / 4.0
    work["cum_tot_pct"] = d_tot.cumsum() / 4.0
    work["cum_consumer_total_pct"] = d_all.cumsum() / 4.0
    work["equiv_months_pay"] = (work["cum_consumer_total_pct"] / 100.0) * 12.0
    return work


def slice_ulc_chart_window(
    panel_df: pd.DataFrame,
    cum_start_quarter: str,
    end_quarter: str,
    sync_with_cum: bool = True,
    fallback_start_quarter: str | None = None,
) -> pd.DataFrame:
    """Slice Chart 2's ULC decomposition DataFrame to match Chart 1B's start/end quarters."""
    if panel_df.empty:
        return panel_df
    q_col = panel_df["quarter"] if "quarter" in panel_df.columns else panel_df.index.astype(str)
    start_q = cum_start_quarter if sync_with_cum else (fallback_start_quarter or str(q_col.min()))
    return panel_df.loc[(q_col >= start_q) & (q_col <= end_quarter)].copy()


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
