"""Pure-Python/pandas calculations for Financial Markets, Spreads & Commodities.

All functions in this module are stateless and independent of Streamlit or network I/O
so they can be unit-tested deterministically.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Literal, Sequence

import numpy as np
import pandas as pd

AlignmentMode = Literal["ffill", "inner"]


def align_daily_series(
    left: pd.Series,
    right: pd.Series,
    mode: AlignmentMode = "ffill",
    ffill_limit: int = 2,
) -> pd.DataFrame:
    """Align two daily time series indexed by DatetimeIndex without look-ahead bias.

    Parameters
    ----------
    left, right:
        Series indexed by dates (will be coerced to sorted ``DatetimeIndex``).
    mode:
        - ``"ffill"``: Outer-join on the union of dates, forward-fill missing holiday
          observations up to ``ffill_limit`` days (strictly backward-looking, never
          back-filling), and drop rows where either side is still missing.
        - ``"inner"``: Strict inner join keeping only dates where both series have
          simultaneous non-null observations.
    ffill_limit:
        Maximum consecutive missing dates to forward-fill when ``mode == "ffill"``.

    Returns
    -------
    pd.DataFrame
        Two-column DataFrame with columns ``["left", "right"]`` and sorted DatetimeIndex.
    """
    s_left = left.copy()
    s_right = right.copy()
    s_left.index = pd.to_datetime(s_left.index)
    s_right.index = pd.to_datetime(s_right.index)
    s_left = s_left.sort_index()
    s_right = s_right.sort_index()

    if mode == "inner":
        df = pd.concat([s_left.rename("left"), s_right.rename("right")], axis=1, join="inner")
        return df.dropna()

    if mode != "ffill":
        raise ValueError(f"Unsupported alignment mode: {mode!r}. Use 'ffill' or 'inner'.")

    df = pd.concat([s_left.rename("left"), s_right.rename("right")], axis=1, join="outer", sort=True)
    df = df.sort_index()
    if ffill_limit > 0:
        df = df.ffill(limit=ffill_limit)
    return df.dropna()


def compute_sovereign_spreads(
    yields_df: pd.DataFrame,
    benchmark_col: str = "DE",
    countries: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute sovereign 10Y yield spreads vs. a benchmark country in basis points.

    Formula: ``spread_i = (yield_i - yield_benchmark) * 100``.
    """
    if yields_df.empty or benchmark_col not in yields_df.columns:
        return pd.DataFrame(index=yields_df.index)

    target_cols = (
        [c for c in countries if c in yields_df.columns and c != benchmark_col]
        if countries is not None
        else [c for c in yields_df.columns if c != benchmark_col]
    )
    if not target_cols:
        return pd.DataFrame(index=yields_df.index)

    bench = yields_df[benchmark_col]
    spreads = pd.DataFrame(index=yields_df.index)
    for col in target_cols:
        spreads[col] = (yields_df[col] - bench) * 100.0
    return spreads


def compute_cross_atlantic_spread(
    us_10y: pd.Series,
    de_10y: pd.Series,
    mode: AlignmentMode = "ffill",
    ffill_limit: int = 2,
) -> pd.Series:
    """Compute US–Germany 10Y sovereign yield spread in basis points: ``(US - DE) * 100``."""
    aligned = align_daily_series(us_10y, de_10y, mode=mode, ffill_limit=ffill_limit)
    if aligned.empty:
        return pd.Series(dtype=float, name="US_DE_10Y_bps")
    spread = (aligned["left"] - aligned["right"]) * 100.0
    spread.name = "US_DE_10Y_bps"
    return spread


def compute_yield_curve_slope(
    long_yield: pd.Series,
    short_yield: pd.Series,
    mode: AlignmentMode = "ffill",
    ffill_limit: int = 2,
    name: str = "slope_bps",
) -> pd.Series:
    """Compute yield curve slope in basis points: ``(long_yield - short_yield) * 100``."""
    aligned = align_daily_series(long_yield, short_yield, mode=mode, ffill_limit=ffill_limit)
    if aligned.empty:
        return pd.Series(dtype=float, name=name)
    slope = (aligned["left"] - aligned["right"]) * 100.0
    slope.name = name
    return slope


def compute_money_market_spread(
    rate_a: pd.Series,
    rate_b: pd.Series,
    mode: AlignmentMode = "ffill",
    ffill_limit: int = 2,
    name: str = "mm_spread_bps",
) -> pd.Series:
    """Compute money-market rate spread in basis points: ``(rate_a - rate_b) * 100``."""
    aligned = align_daily_series(rate_a, rate_b, mode=mode, ffill_limit=ffill_limit)
    if aligned.empty:
        return pd.Series(dtype=float, name=name)
    spread = (aligned["left"] - aligned["right"]) * 100.0
    spread.name = name
    return spread


def rebase_to_index(df: pd.DataFrame, base: float = 100.0) -> pd.DataFrame:
    """Rebase each column so its first non-null observation equals ``base`` (default 100).

    Columns that are all-NaN or whose first non-null value is 0 are returned as NaN.
    """
    if df.empty:
        return df.copy()

    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.dropna()
        if valid.empty:
            out[col] = np.nan
            continue
        first_val = float(valid.iloc[0])
        if first_val == 0.0:
            out[col] = np.nan
        else:
            out[col] = (s / first_val) * base
    return out


def compute_period_change(series: pd.Series, lookback_days: int) -> float | None:
    """Compute ``latest - value_on_or_before(latest_date - lookback_days)``.

    Returns ``None`` if no observation exists on or before the lookback target date.
    """
    s = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    if len(s) < 2:
        return None
    latest_date = pd.Timestamp(s.index[-1])
    latest_val = float(s.iloc[-1])
    target_date = latest_date - timedelta(days=lookback_days)
    prior = s.loc[s.index <= target_date]
    if prior.empty:
        return None
    return latest_val - float(prior.iloc[-1])


def filter_date_window(
    df: pd.DataFrame | pd.Series,
    start_date: pd.Timestamp | str | None,
    end_date: pd.Timestamp | str | None,
) -> pd.DataFrame | pd.Series:
    """Slice a DatetimeIndex DataFrame or Series inclusively between start_date and end_date."""
    if df.empty:
        return df
    out = df.sort_index()
    if start_date is not None:
        out = out.loc[out.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        out = out.loc[out.index <= pd.Timestamp(end_date)]
    return out
