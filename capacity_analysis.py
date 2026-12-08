"""Pure-Python/pandas calculations for the Capacity Utilisation section.

Stateless analytical helpers (historical norms, slack/overheating gaps, percentiles,
period changes, and output-vs-capacity rebasing) independent of Streamlit and network I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def date_to_quarter_str(dt_index: pd.DatetimeIndex) -> pd.Index:
    """Convert a DatetimeIndex to ``YYYY-Q#`` quarter strings."""
    return dt_index.to_period("Q").astype(str).str.replace("Q", "-Q", regex=False)


def compute_historical_benchmarks(
    df: pd.DataFrame,
    norm_start: str = "1995-01-01",
    norm_end: str = "2019-12-31",
) -> pd.DataFrame:
    """Compute pre-pandemic (or sample) historical norms and latest slack/overheating stats.

    Parameters
    ----------
    df:
        Wide DataFrame indexed by ``DatetimeIndex`` where columns are geo or sector codes
        and values are capacity utilisation rates (% of capacity).
    norm_start, norm_end:
        Window used for the structural historical average (default ``1995–2019`` pre-pandemic
        benchmark so COVID-2020 lockdowns do not depress the "normal" utilisation benchmark;
        falls back to full available history if a series has fewer than 8 observations in window).

    Returns
    -------
    pd.DataFrame
        Summary table indexed by column code with columns:
        ``['latest_date', 'latest_val', 'prev_val', 'qoq_or_mom_pp', 'yoy_pp',
           'norm_mean', 'norm_std', 'gap_vs_norm_pp', 'z_score', 'percentile', 'regime']``.
    """
    if df.empty:
        return pd.DataFrame()

    ns = pd.Timestamp(norm_start)
    ne = pd.Timestamp(norm_end)
    rows: list[dict] = []

    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna().sort_index()
        if s.empty:
            continue

        latest_dt = pd.Timestamp(s.index[-1])
        latest_val = float(s.iloc[-1])
        prev_val = float(s.iloc[-2]) if len(s) >= 2 else np.nan
        step_pp = latest_val - prev_val if pd.notna(prev_val) else np.nan

        # YoY change: look up nearest observation ~365 days earlier (within 300..430 days)
        target_1y = latest_dt - pd.Timedelta(days=365)
        window_1y = s.loc[(s.index >= latest_dt - pd.Timedelta(days=430)) & (s.index <= latest_dt - pd.Timedelta(days=300))]
        if not window_1y.empty:
            idx_closest = int(np.abs((window_1y.index - target_1y).to_numpy()).argmin())
            yoy_pp = latest_val - float(window_1y.iloc[idx_closest])
        else:
            yoy_pp = np.nan

        norm_slice = s.loc[(s.index >= ns) & (s.index <= ne)]
        if len(norm_slice) < 8:
            norm_slice = s

        norm_mean = float(norm_slice.mean())
        norm_std = float(norm_slice.std(ddof=1)) if len(norm_slice) > 1 else np.nan
        gap_pp = latest_val - norm_mean
        z_score = (gap_pp / norm_std) if (pd.notna(norm_std) and norm_std > 1e-9) else np.nan

        # Empirical historical percentile across entire available history (0..100)
        percentile = float((s <= latest_val).mean() * 100.0)

        if gap_pp >= 1.5:
            regime = "Tight / Bottleneck"
        elif gap_pp <= -1.5:
            regime = "Slack / Underutilised"
        else:
            regime = "Near Historical Norm"

        rows.append(
            {
                "code": col,
                "latest_date": latest_dt.strftime("%Y-%m-%d"),
                "latest_quarter": f"{latest_dt.year}-Q{(latest_dt.month - 1) // 3 + 1}",
                "latest_val": latest_val,
                "prev_val": prev_val,
                "step_change_pp": step_pp,
                "yoy_pp": yoy_pp,
                "norm_mean": norm_mean,
                "norm_std": norm_std,
                "gap_vs_norm_pp": gap_pp,
                "z_score": z_score,
                "percentile": percentile,
                "regime": regime,
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("code")


def compute_gap_timeseries(
    df: pd.DataFrame,
    norm_start: str = "1995-01-01",
    norm_end: str = "2019-12-31",
) -> tuple[pd.DataFrame, pd.Series]:
    """Subtract each column's ``1995–2019`` historical mean to obtain slack/overheating gaps (pp).

    Returns ``(gaps_df, norm_means_series)``.
    """
    if df.empty:
        return df.copy(), pd.Series(dtype=float)

    ns = pd.Timestamp(norm_start)
    ne = pd.Timestamp(norm_end)
    means: dict[str, float] = {}
    gaps = pd.DataFrame(index=df.index)

    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.dropna()
        if valid.empty:
            gaps[col] = np.nan
            continue
        norm_slice = valid.loc[(valid.index >= ns) & (valid.index <= ne)]
        if len(norm_slice) < 8:
            norm_slice = valid
        m = float(norm_slice.mean())
        means[col] = m
        gaps[col] = s - m

    return gaps, pd.Series(means, name="norm_mean")


def compute_output_vs_capacity_panel(
    indpro: pd.Series,
    capacity: pd.Series,
    tcu: pd.Series | None = None,
    base_date: str = "2019-12-01",
) -> pd.DataFrame:
    """Build rebased Industrial Production vs. Installed Physical Capacity panel.

    Under Federal Reserve G.17 conventions, Capacity Utilisation equals
    ``TCU = (INDPRO / CAPB50001S) * 100``. Rebasing both ``INDPRO`` and ``CAPB50001S``
    to ``100.0`` at ``base_date`` decomposes utilisation swings into demand/output shifts
    versus structural physical capacity expansion/stagnation.
    """
    cols: dict[str, pd.Series] = {
        "indpro_raw": pd.to_numeric(indpro, errors="coerce"),
        "capacity_raw": pd.to_numeric(capacity, errors="coerce"),
    }
    if tcu is not None:
        cols["tcu_reported"] = pd.to_numeric(tcu, errors="coerce")

    df = pd.concat(cols, axis=1, sort=True).dropna(subset=["indpro_raw", "capacity_raw"]).sort_index()
    if df.empty:
        return pd.DataFrame()

    df["tcu_implied"] = (df["indpro_raw"] / df["capacity_raw"]) * 100.0

    target = pd.Timestamp(base_date)
    on_or_before = df.loc[df.index <= target]
    anchor_row = on_or_before.iloc[-1] if not on_or_before.empty else df.iloc[0]

    df["indpro_idx"] = (df["indpro_raw"] / float(anchor_row["indpro_raw"])) * 100.0
    df["capacity_idx"] = (df["capacity_raw"] / float(anchor_row["capacity_raw"])) * 100.0
    df["capacity_yoy_pct"] = (df["capacity_raw"] / df["capacity_raw"].shift(12) - 1.0) * 100.0
    df["indpro_yoy_pct"] = (df["indpro_raw"] / df["indpro_raw"].shift(12) - 1.0) * 100.0
    return df
