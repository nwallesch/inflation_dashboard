"""Unit tests for the Capacity Utilisation analysis and FRED loader modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from capacity_analysis import (
    compute_gap_timeseries,
    compute_historical_benchmarks,
    compute_output_vs_capacity_panel,
    date_to_quarter_str,
)
from capacity_data import (
    FRED_EU_CAPUT_MAP,
    fetch_fred_eu_capacity,
    fetch_fred_us_g17_capacity,
)


def test_historical_benchmarks_gap_percentile_and_regime():
    # 12 pre-pandemic quarters averaging exactly 80.0%, followed by 2026 values
    dates = pd.date_range("2017-01-01", periods=16, freq="QS")
    vals_tight = [80.0] * 12 + [79.0, 81.0, 82.0, 83.0]  # latest = 83.0 -> +3.0 pp above 80.0 norm
    vals_slack = [80.0] * 12 + [78.0, 77.0, 76.5, 75.0]  # latest = 75.0 -> -5.0 pp below 80.0 norm

    df = pd.DataFrame({"DE": vals_tight, "IT": vals_slack}, index=dates)
    stats = compute_historical_benchmarks(df, norm_start="1995-01-01", norm_end="2019-12-31")

    assert pytest.approx(stats.loc["DE", "norm_mean"], abs=1e-9) == 80.0
    assert pytest.approx(stats.loc["DE", "latest_val"], abs=1e-9) == 83.0
    assert pytest.approx(stats.loc["DE", "gap_vs_norm_pp"], abs=1e-9) == 3.0
    assert pytest.approx(stats.loc["DE", "step_change_pp"], abs=1e-9) == 1.0
    assert pytest.approx(stats.loc["DE", "yoy_pp"], abs=1e-9) == 3.0  # 83.0 (2020-Q4) - 80.0 (2019-Q4)
    assert pytest.approx(stats.loc["DE", "percentile"], abs=1e-9) == 100.0
    assert stats.loc["DE", "regime"] == "Tight / Bottleneck"

    assert pytest.approx(stats.loc["IT", "gap_vs_norm_pp"], abs=1e-9) == -5.0
    assert stats.loc["IT", "regime"] == "Slack / Underutilised"

    gaps, means = compute_gap_timeseries(df, norm_start="1995-01-01", norm_end="2019-12-31")
    assert pytest.approx(means["DE"], abs=1e-9) == 80.0
    assert pytest.approx(gaps.loc[dates[-1], "DE"], abs=1e-9) == 3.0
    assert pytest.approx(gaps.loc[dates[-1], "IT"], abs=1e-9) == -5.0


def test_output_vs_capacity_panel_rebasing_and_implied_tcu():
    dates = pd.date_range("2019-01-01", periods=15, freq="MS")
    indpro = pd.Series(np.linspace(100.0, 114.0, 15), index=dates)
    cap = pd.Series(np.linspace(125.0, 140.0, 15), index=dates)
    tcu = (indpro / cap) * 100.0

    panel = compute_output_vs_capacity_panel(indpro, cap, tcu=tcu, base_date="2019-12-01")
    assert pytest.approx(panel.loc["2019-12-01", "indpro_idx"], abs=1e-9) == 100.0
    assert pytest.approx(panel.loc["2019-12-01", "capacity_idx"], abs=1e-9) == 100.0
    assert float((panel["tcu_implied"] - panel["tcu_reported"]).abs().max()) < 1e-9

    q_str = date_to_quarter_str(pd.DatetimeIndex(["2026-01-01", "2026-10-01"]))
    assert list(q_str) == ["2026-Q1", "2026-Q4"]


def test_fred_geo_mapping_and_graceful_degradation(monkeypatch):
    assert FRED_EU_CAPUT_MAP["EA"] == "BSCURT02EZQ160S"
    assert FRED_EU_CAPUT_MAP["EL"] == "BSCURT02GRQ160S"
    assert FRED_EU_CAPUT_MAP["DE"] == "BSCURT02DEQ160S"

    # Unsupported geo list returns clean Error without network request
    r_none = fetch_fred_eu_capacity(geos=["ZZ"])
    assert r_none.status == "Error"
    assert r_none.data.empty

    # Simulated FRED outage returns clean Error ProviderResult without raising
    def _boom(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Simulated FRED timeout")

    monkeypatch.setattr(requests.Session, "get", _boom)
    r_eu = fetch_fred_eu_capacity(geos=["DE", "FR"])
    r_us = fetch_fred_us_g17_capacity()
    assert r_eu.status == "Error"
    assert r_us.status == "Error"
    assert "Simulated FRED timeout" in (r_eu.error or "")
