"""Unit tests for Financial Markets, Spreads & Commodities calculations and parsers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from markets_analysis import (
    align_daily_series,
    compute_cross_atlantic_spread,
    compute_money_market_spread,
    compute_period_change,
    compute_sovereign_spreads,
    compute_yield_curve_slope,
    rebase_to_index,
)
from markets_data import (
    fetch_bundesbank_euribor,
    fetch_ecb_yield_curves,
    fetch_fred_yields,
    parse_bundesbank_csv,
    parse_ecb_csv,
    parse_fred_csv,
)


# ---------------------------------------------------------------------------
# 1. Sovereign Spreads & Holiday Alignment
# ---------------------------------------------------------------------------


def test_sovereign_spreads_bps():
    dates = pd.to_datetime(["2026-01-31", "2026-02-28"])
    df = pd.DataFrame(
        {
            "DE": [2.50, 2.60],
            "IT": [3.75, 3.90],
            "FR": [3.20, 3.25],
        },
        index=dates,
    )
    spreads = compute_sovereign_spreads(df, benchmark_col="DE")
    assert list(spreads.columns) == ["IT", "FR"]
    assert pytest.approx(spreads.loc["2026-01-31", "IT"], abs=1e-9) == 125.0
    assert pytest.approx(spreads.loc["2026-02-28", "FR"], abs=1e-9) == 65.0


def test_holiday_alignment_ffill_vs_inner_and_no_lookahead():
    # Day 1: both present
    # Day 2: US holiday (left missing, right present) -> ffill carries Day 1 US
    # Day 3: DE holiday (left present, right missing) -> ffill carries Day 2 DE
    # Day 4..6: 3-day gap on right -> Day 6 exceeds limit=2 so dropped
    left = pd.Series(
        [4.00, 4.20, 4.30, 4.40, 4.50],
        index=pd.to_datetime(["2026-05-01", "2026-05-03", "2026-05-04", "2026-05-05", "2026-05-06"]),
    )
    right = pd.Series(
        [2.50, 2.60],
        index=pd.to_datetime(["2026-05-01", "2026-05-02"]),
    )

    # Strict inner join keeps only simultaneous date (2026-05-01)
    inner = align_daily_series(left, right, mode="inner")
    assert list(inner.index) == [pd.Timestamp("2026-05-01")]
    assert inner.loc["2026-05-01", "left"] == 4.00
    assert inner.loc["2026-05-01", "right"] == 2.50

    # ffill(limit=2) fills Day 2 (left from Day 1 = 4.00, NOT Day 3 = 4.20 -> no look-ahead!),
    # fills Day 3 and Day 4 (right from Day 2 = 2.60), and drops Day 5 & Day 6 (> limit=2)
    ff = align_daily_series(left, right, mode="ffill", ffill_limit=2)
    assert list(ff.index) == [
        pd.Timestamp("2026-05-01"),
        pd.Timestamp("2026-05-02"),
        pd.Timestamp("2026-05-03"),
        pd.Timestamp("2026-05-04"),
    ]
    assert ff.loc["2026-05-02", "left"] == 4.00  # strictly backward-looking
    assert ff.loc["2026-05-04", "right"] == 2.60

    # Verify cross-atlantic spread uses alignment properly
    sp = compute_cross_atlantic_spread(left, right, mode="ffill", ffill_limit=2)
    assert pytest.approx(sp.loc["2026-05-02"], abs=1e-9) == (4.00 - 2.60) * 100.0


def test_alignment_no_backfill_before_first_observation():
    # Left starts later than Right; ensure earlier dates are NOT backfilled
    left = pd.Series([4.10], index=pd.to_datetime(["2026-05-05"]))
    right = pd.Series([2.50, 2.60], index=pd.to_datetime(["2026-05-04", "2026-05-05"]))
    ff = align_daily_series(left, right, mode="ffill", ffill_limit=2)
    assert list(ff.index) == [pd.Timestamp("2026-05-05")]


# ---------------------------------------------------------------------------
# 2. Yield Curve Slopes, Money Market Spreads & Commodity Rebasing
# ---------------------------------------------------------------------------


def test_yield_curve_slope_and_mm_spread():
    idx = pd.to_datetime(["2026-01-02", "2026-01-03"])
    y10 = pd.Series([3.10, 2.90], index=idx)
    y2 = pd.Series([3.40, 2.75], index=idx)
    slope = compute_yield_curve_slope(y10, y2)
    assert pytest.approx(slope.iloc[0], abs=1e-9) == -30.0  # inverted
    assert pytest.approx(slope.iloc[1], abs=1e-9) == 15.0   # positive

    eur3m = pd.Series([2.80, 2.85], index=idx)
    estr = pd.Series([2.45, 2.45], index=idx)
    mm_sp = compute_money_market_spread(eur3m, estr)
    assert pytest.approx(mm_sp.iloc[0], abs=1e-9) == 35.0
    assert pytest.approx(mm_sp.iloc[1], abs=1e-9) == 40.0


def test_rebase_to_index_with_leading_nans():
    idx = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])
    df = pd.DataFrame(
        {
            "Brent": [80.0, 88.0, 100.0],
            "TTF": [np.nan, 40.0, 50.0],
        },
        index=idx,
    )
    rebased = rebase_to_index(df, base=100.0)
    assert pytest.approx(rebased.loc["2026-01-01", "Brent"], abs=1e-9) == 100.0
    assert pytest.approx(rebased.loc["2026-01-03", "Brent"], abs=1e-9) == 125.0
    assert pd.isna(rebased.loc["2026-01-01", "TTF"])
    assert pytest.approx(rebased.loc["2026-01-02", "TTF"], abs=1e-9) == 100.0
    assert pytest.approx(rebased.loc["2026-01-03", "TTF"], abs=1e-9) == 125.0


def test_compute_period_change():
    idx = pd.to_datetime(["2025-11-01", "2026-10-01", "2026-11-01"])
    s = pd.Series([100.0, 120.0, 135.0], index=idx)
    assert pytest.approx(compute_period_change(s, 30), abs=1e-9) == 15.0
    assert pytest.approx(compute_period_change(s, 365), abs=1e-9) == 35.0
    assert compute_period_change(s, 800) is None


# ---------------------------------------------------------------------------
# 3. CSV Parsers (FRED, ECB SDMX, Bundesbank)
# ---------------------------------------------------------------------------


def test_parse_fred_csv_handles_dots():
    csv_text = (
        "observation_date,DGS10\n"
        "2026-11-25,4.90\n"
        "2026-11-26,.\n"
        "2026-11-27,4.94\n"
    )
    s = parse_fred_csv(csv_text, series_id="DGS10")
    assert s.name == "DGS10"
    assert len(s) == 3
    assert pytest.approx(s.loc["2026-11-25"], abs=1e-9) == 4.90
    assert pd.isna(s.loc["2026-11-26"])
    assert pytest.approx(s.loc["2026-11-27"], abs=1e-9) == 4.94


def test_parse_ecb_csv():
    csv_text = (
        "KEY,INSTRUMENT_FM,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE\n"
        "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y,G_N_A,SR_10Y,2026-11-28,2.851\n"
        "YC.B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y,G_N_C,SR_10Y,2026-11-28,3.210\n"
    )
    df = parse_ecb_csv(csv_text)
    assert len(df) == 2
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert pytest.approx(df["OBS_VALUE"].iloc[0], abs=1e-9) == 2.851


def test_parse_bundesbank_csv_daily_european_and_dot_decimals():
    csv_text = (
        '\ufeff"";BBIG1.D.D0.EUR.MMKT.EURIBOR.M03.BID._Z;BBIG1.D.D0.EUR.MMKT.EURIBOR.M03.BID._Z_FLAGS;'
        "BBIG1.D.D0.EUR.MMKT.EURIBOR.M06.BID._Z;BBIG1.D.D0.EUR.MMKT.EURIBOR.M06.BID._Z_FLAGS\n"
        '"";Euribor 3M;;Euribor 6M;\n'
        "Dezimalstellen;3;;3;\n"
        "Einheit;% p.a.;;% p.a.;\n"
        "Stand vom;01.12.2026;;01.12.2026;\n"
        "2026-11-29;.;Kein Wert vorhanden;.;Kein Wert vorhanden\n"
        "2026-11-30;2,789;;3.057;\n"
    )
    df = parse_bundesbank_csv(csv_text)
    assert len(df.columns) == 2
    assert not any(c.endswith("_FLAGS") for c in df.columns)
    assert pd.isna(df.loc["2026-11-29"].iloc[0])
    assert pytest.approx(df.loc["2026-11-30"].iloc[0], abs=1e-9) == 2.789
    assert pytest.approx(df.loc["2026-11-30"].iloc[1], abs=1e-9) == 3.057


def test_parse_bundesbank_csv_monthly_eom():
    csv_text = (
        '\ufeff"";BBSDI.M.SWAPBOOT.Z01;BBSDI.M.SWAPBOOT.Z01_FLAGS;BBSDI.M.SWAPBOOT.Z10;BBSDI.M.SWAPBOOT.Z10_FLAGS\n'
        "Dezimalstellen;3;;3;\n"
        "2026-02;2,141;;2,685;\n"
        "2026-11;3,245;;3,271;\n"
    )
    df = parse_bundesbank_csv(csv_text)
    assert list(df.index) == [pd.Timestamp("2026-02-28"), pd.Timestamp("2026-11-30")]
    assert pytest.approx(df.loc["2026-11-30", "BBSDI.M.SWAPBOOT.Z10"], abs=1e-9) == 3.271


# ---------------------------------------------------------------------------
# 4. Graceful Degradation on Provider Network Error
# ---------------------------------------------------------------------------


def test_provider_graceful_degradation_on_network_error(monkeypatch):
    def _boom(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Simulated network outage")

    monkeypatch.setattr(requests, "get", _boom)
    monkeypatch.setattr(requests.Session, "get", _boom)

    r_ecb = fetch_ecb_yield_curves(start_date="2026-01-01")
    r_bbk = fetch_bundesbank_euribor(start_date="2026-01-01")
    r_fred = fetch_fred_yields(start_date="2026-01-01")

    for res in (r_ecb, r_bbk, r_fred):
        assert res.status == "Error"
        assert res.error is not None and "Simulated network outage" in res.error
        assert res.data.empty
        row = res.audit_row()
        assert row["Status"].startswith("Error:")
