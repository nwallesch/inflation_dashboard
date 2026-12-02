"""Unit tests for Wages & Productivity calculations, ECB fallbacks, and Macro Overview resilience."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from views.macro import _last_rate_move_date, _safe_provider_call
from wages_analysis import (
    aggregate_monthly_hicp_to_quarterly,
    chain_extend_sa_hicp,
    compute_cumulative_real_wage_gaps,
    compute_wage_drift,
    compute_wages_productivity_panel,
    seasonally_adjust_monthly_hicp,
    slice_ulc_chart_window,
)
from wages_data import (
    fetch_ecb_negotiated_wages,
    fetch_ecb_sa_hicp_monthly,
    fetch_ecb_wage_tracker,
)


def _sample_quarterly_inputs():
    quarters = [
        "2019-Q1", "2019-Q2", "2019-Q3", "2019-Q4",
        "2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4",
        "2021-Q1", "2021-Q2", "2021-Q3", "2021-Q4",
    ]
    nulc = pd.Series([97.0, 98.0, 99.0, 100.0, 102.0, 105.0, 103.0, 104.0, 104.5, 106.0, 107.0, 109.0], index=quarters)
    rlpr = pd.Series([101.0, 101.5, 102.0, 102.5, 100.0, 96.0, 101.0, 102.0, 103.0, 104.5, 105.0, 106.0], index=quarters)
    hicp = pd.Series([98.5, 99.0, 99.5, 100.0, 100.2, 100.4, 100.6, 101.0, 102.5, 104.0, 105.5, 107.0], index=quarters)
    gdp_def = pd.Series([98.0, 98.8, 99.4, 100.0, 100.5, 101.0, 101.4, 102.0, 102.8, 103.5, 104.2, 105.0], index=quarters)
    return nulc, rlpr, hicp, gdp_def


# ---------------------------------------------------------------------------
# 1. Consumer vs. Producer Real Wages & Exact RULC Identity
# ---------------------------------------------------------------------------


def test_real_wages_rebasing_and_exact_rulc_identity():
    nulc, rlpr, hicp, gdp_def = _sample_quarterly_inputs()
    panel = compute_wages_productivity_panel(
        nulc_idx=nulc,
        rlpr_idx=rlpr,
        hicp_q_idx=hicp,
        gdp_def_idx=gdp_def,
        base_quarter="2019-Q4",
    )

    # All rebased series must equal 100.0 at base_quarter
    for col in ("w_nom_idx", "prod_real_idx", "w_real_consumer", "w_real_producer", "rulc_idx"):
        assert pytest.approx(panel.loc["2019-Q4", col], abs=1e-9) == 100.0
    assert pytest.approx(panel.loc["2019-Q4", "real_wage_prod_gap"], abs=1e-9) == 0.0

    # Exact identity across all quarters: rulc_idx == (w_real_producer / prod_real_idx) * 100
    expected_rulc = (panel["w_real_producer"] / panel["prod_real_idx"]) * 100.0
    max_diff = float((panel["rulc_idx"] - expected_rulc).abs().max())
    assert max_diff < 1e-9

    # Terms-of-trade wedge equals producer minus consumer real wage
    assert pytest.approx(
        float((panel["tot_wedge"] - (panel["w_real_producer"] - panel["w_real_consumer"])).abs().max()),
        abs=1e-9,
    ) == 0.0


# ---------------------------------------------------------------------------
# 2. Exact ULC Log-Growth Decomposition, Wage Drift & Monthly->Quarterly HICP
# ---------------------------------------------------------------------------


def test_ulc_log_growth_decomposition_exact():
    nulc, rlpr, hicp, gdp_def = _sample_quarterly_inputs()
    panel = compute_wages_productivity_panel(nulc, rlpr, hicp, gdp_def, base_quarter="2019-Q4")
    valid = panel.dropna(subset=["nulc_log_yoy", "comp_log_yoy", "prod_log_yoy"])
    assert len(valid) == 8

    # Δln(NULC) == Δln(Comp) - Δln(Prod) identically (< 1e-9)
    max_resid = float((valid["nulc_log_yoy"] - (valid["comp_log_yoy"] - valid["prod_log_yoy"])).abs().max())
    assert max_resid < 1e-9
    assert float(valid["ulc_log_resid"].abs().max()) < 1e-9


def test_monthly_hicp_aggregation_and_wage_drift():
    monthly = pd.DataFrame(
        {
            "time": ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"],
            "value": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
        }
    )
    q = aggregate_monthly_hicp_to_quarterly(monthly)
    assert list(q.index) == ["2024-Q1", "2024-Q2"]
    assert pytest.approx(q.loc["2024-Q1"], abs=1e-9) == 101.0
    assert pytest.approx(q.loc["2024-Q2"], abs=1e-9) == 104.0

    realized = pd.Series([4.5, 4.1], index=["2024-Q3", "2024-Q4"])
    negotiated = pd.Series([5.4, 4.1], index=["2024-Q3", "2024-Q4"])
    drift = compute_wage_drift(realized, negotiated)
    assert pytest.approx(drift.loc["2024-Q3", "wage_drift_pp"], abs=1e-9) == -0.9
    assert pytest.approx(drift.loc["2024-Q4", "wage_drift_pp"], abs=1e-9) == 0.0


# ---------------------------------------------------------------------------
# 3. Graceful Fallbacks for Non-EA Countries & Provider Timeouts
# ---------------------------------------------------------------------------


def test_ecb_inw_and_ewt_graceful_for_single_country_and_timeout(monkeypatch):
    # Non-EA countries return clean N/A without network call
    r_de = fetch_ecb_negotiated_wages("DE")
    assert r_de.status == "N/A"
    assert r_de.data.empty

    r_fr_ewt = fetch_ecb_wage_tracker("FR")
    assert r_fr_ewt.status == "N/A"
    assert r_fr_ewt.data.empty

    # Network timeout on EA returns Error cleanly without raising
    def _timeout(*args, **kwargs):
        raise requests.exceptions.Timeout("ECB timed out")

    monkeypatch.setattr(requests, "get", _timeout)
    r_ea = fetch_ecb_negotiated_wages("EA")
    assert r_ea.status == "Error"
    assert "timed out" in (r_ea.error or "")

    r_ea_ewt = fetch_ecb_wage_tracker("EA")
    assert r_ea_ewt.status == "Error"


def test_macro_overview_safe_provider_call_and_rate_move_date():
    def _boom():
        raise TimeoutError("Simulated FRED timeout")

    res = _safe_provider_call(_boom, "FRED")
    assert res.status == "Error"
    assert "Simulated FRED timeout" in (res.error or "")
    assert res.data.empty

    s = pd.Series(
        [3.50, 3.50, 3.25, 3.25, 3.25],
        index=pd.to_datetime(["2024-09-17", "2024-09-18", "2024-10-23", "2024-10-24", "2024-10-25"]),
    )
    assert _last_rate_move_date(s) == "2024-10-23"


# ---------------------------------------------------------------------------
# 4. Cumulative Real-Wage Gains/Losses & Exact Identity + Annual-Wage Scaling
# ---------------------------------------------------------------------------


def test_cumulative_real_wage_identity_and_annual_scaling():
    # Anchor quarter (2021-Q4) + 4 subsequent quarters with constant -4.0 index-pt total gap
    # (-2.5 domestic + -1.5 terms-of-trade = -4.0 total each quarter)
    quarters = ["2021-Q4", "2022-Q1", "2022-Q2", "2022-Q3", "2022-Q4"]
    panel = pd.DataFrame(
        {
            "quarter": quarters,
            "prod_real_idx": [100.0, 100.0, 100.0, 100.0, 100.0],
            "w_real_producer": [100.0, 97.5, 97.5, 97.5, 97.5],
            "w_real_consumer": [100.0, 96.0, 96.0, 96.0, 96.0],
        },
        index=quarters,
    )
    cum = compute_cumulative_real_wage_gaps(panel, cum_start_quarter="2021-Q4")

    # Anchor starts at 0.0
    assert pytest.approx(cum.loc["2021-Q4", "cum_consumer_total_pct"], abs=1e-9) == 0.0

    # Exact identity across every quarter: Total == Domestic + Terms-of-Trade (< 1e-9)
    max_id_err = float(
        (cum["cum_consumer_total_pct"] - (cum["cum_domestic_pct"] + cum["cum_tot_pct"])).abs().max()
    )
    assert max_id_err < 1e-9

    # Exact months-of-pay conversion
    max_mo_err = float((cum["equiv_months_pay"] - cum["cum_consumer_total_pct"] * 0.12).abs().max())
    assert max_mo_err < 1e-9

    # Annual-wage scaling sanity check: -4.0 pts/quarter over 4 quarters == -4.0% of 1 annual wage (-0.48 months)
    assert pytest.approx(cum.loc["2022-Q4", "cum_consumer_total_pct"], abs=1e-9) == -4.0
    assert pytest.approx(cum.loc["2022-Q4", "cum_domestic_pct"], abs=1e-9) == -2.5
    assert pytest.approx(cum.loc["2022-Q4", "cum_tot_pct"], abs=1e-9) == -1.5
    assert pytest.approx(cum.loc["2022-Q4", "equiv_months_pay"], abs=1e-9) == -0.48


# ---------------------------------------------------------------------------
# 5. Log-STL Seasonal Adjustment & Chain Extension
# ---------------------------------------------------------------------------


def test_log_stl_seasonal_adjustment_reduces_variance_and_handles_short_series():
    # 72 months (6 years): smooth log-linear trend + strong 12-month multiplicative seasonality
    dates = pd.date_range("2018-01-01", periods=72, freq="MS")
    t = np.arange(72, dtype=float)
    trend = 100.0 * np.exp(0.0025 * t)
    seasonal_factor = np.exp(0.03 * np.sin(2.0 * np.pi * t / 12.0))
    observed = trend * seasonal_factor

    raw_df = pd.DataFrame({"time": dates.strftime("%Y-%m"), "value": observed})
    sa_df, method = seasonally_adjust_monthly_hicp(raw_df)
    assert "Log-STL" in method
    assert len(sa_df) == 72

    # Measure seasonal deviation from true log-trend before vs. after STL
    raw_var = float(np.var(np.log(observed) - np.log(trend)))
    sa_var = float(np.var(np.log(sa_df["value"].to_numpy()) - np.log(trend)))
    assert sa_var < 0.10 * raw_var  # >90% seasonal variance reduction

    # Underlying trend preserved (endpoint within 0.5%)
    assert pytest.approx(sa_df["value"].iloc[-1], rel=0.005) == trend[-1]

    # Short series (<24 months) handled gracefully without crashing
    short_df = raw_df.iloc[:12].copy()
    short_sa, short_method = seasonally_adjust_monthly_hicp(short_df)
    assert len(short_sa) == 12
    assert "Raw NSA" in short_method

    # ECB SA HICP returns N/A for non-EA member state
    r_de = fetch_ecb_sa_hicp_monthly("DE")
    assert r_de.status == "N/A"

    # Chain extension preserves primary level and appends scaled extension months
    p_df = pd.DataFrame({"time": ["2025-11", "2025-12"], "value": [129.0, 130.0]})
    e_df = pd.DataFrame({"time": ["2025-11", "2025-12", "2026-01"], "value": [99.0, 100.0, 102.0]})
    comb, ext = chain_extend_sa_hicp(p_df, e_df)
    assert ext is True
    assert list(comb["time"]) == ["2025-11", "2025-12", "2026-01"]
    assert pytest.approx(comb.loc[2, "value"], abs=1e-9) == 132.6


# ---------------------------------------------------------------------------
# 6. GDP Deflator Overlay, Real ULC Growth Gap & Chart 2 Window Sync
# ---------------------------------------------------------------------------


def test_gdp_deflator_overlay_rulc_gap_and_window_sync():
    nulc, rlpr, hicp, gdp_def = _sample_quarterly_inputs()
    panel = compute_wages_productivity_panel(nulc, rlpr, hicp, gdp_def, base_quarter="2019-Q4")
    valid = panel.dropna(subset=["nulc_yoy", "gdp_deflator_yoy", "nulc_log_yoy", "gdp_deflator_log_yoy"])
    assert len(valid) == 8

    # Verify gdp_deflator_yoy and gdp_deflator_log_yoy formulas match nulc conventions
    expected_def_yoy = (panel["gdp_def_raw"] / panel["gdp_def_raw"].shift(4) - 1.0) * 100.0
    expected_def_log = 100.0 * np.log(panel["gdp_def_raw"] / panel["gdp_def_raw"].shift(4))
    assert float((valid["gdp_deflator_yoy"] - expected_def_yoy.loc[valid.index]).abs().max()) < 1e-9
    assert float((valid["gdp_deflator_log_yoy"] - expected_def_log.loc[valid.index]).abs().max()) < 1e-9

    # Exact Real ULC growth gap identities (< 1e-9)
    assert float((valid["rulc_growth_pp"] - (valid["nulc_yoy"] - valid["gdp_deflator_yoy"])).abs().max()) < 1e-9
    assert float((valid["rulc_log_growth_pp"] - (valid["nulc_log_yoy"] - valid["gdp_deflator_log_yoy"])).abs().max()) < 1e-9

    # Chart 2 quarter index matches Chart 1B start/end quarters when synced
    cum = compute_cumulative_real_wage_gaps(panel, cum_start_quarter="2020-Q2")
    cum = cum[cum["quarter"] <= "2021-Q3"]
    ulc_synced = slice_ulc_chart_window(panel, cum_start_quarter="2020-Q2", end_quarter="2021-Q3", sync_with_cum=True)
    assert list(ulc_synced["quarter"]) == list(cum["quarter"])
    assert ulc_synced["quarter"].iloc[0] == "2020-Q2"
    assert ulc_synced["quarter"].iloc[-1] == "2021-Q3"

    # Expanding to full window restores fallback_start_quarter
    ulc_full = slice_ulc_chart_window(
        panel,
        cum_start_quarter="2020-Q2",
        end_quarter="2021-Q3",
        sync_with_cum=False,
        fallback_start_quarter="2019-Q1",
    )
    assert ulc_full["quarter"].iloc[0] == "2019-Q1"
    assert ulc_full["quarter"].iloc[-1] == "2021-Q3"
