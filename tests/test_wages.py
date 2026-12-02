"""Unit tests for Wages & Productivity calculations, ECB fallbacks, and Macro Overview resilience."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from views.macro import _last_rate_move_date, _safe_provider_call
from wages_analysis import (
    aggregate_monthly_hicp_to_quarterly,
    compute_wage_drift,
    compute_wages_productivity_panel,
)
from wages_data import (
    fetch_ecb_negotiated_wages,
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
