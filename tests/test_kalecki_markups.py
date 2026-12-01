"""Unit tests for Kaleckian markups & sellers' inflation calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalecki_markups import (
    classify_nace_group,
    compute_a64_markups,
    compute_kaleckian_counterfactual,
    compute_s11_markups,
    compute_total_ex_real_estate,
    select_currency_unit,
)


def _sample_a64_long() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic Eurostat-like long DataFrames for nama_10_a64 and nama_10_a64_e."""
    rows_a64 = []
    rows_emp = []

    # Clean manufacturing sector C20 across 2019–2022 with rising intermediate costs and markup
    c20_data = [
        (2019, 1000.0, 600.0, 400.0, 200.0, 140.0, 50.0, 10.0, 100.0, 95.0),
        (2020, 980.0, 590.0, 390.0, 205.0, 125.0, 50.0, 10.0, 98.0, 93.0),
        (2021, 1150.0, 710.0, 440.0, 210.0, 170.0, 50.0, 10.0, 99.0, 94.0),
        (2022, 1380.0, 880.0, 500.0, 220.0, 218.0, 52.0, 10.0, 100.0, 95.0),
    ]
    for yr, p1, p2, b1g, d1, b2n, p51c, tax, emp, sal in c20_data:
        for item, val in [
            ("P1", p1), ("P2", p2), ("B1G", b1g), ("D1", d1),
            ("B2A3N", b2n), ("P51C", p51c), ("D29X39", tax),
        ]:
            rows_a64.append(
                {
                    "geo": "DE", "nace_r2": "C20",
                    "nace_r2_label": "Manufacture of chemicals",
                    "time": str(yr), "na_item": item, "value": val,
                }
            )
        rows_emp.append({"geo": "DE", "nace_r2": "C20", "time": str(yr), "na_item": "EMP_DC", "value": emp})
        rows_emp.append({"geo": "DE", "nace_r2": "C20", "time": str(yr), "na_item": "SAL_DC", "value": sal})

    # Real Estate sector L68 (should trigger flag_real_estate)
    for yr in (2019, 2022):
        for item, val in [
            ("P1", 500.0), ("P2", 100.0), ("B1G", 400.0), ("D1", 30.0),
            ("B2A3N", 250.0), ("P51C", 110.0), ("D29X39", 10.0),
        ]:
            rows_a64.append(
                {
                    "geo": "DE", "nace_r2": "L68",
                    "nace_r2_label": "Real estate activities",
                    "time": str(yr), "na_item": item, "value": val,
                }
            )
        rows_emp.append({"geo": "DE", "nace_r2": "L68", "time": str(yr), "na_item": "EMP_DC", "value": 20.0})
        rows_emp.append({"geo": "DE", "nace_r2": "L68", "time": str(yr), "na_item": "SAL_DC", "value": 15.0})

    # TOTAL = C20 + L68 for 2019 and 2022
    for yr, (p1, p2, b1g, d1, b2n, p51c, tax, emp, sal) in [
        (2019, (1500.0, 700.0, 800.0, 230.0, 390.0, 160.0, 20.0, 120.0, 110.0)),
        (2022, (1880.0, 980.0, 900.0, 250.0, 468.0, 162.0, 20.0, 120.0, 110.0)),
    ]:
        for item, val in [
            ("P1", p1), ("P2", p2), ("B1G", b1g), ("D1", d1),
            ("B2A3N", b2n), ("P51C", p51c), ("D29X39", tax),
        ]:
            rows_a64.append(
                {
                    "geo": "DE", "nace_r2": "TOTAL",
                    "nace_r2_label": "Total - all NACE activities",
                    "time": str(yr), "na_item": item, "value": val,
                }
            )
        rows_emp.append({"geo": "DE", "nace_r2": "TOTAL", "time": str(yr), "na_item": "EMP_DC", "value": emp})
        rows_emp.append({"geo": "DE", "nace_r2": "TOTAL", "time": str(yr), "na_item": "SAL_DC", "value": sal})

    return pd.DataFrame(rows_a64), pd.DataFrame(rows_emp)


def _sample_s11_long() -> pd.DataFrame:
    """Build synthetic long-format nasa_10_nf_tr S11 data with RECV/PAID direct codes."""
    rows = []
    # (year, P1, P2, D1, B2A3G, D29, D39)
    series = [
        (2019, 5000.0, 3000.0, 1200.0, 780.0, 40.0, 20.0),
        (2020, 4800.0, 2900.0, 1180.0, 710.0, 40.0, 30.0),
        (2021, 5500.0, 3400.0, 1250.0, 840.0, 45.0, 35.0),
        (2022, 6400.0, 4100.0, 1320.0, 960.0, 50.0, 30.0),
        (2023, 6600.0, 4150.0, 1400.0, 1020.0, 55.0, 25.0),
    ]
    for yr, p1, p2, d1, b2g, d29, d39 in series:
        rows.extend(
            [
                {"geo": "DE", "time": str(yr), "direct": "RECV", "na_item": "P1", "value": p1},
                {"geo": "DE", "time": str(yr), "direct": "PAID", "na_item": "P2", "value": p2},
                {"geo": "DE", "time": str(yr), "direct": "PAID", "na_item": "D1", "value": d1},
                {"geo": "DE", "time": str(yr), "direct": "PAID", "na_item": "B2A3G", "value": b2g},
                {"geo": "DE", "time": str(yr), "direct": "RECV", "na_item": "B2A3G", "value": b2g},
                {"geo": "DE", "time": str(yr), "direct": "PAID", "na_item": "D29", "value": d29},
                {"geo": "DE", "time": str(yr), "direct": "RECV", "na_item": "D39", "value": d39},
            ]
        )
    return pd.DataFrame(rows)


def test_s11_kaleckian_identity_and_decomposition_exact():
    """Assert exact Kaleckian identity and additive decomposition within 1e-9 on S11."""
    s11_raw = _sample_s11_long()
    s11 = compute_s11_markups(s11_raw)
    cf = compute_kaleckian_counterfactual(
        s11,
        base_year=2019,
        m_col="m_corp_s11",
        d1_col="D1",
        b2_col="B2G",
        p2_col="P2",
        group_cols=("geo",),
    )

    valid = cf.dropna(subset=["h_actual", "h_identity", "delta_h_total", "delta_h_cost_ratio", "delta_h_markup"])
    assert len(valid) == 5

    # 1. Exact Kaleckian identity: max(|h_actual - h_identity|) < 1e-9
    max_id_err = (valid["h_actual"] - valid["h_identity"]).abs().max()
    assert max_id_err < 1e-9

    # 2. Exact additive decomposition: delta_h_total == delta_h_cost_ratio + delta_h_markup
    max_decomp_err = (
        valid["delta_h_total"] - (valid["delta_h_cost_ratio"] + valid["delta_h_markup"])
    ).abs().max()
    assert max_decomp_err < 1e-9

    # Base year deltas must be identically 0
    base = valid[valid["year"] == 2019].iloc[0]
    assert abs(base["delta_h_total"]) < 1e-12
    assert abs(base["delta_h_cost_ratio"]) < 1e-12
    assert abs(base["delta_h_markup"]) < 1e-12


def test_a64_kaleckian_identity_and_decomposition_exact():
    """Assert exact Kaleckian identity and decomposition on self-employment-adjusted A*64."""
    a64_raw, emp_raw = _sample_a64_long()
    a64 = compute_a64_markups(a64_raw, emp_raw)

    # Zero accounting identity residual on synthetic balanced rows
    assert (a64["identity_residual_pct"] < 1e-12).all()
    assert not a64["flag_identity_residual"].any()

    cf = compute_kaleckian_counterfactual(
        a64,
        base_year=2019,
        m_col="m_gross_adj",
        d1_col="D1_adj",
        b2_col="B2G_adj",
        p2_col="P2",
        group_cols=("geo", "nace_r2"),
    )
    valid = cf.dropna(subset=["h_actual", "h_identity", "delta_h_total", "delta_h_cost_ratio", "delta_h_markup"])
    assert len(valid) >= 6

    assert (valid["h_actual"] - valid["h_identity"]).abs().max() < 1e-9
    assert (
        valid["delta_h_total"] - (valid["delta_h_cost_ratio"] + valid["delta_h_markup"])
    ).abs().max() < 1e-9


def test_total_ex_real_estate_matches_clean_sector():
    """TOTAL minus L68 should exactly recover C20 in our 2-sector synthetic economy."""
    a64_raw, emp_raw = _sample_a64_long()
    a64 = compute_a64_markups(a64_raw, emp_raw)
    ex_re = compute_total_ex_real_estate(a64)

    assert len(ex_re) == 2
    c20_2022 = a64[(a64["nace_r2"] == "C20") & (a64["year"] == 2022)].iloc[0]
    ex_2022 = ex_re[ex_re["year"] == 2022].iloc[0]
    assert abs(ex_2022["m_gross_adj"] - c20_2022["m_gross_adj"]) < 1e-12


def test_graceful_handling_missing_b2a3n_p51c_and_zero_sal_dc():
    """Verify missing B2A3N/P51C, SAL_DC == 0, low employee share, negative B2G_adj,
    real estate, and identity residuals > 1% are flagged cleanly without crashing.
    """
    a64_edge = pd.DataFrame(
        [
            # Sector A01: SAL_DC == 0 and missing B2A3N/P51C (derives B2A3G from B1G - D1 - D29X39)
            {
                "geo": "DE", "nace_r2": "A01", "year": 2022,
                "P1": 200.0, "P2": 100.0, "B1G": 100.0, "D1": 10.0,
                "D29X39": 0.0, "B2A3N": np.nan, "P51C": np.nan,
            },
            # Sector A02: low employee share (10%) causing negative B2G_adj after imputation
            {
                "geo": "DE", "nace_r2": "A02", "year": 2022,
                "P1": 200.0, "P2": 100.0, "B1G": 100.0, "D1": 20.0,
                "D29X39": 0.0, "B2A3N": 60.0, "P51C": 20.0,
            },
            # Sector L68: Real estate + deliberate 5% accounting residual
            {
                "geo": "DE", "nace_r2": "L68", "year": 2022,
                "P1": 500.0, "P2": 100.0, "B1G": 400.0, "D1": 20.0,
                "D29X39": 5.0, "B2A3N": 250.0, "P51C": 100.0,  # sum = 475 -> 5% residual
            },
        ]
    )
    emp_edge = pd.DataFrame(
        [
            {"geo": "DE", "nace_r2": "A01", "year": 2022, "EMP_DC": 50.0, "SAL_DC": 0.0},
            {"geo": "DE", "nace_r2": "A02", "year": 2022, "EMP_DC": 100.0, "SAL_DC": 10.0},
            {"geo": "DE", "nace_r2": "L68", "year": 2022, "EMP_DC": 20.0, "SAL_DC": 15.0},
        ]
    )

    out = compute_a64_markups(a64_edge, emp_edge).set_index("nace_r2")

    # No rows silently dropped
    assert set(out.index) == {"A01", "A02", "L68"}

    # A01: SAL_DC == 0 handled without ZeroDivisionError; B2A3G derived from B1G - D1 - D29X39 = 90
    assert out.loc["A01", "B2A3G"] == pytest.approx(90.0)
    assert np.isnan(out.loc["A01", "m_net_unadj"])
    assert np.isnan(out.loc["A01", "D1_adj"])
    assert np.isnan(out.loc["A01", "m_gross_adj"])
    assert bool(out.loc["A01", "flag_low_sal_share"]) is True

    # A02: emp_share_sal = 0.1 < 0.2, D1_adj = 200 -> B2G_adj = 80 - 180 = -100 <= 0
    assert bool(out.loc["A02", "flag_low_sal_share"]) is True
    assert bool(out.loc["A02", "flag_neg_b2g_adj"]) is True
    assert out.loc["A02", "B2G_adj"] == pytest.approx(-100.0)

    # L68: real estate flagged and 5% residual flagged
    assert bool(out.loc["L68", "flag_real_estate"]) is True
    assert bool(out.loc["L68", "flag_identity_residual"]) is True
    assert out.loc["L68", "identity_residual_pct"] == pytest.approx(0.05)


def test_currency_unit_and_sector_classification():
    """Eurozone uses CP_MEUR; non-Eurozone uses CP_MNAC; broad sector groups map cleanly."""
    assert select_currency_unit("EA20") == "CP_MEUR"
    assert select_currency_unit("DE") == "CP_MEUR"
    assert select_currency_unit("PL") == "CP_MNAC"
    assert select_currency_unit("SE") == "CP_MNAC"

    assert classify_nace_group("D35") == "Upstream Energy & Materials"
    assert classify_nace_group("C19") == "Upstream Energy & Materials"
    assert classify_nace_group("C28") == "Manufacturing"
    assert classify_nace_group("G46") == "Distribution & Transport"
    assert classify_nace_group("H50") == "Distribution & Transport"
    assert classify_nace_group("J62_J63") == "Services"
