"""Unit tests for Kaleckian markups & sellers' inflation calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalecki_markups import (
    BASELINE_AVG_2015_2019,
    classify_nace_group,
    compute_a64_coverage_audit,
    compute_a64_markups,
    compute_kaleckian_counterfactual,
    compute_market_economy_aggregate,
    compute_s11_markups,
    compute_sectoral_shifts,
    compute_total_ex_real_estate,
    interpolate_counterfactual_crossovers,
    select_currency_unit,
)


def _sample_a64_long() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic Eurostat-like long DataFrames for nama_10_a64 and nama_10_a64_e."""
    rows_a64 = []
    rows_emp = []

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
    """Build synthetic long-format nasa_10_nf_tr S11 data spanning 2015–2023."""
    rows = []
    # (year, P1, P2, D1, B2A3G, D29, D39)
    series = [
        (2015, 4200.0, 2500.0, 1020.0, 660.0, 35.0, 15.0),
        (2016, 4400.0, 2600.0, 1060.0, 720.0, 36.0, 16.0),
        (2017, 4650.0, 2780.0, 1100.0, 750.0, 38.0, 18.0),
        (2018, 4850.0, 2910.0, 1150.0, 770.0, 39.0, 19.0),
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
    s11 = compute_s11_markups(_sample_s11_long())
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
    assert len(valid) == 9
    assert (valid["h_actual"] - valid["h_identity"]).abs().max() < 1e-9
    assert (
        valid["delta_h_total"] - (valid["delta_h_cost_ratio"] + valid["delta_h_markup"])
    ).abs().max() < 1e-9

    base = valid[valid["year"] == 2019].iloc[0]
    assert abs(base["delta_h_total"]) < 1e-12
    assert abs(base["delta_h_cost_ratio"]) < 1e-12
    assert abs(base["delta_h_markup"]) < 1e-12


def test_pooled_2015_2019_average_baseline_exact_identities():
    """Verify pooled-flow 2015–2019 Average baseline satisfies both Kaleckian identities to 1e-9."""
    s11 = compute_s11_markups(_sample_s11_long())
    cf = compute_kaleckian_counterfactual(
        s11,
        base_year=BASELINE_AVG_2015_2019,
        m_col="m_corp_s11",
        d1_col="D1",
        b2_col="B2G",
        p2_col="P2",
        group_cols=("geo",),
    )

    # Verify pooled flow math directly
    pool = s11[s11["year"].between(2015, 2019)]
    expected_m_base = pool["B2G"].sum() / (pool["D1"].sum() + pool["P2"].sum())
    expected_h_base = pool["B2G"].sum() / (pool["D1"].sum() + pool["B2G"].sum())

    assert cf["m_base"].iloc[0] == pytest.approx(expected_m_base, abs=1e-12)
    assert cf["h_actual_base"].iloc[0] == pytest.approx(expected_h_base, abs=1e-12)

    # Required assertions: |h_base - h_base_identity| < 1e-9 and exact additive decomposition
    assert (cf["h_actual_base"] - cf["h_base_identity"]).abs().max() < 1e-9
    assert (cf["h_actual"] - cf["h_identity"]).abs().max() < 1e-9
    assert (
        cf["delta_h_total"] - (cf["delta_h_cost_ratio"] + cf["delta_h_markup"])
    ).abs().max() < 1e-9


def test_a64_kaleckian_identity_and_decomposition_exact():
    """Assert exact Kaleckian identity and decomposition on self-employment-adjusted A*64."""
    a64_raw, emp_raw = _sample_a64_long()
    a64 = compute_a64_markups(a64_raw, emp_raw)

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


def test_crossover_interpolation_zero_single_and_multiple_crossings():
    """Test Chart 2 crossover-interpolation helper on 0, 1, and 3 crossings."""
    # Case 1: Zero crossings (always h_actual > h_const_m)
    df_zero = pd.DataFrame(
        {"year": [2019, 2020, 2021], "h_actual": [0.40, 0.42, 0.43], "h_const_m": [0.39, 0.40, 0.41]}
    )
    out0 = interpolate_counterfactual_crossovers(df_zero)
    assert len(out0) == 3
    assert not out0["is_crossover"].any()
    assert (out0["y_exp_upper"] == out0["h_actual"]).all()
    assert (out0["y_comp_lower"] == out0["h_const_m"]).all()

    # Case 2: Single crossing halfway between 2020 (+0.02) and 2021 (-0.02) -> x=2020.5, y=0.40
    df_one = pd.DataFrame(
        {"year": [2020, 2021], "h_actual": [0.42, 0.38], "h_const_m": [0.40, 0.40]}
    )
    out1 = interpolate_counterfactual_crossovers(df_one)
    assert len(out1) == 3
    cross1 = out1[out1["is_crossover"]].iloc[0]
    assert cross1["year"] == pytest.approx(2020.5, abs=1e-12)
    assert cross1["h_actual"] == pytest.approx(0.40, abs=1e-12)
    assert abs(cross1["h_actual"] - cross1["h_const_m"]) < 1e-12
    assert out1["year"].is_monotonic_increasing

    # Case 3: Multiple crossings (+ -> - -> + -> -): 3 crossings
    df_multi = pd.DataFrame(
        {
            "year": [2021, 2022, 2023, 2024],
            "h_actual": [0.41, 0.39, 0.42, 0.38],
            "h_const_m": [0.40, 0.40, 0.40, 0.40],
        }
    )
    out3 = interpolate_counterfactual_crossovers(df_multi)
    crosses = out3[out3["is_crossover"]]
    assert len(crosses) == 3
    assert (crosses["h_actual"] - crosses["h_const_m"]).abs().max() < 1e-12
    assert out3["year"].is_monotonic_increasing
    assert (out3["y_exp_upper"] >= out3["h_const_m"]).all()
    assert (out3["y_comp_lower"] <= out3["h_const_m"]).all()


def test_market_economy_no_double_counting_and_weighted_cost_shares_sum_to_one():
    """Verify Market Economy subtraction avoids parent/child double-counting and
    size-weighted cost shares sum to 1.0 across clean leaf sectors.
    """
    # Economy = C20 (market) + G46 (market) + K64 (finance) + L68 (real estate) + O84+P85+Q86+Q87_Q88 (O-Q) + T
    def _row(code, yr, p1, p2, d1, b2g, emp, sal):
        return {
            "geo": "DE", "nace_r2": code, "nace_label": code, "year": yr,
            "P1": p1, "P2": p2, "B1G": p1 - p2, "D1": d1,
            "B2A3G": b2g, "B2A3N": b2g * 0.7, "P51C": b2g * 0.3, "D29X39": 0.0,
            "EMP_DC": emp, "SAL_DC": sal,
        }

    records = []
    for yr, c20_b2, g46_b2 in [(2019, 150.0, 100.0), (2022, 210.0, 130.0)]:
        c20 = _row("C20", yr, 600.0 + c20_b2, 400.0, 200.0, c20_b2, 50.0, 48.0)
        g46 = _row("G46", yr, 450.0 + g46_b2, 300.0, 150.0, g46_b2, 40.0, 36.0)
        k64 = _row("K64", yr, 200.0, 80.0, 70.0, 50.0, 15.0, 14.0)
        k_agg = _row("K", yr, 200.0, 80.0, 70.0, 50.0, 15.0, 14.0)
        l68 = _row("L68", yr, 300.0, 60.0, 20.0, 220.0, 10.0, 8.0)
        l_agg = _row("L", yr, 300.0, 60.0, 20.0, 220.0, 10.0, 8.0)
        o84 = _row("O84", yr, 150.0, 50.0, 80.0, 20.0, 20.0, 20.0)
        p85 = _row("P85", yr, 100.0, 30.0, 60.0, 10.0, 15.0, 15.0)
        q86 = _row("Q86", yr, 120.0, 40.0, 65.0, 15.0, 18.0, 16.0)
        q87 = _row("Q87_Q88", yr, 80.0, 20.0, 50.0, 10.0, 12.0, 12.0)
        # Parent aggregate O-Q == O84 + P85 + Q86 + Q87_Q88 (must NOT be double-subtracted!)
        oq_agg = _row("O-Q", yr, 450.0, 140.0, 255.0, 55.0, 65.0, 63.0)
        t_row = _row("T", yr, 20.0, 0.0, 20.0, 0.0, 5.0, 5.0)

        # True TOTAL = C20 + G46 + K64 + L68 + O-Q + T
        leaves = [c20, g46, k64, l68, o84, p85, q86, q87, t_row]
        tot = _row(
            "TOTAL", yr,
            sum(r["P1"] for r in leaves),
            sum(r["P2"] for r in leaves),
            sum(r["D1"] for r in leaves),
            sum(r["B2A3G"] for r in leaves),
            sum(r["EMP_DC"] for r in leaves),
            sum(r["SAL_DC"] for r in leaves),
        )
        records.extend([tot, c20, g46, k64, k_agg, l68, l_agg, o84, p85, q86, q87, oq_agg, t_row])

    full_df = pd.DataFrame(records)
    a64 = compute_a64_markups(
        full_df[["geo", "nace_r2", "nace_label", "year", "P1", "P2", "B1G", "D1", "B2A3G", "B2A3N", "P51C", "D29X39"]],
        full_df[["geo", "nace_r2", "year", "EMP_DC", "SAL_DC"]],
    )

    # Market economy (includes C20 + G46 + K64)
    mk = compute_market_economy_aggregate(a64, exclude_finance=False)
    mk_22 = mk[mk["year"] == 2022].iloc[0]
    assert mk_22["P2"] == pytest.approx(400.0 + 300.0 + 80.0, abs=1e-9)
    assert mk_22["D1"] == pytest.approx(200.0 + 150.0 + 70.0, abs=1e-9)
    assert mk_22["B2A3G"] == pytest.approx(210.0 + 130.0 + 50.0, abs=1e-9)

    # Non-financial market economy (only C20 + G46)
    mk_nf = compute_market_economy_aggregate(a64, exclude_finance=True)
    mk_nf_22 = mk_nf[mk_nf["year"] == 2022].iloc[0]
    assert mk_nf_22["P2"] == pytest.approx(700.0, abs=1e-9)
    assert mk_nf_22["D1"] == pytest.approx(350.0, abs=1e-9)
    assert mk_nf_22["B2A3G"] == pytest.approx(340.0, abs=1e-9)

    # Fallback test: drop O-Q parent row and confirm child sum gives identical result
    a64_no_oq = a64[a64["nace_r2"] != "O-Q"]
    mk_fb = compute_market_economy_aggregate(a64_no_oq, exclude_finance=True)
    assert mk_fb[mk_fb["year"] == 2022].iloc[0]["P2"] == pytest.approx(700.0, abs=1e-9)

    # Size-weighted sectoral contributions: cost_share sums to 1.0 across included leaf sectors
    shifts = compute_sectoral_shifts(
        a64_markups_df=a64,
        base_year=2019,
        end_year=2022,
        use_adjusted=True,
        exclude_flagged=True,
        market_economy_only=True,
        exclude_finance=True,
        sector_preset="All Clean Sectors",
    )
    assert set(shifts["nace_r2"]) == {"C20", "G46"}
    assert shifts["cost_share"].sum() == pytest.approx(1.0, abs=1e-12)
    assert (
        shifts["weighted_contrib_pp"] - (shifts["delta_m_pp"] * shifts["cost_share"])
    ).abs().max() < 1e-12


def test_graceful_handling_missing_b2a3n_p51c_and_zero_sal_dc():
    """Verify missing B2A3N/P51C, SAL_DC == 0, low employee share, negative B2G_adj,
    real estate, and identity residuals > 1% are flagged cleanly without crashing.
    """
    a64_edge = pd.DataFrame(
        [
            {
                "geo": "DE", "nace_r2": "A01", "year": 2022,
                "P1": 200.0, "P2": 100.0, "B1G": 100.0, "D1": 10.0,
                "D29X39": 0.0, "B2A3N": np.nan, "P51C": np.nan,
            },
            {
                "geo": "DE", "nace_r2": "A02", "year": 2022,
                "P1": 200.0, "P2": 100.0, "B1G": 100.0, "D1": 20.0,
                "D29X39": 0.0, "B2A3N": 60.0, "P51C": 20.0,
            },
            {
                "geo": "DE", "nace_r2": "L68", "year": 2022,
                "P1": 500.0, "P2": 100.0, "B1G": 400.0, "D1": 20.0,
                "D29X39": 5.0, "B2A3N": 250.0, "P51C": 100.0,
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
    assert set(out.index) == {"A01", "A02", "L68"}
    assert out.loc["A01", "B2A3G"] == pytest.approx(90.0)
    assert np.isnan(out.loc["A01", "m_net_unadj"])
    assert np.isnan(out.loc["A01", "D1_adj"])
    assert np.isnan(out.loc["A01", "m_gross_adj"])
    assert bool(out.loc["A01", "flag_low_sal_share"]) is True
    assert bool(out.loc["A02", "flag_neg_b2g_adj"]) is True
    assert bool(out.loc["L68", "flag_real_estate"]) is True
    assert bool(out.loc["L68", "flag_identity_residual"]) is True
    assert out.loc["L68", "identity_residual_pct"] == pytest.approx(0.05)


def test_a64_coverage_audit_detects_provisional_latest_year():
    """Coverage audit flags provisional year with few leaf sectors and points to latest full year."""
    rows = []
    for yr, sectors in [(2019, ["B", "C19", "C20", "C24", "D35"]), (2024, ["B", "C19", "C20", "C24", "D35"]), (2025, ["B"])]:
        for s in sectors:
            rows.append(
                {
                    "geo": "DE", "nace_r2": s, "year": yr,
                    "P1": 100.0, "P2": 50.0, "B1G": 50.0, "D1": 30.0,
                    "B2A3G": 20.0, "D29X39": 0.0,
                }
            )
    a64 = compute_a64_markups(pd.DataFrame(rows), pd.DataFrame())
    aud25 = compute_a64_coverage_audit(a64, end_year=2025, reference_year=2019)
    assert aud25["is_incomplete"] is True
    assert aud25["end_year_leaf_count"] == 1
    assert aud25["ref_year_leaf_count"] == 5
    assert aud25["latest_full_year"] == 2024

    aud24 = compute_a64_coverage_audit(a64, end_year=2024, reference_year=2019)
    assert aud24["is_incomplete"] is False
    assert aud24["coverage_pct"] == pytest.approx(100.0)


def test_currency_unit_and_sector_classification():
    """Eurozone uses CP_MEUR; non-Eurozone uses CP_MNAC; broad sector groups map cleanly."""
    assert select_currency_unit("EA20") == "CP_MEUR"
    assert select_currency_unit("DE") == "CP_MEUR"
    assert select_currency_unit("PL") == "CP_MNAC"
    assert select_currency_unit("SE") == "CP_MNAC"
    assert classify_nace_group("D35") == "Upstream Energy & Materials"
    assert classify_nace_group("C28") == "Manufacturing"
    assert classify_nace_group("G46") == "Distribution & Transport"
    assert classify_nace_group("J62_J63") == "Services"
