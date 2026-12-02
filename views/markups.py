"""Kaleckian Markups & Sellers' Inflation dashboard view.

Visualizes:
1. Corporate (S11) vs. Economy-Wide & Market Economy Markup Trend (1995–latest)
2. Greedflation vs. Constant-Markup Cost Pass-Through Counterfactual for S11 with
   exact-crossover two-color conditional shading (2015–latest)
3. Sectoral Markup Shifts across NACE Rev. 2 A*64 industries (Raw Δm vs.
   Size-Weighted Contribution, outlier capping, market-economy filter)
4. Collapsible Methodology & Data Quality Audit drawer with latest-year A*64
   provisionality check, residual/flag tables, and CSV exports
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import GEO_LABELS
from kalecki_markups import (
    BASELINE_AVG_2015_2019,
    MARKUP_GEO_OPTIONS,
    SECTOR_GROUP_COLORS,
    compute_a64_coverage_audit,
    compute_a64_markups,
    compute_kaleckian_counterfactual,
    compute_market_economy_aggregate,
    compute_s11_markups,
    compute_sectoral_shifts,
    compute_total_ex_real_estate,
    interpolate_counterfactual_crossovers,
    resolve_a64_geo,
    select_currency_unit,
)
from views.shared import (
    show_chart,
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_ORANGE,
    EUROSTAT_RED,
    EUROSTAT_TEAL,
    cached_nama_a64,
    cached_nama_a64_employment,
    cached_nasa_s11,
    format_updated,
    render_banner,
)

from views.markups_explainer import render_markups_explainer

RAW_OUTLIER_CAP_PP = 25.0


def _format_geo_label(code: str) -> str:
    extra = {
        "EA20": "Euro area - 20 countries (EA20)",
        "EA21": "Euro area - 21 countries (EA21)",
        "EA19": "Euro area - 19 countries (EA19)",
    }
    return extra.get(code, GEO_LABELS.get(code, code))


def _add_baseline_marker(fig: go.Figure, base_selection: int | str) -> None:
    """Add a vertical dotted line for single-year baselines or a 2015–2019 shaded band."""
    if str(base_selection) == BASELINE_AVG_2015_2019:
        fig.add_vrect(
            x0=2015,
            x1=2019,
            fillcolor="rgba(14, 71, 203, 0.08)",
            line_width=1,
            line_dash="dot",
            line_color="rgba(14, 71, 203, 0.45)",
            annotation_text="Base (2015–2019 Avg)",
            annotation_position="top left",
        )
    else:
        fig.add_vline(
            x=int(base_selection),
            line_dash="dot",
            line_color="#666666",
            annotation_text=f"Base ({base_selection})",
            annotation_position="top left",
        )


def render_markups_section(focus_geo: str) -> None:
    """Render the upgraded Kaleckian Markups & Sellers' Inflation section."""
    default_geo = resolve_a64_geo(focus_geo)
    geo_choices = list(MARKUP_GEO_OPTIONS)
    if default_geo not in geo_choices:
        geo_choices.insert(0, default_geo)

    with st.sidebar:
        st.divider()
        st.subheader("Markups & Sellers' Inflation")

        # Sync default with global focus_geo when global focus_geo changes
        if st.session_state.get("_markups_last_global_geo") != default_geo:
            st.session_state["markups_geo"] = default_geo
            st.session_state["_markups_last_global_geo"] = default_geo

        selected_geo = st.selectbox(
            "Country / Aggregate (Annual Accounts)",
            options=geo_choices,
            format_func=_format_geo_label,
            key="markups_geo",
            help="Synced with Focus Region (EA maps to EA20). Uses CP_MEUR for Eurozone and CP_MNAC for non-Eurozone.",
        )

        use_adjusted = st.toggle(
            "Self-employment adjusted sectoral markup",
            value=True,
            key="markups_use_adjusted",
            help="Imputes average employee wage to self-employed workers (m_gross_adj vs. m_gross_unadj).",
        )

        market_only = st.toggle(
            "Market Economy only (ex-L68, O–Q, T)",
            value=True,
            key="markups_market_only",
            help="Excludes Real Estate (L68) and non-market public/education/health/household sectors (O–Q, T) in Chart 3.",
        )

        exclude_finance = st.checkbox(
            "Also exclude Financial & Insurance (K)",
            value=False,
            key="markups_exclude_finance",
            help="Excludes NACE K (K64–K66) from Chart 1's Market Economy line and Chart 3 for a strict Non-Financial comparison against S11.",
        )

        exclude_flagged = st.toggle(
            "Exclude flagged/distorted sectors",
            value=True,
            key="markups_exclude_flagged",
            help="Hides sectors with low employee share (<20%), negative adjusted surplus, or Real Estate (L*) in Chart 3.",
        )

    # Fetch all 3 annual Eurostat datasets (cached cleanly)
    try:
        a64_res, a64_meta = cached_nama_a64(selected_geo, since_year=1995)
        emp_res, emp_meta = cached_nama_a64_employment(selected_geo, since_year=1995)
        s11_res, s11_meta = cached_nasa_s11(selected_geo, since_year=1995)
    except Exception as exc:
        st.error(f"Error fetching annual Eurostat accounts for Markups section: {exc}")
        return

    a64_markups = compute_a64_markups(a64_res.data, emp_res.data)
    ex_re_markups = compute_total_ex_real_estate(a64_markups)
    market_markups = compute_market_economy_aggregate(
        a64_markups, exclude_finance=exclude_finance
    )
    s11_markups = compute_s11_markups(s11_res.data)

    if s11_markups.empty and a64_markups.empty:
        st.warning(
            f"Eurostat returned no annual national/sector account data for {_format_geo_label(selected_geo)}."
        )
        return

    s11_valid_years = (
        sorted(s11_markups.dropna(subset=["m_corp_s11"])["year"].astype(int).unique().tolist())
        if not s11_markups.empty
        else []
    )
    a64_valid_years = (
        sorted(a64_markups["year"].astype(int).unique().tolist())
        if not a64_markups.empty
        else []
    )
    all_years = sorted(set(s11_valid_years) | set(a64_valid_years))
    if not all_years:
        st.warning("No valid annual observations found.")
        return

    # Base Year options: "2015–2019 Average" (if >= 2015 present) + all single years
    base_options: list[int | str] = []
    if any(y in all_years for y in (2015, 2016, 2017, 2018, 2019)):
        base_options.append(BASELINE_AVG_2015_2019)
    base_options.extend(all_years)
    default_base = 2019 if 2019 in base_options else base_options[0]

    with st.sidebar:
        base_selection = st.selectbox(
            "Counterfactual Base Period",
            options=base_options,
            index=base_options.index(default_base),
            key="markups_base_year",
            help="Choose a single year (e.g. 2019) or pooled nominal flows across 2015–2019.",
        )

        min_end_year = (
            2019 if str(base_selection) == BASELINE_AVG_2015_2019 else int(base_selection)
        )
        end_candidates = [y for y in all_years if y > min_end_year] or all_years
        # Default to latest available year (synced across Banner, KPIs, and Chart 3)
        if st.session_state.get("markups_end_year") not in end_candidates:
            st.session_state["markups_end_year"] = end_candidates[-1]

        end_year = st.selectbox(
            "Comparison / End Year",
            options=end_candidates,
            key="markups_end_year",
            help="Controls the evaluation year for the summary banner, top KPI strip, and Chart 3 sectoral shifts.",
        )

        st.divider()
        st.caption("Chart 3 Options")
        chart3_metric_mode = st.radio(
            "Sectoral metric mode",
            options=["Raw Δm (pp)", "Size-Weighted Contribution (pp)"],
            index=0,
            key="markups_c3_metric",
            help="Size-Weighted weights each sector's Δm by its base-period share of total prime costs.",
        )
        chart3_display_filter = st.radio(
            "Sectoral display filter",
            options=[
                "Top/Bottom 15 Sectors",
                "All Clean Sectors",
                "Systemically Significant Sectors",
            ],
            index=0,
            key="markups_c3_filter",
            help="Systemically significant: B, C19, C20, C24, D35, G46, G47, H49, H50, H52.",
        )
        cap_outliers = st.toggle(
            f"Cap extreme outliers on x-axis (±{int(RAW_OUTLIER_CAP_PP)} pp)",
            value=True,
            disabled=(chart3_metric_mode != "Raw Δm (pp)"),
            key="markups_cap_outliers",
            help="Clips visual bars exceeding ±25 pp in Raw mode while annotating the true value at the bar edge.",
        )

    # Apply exact Kaleckian constant-markup counterfactual decomposition
    s11_cf = compute_kaleckian_counterfactual(
        s11_markups,
        base_year=base_selection,
        m_col="m_corp_s11",
        d1_col="D1",
        b2_col="B2G",
        p2_col="P2",
        group_cols=("geo",),
    )

    m_col_a64 = "m_gross_adj" if use_adjusted else "m_gross_unadj"
    d1_col_a64 = "D1_adj" if use_adjusted else "D1"
    b2_col_a64 = "B2G_adj" if use_adjusted else "B2A3G"

    a64_cf = compute_kaleckian_counterfactual(
        a64_markups,
        base_year=base_selection,
        m_col=m_col_a64,
        d1_col=d1_col_a64,
        b2_col=b2_col_a64,
        p2_col="P2",
        group_cols=("geo", "nace_r2"),
    )

    # Select S11 row at the user-selected End Year (falling back to latest <= end_year)
    s11_valid = s11_cf.dropna(subset=["m_corp_s11", "h_actual"]).sort_values("year")
    s11_up_to_end = s11_valid[s11_valid["year"] <= end_year]
    eval_s11 = s11_up_to_end.iloc[-1] if not s11_up_to_end.empty else (
        s11_valid.iloc[-1] if not s11_valid.empty else None
    )

    geo_label = _format_geo_label(selected_geo)
    unit_used = select_currency_unit(selected_geo)
    base_label = str(base_selection)
    eval_yr_txt = str(int(eval_s11["year"])) if eval_s11 is not None else str(end_year)

    if eval_s11 is not None and pd.notna(eval_s11["delta_h_total"]):
        m_eval_pct = eval_s11["m_corp_s11"] * 100.0
        dm_pp = (
            (eval_s11["m_corp_s11"] - eval_s11["m_base"]) * 100.0
            if pd.notna(eval_s11["m_base"])
            else np.nan
        )
        dh_tot_pp = eval_s11["delta_h_total"] * 100.0
        dh_cost_pp = eval_s11["delta_h_cost_ratio"] * 100.0
        dh_mkp_pp = eval_s11["delta_h_markup"] * 100.0
        sub_html = (
            f"Non-financial corporate (<code>S11</code>) Kaleckian markup stood at "
            f"<strong>{m_eval_pct:.2f}%</strong> in <strong>{eval_yr_txt}</strong> "
            f"(<strong>{dm_pp:+.2f} pp</strong> vs. {base_label}). "
            f"Cumulative profit share changed by <strong>{dh_tot_pp:+.2f} pp</strong>: "
            f"<strong>{dh_cost_pp:+.2f} pp</strong> from constant-markup cost-ratio pass-through "
            f"and <strong>{dh_mkp_pp:+.2f} pp</strong> from pure markup shifts."
        )
    else:
        sub_html = (
            f"Annual Kaleckian markup and sellers' inflation decomposition for {geo_label} "
            f"(currency basis: <code>{unit_used}</code>)."
        )

    render_banner(
        kicker=(
            f"Kaleckian Markups & Sellers' Inflation &nbsp;•&nbsp; {geo_label} "
            f"&nbsp;•&nbsp; Unit: {unit_used} &nbsp;•&nbsp; Period: {base_label} → {eval_yr_txt}"
        ),
        headline=f"{geo_label} — Markups & Sellers' Inflation ({base_label} → {eval_yr_txt})",
        subtitle_html=sub_html,
    )

    # -----------------------------------------------------------------------
    # TOP KPI STRIP (synced with Base Period -> End Year, clean arrow badges)
    # -----------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    if eval_s11 is not None:
        m_cur = eval_s11["m_corp_s11"] * 100.0
        m_delta = (
            (eval_s11["m_corp_s11"] - eval_s11["m_base"]) * 100.0
            if pd.notna(eval_s11["m_base"])
            else None
        )
        # Neutral badge styling (delta_color="off") avoids ambiguous red/green coloring on markup changes
        k1.metric(
            label=f"Corporate S11 Markup ({eval_yr_txt})",
            value=f"{m_cur:.2f}%",
            delta=f"{m_delta:+.2f} pp vs. {base_label}" if m_delta is not None else None,
            delta_color="off",
            delta_arrow="auto",
            help="Neutral badge: positive = markup expansion relative to baseline; negative = markup compression.",
        )

        dh_tot = (
            eval_s11["delta_h_total"] * 100.0
            if pd.notna(eval_s11["delta_h_total"])
            else None
        )
        dh_cost = (
            eval_s11["delta_h_cost_ratio"] * 100.0
            if pd.notna(eval_s11["delta_h_cost_ratio"])
            else None
        )
        dh_mkp = (
            eval_s11["delta_h_markup"] * 100.0
            if pd.notna(eval_s11["delta_h_markup"])
            else None
        )

        k2.metric(
            label=f"Cumulative S11 Profit Share Δ ({base_label}→{eval_yr_txt})",
            value=f"{dh_tot:+.2f} pp" if dh_tot is not None else "—",
            delta=f"Level: {eval_s11['h_actual'] * 100:.1f}%"
            if pd.notna(eval_s11["h_actual"])
            else None,
            delta_color="off",
            delta_arrow="off",
        )
        k3.metric(
            label="Cost-Ratio Pass-Through (Δh_cost)",
            value=f"{dh_cost:+.2f} pp" if dh_cost is not None else "—",
            delta=f"Cost ratio j = {eval_s11['j']:.2f}"
            if pd.notna(eval_s11["j"])
            else None,
            delta_color="off",
            delta_arrow="off",
        )
        k4.metric(
            label="Pure Markup Shift (Δh_markup)",
            value=f"{dh_mkp:+.2f} pp" if dh_mkp is not None else "—",
            delta="Actual minus constant-m counterfactual",
            delta_color="off",
            delta_arrow="off",
        )
    else:
        for col, lbl in zip(
            [k1, k2, k3, k4],
            [
                "Corporate S11 Markup",
                "Cumulative S11 Profit Share Δ",
                "Cost-Ratio Pass-Through",
                "Pure Markup Shift",
            ],
        ):
            col.metric(label=lbl, value="—")

    tab_charts, tab_explainer = st.tabs(
        [
            "Empirical Charts & Data Audit",
            "Theory, Data & Calculations Explainer",
        ]
    )

    with tab_charts:

        # -----------------------------------------------------------------------
        # CHART 1: CORPORATE VS. ECONOMY-WIDE & MARKET ECONOMY MARKUP TREND
        # -----------------------------------------------------------------------
        st.subheader("1. Corporate (S11) vs. Economy-Wide & Market Economy Markup Trend (1995–Latest)")

        fig1 = go.Figure()
        if not s11_valid.empty:
            fig1.add_trace(
                go.Scatter(
                    x=s11_valid["year"],
                    y=s11_valid["m_corp_s11"] * 100.0,
                    name="Corporate S11 — B2G / (D1 + P2)",
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_BLUE, width=2.8),
                    marker=dict(size=5),
                    hovertemplate="<b>Corporate S11</b><br>Year: %{x}<br>Markup: %{y:.2f}%<extra></extra>",
                )
            )

        adj_lbl = "Adjusted" if use_adjusted else "Unadjusted"
        if not market_markups.empty and market_markups[m_col_a64].notna().any():
            mk_sorted = market_markups.sort_values("year")
            mk_name = (
                f"Non-Financial Market Economy ex-L68, O–Q, T, K ({adj_lbl})"
                if exclude_finance
                else f"Market Economy ex-L68, O–Q, T ({adj_lbl})"
            )
            fig1.add_trace(
                go.Scatter(
                    x=mk_sorted["year"],
                    y=mk_sorted[m_col_a64] * 100.0,
                    name=mk_name,
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_ORANGE, width=2.5),
                    marker=dict(size=4),
                    hovertemplate=f"<b>{mk_name}</b><br>Year: %{{x}}<br>Markup: %{{y:.2f}}%<extra></extra>",
                )
            )

        if not ex_re_markups.empty and ex_re_markups[m_col_a64].notna().any():
            ex_sorted = ex_re_markups.sort_values("year")
            fig1.add_trace(
                go.Scatter(
                    x=ex_sorted["year"],
                    y=ex_sorted[m_col_a64] * 100.0,
                    name=f"Total Economy ex-L68 ({adj_lbl})",
                    mode="lines",
                    line=dict(color=EUROSTAT_TEAL, width=2.0, dash="dash"),
                    hovertemplate=f"<b>Total ex-L68 ({adj_lbl})</b><br>Year: %{{x}}<br>Markup: %{{y:.2f}}%<extra></extra>",
                )
            )

        tot_df = a64_markups[a64_markups["nace_r2"] == "TOTAL"].sort_values("year")
        if not tot_df.empty and tot_df[m_col_a64].notna().any():
            fig1.add_trace(
                go.Scatter(
                    x=tot_df["year"],
                    y=tot_df[m_col_a64] * 100.0,
                    name=f"Total Economy incl. Real Estate ({adj_lbl})",
                    mode="lines",
                    line=dict(color=EUROSTAT_GOLD, width=1.8, dash="dot"),
                    hovertemplate=f"<b>Total Economy ({adj_lbl})</b><br>Year: %{{x}}<br>Markup: %{{y:.2f}}%<extra></extra>",
                )
            )

        _add_baseline_marker(fig1, base_selection)
        fig1.add_vline(
            x=end_year,
            line_dash="dash",
            line_color="rgba(27, 35, 48, 0.45)",
            annotation_text=f"End ({end_year})",
            annotation_position="top right",
        )
        fig1.update_layout(
            xaxis_title="Year",
            yaxis_title="Gross Kaleckian Markup m (%)",
            hovermode="x unified",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
            margin=dict(l=10, r=20, t=60, b=30),
        )
        show_chart(
            fig1,
            info=(
                "**Why S11 Differs from Total Economy Markups**\n\n"
                "- **Pure Corporate (`S11`):** Contains zero mixed income from self-employment and excludes owner-occupied housing, making it the cleanest macro benchmark for corporate pricing power.\n"
                "- **Real Estate (`L68`):** Imputed homeowner rents inflate economy-wide operating surplus with tiny labour costs, lifting total-economy markups artificially.\n"
                "- **Market Economy:** Strips out `L68`, public administration/health/education (`O–Q`), and households (`T`) to approximate private-sector pricing."
            ),
        )

        st.divider()

        # -----------------------------------------------------------------------
        # CHART 2: GREEDFLATION VS. PASS-THROUGH COUNTERFACTUAL (EXACT CROSSOVERS)
        # -----------------------------------------------------------------------
        st.subheader(
            f"2. Greedflation vs. Pass-Through Counterfactual — Corporate S11 (Base = {base_label})"
        )

        plot_start_yr = (
            2015 if str(base_selection) == BASELINE_AVG_2015_2019 else min(2015, int(base_selection))
        )
        cf_plot = s11_valid[s11_valid["year"] >= plot_start_yr].dropna(
            subset=["h_actual", "h_const_m"]
        )
        if not cf_plot.empty:
            fig2 = go.Figure()

            # Interpolate exact crossover points for crisp two-color shading
            cross_df = interpolate_counterfactual_crossovers(
                cf_plot, x_col="year", actual_col="h_actual", const_col="h_const_m"
            )

            # 1. Expansion shading (h_actual > h_const_m): warm coral
            fig2.add_trace(
                go.Scatter(
                    x=cross_df["year"],
                    y=cross_df["h_const_m"] * 100.0,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig2.add_trace(
                go.Scatter(
                    x=cross_df["year"],
                    y=cross_df["y_exp_upper"] * 100.0,
                    name="Markup Expansion (Δh_markup > 0)",
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(217, 83, 79, 0.24)",
                    hoverinfo="skip",
                )
            )

            # 2. Compression shading (h_actual < h_const_m): muted teal/slate
            fig2.add_trace(
                go.Scatter(
                    x=cross_df["year"],
                    y=cross_df["h_const_m"] * 100.0,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig2.add_trace(
                go.Scatter(
                    x=cross_df["year"],
                    y=cross_df["y_comp_lower"] * 100.0,
                    name="Markup Compression (Δh_markup < 0)",
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(32, 132, 134, 0.20)",
                    hoverinfo="skip",
                )
            )

            # 3. Visible lines with rich hover tooltips on actual annual data points
            custom_hover = np.stack(
                [
                    cf_plot["m_corp_s11"] * 100.0,
                    cf_plot["j"],
                    cf_plot["delta_h_cost_ratio"] * 100.0,
                    cf_plot["delta_h_markup"] * 100.0,
                    cf_plot["delta_h_total"] * 100.0,
                ],
                axis=-1,
            )

            fig2.add_trace(
                go.Scatter(
                    x=cf_plot["year"],
                    y=cf_plot["h_const_m"] * 100.0,
                    name=f"Constant-Markup Counterfactual (m fixed at {base_label})",
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_GOLD, width=2.4, dash="dash"),
                    marker=dict(size=6),
                    customdata=custom_hover,
                    hovertemplate=(
                        "<b>Constant-m Counterfactual</b><br>"
                        "Year: %{x}<br>"
                        "h_const_m: %{y:.2f}%<br>"
                        "Cost-ratio pass-through (Δh_cost): %{customdata[2]:+.2f} pp<extra></extra>"
                    ),
                )
            )

            fig2.add_trace(
                go.Scatter(
                    x=cf_plot["year"],
                    y=cf_plot["h_actual"] * 100.0,
                    name="Actual S11 Profit Share (h_actual)",
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_BLUE, width=3.0),
                    marker=dict(size=7),
                    customdata=custom_hover,
                    hovertemplate=(
                        "<b>Actual Corporate S11</b><br>"
                        "Year: %{x}<br>"
                        "Actual Profit Share (h): %{y:.2f}%<br>"
                        "Markup (m): %{customdata[0]:.2f}% | Cost ratio (j = P2/D1): %{customdata[1]:.2f}<br>"
                        "Total Δh vs. base: %{customdata[4]:+.2f} pp<br>"
                        "  • Cost-ratio pass-through (Δh_cost): %{customdata[2]:+.2f} pp<br>"
                        "  • Pure markup shift (Δh_markup): %{customdata[3]:+.2f} pp<extra></extra>"
                    ),
                )
            )

            _add_baseline_marker(fig2, base_selection)
            fig2.add_vline(
                x=end_year,
                line_dash="dash",
                line_color="rgba(27, 35, 48, 0.45)",
                annotation_text=f"End ({end_year})",
                annotation_position="top right",
            )
            fig2.update_layout(
                xaxis_title="Year",
                yaxis_title="Corporate S11 Profit Share h = B2G / (D1 + B2G) (%)",
                hovermode="x unified",
                height=440,
                legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
                margin=dict(l=10, r=20, t=65, b=30),
            )
            show_chart(
            fig2,
            info=(
                "**The Kaleckian Sellers' Inflation Insight**\n\n"
                "- **Mechanical pass-through:** If firms keep a *constant* percentage markup `m` when imported energy/material costs (`P2`) surge faster than wages (`D1`), the domestic profit share `h` rises *automatically* (`h_const_m` moves up).\n"
                "- **Pure markup expansion:** Only the gap *above* the dashed counterfactual reflects firms raising their percentage markup.\n"
                "- **Tip:** Compare `2019` vs. `2015–2019 Average` baselines to check sensitivity to pre-pandemic cyclical conditions."
            ),
        )
            st.caption(
                "**Coral shading** = pure markup expansion (`h_actual > h_const_m`, `Δh_markup > 0`). "
                "**Teal shading** = pure markup compression (`h_actual < h_const_m`, `Δh_markup < 0`). "
                "Movement along the gold dashed line reflects mechanical cost-ratio pass-through (`j = P2/D1`) under constant percentage markups."
            )
        else:
            st.info(
                f"Corporate S11 counterfactual requires valid data for baseline {base_label} and subsequent years."
            )

        st.divider()

        # -----------------------------------------------------------------------
        # CHART 3: SECTORAL MARKUP SHIFTS (NACE A*64)
        # -----------------------------------------------------------------------
        cov_audit = compute_a64_coverage_audit(a64_markups, end_year=end_year, reference_year=2019)

        is_weighted_mode = chart3_metric_mode == "Size-Weighted Contribution (pp)"
        metric_col = "weighted_contrib_pp" if is_weighted_mode else "delta_m_pp"
        mode_tag = "Size-Weighted Contribution" if is_weighted_mode else "Raw Δm"

        st.subheader(
            f"3. Sectoral Kaleckian Markup Shifts — NACE A*64 ({base_label} → {end_year}, {adj_lbl}, {mode_tag})"
        )

        if cov_audit["is_incomplete"]:
            full_yr_hint = (
                f" Select **{cov_audit['latest_full_year']}** as the Comparison / End Year for full A*64 sectoral detail."
                if cov_audit["latest_full_year"] is not None
                else ""
            )
            st.warning(
                f"⚠️ **Provisional A*64 coverage for {end_year}:** Eurostat currently publishes only "
                f"**{cov_audit['end_year_leaf_count']} / {cov_audit['ref_year_leaf_count']}** "
                f"({cov_audit['coverage_pct']:.0f}%) A*64 leaf sectors for {geo_label} in {end_year}.{full_yr_hint}"
            )

        sec_full = compute_sectoral_shifts(
            a64_markups_df=a64_markups,
            base_year=base_selection,
            end_year=end_year,
            use_adjusted=use_adjusted,
            exclude_flagged=exclude_flagged,
            market_economy_only=market_only,
            exclude_finance=exclude_finance,
            sector_preset=chart3_display_filter,
        )

        if not sec_full.empty:
            # Slice to Top/Bottom 15 if selected (after computing full-universe cost shares!)
            if chart3_display_filter == "Top/Bottom 15 Sectors" and len(sec_full) > 30:
                sorted_all = sec_full.sort_values(metric_col, ascending=True)
                sec_plot = pd.concat([sorted_all.head(15), sorted_all.tail(15)]).drop_duplicates(
                    subset=["nace_r2"]
                )
            else:
                sec_plot = sec_full.sort_values(metric_col, ascending=True).copy()

            sec_plot = sec_plot.sort_values(metric_col, ascending=True).reset_index(drop=True)

            # Consistent concise labels with self-employment caution marker when emp_share_sal < 0.5
            def _make_label(r: pd.Series) -> str:
                lbl = str(r["nace_label"])
                short = f"{lbl[:38]}…" if len(lbl) > 38 else lbl
                warn = " ⚠" if bool(r["high_self_employment"]) else ""
                return f"{r['nace_r2']} — {short}{warn}"

            sec_plot["short_label"] = sec_plot.apply(_make_label, axis=1)

            # Outlier capping in Raw mode
            vals = sec_plot[metric_col].to_numpy(dtype=float)
            apply_cap = (
                (not is_weighted_mode)
                and cap_outliers
                and (np.abs(vals).max() > RAW_OUTLIER_CAP_PP)
            )
            if apply_cap:
                sec_plot["plot_x"] = np.clip(vals, -RAW_OUTLIER_CAP_PP, RAW_OUTLIER_CAP_PP)
                sec_plot["bar_text"] = [
                    f"+{v:.1f} pp →"
                    if v > RAW_OUTLIER_CAP_PP
                    else (f"← {v:.1f} pp" if v < -RAW_OUTLIER_CAP_PP else f"{v:+.1f} pp")
                    for v in vals
                ]
            else:
                sec_plot["plot_x"] = vals
                sec_plot["bar_text"] = [
                    f"{v:+.2f} pp" if is_weighted_mode else f"{v:+.1f} pp" for v in vals
                ]

            fig3 = go.Figure()
            for grp, color in SECTOR_GROUP_COLORS.items():
                gdf = sec_plot[sec_plot["sector_group"] == grp]
                if gdf.empty:
                    continue
                se_note_col = [
                    "⚠ High self-employment (<50% employees)"
                    if bool(h)
                    else "Standard employee share"
                    for h in gdf["high_self_employment"]
                ]
                emp_pct_col = [
                    f"{e * 100:.1f}%" if pd.notna(e) else "N/A" for e in gdf["emp_share_sal"]
                ]
                custom_c3 = np.stack(
                    [
                        gdf["nace_label"].astype(str),
                        gdf["m_base"] * 100.0,
                        gdf["m_end"] * 100.0,
                        gdf["delta_m_pp"],
                        gdf["cost_share"] * 100.0,
                        gdf["weighted_contrib_pp"],
                        emp_pct_col,
                        se_note_col,
                    ],
                    axis=-1,
                )
                fig3.add_trace(
                    go.Bar(
                        y=gdf["short_label"],
                        x=gdf["plot_x"],
                        name=grp,
                        orientation="h",
                        marker_color=color,
                        text=gdf["bar_text"],
                        textposition="outside",
                        customdata=custom_c3,
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            f"{base_label} markup: %{{customdata[1]:.2f}}% → {end_year}: %{{customdata[2]:.2f}}%<br>"
                            "Raw Δm: <b>%{customdata[3]:+.2f} pp</b><br>"
                            "Base prime-cost share: %{customdata[4]:.2f}%<br>"
                            "Size-weighted contrib.: <b>%{customdata[5]:+.3f} pp</b><br>"
                            "Employee share (SAL/EMP): %{customdata[6]} (%{customdata[7]})<extra></extra>"
                        ),
                    )
                )

            if apply_cap:
                x_min_plot = -RAW_OUTLIER_CAP_PP * 1.24
                x_max_plot = RAW_OUTLIER_CAP_PP * 1.28
            else:
                max_abs = max(sec_plot["plot_x"].abs().max(), 0.25 if is_weighted_mode else 2.0)
                x_min_plot = min(sec_plot["plot_x"].min(), 0.0) - max_abs * 0.20
                x_max_plot = max(sec_plot["plot_x"].max(), 0.0) + max_abs * 0.24

            fig3.add_vline(x=0, line_color="#444444", line_width=1)
            if apply_cap:
                fig3.add_vline(
                    x=RAW_OUTLIER_CAP_PP,
                    line_dash="dot",
                    line_color="rgba(180, 60, 60, 0.45)",
                )
                fig3.add_vline(
                    x=-RAW_OUTLIER_CAP_PP,
                    line_dash="dot",
                    line_color="rgba(180, 60, 60, 0.45)",
                )

            x_title = (
                f"Size-weighted markup contribution ({base_label} → {end_year}, percentage points)"
                if is_weighted_mode
                else f"Sectoral markup change ({base_label} → {end_year}, percentage points)"
            )
            fig3.update_layout(
                barmode="overlay",
                xaxis_title=x_title,
                yaxis_title="",
                yaxis=dict(
                    automargin=True,
                    categoryorder="array",
                    categoryarray=sec_plot["short_label"].tolist(),
                    tickfont=dict(size=11),
                ),
                xaxis=dict(range=[x_min_plot, x_max_plot]),
                height=max(420, len(sec_plot) * 25 + 125),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=16, r=60, t=55, b=35),
            )
            show_chart(
            fig3,
            info=(
                "**Raw Δm vs. Size-Weighted Contribution**\n\n"
                "- **Raw Δm (pp):** Shows which individual industries expanded or compressed margins most sharply, regardless of sector size.\n"
                "- **Size-Weighted Contribution:** Multiplies each sector's shift by its share of total direct costs (`D1_adj + P2`), showing which sectors actually moved the macro aggregate.\n"
                "- **Caveat:** Sectors flagged with `⚠` have `<50%` salaried employees, making self-employment wage imputation noisier — cross-check with the Unadjusted toggle."
            ),
        )

            c3_notes = []
            if apply_cap:
                c3_notes.append(
                    f"Visual x-axis capped at ±{int(RAW_OUTLIER_CAP_PP)} pp; bars with `→` / `←` display their exact uncapped shift."
                )
            if sec_plot["high_self_employment"].any():
                c3_notes.append(
                    "`⚠` marks sectors with `<50%` employee share (`SAL_DC / EMP_DC`), which are sensitive to self-employment imputation—cross-check with the Adjusted/Unadjusted toggle."
                )
            if is_weighted_mode:
                sum_w = sec_full["weighted_contrib_pp"].sum()
                c3_notes.append(
                    f"Sum of base-cost-weighted within-sector markup contributions across all {len(sec_full)} included sectors: **{sum_w:+.2f} pp**."
                )
            if c3_notes:
                st.caption(" ".join(c3_notes))
        else:
            st.info(
                "No sectors match the current filter combination. Try turning off the flagged-sector filter or selecting an earlier Comparison / End Year with full A*64 coverage."
            )

        # -----------------------------------------------------------------------
        # COLLAPSIBLE METHODOLOGY & DATA QUALITY AUDIT DRAWER
        # -----------------------------------------------------------------------
        with st.expander("Methodology & Data Quality Audit", expanded=False):
            st.markdown(
                """
                **Kaleckian Markup Framework:**
                * Gross sectoral markup: $m = B2G / (D1 + P2)$ (intermediate consumption $P2$ + compensation of employees $D1$)
                * Cost ratio: $j = P2 / D1$
                * Exact Kaleckian profit share identity: $h = \\frac{B2G}{D1 + B2G} \\equiv \\frac{m(1+j)}{1 + m(1+j)}$
                * Constant-markup counterfactual holding $m$ fixed at $m_{\\text{base}}$:
                  $h_{\\text{const},m} = \\frac{m_{\\text{base}}(1+j)}{1 + m_{\\text{base}}(1+j)}$,
                  splitting $\\Delta h_{\\text{total}}$ into **Cost-Ratio Pass-Through** ($h_{\\text{const},m} - h_{\\text{base}}$)
                  and **Pure Markup Expansion** ($h_{\\text{actual}} - h_{\\text{const},m}$).
                * **Pooled `2015–2019 Average` Baseline:** Sums nominal flows ($B2G, D1, P2$) across 2015–2019 before computing $m_{\\text{base}}, j_{\\text{base}}, h_{\\text{base}}$ so all Kaleckian identities hold to machine precision.
                """
            )

            # 1. Latest-Year Sectoral Coverage & Provisionality Check
            st.markdown("**1. Latest-Year Sectoral Coverage & Provisionality Check (`nama_10_a64`)**")
            if cov_audit["is_incomplete"]:
                st.warning(
                    f"⚠️ `{end_year}` is provisional/incomplete for {geo_label}: only "
                    f"**{cov_audit['end_year_leaf_count']}** of **{cov_audit['ref_year_leaf_count']}** "
                    f"A*64 leaf sectors ({cov_audit['coverage_pct']:.1f}%) have complete `P1`, `P2`, `D1`, and `B2A3G` "
                    f"(compared to 2019). Latest year with full sectoral coverage: **{cov_audit['latest_full_year']}**."
                )
            else:
                st.success(
                    f"✅ Full A*64 leaf coverage in `{end_year}` for {geo_label}: "
                    f"**{cov_audit['end_year_leaf_count']} / {cov_audit['ref_year_leaf_count']}** "
                    f"leaf sectors ({cov_audit['coverage_pct']:.1f}% of 2019 baseline)."
                )

            per_yr_cov = cov_audit["per_year_counts"]
            if not per_yr_cov.empty:
                recent_cov = per_yr_cov[per_yr_cov["year"] >= 2019].rename(
                    columns={
                        "year": "Year",
                        "leaf_rows": "A*64 Leaf Sectors Present",
                        "complete_core": "Complete (P1, P2, D1, B2A3G)",
                        "with_employment": "With Employment (EMP_DC)",
                    }
                )
                st.dataframe(recent_cov, width="stretch", hide_index=True)

            # 2. Dataset coverage summary table
            a64_latest = int(a64_markups["year"].max()) if not a64_markups.empty else None
            emp_latest = (
                int(emp_res.data["time"].astype(str).str[:4].astype(int).max())
                if not emp_res.data.empty
                else None
            )
            s11_latest = int(s11_valid["year"].max()) if not s11_valid.empty else None

            cov_rows = [
                {
                    "Dataset": "nama_10_a64 (Industry Accounts A*64)",
                    "Geo Used": a64_meta.get("used_geo"),
                    "Unit": a64_meta.get("unit"),
                    "Latest Year": a64_latest or "—",
                    "API Updated": format_updated(a64_meta.get("updated")),
                    "Notes": a64_meta.get("fallback_note") or a64_meta.get("b2a3g_note"),
                },
                {
                    "Dataset": "nama_10_a64_e (Industry Employment A*64)",
                    "Geo Used": emp_meta.get("used_geo"),
                    "Unit": emp_meta.get("unit"),
                    "Latest Year": emp_latest or "—",
                    "API Updated": format_updated(emp_meta.get("updated")),
                    "Notes": "EMP_DC & SAL_DC used for self-employment imputation.",
                },
                {
                    "Dataset": "nasa_10_nf_tr (Non-Financial Corp. S11)",
                    "Geo Used": s11_meta.get("used_geo"),
                    "Unit": s11_meta.get("unit"),
                    "Latest Year": s11_latest or "—",
                    "API Updated": format_updated(s11_meta.get("updated")),
                    "Notes": s11_meta.get("coverage_note")
                    or "Direct Eurostat S11 series (P1=RECV, P2/D1=PAID, B2A3G).",
                },
            ]
            st.markdown("**2. Dataset Metadata & Schema Audit**")
            st.dataframe(pd.DataFrame(cov_rows), width="stretch", hide_index=True)

            if not s11_valid.empty:
                id_err = (s11_valid["h_actual"] - s11_valid["h_identity"]).abs().max()
                base_id_err = (
                    (s11_valid["h_actual_base"] - s11_valid["h_base_identity"]).abs().max()
                    if "h_base_identity" in s11_valid.columns
                    else 0.0
                )
                st.caption(
                    f"Kaleckian identity check across S11 rows: `max(|h_actual - h_identity|) = {id_err:.2e}` "
                    f"| Baseline identity check: `max(|h_base - h_base_identity|) = {base_id_err:.2e}`."
                )

            # 3. Accounting identity residuals > 1%
            st.markdown("**3. Accounting Identity Residuals Exceeding 1% (`|P1 - (P2 + D1 + B2A3G + D29X39)| / P1 > 0.01`)**")
            res_bad = a64_markups[a64_markups["flag_identity_residual"]][
                ["year", "nace_r2", "nace_label", "P1", "P2", "D1", "B2A3G", "D29X39", "identity_residual_pct"]
            ].sort_values("identity_residual_pct", ascending=False)
            if not res_bad.empty:
                st.dataframe(res_bad, width="stretch", hide_index=True)
            else:
                st.success("Zero rows exceed the 1% accounting identity residual threshold.")

            # 4. Flagged NACE sectors (in End Year)
            st.markdown(f"**4. Flagged NACE A*64 Sectors (in {end_year})**")
            flagged_yr = a64_markups[
                (a64_markups["year"] == end_year)
                & a64_markups["is_leaf_a64"]
                & a64_markups["flag_any_distorted"]
            ][
                [
                    "nace_r2",
                    "nace_label",
                    "emp_share_sal",
                    "B2G_adj",
                    "flag_low_sal_share",
                    "flag_neg_b2g_adj",
                    "flag_real_estate",
                ]
            ].sort_values("nace_r2")
            if not flagged_yr.empty:
                st.dataframe(flagged_yr, width="stretch", hide_index=True)
            else:
                st.info(f"No leaf NACE A*64 sectors flagged in {end_year}.")

            # 5. CSV Downloads & API URLs
            st.markdown("**5. Export Processed Tables**")
            dl1, dl2 = st.columns(2)
            if not s11_cf.empty:
                dl1.download_button(
                    "⬇️ Download S11 Counterfactual Table (CSV)",
                    data=s11_cf.to_csv(index=False).encode("utf-8"),
                    file_name=f"kalecki_s11_counterfactual_{selected_geo}_base{base_label.replace(' ', '_')}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            if not sec_full.empty:
                dl2.download_button(
                    "⬇️ Download Chart 3 Sectoral Shifts & Weights (CSV)",
                    data=sec_full.to_csv(index=False).encode("utf-8"),
                    file_name=f"kalecki_a64_shifts_{selected_geo}_{base_label.replace(' ', '_')}_to_{end_year}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.markdown("**Eurostat API Request URLs**")
            for name, meta in [
                ("nama_10_a64", a64_meta),
                ("nama_10_a64_e", emp_meta),
                ("nasa_10_nf_tr (S11)", s11_meta),
            ]:
                st.caption(name)
                st.code(meta.get("request_url", ""), language="text")

    with tab_explainer:
        render_markups_explainer(
            selected_geo=selected_geo,
            geo_label=geo_label,
            unit_used=unit_used,
            base_selection=base_selection,
            end_year=end_year,
            s11_cf=s11_cf,
            a64_markups=a64_markups,
        )
