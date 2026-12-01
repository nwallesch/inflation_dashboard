"""Kaleckian Markups & Sellers' Inflation dashboard view.

Visualizes:
1. Corporate (S11) vs. Economy-Wide (TOTAL & TOTAL ex-L68) Kaleckian Markup Trend (1995–latest)
2. Greedflation vs. Constant-Markup Cost Pass-Through Counterfactual for S11 (2015–latest)
3. Sectoral Markup Shifts across NACE Rev. 2 A*64 industries (base year -> comparison year)
4. Collapsible Methodology & Data Quality Audit drawer with residual/flag tables and CSV exports
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import GEO_LABELS
from kalecki_markups import (
    MARKUP_GEO_OPTIONS,
    SECTOR_GROUP_COLORS,
    SYSTEMIC_SECTORS,
    compute_a64_markups,
    compute_kaleckian_counterfactual,
    compute_s11_markups,
    compute_total_ex_real_estate,
    resolve_a64_geo,
    select_currency_unit,
)
from views.shared import (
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


def _format_geo_label(code: str) -> str:
    extra = {
        "EA20": "Euro area - 20 countries (EA20)",
        "EA21": "Euro area - 21 countries (EA21)",
        "EA19": "Euro area - 19 countries (EA19)",
    }
    return extra.get(code, GEO_LABELS.get(code, code))


def render_markups_section(focus_geo: str) -> None:
    """Render the Kaleckian Markups & Sellers' Inflation section."""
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
            index=geo_choices.index(st.session_state.get("markups_geo", default_geo)),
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

        exclude_flagged = st.toggle(
            "Exclude Real Estate (L68) & flagged sectors",
            value=True,
            key="markups_exclude_flagged",
            help="Hides sectors with low employee share (<20%), negative adjusted surplus, or Real Estate (L*) in Chart 3.",
        )

        sector_preset = st.radio(
            "Chart 3 sector filter",
            options=[
                "All Clean Sectors",
                "Systemically Significant Upstream/Distribution",
            ],
            index=0,
            key="markups_sector_preset",
            help="Systemically significant: B, C19, C20, C24, D35, G46, G47, H49, H50, H52.",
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
    s11_markups = compute_s11_markups(s11_res.data)

    if s11_markups.empty and a64_markups.empty:
        st.warning(
            f"Eurostat returned no annual national/sector account data for {_format_geo_label(selected_geo)}."
        )
        return

    # Determine valid year choices for Base Year and Comparison Year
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

    default_base_yr = 2019 if 2019 in all_years else all_years[max(0, len(all_years) - 6)]
    with st.sidebar:
        base_year = st.selectbox(
            "Counterfactual Base Year",
            options=all_years,
            index=all_years.index(default_base_yr),
            key="markups_base_year",
        )
        comp_candidates = [y for y in a64_valid_years if y > base_year] or a64_valid_years
        default_comp_yr = 2022 if 2022 in comp_candidates else comp_candidates[-1]
        comp_year = st.selectbox(
            "Chart 3 Comparison Year",
            options=comp_candidates,
            index=comp_candidates.index(default_comp_yr),
            key="markups_comp_year",
            help="Year compared against Base Year for sectoral markup shifts (default: 2022 sellers'-inflation peak).",
        )

    # Apply exact Kaleckian constant-markup counterfactual decomposition
    s11_cf = compute_kaleckian_counterfactual(
        s11_markups,
        base_year=base_year,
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
        base_year=base_year,
        m_col=m_col_a64,
        d1_col=d1_col_a64,
        b2_col=b2_col_a64,
        p2_col="P2",
        group_cols=("geo", "nace_r2"),
    )

    # Latest valid S11 row & base row for KPI strip
    s11_valid = s11_cf.dropna(subset=["m_corp_s11", "h_actual"]).sort_values("year")
    latest_s11 = s11_valid.iloc[-1] if not s11_valid.empty else None
    base_s11_rows = s11_valid[s11_valid["year"] == base_year]
    base_s11 = base_s11_rows.iloc[0] if not base_s11_rows.empty else None

    geo_label = _format_geo_label(selected_geo)
    unit_used = select_currency_unit(selected_geo)
    latest_yr_txt = str(int(latest_s11["year"])) if latest_s11 is not None else "N/A"

    if latest_s11 is not None and pd.notna(latest_s11["delta_h_total"]):
        m_latest_pct = latest_s11["m_corp_s11"] * 100.0
        dm_pp = (
            (latest_s11["m_corp_s11"] - base_s11["m_corp_s11"]) * 100.0
            if base_s11 is not None
            else np.nan
        )
        dh_tot_pp = latest_s11["delta_h_total"] * 100.0
        dh_cost_pp = latest_s11["delta_h_cost_ratio"] * 100.0
        dh_mkp_pp = latest_s11["delta_h_markup"] * 100.0
        sub_html = (
            f"Non-financial corporate (<code>S11</code>) Kaleckian markup stood at "
            f"<strong>{m_latest_pct:.2f}%</strong> in <strong>{latest_yr_txt}</strong> "
            f"(<strong>{dm_pp:+.2f} pp</strong> vs. {base_year}). "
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
            f"&nbsp;•&nbsp; Unit: {unit_used} &nbsp;•&nbsp; Base Year: {base_year}"
        ),
        headline=f"{geo_label} — Markups & Sellers' Inflation ({base_year} → {latest_yr_txt})",
        subtitle_html=sub_html,
    )

    # -----------------------------------------------------------------------
    # TOP KPI STRIP
    # -----------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    if latest_s11 is not None:
        m_cur = latest_s11["m_corp_s11"] * 100.0
        m_delta = (
            (latest_s11["m_corp_s11"] - base_s11["m_corp_s11"]) * 100.0
            if base_s11 is not None
            else None
        )
        k1.metric(
            label=f"Corporate S11 Markup ({latest_yr_txt})",
            value=f"{m_cur:.2f}%",
            delta=f"{m_delta:+.2f} pp vs. {base_year}" if m_delta is not None else None,
            delta_color="inverse",
        )

        dh_tot = latest_s11["delta_h_total"] * 100.0 if pd.notna(latest_s11["delta_h_total"]) else None
        dh_cost = (
            latest_s11["delta_h_cost_ratio"] * 100.0
            if pd.notna(latest_s11["delta_h_cost_ratio"])
            else None
        )
        dh_mkp = (
            latest_s11["delta_h_markup"] * 100.0
            if pd.notna(latest_s11["delta_h_markup"])
            else None
        )
        k2.metric(
            label=f"Cumulative S11 Profit Share Δ ({base_year}→{latest_yr_txt})",
            value=f"{dh_tot:+.2f} pp" if dh_tot is not None else "—",
            delta=f"Level: {latest_s11['h_actual'] * 100:.1f}%"
            if pd.notna(latest_s11["h_actual"])
            else None,
            delta_color="off",
        )
        k3.metric(
            label="Cost-Ratio Pass-Through (Δh_cost)",
            value=f"{dh_cost:+.2f} pp" if dh_cost is not None else "—",
            delta=f"Cost ratio j = {latest_s11['j']:.2f}" if pd.notna(latest_s11["j"]) else None,
            delta_color="off",
        )
        k4.metric(
            label="Pure Markup Expansion (Δh_markup)",
            value=f"{dh_mkp:+.2f} pp" if dh_mkp is not None else "—",
            delta="Actual minus constant-m counterfactual",
            delta_color="off",
        )
    else:
        for col, lbl in zip(
            [k1, k2, k3, k4],
            [
                "Corporate S11 Markup",
                "Cumulative S11 Profit Share Δ",
                "Cost-Ratio Pass-Through",
                "Pure Markup Expansion",
            ],
        ):
            col.metric(label=lbl, value="—")

    st.divider()

    # -----------------------------------------------------------------------
    # CHART 1: CORPORATE VS. ECONOMY-WIDE MARKUP TREND (1995–LATEST)
    # -----------------------------------------------------------------------
    st.subheader("1. Corporate (S11) vs. Economy-Wide Kaleckian Markup Trend (1995–Latest)")

    fig1 = go.Figure()
    if not s11_valid.empty:
        fig1.add_trace(
            go.Scatter(
                x=s11_valid["year"],
                y=s11_valid["m_corp_s11"] * 100.0,
                name="Corporate S11 Markup — B2G / (D1 + P2)",
                mode="lines+markers",
                line=dict(color=EUROSTAT_BLUE, width=2.8),
                marker=dict(size=5),
                hovertemplate="<b>Corporate S11</b><br>Year: %{x}<br>Markup: %{y:.2f}%<extra></extra>",
            )
        )

    tot_df = a64_markups[a64_markups["nace_r2"] == "TOTAL"].sort_values("year")
    adj_lbl = "Adjusted" if use_adjusted else "Unadjusted"
    if not tot_df.empty and tot_df[m_col_a64].notna().any():
        fig1.add_trace(
            go.Scatter(
                x=tot_df["year"],
                y=tot_df[m_col_a64] * 100.0,
                name=f"Total Economy ({adj_lbl}, incl. Real Estate)",
                mode="lines+markers",
                line=dict(color=EUROSTAT_GOLD, width=2.2),
                marker=dict(size=4),
                hovertemplate=f"<b>Total Economy ({adj_lbl})</b><br>Year: %{{x}}<br>Markup: %{{y:.2f}}%<extra></extra>",
            )
        )

    if not ex_re_markups.empty and ex_re_markups[m_col_a64].notna().any():
        ex_sorted = ex_re_markups.sort_values("year")
        fig1.add_trace(
            go.Scatter(
                x=ex_sorted["year"],
                y=ex_sorted[m_col_a64] * 100.0,
                name=f"Total Economy ex-Real Estate L68 ({adj_lbl})",
                mode="lines+markers",
                line=dict(color=EUROSTAT_TEAL, width=2.2, dash="dash"),
                marker=dict(size=4),
                hovertemplate=f"<b>Economy ex-L68 ({adj_lbl})</b><br>Year: %{{x}}<br>Markup: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig1.add_vline(
        x=base_year,
        line_dash="dot",
        line_color="#666666",
        annotation_text=f"Base ({base_year})",
        annotation_position="top right",
    )
    fig1.update_layout(
        xaxis_title="Year",
        yaxis_title="Gross Kaleckian Markup m (%)",
        hovermode="x unified",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=20, t=50, b=30),
    )
    st.plotly_chart(fig1, width="stretch")

    st.divider()

    # -----------------------------------------------------------------------
    # CHART 2: GREEDFLATION VS. PASS-THROUGH COUNTERFACTUAL (S11, 2015–LATEST)
    # -----------------------------------------------------------------------
    st.subheader(
        f"2. Greedflation vs. Pass-Through Counterfactual — Corporate S11 (Base = {base_year})"
    )

    cf_plot = s11_valid[s11_valid["year"] >= min(2015, base_year)].dropna(
        subset=["h_actual", "h_const_m"]
    )
    if not cf_plot.empty:
        fig2 = go.Figure()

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

        # Constant-markup counterfactual baseline (plotted first so fill='tonexty' shades gap)
        fig2.add_trace(
            go.Scatter(
                x=cf_plot["year"],
                y=cf_plot["h_const_m"] * 100.0,
                name=f"Constant-Markup Counterfactual (m fixed at {base_year})",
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

        # Actual profit share with shaded gap (delta_h_markup)
        fill_rgba = "rgba(204, 163, 0, 0.22)"
        fig2.add_trace(
            go.Scatter(
                x=cf_plot["year"],
                y=cf_plot["h_actual"] * 100.0,
                name="Actual S11 Profit Share (h_actual)",
                mode="lines+markers",
                line=dict(color=EUROSTAT_BLUE, width=3.0),
                marker=dict(size=7),
                fill="tonexty",
                fillcolor=fill_rgba,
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

        fig2.add_vline(
            x=base_year,
            line_dash="dot",
            line_color="#555555",
            annotation_text=f"Base ({base_year})",
            annotation_position="top left",
        )
        fig2.update_layout(
            xaxis_title="Year",
            yaxis_title="Corporate S11 Profit Share h = B2G / (D1 + B2G) (%)",
            hovermode="x unified",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=20, t=50, b=30),
        )
        st.plotly_chart(fig2, width="stretch")
        st.caption(
            "Shaded area = pure markup contribution (`Δh_markup = h_actual − h_const_m`). "
            "Movement along the dashed line = mechanical profit-share shift from a changing intermediate-to-wage cost ratio `j = P2/D1` under a constant percentage markup (`Δh_cost_ratio`)."
        )
    else:
        st.info(
            f"Corporate S11 counterfactual requires valid data in base year {base_year} and subsequent years."
        )

    st.divider()

    # -----------------------------------------------------------------------
    # CHART 3: SECTORAL MARKUP SHIFTS (NACE A*64)
    # -----------------------------------------------------------------------
    st.subheader(
        f"3. Sectoral Kaleckian Markup Shifts — NACE A*64 ({base_year} → {comp_year}, {adj_lbl})"
    )

    if not a64_markups.empty:
        base_sec = a64_markups[a64_markups["year"] == base_year][
            [
                "nace_r2",
                "nace_label",
                "sector_group",
                "is_leaf_a64",
                m_col_a64,
                "flag_any_distorted",
                "flag_real_estate",
                "flag_low_sal_share",
                "flag_neg_b2g_adj",
            ]
        ].rename(
            columns={
                m_col_a64: "m_base",
                "flag_any_distorted": "flag_base",
            }
        )
        comp_sec = a64_markups[a64_markups["year"] == comp_year][
            ["nace_r2", m_col_a64, "flag_any_distorted"]
        ].rename(columns={m_col_a64: "m_comp", "flag_any_distorted": "flag_comp"})

        sec_delta = base_sec.merge(comp_sec, on="nace_r2", how="inner")
        sec_delta["flagged"] = sec_delta["flag_base"] | sec_delta["flag_comp"]
        sec_delta["delta_m_pp"] = (sec_delta["m_comp"] - sec_delta["m_base"]) * 100.0
        sec_delta = sec_delta.dropna(subset=["delta_m_pp"])

        if sector_preset.startswith("Systemically"):
            sec_delta = sec_delta[sec_delta["nace_r2"].isin(SYSTEMIC_SECTORS)]
        else:
            sec_delta = sec_delta[sec_delta["is_leaf_a64"]]

        if exclude_flagged:
            sec_delta = sec_delta[~sec_delta["flagged"]]

        sec_delta = sec_delta.sort_values("delta_m_pp", ascending=True)

        if not sec_delta.empty:
            sec_delta["short_label"] = sec_delta.apply(
                lambda r: f"{r['nace_r2']} — {str(r['nace_label'])[:46]}{'…' if len(str(r['nace_label'])) > 46 else ''}",
                axis=1,
            )

            fig3 = go.Figure()
            for grp, color in SECTOR_GROUP_COLORS.items():
                gdf = sec_delta[sec_delta["sector_group"] == grp]
                if gdf.empty:
                    continue
                fig3.add_trace(
                    go.Bar(
                        y=gdf["short_label"],
                        x=gdf["delta_m_pp"],
                        name=grp,
                        orientation="h",
                        marker_color=color,
                        text=[f"{v:+.1f} pp" for v in gdf["delta_m_pp"]],
                        textposition="outside",
                        customdata=np.stack(
                            [
                                gdf["nace_label"],
                                gdf["m_base"] * 100.0,
                                gdf["m_comp"] * 100.0,
                            ],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            f"{base_year} markup: %{{customdata[1]:.2f}}%<br>"
                            f"{comp_year} markup: %{{customdata[2]:.2f}}%<br>"
                            "Change: <b>%{x:+.2f} pp</b><extra></extra>"
                        ),
                    )
                )

            max_abs = max(sec_delta["delta_m_pp"].abs().max(), 2.0)
            fig3.add_vline(x=0, line_color="#444444", line_width=1)
            fig3.update_layout(
                barmode="overlay",
                xaxis_title=f"Markup change ({base_year} → {comp_year}, percentage points)",
                yaxis_title="",
                yaxis=dict(
                    categoryorder="array",
                    categoryarray=sec_delta["short_label"].tolist(),
                ),
                xaxis=dict(range=[min(sec_delta["delta_m_pp"].min(), 0) - max_abs * 0.18, max(sec_delta["delta_m_pp"].max(), 0) + max_abs * 0.22]),
                height=max(420, len(sec_delta) * 24 + 120),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=10, r=50, t=55, b=30),
            )
            st.plotly_chart(fig3, width="stretch")
        else:
            st.info(
                "No sectors match the current filter combination. Try turning off the flagged-sector filter or changing the comparison year."
            )

    # -----------------------------------------------------------------------
    # COLLAPSIBLE METHODOLOGY & DATA QUALITY AUDIT DRAWER
    # -----------------------------------------------------------------------
    with st.expander("🔍 Methodology & Data Quality Audit", expanded=False):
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
            """
        )

        # 1. Dataset coverage summary table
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
        st.markdown("**1. Dataset Coverage & Schema Audit**")
        st.dataframe(pd.DataFrame(cov_rows), width="stretch", hide_index=True)

        # Exact Kaleckian identity numeric check
        if not s11_valid.empty:
            id_err = (s11_valid["h_actual"] - s11_valid["h_identity"]).abs().max()
            st.caption(
                f"Kaleckian identity check across S11 rows: `max(|h_actual - h_identity|) = {id_err:.2e}`."
            )

        # 2. Accounting identity residuals > 1%
        st.markdown("**2. Accounting Identity Residuals Exceeding 1% (`|P1 - (P2 + D1 + B2A3G + D29X39)| / P1 > 0.01`)**")
        res_bad = a64_markups[a64_markups["flag_identity_residual"]][
            ["year", "nace_r2", "nace_label", "P1", "P2", "D1", "B2A3G", "D29X39", "identity_residual_pct"]
        ].sort_values("identity_residual_pct", ascending=False)
        if not res_bad.empty:
            st.dataframe(res_bad, width="stretch", hide_index=True)
        else:
            st.success("Zero rows exceed the 1% accounting identity residual threshold.")

        # 3. Flagged NACE sectors (latest comparison year)
        st.markdown(f"**3. Flagged NACE A*64 Sectors (in {comp_year})**")
        flagged_yr = a64_markups[
            (a64_markups["year"] == comp_year)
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
            st.info(f"No leaf NACE A*64 sectors flagged in {comp_year}.")

        # 4. CSV Downloads & API URLs
        st.markdown("**4. Export Processed Tables**")
        dl1, dl2 = st.columns(2)
        if not s11_cf.empty:
            dl1.download_button(
                "⬇️ Download S11 Counterfactual Table (CSV)",
                data=s11_cf.to_csv(index=False).encode("utf-8"),
                file_name=f"kalecki_s11_counterfactual_{selected_geo}_base{base_year}.csv",
                mime="text/csv",
                width="stretch",
            )
        if not a64_cf.empty:
            dl2.download_button(
                "⬇️ Download NACE A*64 Sectoral Markups (CSV)",
                data=a64_cf.to_csv(index=False).encode("utf-8"),
                file_name=f"kalecki_a64_markups_{selected_geo}_base{base_year}.csv",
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
