"""Wages & Productivity section: Real Wages (Consumer vs. Producer), ULC Decomposition & ECB Negotiated Wages."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import GEO_LABELS, month_to_quarter
from views.shared import (
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_ORANGE,
    EUROSTAT_PURPLE,
    EUROSTAT_RED,
    EUROSTAT_TEAL,
    render_banner,
    show_chart,
)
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
    LCI_SECTOR_LABELS,
    WagesDatasetResult,
    fetch_ecb_negotiated_wages,
    fetch_ecb_sa_hicp_monthly,
    fetch_ecb_wage_tracker,
    fetch_gdp_deflator_index,
    fetch_hicp_index_monthly,
    fetch_lci_components_and_sectors,
    fetch_lp_ulc_indices,
)

# ---------------------------------------------------------------------------
# Cached Loaders (1-hour TTL, fault-isolated)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_lp_ulc(geo: str) -> WagesDatasetResult:
    return fetch_lp_ulc_indices(geo=geo, since_quarter="2015-Q1")


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_gdp_def(geo: str) -> WagesDatasetResult:
    return fetch_gdp_deflator_index(geo=geo, since_quarter="2015-Q1")


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_hicp_idx(geo: str) -> WagesDatasetResult:
    return fetch_hicp_index_monthly(geo=geo, since_month="2015-01")


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_ecb_sa_hicp(geo: str) -> WagesDatasetResult:
    return fetch_ecb_sa_hicp_monthly(geo=geo, since_month="2015-01")


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_lci(geo: str) -> WagesDatasetResult:
    return fetch_lci_components_and_sectors(geo=geo, since_quarter="2015-Q1")


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_ecb_inw(geo: str) -> WagesDatasetResult:
    return fetch_ecb_negotiated_wages(geo=geo, start_quarter="2015-Q1")


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_ecb_ewt(geo: str) -> WagesDatasetResult:
    return fetch_ecb_wage_tracker(geo=geo, start_quarter="2020-Q1")


# ---------------------------------------------------------------------------
# Main Section Renderer
# ---------------------------------------------------------------------------


def render_wages_productivity_section(
    focus_geo: str,
    start_month: str,
    end_month: str,
) -> None:
    """Render the Wages & Productivity analytical section."""
    geo_label = GEO_LABELS.get(focus_geo, focus_geo)
    start_q = month_to_quarter(start_month)
    end_q = month_to_quarter(end_month)

    render_banner(
        kicker=f"Labour Costs · Real Wages · Productivity · ULC &nbsp;•&nbsp; {geo_label}",
        headline=f"{geo_label} — Wages & Productivity",
        subtitle_html=(
            "Consumer vs. Producer real wages (HICP vs. GDP deflator), exact Unit Labour Cost (ULC) "
            "decomposition (<code>namq_10_lp_ulc</code>), sectoral labour cost dynamics "
            "(<code>lc_lci_r2_q</code>), and ECB Negotiated Wages (<code>STS/INWR</code>)."
        ),
    )

    with st.spinner(f"Loading Eurostat & ECB wage and productivity series for {geo_label}..."):
        res_lp = _cached_lp_ulc(focus_geo)
        res_def = _cached_gdp_def(focus_geo)
        res_hicp = _cached_hicp_idx(focus_geo)
        res_ecb_sa_hicp = _cached_ecb_sa_hicp(focus_geo)
        res_lci = _cached_lci(focus_geo)
        res_inw = _cached_ecb_inw(focus_geo)
        res_ewt = _cached_ecb_ewt(focus_geo)

    all_results: list[WagesDatasetResult] = [
        res_lp,
        res_def,
        res_hicp,
        res_ecb_sa_hicp,
        res_lci,
        res_inw,
        res_ewt,
    ]

    # Controls row
    c_basis, c_baseq, c_hicp_sa, c_ulcmode = st.columns([1.3, 0.9, 1.4, 1.4])
    with c_basis:
        basis_choice = st.radio(
            "Productivity & Compensation Basis",
            options=["Per Hour Worked", "Per Person Employed"],
            index=0,
            horizontal=True,
            key="wp_basis",
        )
    use_hours = basis_choice == "Per Hour Worked"
    nulc_col = "NULC_HW" if use_hours else "NULC_PER"
    rlpr_col = "RLPR_HW" if use_hours else "RLPR_PER"
    basis_short = "per hour" if use_hours else "per person"

    avail_quarters = (
        sorted(res_lp.data.index.astype(str).tolist())
        if res_lp.status == "OK" and not res_lp.data.empty
        else ["2019-Q4"]
    )
    default_bq = "2019-Q4" if "2019-Q4" in avail_quarters else avail_quarters[0]

    with c_baseq:
        base_quarter = st.selectbox(
            "Index Base Quarter",
            options=avail_quarters,
            index=avail_quarters.index(default_bq),
            key="wp_base_quarter",
        )
    with c_hicp_sa:
        hicp_sa_choice = st.radio(
            "HICP Seasonal Adjustment",
            options=["Seasonally Adjusted (Default)", "Raw Unadjusted (NSA)"],
            index=0,
            horizontal=True,
            key="wp_hicp_sa",
        )
    with c_ulcmode:
        ulc_mode = st.radio(
            "ULC Growth Decomposition",
            options=["Exact Log-Growth (Δln)", "Standard YoY (%)"],
            index=0,
            horizontal=True,
            key="wp_ulc_mode",
        )
    use_sa_hicp = hicp_sa_choice.startswith("Seasonally")
    use_log_ulc = ulc_mode.startswith("Exact")

    # Resolve HICP monthly series (Official ECB SA -> chain-extended via Log-STL, or Log-STL, or Raw NSA)
    hicp_method_label = "Raw NSA"
    hicp_monthly_used = pd.DataFrame()
    if not use_sa_hicp:
        if res_hicp.status == "OK" and not res_hicp.data.empty:
            hicp_monthly_used = res_hicp.data
            hicp_method_label = "Raw Unadjusted (NSA) Eurostat HICP"
    else:
        eurostat_sa_df = pd.DataFrame()
        eurostat_sa_method = "Unavailable"
        if res_hicp.status == "OK" and not res_hicp.data.empty:
            eurostat_sa_df, eurostat_sa_method = seasonally_adjust_monthly_hicp(res_hicp.data)

        if res_ecb_sa_hicp.status == "OK" and not res_ecb_sa_hicp.data.empty:
            combined_sa, was_ext = chain_extend_sa_hicp(res_ecb_sa_hicp.data, eurostat_sa_df)
            hicp_monthly_used = combined_sa
            hicp_method_label = (
                f"ECB Official SA HICP (chain-extended via Log-STL after {res_ecb_sa_hicp.latest})"
                if was_ext
                else "ECB Official SA HICP"
            )
        else:
            hicp_monthly_used = eurostat_sa_df
            hicp_method_label = eurostat_sa_method

    # Compute core panel
    panel = pd.DataFrame()
    if (
        res_lp.status == "OK"
        and nulc_col in res_lp.data.columns
        and rlpr_col in res_lp.data.columns
    ):
        hicp_q = aggregate_monthly_hicp_to_quarterly(hicp_monthly_used) if not hicp_monthly_used.empty else pd.Series(dtype=float)
        gdp_def_s = res_def.data["value"] if res_def.status == "OK" and not res_def.data.empty else pd.Series(dtype=float)
        panel = compute_wages_productivity_panel(
            nulc_idx=res_lp.data[nulc_col],
            rlpr_idx=res_lp.data[rlpr_col],
            hicp_q_idx=hicp_q,
            gdp_def_idx=gdp_def_s,
            base_quarter=base_quarter,
        )
    else:
        st.warning(
            f"Eurostat `namq_10_lp_ulc` series (`{nulc_col}` / `{rlpr_col}`) are unavailable for {geo_label}. "
            "Try switching basis (Hours vs. Persons) or inspect the Data Quality drawer below."
        )

    panel_w = (
        panel[(panel["quarter"] >= start_q) & (panel["quarter"] <= end_q)]
        if not panel.empty
        else pd.DataFrame()
    )

    # -----------------------------------------------------------------------
    # Top KPI Strip (4 compact cards with clean st.caption sub-labels)
    # -----------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    latest_row = panel.dropna(subset=["comp_yoy", "prod_yoy", "nulc_yoy"]).iloc[-1] if not panel.empty and not panel.dropna(subset=["comp_yoy", "prod_yoy", "nulc_yoy"]).empty else None

    with k1:
        if latest_row is not None:
            q_lbl = str(latest_row["quarter"])
            st.metric("Nominal Compensation (YoY)", f"{latest_row['comp_yoy']:+.2f}%")
            st.caption(f"Derived {basis_short} · {q_lbl}")
        else:
            st.metric("Nominal Compensation (YoY)", "—")
            st.caption("Unavailable")

    with k2:
        if latest_row is not None and pd.notna(latest_row.get("w_real_consumer_yoy")):
            cum_rw = float(latest_row["w_real_consumer"]) - 100.0
            st.metric("Real Consumer Wage (YoY)", f"{latest_row['w_real_consumer_yoy']:+.2f}%")
            st.caption(f"HICP-deflated · {cum_rw:+.1f}% vs. {base_quarter}")
        else:
            st.metric("Real Consumer Wage (YoY)", "—")
            st.caption("HICP series unavailable")

    with k3:
        if latest_row is not None:
            cum_pr = float(latest_row["prod_real_idx"]) - 100.0
            st.metric("Real Productivity (YoY)", f"{latest_row['prod_yoy']:+.2f}%")
            st.caption(f"{basis_short.title()} · {cum_pr:+.1f}% vs. {base_quarter}")
        else:
            st.metric("Real Productivity (YoY)", "—")
            st.caption("Unavailable")

    with k4:
        if latest_row is not None:
            rulc_val = latest_row.get("rulc_idx")
            gap_val = latest_row.get("real_wage_prod_gap")
            st.metric("Nominal ULC (YoY)", f"{latest_row['nulc_yoy']:+.2f}%")
            if pd.notna(rulc_val) and pd.notna(gap_val):
                status_txt = "above prod." if gap_val > 0.5 else ("below prod." if gap_val < -0.5 else "aligned")
                st.caption(f"RULC idx: {rulc_val:.1f} ({status_txt}, {gap_val:+.1f} pts)")
            else:
                st.caption(f"Quarter: {latest_row['quarter']}")
        else:
            st.metric("Nominal ULC (YoY)", "—")
            st.caption("Unavailable")

    st.divider()

    # -----------------------------------------------------------------------
    # Chart 1: Real Wages vs. Labor Productivity (base_quarter = 100)
    # -----------------------------------------------------------------------
    st.subheader(f"1. Real Wages vs. Labour Productivity ({base_quarter} = 100)")
    if not panel_w.empty and panel_w["prod_real_idx"].notna().any():
        fig1 = go.Figure()

        # Subtle shaded terms-of-trade wedge between Consumer and Producer Real Wages
        both_rw = panel_w.dropna(subset=["w_real_consumer", "w_real_producer"])
        if not both_rw.empty:
            fig1.add_trace(
                go.Scatter(
                    x=both_rw["quarter"],
                    y=both_rw["w_real_consumer"],
                    mode="lines",
                    name="Consumer Real Wage (HICP-deflated)",
                    line=dict(color=EUROSTAT_BLUE, width=2.4),
                    hovertemplate="<b>Consumer Real Wage</b><br>%{x}: %{y:.1f}<extra></extra>",
                )
            )
            fig1.add_trace(
                go.Scatter(
                    x=both_rw["quarter"],
                    y=both_rw["w_real_producer"],
                    mode="lines",
                    name="Producer Real Wage (GDP Deflator)",
                    fill="tonexty",
                    fillcolor="rgba(217, 107, 39, 0.14)",
                    line=dict(color=EUROSTAT_ORANGE, width=2.2, dash="dash"),
                    hovertemplate="<b>Producer Real Wage</b><br>%{x}: %{y:.1f}<extra></extra>",
                )
            )

        pr_s = panel_w.dropna(subset=["prod_real_idx"])
        fig1.add_trace(
            go.Scatter(
                x=pr_s["quarter"],
                y=pr_s["prod_real_idx"],
                mode="lines",
                name=f"Real Labour Productivity ({basis_short})",
                line=dict(color=EUROSTAT_GREEN, width=2.6),
                hovertemplate="<b>Real Productivity</b><br>%{x}: %{y:.1f}<extra></extra>",
            )
        )
        fig1.add_hline(y=100.0, line_dash="dot", line_color="#94A3B8", line_width=1.2)
        fig1.update_layout(
            hovermode="x unified",
            yaxis_title=f"Index ({base_quarter} = 100)",
            xaxis_title="Quarter",
            height=430,
            margin=dict(l=50, r=20, t=45, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        show_chart(
            fig1,
            info=(
                "**Why Consumer & Producer Real Wages Diverge**\n\n"
                "- **Consumer Real Wage** (`W / HICP`) measures household purchasing power, including imported energy and food.\n"
                "- **Producer Real Wage** (`W / GDP Deflator`) measures real labour cost relative to domestic output prices.\n"
                "- **Key caveat:** In `2020-Q2`, pandemic short-time-work schemes (`Kurzarbeit`) kept low-wage workers off hours/payrolls, causing an artificial upward spike in average wages and productivity per hour."
            ),
        )
        st.caption(
            f"Active HICP adjustment: **{hicp_method_label}**. "
            "Shaded band between Consumer Real Wage (HICP) and Producer Real Wage (GDP Deflator) isolates "
            "terms-of-trade / import-price wedges (e.g. energy shocks). When Producer Real Wage rises above "
            "Real Productivity, Real Unit Labour Costs (RULC) increase."
        )
    else:
        st.info("Insufficient data to plot Real Wages vs. Labour Productivity for this window.")

    # -----------------------------------------------------------------------
    # Chart 1B: Cumulative Real-Wage Gains / Losses vs. Labour Productivity
    # -----------------------------------------------------------------------
    st.subheader("1B. Cumulative Real-Wage Gains / Losses vs. Labour Productivity")
    cum_start_q = base_quarter
    if not panel.empty and panel["w_real_consumer"].notna().any():
        cw_col1, cw_col2 = st.columns([2.2, 1.2])
        with cw_col1:
            cum_preset = st.radio(
                "Accumulation Start Quarter",
                options=[
                    f"Sync with Base Quarter ({base_quarter})",
                    "Post-Pandemic Inflation Wave (2021-Q4)",
                    "Custom Quarter",
                ],
                index=0,
                horizontal=True,
                key="wp_cum_preset",
            )
        if cum_preset.startswith("Sync"):
            cum_start_q = base_quarter
        elif "2021-Q4" in cum_preset:
            cum_start_q = "2021-Q4" if "2021-Q4" in avail_quarters else base_quarter
        else:
            with cw_col2:
                cum_start_q = st.selectbox(
                    "Custom Start Quarter",
                    options=avail_quarters,
                    index=avail_quarters.index(base_quarter) if base_quarter in avail_quarters else 0,
                    key="wp_cum_custom_q",
                )

        cum_df = compute_cumulative_real_wage_gaps(panel, cum_start_quarter=cum_start_q)
        cum_df = cum_df[cum_df["quarter"] <= end_q] if not cum_df.empty else cum_df

        if not cum_df.empty:
            c_last = cum_df.iloc[-1]
            c_q = str(c_last["quarter"])
            m_tot = float(c_last["cum_consumer_total_pct"])
            m_dom = float(c_last["cum_domestic_pct"])
            m_t = float(c_last["cum_tot_pct"])
            m_mo = float(c_last["equiv_months_pay"])

            cm1, cm2, cm3 = st.columns(3)
            with cm1:
                st.metric("Net Cumulative Consumer Wage Gap", f"{m_tot:+.1f}% of 1 yr wage")
                st.caption(f"≈ {m_mo:+.2f} months of base-period pay ({cum_start_q} → {c_q})")
            with cm2:
                st.metric("Domestic Distribution (Labour vs. Capital)", f"{m_dom:+.1f}% of 1 yr wage")
                st.caption("Cumulative Producer Real Wage − Productivity")
            with cm3:
                st.metric("Terms-of-Trade Component (Import Prices)", f"{m_t:+.1f}% of 1 yr wage")
                st.caption("Cumulative Consumer − Producer Real Wage")

            fig1b = go.Figure()
            fig1b.add_trace(
                go.Bar(
                    x=cum_df["quarter"],
                    y=cum_df["cum_domestic_pct"],
                    name="Domestic Distribution (Producer Wage − Prod.)",
                    marker_color="#2563EB",
                    hovertemplate=(
                        "<b>Domestic Distribution</b><br>%{x}: %{y:+.2f}% of 1 yr wage<extra></extra>"
                    ),
                )
            )
            fig1b.add_trace(
                go.Bar(
                    x=cum_df["quarter"],
                    y=cum_df["cum_tot_pct"],
                    name="Terms-of-Trade Wedge (Consumer − Producer Wage)",
                    marker_color="#F59E0B",
                    hovertemplate=(
                        "<b>Terms-of-Trade Wedge</b><br>%{x}: %{y:+.2f}% of 1 yr wage<extra></extra>"
                    ),
                )
            )
            fig1b.add_trace(
                go.Scatter(
                    x=cum_df["quarter"],
                    y=cum_df["cum_consumer_total_pct"],
                    mode="lines+markers",
                    name="Total Cumulative Consumer Gap",
                    line=dict(color="#1B2330", width=2.6),
                    marker=dict(size=5),
                    customdata=cum_df["equiv_months_pay"],
                    hovertemplate=(
                        "<b>Total Cumulative Consumer Gap</b><br>"
                        "%{x}: %{y:+.2f}% of 1 yr wage (%{customdata:+.2f} months of pay)<extra></extra>"
                    ),
                )
            )
            fig1b.add_hline(y=0.0, line_color="#64748B", line_width=1.2)
            fig1b.update_layout(
                barmode="relative",
                hovermode="x unified",
                yaxis_title="Cumulative Transfer (% of 1 Annual Base Wage)",
                xaxis_title="Quarter",
                xaxis=dict(automargin=True, tickangle=-45),
                height=430,
                margin=dict(l=55, r=20, t=45, b=65),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig1b,
                info=(
                    "**How to Interpret Cumulative Transfers**\n\n"
                    "- **Stock vs. Flow:** Even if real wages later return to the productivity line, the *area* spent below it represents permanent foregone purchasing power.\n"
                    "- **Unit intuition:** Every `−4` index points sustained for 4 quarters equals `−4%` of one annual wage (`−0.48` months of pay).\n"
                    "- **Tip:** Switch the start quarter to `2021-Q4` to isolate the post-pandemic inflation wave without the 2020 lockdown composition spike."
                ),
            )
            st.caption(
                f"Accumulated from `{cum_start_q}` (= 0.0%). Positive values indicate cumulative real-wage gains "
                "above labour productivity; negative values indicate cumulative purchasing-power losses that are "
                "**not** erased by a later level catch-up. Exact identity: Total = Domestic Distribution + Terms-of-Trade."
            )
        else:
            st.info(f"No overlapping quarters available from `{cum_start_q}` onward.")
    else:
        st.info("Insufficient data to compute cumulative real-wage gains/losses.")

    # -----------------------------------------------------------------------
    # Chart 2: Unit Labor Cost Decomposition (YoY %)
    # -----------------------------------------------------------------------
    st.subheader("2. Unit Labour Cost (ULC) Growth Decomposition (YoY %)")
    expand_ulc_full = st.checkbox(
        f"Expand Chart 2 to full selected window ({start_q} → {end_q}) instead of syncing with Chart 1B ({cum_start_q} → {end_q})",
        value=False,
        key="wp_ulc_expand_full",
    )
    if not panel.empty:
        c_col = "comp_log_yoy" if use_log_ulc else "comp_yoy"
        p_col = "prod_drag_log_yoy" if use_log_ulc else "prod_drag_yoy"
        n_col = "nulc_log_yoy" if use_log_ulc else "nulc_yoy"
        def_col = "gdp_deflator_log_yoy" if use_log_ulc else "gdp_deflator_yoy"
        rulc_gap_col = "rulc_log_growth_pp" if use_log_ulc else "rulc_growth_pp"

        ulc_window = slice_ulc_chart_window(
            panel,
            cum_start_quarter=cum_start_q,
            end_quarter=end_q,
            sync_with_cum=not expand_ulc_full,
            fallback_start_quarter=start_q,
        )
        d_df = ulc_window.dropna(subset=[c_col, p_col, n_col])
        if not d_df.empty:
            fig2 = go.Figure()
            fig2.add_trace(
                go.Bar(
                    x=d_df["quarter"],
                    y=d_df[c_col],
                    name=f"Nominal Compensation Growth ({basis_short}, +)",
                    marker_color="#2563EB",
                    hovertemplate="<b>Compensation</b>: %{y:+.2f}%<extra></extra>",
                )
            )
            fig2.add_trace(
                go.Bar(
                    x=d_df["quarter"],
                    y=d_df[p_col],
                    name="Productivity Contribution (inverted, −)",
                    marker_color="#10B981",
                    hovertemplate="<b>Productivity drag</b>: %{y:+.2f} pp<extra></extra>",
                )
            )
            fig2.add_trace(
                go.Scatter(
                    x=d_df["quarter"],
                    y=d_df[n_col],
                    mode="lines+markers",
                    name="Nominal ULC Growth",
                    line=dict(color="#1B2330", width=2.6),
                    marker=dict(size=5),
                    customdata=d_df[rulc_gap_col],
                    hovertemplate=(
                        "<b>Nominal ULC Growth</b>: %{y:+.2f}%<br>"
                        "<b>ULC − GDP Deflator (Real ULC Δ)</b>: %{customdata:+.2f} pp<extra></extra>"
                    ),
                )
            )
            if def_col in d_df.columns and d_df[def_col].notna().any():
                def_sub = d_df.dropna(subset=[def_col])
                fig2.add_trace(
                    go.Scatter(
                        x=def_sub["quarter"],
                        y=def_sub[def_col],
                        mode="lines",
                        name="GDP Deflator Growth (YoY %)",
                        line=dict(color=EUROSTAT_ORANGE, width=2.5, dash="dash"),
                        hovertemplate="<b>GDP Deflator Growth</b>: %{y:+.2f}%<extra></extra>",
                    )
                )
            fig2.add_hline(y=0, line_color="#64748B", line_width=1)
            fig2.add_hline(
                y=2.0,
                line_dash="dot",
                line_color="rgba(120, 120, 120, 0.6)",
                line_width=1.2,
                annotation_text="2.0% ECB benchmark",
                annotation_position="top left",
                annotation=dict(yshift=6, font=dict(color="rgba(120, 120, 120, 0.85)", size=11)),
            )
            fig2.update_layout(
                barmode="relative",
                hovermode="x unified",
                yaxis_title="YoY Growth / Contribution (% / pp)",
                xaxis_title="Quarter",
                xaxis=dict(automargin=True, tickangle=-45),
                height=440,
                margin=dict(l=55, r=20, t=45, b=65),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig2,
                info=(
                    "**Why Central Banks Watch ULC vs. GDP Deflator**\n\n"
                    "- **Rule of thumb:** Nominal wage growth of `3.5%` with `1.5%` productivity growth yields `2.0%` ULC growth — consistent with the ECB's 2% inflation target if profit markups stay constant.\n"
                    "- **Distribution signal (`ULC − GDP Deflator`):** Tracks the quarterly change in Real Unit Labour Costs (domestic wage share pressure). Negative values indicate domestic prices outpacing ULC (profit-margin expansion).\n"
                    "- **Caveat:** Short-term productivity dips during recessions mechanically push ULC up (labour hoarding) even when wage settlements are cooling."
                ),
            )
            max_resid = float(d_df["ulc_log_resid" if use_log_ulc else "ulc_decomp_resid"].abs().max())
            st.caption(
                f"Decomposition mode: **{ulc_mode}** (max identity residual = `{max_resid:.4f}` pp). "
                "When the orange dashed **GDP Deflator** line sits above **Nominal ULC**, domestic prices are "
                "outpacing unit labour costs (Real ULC falls / profit share expands). When **Nominal ULC** rises "
                "above the **GDP Deflator**, labour is clawing back domestic income share."
            )
        else:
            st.info("No YoY ULC observations available in the selected window.")

    # -----------------------------------------------------------------------
    # Chart 3 & Chart 4 side-by-side (or stacked full width for crisp readability)
    # -----------------------------------------------------------------------
    st.subheader("3. Negotiated vs. Realized Wages (YoY %)")
    fig3 = go.Figure()
    lci_df = res_lci.data if res_lci.status == "OK" else pd.DataFrame()
    lci_bs = pd.DataFrame()
    if not lci_df.empty:
        lci_bs = lci_df[
            (lci_df["nace_r2"] == "B-S")
            & (lci_df["unit"] == "PCH_SM")
            & (lci_df["time"] >= start_q)
            & (lci_df["time"] <= end_q)
        ].sort_values("time")

        for code, lbl, col_c, dash_s in [
            ("D11", "Eurostat LCI: Wages & Salaries (D11)", EUROSTAT_BLUE, "solid"),
            ("D12_D4_MD5", "Eurostat LCI: Non-Wage Costs (D12)", EUROSTAT_ORANGE, "dot"),
        ]:
            sub = lci_bs[lci_bs["lcstruct"] == code]
            if not sub.empty:
                fig3.add_trace(
                    go.Scatter(
                        x=sub["time"],
                        y=sub["value"],
                        mode="lines+markers",
                        name=lbl,
                        line=dict(color=col_c, width=2.2, dash=dash_s),
                        marker=dict(size=5),
                    )
                )

    drift_note = ""
    if res_inw.status == "OK" and not res_inw.data.empty:
        inw_w = res_inw.data[(res_inw.data.index >= start_q) & (res_inw.data.index <= end_q)]
        if not inw_w.empty:
            fig3.add_trace(
                go.Scatter(
                    x=inw_w.index,
                    y=inw_w["negotiated_yoy"],
                    mode="lines+markers",
                    name="ECB Negotiated Wages (STS/INWR)",
                    line=dict(color=EUROSTAT_PURPLE, width=2.6),
                    marker=dict(size=6, symbol="diamond"),
                )
            )
            if not lci_bs.empty:
                d11_s = lci_bs[lci_bs["lcstruct"] == "D11"].set_index("time")["value"]
                drift = compute_wage_drift(d11_s, inw_w["negotiated_yoy"])
                if not drift.empty:
                    last_d = drift.iloc[-1]
                    drift_note = (
                        f" Latest Euro Area wage drift (`LCI D11 − ECB INWR`, {drift.index[-1]}): "
                        f"**{last_d['wage_drift_pp']:+.2f} pp**."
                    )

    if res_ewt.status == "OK" and not res_ewt.data.empty:
        ewt_w = res_ewt.data[res_ewt.data.index >= start_q]
        if not ewt_w.empty:
            fig3.add_trace(
                go.Scatter(
                    x=ewt_w.index,
                    y=ewt_w["ewt_yoy"],
                    mode="lines+markers",
                    name="ECB Wage Tracker (Forward-Looking)",
                    line=dict(color=EUROSTAT_RED, width=2.2, dash="dash"),
                )
            )

    if fig3.data:
        fig3.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
        fig3.update_layout(
            hovermode="x unified",
            yaxis_title="Annual Rate of Change (YoY %)",
            xaxis_title="Quarter",
            height=400,
            margin=dict(l=50, r=20, t=45, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        show_chart(
            fig3,
            info=(
                "**Reading Wage Drift & One-Off Effects**\n\n"
                "- **Negotiated wages** reflect multi-year collective bargaining agreements and move with a lag to past inflation.\n"
                "- **Positive wage drift** (realized `D11` > negotiated) signals tight labour markets, overtime, or bonuses.\n"
                "- **Caveat:** One-off tax-free inflation compensation bonuses (e.g. Germany's *Inflationsausgleichsprämie* in 2023–24) create sharp spikes followed by mechanical base-effect drops a year later."
            ),
        )
        if res_inw.status != "OK":
            st.caption(
                f"ECB Negotiated Wages (`STS/INWR`) is published for the Euro Area aggregate only "
                f"and is hidden for {geo_label}."
            )
        else:
            st.caption(
                f"Compares realized Eurostat LCI Wages & Salaries (`D11`) and Non-Wage Costs (`D12`) "
                f"against ECB Negotiated Wages (`STS/Q.I9.N.INWR.000000.3.ANR`).{drift_note}"
            )
    else:
        st.info(f"No `lc_lci_r2_q` wage component series available for {geo_label} in this window.")

    # -----------------------------------------------------------------------
    # Chart 4: Sectoral Labor Cost Dynamics (lc_lci_r2_q, YoY %)
    # -----------------------------------------------------------------------
    st.subheader("4. Sectoral Labour Cost Dynamics (Total Labour Cost, YoY %)")
    if not lci_df.empty:
        sec_codes = ["B-E", "F", "G-N", "O-S"]
        sec_colors = {
            "B-E": "#2563EB",
            "F": "#F59E0B",
            "G-N": "#10B981",
            "O-S": "#9333EA",
        }
        sec_df = lci_df[
            (lci_df["lcstruct"] == "D1_D4_MD5")
            & (lci_df["unit"] == "PCH_SM")
            & (lci_df["nace_r2"].isin(sec_codes))
            & (lci_df["time"] >= start_q)
            & (lci_df["time"] <= end_q)
        ].sort_values("time")

        if not sec_df.empty:
            fig4 = go.Figure()
            for sc in sec_codes:
                sub = sec_df[sec_df["nace_r2"] == sc]
                if not sub.empty:
                    fig4.add_trace(
                        go.Scatter(
                            x=sub["time"],
                            y=sub["value"],
                            mode="lines+markers",
                            name=LCI_SECTOR_LABELS[sc],
                            line=dict(color=sec_colors[sc], width=2.2),
                            marker=dict(size=5),
                        )
                    )
            fig4.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
            fig4.update_layout(
                hovermode="x unified",
                yaxis_title="Total Labour Cost YoY (%)",
                xaxis_title="Quarter",
                height=400,
                margin=dict(l=50, r=20, t=45, b=35),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig4,
                info=(
                    "**Why Sectoral Divergence Matters for Inflation**\n\n"
                    "- **Market Services (`G-N`)** are labour-intensive and least exposed to foreign competition, so high wage growth here passes through most directly into sticky core services inflation.\n"
                    "- **Industry (`B-E`)** faces global export competition and higher capital intensity, so cost spikes squeeze margins faster.\n"
                    "- **Public Services (`O-S`)** often lag private-sector settlements due to multi-year fiscal bargaining cycles."
                ),
            )
        else:
            st.info("No sectoral LCI series available for the selected window.")
    else:
        st.info("Eurostat `lc_lci_r2_q` sectoral data is unavailable.")

    # -----------------------------------------------------------------------
    # Collapsible Data Quality & Coverage Drawer + CSV Export
    # -----------------------------------------------------------------------
    with st.expander("Data Quality, Coverage & CSV Export", expanded=False):
        st.caption(f"Active HICP Seasonal Adjustment Method: **{hicp_method_label}**")
        audit_df = pd.DataFrame([r.audit_row() for r in all_results])
        st.dataframe(audit_df, width="stretch", hide_index=True)

        if not panel_w.empty:
            export_cols = [
                c
                for c in [
                    "quarter",
                    "w_nom_idx",
                    "w_real_consumer",
                    "w_real_producer",
                    "prod_real_idx",
                    "rulc_idx",
                    "comp_yoy",
                    "prod_yoy",
                    "nulc_yoy",
                    "comp_log_yoy",
                    "prod_log_yoy",
                    "nulc_log_yoy",
                ]
                if c in panel_w.columns
            ]
            st.download_button(
                "Download Wages & Productivity Panel (CSV)",
                data=panel_w[export_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"wages_productivity_{focus_geo}_{base_quarter}.csv",
                mime="text/csv",
            )
