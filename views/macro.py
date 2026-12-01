"""Macro Overview & Cross-Indicators view (Inflation + GDP + Wages + Unemployment)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from eurostat_client import (
    GEO_LABELS,
    compute_adjusted_income_shares,
    compute_real_wage_growth,
    format_rate,
    month_to_quarter,
)
from views.shared import (
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_PURPLE,
    EUROSTAT_RED,
    EUROSTAT_TEAL,
    cached_employment_data,
    cached_gdp_data,
    cached_hicp_rates,
    cached_income_shares_data,
    cached_productivity_data,
    cached_unemployment_data,
    cached_wages_data,
    format_month_long,
    format_updated,
    render_banner,
)


def _latest_row(df: pd.DataFrame, geo: str) -> pd.Series | None:
    if df.empty:
        return None
    sub = df[df["geo"] == geo].sort_values("date")
    if sub.empty:
        return None
    return sub.iloc[-1]


def render_macro_section(
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render the unified Macroeconomic Overview combining Inflation, GDP, Wages, and Unemployment."""
    since_q = month_to_quarter(start_month)
    until_q = month_to_quarter(end_month)
    query_geos = tuple(dict.fromkeys([focus_geo, *selected_geos]))

    try:
        hicp_res = cached_hicp_rates(
            geos=query_geos,
            components=("TOTAL", "TOT_X_NRG_FOOD"),
            units=("RCH_A",),
            since=start_month,
            until=end_month,
        )
        gdp_res = cached_gdp_data(
            geos=query_geos,
            na_items=("B1GQ",),
            units=("CLV_PCH_SM", "CLV_PCH_PRE"),
            since_quarter=since_q,
            until_quarter=until_q,
        )
        wages_res = cached_wages_data(
            geos=query_geos,
            lcstructs=("D11",),
            sectors=("B-S",),
            units=("PCH_SM",),
            since_quarter=since_q,
            until_quarter=until_q,
        )
        une_res = cached_unemployment_data(
            geos=query_geos,
            ages=("TOTAL", "Y_LT25"),
            since=start_month,
            until=end_month,
        )
        prod_res = cached_productivity_data(
            geos=query_geos,
            na_items=("RLPR_PER",),
            units=("PCH_SM",),
            since_quarter=since_q,
            until_quarter=until_q,
        )
        shares_res = cached_income_shares_data(
            geos=query_geos,
            since_quarter=since_q,
            until_quarter=until_q,
        )
        emp_res = cached_employment_data(
            geos=query_geos,
            units=("THS_PER",),
            since_quarter=since_q,
            until_quarter=until_q,
        )
    except Exception as exc:
        st.error(f"Error fetching macroeconomic datasets from Eurostat API: {exc}")
        return

    hicp_all = hicp_res.data
    gdp_all = gdp_res.data
    wages_all = wages_res.data
    une_all = une_res.data
    prod_all = prod_res.data
    shares_all = shares_res.data
    adj_shares = compute_adjusted_income_shares(
        shares_df=shares_all, emp_df=emp_res.data, emp_unit="THS_PER"
    )

    hicp_tot = (
        hicp_all[(hicp_all["coicop18"] == "TOTAL") & (hicp_all["unit"] == "RCH_A")]
        if not hicp_all.empty
        else pd.DataFrame()
    )
    hicp_core = (
        hicp_all[
            (hicp_all["coicop18"] == "TOT_X_NRG_FOOD") & (hicp_all["unit"] == "RCH_A")
        ]
        if not hicp_all.empty
        else pd.DataFrame()
    )
    gdp_yoy = (
        gdp_all[(gdp_all["na_item"] == "B1GQ") & (gdp_all["unit"] == "CLV_PCH_SM")]
        if not gdp_all.empty
        else pd.DataFrame()
    )
    gdp_qoq = (
        gdp_all[(gdp_all["na_item"] == "B1GQ") & (gdp_all["unit"] == "CLV_PCH_PRE")]
        if not gdp_all.empty
        else pd.DataFrame()
    )
    wages_yoy = (
        wages_all[
            (wages_all["lcstruct"] == "D11")
            & (wages_all["nace_r2"] == "B-S")
            & (wages_all["unit"] == "PCH_SM")
        ]
        if not wages_all.empty
        else pd.DataFrame()
    )
    une_tot = (
        une_all[une_all["age"] == "TOTAL"] if not une_all.empty else pd.DataFrame()
    )
    une_youth = (
        une_all[une_all["age"] == "Y_LT25"] if not une_all.empty else pd.DataFrame()
    )
    prod_per = (
        prod_all[(prod_all["na_item"] == "RLPR_PER") & (prod_all["unit"] == "PCH_SM")]
        if not prod_all.empty
        else pd.DataFrame()
    )
    adj_shares_valid = (
        adj_shares[adj_shares["adj_wage_share_fc"].notna()]
        if not adj_shares.empty
        else pd.DataFrame()
    )

    real_wages = compute_real_wage_growth(
        wages_df=wages_all, hicp_df=hicp_all, lcstruct="D11", sector="B-S"
    )

    focus_label = GEO_LABELS.get(focus_geo, focus_geo)
    render_banner(
        kicker=(
            f"Eurostat Macroeconomic Monitor &nbsp;•&nbsp; {format_month_long(start_month)} "
            f"to {format_month_long(end_month)}"
        ),
        headline=f"{focus_label} — Macro Overview (Inflation, GDP, Wages & Unemployment)",
        subtitle_html=(
            "Cross-dataset view combining live Eurostat HICP (<code>prc_hicp_minr</code>), "
            "Quarterly GDP (<code>namq_10_gdp</code>), Labour Cost Index (<code>lc_lci_r2_q</code>), "
            "and Unemployment (<code>une_rt_m</code>)."
        ),
    )

    # --- 4-PILLAR MACRO SCORECARD ---
    r_hicp = _latest_row(hicp_tot, focus_geo)
    r_gdp = _latest_row(gdp_yoy, focus_geo)
    r_gdp_qoq = _latest_row(gdp_qoq, focus_geo)
    r_wage = _latest_row(wages_yoy, focus_geo)
    r_rw = _latest_row(real_wages, focus_geo)
    r_une = _latest_row(une_tot, focus_geo)
    r_youth = _latest_row(une_youth, focus_geo)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        label=f"HICP Inflation ({r_hicp['time'] if r_hicp is not None else '—'})",
        value=f"{r_hicp['value']:.1f}%" if r_hicp is not None else "—",
        delta=(
            f"Core: {_latest_row(hicp_core, focus_geo)['value']:.1f}%"
            if _latest_row(hicp_core, focus_geo) is not None
            else None
        ),
        delta_color="off",
    )
    k2.metric(
        label=f"Real GDP YoY ({r_gdp['time'] if r_gdp is not None else '—'})",
        value=f"{r_gdp['value']:+.1f}%" if r_gdp is not None else "—",
        delta=(
            f"QoQ: {r_gdp_qoq['value']:+.1f}%" if r_gdp_qoq is not None else None
        ),
        delta_color="off",
    )
    k3.metric(
        label=f"Nominal Wages YoY ({r_wage['time'] if r_wage is not None else '—'})",
        value=f"{r_wage['value']:+.1f}%" if r_wage is not None else "—",
        delta=(
            f"Real wages: {r_rw['real_wage_yoy']:+.1f}%"
            if r_rw is not None
            else None
        ),
        delta_color="off",
    )
    k4.metric(
        label=f"Unemployment ({r_une['time'] if r_une is not None else '—'})",
        value=f"{r_une['value']:.1f}%" if r_une is not None else "—",
        delta=(
            f"Youth (<25): {r_youth['value']:.1f}%" if r_youth is not None else None
        ),
        delta_color="off",
    )

    tab_panel, tab_rel, tab_table = st.tabs(
        [
            "📊 4-Pillar Macro Monitor",
            "⚖️ Economic Relationships (Growth vs. Inflation & Phillips Curve)",
            "📋 Cross-Country Macro Scorecard & APIs",
        ]
    )

    # --- TAB 1: 2x2 SYNCHRONIZED MACRO MONITOR ---
    with tab_panel:
        fig_grid = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                f"HICP Inflation (YoY %, {focus_label})",
                f"Real GDP Growth (YoY & QoQ %, {focus_label})",
                f"Nominal vs. Real Wage Growth (YoY %, {focus_label})",
                f"Unemployment Rate (% of labour force, {focus_label})",
            ),
            vertical_spacing=0.16,
            horizontal_spacing=0.08,
        )

        # Panel 1: HICP Total & Core
        h_f = hicp_tot[hicp_tot["geo"] == focus_geo].sort_values("date")
        hc_f = hicp_core[hicp_core["geo"] == focus_geo].sort_values("date")
        if not h_f.empty:
            fig_grid.add_trace(
                go.Scatter(
                    x=h_f["date"],
                    y=h_f["value"],
                    name="All-items HICP",
                    line=dict(color=EUROSTAT_GOLD, width=2.5),
                ),
                row=1,
                col=1,
            )
        if not hc_f.empty:
            fig_grid.add_trace(
                go.Scatter(
                    x=hc_f["date"],
                    y=hc_f["value"],
                    name="Core HICP",
                    line=dict(color=EUROSTAT_PURPLE, width=2, dash="dot"),
                ),
                row=1,
                col=1,
            )
        fig_grid.add_hline(y=2.0, line_dash="dash", line_color="#777777", row=1, col=1)

        # Panel 2: Real GDP YoY & QoQ
        g_y = gdp_yoy[gdp_yoy["geo"] == focus_geo].sort_values("date")
        g_q = gdp_qoq[gdp_qoq["geo"] == focus_geo].sort_values("date")
        if not g_y.empty:
            fig_grid.add_trace(
                go.Bar(
                    x=g_y["date"],
                    y=g_y["value"],
                    name="GDP YoY (%)",
                    marker_color=EUROSTAT_BLUE,
                    opacity=0.8,
                ),
                row=1,
                col=2,
            )
        if not g_q.empty:
            fig_grid.add_trace(
                go.Scatter(
                    x=g_q["date"],
                    y=g_q["value"],
                    name="GDP QoQ (%)",
                    mode="lines+markers",
                    line=dict(color="#1B2330", width=2),
                ),
                row=1,
                col=2,
            )
        fig_grid.add_hline(y=0, line_color="#666666", line_width=1, row=1, col=2)

        # Panel 3: Nominal & Real Wages
        rw_f = real_wages[real_wages["geo"] == focus_geo].sort_values("date")
        if not rw_f.empty:
            fig_grid.add_trace(
                go.Bar(
                    x=rw_f["date"],
                    y=rw_f["real_wage_yoy"],
                    name="Real Wages YoY (pp)",
                    marker_color=[
                        EUROSTAT_GREEN if v >= 0 else EUROSTAT_RED
                        for v in rw_f["real_wage_yoy"]
                    ],
                    opacity=0.75,
                ),
                row=2,
                col=1,
            )
            fig_grid.add_trace(
                go.Scatter(
                    x=rw_f["date"],
                    y=rw_f["nominal_wage_yoy"],
                    name="Nominal Wages YoY (%)",
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_BLUE, width=2.2),
                ),
                row=2,
                col=1,
            )
        fig_grid.add_hline(y=0, line_color="#666666", line_width=1, row=2, col=1)

        # Panel 4: Unemployment (Total & Youth)
        u_f = une_tot[une_tot["geo"] == focus_geo].sort_values("date")
        uy_f = une_youth[une_youth["geo"] == focus_geo].sort_values("date")
        if not u_f.empty:
            fig_grid.add_trace(
                go.Scatter(
                    x=u_f["date"],
                    y=u_f["value"],
                    name="Total Unemployment (%)",
                    line=dict(color=EUROSTAT_TEAL, width=2.5),
                ),
                row=2,
                col=2,
            )
        if not uy_f.empty:
            fig_grid.add_trace(
                go.Scatter(
                    x=uy_f["date"],
                    y=uy_f["value"],
                    name="Youth Unemployment (<25)",
                    line=dict(color=EUROSTAT_RED, width=1.8, dash="dot"),
                ),
                row=2,
                col=2,
            )

        fig_grid.update_layout(
            height=680,
            hovermode="x unified",
            showlegend=True,
            legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0),
            margin=dict(l=20, r=20, t=50, b=80),
        )
        st.plotly_chart(fig_grid, width="stretch")

        # Multi-country unemployment trend below
        st.divider()
        st.subheader("Unemployment Rate Comparison Across Selected Countries (%)")
        u_comp = une_tot[une_tot["geo"].isin(selected_geos)].sort_values("date")
        if not u_comp.empty:
            fig_u = px.line(
                u_comp,
                x="date",
                y="value",
                color="geo_name",
                labels={
                    "date": "Month",
                    "value": "Unemployment rate (% of labour force, SA)",
                    "geo_name": "Country / Area",
                },
                title=f"Monthly Seasonally Adjusted Unemployment Rate ({start_month} to {end_month})",
            )
            fig_u.update_layout(hovermode="x unified", height=400)
            st.plotly_chart(fig_u, width="stretch")

    # --- TAB 2: ECONOMIC RELATIONSHIPS ---
    with tab_rel:
        st.subheader("1. Growth vs. Inflation Quadrant (Cross-Country Latest Snapshot)")
        # Latest available GDP YoY & latest HICP YoY per country
        snap_rows = []
        for g in selected_geos:
            rh = _latest_row(hicp_tot, g)
            rg = _latest_row(gdp_yoy, g)
            ru = _latest_row(une_tot, g)
            rw_row = _latest_row(real_wages, g)
            if rh is not None and rg is not None:
                snap_rows.append(
                    {
                        "geo": g,
                        "Country / Area": GEO_LABELS.get(g, g),
                        "HICP YoY (%)": float(rh["value"]),
                        "Real GDP YoY (%)": float(rg["value"]),
                        "Unemployment (%)": float(ru["value"]) if ru is not None else None,
                        "Real Wage YoY (%)": float(rw_row["real_wage_yoy"])
                        if rw_row is not None
                        else None,
                        "Group": "Aggregate"
                        if g in ("EA", "EA21", "EA20", "EU27_2020")
                        else "Country",
                    }
                )
        if snap_rows:
            snap_df = pd.DataFrame(snap_rows)
            fig_quad = px.scatter(
                snap_df,
                x="Real GDP YoY (%)",
                y="HICP YoY (%)",
                text="geo",
                color="Group",
                color_discrete_map={"Aggregate": EUROSTAT_GOLD, "Country": EUROSTAT_BLUE},
                hover_name="Country / Area",
                hover_data=["Unemployment (%)", "Real Wage YoY (%)"],
                title="Real GDP Growth (YoY %) vs. HICP Inflation (YoY %) — Latest Available Period",
            )
            fig_quad.update_traces(textposition="top center", marker=dict(size=12))
            fig_quad.add_vline(x=0, line_dash="dot", line_color="#666666", annotation_text="0% GDP")
            fig_quad.add_hline(y=2.0, line_dash="dash", line_color="#666666", annotation_text="2.0% ECB Target")
            fig_quad.update_layout(height=440)
            st.plotly_chart(fig_quad, width="stretch")

        st.divider()

        st.subheader("2. Phillips Curve Explorer (Unemployment vs. Inflation)")
        pc_mode = st.radio(
            "View Phillips Curve",
            options=[
                f"Over Time ({focus_label})",
                "Cross-Country (Latest Available Snapshot)",
            ],
            horizontal=True,
            key="pc_mode",
        )
        if pc_mode.startswith("Over Time"):
            u_f = une_tot[une_tot["geo"] == focus_geo][["time", "date", "value"]].rename(
                columns={"value": "Unemployment (%)"}
            )
            h_f = hicp_tot[hicp_tot["geo"] == focus_geo][["time", "value"]].rename(
                columns={"value": "HICP YoY (%)"}
            )
            pc_df = u_f.merge(h_f, on="time", how="inner").sort_values("date")
            if not pc_df.empty:
                fig_pc = px.scatter(
                    pc_df,
                    x="Unemployment (%)",
                    y="HICP YoY (%)",
                    color="time",
                    hover_name="time",
                    title=f"Empirical Phillips Curve — {focus_label} ({pc_df['time'].iloc[0]} to {pc_df['time'].iloc[-1]})",
                )
                fig_pc.add_trace(
                    go.Scatter(
                        x=pc_df["Unemployment (%)"],
                        y=pc_df["HICP YoY (%)"],
                        mode="lines",
                        line=dict(color="rgba(14, 71, 203, 0.25)", width=1.5),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig_pc.add_hline(y=2.0, line_dash="dash", line_color="#777777")
                fig_pc.update_traces(marker=dict(size=9), selector=dict(mode="markers"))
                fig_pc.update_layout(height=440, showlegend=False)
                st.plotly_chart(fig_pc, width="stretch")
                st.caption("Points are connected chronologically across the selected time window.")
        else:
            if snap_rows:
                pc_cross = pd.DataFrame(snap_rows).dropna(subset=["Unemployment (%)"])
                if not pc_cross.empty:
                    fig_pc2 = px.scatter(
                        pc_cross,
                        x="Unemployment (%)",
                        y="HICP YoY (%)",
                        text="geo",
                        color="Group",
                        color_discrete_map={"Aggregate": EUROSTAT_GOLD, "Country": EUROSTAT_BLUE},
                        hover_name="Country / Area",
                        title="Cross-Country Phillips Curve — Latest Unemployment vs. HICP Inflation",
                    )
                    fig_pc2.update_traces(textposition="top center", marker=dict(size=12))
                    fig_pc2.add_hline(y=2.0, line_dash="dash", line_color="#777777")
                    fig_pc2.update_layout(height=440)
                    st.plotly_chart(fig_pc2, width="stretch")

    # --- TAB 3: CROSS-COUNTRY MACRO SCORECARD & APIS ---
    with tab_table:
        st.subheader("Unified Cross-Country Macroeconomic Scorecard (Latest Available)")
        score_rows = []
        for g in selected_geos:
            rh = _latest_row(hicp_tot, g)
            rc = _latest_row(hicp_core, g)
            rg = _latest_row(gdp_yoy, g)
            rgq = _latest_row(gdp_qoq, g)
            rw_nom = _latest_row(wages_yoy, g)
            rw_real = _latest_row(real_wages, g)
            ru = _latest_row(une_tot, g)
            rp = _latest_row(prod_per, g)
            r_adj = _latest_row(adj_shares_valid, g)
            score_rows.append(
                {
                    "Country / Area": GEO_LABELS.get(g, g),
                    "HICP YoY (%)": format_rate(rh["value"], rh["flag"]) if rh is not None else "—",
                    "Core HICP (%)": format_rate(rc["value"], rc["flag"]) if rc is not None else "—",
                    "Real GDP YoY (%)": format_rate(rg["value"], rg["flag"]) if rg is not None else "—",
                    "Real GDP QoQ (%)": format_rate(rgq["value"], rgq["flag"]) if rgq is not None else "—",
                    "Nominal Wages YoY (%)": format_rate(rw_nom["value"], rw_nom["flag"]) if rw_nom is not None else "—",
                    "Est. Real Wages YoY (%)": f"{rw_real['real_wage_yoy']:+.1f}" if rw_real is not None else "—",
                    "Productivity YoY (%)": format_rate(rp["value"], rp["flag"]) if rp is not None else "—",
                    "Adj. Wage Share (%)": f"{r_adj['adj_wage_share_fc']:.1f}" if r_adj is not None else "—",
                    "Adj. Profit Share (%)": f"{r_adj['adj_profit_share_fc']:.1f}" if r_adj is not None else "—",
                    "Unemployment (%)": format_rate(ru["value"], ru["flag"]) if ru is not None else "—",
                }
            )
        score_df = pd.DataFrame(score_rows)
        st.dataframe(score_df, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download Cross-Country Macro Scorecard (CSV)",
            data=score_df.to_csv(index=False).encode("utf-8"),
            file_name=f"eurostat_macro_scorecard_{end_month}.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Eurostat Datasets & API Sources")
        st.markdown(
            f"""
            * **Inflation (`{hicp_res.dataset}`):** updated `{format_updated(hicp_res.updated)}`
            * **Quarterly GDP (`{gdp_res.dataset}`):** updated `{format_updated(gdp_res.updated)}`
            * **Wages & Labour Costs (`{wages_res.dataset}`):** updated `{format_updated(wages_res.updated)}`
            * **Unemployment (`{une_res.dataset}`):** updated `{format_updated(une_res.updated)}`
            """
        )
        with st.expander("Inspect all 4 Eurostat API request URLs"):
            for name, res in [
                ("HICP (`prc_hicp_minr`)", hicp_res),
                ("GDP (`namq_10_gdp`)", gdp_res),
                ("Wages (`lc_lci_r2_q`)", wages_res),
                ("Unemployment (`une_rt_m`)", une_res),
            ]:
                st.caption(name)
                st.code(res.request_url, language="text")
