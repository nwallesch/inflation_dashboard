"""Wages & Labour Costs section view (Eurostat ``lc_lci_r2_q`` + Real Wages via HICP)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import (
    GEO_LABELS,
    WAGE_COMPONENTS,
    WAGE_SECTORS,
    WAGE_UNITS,
    build_quarterly_table,
    compute_real_wage_growth,
    format_rate,
    month_to_quarter,
)
from views.shared import (
    show_chart,
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_RED,
    cached_hicp_rates,
    cached_wages_data,
    format_updated,
    prev_quarter_str,
    render_banner,
)


def _get_wage_point(
    df: pd.DataFrame, geo: str, lcstruct: str, sector: str, unit: str, quarter: str
) -> tuple[float | None, str]:
    sub = df[
        (df["geo"] == geo)
        & (df["lcstruct"] == lcstruct)
        & (df["nace_r2"] == sector)
        & (df["unit"] == unit)
        & (df["time"] == quarter)
    ]
    if sub.empty:
        return None, ""
    row = sub.iloc[0]
    return float(row["value"]), str(row["flag"])


def render_wages_section(
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render the quarterly Wages & Labour Costs section."""
    with st.sidebar:
        st.divider()
        st.subheader("Wages & Labour Cost Options")
        wage_component = st.selectbox(
            "Labour cost measure",
            options=list(WAGE_COMPONENTS.keys()),
            index=0,
            format_func=lambda c: WAGE_COMPONENTS[c],
            key="wage_lcstruct",
        )
        wage_sector = st.selectbox(
            "Economic sector (NACE Rev. 2)",
            options=list(WAGE_SECTORS.keys()),
            index=0,
            format_func=lambda s: WAGE_SECTORS[s],
            key="wage_sector",
        )
        wage_unit = st.selectbox(
            "Primary wage metric (charts)",
            options=list(WAGE_UNITS.keys()),
            index=0,
            format_func=lambda u: WAGE_UNITS[u],
            key="wage_unit",
        )

    since_q = month_to_quarter(start_month)
    until_q = month_to_quarter(end_month)
    end_p = pd.Period(until_q.replace("-", ""), freq="Q")
    min_table_p = end_p - 6
    fetch_since_q = min(since_q, f"{min_table_p.year}-Q{min_table_p.quarter}")
    # Corresponding start month for HICP so we can calculate real wage growth
    fetch_since_m = f"{min(int(start_month[:4]), min_table_p.year)}-01"

    query_geos = tuple(dict.fromkeys([focus_geo, *selected_geos]))
    query_lcstructs = tuple(WAGE_COMPONENTS.keys())
    query_sectors = tuple(WAGE_SECTORS.keys())
    query_units = tuple(dict.fromkeys(["PCH_SM", "PCH_PRE", wage_unit]))

    try:
        wages_res = cached_wages_data(
            geos=query_geos,
            lcstructs=query_lcstructs,
            sectors=query_sectors,
            units=query_units,
            since_quarter=fetch_since_q,
            until_quarter=until_q,
        )
        hicp_res = cached_hicp_rates(
            geos=query_geos,
            components=("TOTAL",),
            units=("RCH_A",),
            since=fetch_since_m,
            until=end_month,
        )
    except Exception as exc:
        st.error(f"Error fetching wages data from Eurostat API: {exc}")
        return

    wages_all = wages_res.data
    if wages_all.empty:
        st.warning("Eurostat returned no Labour Cost Index data for this selection.")
        return

    wages_df = wages_all[
        (wages_all["time"] >= since_q) & (wages_all["time"] <= until_q)
    ].copy()

    # Compute quarterly real wage growth (Nominal YoY - Quarterly HICP YoY)
    real_wages_all = compute_real_wage_growth(
        wages_df=wages_all,
        hicp_df=hicp_res.data,
        lcstruct=wage_component,
        sector=wage_sector,
    )
    real_wages_df = (
        real_wages_all[
            (real_wages_all["time"] >= since_q) & (real_wages_all["time"] <= until_q)
        ].copy()
        if not real_wages_all.empty
        else pd.DataFrame()
    )

    focus_w = wages_all[
        (wages_all["geo"] == focus_geo)
        & (wages_all["lcstruct"] == wage_component)
        & (wages_all["nace_r2"] == wage_sector)
        & (wages_all["unit"] == "PCH_SM")
    ]
    ref_q = focus_w["time"].max() if not focus_w.empty else wages_all["time"].max()
    prev_q = prev_quarter_str(ref_q)

    focus_label = GEO_LABELS.get(focus_geo, focus_geo)
    nom_val, nom_flag = _get_wage_point(
        wages_all, focus_geo, "D11", wage_sector, "PCH_SM", ref_q
    )
    prev_nom, _ = _get_wage_point(
        wages_all, focus_geo, "D11", wage_sector, "PCH_SM", prev_q
    )

    rw_focus_ref = (
        real_wages_all[
            (real_wages_all["geo"] == focus_geo) & (real_wages_all["time"] == ref_q)
        ]
        if not real_wages_all.empty
        else pd.DataFrame()
    )
    real_val = (
        float(rw_focus_ref["real_wage_yoy"].iloc[0]) if not rw_focus_ref.empty else None
    )
    hicp_q_val = (
        float(rw_focus_ref["hicp_yoy"].iloc[0]) if not rw_focus_ref.empty else None
    )

    if nom_val is not None:
        headline = f"{focus_label} nominal wages & salaries up {nom_val:.1f}% YoY in {ref_q}"
        rw_txt = (
            f" With quarterly HICP inflation averaging <strong>{hicp_q_val:.1f}%</strong>, "
            f"estimated real wage growth stood at <strong>{real_val:+.1f}%</strong>."
            if (real_val is not None and hicp_q_val is not None)
            else ""
        )
        sub_html = (
            f"Calendar-adjusted hourly wages & salaries ({WAGE_SECTORS[wage_sector]}) rose "
            f"<strong>{nom_val:+.1f}% YoY</strong> in {ref_q}"
            + (
                f" (vs. <strong>{prev_nom:+.1f}%</strong> in {prev_q})."
                if prev_nom is not None
                else "."
            )
            + rw_txt
        )
    else:
        headline = f"Eurostat Wages & Labour Costs — {focus_label}"
        sub_html = f"Selected window: {since_q} to {until_q}."

    render_banner(
        kicker=(
            f"Eurostat Labour Cost Index (lc_lci_r2_q) &nbsp;•&nbsp; {ref_q} "
            f"&nbsp;•&nbsp; API Updated: {format_updated(wages_res.updated)}"
        ),
        headline=headline,
        subtitle_html=sub_html,
    )

    tab_overview, tab_trends, tab_ranking, tab_data = st.tabs(
        [
            "Wages Release View",
            "Nominal vs. Real Wages & Trends",
            "Country Ranking & Heatmap",
            "Raw Data & API Explorer",
        ]
    )

    # --- TAB 1: WAGES RELEASE VIEW ---
    with tab_overview:
        c1, c2, c3, c4 = st.columns(4)
        for col, (label, lc_code) in zip(
            [c1, c2, c3],
            [
                ("Wages & Salaries (YoY)", "D11"),
                ("Total Labour Cost (YoY)", "D1_D4_MD5"),
                ("Non-Wage Labour Costs (YoY)", "D12_D4_MD5"),
            ],
        ):
            cur, flag = _get_wage_point(
                wages_all, focus_geo, lc_code, wage_sector, "PCH_SM", ref_q
            )
            prv, _ = _get_wage_point(
                wages_all, focus_geo, lc_code, wage_sector, "PCH_SM", prev_q
            )
            val_txt = f"{cur:+.1f}%{f' ({flag})' if flag else ''}" if cur is not None else "—"
            delta_txt = (
                f"{cur - prv:+.1f} pp vs. {prev_q}"
                if (cur is not None and prv is not None)
                else None
            )
            col.metric(label=label, value=val_txt, delta=delta_txt)

        # 4th KPI: Real Wage Growth
        rw_prev_row = (
            real_wages_all[
                (real_wages_all["geo"] == focus_geo) & (real_wages_all["time"] == prev_q)
            ]
            if not real_wages_all.empty
            else pd.DataFrame()
        )
        rw_prev = (
            float(rw_prev_row["real_wage_yoy"].iloc[0]) if not rw_prev_row.empty else None
        )
        c4.metric(
            label="Est. Real Wage Growth (YoY)",
            value=f"{real_val:+.1f}%" if real_val is not None else "—",
            delta=(
                f"{real_val - rw_prev:+.1f} pp vs. {prev_q}"
                if (real_val is not None and rw_prev is not None)
                else None
            ),
        )

        st.divider()

        # Sector breakdown horizontal bar chart
        sec_rows = []
        for sec_code in reversed(list(WAGE_SECTORS.keys())):
            val, flag = _get_wage_point(
                wages_all, focus_geo, wage_component, sec_code, "PCH_SM", ref_q
            )
            if val is not None:
                sec_rows.append(
                    {
                        "Sector": WAGE_SECTORS[sec_code],
                        "Rate": val,
                        "Label": f"{val:+.1f}%{f' ({flag})' if flag else ''}",
                        "Color": EUROSTAT_GOLD if sec_code == "B-S" else EUROSTAT_BLUE,
                    }
                )
        if sec_rows:
            sdf = pd.DataFrame(sec_rows)
            fig_sec = go.Figure(
                go.Bar(
                    x=sdf["Rate"],
                    y=sdf["Sector"],
                    orientation="h",
                    marker_color=sdf["Color"],
                    text=sdf["Label"],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Annual change: %{x:+.1f}%<extra></extra>",
                )
            )
            max_x = max(sdf["Rate"].max(), 0)
            min_x = min(sdf["Rate"].min(), 0)
            pad = max(1.0, (max_x - min_x) * 0.2)
            fig_sec.update_layout(
                title=f"{focus_label}: {WAGE_COMPONENTS[wage_component]} by Sector — {ref_q} (YoY %)",
                xaxis_title="Annual rate of change (%, calendar adjusted)",
                yaxis_title="",
                xaxis=dict(
                    range=[min_x - (pad if min_x < 0 else 0), max_x + pad], zeroline=True
                ),
                height=370,
                margin=dict(l=10, r=40, t=50, b=30),
            )
            show_chart(
                fig_sec,
                info=(
                    "**Labour Cost Growth by Economic Sector (YoY %)**\n\n"
                    "Shows calendar-adjusted year-on-year growth in the selected Labour Cost Index component "
                    "(`lc_lci_r2_q`) across NACE Rev. 2 sectors for the latest quarter, highlighting which "
                    "industries are driving wage pressures."
                ),
            )

        st.subheader(f"Table 1 — {focus_label} Labour Cost Components (YoY %, QoQ %) — {WAGE_SECTORS[wage_sector]}")
        t1_sub = wages_all[
            (wages_all["geo"] == focus_geo) & (wages_all["nace_r2"] == wage_sector)
        ]
        t1 = build_quarterly_table(
            df=t1_sub,
            row_col="lcstruct",
            row_labels=WAGE_COMPONENTS,
            row_order=list(WAGE_COMPONENTS.keys()),
            yoy_unit="PCH_SM",
            qoq_unit="PCH_PRE",
            ref_quarter=ref_q,
            n_recent_quarters=6,
            index_col_name="Labour Cost Component",
        )
        if not t1.empty:
            st.dataframe(t1, width="stretch", hide_index=True)
            col_n1, col_d1 = st.columns([3, 1])
            col_n1.markdown(
                '<p class="euro-note">YoY rates are calendar adjusted (<code>CA</code>); '
                'QoQ rates are seasonally and calendar adjusted (<code>SCA</code>). '
                'Source dataset: <code>lc_lci_r2_q</code>.</p>',
                unsafe_allow_html=True,
            )
            col_d1.download_button(
                "⬇️ Download Wages Components (CSV)",
                data=t1.to_csv(index=False).encode("utf-8"),
                file_name=f"wages_components_{focus_geo}_{ref_q}.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()

        st.subheader(
            f"Table 2 — {WAGE_COMPONENTS[wage_component]} across Selected Countries ({WAGE_SECTORS[wage_sector]})"
        )
        t2_sub = wages_all[
            (wages_all["lcstruct"] == wage_component)
            & (wages_all["nace_r2"] == wage_sector)
            & (wages_all["geo"].isin(selected_geos))
        ]
        t2 = build_quarterly_table(
            df=t2_sub,
            row_col="geo",
            row_labels=GEO_LABELS,
            row_order=selected_geos,
            yoy_unit="PCH_SM",
            qoq_unit="PCH_PRE",
            ref_quarter=ref_q,
            n_recent_quarters=6,
            index_col_name="Country / Area",
        )
        if not t2.empty:
            st.dataframe(t2, width="stretch", hide_index=True)
            col_n2, col_d2 = st.columns([3, 1])
            col_n2.markdown(
                '<p class="euro-note"><code>p</code> = provisional, <code>e</code> = estimated. '
                'Note: Euro area aggregate maps to <code>EA21</code> for the latest quarterly release. '
                'Source dataset: <code>lc_lci_r2_q</code>.</p>',
                unsafe_allow_html=True,
            )
            col_d2.download_button(
                "⬇️ Download Country Wages Table (CSV)",
                data=t2.to_csv(index=False).encode("utf-8"),
                file_name=f"wages_countries_{wage_component}_{ref_q}.csv",
                mime="text/csv",
                width="stretch",
            )

    # --- TAB 2: NOMINAL VS REAL WAGES & TRENDS ---
    with tab_trends:
        st.subheader(f"Purchasing Power: Nominal Wages vs. HICP Inflation — {focus_label}")
        rw_focus = (
            real_wages_df[real_wages_df["geo"] == focus_geo].sort_values("date")
            if not real_wages_df.empty
            else pd.DataFrame()
        )
        if not rw_focus.empty:
            fig_rw = go.Figure()
            bar_colors = [
                EUROSTAT_GREEN if v >= 0 else EUROSTAT_RED
                for v in rw_focus["real_wage_yoy"]
            ]
            fig_rw.add_trace(
                go.Bar(
                    x=rw_focus["time"],
                    y=rw_focus["real_wage_yoy"],
                    name="Est. Real Wage Growth (pp)",
                    marker_color=bar_colors,
                    opacity=0.75,
                    hovertemplate="<b>Real Wage Growth</b><br>%{y:+.2f}%<extra></extra>",
                )
            )
            fig_rw.add_trace(
                go.Scatter(
                    x=rw_focus["time"],
                    y=rw_focus["nominal_wage_yoy"],
                    name=f"Nominal {WAGE_COMPONENTS[wage_component]} (YoY %)",
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_BLUE, width=2.5),
                    hovertemplate="<b>Nominal Wages</b><br>%{y:+.1f}%<extra></extra>",
                )
            )
            fig_rw.add_trace(
                go.Scatter(
                    x=rw_focus["time"],
                    y=rw_focus["hicp_yoy"],
                    name="Quarterly Avg. HICP Inflation (YoY %)",
                    mode="lines+markers",
                    line=dict(color=EUROSTAT_GOLD, width=2.5, dash="dot"),
                    hovertemplate="<b>HICP Inflation</b><br>%{y:+.1f}%<extra></extra>",
                )
            )
            fig_rw.add_hline(y=0, line_color="#555555", line_width=1)
            fig_rw.update_layout(
                hovermode="x unified",
                yaxis_title="Annual rate (%) / Real change (pp)",
                xaxis_title="Quarter",
                height=440,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig_rw,
                info=(
                    "**Nominal vs. Estimated Real Wage Growth (YoY %)**\n\n"
                    "Compares quarterly nominal wage growth (`lc_lci_r2_q`) against quarterly-averaged HICP "
                    "inflation (`prc_hicp_minr`). The difference estimates real purchasing-power gains (positive) "
                    "or losses (negative) for workers."
                ),
            )
            st.caption(
                "Green bars indicate wages outpacing inflation (purchasing power gains); "
                "red bars indicate inflation outpacing nominal wages."
            )
        else:
            st.info("Insufficient overlapping HICP and wage quarters to compute real wage growth.")

        st.divider()

        unit_label = WAGE_UNITS[wage_unit]
        st.subheader(f"Country Trends — {WAGE_COMPONENTS[wage_component]} ({unit_label})")
        c_ts = wages_df[
            (wages_df["geo"].isin(selected_geos))
            & (wages_df["lcstruct"] == wage_component)
            & (wages_df["nace_r2"] == wage_sector)
            & (wages_df["unit"] == wage_unit)
        ].sort_values("date")

        if not c_ts.empty:
            fig_ct = px.line(
                c_ts,
                x="time",
                y="value",
                color="geo_name",
                markers=True,
                labels={"time": "Quarter", "value": unit_label, "geo_name": "Country / Area"},
                title=f"{WAGE_COMPONENTS[wage_component]} ({WAGE_SECTORS[wage_sector]}) — {since_q} to {until_q}",
            )
            fig_ct.update_layout(hovermode="x unified", height=430)
            show_chart(
                fig_ct,
                info=(
                    "**Wage & Labour Cost Trends Across Countries**\n\n"
                    "Tracks quarterly labour cost growth or index levels (`lc_lci_r2_q`) for the selected "
                    "sector across countries, allowing direct comparison of nominal wage dynamics."
                ),
            )

        st.divider()

        st.subheader(f"Sector Trends — {focus_label} ({WAGE_COMPONENTS[wage_component]}, {unit_label})")
        sec_ts = wages_df[
            (wages_df["geo"] == focus_geo)
            & (wages_df["lcstruct"] == wage_component)
            & (wages_df["unit"] == wage_unit)
        ].sort_values("date")

        if not sec_ts.empty:
            fig_st = px.line(
                sec_ts,
                x="time",
                y="value",
                color="sector_name",
                markers=True,
                labels={"time": "Quarter", "value": unit_label, "sector_name": "NACE Sector"},
                title=f"{focus_label}: Wage Growth Across Economic Sectors",
            )
            fig_st.update_layout(hovermode="x unified", height=430)
            show_chart(
                fig_st,
                info=(
                    "**Wage Growth Across Economic Sectors Over Time**\n\n"
                    "Compares quarterly wage growth across Industry (`B-E`), Construction (`F`), Market "
                    "Services (`G-N`), and Public/Non-Market Services (`O-S`) within the focus country "
                    "(`lc_lci_r2_q`)."
                ),
            )

    # --- TAB 3: COUNTRY RANKING & HEATMAP ---
    with tab_ranking:
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            rank_basis = st.radio(
                "Ranking basis",
                options=["Nominal (selected metric)", "Estimated Real Wage Growth (YoY %)"],
                horizontal=True,
                key="wage_rank_basis",
            )
        avail_q = sorted(
            wages_df[
                (wages_df["lcstruct"] == wage_component)
                & (wages_df["nace_r2"] == wage_sector)
                & (wages_df["unit"] == wage_unit)
            ]["time"]
            .unique()
            .tolist()
        )
        with col_r2:
            rank_q = (
                st.selectbox(
                    "Quarter to rank",
                    options=avail_q,
                    index=len(avail_q) - 1,
                    key="wage_rank_q",
                )
                if avail_q
                else ref_q
            )

        if rank_basis.startswith("Estimated") and not real_wages_df.empty:
            rdf = real_wages_df[
                (real_wages_df["geo"].isin(selected_geos))
                & (real_wages_df["time"] == rank_q)
            ].sort_values("real_wage_yoy", ascending=True)
            if not rdf.empty:
                rdf["bar_color"] = [
                    EUROSTAT_GOLD
                    if g in (focus_geo, "EA", "EU27_2020")
                    else (EUROSTAT_GREEN if v >= 0 else EUROSTAT_RED)
                    for g, v in zip(rdf["geo"], rdf["real_wage_yoy"])
                ]
                fig_rk = go.Figure(
                    go.Bar(
                        x=rdf["real_wage_yoy"],
                        y=rdf["geo_name"],
                        orientation="h",
                        marker_color=rdf["bar_color"],
                        text=[f"{v:+.1f}%" for v in rdf["real_wage_yoy"]],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Real wage growth: %{x:+.2f}%<extra></extra>",
                    )
                )
                fig_rk.add_vline(x=0, line_color="#444444", line_width=1)
                fig_rk.update_layout(
                    title=f"Estimated Real Wage Growth Ranking — {rank_q} (YoY %)",
                    xaxis_title="Nominal wage YoY minus quarterly HICP YoY (%)",
                    yaxis_title="",
                    height=max(360, len(rdf) * 28 + 90),
                    margin=dict(l=10, r=40, t=50, b=30),
                )
                show_chart(
                    fig_rk,
                    info=(
                        "**Estimated Real Wage Growth Ranking (YoY %)**\n\n"
                        "Ranks countries by nominal wage growth (`lc_lci_r2_q`) minus quarterly HICP inflation "
                        "(`prc_hicp_minr`) in the selected quarter. Positive values indicate real purchasing-power gains."
                    ),
                )
            else:
                st.info("No real wage observations for that quarter.")
        else:
            rdf = wages_df[
                (wages_df["geo"].isin(selected_geos))
                & (wages_df["lcstruct"] == wage_component)
                & (wages_df["nace_r2"] == wage_sector)
                & (wages_df["unit"] == wage_unit)
                & (wages_df["time"] == rank_q)
            ].sort_values("value", ascending=True)
            if not rdf.empty:
                rdf["bar_color"] = rdf["geo"].map(
                    lambda g: EUROSTAT_GOLD
                    if g in (focus_geo, "EA", "EU27_2020")
                    else EUROSTAT_BLUE
                )
                fig_rk = go.Figure(
                    go.Bar(
                        x=rdf["value"],
                        y=rdf["geo_name"],
                        orientation="h",
                        marker_color=rdf["bar_color"],
                        text=[format_rate(v, f) for v, f in zip(rdf["value"], rdf["flag"])],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Value: %{x:.1f}<extra></extra>",
                    )
                )
                fig_rk.update_layout(
                    title=f"{WAGE_COMPONENTS[wage_component]} Ranking — {WAGE_UNITS[wage_unit]} ({rank_q})",
                    xaxis_title=WAGE_UNITS[wage_unit],
                    yaxis_title="",
                    height=max(360, len(rdf) * 28 + 90),
                    margin=dict(l=10, r=40, t=50, b=30),
                )
                show_chart(
                    fig_rk,
                    info=(
                        "**Cross-Country Wage & Labour Cost Ranking**\n\n"
                        "Ranks selected countries by the chosen Labour Cost Index metric (`lc_lci_r2_q`) in the "
                        "reference quarter, highlighting cross-country dispersion in nominal labour cost growth."
                    ),
                )

        st.divider()

        st.subheader(f"Wage Growth Heatmap — {WAGE_COMPONENTS[wage_component]} ({WAGE_UNITS[wage_unit]})")
        heat_sub = wages_df[
            (wages_df["geo"].isin(selected_geos))
            & (wages_df["lcstruct"] == wage_component)
            & (wages_df["nace_r2"] == wage_sector)
            & (wages_df["unit"] == wage_unit)
        ]
        if not heat_sub.empty:
            hp = heat_sub.pivot_table(
                index="geo_name", columns="time", values="value", aggfunc="first"
            )
            hp = hp.sort_values(by=hp.columns[-1], ascending=False)
            fig_h = px.imshow(
                hp,
                aspect="auto",
                color_continuous_scale="YlGnBu",
                labels=dict(x="Quarter", y="Country / Area", color=WAGE_UNITS[wage_unit]),
                text_auto=".1f" if hp.shape[1] <= 16 else False,
            )
            fig_h.update_layout(
                height=max(360, len(hp) * 24 + 100),
                margin=dict(l=10, r=20, t=30, b=30),
            )
            show_chart(
                fig_h,
                info=(
                    "**Country × Quarter Labour Cost Heatmap**\n\n"
                    "Displays quarterly labour cost growth (`lc_lci_r2_q`) across countries over time. "
                    "Warmer cells highlight periods of rapid wage acceleration across Europe."
                ),
            )

    # --- TAB 4: RAW DATA & API EXPLORER ---
    with tab_data:
        st.subheader("Processed Eurostat Wages & Labour Cost Data")
        cols = [
            c
            for c in [
                "time",
                "geo",
                "geo_name",
                "nace_r2",
                "sector_name",
                "lcstruct",
                "lcstruct_name",
                "s_adj",
                "unit",
                "value",
                "flag",
            ]
            if c in wages_df.columns
        ]
        st.dataframe(
            wages_df[cols].sort_values(
                ["time", "geo", "nace_r2", "lcstruct"], ascending=[False, True, True, True]
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "⬇️ Download filtered Wages dataset (CSV)",
            data=wages_df[cols].to_csv(index=False).encode("utf-8"),
            file_name=f"eurostat_wages_{since_q}_to_{until_q}.csv",
            mime="text/csv",
        )
        st.divider()
        st.subheader("Eurostat API Metadata & Reproducibility")
        st.markdown(
            f"""
            * **Wages dataset:** `{wages_res.dataset}` — {wages_res.label or 'Labour cost index, quarterly'}
            * **Last updated:** `{wages_res.updated or 'N/A'}`
            * **Rows loaded in current view:** `{len(wages_df):,}`
            """
        )
        with st.expander("Inspect exact Eurostat API request URL"):
            st.code(wages_res.request_url, language="text")
