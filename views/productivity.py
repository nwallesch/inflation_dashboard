"""Productivity, Unit Labour Costs & Profit/Wage Share view.

Combines three Eurostat quarterly datasets:
- ``namq_10_lp_ulc``: Real labour productivity (per person & per hour) and nominal ULC
- ``namq_10_gdp`` (``unit=PC_GDP``): Economy-wide wage share (``D1``), profit share (``B2A3G``),
  and net taxes (``D2X3``) as % of GDP
- ``nasq_10_ki`` (``B2G_B3G_RAT_S11``): Non-financial corporations gross profit share (% of GVA)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import (
    CORP_PROFIT_ITEM,
    CORP_PROFIT_LABEL,
    GEO_LABELS,
    INCOME_SHARE_ITEMS,
    PRODUCTIVITY_ITEMS,
    PRODUCTIVITY_UNITS,
    build_quarterly_table,
    format_rate,
    month_to_quarter,
)
from views.shared import (
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_ORANGE,
    EUROSTAT_PURPLE,
    EUROSTAT_RED,
    EUROSTAT_SLATE,
    EUROSTAT_TEAL,
    cached_corp_profit_share_data,
    cached_income_shares_data,
    cached_productivity_data,
    format_updated,
    prev_quarter_str,
    render_banner,
)


def _get_val(
    df: pd.DataFrame, geo: str, na_item: str, unit: str | None, quarter: str
) -> tuple[float | None, str]:
    if df.empty:
        return None, ""
    mask = (df["geo"] == geo) & (df["na_item"] == na_item) & (df["time"] == quarter)
    if unit is not None:
        mask = mask & (df["unit"] == unit)
    sub = df[mask]
    if sub.empty:
        return None, ""
    row = sub.iloc[0]
    return float(row["value"]), str(row["flag"])


def _latest_geo_quarter(df: pd.DataFrame, geo: str, na_item: str, unit: str | None = None) -> str | None:
    if df.empty:
        return None
    mask = (df["geo"] == geo) & (df["na_item"] == na_item)
    if unit is not None:
        mask = mask & (df["unit"] == unit)
    sub = df[mask]
    if sub.empty:
        return None
    return str(sub["time"].max())


def render_productivity_section(
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render the Productivity, Unit Labour Costs, and Profit/Wage Share section."""
    with st.sidebar:
        st.divider()
        st.subheader("Productivity & Shares Options")
        prod_unit = st.selectbox(
            "Productivity / ULC metric",
            options=list(PRODUCTIVITY_UNITS.keys()),
            index=0,
            format_func=lambda u: PRODUCTIVITY_UNITS[u],
            key="prod_unit",
        )
        prod_basis = st.radio(
            "Productivity basis",
            options=["Per person", "Per hour worked"],
            horizontal=True,
            key="prod_basis",
        )

    since_q = month_to_quarter(start_month)
    until_q = month_to_quarter(end_month)
    end_p = pd.Period(until_q.replace("-", ""), freq="Q")
    min_table_p = end_p - 6
    fetch_since_q = min(since_q, f"{min_table_p.year}-Q{min_table_p.quarter}")

    query_geos = tuple(dict.fromkeys([focus_geo, *selected_geos]))
    query_prod_items = tuple(PRODUCTIVITY_ITEMS.keys())
    query_prod_units = tuple(dict.fromkeys(["PCH_SM", "PCH_PRE", "I20", prod_unit]))

    try:
        prod_res = cached_productivity_data(
            geos=query_geos,
            na_items=query_prod_items,
            units=query_prod_units,
            since_quarter=fetch_since_q,
            until_quarter=until_q,
        )
        shares_res = cached_income_shares_data(
            geos=query_geos,
            since_quarter=fetch_since_q,
            until_quarter=until_q,
        )
        corp_res = cached_corp_profit_share_data(
            geos=query_geos,
            since_quarter=fetch_since_q,
            until_quarter=until_q,
        )
    except Exception as exc:
        st.error(f"Error fetching productivity & income share data from Eurostat API: {exc}")
        return

    prod_all = prod_res.data
    shares_all = shares_res.data
    corp_all = corp_res.data

    if prod_all.empty and shares_all.empty:
        st.warning("Eurostat returned no productivity or income share data for this selection.")
        return

    prod_df = (
        prod_all[(prod_all["time"] >= since_q) & (prod_all["time"] <= until_q)].copy()
        if not prod_all.empty
        else pd.DataFrame()
    )
    shares_df = (
        shares_all[(shares_all["time"] >= since_q) & (shares_all["time"] <= until_q)].copy()
        if not shares_all.empty
        else pd.DataFrame()
    )
    corp_df = (
        corp_all[(corp_all["time"] >= since_q) & (corp_all["time"] <= until_q)].copy()
        if not corp_all.empty
        else pd.DataFrame()
    )

    # Effective latest quarters for focus_geo
    prod_item_main = "RLPR_PER" if prod_basis == "Per person" else "RLPR_HW"
    ulc_item_main = "NULC_PER" if prod_basis == "Per person" else "NULC_HW"

    ref_prod_q = _latest_geo_quarter(prod_all, focus_geo, prod_item_main, "PCH_SM") or (
        str(prod_all["time"].max()) if not prod_all.empty else until_q
    )
    prev_prod_q = prev_quarter_str(ref_prod_q)

    ref_share_q = _latest_geo_quarter(shares_all, focus_geo, "D1", "PC_GDP") or (
        str(shares_all["time"].max()) if not shares_all.empty else until_q
    )
    prev_share_q = prev_quarter_str(ref_share_q)

    ref_corp_q = _latest_geo_quarter(corp_all, focus_geo, CORP_PROFIT_ITEM)

    focus_label = GEO_LABELS.get(focus_geo, focus_geo)
    prod_val, prod_flag = _get_val(prod_all, focus_geo, prod_item_main, "PCH_SM", ref_prod_q)
    ulc_val, ulc_flag = _get_val(prod_all, focus_geo, ulc_item_main, "PCH_SM", ref_prod_q)
    wage_sh, _ = _get_val(shares_all, focus_geo, "D1", "PC_GDP", ref_share_q)
    prof_sh, _ = _get_val(shares_all, focus_geo, "B2A3G", "PC_GDP", ref_share_q)

    parts = []
    if prod_val is not None:
        parts.append(
            f"real labour productivity ({prod_basis.lower()}) changed by "
            f"<strong>{prod_val:+.1f}% YoY</strong> in {ref_prod_q}"
        )
    if wage_sh is not None and prof_sh is not None:
        parts.append(
            f"wage share stood at <strong>{wage_sh:.1f}% of GDP</strong> vs. "
            f"profit share at <strong>{prof_sh:.1f}% of GDP</strong> ({ref_share_q})"
        )
    sub_html = (
        f"In {focus_label}, " + "; ".join(parts) + "."
        if parts
        else f"Selected window: {since_q} to {until_q}."
    )

    render_banner(
        kicker=(
            f"Eurostat Productivity & Income Distribution "
            f"&nbsp;•&nbsp; Productivity: {ref_prod_q} &nbsp;|&nbsp; Shares: {ref_share_q} "
            f"&nbsp;•&nbsp; API Updated: {format_updated(prod_res.updated)}"
        ),
        headline=f"{focus_label} — Profit/Wage Share & Labour Productivity",
        subtitle_html=sub_html,
    )

    # --- 5 HEADLINE KPI CARDS ---
    k1, k2, k3, k4, k5 = st.columns(5)

    p_per_q = _latest_geo_quarter(prod_all, focus_geo, "RLPR_PER", "PCH_SM") or ref_prod_q
    p_per, p_per_f = _get_val(prod_all, focus_geo, "RLPR_PER", "PCH_SM", p_per_q)
    p_per_prev_q = prev_quarter_str(p_per_q)
    p_per_prev, _ = _get_val(prod_all, focus_geo, "RLPR_PER", "PCH_SM", p_per_prev_q)
    k1.metric(
        label=f"Productivity / Person ({p_per_q})",
        value=f"{p_per:+.1f}%{f' ({p_per_f})' if p_per_f else ''}" if p_per is not None else "—",
        delta=f"{p_per - p_per_prev:+.1f} pp vs. {p_per_prev_q}"
        if (p_per is not None and p_per_prev is not None)
        else None,
    )

    p_hw_q = _latest_geo_quarter(prod_all, focus_geo, "RLPR_HW", "PCH_SM") or ref_prod_q
    p_hw, p_hw_f = _get_val(prod_all, focus_geo, "RLPR_HW", "PCH_SM", p_hw_q)
    p_hw_prev_q = prev_quarter_str(p_hw_q)
    p_hw_prev, _ = _get_val(prod_all, focus_geo, "RLPR_HW", "PCH_SM", p_hw_prev_q)
    k2.metric(
        label=f"Productivity / Hour ({p_hw_q})",
        value=f"{p_hw:+.1f}%{f' ({p_hw_f})' if p_hw_f else ''}" if p_hw is not None else "—",
        delta=f"{p_hw - p_hw_prev:+.1f} pp vs. {p_hw_prev_q}"
        if (p_hw is not None and p_hw_prev is not None)
        else None,
    )

    ulc_q = _latest_geo_quarter(prod_all, focus_geo, ulc_item_main, "PCH_SM") or ref_prod_q
    ulc_cur, ulc_cur_f = _get_val(prod_all, focus_geo, ulc_item_main, "PCH_SM", ulc_q)
    ulc_prev_q = prev_quarter_str(ulc_q)
    ulc_prev, _ = _get_val(prod_all, focus_geo, ulc_item_main, "PCH_SM", ulc_prev_q)
    k3.metric(
        label=f"Unit Labour Cost YoY ({ulc_q})",
        value=f"{ulc_cur:+.1f}%{f' ({ulc_cur_f})' if ulc_cur_f else ''}" if ulc_cur is not None else "—",
        delta=f"{ulc_cur - ulc_prev:+.1f} pp vs. {ulc_prev_q}"
        if (ulc_cur is not None and ulc_prev is not None)
        else None,
        delta_color="inverse",
    )

    wage_sh_prev, _ = _get_val(shares_all, focus_geo, "D1", "PC_GDP", prev_share_q)
    k4.metric(
        label=f"Wage Share of GDP ({ref_share_q})",
        value=f"{wage_sh:.1f}%" if wage_sh is not None else "—",
        delta=f"{wage_sh - wage_sh_prev:+.1f} pp vs. {prev_share_q}"
        if (wage_sh is not None and wage_sh_prev is not None)
        else None,
        delta_color="off",
    )

    prof_sh_prev, _ = _get_val(shares_all, focus_geo, "B2A3G", "PC_GDP", prev_share_q)
    corp_val, _ = (
        _get_val(corp_all, focus_geo, CORP_PROFIT_ITEM, None, ref_corp_q)
        if ref_corp_q
        else (None, "")
    )
    k5.metric(
        label=f"Profit Share of GDP ({ref_share_q})",
        value=f"{prof_sh:.1f}%" if prof_sh is not None else "—",
        delta=(
            f"Corp. profit share ({ref_corp_q}): {corp_val:.1f}%"
            if corp_val is not None
            else (
                f"{prof_sh - prof_sh_prev:+.1f} pp vs. {prev_share_q}"
                if (prof_sh is not None and prof_sh_prev is not None)
                else None
            )
        ),
        delta_color="off",
    )

    tab_shares, tab_prod, tab_rank, tab_data = st.tabs(
        [
            "⚖️ Profit & Wage Share",
            "⚙️ Labour Productivity & ULC",
            "🌍 Country Ranking & Competitiveness",
            "🔍 Raw Data & API Explorer",
        ]
    )

    # =======================================================================
    # TAB 1: PROFIT & WAGE SHARE (INCOME DISTRIBUTION)
    # =======================================================================
    with tab_shares:
        st.subheader(f"GDP Income Distribution Over Time — {focus_label} (% of GDP)")
        f_sh = shares_df[shares_df["geo"] == focus_geo].sort_values("date")
        if not f_sh.empty:
            col_l, col_r = st.columns(2)
            with col_l:
                fig_stack = go.Figure()
                for code, label, color in [
                    ("D1", "Wage share (Compensation of employees)", EUROSTAT_BLUE),
                    ("B2A3G", "Profit share (Gross operating surplus & mixed income)", EUROSTAT_GOLD),
                    ("D2X3", "Net taxes on production & imports", "#94A3B8"),
                ]:
                    sub = f_sh[f_sh["na_item"] == code]
                    if not sub.empty:
                        fig_stack.add_trace(
                            go.Bar(
                                x=sub["time"],
                                y=sub["value"],
                                name=label,
                                marker_color=color,
                                hovertemplate=f"<b>{label}</b><br>%{{y:.1f}}% of GDP<extra></extra>",
                            )
                        )
                fig_stack.update_layout(
                    barmode="stack",
                    title=f"{focus_label}: Income Shares of GDP (100% Decomposition)",
                    yaxis_title="% of GDP",
                    xaxis_title="Quarter",
                    yaxis=dict(range=[0, 105]),
                    height=410,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
                    margin=dict(l=10, r=10, t=45, b=90),
                )
                st.plotly_chart(fig_stack, width="stretch")

            with col_r:
                # Zoomed line chart of Wage Share vs Profit Share + Corporate Profit Share
                fig_lines = go.Figure()
                for code, name, color in [
                    ("D1", "Wage share (% of GDP)", EUROSTAT_BLUE),
                    ("B2A3G", "Total economy profit share (% of GDP)", EUROSTAT_GOLD),
                ]:
                    sub = f_sh[f_sh["na_item"] == code]
                    if not sub.empty:
                        fig_lines.add_trace(
                            go.Scatter(
                                x=sub["time"],
                                y=sub["value"],
                                name=name,
                                mode="lines+markers",
                                line=dict(color=color, width=2.5),
                            )
                        )
                f_corp = (
                    corp_df[corp_df["geo"] == focus_geo].sort_values("date")
                    if not corp_df.empty
                    else pd.DataFrame()
                )
                if not f_corp.empty:
                    fig_lines.add_trace(
                        go.Scatter(
                            x=f_corp["time"],
                            y=f_corp["value"],
                            name="Non-financial corp. profit share (% of GVA)",
                            mode="lines+markers",
                            line=dict(color=EUROSTAT_ORANGE, width=2.2, dash="dot"),
                        )
                    )
                fig_lines.update_layout(
                    title=f"{focus_label}: Wage Share vs. Profit Share Evolution",
                    yaxis_title="Share (%)",
                    xaxis_title="Quarter",
                    height=410,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
                    margin=dict(l=10, r=10, t=45, b=90),
                )
                st.plotly_chart(fig_lines, width="stretch")

            st.caption(
                "**Definitions:** **Wage share** (`D1`) = compensation of employees as % of GDP; "
                "**Total profit share** (`B2A3G`) = gross operating surplus & mixed income as % of GDP (`namq_10_gdp`); "
                "**Non-financial corporate profit share** (`B2G_B3G_RAT_S11`) = gross operating surplus / gross value added of non-financial corporations (`nasq_10_ki`)."
            )
        else:
            st.info("No GDP income-share data available for this focus region.")

        st.divider()

        # Cross-country stacked comparison of Wage vs Profit share
        st.subheader("Wage Share vs. Profit Share Across Selected Countries (% of GDP)")
        avail_sh_q = sorted(shares_df["time"].unique().tolist()) if not shares_df.empty else []
        if avail_sh_q:
            sh_q = st.selectbox(
                "Reference quarter for income-share comparison",
                options=avail_sh_q,
                index=len(avail_sh_q) - 1,
                key="sh_comp_q",
            )
            sh_snap = shares_df[
                (shares_df["geo"].isin(selected_geos))
                & (shares_df["time"] == sh_q)
                & (shares_df["na_item"].isin(["D1", "B2A3G", "D2X3"]))
            ]
            if not sh_snap.empty:
                piv = sh_snap.pivot_table(
                    index=["geo", "geo_name"], columns="na_item", values="value", aggfunc="first"
                ).reset_index()
                sort_col = "D1" if "D1" in piv.columns else piv.columns[-1]
                piv = piv.sort_values(sort_col, ascending=True)

                fig_csh = go.Figure()
                for code, name, color in [
                    ("D1", "Wage share (D1, % GDP)", EUROSTAT_BLUE),
                    ("B2A3G", "Profit share (B2A3G, % GDP)", EUROSTAT_GOLD),
                    ("D2X3", "Net taxes (D2X3, % GDP)", "#94A3B8"),
                ]:
                    if code in piv.columns:
                        fig_csh.add_trace(
                            go.Bar(
                                y=piv["geo_name"],
                                x=piv[code],
                                name=name,
                                orientation="h",
                                marker_color=color,
                                text=[f"{v:.1f}%" if pd.notna(v) else "" for v in piv[code]],
                                textposition="inside",
                            )
                        )
                fig_csh.update_layout(
                    barmode="stack",
                    title=f"Income Distribution of GDP by Country ({sh_q}, sorted by Wage Share)",
                    xaxis_title="% of GDP",
                    yaxis_title="",
                    height=max(360, len(piv) * 28 + 100),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_csh, width="stretch")

        # Quarterly table of Wage & Profit shares
        st.subheader(f"Table 1 — {focus_label} Income Shares Across Recent Quarters (%)")
        t_sh_parts = []
        f_sh_all = shares_all[shares_all["geo"] == focus_geo]
        if not f_sh_all.empty:
            t_sh = build_quarterly_table(
                df=f_sh_all,
                row_col="na_item",
                row_labels=INCOME_SHARE_ITEMS,
                row_order=["D1", "B2A3G", "D2X3"],
                yoy_unit="PC_GDP",
                qoq_unit=None,
                ref_quarter=ref_share_q,
                n_recent_quarters=6,
                index_col_name="Income Share Measure",
            )
            if not t_sh.empty:
                t_sh_parts.append(t_sh)
        f_corp_all = corp_all[corp_all["geo"] == focus_geo] if not corp_all.empty else pd.DataFrame()
        if not f_corp_all.empty:
            t_corp = build_quarterly_table(
                df=f_corp_all,
                row_col="na_item",
                row_labels={CORP_PROFIT_ITEM: CORP_PROFIT_LABEL},
                row_order=[CORP_PROFIT_ITEM],
                yoy_unit="PC",
                qoq_unit=None,
                ref_quarter=ref_share_q,
                n_recent_quarters=6,
                index_col_name="Income Share Measure",
            )
            if not t_corp.empty:
                t_sh_parts.append(t_corp)

        if t_sh_parts:
            combined_sh_tbl = pd.concat(t_sh_parts, ignore_index=True).fillna("—")
            st.dataframe(combined_sh_tbl, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Download Income Shares Table (CSV)",
                data=combined_sh_tbl.to_csv(index=False).encode("utf-8"),
                file_name=f"income_shares_{focus_geo}_{ref_share_q}.csv",
                mime="text/csv",
            )

    # =======================================================================
    # TAB 2: LABOUR PRODUCTIVITY & UNIT LABOUR COSTS
    # =======================================================================
    with tab_prod:
        unit_label = PRODUCTIVITY_UNITS[prod_unit]
        st.subheader(f"Productivity vs. Unit Labour Costs — {focus_label} ({unit_label})")

        f_prod = prod_df[
            (prod_df["geo"] == focus_geo) & (prod_df["unit"] == prod_unit)
        ].sort_values("date")

        if not f_prod.empty:
            prod_colors = {
                PRODUCTIVITY_ITEMS["RLPR_PER"]: EUROSTAT_BLUE,
                PRODUCTIVITY_ITEMS["RLPR_HW"]: EUROSTAT_TEAL,
                PRODUCTIVITY_ITEMS["NULC_PER"]: EUROSTAT_ORANGE,
                PRODUCTIVITY_ITEMS["NULC_HW"]: EUROSTAT_RED,
            }
            fig_pu = px.line(
                f_prod,
                x="time",
                y="value",
                color="item_name",
                color_discrete_map=prod_colors,
                markers=True,
                labels={"time": "Quarter", "value": unit_label, "item_name": "Indicator"},
                title=f"{focus_label}: Real Labour Productivity vs. Nominal Unit Labour Costs ({since_q} to {until_q})",
            )
            if "PCH" in prod_unit:
                fig_pu.add_hline(y=0, line_dash="dot", line_color="#555555")
            elif prod_unit == "I20":
                fig_pu.add_hline(y=100, line_dash="dot", line_color="#555555", annotation_text="2020 = 100")
            fig_pu.update_layout(hovermode="x unified", height=440)
            st.plotly_chart(fig_pu, width="stretch")
            st.caption(
                "When Nominal Unit Labour Costs (ULC) grow faster than Real Labour Productivity, "
                "domestic wage-cost pressures tend to feed into inflation and compress profit margins."
            )

        st.divider()

        st.subheader(f"Country Productivity Trends — {unit_label}")
        chosen_p_item = st.selectbox(
            "Select productivity / ULC indicator",
            options=list(PRODUCTIVITY_ITEMS.keys()),
            index=0 if prod_basis == "Per person" else 1,
            format_func=lambda c: PRODUCTIVITY_ITEMS[c],
            key="prod_country_item",
        )
        c_prod = prod_df[
            (prod_df["geo"].isin(selected_geos))
            & (prod_df["na_item"] == chosen_p_item)
            & (prod_df["unit"] == prod_unit)
        ].sort_values("date")

        if not c_prod.empty:
            fig_cp = px.line(
                c_prod,
                x="time",
                y="value",
                color="geo_name",
                markers=True,
                labels={"time": "Quarter", "value": unit_label, "geo_name": "Country / Area"},
                title=f"{PRODUCTIVITY_ITEMS[chosen_p_item]} — {unit_label} ({since_q} to {until_q})",
            )
            if "PCH" in prod_unit:
                fig_cp.add_hline(y=0, line_dash="dot", line_color="#555555")
            fig_cp.update_layout(hovermode="x unified", height=430)
            st.plotly_chart(fig_cp, width="stretch")

        st.divider()

        # Tables
        st.subheader(f"Table 2 — {focus_label} Productivity & ULC Summary (YoY %, QoQ %)")
        t_p1 = build_quarterly_table(
            df=prod_all[prod_all["geo"] == focus_geo],
            row_col="na_item",
            row_labels=PRODUCTIVITY_ITEMS,
            row_order=list(PRODUCTIVITY_ITEMS.keys()),
            yoy_unit="PCH_SM",
            qoq_unit="PCH_PRE",
            ref_quarter=ref_prod_q,
            n_recent_quarters=6,
            index_col_name="Indicator",
        )
        if not t_p1.empty:
            st.dataframe(t_p1, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Download Productivity Summary (CSV)",
                data=t_p1.to_csv(index=False).encode("utf-8"),
                file_name=f"productivity_summary_{focus_geo}_{ref_prod_q}.csv",
                mime="text/csv",
            )

        st.subheader(f"Table 3 — {PRODUCTIVITY_ITEMS[chosen_p_item]} Across Selected Countries (YoY %, QoQ %)")
        t_p2 = build_quarterly_table(
            df=prod_all[
                (prod_all["na_item"] == chosen_p_item) & (prod_all["geo"].isin(selected_geos))
            ],
            row_col="geo",
            row_labels=GEO_LABELS,
            row_order=selected_geos,
            yoy_unit="PCH_SM",
            qoq_unit="PCH_PRE",
            ref_quarter=ref_prod_q,
            n_recent_quarters=6,
            index_col_name="Country / Area",
        )
        if not t_p2.empty:
            st.dataframe(t_p2, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Download Country Productivity Table (CSV)",
                data=t_p2.to_csv(index=False).encode("utf-8"),
                file_name=f"productivity_countries_{chosen_p_item}_{ref_prod_q}.csv",
                mime="text/csv",
            )

    # =======================================================================
    # TAB 3: COUNTRY RANKING & COMPETITIVENESS
    # =======================================================================
    with tab_rank:
        rank_choices = {
            "RLPR_PER": f"Real Productivity / Person ({PRODUCTIVITY_UNITS[prod_unit]})",
            "RLPR_HW": f"Real Productivity / Hour ({PRODUCTIVITY_UNITS[prod_unit]})",
            "NULC_PER": f"Nominal Unit Labour Cost / Person ({PRODUCTIVITY_UNITS[prod_unit]})",
            "D1": "Wage Share of GDP (%)",
            "B2A3G": "Profit Share of GDP (%)",
            CORP_PROFIT_ITEM: "Non-Financial Corp. Profit Share (% of GVA)",
        }
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            rank_metric = st.selectbox(
                "Indicator to rank",
                options=list(rank_choices.keys()),
                format_func=lambda k: rank_choices[k],
                key="prod_rank_metric",
            )

        if rank_metric in PRODUCTIVITY_ITEMS:
            src_df = prod_df[
                (prod_df["geo"].isin(selected_geos))
                & (prod_df["na_item"] == rank_metric)
                & (prod_df["unit"] == prod_unit)
            ]
            is_growth = "PCH" in prod_unit
        elif rank_metric in INCOME_SHARE_ITEMS:
            src_df = shares_df[
                (shares_df["geo"].isin(selected_geos)) & (shares_df["na_item"] == rank_metric)
            ]
            is_growth = False
        else:
            src_df = corp_df[corp_df["geo"].isin(selected_geos)] if not corp_df.empty else pd.DataFrame()
            is_growth = False

        avail_rk_q = sorted(src_df["time"].unique().tolist()) if not src_df.empty else []
        with col_r2:
            rank_q = (
                st.selectbox(
                    "Quarter to rank",
                    options=avail_rk_q,
                    index=len(avail_rk_q) - 1,
                    key="prod_rank_q",
                )
                if avail_rk_q
                else ref_prod_q
            )

        if not src_df.empty and rank_q:
            rk_df = src_df[src_df["time"] == rank_q].sort_values("value", ascending=True)
            if not rk_df.empty:
                rk_df["bar_color"] = [
                    EUROSTAT_GOLD
                    if g in (focus_geo, "EA", "EU27_2020")
                    else (EUROSTAT_RED if (is_growth and v < 0) else EUROSTAT_BLUE)
                    for g, v in zip(rk_df["geo"], rk_df["value"])
                ]
                fig_rk = go.Figure(
                    go.Bar(
                        x=rk_df["value"],
                        y=rk_df["geo_name"],
                        orientation="h",
                        marker_color=rk_df["bar_color"],
                        text=[format_rate(v, f) for v, f in zip(rk_df["value"], rk_df["flag"])],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Value: %{x:.1f}<extra></extra>",
                    )
                )
                if is_growth:
                    fig_rk.add_vline(x=0, line_color="#444444", line_width=1)
                fig_rk.update_layout(
                    title=f"{rank_choices[rank_metric]} — {rank_q}",
                    xaxis_title=rank_choices[rank_metric],
                    yaxis_title="",
                    height=max(360, len(rk_df) * 28 + 90),
                    margin=dict(l=10, r=40, t=50, b=30),
                )
                st.plotly_chart(fig_rk, width="stretch")

        st.divider()

        # Competitiveness Quadrant: Real Productivity Growth (YoY) vs Nominal ULC Growth (YoY)
        # Pick latest quarter where both Productivity and ULC are published
        ulc_avail_q = sorted(
            prod_df[
                (prod_df["geo"].isin(selected_geos))
                & (prod_df["unit"] == "PCH_SM")
                & (prod_df["na_item"] == ulc_item_main)
            ]["time"].unique().tolist()
        )
        quad_q = ulc_avail_q[-1] if ulc_avail_q else ref_prod_q
        st.subheader(f"Competitiveness Quadrant: Productivity vs. Unit Labour Costs ({quad_q}, YoY %)")
        comp_sub = prod_df[
            (prod_df["geo"].isin(selected_geos))
            & (prod_df["time"] == quad_q)
            & (prod_df["unit"] == "PCH_SM")
            & (prod_df["na_item"].isin([prod_item_main, ulc_item_main]))
        ]
        if not comp_sub.empty:
            cpiv = comp_sub.pivot_table(
                index=["geo", "geo_name"], columns="na_item", values="value", aggfunc="first"
            ).reset_index()
            if {prod_item_main, ulc_item_main}.issubset(cpiv.columns):
                cpiv = cpiv.dropna(subset=[prod_item_main, ulc_item_main])
                cpiv["Group"] = cpiv["geo"].map(
                    lambda g: "Aggregate" if g in ("EA", "EA21", "EA20", "EU27_2020") else "Country"
                )
                fig_quad = px.scatter(
                    cpiv,
                    x=prod_item_main,
                    y=ulc_item_main,
                    text="geo",
                    color="Group",
                    color_discrete_map={"Aggregate": EUROSTAT_GOLD, "Country": EUROSTAT_BLUE},
                    hover_name="geo_name",
                    labels={
                        prod_item_main: f"{PRODUCTIVITY_ITEMS[prod_item_main]} (YoY %)",
                        ulc_item_main: f"{PRODUCTIVITY_ITEMS[ulc_item_main]} (YoY %)",
                    },
                    title=f"Labour Productivity vs. Nominal Unit Labour Cost Growth ({quad_q})",
                )
                fig_quad.update_traces(textposition="top center", marker=dict(size=12))
                fig_quad.add_vline(x=0, line_dash="dot", line_color="#666666")
                fig_quad.add_hline(y=2.0, line_dash="dash", line_color="#666666", annotation_text="2.0% ULC benchmark")
                fig_quad.update_layout(height=430)
                st.plotly_chart(fig_quad, width="stretch")

        st.divider()

        if not src_df.empty:
            st.subheader(f"Heatmap Across Time — {rank_choices[rank_metric]}")
            hp = src_df.pivot_table(
                index="geo_name", columns="time", values="value", aggfunc="first"
            )
            hp = hp.sort_values(by=hp.columns[-1], ascending=False)
            fig_h = px.imshow(
                hp,
                aspect="auto",
                color_continuous_scale="RdYlGn" if is_growth else "Blues",
                color_continuous_midpoint=0 if is_growth else None,
                labels=dict(x="Quarter", y="Country / Area", color="Value"),
                text_auto=".1f" if hp.shape[1] <= 16 else False,
            )
            fig_h.update_layout(
                height=max(360, len(hp) * 24 + 100),
                margin=dict(l=10, r=20, t=30, b=30),
            )
            st.plotly_chart(fig_h, width="stretch")

    # =======================================================================
    # TAB 4: RAW DATA & API EXPLORER
    # =======================================================================
    with tab_data:
        st.subheader("Processed Productivity & ULC Data (`namq_10_lp_ulc`)")
        if not prod_df.empty:
            p_cols = [
                c for c in ["time", "geo", "geo_name", "na_item", "item_name", "unit", "value", "flag"]
                if c in prod_df.columns
            ]
            st.dataframe(
                prod_df[p_cols].sort_values(["time", "geo", "na_item"], ascending=[False, True, True]),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇️ Download Productivity & ULC Dataset (CSV)",
                data=prod_df[p_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"eurostat_productivity_{since_q}_to_{until_q}.csv",
                mime="text/csv",
            )

        st.subheader("Processed GDP Income Shares Data (`namq_10_gdp`, `PC_GDP`)")
        if not shares_df.empty:
            s_cols = [
                c for c in ["time", "geo", "geo_name", "na_item", "item_name", "unit", "value", "flag"]
                if c in shares_df.columns
            ]
            st.dataframe(
                shares_df[s_cols].sort_values(["time", "geo", "na_item"], ascending=[False, True, True]),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇️ Download Income Shares Dataset (CSV)",
                data=shares_df[s_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"eurostat_income_shares_{since_q}_to_{until_q}.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("Eurostat API Metadata & Reproducibility")
        st.markdown(
            f"""
            * **Productivity & ULC (`{prod_res.dataset}`):** updated `{format_updated(prod_res.updated)}`
            * **GDP Income Shares (`{shares_res.dataset}`):** updated `{format_updated(shares_res.updated)}`
            * **Corporate Profit Share (`{corp_res.dataset}`):** updated `{format_updated(corp_res.updated)}`
            """
        )
        with st.expander("Inspect exact Eurostat API request URLs"):
            for lbl, res in [
                ("Productivity & ULC (`namq_10_lp_ulc`)", prod_res),
                ("GDP Income Shares (`namq_10_gdp`)", shares_res),
                ("Corporate Profit Share (`nasq_10_ki`)", corp_res),
            ]:
                st.caption(lbl)
                st.code(res.request_url, language="text")
