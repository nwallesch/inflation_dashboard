"""GDP, Growth Contributions, Sectoral Financial Balances & Fiscal Accounts view.

Combines four Eurostat datasets:
- ``namq_10_gdp``: Quarterly real GDP growth, expenditure components, and YoY/QoQ growth contributions
- ``nasa_10_nf_tr``: Annual institutional sectoral financial balances (``B9`` as ``% of GDP``, Wynne Godley identity)
- ``gov_10a_main``: General government fiscal balance (``B9``), revenue (``TR``), expenditure (``TE``),
  interest (``D41PAY`` → primary balance), and public investment (``P51G``)
- ``gov_10dd_edpt1``: Government consolidated gross debt (Maastricht debt ``GD``, ``% of GDP``)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from eurostat_client import (
    GDP_EXPENDITURE_CONTRIB_GROSS_TRADE,
    GDP_EXPENDITURE_CONTRIB_ITEMS,
    GDP_ITEMS,
    GDP_UNITS,
    GEO_LABELS,
    build_quarterly_table,
    compute_gdp_growth_contributions,
    format_rate,
    month_to_quarter,
)
from views.shared import (
    show_chart,
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_ORANGE,
    EUROSTAT_RED,
    EUROSTAT_TEAL,
    GDP_CONTRIB_COLORS,
    SECTORAL_BALANCE_COLORS,
    cached_fiscal_accounts,
    cached_gdp_data,
    cached_sectoral_balances,
    format_updated,
    prev_quarter_str,
    render_banner,
)


def _get_gdp_point(
    df: pd.DataFrame, geo: str, na_item: str, unit: str, quarter: str
) -> tuple[float | None, str]:
    sub = df[
        (df["geo"] == geo)
        & (df["na_item"] == na_item)
        & (df["unit"] == unit)
        & (df["time"] == quarter)
    ]
    if sub.empty:
        return None, ""
    row = sub.iloc[0]
    return float(row["value"]), str(row["flag"])


def _get_latest_gdp_point(
    df: pd.DataFrame, geo: str, na_item: str, unit: str, max_quarter: str
) -> tuple[float | None, str, str | None]:
    """Return ``(value, flag, quarter)`` for the latest available quarter <= ``max_quarter``."""
    sub = df[
        (df["geo"] == geo)
        & (df["na_item"] == na_item)
        & (df["unit"] == unit)
        & (df["time"] <= max_quarter)
    ].sort_values("date")
    if sub.empty:
        return None, "", None
    row = sub.iloc[-1]
    return float(row["value"]), str(row["flag"]), str(row["time"])


def render_gdp_section(
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render the quarterly GDP, Contributions, Sectoral Balances & Fiscal section."""
    with st.sidebar:
        st.divider()
        st.subheader("GDP & Balances Options")
        gdp_unit = st.selectbox(
            "Primary GDP metric (trend/ranking)",
            options=list(GDP_UNITS.keys()),
            index=0,
            format_func=lambda u: GDP_UNITS[u],
            key="gdp_unit",
        )
        contrib_basis = st.radio(
            "GDP contributions basis",
            options=["YoY", "QoQ"],
            horizontal=True,
            key="gdp_contrib_basis",
        )
        split_trade_contrib = st.checkbox(
            "Split Net Exports into Exports & Imports",
            value=False,
            key="gdp_split_trade",
        )
        balances_since_year = st.slider(
            "Sectoral / Fiscal history start year",
            min_value=1999,
            max_value=2022,
            value=2008,
            step=1,
            key="gdp_bal_since_yr",
        )

    since_q = month_to_quarter(start_month)
    until_q = month_to_quarter(end_month)
    # Fetch 4 extra quarters before since_q so lagged YoY nominal shares work for DE/NL fallback
    start_p = pd.Period(since_q.replace("-", ""), freq="Q") - 4
    end_p = pd.Period(until_q.replace("-", ""), freq="Q")
    min_table_p = min(start_p, end_p - 6)
    fetch_since_q = f"{min_table_p.year}-Q{min_table_p.quarter}"

    query_geos = tuple(dict.fromkeys([focus_geo, *selected_geos]))
    query_items = tuple(GDP_ITEMS.keys())
    query_units = tuple(
        dict.fromkeys(
            [
                "CLV_PCH_SM",
                "CLV_PCH_PRE",
                "CP_MEUR",
                "PD_PCH_SM_EUR",
                "CON_PPCH_SM",
                "CON_PPCH_PRE",
                gdp_unit,
            ]
        )
    )

    try:
        gdp_res = cached_gdp_data(
            geos=query_geos,
            na_items=query_items,
            units=query_units,
            since_quarter=fetch_since_q,
            until_quarter=until_q,
        )
        sec_bal_res = cached_sectoral_balances(geos=query_geos, since_year=1999)
        fiscal_res, debt_res = cached_fiscal_accounts(geos=query_geos, since_year=1999)
    except Exception as exc:
        st.error(f"Error fetching GDP, sectoral balances, or fiscal data from Eurostat API: {exc}")
        return

    gdp_all = gdp_res.data
    if gdp_all.empty:
        st.warning("Eurostat returned no quarterly GDP data for this selection.")
        return

    gdp_df = gdp_all[(gdp_all["time"] >= since_q) & (gdp_all["time"] <= until_q)].copy()
    sec_bal_all = sec_bal_res.data
    fiscal_all = fiscal_res.data

    focus_gdp = gdp_all[
        (gdp_all["geo"] == focus_geo)
        & (gdp_all["na_item"] == "B1GQ")
        & (gdp_all["unit"] == "CLV_PCH_SM")
    ]
    ref_q = focus_gdp["time"].max() if not focus_gdp.empty else gdp_all["time"].max()
    prev_q = prev_quarter_str(ref_q)

    focus_label = GEO_LABELS.get(focus_geo, focus_geo)
    yoy_val, _ = _get_gdp_point(gdp_all, focus_geo, "B1GQ", "CLV_PCH_SM", ref_q)
    qoq_val, _ = _get_gdp_point(gdp_all, focus_geo, "B1GQ", "CLV_PCH_PRE", ref_q)
    prev_yoy, _ = _get_gdp_point(gdp_all, focus_geo, "B1GQ", "CLV_PCH_SM", prev_q)

    if yoy_val is not None:
        verb = "expanded by" if yoy_val >= 0 else "contracted by"
        headline = f"{focus_label} real GDP {verb} {abs(yoy_val):.1f}% YoY in {ref_q}"
        qoq_part = (
            f" and <strong>{qoq_val:+.1f}% QoQ</strong>"
            if qoq_val is not None
            else ""
        )
        prev_part = (
            f" (previous quarter {prev_q}: <strong>{prev_yoy:+.1f}% YoY</strong>)"
            if prev_yoy is not None
            else ""
        )
        sub_html = (
            f"Seasonally and calendar adjusted real GDP grew "
            f"<strong>{yoy_val:+.1f}% YoY</strong>{qoq_part} in {ref_q}{prev_part}."
        )
    else:
        headline = f"Eurostat Quarterly GDP, Contributions & Sectoral Balances — {focus_label}"
        sub_html = f"Selected window: {since_q} to {until_q}."

    render_banner(
        kicker=(
            f"Eurostat National, Sector & Fiscal Accounts &nbsp;•&nbsp; GDP: {ref_q} "
            f"&nbsp;•&nbsp; API Updated: {format_updated(gdp_res.updated)}"
        ),
        headline=headline,
        subtitle_html=sub_html,
    )

    (
        tab_overview,
        tab_contrib,
        tab_sectoral,
        tab_fiscal,
        tab_trends,
        tab_ranking,
        tab_data,
    ) = st.tabs(
        [
            "GDP Release View",
            "Contributions to GDP Growth",
            "Sectoral & Financial Balances",
            "Fiscal Balances & Debt",
            "Growth Trends",
            "Ranking & Heatmap",
            "Raw Data & APIs",
        ]
    )

    # =========================================================================
    # TAB 1: GDP RELEASE VIEW
    # =========================================================================
    with tab_overview:
        kpi_cols = st.columns(5)
        kpi_defs = [
            ("Real GDP (YoY)", "B1GQ", "CLV_PCH_SM", "normal"),
            ("Real GDP (QoQ)", "B1GQ", "CLV_PCH_PRE", "normal"),
            ("Household Consumption (YoY)", "P31_S14_S15", "CLV_PCH_SM", "normal"),
            ("Investment / GFCF (YoY)", "P51G", "CLV_PCH_SM", "normal"),
            ("GDP Deflator (YoY)", "B1GQ", "PD_PCH_SM_EUR", "inverse"),
        ]
        for col, (label, item, unit_code, d_color) in zip(kpi_cols, kpi_defs):
            cur, flag, eff_q = _get_latest_gdp_point(gdp_all, focus_geo, item, unit_code, ref_q)
            prv_q = prev_quarter_str(eff_q) if eff_q else prev_q
            prv, _ = _get_gdp_point(gdp_all, focus_geo, item, unit_code, prv_q)
            suffix = f" ({flag})" if flag else ""
            val_txt = f"{cur:+.1f}%{suffix}" if cur is not None else "—"
            delta_txt = (
                f"{cur - prv:+.1f} pp vs. {prv_q}"
                if (cur is not None and prv is not None)
                else None
            )
            q_tag = f" [{eff_q}]" if eff_q else ""
            col.metric(label=f"{label}{q_tag}", value=val_txt, delta=delta_txt, delta_color=d_color)

        st.divider()

        comp_sub = gdp_all[
            (gdp_all["geo"] == focus_geo)
            & (gdp_all["na_item"].isin(["P31_S14_S15", "P51G", "P6"]))
            & (gdp_all["unit"] == "CLV_PCH_SM")
            & (gdp_all["time"] <= ref_q)
        ]
        bar_q = str(comp_sub["time"].max()) if not comp_sub.empty else ref_q
        bar_items = ["P7", "P6", "P51G", "P3_S13", "P31_S14_S15", "B1GQ"]
        bar_rows = []
        for code in bar_items:
            val, flag = _get_gdp_point(gdp_all, focus_geo, code, "CLV_PCH_SM", bar_q)
            if val is not None:
                bar_rows.append(
                    {
                        "Item": GDP_ITEMS[code],
                        "Rate": val,
                        "Label": f"{val:+.1f}%{f' ({flag})' if flag else ''}",
                        "Color": EUROSTAT_GOLD
                        if code == "B1GQ"
                        else (EUROSTAT_RED if val < 0 else EUROSTAT_BLUE),
                    }
                )
        if bar_rows:
            bdf = pd.DataFrame(bar_rows)
            fig_bar = go.Figure(
                go.Bar(
                    x=bdf["Rate"],
                    y=bdf["Item"],
                    orientation="h",
                    marker_color=bdf["Color"],
                    text=bdf["Label"],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>YoY real growth: %{x:+.1f}%<extra></extra>",
                )
            )
            span = max(bdf["Rate"].max() - bdf["Rate"].min(), 2.0)
            fig_bar.update_layout(
                title=f"{focus_label} Real GDP & Expenditure Components — {bar_q} (YoY %)",
                xaxis_title="Real annual growth rate (%, chain-linked volumes)",
                yaxis_title="",
                xaxis=dict(
                    range=[
                        min(bdf["Rate"].min(), 0) - span * 0.2,
                        max(bdf["Rate"].max(), 0) + span * 0.2,
                    ],
                    zeroline=True,
                ),
                height=360,
                margin=dict(l=10, r=40, t=50, b=30),
            )
            show_chart(
                fig_bar,
                info=(
                    "**Reading Expenditure Components**\n\n"
                    "- **Household consumption (`P31`)** is typically ~50–55% of GDP, so modest shifts here carry large macro weight.\n"
                    "- **Investment (`P51G`)** is far more cyclical and interest-rate sensitive than consumption.\n"
                    "- **Imports (`P7`)** subtract from GDP in the expenditure identity — falling imports can mechanically boost net exports during weak domestic demand."
                ),
            )

        st.subheader(f"Table 1 — {focus_label} Real GDP and Expenditure Components (YoY %, QoQ %)")
        focus_items_df = gdp_all[gdp_all["geo"] == focus_geo]
        t1 = build_quarterly_table(
            df=focus_items_df,
            row_col="na_item",
            row_labels=GDP_ITEMS,
            row_order=["B1GQ", "P31_S14_S15", "P3_S13", "P51G", "P6", "P7"],
            yoy_unit="CLV_PCH_SM",
            qoq_unit="CLV_PCH_PRE",
            ref_quarter=ref_q,
            n_recent_quarters=6,
            index_col_name="GDP Component",
        )
        if not t1.empty:
            st.dataframe(t1, width="stretch", hide_index=True)
            col_n, col_d = st.columns([3, 1])
            col_n.markdown(
                '<p class="euro-note">Seasonally and calendar adjusted (<code>SCA</code>), '
                'chain-linked volumes. Source dataset: <code>namq_10_gdp</code>.</p>',
                unsafe_allow_html=True,
            )
            col_d.download_button(
                "⬇️ Download GDP Components (CSV)",
                data=t1.to_csv(index=False).encode("utf-8"),
                file_name=f"gdp_components_{focus_geo}_{ref_q}.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()

        st.subheader("Table 2 — Real GDP Growth across Selected Countries (YoY %, QoQ %)")
        country_gdp_df = gdp_all[
            (gdp_all["na_item"] == "B1GQ") & (gdp_all["geo"].isin(selected_geos))
        ]
        t2 = build_quarterly_table(
            df=country_gdp_df,
            row_col="geo",
            row_labels=GEO_LABELS,
            row_order=selected_geos,
            yoy_unit="CLV_PCH_SM",
            qoq_unit="CLV_PCH_PRE",
            ref_quarter=ref_q,
            n_recent_quarters=6,
            index_col_name="Country / Area",
        )
        if not t2.empty:
            st.dataframe(t2, width="stretch", hide_index=True)
            col_n2, col_d2 = st.columns([3, 1])
            col_n2.markdown(
                '<p class="euro-note"><code>p</code> = provisional, <code>e</code> = estimated. '
                'Source dataset: <code>namq_10_gdp</code>.</p>',
                unsafe_allow_html=True,
            )
            col_d2.download_button(
                "⬇️ Download Country GDP Table (CSV)",
                data=t2.to_csv(index=False).encode("utf-8"),
                file_name=f"gdp_countries_{ref_q}.csv",
                mime="text/csv",
                width="stretch",
            )

    # =========================================================================
    # TAB 2: CONTRIBUTIONS TO GDP GROWTH (ALL COUNTRIES INCL. DE & NL)
    # =========================================================================
    with tab_contrib:
        contrib_all = compute_gdp_growth_contributions(
            gdp_df=gdp_all, geos=list(query_geos), basis=contrib_basis
        )
        contrib_win = (
            contrib_all[
                (contrib_all["time"] >= since_q) & (contrib_all["time"] <= until_q)
            ].copy()
            if not contrib_all.empty
            else pd.DataFrame()
        )
        contrib_items = (
            GDP_EXPENDITURE_CONTRIB_GROSS_TRADE
            if split_trade_contrib
            else GDP_EXPENDITURE_CONTRIB_ITEMS
        )

        st.subheader(
            f"Expenditure Contributions to Real GDP Growth — {focus_label} ({contrib_basis}, percentage points)"
        )
        f_con = (
            contrib_win[contrib_win["geo"] == focus_geo].sort_values("date")
            if not contrib_win.empty
            else pd.DataFrame()
        )

        if not f_con.empty:
            src_lbl = str(f_con["contrib_source"].iloc[0])
            # KPI strip for latest available contribution quarter
            f_comp_q = f_con[f_con["na_item"].isin(["P31_S14_S15", "P3_S13", "P51G"])]
            latest_cq = str(f_comp_q["time"].max()) if not f_comp_q.empty else ref_q
            cq_map = (
                f_con[f_con["time"] == latest_cq]
                .set_index("na_item")["value"]
                .to_dict()
            )
            ck1, ck2, ck3, ck4, ck5, ck6 = st.columns(6)
            for col, (lbl, code) in zip(
                [ck1, ck2, ck3, ck4, ck5, ck6],
                [
                    (f"Real GDP ({latest_cq})", "B1GQ"),
                    ("Households", "P31_S14_S15"),
                    ("Government", "P3_S13"),
                    ("Investment", "P51G"),
                    ("Inventories", "P52_P53"),
                    ("Net Exports", "P6X7"),
                ],
            ):
                v = cq_map.get(code)
                unit_s = "%" if code == "B1GQ" else " pp"
                col.metric(label=lbl, value=f"{v:+.2f}{unit_s}" if v is not None else "—")

            fig_c = go.Figure()
            for item_code in contrib_items:
                sub_c = f_con[f_con["na_item"] == item_code]
                if not sub_c.empty:
                    fig_c.add_trace(
                        go.Bar(
                            x=sub_c["time"],
                            y=sub_c["value"],
                            name=GDP_ITEMS[item_code],
                            marker_color=GDP_CONTRIB_COLORS.get(item_code, EUROSTAT_BLUE),
                            hovertemplate=(
                                f"<b>{GDP_ITEMS[item_code]}</b><br>"
                                f"{contrib_basis} contribution: %{{y:+.2f}} pp<extra></extra>"
                            ),
                        )
                    )
            hl = f_con[f_con["na_item"] == "B1GQ"]
            if not hl.empty:
                fig_c.add_trace(
                    go.Scatter(
                        x=hl["time"],
                        y=hl["value"],
                        name=f"Real GDP growth ({contrib_basis} %)",
                        mode="lines+markers",
                        line=dict(color="#1B2330", width=2.6),
                        marker=dict(size=6),
                        hovertemplate=f"<b>Real GDP ({contrib_basis})</b><br>%{{y:+.2f}}%<extra></extra>",
                    )
                )
            fig_c.add_hline(y=0, line_color="#555555", line_width=1)
            fig_c.update_layout(
                barmode="relative",
                hovermode="x unified",
                yaxis_title=f"Percentage points (pp) / Real GDP {contrib_basis} (%)",
                xaxis_title="Quarter",
                height=450,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=10, r=20, t=55, b=30),
            )
            show_chart(
                fig_c,
                info=(
                    "**How to Read Growth Quality**\n\n"
                    "- **Domestic-led growth** (blue Households + amber Investment) is generally more durable than growth reliant on volatile **Inventories** (magenta).\n"
                    "- **Trade split tip:** Use the sidebar toggle to split Net Exports into gross Exports and Imports — a positive Net Export bar driven by *falling imports* signals weak domestic demand, not strong exports."
                ),
            )
            st.caption(
                f"Source for {focus_label}: **{src_lbl}**. "
                "When Eurostat omits pre-computed `CON_PPCH_*` (e.g. Germany, Netherlands), contributions are computed from lagged nominal GDP shares × real component growth (`P52_P53` absorbs inventories & chain-linking residual)."
            )

            st.divider()

            # Cross-country GDP contributions comparison for selected quarter
            st.subheader(f"Cross-Country Contributions to Real GDP Growth ({contrib_basis}, pp)")
            avail_c_qs = sorted(
                contrib_win[contrib_win["na_item"] == "P31_S14_S15"]["time"].unique().tolist()
            )
            if avail_c_qs:
                sel_cq = st.selectbox(
                    "Quarter for cross-country growth contributions",
                    options=avail_c_qs,
                    index=len(avail_c_qs) - 1,
                    key="gdp_contrib_cross_q",
                )
                cc_sub = contrib_win[
                    (contrib_win["geo"].isin(selected_geos))
                    & (contrib_win["time"] == sel_cq)
                ]
                if not cc_sub.empty:
                    gdp_order = (
                        cc_sub[cc_sub["na_item"] == "B1GQ"]
                        .sort_values("value", ascending=True)["geo_name"]
                        .tolist()
                    )
                    fig_cc = go.Figure()
                    for item_code in contrib_items:
                        s_i = cc_sub[cc_sub["na_item"] == item_code]
                        if not s_i.empty:
                            fig_cc.add_trace(
                                go.Bar(
                                    y=s_i["geo_name"],
                                    x=s_i["value"],
                                    name=GDP_ITEMS[item_code],
                                    orientation="h",
                                    marker_color=GDP_CONTRIB_COLORS.get(item_code, EUROSTAT_BLUE),
                                    hovertemplate=(
                                        f"<b>%{{y}}</b> — {GDP_ITEMS[item_code]}<br>"
                                        "Contribution: %{x:+.2f} pp<extra></extra>"
                                    ),
                                )
                            )
                    s_tot = cc_sub[cc_sub["na_item"] == "B1GQ"]
                    if not s_tot.empty:
                        fig_cc.add_trace(
                            go.Scatter(
                                y=s_tot["geo_name"],
                                x=s_tot["value"],
                                name=f"Real GDP ({contrib_basis} %)",
                                mode="markers",
                                marker=dict(color="#1B2330", size=9, symbol="diamond"),
                                hovertemplate="<b>%{y}</b><br>Real GDP: %{x:+.2f}%<extra></extra>",
                            )
                        )
                    fig_cc.add_vline(x=0, line_color="#555555", line_width=1)
                    fig_cc.update_layout(
                        barmode="relative",
                        xaxis_title=f"Contribution to {contrib_basis} Real GDP growth (pp)",
                        yaxis_title="",
                        yaxis=dict(
                            automargin=True,
                            categoryorder="array",
                            categoryarray=gdp_order,
                        ),
                        height=max(380, len(gdp_order) * 28 + 110),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    )
                    show_chart(
                fig_cc,
                info=(
                    "**Spotting Growth Models Across Europe**\n\n"
                    "- Export-oriented economies (e.g. Germany, Netherlands, Ireland) often show larger Net Export swings.\n"
                    "- Southern European recoveries (e.g. Spain, Greece) frequently show stronger household consumption and tourism-driven service exports.\n"
                    "- Note: Irish GDP (`IE`) is heavily affected by multinational intellectual-property and aircraft-leasing flows."
                ),
            )

            # Contributions summary table for focus_geo
            st.subheader(f"Table — {focus_label} Growth Contributions Over Recent Quarters ({contrib_basis}, pp)")
            piv_c = f_con.pivot_table(
                index="na_item", columns="time", values="value", aggfunc="first"
            )
            recent_cols = sorted(piv_c.columns)[-8:]
            row_seq = [c for c in ["B1GQ", *contrib_items] if c in piv_c.index]
            tbl_c = piv_c.loc[row_seq, recent_cols].copy()
            tbl_c.index = [GDP_ITEMS.get(i, i) for i in tbl_c.index]
            tbl_c = tbl_c.map(lambda v: f"{v:+.2f}" if pd.notna(v) else "—").reset_index()
            tbl_c = tbl_c.rename(columns={"index": "Component"})
            st.dataframe(tbl_c, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Download GDP Contributions Table (CSV)",
                data=tbl_c.to_csv(index=False).encode("utf-8"),
                file_name=f"gdp_contributions_{focus_geo}_{contrib_basis}_{latest_cq}.csv",
                mime="text/csv",
            )
        else:
            st.info("No expenditure growth contribution data available for this selection.")

    # =========================================================================
    # TAB 3: SECTORAL & FINANCIAL BALANCES (WYNNE GODLEY IDENTITY)
    # =========================================================================
    with tab_sectoral:
        st.subheader(f"Sectoral Financial Balances — {focus_label} (% of GDP, Annual)")
        st.caption(
            "Wynne Godley's sectoral balances accounting identity (ESA 2010 `B9 / B1GQ`, `nasa_10_nf_tr`): "
            "**Private Sector (`S11 + S12 + S14_S15`) + General Government (`S13`) + Rest of the World (`S2`) ≡ 0**. "
            "Note: Rest of the World balance (`S2`) equals **minus** the domestic external (current + capital account) balance (`−S1`)."
        )

        if not sec_bal_all.empty:
            sec_win = sec_bal_all[sec_bal_all["year"] >= balances_since_year].copy()
            f_sb = sec_win[sec_win["geo"] == focus_geo].sort_values("year")

            if not f_sb.empty:
                lat_sb = f_sb.iloc[-1]
                lat_yr = int(lat_sb["year"])
                sk1, sk2, sk3, sk4 = st.columns(4)
                sk1.metric(
                    label=f"Private Sector Balance ({lat_yr})",
                    value=f"{lat_sb['private_pct']:+.2f}%",
                    delta=f"HH: {lat_sb['S14_S15_pct']:+.1f}% | NFC: {lat_sb['S11_pct']:+.1f}% | FC: {lat_sb['S12_pct']:+.1f}%"
                    if pd.notna(lat_sb["S14_S15_pct"])
                    else None,
                    delta_color="off",
                    delta_arrow="off",
                )
                sk2.metric(
                    label=f"Government / Fiscal Balance ({lat_yr})",
                    value=f"{lat_sb['gov_pct']:+.2f}%",
                    delta="S13 Net lending (+) / borrowing (−)",
                    delta_color="off",
                    delta_arrow="off",
                )
                sk3.metric(
                    label=f"Rest of the World Balance ({lat_yr})",
                    value=f"{lat_sb['row_pct']:+.2f}%",
                    delta=f"Domestic External Balance (S1): {lat_sb['external_pct']:+.2f}%",
                    delta_color="off",
                    delta_arrow="off",
                )
                res_v = lat_sb["godley_residual_pct"]
                sk4.metric(
                    label="Godley Identity Sum",
                    value=f"{res_v:+.3f}%" if pd.notna(res_v) else "—",
                    delta="Private + Gov + RoW ≡ 0.00%",
                    delta_color="off",
                    delta_arrow="off",
                )

                sb_view = st.radio(
                    "Sectoral breakdown",
                    options=[
                        "3-Sector Godley View (Private, Government, Rest of World)",
                        "5-Sector Disaggregated View (Households, NFC, FC, Gov, RoW)",
                    ],
                    horizontal=True,
                    key="gdp_sb_view",
                )

                fig_sb = go.Figure()
                if sb_view.startswith("3-Sector"):
                    series_specs = [
                        ("private_pct", "Private Sector (S11 + S12 + S14_S15)", SECTORAL_BALANCE_COLORS["private_pct"]),
                        ("gov_pct", "General Government / Fiscal (S13)", SECTORAL_BALANCE_COLORS["gov_pct"]),
                        ("row_pct", "Rest of the World (S2 = −External Balance)", SECTORAL_BALANCE_COLORS["row_pct"]),
                    ]
                else:
                    series_specs = [
                        ("S14_S15_pct", "Households & NPISH (S14_S15)", SECTORAL_BALANCE_COLORS["S14_S15_pct"]),
                        ("S11_pct", "Non-Financial Corporations (S11)", SECTORAL_BALANCE_COLORS["S11_pct"]),
                        ("S12_pct", "Financial Corporations (S12)", SECTORAL_BALANCE_COLORS["S12_pct"]),
                        ("S13_pct", "General Government (S13)", SECTORAL_BALANCE_COLORS["S13_pct"]),
                        ("S2_pct", "Rest of the World (S2)", SECTORAL_BALANCE_COLORS["S2_pct"]),
                    ]

                for col_k, name, color in series_specs:
                    fig_sb.add_trace(
                        go.Bar(
                            x=f_sb["year"],
                            y=f_sb[col_k],
                            name=name,
                            marker_color=color,
                            hovertemplate=f"<b>{name}</b><br>Year: %{{x}}<br>% of GDP: %{{y:+.2f}}%<extra></extra>",
                        )
                    )

                fig_sb.add_trace(
                    go.Scatter(
                        x=f_sb["year"],
                        y=f_sb["external_pct"],
                        name="Domestic External Balance (S1 = −S2)",
                        mode="lines+markers",
                        line=dict(color="#1B2330", width=2.2, dash="dot"),
                        marker=dict(size=5),
                        hovertemplate="<b>External Balance (S1)</b><br>Year: %{x}<br>% of GDP: %{y:+.2f}%<extra></extra>",
                    )
                )
                fig_sb.add_hline(y=0, line_color="#444444", line_width=1.2)
                fig_sb.update_layout(
                    barmode="relative",
                    hovermode="x unified",
                    title=f"{focus_label}: Sectoral Financial Balances ({int(f_sb['year'].min())}–{lat_yr}, % of GDP)",
                    xaxis_title="Year",
                    yaxis_title="Net lending (+) / Net borrowing (−), % of GDP",
                    height=460,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    margin=dict(l=10, r=20, t=60, b=30),
                )
                show_chart(
                fig_sb,
                info=(
                    "**Economic Intuition (Godley's Identity)**\n\n"
                    "- Because every Euro spent is someone else's income, all three sectors **cannot** run surpluses simultaneously (`Private + Gov + RoW ≡ 0`).\n"
                    "- **Rest of World (`S2`)** is the mirror image of the country's current account: a negative `S2` bar means the country runs an *external surplus* (lending to foreigners).\n"
                    "- If the private sector desires a large financial surplus (e.g. Germany), it must be accommodated by either a government deficit or a current-account surplus."
                ),
            )

                st.divider()

                # Cross-country sectoral balances snapshot
                avail_sb_yrs = sorted(sec_win["year"].unique().tolist())
                sel_sb_yr = st.selectbox(
                    "Year for cross-country sectoral balances comparison",
                    options=avail_sb_yrs,
                    index=len(avail_sb_yrs) - 1,
                    key="gdp_sb_cross_yr",
                )
                sb_snap = sec_win[
                    (sec_win["geo"].isin(selected_geos)) & (sec_win["year"] == sel_sb_yr)
                ].sort_values("external_pct", ascending=True)

                if not sb_snap.empty:
                    fig_sbc = go.Figure()
                    for col_k, name, color in [
                        ("private_pct", "Private Sector", SECTORAL_BALANCE_COLORS["private_pct"]),
                        ("gov_pct", "General Government (S13)", SECTORAL_BALANCE_COLORS["gov_pct"]),
                        ("row_pct", "Rest of the World (S2)", SECTORAL_BALANCE_COLORS["row_pct"]),
                    ]:
                        fig_sbc.add_trace(
                            go.Bar(
                                y=sb_snap["geo_name"],
                                x=sb_snap[col_k],
                                name=name,
                                orientation="h",
                                marker_color=color,
                                hovertemplate=f"<b>%{{y}}</b> — {name}<br>% of GDP: %{{x:+.2f}}%<extra></extra>",
                            )
                        )
                    fig_sbc.add_vline(x=0, line_color="#444444", line_width=1.2)
                    fig_sbc.update_layout(
                        barmode="relative",
                        title=f"Cross-Country Sectoral Financial Balances ({sel_sb_yr}, % of GDP, sorted by External Balance)",
                        xaxis_title="Net lending (+) / Net borrowing (−), % of GDP",
                        yaxis_title="",
                        yaxis=dict(automargin=True),
                        height=max(380, len(sb_snap) * 28 + 110),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    )
                    show_chart(
                fig_sbc,
                info=(
                    "**Comparing Macro Imbalances Across Countries**\n\n"
                    "- Countries near the top with deeply negative `Rest of World (S2)` bars are large net exporters (external surplus).\n"
                    "- Countries where `Private` is negative (net borrowing) alongside a fiscal deficit rely on foreign capital inflows (`S2 > 0`), historically a vulnerability during credit tightening."
                ),
            )

                # Focus country sectoral balances table + CSV
                st.subheader(f"Table — {focus_label} Sectoral Balances (% of GDP)")
                sb_tbl = f_sb[
                    [
                        "year",
                        "private_pct",
                        "S14_S15_pct",
                        "S11_pct",
                        "S12_pct",
                        "gov_pct",
                        "row_pct",
                        "external_pct",
                    ]
                ].sort_values("year", ascending=False).rename(
                    columns={
                        "year": "Year",
                        "private_pct": "Private Total (%)",
                        "S14_S15_pct": "Households S14_S15 (%)",
                        "S11_pct": "Non-Fin. Corp. S11 (%)",
                        "S12_pct": "Fin. Corp. S12 (%)",
                        "gov_pct": "Government S13 (%)",
                        "row_pct": "Rest of World S2 (%)",
                        "external_pct": "External Balance S1 (%)",
                    }
                )
                for col_f in sb_tbl.columns[1:]:
                    sb_tbl[col_f] = sb_tbl[col_f].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "—")
                st.dataframe(sb_tbl, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download Sectoral Balances (CSV)",
                    data=f_sb.to_csv(index=False).encode("utf-8"),
                    file_name=f"sectoral_balances_{focus_geo}.csv",
                    mime="text/csv",
                )
            else:
                st.info(f"No sectoral balance series available for {focus_label}.")
        else:
            st.info("Eurostat returned no sectoral balances for this selection.")

    # =========================================================================
    # TAB 4: FISCAL BALANCES & PUBLIC DEBT
    # =========================================================================
    with tab_fiscal:
        st.subheader(f"General Government Fiscal Balance & Public Debt — {focus_label} (% of GDP)")
        if not fiscal_all.empty:
            fisc_win = fiscal_all[fiscal_all["year"] >= balances_since_year].copy()
            f_fisc = fisc_win[fisc_win["geo"] == focus_geo].sort_values("year")

            if not f_fisc.empty:
                lat_f = f_fisc.iloc[-1]
                f_yr = int(lat_f["year"])
                fk1, fk2, fk3, fk4 = st.columns(4)
                fk1.metric(
                    label=f"Fiscal Balance B9 ({f_yr})",
                    value=f"{lat_f['B9']:+.1f}%" if pd.notna(lat_f["B9"]) else "—",
                    delta="EU SGP deficit benchmark: −3.0%",
                    delta_color="off",
                    delta_arrow="off",
                )
                fk2.metric(
                    label=f"Primary Balance ({f_yr})",
                    value=f"{lat_f['primary_balance']:+.1f}%"
                    if pd.notna(lat_f["primary_balance"])
                    else "—",
                    delta=f"Interest burden (D41): {lat_f['D41PAY']:.1f}% of GDP"
                    if pd.notna(lat_f["D41PAY"])
                    else None,
                    delta_color="off",
                    delta_arrow="off",
                )
                fk3.metric(
                    label=f"Public Debt GD ({f_yr})",
                    value=f"{lat_f['GD']:.1f}%" if pd.notna(lat_f["GD"]) else "—",
                    delta="EU SGP debt benchmark: 60.0%",
                    delta_color="off",
                    delta_arrow="off",
                )
                fk4.metric(
                    label=f"Gov. Revenue / Expenditure ({f_yr})",
                    value=(
                        f"{lat_f['TR']:.1f}% / {lat_f['TE']:.1f}%"
                        if (pd.notna(lat_f["TR"]) and pd.notna(lat_f["TE"]))
                        else "—"
                    ),
                    delta=f"Public investment (P51G): {lat_f['P51G']:.1f}%"
                    if pd.notna(lat_f["P51G"])
                    else None,
                    delta_color="off",
                    delta_arrow="off",
                )

                # Chart 1: Headline Fiscal Balance vs Primary Balance + -3% Maastricht line
                fig_fb = go.Figure()
                bar_cols = [
                    EUROSTAT_GREEN if (pd.notna(v) and v >= 0) else EUROSTAT_RED
                    for v in f_fisc["B9"]
                ]
                fig_fb.add_trace(
                    go.Bar(
                        x=f_fisc["year"],
                        y=f_fisc["B9"],
                        name="Headline Fiscal Balance (B9, % of GDP)",
                        marker_color=bar_cols,
                        opacity=0.82,
                        hovertemplate="<b>Fiscal Balance (B9)</b><br>Year: %{x}<br>%{y:+.1f}% of GDP<extra></extra>",
                    )
                )
                fig_fb.add_trace(
                    go.Scatter(
                        x=f_fisc["year"],
                        y=f_fisc["primary_balance"],
                        name="Primary Balance (B9 + Interest, % of GDP)",
                        mode="lines+markers",
                        line=dict(color=EUROSTAT_BLUE, width=2.6),
                        marker=dict(size=6),
                        hovertemplate="<b>Primary Balance</b><br>Year: %{x}<br>%{y:+.1f}% of GDP<extra></extra>",
                    )
                )
                fig_fb.add_hline(y=0, line_color="#444444", line_width=1)
                fig_fb.add_hline(
                    y=-3.0,
                    line_dash="dash",
                    line_color="#555555",
                    annotation_text="−3.0% EU SGP Threshold",
                    annotation_position="bottom right",
                )
                fig_fb.update_layout(
                    title=f"{focus_label}: Headline vs. Primary Fiscal Balance ({int(f_fisc['year'].min())}–{f_yr}, % of GDP)",
                    xaxis_title="Year",
                    yaxis_title="% of GDP",
                    hovermode="x unified",
                    height=410,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                show_chart(
                fig_fb,
                info=(
                    "**Why the Primary Balance Matters**\n\n"
                    "- The **Primary Balance** (`B9 + Interest`) strips out inherited debt-service costs and measures the *current* discretionary fiscal stance.\n"
                    "- When nominal GDP growth (`g`) is below the effective interest rate (`r`), a country needs a primary surplus to stabilize its debt-to-GDP ratio."
                ),
            )

                # Chart 2: Dual Panel — Revenue vs Expenditure & Maastricht Public Debt
                fig_f2 = make_subplots(
                    rows=1,
                    cols=2,
                    subplot_titles=(
                        f"Gov. Revenue vs. Expenditure ({focus_label}, % GDP)",
                        f"Maastricht Public Gross Debt ({focus_label}, % GDP)",
                    ),
                    horizontal_spacing=0.10,
                )
                fig_f2.add_trace(
                    go.Scatter(
                        x=f_fisc["year"],
                        y=f_fisc["TR"],
                        name="Total Revenue (TR)",
                        mode="lines+markers",
                        line=dict(color=EUROSTAT_GREEN, width=2.4),
                    ),
                    row=1,
                    col=1,
                )
                fig_f2.add_trace(
                    go.Scatter(
                        x=f_fisc["year"],
                        y=f_fisc["TE"],
                        name="Total Expenditure (TE)",
                        mode="lines+markers",
                        line=dict(color=EUROSTAT_RED, width=2.4),
                    ),
                    row=1,
                    col=1,
                )
                fig_f2.add_trace(
                    go.Scatter(
                        x=f_fisc["year"],
                        y=f_fisc["GD"],
                        name="Gross Public Debt (GD)",
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor="rgba(14, 71, 203, 0.12)",
                        line=dict(color=EUROSTAT_BLUE, width=2.6),
                    ),
                    row=1,
                    col=2,
                )
                fig_f2.add_hline(
                    y=60.0,
                    line_dash="dash",
                    line_color="#555555",
                    annotation_text="60% SGP",
                    row=1,
                    col=2,
                )
                fig_f2.update_layout(
                    height=380,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
                    margin=dict(l=10, r=20, t=45, b=70),
                )
                show_chart(
                fig_f2,
                info=(
                    "**Fiscal Structure & Public Investment Quality**\n\n"
                    "- Comparing **Revenue (`TR`)** and **Expenditure (`TE`)** shows the size of the public sector relative to GDP (typically ~45–55% in Western Europe vs. ~35–40% in CEE).\n"
                    "- Watch **Public Investment (`P51G`)**: fiscal consolidations often cut public investment first, which can weigh on long-run potential growth."
                ),
            )

                st.divider()

                # Chart 3: Cross-Country Fiscal Quadrant (Fiscal Balance vs Public Debt)
                avail_f_yrs = sorted(fisc_win["year"].unique().tolist())
                sel_f_yr = st.selectbox(
                    "Year for cross-country fiscal position comparison",
                    options=avail_f_yrs,
                    index=len(avail_f_yrs) - 1,
                    key="gdp_fiscal_cross_yr",
                )
                f_snap = fisc_win[
                    (fisc_win["geo"].isin(selected_geos)) & (fisc_win["year"] == sel_f_yr)
                ].dropna(subset=["B9", "GD"])

                if not f_snap.empty:
                    f_snap = f_snap.copy()
                    f_snap["Group"] = f_snap["geo"].map(
                        lambda g: "Aggregate" if g in ("EA", "EA21", "EA20", "EU27_2020") else "Country"
                    )
                    fig_fq = px.scatter(
                        f_snap,
                        x="B9",
                        y="GD",
                        text="geo",
                        color="Group",
                        color_discrete_map={"Aggregate": EUROSTAT_GOLD, "Country": EUROSTAT_BLUE},
                        hover_name="geo_name",
                        hover_data=["primary_balance", "D41PAY", "TR", "TE", "P51G"],
                        labels={
                            "B9": "Fiscal Balance B9 (% of GDP)",
                            "GD": "Public Gross Debt GD (% of GDP)",
                        },
                        title=f"European Fiscal Position Quadrant: Deficit vs. Debt ({sel_f_yr})",
                    )
                    fig_fq.update_traces(textposition="top center", marker=dict(size=12))
                    fig_fq.add_vline(
                        x=-3.0,
                        line_dash="dash",
                        line_color="#555555",
                        annotation_text="−3.0% Deficit",
                    )
                    fig_fq.add_vline(x=0.0, line_dash="dot", line_color="#888888")
                    fig_fq.add_hline(
                        y=60.0,
                        line_dash="dash",
                        line_color="#555555",
                        annotation_text="60% Debt",
                    )
                    fig_fq.update_layout(height=440)
                    show_chart(
                fig_fq,
                info=(
                    "**Reading the EU Fiscal Surveillance Map**\n\n"
                    "- **Upper-left (`Debt < 60%`, `Balance > −3%`):** Satisfies both Maastricht benchmarks.\n"
                    "- **Lower-right (`Debt > 60%`, `Balance < −3%`):** Subject to EU Excessive Deficit Procedure (EDP) scrutiny and higher sovereign-spread sensitivity when rates rise."
                ),
            )

                # Cross-country fiscal summary table + CSV
                st.subheader(f"Table — Cross-Country Fiscal Summary ({sel_f_yr}, % of GDP)")
                ft = fisc_win[
                    (fisc_win["geo"].isin(selected_geos)) & (fisc_win["year"] == sel_f_yr)
                ][
                    ["geo_name", "B9", "primary_balance", "D41PAY", "TR", "TE", "P51G", "GD"]
                ].sort_values("B9", ascending=False).rename(
                    columns={
                        "geo_name": "Country / Area",
                        "B9": "Fiscal Balance (%)",
                        "primary_balance": "Primary Balance (%)",
                        "D41PAY": "Interest (%)",
                        "TR": "Revenue (%)",
                        "TE": "Expenditure (%)",
                        "P51G": "Public Investment (%)",
                        "GD": "Gross Debt (%)",
                    }
                )
                for c in ft.columns[1:]:
                    ft[c] = ft[c].map(lambda v: f"{v:.1f}" if pd.notna(v) else "—")
                st.dataframe(ft, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download Fiscal Summary Table (CSV)",
                    data=ft.to_csv(index=False).encode("utf-8"),
                    file_name=f"fiscal_summary_{sel_f_yr}.csv",
                    mime="text/csv",
                )
            else:
                st.info(f"No fiscal accounts available for {focus_label}.")
        else:
            st.info("Eurostat returned no government fiscal accounts for this selection.")

    # =========================================================================
    # TAB 5: GROWTH TRENDS
    # =========================================================================
    with tab_trends:
        unit_label = GDP_UNITS[gdp_unit]
        st.subheader(f"Country GDP Trends — {unit_label}")
        trend_item = st.selectbox(
            "National accounts item",
            options=["B1GQ", "P31_S14_S15", "P3_S13", "P51G", "P6", "P7"],
            index=0,
            format_func=lambda c: GDP_ITEMS.get(c, c),
            key="gdp_trend_item",
        )

        c_ts = gdp_df[
            (gdp_df["geo"].isin(selected_geos))
            & (gdp_df["na_item"] == trend_item)
            & (gdp_df["unit"] == gdp_unit)
        ].sort_values("date")

        if not c_ts.empty:
            fig_ts = px.line(
                c_ts,
                x="time",
                y="value",
                color="geo_name",
                markers=True,
                labels={"time": "Quarter", "value": unit_label, "geo_name": "Country / Area"},
                title=f"{GDP_ITEMS.get(trend_item, trend_item)} — {unit_label} ({since_q} to {until_q})",
            )
            if gdp_unit in ("CLV_PCH_SM", "CLV_PCH_PRE", "PD_PCH_SM_EUR"):
                fig_ts.add_hline(y=0, line_dash="dot", line_color="#555555")
            fig_ts.update_layout(hovermode="x unified", height=440)
            show_chart(
                fig_ts,
                info=(
                    "**GDP & Expenditure Component Time Series**\n\n"
                    "Tracks the selected national accounts aggregate and growth basis (YoY %, QoQ %, or index) "
                    "across your chosen countries over time (`namq_10_gdp`, seasonally & calendar adjusted)."
                ),
            )
        else:
            st.info("No GDP time-series data available for the selected countries and metric.")

    # =========================================================================
    # TAB 6: COUNTRY RANKING & HEATMAP
    # =========================================================================
    with tab_ranking:
        avail_q = sorted(
            gdp_df[(gdp_df["na_item"] == "B1GQ") & (gdp_df["unit"] == gdp_unit)]["time"]
            .unique()
            .tolist()
        )
        rank_q = (
            st.selectbox(
                "Quarter to rank",
                options=avail_q,
                index=len(avail_q) - 1,
                key="gdp_rank_q",
            )
            if avail_q
            else ref_q
        )

        rank_df = gdp_df[
            (gdp_df["geo"].isin(selected_geos))
            & (gdp_df["na_item"] == "B1GQ")
            & (gdp_df["unit"] == gdp_unit)
            & (gdp_df["time"] == rank_q)
        ].sort_values("value", ascending=True)

        if not rank_df.empty:
            rank_df["bar_color"] = [
                EUROSTAT_GOLD
                if g in (focus_geo, "EA", "EU27_2020")
                else (EUROSTAT_RED if (v < 0 and "PCH" in gdp_unit) else EUROSTAT_BLUE)
                for g, v in zip(rank_df["geo"], rank_df["value"])
            ]
            rank_df["value_label"] = [
                format_rate(v, f) for v, f in zip(rank_df["value"], rank_df["flag"])
            ]
            fig_rank = go.Figure(
                go.Bar(
                    x=rank_df["value"],
                    y=rank_df["geo_name"],
                    orientation="h",
                    marker_color=rank_df["bar_color"],
                    text=rank_df["value_label"],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Value: %{x:.1f}<extra></extra>",
                )
            )
            if "PCH" in gdp_unit:
                fig_rank.add_vline(x=0, line_color="#444444", line_width=1)
            fig_rank.update_layout(
                title=f"GDP Ranking — {GDP_UNITS[gdp_unit]} ({rank_q})",
                xaxis_title=GDP_UNITS[gdp_unit],
                yaxis_title="",
                height=max(360, len(rank_df) * 28 + 90),
                margin=dict(l=10, r=40, t=50, b=30),
            )
            show_chart(
                fig_rank,
                info=(
                    "**Cross-Country Real GDP Growth Ranking**\n\n"
                    "Ranks selected European economies by quarterly Real GDP growth (`namq_10_gdp`) for the chosen "
                    "quarter and unit (YoY % or QoQ %)."
                ),
            )

        st.divider()

        st.subheader(f"GDP Momentum: YoY vs. QoQ Real Growth ({rank_q})")
        scat = gdp_df[
            (gdp_df["geo"].isin(selected_geos))
            & (gdp_df["na_item"] == "B1GQ")
            & (gdp_df["time"] == rank_q)
            & (gdp_df["unit"].isin(["CLV_PCH_SM", "CLV_PCH_PRE"]))
        ]
        if not scat.empty:
            piv = scat.pivot_table(
                index=["geo", "geo_name"], columns="unit", values="value", aggfunc="first"
            ).reset_index()
            if {"CLV_PCH_SM", "CLV_PCH_PRE"}.issubset(piv.columns):
                piv = piv.dropna(subset=["CLV_PCH_SM", "CLV_PCH_PRE"])
                piv["Group"] = piv["geo"].map(
                    lambda g: "Aggregate" if g in ("EA", "EA21", "EA20", "EU27_2020") else "Country"
                )
                fig_sc = px.scatter(
                    piv,
                    x="CLV_PCH_SM",
                    y="CLV_PCH_PRE",
                    text="geo",
                    color="Group",
                    color_discrete_map={"Aggregate": EUROSTAT_GOLD, "Country": EUROSTAT_BLUE},
                    hover_name="geo_name",
                    labels={
                        "CLV_PCH_SM": "Annual real GDP growth (%, YoY)",
                        "CLV_PCH_PRE": "Quarterly real GDP growth (%, QoQ)",
                    },
                    title=f"Real GDP Growth Momentum ({rank_q})",
                )
                fig_sc.update_traces(textposition="top center", marker=dict(size=11))
                fig_sc.add_hline(y=0, line_dash="dot", line_color="#777777")
                fig_sc.add_vline(x=0, line_dash="dot", line_color="#777777")
                fig_sc.update_layout(height=420)
                show_chart(
                fig_sc,
                info=(
                    "**GDP Growth Momentum (YoY vs. QoQ %)**\n\n"
                    "Plots annual Real GDP growth (x-axis) against quarter-on-quarter growth (y-axis). "
                    "Upper-right indicates solid ongoing expansion; lower-right warns of a recent slowdown; "
                    "lower-left signals contraction."
                ),
            )

        st.divider()

        st.subheader(f"GDP Heatmap Across Time — {GDP_UNITS[gdp_unit]}")
        heat_sub = gdp_df[
            (gdp_df["geo"].isin(selected_geos))
            & (gdp_df["na_item"] == "B1GQ")
            & (gdp_df["unit"] == gdp_unit)
        ]
        if not heat_sub.empty:
            hp = heat_sub.pivot_table(
                index="geo_name", columns="time", values="value", aggfunc="first"
            )
            hp = hp.sort_values(by=hp.columns[-1], ascending=False)
            fig_h = px.imshow(
                hp,
                aspect="auto",
                color_continuous_scale="RdYlGn" if "PCH" in gdp_unit else "Blues",
                color_continuous_midpoint=0 if "PCH" in gdp_unit else None,
                labels=dict(x="Quarter", y="Country / Area", color=GDP_UNITS[gdp_unit]),
                text_auto=".1f" if hp.shape[1] <= 16 else False,
            )
            fig_h.update_layout(
                height=max(360, len(hp) * 24 + 100),
                margin=dict(l=10, r=20, t=30, b=30),
            )
            show_chart(
                fig_h,
                info=(
                    "**Country × Quarter Real GDP Heatmap**\n\n"
                    "Displays quarterly Real GDP growth (`namq_10_gdp`) across countries and time. Green cells "
                    "mark expansions and red cells highlight contractions (such as the 2020 COVID shock)."
                ),
            )

    # =========================================================================
    # TAB 7: RAW DATA & API EXPLORER
    # =========================================================================
    with tab_data:
        st.subheader("Processed Eurostat Quarterly GDP Data (`namq_10_gdp`)")
        cols = [
            c
            for c in ["time", "geo", "geo_name", "na_item", "item_name", "unit", "value", "flag"]
            if c in gdp_df.columns
        ]
        st.dataframe(
            gdp_df[cols].sort_values(["time", "geo", "na_item"], ascending=[False, True, True]),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "⬇️ Download filtered GDP dataset (CSV)",
            data=gdp_df[cols].to_csv(index=False).encode("utf-8"),
            file_name=f"eurostat_gdp_{since_q}_to_{until_q}.csv",
            mime="text/csv",
        )
        st.divider()
        st.subheader("Eurostat API Metadata & Reproducibility")
        st.markdown(
            f"""
            * **Quarterly GDP (`{gdp_res.dataset}`):** updated `{format_updated(gdp_res.updated)}`
            * **Sectoral Financial Balances (`{sec_bal_res.dataset}`):** updated `{format_updated(sec_bal_res.updated)}`
            * **Fiscal Accounts (`{fiscal_res.dataset}` & `{debt_res.dataset}`):** updated `{format_updated(fiscal_res.updated)}`
            """
        )
        with st.expander("Inspect exact Eurostat API request URLs"):
            for lbl, res in [
                ("Quarterly GDP (`namq_10_gdp`)", gdp_res),
                ("Sectoral Financial Balances (`nasa_10_nf_tr`)", sec_bal_res),
                ("Government Fiscal Accounts (`gov_10a_main`)", fiscal_res),
                ("Government Gross Debt (`gov_10dd_edpt1`)", debt_res),
            ]:
                st.caption(lbl)
                st.code(res.request_url, language="text")
