"""GDP & Economic Growth section view (Eurostat ``namq_10_gdp``)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import (
    GDP_CONTRIBUTION_UNITS,
    GDP_EXPENDITURE_CONTRIB_ITEMS,
    GDP_ITEMS,
    GDP_UNITS,
    GEO_LABELS,
    build_quarterly_table,
    format_rate,
    month_to_quarter,
)
from views.shared import (
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_RED,
    GDP_CONTRIB_COLORS,
    cached_gdp_data,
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
    """Render the quarterly GDP & Economic Growth section."""
    with st.sidebar:
        st.divider()
        st.subheader("GDP Options")
        gdp_unit = st.selectbox(
            "Primary GDP metric (charts)",
            options=list(GDP_UNITS.keys()),
            index=0,
            format_func=lambda u: GDP_UNITS[u],
            key="gdp_unit",
        )
        contrib_mode = st.selectbox(
            "Growth contribution basis",
            options=list(GDP_CONTRIBUTION_UNITS.keys()),
            index=0,
            format_func=lambda u: GDP_CONTRIBUTION_UNITS[u],
            key="gdp_contrib_unit",
        )

    since_q = month_to_quarter(start_month)
    until_q = month_to_quarter(end_month)
    # Ensure at least 6 quarters of history for tables even when a short window is selected
    end_p = pd.Period(until_q.replace("-", ""), freq="Q")
    min_table_p = end_p - 6
    fetch_since_q = min(since_q, f"{min_table_p.year}-Q{min_table_p.quarter}")

    query_geos = tuple(dict.fromkeys([focus_geo, *selected_geos]))
    query_items = tuple(GDP_ITEMS.keys())
    query_units = tuple(
        dict.fromkeys(
            ["CLV_PCH_SM", "CLV_PCH_PRE", "PD_PCH_SM_EUR", gdp_unit, contrib_mode]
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
    except Exception as exc:
        st.error(f"Error fetching GDP data from Eurostat API: {exc}")
        return

    gdp_all = gdp_res.data
    if gdp_all.empty:
        st.warning("Eurostat returned no quarterly GDP data for this selection.")
        return

    gdp_df = gdp_all[(gdp_all["time"] >= since_q) & (gdp_all["time"] <= until_q)].copy()

    focus_gdp = gdp_all[
        (gdp_all["geo"] == focus_geo)
        & (gdp_all["na_item"] == "B1GQ")
        & (gdp_all["unit"] == "CLV_PCH_SM")
    ]
    ref_q = focus_gdp["time"].max() if not focus_gdp.empty else gdp_all["time"].max()
    prev_q = prev_quarter_str(ref_q)

    focus_label = GEO_LABELS.get(focus_geo, focus_geo)
    yoy_val, yoy_flag = _get_gdp_point(gdp_all, focus_geo, "B1GQ", "CLV_PCH_SM", ref_q)
    qoq_val, qoq_flag = _get_gdp_point(gdp_all, focus_geo, "B1GQ", "CLV_PCH_PRE", ref_q)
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
        headline = f"Eurostat Quarterly GDP & National Accounts — {focus_label}"
        sub_html = f"Selected window: {since_q} to {until_q}."

    render_banner(
        kicker=(
            f"Eurostat Quarterly National Accounts (namq_10_gdp) &nbsp;•&nbsp; {ref_q} "
            f"&nbsp;•&nbsp; API Updated: {format_updated(gdp_res.updated)}"
        ),
        headline=headline,
        subtitle_html=sub_html,
    )

    tab_overview, tab_trends, tab_ranking, tab_data = st.tabs(
        [
            "📋 GDP Release View",
            "📈 Growth Trends & Contributions",
            "🌍 Country Ranking & Heatmap",
            "🔍 Raw Data & API Explorer",
        ]
    )

    # --- TAB 1: GDP RELEASE VIEW ---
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

        # Expenditure components horizontal bar chart (YoY) — use latest quarter where breakdown is published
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
                plot_bgcolor="white",
            )
            st.plotly_chart(fig_bar, width="stretch")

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

    # --- TAB 2: GROWTH TRENDS & CONTRIBUTIONS ---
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
            st.plotly_chart(fig_ts, width="stretch")
        else:
            st.info("No GDP time-series data available for the selected countries and metric.")

        st.divider()

        # Official Eurostat Expenditure Contributions to GDP Growth
        st.subheader(
            f"Expenditure Contributions to Real GDP Growth — {focus_label} "
            f"({'YoY' if contrib_mode == 'CON_PPCH_SM' else 'QoQ'}, percentage points)"
        )
        contrib_df = gdp_df[
            (gdp_df["geo"] == focus_geo)
            & (gdp_df["unit"] == contrib_mode)
            & (gdp_df["na_item"].isin(GDP_EXPENDITURE_CONTRIB_ITEMS))
        ].sort_values("date")

        headline_unit = "CLV_PCH_SM" if contrib_mode == "CON_PPCH_SM" else "CLV_PCH_PRE"
        headline_line = gdp_df[
            (gdp_df["geo"] == focus_geo)
            & (gdp_df["unit"] == headline_unit)
            & (gdp_df["na_item"] == "B1GQ")
        ].sort_values("date")

        if not contrib_df.empty:
            fig_c = go.Figure()
            for item_code in GDP_EXPENDITURE_CONTRIB_ITEMS:
                sub_c = contrib_df[contrib_df["na_item"] == item_code]
                if not sub_c.empty:
                    fig_c.add_trace(
                        go.Bar(
                            x=sub_c["time"],
                            y=sub_c["value"],
                            name=GDP_ITEMS[item_code],
                            marker_color=GDP_CONTRIB_COLORS.get(item_code, EUROSTAT_BLUE),
                            hovertemplate=(
                                f"<b>{GDP_ITEMS[item_code]}</b><br>"
                                "Contribution: %{y:+.2f} pp<extra></extra>"
                            ),
                        )
                    )
            if not headline_line.empty:
                fig_c.add_trace(
                    go.Scatter(
                        x=headline_line["time"],
                        y=headline_line["value"],
                        name="Real GDP growth (%)",
                        mode="lines+markers",
                        line=dict(color="#1B2330", width=2.5),
                        marker=dict(size=6),
                        hovertemplate="<b>Real GDP</b><br>Growth: %{y:+.1f}%<extra></extra>",
                    )
                )
            fig_c.add_hline(y=0, line_color="#666666", line_width=1)
            fig_c.update_layout(
                barmode="relative",
                hovermode="x unified",
                yaxis_title="Percentage points (pp) / Real GDP growth (%)",
                xaxis_title="Quarter",
                height=440,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_c, width="stretch")
            st.caption(
                "Official Eurostat growth contributions (`CON_PPCH_SM` / `CON_PPCH_PRE`). "
                "The gap between stacked bars and total GDP reflects changes in inventories and statistical discrepancy."
            )
        else:
            st.info("Expenditure growth contributions are not published for this focus region.")

    # --- TAB 3: COUNTRY RANKING & HEATMAP ---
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
            st.plotly_chart(fig_rank, width="stretch")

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
                st.plotly_chart(fig_sc, width="stretch")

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
            st.plotly_chart(fig_h, width="stretch")

    # --- TAB 4: RAW DATA & API EXPLORER ---
    with tab_data:
        st.subheader("Processed Eurostat Quarterly GDP Data")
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
            * **Dataset:** `{gdp_res.dataset}` — {gdp_res.label or 'Quarterly GDP & main components'}
            * **Last updated:** `{gdp_res.updated or 'N/A'}`
            * **Rows loaded in current view:** `{len(gdp_df):,}`
            """
        )
        with st.expander("Inspect exact Eurostat API request URL"):
            st.code(gdp_res.request_url, language="text")
