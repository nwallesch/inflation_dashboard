"""Eurostat HICP Inflation Dashboard (Streamlit + Plotly).

Pulls live monthly inflation data (``prc_hicp_minr``) and HICP item weights
(``prc_hicp_iw``) directly from Eurostat's Dissemination Statistics API v1.0.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eurostat_client import (
    ALL_COMPONENTS,
    COICOP_DIVISIONS,
    EA21_COUNTRIES,
    FLASH_TABLE_COMPONENTS,
    GEO_LABELS,
    GEO_PRESETS,
    MAIN_FOUR_COMPONENTS,
    UNITS,
    build_country_comparison_table,
    build_flash_components_table,
    fetch_available_months,
    fetch_hicp_rates,
    fetch_hicp_weights,
    format_rate,
)

# ---------------------------------------------------------------------------
# Page config & Eurostat-inspired styling
# ---------------------------------------------------------------------------

EUROSTAT_BLUE = "#0E47CB"
EUROSTAT_GOLD = "#CCA300"
EUROSTAT_GREEN = "#2E8B57"
EUROSTAT_TEAL = "#208486"
EUROSTAT_ORANGE = "#D96B27"
EUROSTAT_SLATE = "#4A5568"

COMPONENT_COLORS: dict[str, str] = {
    "TOTAL": EUROSTAT_GOLD,
    "NRG": "#D9534F",
    "SERV": EUROSTAT_BLUE,
    "FOOD": EUROSTAT_GREEN,
    "IGD_NNRG": EUROSTAT_TEAL,
    "TOT_X_NRG_FOOD": "#6C3EB8",
    "TOT_X_NRG": "#388AE2",
    "FOOD_NP": "#68A357",
    "FOOD_P": "#AA5F18",
}

st.set_page_config(
    page_title="Eurostat Inflation Dashboard (HICP)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .euro-banner {
            border-left: 5px solid #0E47CB;
            background: linear-gradient(90deg, #F4F6FA 0%, #FFFFFF 100%);
            padding: 1rem 1.25rem;
            border-radius: 0.4rem;
            margin-bottom: 1rem;
        }
        .euro-kicker {
            color: #0E47CB;
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }
        .euro-headline {
            font-size: 1.75rem;
            font-weight: 700;
            color: #1B2330;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .euro-sub {
            color: #4A5568;
            font-size: 0.95rem;
            margin: 0;
        }
        .euro-note {
            font-size: 0.82rem;
            color: #5A6577;
            margin-top: 0.35rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Eurostat API wrappers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner="Loading available time periods from Eurostat...")
def cached_available_months() -> list[str]:
    return fetch_available_months(geo="EA")


@st.cache_data(ttl=3600, show_spinner="Fetching HICP rates from Eurostat API...")
def cached_hicp_rates(
    geos: tuple[str, ...],
    components: tuple[str, ...],
    units: tuple[str, ...],
    since: str,
    until: str,
):
    return fetch_hicp_rates(
        geos=geos,
        components=components,
        units=units,
        since=since,
        until=until,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching HICP item weights from Eurostat API...")
def cached_hicp_weights(
    geos: tuple[str, ...],
    components: tuple[str, ...],
    years: tuple[str, ...],
):
    return fetch_hicp_weights(geos=geos, components=components, years=years)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def format_month_long(ym: str) -> str:
    dt = pd.to_datetime(ym, format="%Y-%m", errors="coerce")
    return dt.strftime("%B %Y") if pd.notna(dt) else ym


def get_point(
    df: pd.DataFrame, geo: str, component: str, unit: str, month: str
) -> tuple[float | None, str]:
    sub = df[
        (df["geo"] == geo)
        & (df["coicop18"] == component)
        & (df["unit"] == unit)
        & (df["time"] == month)
    ]
    if sub.empty:
        return None, ""
    row = sub.iloc[0]
    return float(row["value"]), str(row["flag"])


def prev_month_str(ym: str) -> str:
    dt = pd.to_datetime(ym, format="%Y-%m") - pd.DateOffset(months=1)
    return dt.strftime("%Y-%m")


def apply_preset_callback() -> None:
    preset_name = st.session_state["geo_preset"]
    if preset_name in GEO_PRESETS:
        st.session_state["selected_geos"] = list(GEO_PRESETS[preset_name])


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🇪🇺 Inflation Controls")
    st.caption("Live data via Eurostat Dissemination API (`prc_hicp_minr` & `prc_hicp_iw`)")

    if st.button("🔄 Refresh live data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    try:
        available_months = cached_available_months()
    except Exception as exc:
        st.error(f"Could not connect to Eurostat API: {exc}")
        st.stop()

    if not available_months:
        st.error("No time periods returned by Eurostat API.")
        st.stop()

    latest_month = available_months[-1]
    default_start_idx = max(0, len(available_months) - 24)
    default_start = available_months[default_start_idx]

    st.subheader("1. Time Period")
    col_s, col_e = st.columns(2)
    with col_s:
        start_month = st.selectbox(
            "From",
            options=available_months,
            index=available_months.index(default_start),
        )
    with col_e:
        valid_end_months = [m for m in available_months if m >= start_month]
        end_month = st.selectbox(
            "To (Reference)",
            options=valid_end_months,
            index=len(valid_end_months) - 1,
        )

    st.subheader("2. Geography")
    geo_options = list(GEO_LABELS.keys())
    focus_geo = st.selectbox(
        "Focus region / country",
        options=geo_options,
        index=geo_options.index("EA"),
        format_func=lambda code: GEO_LABELS.get(code, code),
        help="Used for the Eurostat Release Overview, component bar chart, and Table 1.",
    )

    if "selected_geos" not in st.session_state:
        st.session_state["selected_geos"] = list(GEO_PRESETS["Euro area (EA21)"])

    st.selectbox(
        "Country preset",
        options=["Custom"] + list(GEO_PRESETS.keys()),
        index=1,
        key="geo_preset",
        on_change=apply_preset_callback,
    )

    selected_geos = st.multiselect(
        "Countries / areas to compare",
        options=geo_options,
        key="selected_geos",
        format_func=lambda code: GEO_LABELS.get(code, code),
    )

    if not selected_geos:
        st.warning("Select at least one country or area.")
        st.stop()

    st.subheader("3. Metric & Categories")
    selected_unit = st.selectbox(
        "Primary metric (charts)",
        options=list(UNITS.keys()),
        index=0,
        format_func=lambda u: UNITS[u],
    )

    include_coicop_divisions = st.checkbox(
        "Include COICOP 2018 divisions (CP01–CP13)",
        value=False,
        help="Fetches all 13 top-level consumption categories (Food, Housing, Transport, etc.).",
    )

    show_ecb_target = st.checkbox(
        "Show 2.0% ECB inflation target line",
        value=True,
        disabled=(selected_unit not in ("RCH_A", "RCH_MV12MAVR")),
    )


# ---------------------------------------------------------------------------
# Fetch live data from Eurostat API
# ---------------------------------------------------------------------------

# Ensure the focus_geo is always included in the query
query_geos = tuple(dict.fromkeys([focus_geo, *selected_geos]))

# Always fetch Eurostat flash components; optionally add COICOP 2-digit divisions
query_components_list = list(FLASH_TABLE_COMPONENTS.keys())
if include_coicop_divisions:
    query_components_list.extend(COICOP_DIVISIONS.keys())
query_components = tuple(dict.fromkeys(query_components_list))

# Always include RCH_A and RCH_M for Eurostat summary tables + user's chosen unit
query_units = tuple(dict.fromkeys(["RCH_A", "RCH_M", selected_unit]))

# Make sure year-ago month is fetched if user selected a narrow window (< 13 months)
ref_year_ago = (
    pd.to_datetime(end_month, format="%Y-%m") - pd.DateOffset(years=1)
).strftime("%Y-%m")
fetch_since = min(start_month, ref_year_ago)

# Years needed for HICP weights (for table + weighted contribution chart)
start_yr = int(start_month[:4])
end_yr = int(end_month[:4])
weight_years = tuple(str(y) for y in range(start_yr, end_yr + 1))

try:
    rates_res = cached_hicp_rates(
        geos=query_geos,
        components=query_components,
        units=query_units,
        since=fetch_since,
        until=end_month,
    )
    weights_res = cached_hicp_weights(
        geos=(focus_geo,),
        components=query_components,
        years=weight_years,
    )
except Exception as exc:
    st.error(f"Error fetching data from Eurostat API: {exc}")
    st.stop()

rates_all_df = rates_res.data
weights_df = weights_res.data

if rates_all_df.empty:
    st.warning("Eurostat returned no observations for this selection. Try broadening the time range or countries.")
    st.stop()

# Filter view dataframe to the exact user-selected [start_month, end_month] range
rates_df = rates_all_df[
    (rates_all_df["time"] >= start_month) & (rates_all_df["time"] <= end_month)
].copy()

# Determine actual latest available month for the focus_geo inside the selection
focus_annual = rates_all_df[
    (rates_all_df["geo"] == focus_geo)
    & (rates_all_df["unit"] == "RCH_A")
    & (rates_all_df["coicop18"] == "TOTAL")
    & (rates_all_df["time"] <= end_month)
]
effective_ref_month = (
    focus_annual["time"].max() if not focus_annual.empty else end_month
)
prev_ref_month = prev_month_str(effective_ref_month)


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------

focus_label = GEO_LABELS.get(focus_geo, focus_geo)
headline_val, headline_flag = get_point(
    rates_all_df, focus_geo, "TOTAL", "RCH_A", effective_ref_month
)
prev_val, _ = get_point(rates_all_df, focus_geo, "TOTAL", "RCH_A", prev_ref_month)

if headline_val is not None and prev_val is not None:
    if headline_val < prev_val:
        direction_phrase = f"down to {headline_val:.1f}%"
    elif headline_val > prev_val:
        direction_phrase = f"up to {headline_val:.1f}%"
    else:
        direction_phrase = f"stable at {headline_val:.1f}%"
    headline_title = f"{focus_label} annual inflation {direction_phrase}"
    est_note = " (est.)" if headline_flag == "e" else ""
    sub_text = (
        f"In {format_month_long(effective_ref_month)}, annual inflation stood at "
        f"<strong>{headline_val:.1f}%{est_note}</strong> "
        f"(compared with <strong>{prev_val:.1f}%</strong> in {format_month_long(prev_ref_month)})."
    )
elif headline_val is not None:
    headline_title = f"{focus_label} annual inflation at {headline_val:.1f}%"
    sub_text = (
        f"Reference period: <strong>{format_month_long(effective_ref_month)}</strong>."
    )
else:
    headline_title = f"Eurostat HICP Inflation Explorer — {focus_label}"
    sub_text = f"Selected window: {format_month_long(start_month)} to {format_month_long(end_month)}."

updated_str = (
    rates_res.updated.replace("T", " ").replace("Z", " UTC")
    if rates_res.updated
    else "N/A"
)

st.markdown(
    f"""
    <div class="euro-banner">
        <div class="euro-kicker">
            Eurostat HICP Indicators &nbsp;•&nbsp; {format_month_long(effective_ref_month)}
            &nbsp;•&nbsp; API Updated: {updated_str}
        </div>
        <div class="euro-headline">{headline_title}</div>
        <p class="euro-sub">{sub_text}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_trends, tab_ranking, tab_data = st.tabs(
    [
        "📋 Eurostat Release View",
        "📈 Time Series & Trends",
        "🌍 Country Ranking & Heatmap",
        "🔍 Raw Data & API Explorer",
    ]
)


# ===========================================================================
# TAB 1: EUROSTAT RELEASE VIEW
# ===========================================================================

with tab_overview:
    # KPI row
    kpi_specs = [
        ("All-items HICP", "TOTAL"),
        ("Core (excl. energy & food)", "TOT_X_NRG_FOOD"),
        ("Energy", "NRG"),
        ("Services", "SERV"),
        ("Food, alcohol & tobacco", "FOOD"),
    ]
    kpi_cols = st.columns(len(kpi_specs))
    for col, (label, code) in zip(kpi_cols, kpi_specs):
        cur, cur_flag = get_point(
            rates_all_df, focus_geo, code, "RCH_A", effective_ref_month
        )
        prv, _ = get_point(rates_all_df, focus_geo, code, "RCH_A", prev_ref_month)
        est_suffix = " (e)" if cur_flag == "e" else ""
        val_txt = f"{cur:.1f}%{est_suffix}" if cur is not None else "—"
        delta_txt = (
            f"{cur - prv:+.1f} pp vs. prev. month"
            if (cur is not None and prv is not None)
            else None
        )
        col.metric(label=label, value=val_txt, delta=delta_txt, delta_color="inverse")

    st.divider()

    # Eurostat-style horizontal bar chart of headline + 4 main components
    bar_order = ["IGD_NNRG", "FOOD", "SERV", "NRG", "TOTAL"]
    bar_rows = []
    for code in bar_order:
        val, flag = get_point(
            rates_all_df, focus_geo, code, "RCH_A", effective_ref_month
        )
        if val is not None:
            bar_rows.append(
                {
                    "code": code,
                    "Component": FLASH_TABLE_COMPONENTS[code],
                    "Rate": val,
                    "Label": f"{val:.1f}%{' (e)' if flag == 'e' else ''}",
                    "Color": EUROSTAT_GOLD if code == "TOTAL" else EUROSTAT_BLUE,
                }
            )

    if bar_rows:
        bar_df = pd.DataFrame(bar_rows)
        fig_bar = go.Figure(
            go.Bar(
                x=bar_df["Rate"],
                y=bar_df["Component"],
                orientation="h",
                marker_color=bar_df["Color"],
                text=bar_df["Label"],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Annual rate: %{x:.1f}%<extra></extra>",
            )
        )
        max_x = max(bar_df["Rate"].max(), 0)
        min_x = min(bar_df["Rate"].min(), 0)
        pad = max(1.5, (max_x - min_x) * 0.18)
        fig_bar.update_layout(
            title=f"{focus_label} annual inflation and main components — {format_month_long(effective_ref_month)} (%)",
            xaxis_title="Annual rate of change (%)",
            yaxis_title="",
            xaxis=dict(range=[min_x - (pad if min_x < 0 else 0), max_x + pad], zeroline=True),
            height=340,
            margin=dict(l=10, r=40, t=50, b=30),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_bar, width="stretch")

    # Table 1: Components & weights
    st.subheader(f"Table 1 — {focus_label} annual inflation and its components (%)")
    comp_table_order = list(FLASH_TABLE_COMPONENTS.keys())
    if include_coicop_divisions:
        comp_table_order.extend(COICOP_DIVISIONS.keys())

    table1 = build_flash_components_table(
        rates_df=rates_all_df,
        weights_df=weights_df,
        geo=focus_geo,
        ref_month=effective_ref_month,
        component_order=comp_table_order,
        n_recent_months=6,
    )
    if not table1.empty:
        st.dataframe(table1, width="stretch", hide_index=True)
        col_n1, col_d1 = st.columns([3, 1])
        col_n1.markdown(
            '<p class="euro-note"><code>e</code> = estimated (flash estimate). '
            'Source datasets: <code>prc_hicp_minr</code> and <code>prc_hicp_iw</code>.</p>',
            unsafe_allow_html=True,
        )
        col_d1.download_button(
            "⬇️ Download Table 1 (CSV)",
            data=table1.to_csv(index=False).encode("utf-8"),
            file_name=f"hicp_components_{focus_geo}_{effective_ref_month}.csv",
            mime="text/csv",
            width="stretch",
        )
    else:
        st.info("No component table data available for this focus region and period.")

    st.divider()

    # Table 2: Country comparison
    st.subheader("Table 2 — Inflation rates (%) measured by the HICP across selected countries")
    t2_component = st.selectbox(
        "Table 2 component",
        options=list(query_components),
        index=0,
        format_func=lambda c: ALL_COMPONENTS.get(c, c),
        key="t2_comp",
    )
    table2 = build_country_comparison_table(
        rates_df=rates_all_df,
        geos=selected_geos,
        component=t2_component,
        ref_month=effective_ref_month,
        n_recent_months=6,
    )
    if not table2.empty:
        st.dataframe(table2, width="stretch", hide_index=True)
        col_n2, col_d2 = st.columns([3, 1])
        col_n2.markdown(
            '<p class="euro-note"><code>e</code> = estimated. '
            'From 1 January 2026, the Euro area comprises 21 countries (EA21, including Bulgaria). '
            'Source dataset: <code>prc_hicp_minr</code>.</p>',
            unsafe_allow_html=True,
        )
        col_d2.download_button(
            "⬇️ Download Table 2 (CSV)",
            data=table2.to_csv(index=False).encode("utf-8"),
            file_name=f"hicp_countries_{t2_component}_{effective_ref_month}.csv",
            mime="text/csv",
            width="stretch",
        )
    else:
        st.info("No country comparison data available for this selection.")


# ===========================================================================
# TAB 2: TIME SERIES & TRENDS
# ===========================================================================

with tab_trends:
    unit_label = UNITS[selected_unit]

    st.subheader(f"Country Trends — {unit_label}")
    trend_comp = st.selectbox(
        "Component for country comparison",
        options=list(query_components),
        index=0,
        format_func=lambda c: ALL_COMPONENTS.get(c, c),
        key="trend_comp",
    )

    country_ts = rates_df[
        (rates_df["geo"].isin(selected_geos))
        & (rates_df["coicop18"] == trend_comp)
        & (rates_df["unit"] == selected_unit)
    ].sort_values("date")

    if not country_ts.empty:
        fig_countries = px.line(
            country_ts,
            x="date",
            y="value",
            color="geo_name",
            markers=len(country_ts["time"].unique()) <= 24,
            labels={
                "date": "Month",
                "value": unit_label,
                "geo_name": "Country / Area",
            },
            title=f"{ALL_COMPONENTS.get(trend_comp, trend_comp)} — {unit_label} ({start_month} to {end_month})",
        )
        if show_ecb_target and selected_unit in ("RCH_A", "RCH_MV12MAVR"):
            fig_countries.add_hline(
                y=2.0,
                line_dash="dash",
                line_color="#555555",
                annotation_text="ECB Target (2.0%)",
                annotation_position="top right",
            )
        fig_countries.update_layout(
            hovermode="x unified",
            height=440,
            legend_title_text="Country / Area",
        )
        st.plotly_chart(fig_countries, width="stretch")
    else:
        st.info("No time-series data available for the selected countries and metric.")

    st.divider()

    st.subheader(f"Component Trends — {focus_label} ({unit_label})")
    default_trend_comps = [
        c for c in ["TOTAL", "TOT_X_NRG_FOOD", "NRG", "SERV", "FOOD", "IGD_NNRG"]
        if c in query_components
    ]
    chosen_comps = st.multiselect(
        "Select components to plot",
        options=list(query_components),
        default=default_trend_comps,
        format_func=lambda c: ALL_COMPONENTS.get(c, c),
    )

    comp_ts = rates_df[
        (rates_df["geo"] == focus_geo)
        & (rates_df["coicop18"].isin(chosen_comps))
        & (rates_df["unit"] == selected_unit)
    ].sort_values("date")

    if not comp_ts.empty:
        color_map = {
            ALL_COMPONENTS.get(k, k): v for k, v in COMPONENT_COLORS.items()
        }
        fig_comps = px.line(
            comp_ts,
            x="date",
            y="value",
            color="component_name",
            color_discrete_map=color_map,
            markers=len(comp_ts["time"].unique()) <= 24,
            labels={
                "date": "Month",
                "value": unit_label,
                "component_name": "Component",
            },
            title=f"{focus_label}: Components over time ({start_month} to {end_month})",
        )
        if show_ecb_target and selected_unit in ("RCH_A", "RCH_MV12MAVR"):
            fig_comps.add_hline(
                y=2.0,
                line_dash="dash",
                line_color="#555555",
                annotation_text="2.0% target",
                annotation_position="top right",
            )
        fig_comps.update_layout(hovermode="x unified", height=440)
        st.plotly_chart(fig_comps, width="stretch")
    else:
        st.info("Select at least one component with available data.")

    st.divider()

    # Approximate percentage-point contributions to annual inflation (using prc_hicp_iw weights)
    st.subheader(f"Weighted Contributions to Annual Inflation — {focus_label} (percentage points)")
    contrib_rates = rates_df[
        (rates_df["geo"] == focus_geo)
        & (rates_df["unit"] == "RCH_A")
        & (rates_df["coicop18"].isin(MAIN_FOUR_COMPONENTS))
    ].copy()
    total_line = rates_df[
        (rates_df["geo"] == focus_geo)
        & (rates_df["unit"] == "RCH_A")
        & (rates_df["coicop18"] == "TOTAL")
    ].sort_values("date")

    if not contrib_rates.empty and not weights_df.empty:
        contrib_rates["year"] = contrib_rates["time"].str[:4]
        w_clean = weights_df[weights_df["geo"] == focus_geo][
            ["coicop18", "time", "value"]
        ].rename(columns={"time": "year", "value": "weight"})
        w_clean["year"] = w_clean["year"].astype(str)

        merged = contrib_rates.merge(w_clean, on=["coicop18", "year"], how="left")
        merged["contribution_pp"] = (merged["weight"] / 1000.0) * merged["value"]
        merged = merged.dropna(subset=["contribution_pp"]).sort_values("date")

        if not merged.empty:
            fig_contrib = go.Figure()
            for comp_code in ["SERV", "FOOD", "IGD_NNRG", "NRG"]:
                c_df = merged[merged["coicop18"] == comp_code]
                if not c_df.empty:
                    fig_contrib.add_trace(
                        go.Bar(
                            x=c_df["date"],
                            y=c_df["contribution_pp"],
                            name=FLASH_TABLE_COMPONENTS[comp_code],
                            marker_color=COMPONENT_COLORS.get(comp_code, EUROSTAT_BLUE),
                            hovertemplate=(
                                f"<b>{FLASH_TABLE_COMPONENTS[comp_code]}</b><br>"
                                "Contribution: %{y:.2f} pp<extra></extra>"
                            ),
                        )
                    )
            if not total_line.empty:
                fig_contrib.add_trace(
                    go.Scatter(
                        x=total_line["date"],
                        y=total_line["value"],
                        name="All-items HICP (%)",
                        mode="lines+markers",
                        line=dict(color="#1B2330", width=2.5),
                        marker=dict(size=5),
                        hovertemplate="<b>All-items HICP</b><br>Annual rate: %{y:.1f}%<extra></extra>",
                    )
                )
            fig_contrib.update_layout(
                barmode="relative",
                hovermode="x unified",
                yaxis_title="Percentage points (pp) / Annual rate (%)",
                xaxis_title="Month",
                height=440,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_contrib, width="stretch")
            st.caption(
                "Note: Contributions are approximated as `(annual_weight / 1000) × annual_rate` "
                "from `prc_hicp_iw` and `prc_hicp_minr`; small rounding/chain-linking differences "
                "versus the headline All-items line are normal."
            )
        else:
            st.info("Item weights are not available for the selected years to compute contributions.")
    else:
        st.info("Item weights or main-component rates are unavailable for this focus region.")


# ===========================================================================
# TAB 3: COUNTRY RANKING & HEATMAP
# ===========================================================================

with tab_ranking:
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        rank_comp = st.selectbox(
            "Component to rank",
            options=list(query_components),
            index=0,
            format_func=lambda c: ALL_COMPONENTS.get(c, c),
            key="rank_comp",
        )
    with r_col2:
        avail_rank_months = sorted(
            rates_df[
                (rates_df["coicop18"] == rank_comp)
                & (rates_df["unit"] == selected_unit)
            ]["time"].unique().tolist()
        )
        rank_month = (
            st.selectbox(
                "Month to rank",
                options=avail_rank_months,
                index=len(avail_rank_months) - 1,
                key="rank_month",
            )
            if avail_rank_months
            else effective_ref_month
        )

    rank_df = rates_df[
        (rates_df["geo"].isin(selected_geos))
        & (rates_df["coicop18"] == rank_comp)
        & (rates_df["unit"] == selected_unit)
        & (rates_df["time"] == rank_month)
    ].sort_values("value", ascending=True)

    if not rank_df.empty:
        rank_df["bar_color"] = rank_df["geo"].map(
            lambda g: EUROSTAT_GOLD
            if g in (focus_geo, "EA", "EU27_2020")
            else EUROSTAT_BLUE
        )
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
        if show_ecb_target and selected_unit in ("RCH_A", "RCH_MV12MAVR"):
            fig_rank.add_vline(
                x=2.0,
                line_dash="dash",
                line_color="#555555",
                annotation_text="2.0% target",
            )
        chart_height = max(360, len(rank_df) * 28 + 90)
        fig_rank.update_layout(
            title=f"{ALL_COMPONENTS.get(rank_comp, rank_comp)} — {UNITS[selected_unit]} ({format_month_long(rank_month)})",
            xaxis_title=UNITS[selected_unit],
            yaxis_title="",
            height=chart_height,
            margin=dict(l=10, r=40, t=50, b=30),
        )
        st.plotly_chart(fig_rank, width="stretch")
    else:
        st.info("No ranking data available for this selection.")

    st.divider()

    # Annual vs. Monthly momentum scatter plot
    st.subheader(f"Inflation Momentum: Annual vs. Monthly Rate ({format_month_long(rank_month)})")
    scat_sub = rates_df[
        (rates_df["geo"].isin(selected_geos))
        & (rates_df["coicop18"] == rank_comp)
        & (rates_df["time"] == rank_month)
        & (rates_df["unit"].isin(["RCH_A", "RCH_M"]))
    ]
    if not scat_sub.empty:
        piv = scat_sub.pivot_table(
            index=["geo", "geo_name"], columns="unit", values="value", aggfunc="first"
        ).reset_index()
        if {"RCH_A", "RCH_M"}.issubset(piv.columns):
            piv = piv.dropna(subset=["RCH_A", "RCH_M"])
            piv["Group"] = piv["geo"].map(
                lambda g: "Aggregate" if g in ("EA", "EA21", "EA20", "EU27_2020") else "Country"
            )
            fig_scat = px.scatter(
                piv,
                x="RCH_A",
                y="RCH_M",
                text="geo",
                color="Group",
                color_discrete_map={"Aggregate": EUROSTAT_GOLD, "Country": EUROSTAT_BLUE},
                hover_name="geo_name",
                labels={
                    "RCH_A": "Annual inflation rate (%, YoY)",
                    "RCH_M": "Monthly inflation rate (%, MoM)",
                },
                title=f"{ALL_COMPONENTS.get(rank_comp, rank_comp)} — Annual vs. Monthly rate ({format_month_long(rank_month)})",
            )
            fig_scat.update_traces(textposition="top center", marker=dict(size=11))
            fig_scat.add_hline(y=0, line_dash="dot", line_color="#888888")
            fig_scat.add_vline(x=2.0, line_dash="dash", line_color="#555555", annotation_text="2.0% YoY")
            fig_scat.update_layout(height=420)
            st.plotly_chart(fig_scat, width="stretch")

    st.divider()

    # Heatmap (Countries × Months)
    st.subheader(f"Heatmap Across Time — {ALL_COMPONENTS.get(rank_comp, rank_comp)} ({UNITS[selected_unit]})")
    heat_sub = rates_df[
        (rates_df["geo"].isin(selected_geos))
        & (rates_df["coicop18"] == rank_comp)
        & (rates_df["unit"] == selected_unit)
    ]
    if not heat_sub.empty:
        heat_piv = heat_sub.pivot_table(
            index="geo_name", columns="time", values="value", aggfunc="first"
        )
        # Keep countries ordered by latest available value descending
        last_col = heat_piv.columns[-1]
        heat_piv = heat_piv.sort_values(by=last_col, ascending=False)
        fig_heat = px.imshow(
            heat_piv,
            aspect="auto",
            color_continuous_scale="RdYlBu_r",
            labels=dict(x="Month", y="Country / Area", color=UNITS[selected_unit]),
            text_auto=".1f" if heat_piv.shape[1] <= 15 else False,
        )
        fig_heat.update_layout(
            height=max(360, len(heat_piv) * 24 + 100),
            margin=dict(l=10, r=20, t=30, b=30),
        )
        st.plotly_chart(fig_heat, width="stretch")


# ===========================================================================
# TAB 4: RAW DATA & API EXPLORER
# ===========================================================================

with tab_data:
    st.subheader("Processed Eurostat Data")
    display_cols = [
        c
        for c in [
            "time",
            "geo",
            "geo_name",
            "coicop18",
            "component_name",
            "unit",
            "value",
            "flag",
        ]
        if c in rates_df.columns
    ]
    st.dataframe(
        rates_df[display_cols].sort_values(["time", "geo", "coicop18"], ascending=[False, True, True]),
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download full filtered dataset (CSV)",
        data=rates_df[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"eurostat_hicp_{start_month}_to_{end_month}.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Eurostat API Metadata & Reproducibility")
    st.markdown(
        f"""
        * **Rates dataset:** `{rates_res.dataset}` — {rates_res.label or 'HICP monthly data'}
        * **Rates last updated:** `{rates_res.updated or 'N/A'}`
        * **Weights dataset:** `{weights_res.dataset}` — {weights_res.label or 'HICP item weights'}
        * **Rows loaded in current view:** `{len(rates_df):,}`
        """
    )
    with st.expander("Inspect exact Eurostat API request URLs"):
        st.caption("HICP Rates (`prc_hicp_minr`):")
        st.code(rates_res.request_url, language="text")
        st.caption("HICP Weights (`prc_hicp_iw`):")
        st.code(weights_res.request_url, language="text")
