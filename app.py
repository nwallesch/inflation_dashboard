"""Eurostat Macroeconomic Dashboard (Streamlit + Plotly).

Pulls live European macroeconomic data directly from Eurostat's Dissemination
Statistics API v1.0 across four sections:
- Inflation (HICP: ``prc_hicp_minr``, ``prc_hicp_iw``)
- GDP & Economic Growth (``namq_10_gdp``)
- Wages & Labour Costs (``lc_lci_r2_q`` + real wage calculation via HICP)
- Macro Overview & Cross-Indicators (combining Inflation, GDP, Wages & Unemployment ``une_rt_m``)
"""

from __future__ import annotations

import streamlit as st

from eurostat_client import GEO_LABELS, GEO_PRESETS
from views.chatbot import render_chatbot_section, render_quick_ask_panel
from views.gdp import render_gdp_section
from views.inflation import render_inflation_section
from views.macro import render_macro_section
from views.markets import render_markets_section
from views.markups import render_markups_section
from views.productivity import render_productivity_section
from views.shared import cached_available_months
from views.wages import render_wages_section

# ---------------------------------------------------------------------------
# Page config & Eurostat-inspired styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Eurostat Macroeconomic Dashboard",
    page_icon="🇪🇺",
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


SECTIONS: list[str] = [
    "📊 Inflation (HICP)",
    "🏛️ GDP & Growth",
    "💼 Wages & Labour Costs",
    "⚙️ Productivity & Income Shares",
    "🏷️ Markups & Sellers' Inflation",
    "📈 Financial Markets & Commodities",
    "🧭 Macro Overview",
    "🤖 AI Macro Assistant",
]


def apply_preset_callback() -> None:
    preset_name = st.session_state["geo_preset"]
    if preset_name in GEO_PRESETS:
        st.session_state["selected_geos"] = list(GEO_PRESETS[preset_name])


# ---------------------------------------------------------------------------
# Sidebar: Section Navigation & Shared Filters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🇪🇺 Eurostat Macro")
    st.caption("Live data via Eurostat Dissemination API v1.0")

    active_section = st.radio(
        "Dashboard Section",
        options=SECTIONS,
        index=0,
        key="active_section",
    )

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

    default_start = available_months[max(0, len(available_months) - 24)]

    st.divider()
    st.subheader("1. Time Period")
    col_s, col_e = st.columns(2)
    with col_s:
        start_month = st.selectbox(
            "From",
            options=available_months,
            index=available_months.index(default_start),
            key="start_month",
        )
    with col_e:
        valid_end_months = [m for m in available_months if m >= start_month]
        end_month = st.selectbox(
            "To (Reference)",
            options=valid_end_months,
            index=len(valid_end_months) - 1,
            key="end_month",
        )

    st.subheader("2. Geography")
    geo_options = list(GEO_LABELS.keys())
    focus_geo = st.selectbox(
        "Focus region / country",
        options=geo_options,
        index=geo_options.index("EA"),
        format_func=lambda code: GEO_LABELS.get(code, code),
        help="Used for headline KPIs, release tables, and single-country breakdown charts.",
        key="focus_geo",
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


# ---------------------------------------------------------------------------
# Render Selected Section
# ---------------------------------------------------------------------------

if active_section == SECTIONS[0]:
    render_inflation_section(
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )
elif active_section == SECTIONS[1]:
    render_gdp_section(
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )
elif active_section == SECTIONS[2]:
    render_wages_section(
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )
elif active_section == SECTIONS[3]:
    render_productivity_section(
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )
elif active_section == SECTIONS[4]:
    render_markups_section(focus_geo=focus_geo)
elif active_section == SECTIONS[5]:
    render_markets_section()
elif active_section == SECTIONS[6]:
    render_macro_section(
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )
else:
    render_chatbot_section(
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )

if active_section != SECTIONS[7]:
    render_quick_ask_panel(
        active_section=active_section,
        focus_geo=focus_geo,
        selected_geos=selected_geos,
        start_month=start_month,
        end_month=end_month,
    )
