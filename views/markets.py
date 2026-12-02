"""Financial Markets, Spreads & Commodities dashboard section (Streamlit + Plotly)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from markets_analysis import (
    AlignmentMode,
    compute_cross_atlantic_spread,
    compute_money_market_spread,
    compute_period_change,
    compute_sovereign_spreads,
    compute_yield_curve_slope,
    filter_date_window,
    rebase_to_index,
)
from markets_data import (
    BBK_SWAP_TENOR_MAP,
    EA_SOVEREIGN_GEOS,
    ECB_YC_TENORS,
    FRED_COMMODITY_META,
    FRED_UST_TENOR_MAP,
    SOVEREIGN_LABELS,
    TENOR_TO_YEARS,
    YF_COMMODITY_TICKERS,
    ProviderResult,
    fetch_bundesbank_bund_10y,
    fetch_bundesbank_euribor,
    fetch_bundesbank_swap_curve,
    fetch_ecb_estr_and_policy,
    fetch_ecb_yield_curves,
    fetch_eurostat_sovereign_yields,
    fetch_fred_commodities,
    fetch_fred_money_market,
    fetch_fred_yields,
    fetch_yfinance_commodities,
)
from views.shared import (
    show_chart,
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_ORANGE,
    EUROSTAT_PURPLE,
    EUROSTAT_RED,
    EUROSTAT_SLATE,
    EUROSTAT_TEAL,
)

# ---------------------------------------------------------------------------
# 6-hour cached provider wrappers (fault-isolated)
# ---------------------------------------------------------------------------

_TTL_6H = 6 * 3600


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_eurostat_sovereigns() -> ProviderResult:
    return fetch_eurostat_sovereign_yields(geos=EA_SOVEREIGN_GEOS, since_month="2005-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_bbk_bund_10y() -> ProviderResult:
    return fetch_bundesbank_bund_10y(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_fred_yields() -> ProviderResult:
    return fetch_fred_yields(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_ecb_yc() -> ProviderResult:
    return fetch_ecb_yield_curves(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_bbk_swaps() -> ProviderResult:
    return fetch_bundesbank_swap_curve(start_period="2005-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_bbk_euribor() -> ProviderResult:
    return fetch_bundesbank_euribor(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_ecb_policy() -> ProviderResult:
    return fetch_ecb_estr_and_policy(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_fred_mm() -> ProviderResult:
    return fetch_fred_money_market(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_fred_commodities() -> ProviderResult:
    return fetch_fred_commodities(start_date="2005-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_yf_commodities() -> ProviderResult:
    return fetch_yfinance_commodities(period="10y")


# ---------------------------------------------------------------------------
# Color maps & formatting helpers
# ---------------------------------------------------------------------------

SOVEREIGN_COLORS: dict[str, str] = {
    "DE": "#1B2330",
    "IT": EUROSTAT_RED,
    "FR": EUROSTAT_BLUE,
    "ES": EUROSTAT_ORANGE,
    "EL": EUROSTAT_PURPLE,
    "PT": EUROSTAT_TEAL,
    "AT": "#5A7D9A",
    "BE": EUROSTAT_GOLD,
    "NL": EUROSTAT_GREEN,
    "EA": EUROSTAT_SLATE,
    "US": "#008080",
}


def _apply_plotly_theme(fig: go.Figure, title: str, yaxis_title: str, height: int = 430) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#1B2330")),
        yaxis_title=yaxis_title,
        xaxis_title=None,
        hovermode="x unified",
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=25, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def _fmt_delta(val: float | None, unit: str, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "n/a"
    return f"{val:+.{decimals}f} {unit}"


def _snapshot_at_or_before(df: pd.DataFrame, target: pd.Timestamp) -> tuple[pd.Series | None, pd.Timestamp | None]:
    """Return the latest row on or before ``target`` (no look-ahead)."""
    if df.empty:
        return None, None
    sub = df.sort_index().loc[df.index <= target].dropna(how="all")
    if sub.empty:
        return None, None
    return sub.iloc[-1], pd.Timestamp(sub.index[-1])


def _extract_curve_points(
    row: pd.Series | None,
    col_to_tenor: dict[str, str],
) -> tuple[list[float], list[float], list[str]]:
    """Convert a row of tenor yields into sorted (years, yields, labels) lists."""
    if row is None:
        return [], [], []
    pts: list[tuple[float, float, str]] = []
    for col, tenor in col_to_tenor.items():
        if col in row.index and pd.notna(row[col]):
            pts.append((TENOR_TO_YEARS[tenor], float(row[col]), tenor))
    pts.sort(key=lambda x: x[0])
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


# ---------------------------------------------------------------------------
# Main Section Renderer
# ---------------------------------------------------------------------------


def render_markets_section() -> None:
    """Render the Financial Markets, Spreads & Commodities section."""
    st.markdown(
        """
        <div class="euro-banner">
            <div class="euro-kicker">Financial Markets · Fixed Income · Money Markets · Commodities</div>
            <div class="euro-headline">Financial Markets, Spreads &amp; Commodities</div>
            <div class="euro-sub">
                Live sovereign yields &amp; spreads, Euro Area &amp; US yield curves, zero-coupon EUR swaps,
                central bank policy corridors, and energy &amp; macro commodity benchmarks.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fetch all providers independently (each is fault-isolated & 6h cached)
    with st.spinner("Loading live market data from Eurostat, ECB, Bundesbank, FRED & Yahoo Finance..."):
        res_eu_sov = _cached_eurostat_sovereigns()
        res_bbk_de = _cached_bbk_bund_10y()
        res_fred_yld = _cached_fred_yields()
        res_ecb_yc = _cached_ecb_yc()
        res_bbk_swp = _cached_bbk_swaps()
        res_bbk_eur = _cached_bbk_euribor()
        res_ecb_pol = _cached_ecb_policy()
        res_fred_mm = _cached_fred_mm()
        res_fred_cmd = _cached_fred_commodities()
        res_yf_cmd = _cached_yf_commodities()

    all_results: list[ProviderResult] = [
        res_eu_sov,
        res_bbk_de,
        res_fred_yld,
        res_ecb_yc,
        res_bbk_swp,
        res_bbk_eur,
        res_ecb_pol,
        res_fred_mm,
        res_fred_cmd,
        res_yf_cmd,
    ]

    failed = [r for r in all_results if r.status != "OK"]
    if failed:
        failed_names = ", ".join(f"{r.provider} ({r.dataset})" for r in failed)
        st.warning(
            f"Some external market feeds could not be reached and were skipped gracefully: {failed_names}. "
            "See the **Data Sources & Freshness Audit** drawer below for details."
        )

    # -----------------------------------------------------------------------
    # Top Controls: Date Range Preset, Custom Dates, Holiday Alignment
    # -----------------------------------------------------------------------
    today = date.today()
    c_preset, c_start, c_end, c_align = st.columns([2.1, 1.1, 1.1, 1.7])

    with c_preset:
        preset = st.radio(
            "Date Range Preset",
            options=["1Y", "3Y", "5Y", "10Y", "Max"],
            index=2,  # default 5Y
            horizontal=True,
            key="mkt_date_preset",
        )

    preset_days = {"1Y": 365, "3Y": 365 * 3, "5Y": 365 * 5, "10Y": 365 * 10, "Max": None}
    default_start = (
        date(2005, 1, 1)
        if preset_days[preset] is None
        else max(date(2005, 1, 1), today - timedelta(days=preset_days[preset]))
    )

    with c_start:
        start_dt = st.date_input(
            "Start Date",
            value=default_start,
            min_value=date(2005, 1, 1),
            max_value=today,
            key=f"mkt_start_{preset}",
        )
    with c_end:
        end_dt = st.date_input(
            "End Date",
            value=today,
            min_value=start_dt,
            max_value=today,
            key="mkt_end_dt",
        )
    with c_align:
        align_label = st.selectbox(
            "Cross-Market Holiday Alignment",
            options=["Business-day ffill (limit=2)", "Strict inner join"],
            index=0,
            help=(
                "US and European holidays differ slightly. 'ffill (limit=2)' carries forward "
                "the prior day's close across up to 2 holiday days without look-ahead bias."
            ),
            key="mkt_align_mode",
        )
    align_mode: AlignmentMode = "ffill" if align_label.startswith("Business-day") else "inner"

    start_ts = pd.Timestamp(start_dt)
    end_ts = pd.Timestamp(end_dt)

    # -----------------------------------------------------------------------
    # Pre-compute Core Spreads for KPI Strip & Sub-Tabs
    # -----------------------------------------------------------------------
    ea_spreads_full = (
        compute_sovereign_spreads(res_eu_sov.data, benchmark_col="DE")
        if res_eu_sov.status == "OK" and not res_eu_sov.data.empty
        else pd.DataFrame()
    )

    # Daily US–Bund 10Y spread (preferred: FRED DGS10 - BBK BBSSY DE 10Y; fallback: Eurostat DE)
    us_de_spread_full = pd.Series(dtype=float, name="US_DE_10Y_bps")
    us_de_is_daily = False
    if res_fred_yld.status == "OK" and "DGS10" in res_fred_yld.data.columns:
        if res_bbk_de.status == "OK" and "DE" in res_bbk_de.data.columns:
            us_de_spread_full = compute_cross_atlantic_spread(
                res_fred_yld.data["DGS10"],
                res_bbk_de.data["DE"],
                mode=align_mode,
                ffill_limit=2,
            )
            us_de_is_daily = True
        elif res_eu_sov.status == "OK" and "DE" in res_eu_sov.data.columns:
            us_monthly = res_fred_yld.data["DGS10"].resample("ME").mean()
            us_de_spread_full = compute_cross_atlantic_spread(
                us_monthly, res_eu_sov.data["DE"], mode="inner"
            )

    eur3m_estr_full = pd.Series(dtype=float, name="Euribor3M_ESTR_bps")
    if (
        res_bbk_eur.status == "OK"
        and "Euribor_3M" in res_bbk_eur.data.columns
        and res_ecb_pol.status == "OK"
        and "ESTR" in res_ecb_pol.data.columns
    ):
        eur3m_estr_full = compute_money_market_spread(
            res_bbk_eur.data["Euribor_3M"],
            res_ecb_pol.data["ESTR"],
            mode=align_mode,
            ffill_limit=2,
            name="Euribor3M_ESTR_bps",
        )

    # -----------------------------------------------------------------------
    # Top KPI Strip (6 Compact Cards — neutral styling, caption sub-labels)
    # -----------------------------------------------------------------------
    k1, k2, k3, k4, k5, k6 = st.columns(6)

    with k1:
        if "IT" in ea_spreads_full.columns and ea_spreads_full["IT"].notna().any():
            s_btp = ea_spreads_full["IT"].dropna()
            val = float(s_btp.iloc[-1])
            d1m = compute_period_change(s_btp, 35)
            d1y = compute_period_change(s_btp, 365)
            st.metric("BTP–Bund 10Y", f"{val:.0f} bps")
            st.caption(f"1M: {_fmt_delta(d1m, 'bps', 0)} · 1Y: {_fmt_delta(d1y, 'bps', 0)}")
        else:
            st.metric("BTP–Bund 10Y", "—")
            st.caption("Eurostat feed unavailable")

    with k2:
        if "FR" in ea_spreads_full.columns and ea_spreads_full["FR"].notna().any():
            s_oat = ea_spreads_full["FR"].dropna()
            val = float(s_oat.iloc[-1])
            d1m = compute_period_change(s_oat, 35)
            d1y = compute_period_change(s_oat, 365)
            st.metric("OAT–Bund 10Y", f"{val:.0f} bps")
            st.caption(f"1M: {_fmt_delta(d1m, 'bps', 0)} · 1Y: {_fmt_delta(d1y, 'bps', 0)}")
        else:
            st.metric("OAT–Bund 10Y", "—")
            st.caption("Eurostat feed unavailable")

    with k3:
        if not us_de_spread_full.empty:
            val = float(us_de_spread_full.iloc[-1])
            d1m = compute_period_change(us_de_spread_full, 30)
            d1y = compute_period_change(us_de_spread_full, 365)
            st.metric("US–Bund 10Y", f"{val:+.0f} bps")
            st.caption(f"1M: {_fmt_delta(d1m, 'bps', 0)} · 1Y: {_fmt_delta(d1y, 'bps', 0)}")
        else:
            st.metric("US–Bund 10Y", "—")
            st.caption("US/DE feed unavailable")

    with k4:
        if res_bbk_eur.status == "OK" and "Euribor_3M" in res_bbk_eur.data.columns:
            s_e3m = res_bbk_eur.data["Euribor_3M"].dropna()
            val = float(s_e3m.iloc[-1])
            sp_str = (
                f"{float(eur3m_estr_full.iloc[-1]):+.0f} bps vs €STR"
                if not eur3m_estr_full.empty
                else "€STR n/a"
            )
            d1y = compute_period_change(s_e3m, 365)
            st.metric("3M Euribor", f"{val:.2f}%")
            st.caption(f"{sp_str} · 1Y: {_fmt_delta(d1y, 'pp', 2)}")
        else:
            st.metric("3M Euribor", "—")
            st.caption("Bundesbank BBIG1 unavailable")

    with k5:
        brent_s = None
        if res_yf_cmd.status == "OK" and "BZ=F" in res_yf_cmd.data.columns:
            brent_s = res_yf_cmd.data["BZ=F"].dropna()
        elif res_fred_cmd.status == "OK" and "DCOILBRENTEU" in res_fred_cmd.data.columns:
            brent_s = res_fred_cmd.data["DCOILBRENTEU"].dropna()
        if brent_s is not None and not brent_s.empty:
            val = float(brent_s.iloc[-1])
            d1m = compute_period_change(brent_s, 30)
            d1y = compute_period_change(brent_s, 365)
            st.metric("Brent Crude", f"${val:.2f}")
            st.caption(f"USD/bbl · 1M: {_fmt_delta(d1m, '', 1)} · 1Y: {_fmt_delta(d1y, '', 1)}")
        else:
            st.metric("Brent Crude", "—")
            st.caption("Brent feed unavailable")

    with k6:
        if res_yf_cmd.status == "OK" and "TTF=F" in res_yf_cmd.data.columns:
            s_ttf = res_yf_cmd.data["TTF=F"].dropna()
            val = float(s_ttf.iloc[-1])
            d1m = compute_period_change(s_ttf, 30)
            d1y = compute_period_change(s_ttf, 365)
            st.metric("Dutch TTF Gas", f"€{val:.2f}")
            st.caption(f"EUR/MWh · 1M: {_fmt_delta(d1m, '', 1)} · 1Y: {_fmt_delta(d1y, '', 1)}")
        else:
            st.metric("Dutch TTF Gas", "—")
            st.caption("yfinance TTF=F unavailable")

    st.divider()

    # -----------------------------------------------------------------------
    # Four Organized Sub-Tabs
    # -----------------------------------------------------------------------
    tab_sov, tab_yc, tab_mm, tab_cmd = st.tabs(
        [
            "Sovereign Yields & Spreads (EA & US)",
            "Yield Curves & EUR Swap Curve",
            "Money Markets & Policy Rates",
            "Commodities (Energy & Macro)",
        ]
    )

    # =======================================================================
    # SUB-TAB 1: Sovereign Yields & Spreads (EA & US)
    # =======================================================================
    with tab_sov:
        avail_spread_codes = [c for c in ["IT", "FR", "ES", "EL", "PT", "AT", "BE", "NL", "EA"] if c in ea_spreads_full.columns]
        if not us_de_spread_full.empty:
            avail_spread_codes.append("US")
        default_spread_codes = [c for c in ["IT", "FR", "ES", "EL", "US"] if c in avail_spread_codes]

        selected_spread_codes = st.multiselect(
            "Issuers to compare vs. German 10Y Bund (bps)",
            options=avail_spread_codes,
            default=default_spread_codes,
            format_func=lambda c: SOVEREIGN_LABELS.get(c, c),
            key="mkt_spread_issuers",
        )

        # Chart 1A: 10Y Sovereign Spreads vs German Bund (bps)
        fig_1a = go.Figure()
        for code in selected_spread_codes:
            if code == "US" and not us_de_spread_full.empty:
                s = filter_date_window(us_de_spread_full, start_ts, end_ts)
                if not s.empty:
                    fig_1a.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name="US–Bund (Daily)" if us_de_is_daily else "US–Bund (Monthly)",
                            line=dict(color=SOVEREIGN_COLORS["US"], width=2.2),
                        )
                    )
            elif code in ea_spreads_full.columns:
                s = filter_date_window(ea_spreads_full[code].dropna(), start_ts, end_ts)
                if not s.empty:
                    fig_1a.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name=f"{SOVEREIGN_LABELS.get(code, code)} – Bund",
                            line=dict(color=SOVEREIGN_COLORS.get(code, EUROSTAT_SLATE), width=2.0),
                        )
                    )

        fig_1a.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
        _apply_plotly_theme(fig_1a, "10-Year Sovereign Yield Spreads vs. German Bund", "Spread (bps)")
        if fig_1a.data:
            show_chart(
                fig_1a,
                info=(
                    "**How to Read Sovereign Spreads**\n\n"
                    "- **Intra-Eurozone spreads (e.g. BTP–Bund, OAT–Bund):** Because all issuers borrow in EUR, spreads reflect perceived sovereign credit risk, fiscal trajectory, political risk, and ECB fragmentation-tool backstops.\n"
                    "- **US–Bund spread:** Reflects Fed vs. ECB rate differentials, inflation expectations, and term-premium divergence (not default risk).\n"
                    "- **Rule of thumb:** `100 bps = 1.00 percentage point`."
                ),
            )
            st.caption(
                "Euro Area spreads use Eurostat 10Y EMU convergence yields (`irt_lt_mcby_m`, monthly). "
                "US–Bund spread uses daily FRED `DGS10` minus Bundesbank `BBSSY` 10Y German Bund."
            )
        else:
            st.info("Select at least one issuer with available data to display sovereign spreads.")

        # Chart 1B: 10Y Nominal Yield Levels
        fig_1b = go.Figure()
        level_codes = list(dict.fromkeys(["DE", "FR", "IT", "US"] + selected_spread_codes))
        for code in level_codes:
            if code == "US" and res_fred_yld.status == "OK" and "DGS10" in res_fred_yld.data.columns:
                s = filter_date_window(res_fred_yld.data["DGS10"].dropna(), start_ts, end_ts)
                if not s.empty:
                    fig_1b.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name="US 10Y Treasury (Daily)",
                            line=dict(color=SOVEREIGN_COLORS["US"], width=2.2),
                        )
                    )
            elif code == "DE" and res_bbk_de.status == "OK" and "DE" in res_bbk_de.data.columns:
                s = filter_date_window(res_bbk_de.data["DE"].dropna(), start_ts, end_ts)
                if not s.empty:
                    fig_1b.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name="Germany 10Y Bund (Daily)",
                            line=dict(color=SOVEREIGN_COLORS["DE"], width=2.4),
                        )
                    )
            elif res_eu_sov.status == "OK" and code in res_eu_sov.data.columns:
                s = filter_date_window(res_eu_sov.data[code].dropna(), start_ts, end_ts)
                if not s.empty:
                    fig_1b.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name=SOVEREIGN_LABELS.get(code, code),
                            line=dict(color=SOVEREIGN_COLORS.get(code, EUROSTAT_SLATE), width=1.8),
                        )
                    )

        fig_1b.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
        _apply_plotly_theme(fig_1b, "10-Year Nominal Sovereign Bond Yield Levels", "Yield (% p.a.)")
        if fig_1b.data:
            show_chart(
                fig_1b,
                info=(
                    "**Why Nominal Yield Levels Matter Alongside Spreads**\n\n"
                    "- A stable spread can still mean sharply tighter financial conditions if the German Bund benchmark itself jumps from `0%` to `3%`.\n"
                    "- Compare 10Y nominal yields against long-run inflation expectations (~2%) to gauge real long-term borrowing costs."
                ),
            )

    # =======================================================================
    # SUB-TAB 2: Yield Curves & EUR Swap Curve
    # =======================================================================
    with tab_yc:
        comp_col1, comp_col2 = st.columns([1.8, 1.2])
        with comp_col1:
            comp_choice = st.selectbox(
                "Historical Comparison Curve Overlay (dashed lines)",
                options=["None", "1 Year Ago", "Pre-Hike: Dec 2021", "3 Years Ago", "Custom Date"],
                index=1,
                key="mkt_yc_comp",
            )
        comp_ts: pd.Timestamp | None = None
        if comp_choice == "1 Year Ago":
            comp_ts = pd.Timestamp(end_dt - timedelta(days=365))
        elif comp_choice == "Pre-Hike: Dec 2021":
            comp_ts = pd.Timestamp("2021-12-31")
        elif comp_choice == "3 Years Ago":
            comp_ts = pd.Timestamp(end_dt - timedelta(days=365 * 3))
        elif comp_choice == "Custom Date":
            with comp_col2:
                custom_comp = st.date_input(
                    "Comparison Date",
                    value=date(2023, 10, 31),
                    min_value=date(2005, 1, 1),
                    max_value=today,
                    key="mkt_yc_custom_dt",
                )
                comp_ts = pd.Timestamp(custom_comp)

        # Chart 2A: Term Structure Snapshot
        fig_2a = go.Figure()
        aaa_map = {f"AAA_{t}": t for t in ECB_YC_TENORS}
        all_map = {f"ALL_{t}": t for t in ECB_YC_TENORS}
        swap_map = {t: t for t in BBK_SWAP_TENOR_MAP.values()}

        curve_specs = [
            ("ECB EA AAA Spot", res_ecb_yc, aaa_map, EUROSTAT_BLUE, "Daily"),
            ("ECB EA All-Issuer Spot", res_ecb_yc, all_map, EUROSTAT_ORANGE, "Daily"),
            ("US Treasury Curve", res_fred_yld, FRED_UST_TENOR_MAP, EUROSTAT_TEAL, "Daily"),
            ("EUR Zero-Coupon Swap (BBSDI)", res_bbk_swp, swap_map, EUROSTAT_PURPLE, "Monthly EOM"),
        ]

        for label, res_obj, col_map, color, freq_tag in curve_specs:
            if res_obj.status != "OK" or res_obj.data.empty:
                continue
            row_now, dt_now = _snapshot_at_or_before(res_obj.data, end_ts)
            xs, ys, lbls = _extract_curve_points(row_now, col_map)
            if xs:
                dt_str = dt_now.strftime("%Y-%m-%d") if dt_now is not None else ""
                fig_2a.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=f"{label} ({freq_tag}, {dt_str})",
                        line=dict(color=color, width=2.4),
                        marker=dict(size=6),
                        text=lbls,
                        hovertemplate="%{text}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                    )
                )

            if comp_ts is not None:
                row_cmp, dt_cmp = _snapshot_at_or_before(res_obj.data, comp_ts)
                xs_c, ys_c, lbls_c = _extract_curve_points(row_cmp, col_map)
                if xs_c:
                    dt_c_str = dt_cmp.strftime("%Y-%m-%d") if dt_cmp is not None else ""
                    fig_2a.add_trace(
                        go.Scatter(
                            x=xs_c,
                            y=ys_c,
                            mode="lines",
                            name=f"{label} ({dt_c_str})",
                            line=dict(color=color, width=1.6, dash="dash"),
                            opacity=0.65,
                            text=lbls_c,
                            hovertemplate="%{text}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                        )
                    )

        fig_2a.update_xaxes(
            title_text="Maturity",
            tickvals=[0.25, 1, 2, 3, 5, 7, 10, 15, 20, 30],
            ticktext=["3M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"],
        )
        _apply_plotly_theme(fig_2a, "Term Structure Snapshot (3M to 30Y)", "Yield / Swap Rate (% p.a.)", height=460)
        if fig_2a.data:
            show_chart(
                fig_2a,
                info=(
                    "**Reading Curve Shapes & Swap Spreads**\n\n"
                    "- **Front end (`3M–2Y`):** Anchored by current central bank policy rates and near-term hike/cut expectations.\n"
                    "- **Long end (`10Y–30Y`):** Reflects long-run growth, inflation expectations, and fiscal/duration term premia.\n"
                    "- **EUR Swap vs. AAA curve:** The gap (`Swap − AAA`) is the **swap spread** — wider positive swap spreads signal collateral scarcity or flight-to-safety into German Bunds."
                ),
            )
        else:
            st.info("Yield curve data is unavailable for the selected period.")

        # Chart 2B: Yield Curve Slopes (2s10s)
        fig_2b = go.Figure()
        if (
            res_fred_yld.status == "OK"
            and "DGS10" in res_fred_yld.data.columns
            and "DGS2" in res_fred_yld.data.columns
        ):
            us_2s10s = compute_yield_curve_slope(
                res_fred_yld.data["DGS10"], res_fred_yld.data["DGS2"], mode=align_mode, name="US_2s10s"
            )
            us_2s10s_w = filter_date_window(us_2s10s, start_ts, end_ts)
            if not us_2s10s_w.empty:
                fig_2b.add_trace(
                    go.Scatter(
                        x=us_2s10s_w.index,
                        y=us_2s10s_w.values,
                        mode="lines",
                        name="US 2s10s (DGS10 − DGS2)",
                        line=dict(color=EUROSTAT_TEAL, width=2.2),
                    )
                )

        if (
            res_ecb_yc.status == "OK"
            and "AAA_10Y" in res_ecb_yc.data.columns
            and "AAA_2Y" in res_ecb_yc.data.columns
        ):
            ea_2s10s = compute_yield_curve_slope(
                res_ecb_yc.data["AAA_10Y"], res_ecb_yc.data["AAA_2Y"], mode=align_mode, name="EA_AAA_2s10s"
            )
            ea_2s10s_w = filter_date_window(ea_2s10s, start_ts, end_ts)
            if not ea_2s10s_w.empty:
                fig_2b.add_trace(
                    go.Scatter(
                        x=ea_2s10s_w.index,
                        y=ea_2s10s_w.values,
                        mode="lines",
                        name="EA AAA 2s10s (10Y − 2Y)",
                        line=dict(color=EUROSTAT_BLUE, width=2.2),
                    )
                )

        fig_2b.add_hline(y=0, line_dash="dash", line_color=EUROSTAT_RED, line_width=1.4, annotation_text="Inversion (0 bps)")
        _apply_plotly_theme(fig_2b, "Yield Curve Slopes: US 2s10s vs. Euro Area AAA 2s10s", "Slope (bps)")
        if fig_2b.data:
            show_chart(
                fig_2b,
                info=(
                    "**Why 2s10s Inversions & Un-Inversions Matter**\n\n"
                    "- **Inversion (`< 0 bps`):** Markets expect policy rates to be cut in the future because current monetary policy is restrictive.\n"
                    "- **Bull steepening (re-steepening back above 0):** Historically, recessions often begin *after* the curve un-inverts as the central bank starts cutting short rates."
                ),
            )

    # =======================================================================
    # SUB-TAB 3: Money Markets & Central Bank Policy Rates
    # =======================================================================
    with tab_mm:
        # Chart 3A: Euro Area Short Rates
        fig_3a = go.Figure()
        if res_ecb_pol.status == "OK":
            pol_w = filter_date_window(res_ecb_pol.data, start_ts, end_ts)
            if "DFR" in pol_w.columns:
                s = pol_w["DFR"].dropna()
                fig_3a.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="ECB Deposit Facility Rate (DFR)",
                        line=dict(color="#1B2330", width=2.4, shape="hv"),
                    )
                )
            if "ESTR" in pol_w.columns:
                s = pol_w["ESTR"].dropna()
                fig_3a.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="€STR (Overnight)",
                        line=dict(color=EUROSTAT_BLUE, width=2.0),
                    )
                )

        if res_bbk_eur.status == "OK":
            eur_w = filter_date_window(res_bbk_eur.data, start_ts, end_ts)
            eur_colors = {
                "Euribor_1M": EUROSTAT_TEAL,
                "Euribor_3M": EUROSTAT_ORANGE,
                "Euribor_6M": EUROSTAT_RED,
                "Euribor_12M": EUROSTAT_PURPLE,
            }
            for col, col_color in eur_colors.items():
                if col in eur_w.columns:
                    s = eur_w[col].dropna()
                    if not s.empty:
                        fig_3a.add_trace(
                            go.Scatter(
                                x=s.index,
                                y=s.values,
                                mode="lines",
                                name=col.replace("_", " "),
                                line=dict(color=col_color, width=1.8),
                            )
                        )

        fig_3a.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
        _apply_plotly_theme(fig_3a, "Euro Area Policy & Money Market Rates (€STR, DFR & Euribor)", "Rate (% p.a.)")
        if fig_3a.data:
            show_chart(
                fig_3a,
                info=(
                    "**How Money Market Rates Price ECB Moves**\n\n"
                    "- **€STR** sits slightly below the ECB Deposit Facility Rate (`DFR`) under ample excess liquidity.\n"
                    "- **Euribor (`3M–12M`)** incorporates both expected ECB policy moves over the tenor *and* unsecured bank credit/liquidity risk.\n"
                    "- When **12M Euribor** drops below **3M Euribor**, money markets are actively pricing ECB rate cuts."
                ),
            )

        # Chart 3B: Transatlantic Policy & Money Market Comparison + Spread Panel
        fig_3b = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            row_heights=[0.65, 0.35],
            subplot_titles=(
                "Transatlantic Policy Corridors & Overnight Benchmarks (€STR vs. SOFR)",
                "Money Market Spreads (bps): Euribor 3M − €STR & SOFR − €STR",
            ),
        )

        # Top panel: Fed Funds corridor + SOFR + ECB DFR + €STR
        if res_fred_mm.status == "OK":
            fmm_w = filter_date_window(res_fred_mm.data, start_ts, end_ts)
            if "DFEDTARL" in fmm_w.columns and "DFEDTARU" in fmm_w.columns:
                corr = fmm_w[["DFEDTARL", "DFEDTARU"]].dropna()
                if not corr.empty:
                    fig_3b.add_trace(
                        go.Scatter(
                            x=corr.index,
                            y=corr["DFEDTARL"],
                            mode="lines",
                            line=dict(color="rgba(32, 132, 134, 0.35)", width=1, shape="hv"),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=1,
                        col=1,
                    )
                    fig_3b.add_trace(
                        go.Scatter(
                            x=corr.index,
                            y=corr["DFEDTARU"],
                            mode="lines",
                            name="Fed Funds Target Range",
                            fill="tonexty",
                            fillcolor="rgba(32, 132, 134, 0.16)",
                            line=dict(color="rgba(32, 132, 134, 0.55)", width=1.2, shape="hv"),
                        ),
                        row=1,
                        col=1,
                    )
            if "SOFR" in fmm_w.columns:
                s = fmm_w["SOFR"].dropna()
                fig_3b.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="SOFR (US Overnight)",
                        line=dict(color=EUROSTAT_TEAL, width=2.0),
                    ),
                    row=1,
                    col=1,
                )

        if res_ecb_pol.status == "OK":
            pol_w = filter_date_window(res_ecb_pol.data, start_ts, end_ts)
            if "DFR" in pol_w.columns:
                s = pol_w["DFR"].dropna()
                fig_3b.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="ECB DFR",
                        line=dict(color="#1B2330", width=2.0, shape="hv"),
                    ),
                    row=1,
                    col=1,
                )
            if "ESTR" in pol_w.columns:
                s = pol_w["ESTR"].dropna()
                fig_3b.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="€STR (EA Overnight)",
                        line=dict(color=EUROSTAT_BLUE, width=2.0),
                    ),
                    row=1,
                    col=1,
                )

        # Bottom panel: Euribor 3M - €STR & SOFR - €STR
        if not eur3m_estr_full.empty:
            s = filter_date_window(eur3m_estr_full, start_ts, end_ts)
            if not s.empty:
                fig_3b.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="Euribor 3M − €STR (bps)",
                        line=dict(color=EUROSTAT_ORANGE, width=2.0),
                    ),
                    row=2,
                    col=1,
                )

        if (
            res_fred_mm.status == "OK"
            and "SOFR" in res_fred_mm.data.columns
            and res_ecb_pol.status == "OK"
            and "ESTR" in res_ecb_pol.data.columns
        ):
            sofr_estr = compute_money_market_spread(
                res_fred_mm.data["SOFR"],
                res_ecb_pol.data["ESTR"],
                mode=align_mode,
                ffill_limit=2,
                name="SOFR_ESTR_bps",
            )
            s = filter_date_window(sofr_estr, start_ts, end_ts)
            if not s.empty:
                fig_3b.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name="SOFR − €STR (bps)",
                        line=dict(color=EUROSTAT_PURPLE, width=1.8, dash="dot"),
                    ),
                    row=2,
                    col=1,
                )

        fig_3b.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1, row=2, col=1)
        fig_3b.update_yaxes(title_text="Rate (% p.a.)", row=1, col=1)
        fig_3b.update_yaxes(title_text="Spread (bps)", row=2, col=1)
        fig_3b.update_layout(
            hovermode="x unified",
            template="plotly_white",
            height=580,
            margin=dict(l=55, r=25, t=60, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        )
        if fig_3b.data:
            show_chart(
                fig_3b,
                info=(
                    "**Reading Policy Divergence & Bank Stress**\n\n"
                    "- **`SOFR − €STR` (purple dotted):** Captures the transatlantic overnight carry differential — a key driver of EUR/USD exchange-rate pressure.\n"
                    "- **`Euribor 3M − €STR` (orange):** Spikes sharply either ahead of rapid ECB rate hikes or during episodes of interbank funding stress."
                ),
            )

    # =======================================================================
    # SUB-TAB 4: Commodities (Energy & Macro Benchmarks)
    # =======================================================================
    with tab_cmd:
        c_mode, c_src = st.columns([1.2, 1.5])
        with c_mode:
            cmd_mode = st.radio(
                "Display Scale",
                options=["Native Units", "Indexed (= 100 at window start)"],
                index=0,
                horizontal=True,
                key="mkt_cmd_mode",
            )
        with c_src:
            oil_source = st.radio(
                "Oil & US Gas Source",
                options=["yfinance Futures (T+0)", "FRED Official Spot (long history)"],
                index=0,
                horizontal=True,
                key="mkt_oil_src",
            )

        use_indexed = cmd_mode.startswith("Indexed")
        use_fred_oil = oil_source.startswith("FRED")

        # Assemble Energy series
        energy_series: dict[str, tuple[pd.Series, str, str]] = {}  # key -> (series, label, unit)
        if res_yf_cmd.status == "OK" and "TTF=F" in res_yf_cmd.data.columns:
            energy_series["TTF"] = (
                filter_date_window(res_yf_cmd.data["TTF=F"].dropna(), start_ts, end_ts),
                "Dutch TTF Natural Gas",
                "EUR/MWh",
            )

        if use_fred_oil and res_fred_cmd.status == "OK":
            for sid, short_k in [("DCOILBRENTEU", "Brent"), ("DCOILWTICO", "WTI"), ("DHHNGSP", "HenryHub")]:
                if sid in res_fred_cmd.data.columns:
                    meta = FRED_COMMODITY_META[sid]
                    energy_series[short_k] = (
                        filter_date_window(res_fred_cmd.data[sid].dropna(), start_ts, end_ts),
                        meta["name"],
                        meta["unit"],
                    )
        elif res_yf_cmd.status == "OK":
            for tkr, short_k in [("BZ=F", "Brent"), ("CL=F", "WTI"), ("NG=F", "HenryHub")]:
                if tkr in res_yf_cmd.data.columns:
                    meta = YF_COMMODITY_TICKERS[tkr]
                    energy_series[short_k] = (
                        filter_date_window(res_yf_cmd.data[tkr].dropna(), start_ts, end_ts),
                        meta["name"],
                        meta["unit"],
                    )

        # Chart 4A: European & Global Energy
        if energy_series:
            if use_indexed:
                e_df = pd.concat({k: v[0] for k, v in energy_series.items()}, axis=1)
                e_idx = rebase_to_index(e_df, base=100.0)
                fig_4a = go.Figure()
                e_colors = {"TTF": EUROSTAT_RED, "Brent": EUROSTAT_BLUE, "WTI": EUROSTAT_TEAL, "HenryHub": EUROSTAT_ORANGE}
                for k, (_, lbl, _) in energy_series.items():
                    if k in e_idx.columns and e_idx[k].notna().any():
                        s = e_idx[k].dropna()
                        fig_4a.add_trace(
                            go.Scatter(
                                x=s.index, y=s.values, mode="lines", name=lbl,
                                line=dict(color=e_colors.get(k, EUROSTAT_SLATE), width=2.1),
                            )
                        )
                fig_4a.add_hline(y=100, line_dash="dot", line_color="#94A3B8", line_width=1)
                _apply_plotly_theme(fig_4a, "European & Global Energy Benchmarks (Indexed = 100)", "Index (Start = 100)")
                show_chart(
                    fig_4a,
                    info=(
                        "**Why Dutch TTF Matters More Than Oil for European Inflation**\n\n"
                        "- European electricity prices are frequently set at the margin by gas-fired power plants, so **TTF** surges feed directly into both household utility bills (`HICP Energy`) and industrial input costs (`P2`).\n"
                        "- In Indexed mode, watch how TTF's percentage volatility dwarfs crude oil during supply shocks."
                    ),
                )
            else:
                fig_4a = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.11,
                    subplot_titles=(
                        "European Gas Benchmark: Dutch TTF (EUR/MWh)",
                        "Global Crude Oil (USD/bbl) & US Henry Hub Gas (USD/MMBtu)",
                    ),
                    specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
                )
                if "TTF" in energy_series and not energy_series["TTF"][0].empty:
                    s_ttf = energy_series["TTF"][0]
                    fig_4a.add_trace(
                        go.Scatter(
                            x=s_ttf.index, y=s_ttf.values, mode="lines",
                            name="Dutch TTF (EUR/MWh)",
                            line=dict(color=EUROSTAT_RED, width=2.2),
                        ),
                        row=1, col=1,
                    )
                if "Brent" in energy_series and not energy_series["Brent"][0].empty:
                    s_b, lbl_b, _ = energy_series["Brent"]
                    fig_4a.add_trace(
                        go.Scatter(
                            x=s_b.index, y=s_b.values, mode="lines",
                            name=f"{lbl_b} (USD/bbl)",
                            line=dict(color=EUROSTAT_BLUE, width=2.2),
                        ),
                        row=2, col=1, secondary_y=False,
                    )
                if "WTI" in energy_series and not energy_series["WTI"][0].empty:
                    s_w, lbl_w, _ = energy_series["WTI"]
                    fig_4a.add_trace(
                        go.Scatter(
                            x=s_w.index, y=s_w.values, mode="lines",
                            name=f"{lbl_w} (USD/bbl)",
                            line=dict(color=EUROSTAT_TEAL, width=1.8),
                        ),
                        row=2, col=1, secondary_y=False,
                    )
                if "HenryHub" in energy_series and not energy_series["HenryHub"][0].empty:
                    s_hh, lbl_hh, _ = energy_series["HenryHub"]
                    fig_4a.add_trace(
                        go.Scatter(
                            x=s_hh.index, y=s_hh.values, mode="lines",
                            name=f"{lbl_hh} (USD/MMBtu, right)",
                            line=dict(color=EUROSTAT_ORANGE, width=1.6, dash="dot"),
                        ),
                        row=2, col=1, secondary_y=True,
                    )
                fig_4a.update_yaxes(title_text="EUR / MWh", row=1, col=1)
                fig_4a.update_yaxes(title_text="USD / bbl", row=2, col=1, secondary_y=False)
                fig_4a.update_yaxes(title_text="USD / MMBtu", row=2, col=1, secondary_y=True)
                fig_4a.update_layout(
                    hovermode="x unified",
                    template="plotly_white",
                    height=560,
                    margin=dict(l=55, r=55, t=60, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
                )
                show_chart(
                    fig_4a,
                    info=(
                        "**Reading Regional Gas & Oil Spreads**\n\n"
                        "- **TTF vs. Henry Hub:** Because LNG liquefaction and shipping are capacity-constrained, European gas (`EUR/MWh`) can trade at a steep structural premium to US Henry Hub (`USD/MMBtu`), creating a competitiveness headwind for European industry.\n"
                        "- **Brent vs. WTI:** Brent is the global seaborne benchmark most relevant for European fuel prices."
                    ),
                )
        else:
            st.info("Energy commodity data is currently unavailable.")

        # Chart 4B: Metals & Agriculture (Copper, Gold, Wheat)
        metals_tickers = [("HG=F", EUROSTAT_ORANGE), ("GC=F", EUROSTAT_GOLD), ("ZW=F", EUROSTAT_GREEN)]
        if res_yf_cmd.status == "OK" and not res_yf_cmd.data.empty:
            m_cols = [t for t, _ in metals_tickers if t in res_yf_cmd.data.columns]
            m_df = filter_date_window(res_yf_cmd.data[m_cols], start_ts, end_ts)
            if not m_df.empty and m_df.notna().any().any():
                if use_indexed:
                    m_idx = rebase_to_index(m_df, base=100.0)
                    fig_4b = go.Figure()
                    for tkr, col_color in metals_tickers:
                        if tkr in m_idx.columns and m_idx[tkr].notna().any():
                            s = m_idx[tkr].dropna()
                            fig_4b.add_trace(
                                go.Scatter(
                                    x=s.index, y=s.values, mode="lines",
                                    name=YF_COMMODITY_TICKERS[tkr]["name"],
                                    line=dict(color=col_color, width=2.1),
                                )
                            )
                    fig_4b.add_hline(y=100, line_dash="dot", line_color="#94A3B8", line_width=1)
                    _apply_plotly_theme(fig_4b, "Metals & Agriculture Benchmarks (Indexed = 100)", "Index (Start = 100)")
                    show_chart(
                        fig_4b,
                        info=(
                            "**Macro Signals from Metals & Agriculture**\n\n"
                            "- **Copper ('Dr. Copper'):** Sensitive to global manufacturing, construction, and Chinese industrial demand.\n"
                            "- **Gold:** Responds strongly to US real yields, geopolitical risk, and central-bank reserve diversification.\n"
                            "- **Wheat:** Leads processed-food inflation with a ~3–6 month lag."
                        ),
                    )
                else:
                    fig_4b = make_subplots(
                        rows=1,
                        cols=3,
                        subplot_titles=[
                            f"{YF_COMMODITY_TICKERS[t]['name']} ({YF_COMMODITY_TICKERS[t]['unit']})"
                            for t, _ in metals_tickers
                        ],
                        horizontal_spacing=0.07,
                    )
                    for idx_c, (tkr, col_color) in enumerate(metals_tickers, start=1):
                        if tkr in m_df.columns:
                            s = m_df[tkr].dropna()
                            if not s.empty:
                                fig_4b.add_trace(
                                    go.Scatter(
                                        x=s.index, y=s.values, mode="lines",
                                        name=YF_COMMODITY_TICKERS[tkr]["name"],
                                        line=dict(color=col_color, width=2.0),
                                        showlegend=False,
                                    ),
                                    row=1, col=idx_c,
                                )
                    fig_4b.update_layout(
                        hovermode="x unified",
                        template="plotly_white",
                        height=340,
                        margin=dict(l=45, r=20, t=55, b=35),
                    )
                    show_chart(
                        fig_4b,
                        info=(
                            "**Macro Signals from Metals & Agriculture**\n\n"
                            "- **Copper (`USD/lb`):** Leading indicator for global industrial production and electrification capex.\n"
                            "- **Gold (`USD/oz`):** Tends to rally when real interest rates fall or fiscal/geopolitical uncertainty rises.\n"
                            "- **Wheat (`USc/bu`):** Key upstream input for European food inflation (`HICP Food`)."
                        ),
                    )
        else:
            st.info("Metals & agriculture futures (`yfinance`) are currently unavailable.")

    # -----------------------------------------------------------------------
    # Collapsible Data Sources & Freshness Audit Drawer
    # -----------------------------------------------------------------------
    with st.expander("Data Sources & Freshness Audit + CSV Export", expanded=False):
        audit_df = pd.DataFrame([r.audit_row() for r in all_results])
        st.dataframe(audit_df, width="stretch", hide_index=True)

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            if not ea_spreads_full.empty:
                exp_ea = filter_date_window(ea_spreads_full, start_ts, end_ts)
                st.download_button(
                    "⬇️ Download EA Spreads (CSV)",
                    data=exp_ea.to_csv().encode("utf-8"),
                    file_name="ea_sovereign_spreads_bps.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with dl2:
            if not us_de_spread_full.empty:
                exp_us = filter_date_window(us_de_spread_full.to_frame(), start_ts, end_ts)
                st.download_button(
                    "⬇️ Download US–Bund Spread (CSV)",
                    data=exp_us.to_csv().encode("utf-8"),
                    file_name="us_bund_10y_spread_bps.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with dl3:
            if res_bbk_eur.status == "OK" and not res_bbk_eur.data.empty:
                exp_mm = filter_date_window(res_bbk_eur.data, start_ts, end_ts)
                st.download_button(
                    "⬇️ Download Daily Euribor (CSV)",
                    data=exp_mm.to_csv().encode("utf-8"),
                    file_name="daily_euribor_rates.csv",
                    mime="text/csv",
                    width="stretch",
                )
