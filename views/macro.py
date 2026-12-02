"""Macro Overview & Cross-Indicators view (Inflation + GDP + Wages + Unemployment)."""

from __future__ import annotations

from datetime import timedelta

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
from markets_analysis import (
    compute_period_change,
    compute_yield_curve_slope,
    filter_date_window,
    rebase_to_index,
)
from markets_data import (
    ECB_YC_TENORS,
    FRED_UST_TENOR_MAP,
    ProviderResult,
    TENOR_TO_YEARS,
)
from views.markets import (
    _cached_ecb_policy,
    _cached_ecb_yc,
    _cached_fred_commodities,
    _cached_fred_yields,
    _cached_yf_commodities,
    _extract_curve_points,
    _snapshot_at_or_before,
)
from views.shared import (
    show_chart,
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_ORANGE,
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


def _last_rate_move_date(series: pd.Series) -> str | None:
    """Return YYYY-MM-DD of the most recent step change in a policy rate series."""
    s = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    if s.empty:
        return None
    changes = s.ne(s.shift(1))
    moved = s[changes]
    if moved.empty:
        return s.index[-1].strftime("%Y-%m-%d")
    return moved.index[-1].strftime("%Y-%m-%d")


def _safe_provider_call(fn, provider_name: str) -> ProviderResult:
    try:
        return fn()
    except Exception as exc:
        return ProviderResult(
            provider=provider_name,
            dataset=provider_name,
            frequency="Daily",
            status="Error",
            error=str(exc),
        )


def _render_macro_markets_section(start_month: str, end_month: str) -> None:
    """Render fault-isolated Monetary Policy, Yield Curve & Energy Markets inside Macro Overview."""
    st.divider()
    st.subheader("Monetary Policy, Yield Curve & Energy Markets")

    res_pol = _safe_provider_call(_cached_ecb_policy, "ECB Policy Rates")
    res_yc = _safe_provider_call(_cached_ecb_yc, "ECB Yield Curve")
    res_fred_y = _safe_provider_call(_cached_fred_yields, "FRED US Yields")
    res_yf = _safe_provider_call(_cached_yf_commodities, "yfinance Energy")
    res_fred_c = _safe_provider_call(_cached_fred_commodities, "FRED Energy")

    failed = [r for r in (res_pol, res_yc, res_yf) if r.status != "OK"]
    if failed:
        names = ", ".join(f"{r.provider} ({r.dataset})" for r in failed)
        st.warning(
            f"Some market feeds were temporarily unavailable and skipped gracefully: {names}."
        )

    start_ts = pd.Timestamp(f"{start_month}-01")
    end_ts = (pd.Timestamp(f"{end_month}-01") + pd.offsets.MonthEnd(1)).normalize()

    # --- 3 Compact Market KPI Cards (neutral styling + st.caption) ---
    m1, m2, m3 = st.columns(3)

    with m1:
        if res_pol.status == "OK" and "DFR" in res_pol.data.columns and res_pol.data["DFR"].notna().any():
            dfr_s = res_pol.data["DFR"].dropna()
            dfr_val = float(dfr_s.iloc[-1])
            move_dt = _last_rate_move_date(dfr_s)
            mro_txt = ""
            if "MRO" in res_pol.data.columns and res_pol.data["MRO"].notna().any():
                mro_txt = f" · MRO: {float(res_pol.data['MRO'].dropna().iloc[-1]):.2f}%"
            st.metric("ECB Deposit Facility Rate (DFR)", f"{dfr_val:.2f}%")
            st.caption(f"Last move: {move_dt or '—'}{mro_txt}")
        else:
            st.metric("ECB Deposit Facility Rate (DFR)", "—")
            st.caption("ECB FM feed unavailable")

    with m2:
        if (
            res_yc.status == "OK"
            and {"AAA_10Y", "AAA_2Y"}.issubset(res_yc.data.columns)
        ):
            ea_2s10s = compute_yield_curve_slope(res_yc.data["AAA_10Y"], res_yc.data["AAA_2Y"])
            if not ea_2s10s.empty:
                slope_val = float(ea_2s10s.iloc[-1])
                y10_val = float(res_yc.data["AAA_10Y"].dropna().iloc[-1])
                regime = "Inverted" if slope_val < 0 else "Normal"
                st.metric("EA AAA 2s10s Slope", f"{slope_val:+.0f} bps")
                st.caption(f"10Y AAA: {y10_val:.2f}% · {regime}")
            else:
                st.metric("EA AAA 2s10s Slope", "—")
                st.caption("Insufficient curve data")
        else:
            st.metric("EA AAA 2s10s Slope", "—")
            st.caption("ECB YC feed unavailable")

    with m3:
        brent_s = None
        if res_yf.status == "OK" and "BZ=F" in res_yf.data.columns and res_yf.data["BZ=F"].notna().any():
            brent_s = res_yf.data["BZ=F"].dropna()
        elif res_fred_c.status == "OK" and "DCOILBRENTEU" in res_fred_c.data.columns:
            brent_s = res_fred_c.data["DCOILBRENTEU"].dropna()

        ttf_s = (
            res_yf.data["TTF=F"].dropna()
            if res_yf.status == "OK" and "TTF=F" in res_yf.data.columns and res_yf.data["TTF=F"].notna().any()
            else None
        )

        val_parts: list[str] = []
        cap_parts: list[str] = []
        if brent_s is not None and not brent_s.empty:
            bv = float(brent_s.iloc[-1])
            val_parts.append(f"${bv:.1f}")
            b1m = compute_period_change(brent_s, 30)
            b1y = compute_period_change(brent_s, 365)
            b1m_pct = (b1m / (bv - b1m) * 100.0) if (b1m is not None and (bv - b1m) != 0) else None
            b1y_pct = (b1y / (bv - b1y) * 100.0) if (b1y is not None and (bv - b1y) != 0) else None
            cap_parts.append(
                f"Brent 1M: {b1m_pct:+.1f}%" if b1m_pct is not None else "Brent USD/bbl"
            )
            if b1y_pct is not None:
                cap_parts[-1] += f" / 1Y: {b1y_pct:+.1f}%"
        if ttf_s is not None and not ttf_s.empty:
            tv = float(ttf_s.iloc[-1])
            val_parts.append(f"€{tv:.1f}")
            t1m = compute_period_change(ttf_s, 30)
            t1m_pct = (t1m / (tv - t1m) * 100.0) if (t1m is not None and (tv - t1m) != 0) else None
            cap_parts.append(f"TTF 1M: {t1m_pct:+.1f}%" if t1m_pct is not None else "TTF EUR/MWh")

        st.metric("Energy: Brent / Dutch TTF", " · ".join(val_parts) if val_parts else "—")
        st.caption(" | ".join(cap_parts) if cap_parts else "Energy feeds unavailable")

    # --- Compact 3-Panel Visual Row ---
    p1, p2, p3 = st.columns(3)

    # Panel 1: ECB Policy Rate Corridor
    with p1:
        show_estr = st.checkbox("Overlay €STR", value=True, key="macro_mkt_estr")
        if res_pol.status == "OK" and not res_pol.data.empty:
            pol_w = filter_date_window(res_pol.data, start_ts, end_ts)
            fig_p1 = go.Figure()
            for col, lbl, clr, w_px, shp in [
                ("MLF", "MLF", EUROSTAT_RED, 1.5, "hv"),
                ("MRO", "MRO", EUROSTAT_ORANGE, 1.8, "hv"),
                ("DFR", "DFR", EUROSTAT_BLUE, 2.4, "hv"),
            ]:
                if col in pol_w.columns and pol_w[col].notna().any():
                    s = pol_w[col].dropna()
                    fig_p1.add_trace(
                        go.Scatter(
                            x=s.index, y=s.values, mode="lines", name=lbl,
                            line=dict(color=clr, width=w_px, shape=shp),
                        )
                    )
            if show_estr and "ESTR" in pol_w.columns and pol_w["ESTR"].notna().any():
                s = pol_w["ESTR"].dropna()
                fig_p1.add_trace(
                    go.Scatter(
                        x=s.index, y=s.values, mode="lines", name="€STR",
                        line=dict(color=EUROSTAT_TEAL, width=1.6, dash="dot"),
                    )
                )
            fig_p1.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
            fig_p1.update_layout(
                title="ECB Policy Rate Corridor (%)",
                yaxis_title="% p.a.",
                hovermode="x unified",
                height=340,
                margin=dict(l=40, r=10, t=42, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
            )
            show_chart(
                fig_p1,
                info=(
                    "**How the ECB Corridor Works**\n\n"
                    "- Under today's ample excess liquidity, overnight money-market rates (**€STR**) track the floor (**DFR**, Deposit Facility Rate) rather than **MRO**.\n"
                    "- Since September 2024, the ECB narrowed the `MRO − DFR` spread from `50 bps` to `15 bps` under its updated operational framework."
                ),
            )
        else:
            st.info("ECB policy rates unavailable.")

    # Panel 2: Yield Curve Snapshot (ECB AAA Now vs. 1Y Ago + Optional US Treasury)
    with p2:
        show_ust = st.checkbox("Overlay US Treasury Curve", value=False, key="macro_mkt_ust")
        if res_yc.status == "OK" and not res_yc.data.empty:
            aaa_map = {f"AAA_{t}": t for t in ECB_YC_TENORS}
            row_now, dt_now = _snapshot_at_or_before(res_yc.data, end_ts)
            row_1y, dt_1y = _snapshot_at_or_before(
                res_yc.data, (dt_now - timedelta(days=365)) if dt_now is not None else end_ts - timedelta(days=365)
            )
            fig_p2 = go.Figure()
            xs, ys, lbls = _extract_curve_points(row_now, aaa_map)
            if xs:
                fig_p2.add_trace(
                    go.Scatter(
                        x=xs, y=ys, mode="lines+markers",
                        name=f"EA AAA ({dt_now.strftime('%Y-%m-%d') if dt_now is not None else 'Now'})",
                        line=dict(color=EUROSTAT_BLUE, width=2.4), marker=dict(size=5),
                        text=lbls, hovertemplate="%{text}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                    )
                )
            xs1, ys1, lbls1 = _extract_curve_points(row_1y, aaa_map)
            if xs1:
                fig_p2.add_trace(
                    go.Scatter(
                        x=xs1, y=ys1, mode="lines",
                        name=f"EA AAA ({dt_1y.strftime('%Y-%m-%d') if dt_1y is not None else '1Y Ago'})",
                        line=dict(color=EUROSTAT_BLUE, width=1.6, dash="dash"), opacity=0.65,
                        text=lbls1, hovertemplate="%{text}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                    )
                )
            if show_ust and res_fred_y.status == "OK" and not res_fred_y.data.empty:
                row_us, dt_us = _snapshot_at_or_before(res_fred_y.data, end_ts)
                xsu, ysu, lblsu = _extract_curve_points(row_us, FRED_UST_TENOR_MAP)
                if xsu:
                    fig_p2.add_trace(
                        go.Scatter(
                            x=xsu, y=ysu, mode="lines+markers",
                            name=f"US Treasury ({dt_us.strftime('%Y-%m-%d') if dt_us is not None else 'Now'})",
                            line=dict(color=EUROSTAT_TEAL, width=2.0), marker=dict(size=5),
                            text=lblsu, hovertemplate="%{text}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                        )
                    )
            fig_p2.update_xaxes(
                tickvals=[0.25, 2, 5, 10, 20, 30],
                ticktext=["3M", "2Y", "5Y", "10Y", "20Y", "30Y"],
            )
            fig_p2.update_layout(
                title="EA AAA Yield Curve (3M–30Y)",
                yaxis_title="% p.a.",
                hovermode="x unified",
                height=340,
                margin=dict(l=40, r=10, t=42, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
            )
            show_chart(
                fig_p2,
                info=(
                    "**Comparing Curve Shifts Over 1 Year**\n\n"
                    "- **Front-end drop (`3M–2Y`):** Driven directly by ECB rate cuts and lower near-term policy expectations.\n"
                    "- **Long-end shift (`10Y–30Y`):** Reflects term premia, fiscal issuance, and global duration spillovers (toggle **US Treasury Curve** to see transatlantic rate divergence)."
                ),
            )
        else:
            st.info("ECB yield curve unavailable.")

    # Panel 3: Oil & European Natural Gas
    with p3:
        idx_energy = st.checkbox("Index = 100 at window start", value=False, key="macro_mkt_idx")
        b_w = filter_date_window(brent_s, start_ts, end_ts) if brent_s is not None else pd.Series(dtype=float)
        t_w = filter_date_window(ttf_s, start_ts, end_ts) if ttf_s is not None else pd.Series(dtype=float)

        if not b_w.empty or not t_w.empty:
            if idx_energy:
                e_df = pd.concat({"Brent": b_w, "TTF": t_w}, axis=1)
                e_idx = rebase_to_index(e_df, base=100.0)
                fig_p3 = go.Figure()
                if "Brent" in e_idx.columns and e_idx["Brent"].notna().any():
                    s = e_idx["Brent"].dropna()
                    fig_p3.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="Brent (Idx)", line=dict(color=EUROSTAT_BLUE, width=2.0)))
                if "TTF" in e_idx.columns and e_idx["TTF"].notna().any():
                    s = e_idx["TTF"].dropna()
                    fig_p3.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="TTF Gas (Idx)", line=dict(color=EUROSTAT_RED, width=2.0)))
                fig_p3.add_hline(y=100, line_dash="dot", line_color="#94A3B8", line_width=1)
                fig_p3.update_layout(
                    title="Brent & Dutch TTF (Indexed = 100)",
                    yaxis_title="Index (100)",
                    hovermode="x unified",
                    height=340,
                    margin=dict(l=40, r=10, t=42, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
                )
            else:
                fig_p3 = make_subplots(specs=[[{"secondary_y": True}]])
                if not b_w.empty:
                    fig_p3.add_trace(
                        go.Scatter(x=b_w.index, y=b_w.values, mode="lines", name="Brent (USD/bbl)", line=dict(color=EUROSTAT_BLUE, width=2.0)),
                        secondary_y=False,
                    )
                if not t_w.empty:
                    fig_p3.add_trace(
                        go.Scatter(x=t_w.index, y=t_w.values, mode="lines", name="TTF (EUR/MWh)", line=dict(color=EUROSTAT_RED, width=2.0)),
                        secondary_y=True,
                    )
                fig_p3.update_yaxes(title_text="USD/bbl", secondary_y=False)
                fig_p3.update_yaxes(title_text="EUR/MWh", secondary_y=True)
                fig_p3.update_layout(
                    title="Brent Crude & Dutch TTF Gas",
                    hovermode="x unified",
                    height=340,
                    margin=dict(l=40, r=40, t=42, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
                )
            show_chart(
                fig_p3,
                info=(
                    "**Energy Pass-Through to European Macro**\n\n"
                    "- **Brent (`USD/bbl`)** feeds rapidly (within weeks) into petrol/diesel prices (`HICP Energy`).\n"
                    "- **Dutch TTF (`EUR/MWh`)** feeds into European electricity tariffs, household heating bills, and energy-intensive industrial production with a 1–6 month contract lag."
                ),
            )
        else:
            st.info("Energy market data unavailable.")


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
            "4-Pillar Macro Monitor",
            "Economic Relationships (Growth vs. Inflation & Phillips Curve)",
            "Cross-Country Macro Scorecard & APIs",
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
        show_chart(
            fig_grid,
            info=(
                "**4-Pillar Synchronized Macro Monitor**\n\n"
                "Displays HICP Inflation (`prc_hicp_minr`), Real GDP Growth (`namq_10_gdp`), Nominal vs. Real "
                "Wage Growth (`lc_lci_r2_q`), and Unemployment (`une_rt_m`) on aligned timelines for the focus "
                "country so cyclical turning points can be read together."
            ),
        )

        # Monetary Policy, Yield Curve & Energy Markets strip (fault-isolated, reuses cached market loaders)
        _render_macro_markets_section(start_month=start_month, end_month=end_month)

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
            show_chart(
                fig_u,
                info=(
                    "**Monthly Seasonally Adjusted Unemployment Rate (%)**\n\n"
                    "Compares harmonised monthly unemployment rates (`une_rt_m`, % of labour force) across your "
                    "selected countries over the active date window."
                ),
            )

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
            show_chart(
                fig_quad,
                info=(
                    "**Growth vs. Inflation Quadrant (Latest Snapshot)**\n\n"
                    "Maps selected countries by latest Real GDP YoY growth (x-axis) and HICP YoY inflation (y-axis). "
                    "Upper-left reflects stagflationary pressure (slow growth, high inflation); lower-right reflects "
                    "healthy non-inflationary expansion."
                ),
            )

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
                show_chart(
                    fig_pc,
                    info=(
                        "**Reading Phillips Curve Regimes**\n\n"
                        "- **Horizontal movement (flat curve):** Unemployment changes with little effect on inflation (typical of 2014–2019).\n"
                        "- **Vertical jump:** Supply/energy shocks push inflation up sharply *without* a major drop in unemployment (2021–2023), followed by vertical disinflation as shocks unwind."
                    ),
                )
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
                    show_chart(
                    fig_pc2,
                    info=(
                        "**Cross-Country Phillips Curve (Latest Snapshot)**\n\n"
                        "Compares latest Unemployment (x-axis) against latest HICP Inflation (y-axis) across "
                        "selected European countries to see whether tighter labour markets coincide with higher inflation."
                    ),
                )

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
