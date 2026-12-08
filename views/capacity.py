"""Capacity Utilisation dashboard section powered by FRED (OECD/ECFIN Europe & US Fed G.17)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from capacity_analysis import (
    compute_gap_timeseries,
    compute_historical_benchmarks,
    compute_output_vs_capacity_panel,
    date_to_quarter_str,
)
from capacity_data import (
    ALL_US_G17_SERIES,
    FRED_EU_CAPUT_MAP,
    FRED_US_G17_BROAD,
    FRED_US_G17_STAGE,
    FRED_US_G17_SUBSECTORS,
    fetch_fred_eu_capacity,
    fetch_fred_us_g17_capacity,
    geo_display_name,
    get_supported_caput_geos,
)
from markets_data import ProviderResult
from views.shared import (
    EUROSTAT_BLUE,
    EUROSTAT_GOLD,
    EUROSTAT_GREEN,
    EUROSTAT_ORANGE,
    EUROSTAT_PURPLE,
    EUROSTAT_RED,
    EUROSTAT_SLATE,
    EUROSTAT_TEAL,
    render_banner,
    show_chart,
)

# ---------------------------------------------------------------------------
# 6-hour cached FRED wrappers (fetches full universe once so geo switches are instant)
# ---------------------------------------------------------------------------

_TTL_6H = 6 * 3600


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_fred_eu_caput() -> ProviderResult:
    return fetch_fred_eu_capacity(geos=None, start_date="1995-01-01")


@st.cache_data(ttl=_TTL_6H, show_spinner=False)
def _cached_fred_us_g17() -> ProviderResult:
    return fetch_fred_us_g17_capacity(start_date="1995-01-01")


_COUNTRY_PALETTE: list[str] = [
    "#2563EB",
    "#D96B27",
    "#10B981",
    "#9333EA",
    "#EF4444",
    "#208486",
    "#CCA300",
    "#EC4899",
    "#64748B",
]


def _fmt_pp(val: float | None, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "n/a"
    return f"{val:+.{decimals}f} pp"


# ---------------------------------------------------------------------------
# Main Section Renderer
# ---------------------------------------------------------------------------


def render_capacity_section(
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render the Capacity Utilisation section (European & US FRED data)."""
    supported = get_supported_caput_geos()
    eff_focus = focus_geo if focus_geo in supported else ("DE" if "DE" in supported else "EA")
    focus_label = geo_display_name(eff_focus)

    render_banner(
        kicker="Industrial Slack · Supply Bottlenecks · Physical Capacity &nbsp;•&nbsp; Source: FRED",
        headline=f"Capacity Utilisation — {focus_label}, Europe & United States",
        subtitle_html=(
            "Cross-country manufacturing capacity utilisation (<code>FRED BSCURT02*Q160S</code>) and "
            "US Federal Reserve G.17 industrial, stage-of-process, and physical capacity benchmarks "
            "(<code>TCU</code>, <code>MCUMFN</code>, <code>INDPRO</code>, <code>CAPB50001S</code>)."
        ),
    )

    if focus_geo not in supported:
        st.info(
            f"`{geo_display_name(focus_geo)}` (`{focus_geo}`) is not published in FRED's quarterly capacity "
            f"utilisation dataset; displaying **{focus_label}** (`{eff_focus}`) as the focus benchmark."
        )

    with st.spinner("Loading Capacity Utilisation data from FRED..."):
        res_eu = _cached_fred_eu_caput()
        res_us = _cached_fred_us_g17()

    failed = [r for r in (res_eu, res_us) if r.status != "OK"]
    if failed:
        names = ", ".join(f"{r.provider} ({r.dataset})" for r in failed)
        st.warning(
            f"Some FRED capacity utilisation series could not be loaded: {names}. "
            "Check the **Data Sources, FRED Series IDs & CSV Export** drawer below."
        )

    # Top Window & Norm Controls
    c_win, c_norm = st.columns([1.8, 1.4])
    with c_win:
        win_mode = st.radio(
            "Display Horizon",
            options=[
                f"Sidebar Window ({start_month} → {end_month})",
                "Last 10 Years",
                "Full History (since 1995)",
            ],
            index=0,
            horizontal=True,
            key="cap_win_mode",
        )
    with c_norm:
        norm_choice = st.radio(
            "Historical Benchmark Norm",
            options=["Pre-Pandemic Norm (1995–2019)", "Full Sample Average (1995–Latest)"],
            index=0,
            horizontal=True,
            key="cap_norm_mode",
        )

    norm_end = "2019-12-31" if norm_choice.startswith("Pre-Pandemic") else "2099-12-31"
    norm_short = "1995–2019 norm" if norm_choice.startswith("Pre-Pandemic") else "full-sample mean"

    end_ts = (pd.Timestamp(f"{end_month}-01") + pd.offsets.MonthEnd(1)).normalize()
    if win_mode.startswith("Sidebar"):
        start_ts = pd.Timestamp(f"{start_month}-01")
    elif "10 Years" in win_mode:
        start_ts = end_ts - pd.DateOffset(years=10)
    else:
        start_ts = pd.Timestamp("1995-01-01")

    eu_df = res_eu.data if res_eu.status == "OK" else pd.DataFrame()
    us_df = res_us.data if res_us.status == "OK" else pd.DataFrame()

    eu_stats = compute_historical_benchmarks(eu_df, norm_start="1995-01-01", norm_end=norm_end)
    us_stats = compute_historical_benchmarks(us_df, norm_start="1995-01-01", norm_end=norm_end)

    # -----------------------------------------------------------------------
    # Top 5-Card KPI Strip (neutral styling + st.caption sub-labels)
    # -----------------------------------------------------------------------
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        if not eu_stats.empty and eff_focus in eu_stats.index:
            r = eu_stats.loc[eff_focus]
            st.metric(f"{focus_label} Mfg CU", f"{r['latest_val']:.1f}%")
            st.caption(
                f"{r['latest_quarter']} · QoQ: {_fmt_pp(r['step_change_pp'])} · YoY: {_fmt_pp(r['yoy_pp'])}"
            )
        else:
            st.metric(f"{focus_label} Mfg CU", "—")
            st.caption("FRED series unavailable")

    with k2:
        if not eu_stats.empty and eff_focus in eu_stats.index:
            r = eu_stats.loc[eff_focus]
            st.metric(f"{eff_focus} Slack / Bottleneck Gap", f"{r['gap_vs_norm_pp']:+.1f} pp")
            st.caption(
                f"vs. {r['norm_mean']:.1f}% ({norm_short}) · {r['percentile']:.0f}th pct"
            )
        else:
            st.metric("Slack / Bottleneck Gap", "—")
            st.caption("Benchmark unavailable")

    peer_geo = "DE" if eff_focus != "DE" else "FR"
    with k3:
        if not eu_stats.empty and peer_geo in eu_stats.index:
            r = eu_stats.loc[peer_geo]
            st.metric(f"{geo_display_name(peer_geo)} Mfg CU", f"{r['latest_val']:.1f}%")
            st.caption(
                f"{r['latest_quarter']} · Gap: {r['gap_vs_norm_pp']:+.1f} pp vs. {r['norm_mean']:.1f}%"
            )
        else:
            st.metric(f"{geo_display_name(peer_geo)} Mfg CU", "—")
            st.caption("FRED series unavailable")

    with k4:
        if not us_stats.empty and "TCU" in us_stats.index:
            r = us_stats.loc["TCU"]
            st.metric("US Total Industry (TCU)", f"{r['latest_val']:.1f}%")
            st.caption(
                f"{r['latest_date'][:7]} · Gap: {r['gap_vs_norm_pp']:+.1f} pp ({r['percentile']:.0f}th pct)"
            )
        else:
            st.metric("US Total Industry (TCU)", "—")
            st.caption("FRED G.17 unavailable")

    with k5:
        if (
            not us_stats.empty
            and "CAPUTLB5610CS" in us_stats.index
            and "CAPUTLB5640CS" in us_stats.index
        ):
            crude_v = float(us_stats.loc["CAPUTLB5610CS", "latest_val"])
            fin_v = float(us_stats.loc["CAPUTLB5640CS", "latest_val"])
            spread_pp = crude_v - fin_v
            st.metric("Upstream vs. Finished Spread", f"{spread_pp:+.1f} pp")
            st.caption(f"US Crude {crude_v:.1f}% vs. Finished {fin_v:.1f}%")
        else:
            st.metric("Upstream vs. Finished Spread", "—")
            st.caption("Stage-of-process unavailable")

    st.divider()

    # -----------------------------------------------------------------------
    # Four Sub-Tabs (no leading icons)
    # -----------------------------------------------------------------------
    tab_eu, tab_rank, tab_us, tab_cap = st.tabs(
        [
            "European & Transatlantic Comparison",
            "Cross-Country Ranking & Slack Heatmap",
            "US Industrial Sectors & Stage of Process (Fed G.17)",
            "Output vs. Physical Capacity & Raw Data",
        ]
    )

    # =======================================================================
    # SUB-TAB 1: European & Transatlantic Comparison
    # =======================================================================
    with tab_eu:
        if not eu_df.empty:
            avail_geos = [g for g in supported if g in eu_df.columns]
            default_compare = list(
                dict.fromkeys(
                    [eff_focus]
                    + [g for g in selected_geos if g in avail_geos][:5]
                    + [g for g in ("DE", "FR", "IT", "ES", "US") if g in avail_geos]
                )
            )[:7]

            chosen_geos = st.multiselect(
                "Countries / Areas to Compare (FRED Manufacturing Capacity Utilisation, %)",
                options=avail_geos,
                default=default_compare,
                format_func=geo_display_name,
                key="cap_eu_compare_geos",
            )

            eu_win = eu_df.loc[(eu_df.index >= start_ts) & (eu_df.index <= end_ts)]

            # Chart 1A: Multi-country Manufacturing Capacity Utilisation (%)
            fig_1a = go.Figure()
            for idx_c, g in enumerate(chosen_geos):
                if g not in eu_win.columns:
                    continue
                s = eu_win[g].dropna()
                if s.empty:
                    continue
                is_focus = g == eff_focus
                clr = "#1B2330" if is_focus else _COUNTRY_PALETTE[idx_c % len(_COUNTRY_PALETTE)]
                fig_1a.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines+markers" if len(s) <= 45 else "lines",
                        name=f"{geo_display_name(g)} ({FRED_EU_CAPUT_MAP[g]})",
                        line=dict(color=clr, width=2.8 if is_focus else 2.0),
                        marker=dict(size=5),
                        hovertemplate=f"<b>{geo_display_name(g)}</b>: %{{y:.1f}}%<extra></extra>",
                    )
                )

            if eff_focus in eu_stats.index:
                f_mean = float(eu_stats.loc[eff_focus, "norm_mean"])
                fig_1a.add_hline(
                    y=f_mean,
                    line_dash="dot",
                    line_color="rgba(120, 120, 120, 0.7)",
                    line_width=1.3,
                    annotation_text=f"{eff_focus} {norm_short} ({f_mean:.1f}%)",
                    annotation_position="top left",
                    annotation=dict(yshift=6, font=dict(size=11)),
                )

            fig_1a.update_layout(
                title="Manufacturing Capacity Utilisation Across Europe & US (% of Capacity, SA)",
                yaxis_title="Capacity Utilisation (%)",
                hovermode="x unified",
                height=440,
                margin=dict(l=55, r=20, t=55, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig_1a,
                info=(
                    "**Why Capacity Utilisation Matters for Inflation & Investment**\n\n"
                    "- **Kaleckian / Post-Keynesian link:** Below ~80–82% utilisation, firms typically have elastic spare capacity and absorb demand shifts through higher output volume rather than markup hikes. Above ~83–85%, marginal costs steepen and bottleneck pricing power emerges.\n"
                    "- **Accelerator effect:** Business fixed investment (`GFCF`) responds strongly when utilisation rises sustainably above its historical norm.\n"
                    "- **Cross-country note:** European series (`BSCURT02*Q160S`) come from harmonised DG ECFIN quarterly plant surveys reported via OECD/FRED; US (`CAPUTLB50001SQ`) is the Federal Reserve's output-to-installed-capacity ratio."
                ),
            )

            # Chart 1B: Slack / Bottleneck Gap vs. Historical Norm (pp)
            gaps_full, norm_means = compute_gap_timeseries(eu_df, norm_start="1995-01-01", norm_end=norm_end)
            gaps_win = gaps_full.loc[(gaps_full.index >= start_ts) & (gaps_full.index <= end_ts)]

            fig_1b = go.Figure()
            for idx_c, g in enumerate(chosen_geos):
                if g not in gaps_win.columns:
                    continue
                s = gaps_win[g].dropna()
                if s.empty:
                    continue
                is_focus = g == eff_focus
                clr = "#1B2330" if is_focus else _COUNTRY_PALETTE[idx_c % len(_COUNTRY_PALETTE)]
                fig_1b.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name=f"{geo_display_name(g)} (norm {norm_means.get(g, 0.0):.1f}%)",
                        line=dict(color=clr, width=2.6 if is_focus else 1.9),
                        hovertemplate=f"<b>{geo_display_name(g)}</b>: %{{y:+.1f}} pp vs. norm<extra></extra>",
                    )
                )
            fig_1b.add_hline(y=0.0, line_color="#64748B", line_width=1.3)
            fig_1b.update_layout(
                title=f"Industrial Slack / Overheating Gap vs. {norm_choice} (Percentage Points)",
                yaxis_title=f"Deviation from {norm_short} (pp)",
                hovermode="x unified",
                height=410,
                margin=dict(l=55, r=20, t=55, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig_1b,
                info=(
                    "**Why Demeaning by Each Country's Historical Norm Helps**\n\n"
                    "- Structural normal utilisation differs across countries (e.g. Austria and Sweden average ~83–85%, whereas Italy and Greece average ~74–77% due to sector mix and shift patterns).\n"
                    "- Subtracting each country's own `1995–2019` pre-pandemic average puts all economies on a common **cyclical slack (< 0 pp)** vs. **overheating bottleneck (> 0 pp)** scale."
                ),
            )
            if "EA" in chosen_geos and not eu_stats.empty and "EA" in eu_stats.index:
                st.caption(
                    f"Note: FRED's aggregate Euro Area series (`BSCURT02EZQ160S`) currently updates through "
                    f"`{eu_stats.loc['EA', 'latest_quarter']}`, whereas individual member states (`DE`, `FR`, `IT`, `ES`, etc.) "
                    "are updated through the latest quarter."
                )
        else:
            st.info("FRED European capacity utilisation data is currently unavailable.")

    # =======================================================================
    # SUB-TAB 2: Cross-Country Ranking & Slack Heatmap
    # =======================================================================
    with tab_rank:
        if not eu_stats.empty and not eu_df.empty:
            rank_metric = st.radio(
                "Ranking Metric",
                options=[
                    f"Slack / Overheating Gap vs. {norm_short} (pp)",
                    "Outright Capacity Utilisation Level (%)",
                ],
                index=0,
                horizontal=True,
                key="cap_rank_metric",
            )
            use_gap_rank = rank_metric.startswith("Slack")
            col_key = "gap_vs_norm_pp" if use_gap_rank else "latest_val"

            r_df = eu_stats.copy()
            r_df["geo_name"] = [
                f"{geo_display_name(c)} ({r_df.loc[c, 'latest_quarter']})" for c in r_df.index
            ]
            r_df = r_df.sort_values(col_key, ascending=True)

            if use_gap_rank:
                colors = [
                    EUROSTAT_ORANGE if v >= 1.5 else (EUROSTAT_BLUE if v <= -1.5 else EUROSTAT_TEAL)
                    for v in r_df[col_key]
                ]
            else:
                colors = [
                    EUROSTAT_GOLD if c in (eff_focus, "EA", "US") else EUROSTAT_BLUE
                    for c in r_df.index
                ]

            fig_rk = go.Figure(
                go.Bar(
                    x=r_df[col_key],
                    y=r_df["geo_name"],
                    orientation="h",
                    marker_color=colors,
                    text=[
                        f"{v:+.1f} pp" if use_gap_rank else f"{v:.1f}%"
                        for v in r_df[col_key]
                    ],
                    textposition="outside",
                    customdata=r_df[["latest_val", "norm_mean", "gap_vs_norm_pp", "percentile"]],
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Latest CU: %{customdata[0]:.1f}%<br>"
                        f"Norm ({norm_short}): %{{customdata[1]:.1f}}%<br>"
                        "Gap: %{customdata[2]:+.1f} pp (%{customdata[3]:.0f}th historical pct)<extra></extra>"
                    ),
                )
            )
            if use_gap_rank:
                fig_rk.add_vline(x=0.0, line_color="#64748B", line_width=1.2)
            fig_rk.update_layout(
                title=f"Cross-Country Manufacturing Capacity Utilisation — {rank_metric}",
                xaxis_title="Gap vs. Historical Norm (pp)" if use_gap_rank else "Capacity Utilisation (%)",
                height=max(440, len(r_df) * 26 + 90),
                margin=dict(l=20, r=60, t=50, b=40),
            )
            show_chart(
                fig_rk,
                info=(
                    "**How to Read the Cross-Country Slack Ranking**\n\n"
                    "- **Blue bars (`≤ −1.5 pp`):** Significant spare manufacturing capacity — disinflationary goods pressure and weak near-term capex incentives.\n"
                    "- **Teal bars (`−1.5` to `+1.5 pp`):** Operating near normal historical utilisation.\n"
                    "- **Orange bars (`≥ +1.5 pp`):** Tight capacity / physical bottlenecks where demand increases translate quickly into delivery delays and wider markups."
                ),
            )

            st.divider()

            # Country x Quarter Heatmap
            eu_hm = eu_df.loc[(eu_df.index >= start_ts) & (eu_df.index <= end_ts)].copy()
            if not eu_hm.empty:
                q_labels = date_to_quarter_str(eu_hm.index)
                eu_hm.index = q_labels
                eu_hm = eu_hm.groupby(level=0).mean()
                # Order rows from highest to lowest latest utilisation
                ordered_codes = [c for c in r_df.index[::-1] if c in eu_hm.columns]
                z_mat = eu_hm[ordered_codes].T
                y_names = [geo_display_name(c) for c in ordered_codes]

                fig_hm = go.Figure(
                    go.Heatmap(
                        z=z_mat.values,
                        x=list(z_mat.columns),
                        y=y_names,
                        colorscale="RdYlBu_r",
                        zmid=80.0,
                        colorbar=dict(title="CU (%)"),
                        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1f}%<extra></extra>",
                    )
                )
                fig_hm.update_layout(
                    title="Country × Quarter Manufacturing Capacity Utilisation Heatmap (%)",
                    xaxis=dict(automargin=True, tickangle=-45),
                    height=max(440, len(ordered_codes) * 25 + 110),
                    margin=dict(l=20, r=20, t=50, b=65),
                )
                show_chart(
                    fig_hm,
                    info=(
                        "**Synchronized Industrial Cycles in the Heatmap**\n\n"
                        "- Centered at `80%`: warm red/orange cells indicate tight capacity (`>82%`), while cool blue cells highlight industrial slumps (e.g. `2020-Q2` lockdowns and the `2023–2026` European energy-intensive manufacturing downturn)."
                    ),
                )
        else:
            st.info("Cross-country FRED capacity utilisation data is unavailable.")

    # =======================================================================
    # SUB-TAB 3: US Industrial Sectors & Stage of Process (Fed G.17)
    # =======================================================================
    with tab_us:
        if not us_df.empty:
            us_win = us_df.loc[(us_df.index >= start_ts) & (us_df.index <= end_ts)]

            # Chart 3A: Broad Industrial Aggregates (TCU, Manufacturing, Mining, Utilities)
            fig_3a = go.Figure()
            broad_styles = [
                ("TCU", "#1B2330", 2.6, "solid"),
                ("MCUMFN", "#2563EB", 2.2, "solid"),
                ("CAPUTLG21S", "#D96B27", 2.0, "solid"),
                ("CAPUTLG2211A2S", "#10B981", 1.9, "dot"),
            ]
            for sid, clr, w_px, dsh in broad_styles:
                if sid in us_win.columns and us_win[sid].notna().any():
                    s = us_win[sid].dropna()
                    fig_3a.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name=f"{FRED_US_G17_BROAD[sid]} ({sid})",
                            line=dict(color=clr, width=w_px, dash=dsh),
                        )
                    )
            if "TCU" in us_stats.index:
                tcu_norm = float(us_stats.loc["TCU", "norm_mean"])
                fig_3a.add_hline(
                    y=tcu_norm,
                    line_dash="dot",
                    line_color="rgba(120, 120, 120, 0.65)",
                    line_width=1.2,
                    annotation_text=f"TCU {norm_short} ({tcu_norm:.1f}%)",
                    annotation_position="top left",
                    annotation=dict(yshift=6, font=dict(size=11)),
                )
            fig_3a.update_layout(
                title="US Industrial Capacity Utilisation by Major Sector (Fed G.17, Monthly SA, %)",
                yaxis_title="Capacity Utilisation (%)",
                hovermode="x unified",
                height=420,
                margin=dict(l=55, r=20, t=55, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig_3a,
                info=(
                    "**Decomposing US Total Industry (`TCU`)**\n\n"
                    "- **Manufacturing (`MCUMFN`)** accounts for ~75% of US industrial value added.\n"
                    "- **Mining (`CAPUTLG21S`)** is heavily driven by shale oil & gas drilling responsiveness to Brent/WTI prices.\n"
                    "- **Utilities (`CAPUTLG2211A2S`)** trends structurally lower as renewable generation (solar/wind, which has lower average capacity factors than baseload thermal plants) expands its share of the grid."
                ),
            )

            # Chart 3B: Supply-Chain Stage-of-Process Pipeline (Crude -> Primary/Semi -> Finished)
            fig_3b = go.Figure()
            stage_styles = [
                ("CAPUTLB5610CS", "#EF4444", 2.4),  # Crude (Upstream)
                ("CAPUTLB562A3CS", "#F59E0B", 2.2),  # Primary & Semifinished
                ("CAPUTLB5640CS", "#2563EB", 2.4),   # Finished (Downstream)
            ]
            for sid, clr, w_px in stage_styles:
                if sid in us_win.columns and us_win[sid].notna().any():
                    s = us_win[sid].dropna()
                    fig_3b.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name=f"{FRED_US_G17_STAGE[sid]} ({sid})",
                            line=dict(color=clr, width=w_px),
                        )
                    )
            fig_3b.update_layout(
                title="Supply-Chain Bottleneck Pipeline: Capacity Utilisation by Stage of Process (%)",
                yaxis_title="Capacity Utilisation (%)",
                hovermode="x unified",
                height=410,
                margin=dict(l=55, r=20, t=55, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            show_chart(
                fig_3b,
                info=(
                    "**Link to Sellers' Inflation & Supply-Chain Bottlenecks**\n\n"
                    "- In **Weber & Wasner (2023)**, supply-side inflation impulses originate when **upstream Crude & Primary stages** hit tight physical capacity limits (`>85%`) while downstream Finished-goods industries still have slack.\n"
                    "- Upstream bottlenecks create systemically significant price spikes in energy, metals, and basic chemicals that propagate downstream via intermediate input costs (`P2`)."
                ),
            )

            # Chart 3C: Manufacturing Sub-Sectors (Latest vs. Historical Norm + Trend)
            sub_ids = [s for s in FRED_US_G17_SUBSECTORS if s in us_stats.index]
            if sub_ids:
                sub_st = us_stats.loc[sub_ids].copy()
                sub_st["label"] = [FRED_US_G17_SUBSECTORS[s] for s in sub_st.index]
                sub_st = sub_st.sort_values("latest_val", ascending=True)

                c_left, c_right = st.columns([1.15, 1.35])
                with c_left:
                    fig_3c_bar = go.Figure()
                    fig_3c_bar.add_trace(
                        go.Bar(
                            x=sub_st["latest_val"],
                            y=sub_st["label"],
                            orientation="h",
                            name="Latest (%)",
                            marker_color=EUROSTAT_BLUE,
                            text=[f"{v:.1f}%" for v in sub_st["latest_val"]],
                            textposition="outside",
                        )
                    )
                    fig_3c_bar.add_trace(
                        go.Scatter(
                            x=sub_st["norm_mean"],
                            y=sub_st["label"],
                            mode="markers",
                            name=f"Historical Norm ({norm_short})",
                            marker=dict(color=EUROSTAT_ORANGE, size=11, symbol="diamond"),
                        )
                    )
                    fig_3c_bar.update_layout(
                        title="Key Manufacturing Sub-Sectors: Latest vs. Norm",
                        xaxis_title="Capacity Utilisation (%)",
                        height=400,
                        margin=dict(l=10, r=50, t=55, b=40),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    )
                    show_chart(
                        fig_3c_bar,
                        info=(
                            "**Reading Sub-Sector Bottlenecks**\n\n"
                            "- **Refineries (`CAPUTLG324S`)** structurally run at ~85–90%+ utilisation, so even small outages cause sharp crack-spread spikes in diesel and jet fuel.\n"
                            "- Compare each blue bar against its orange diamond (`1995–2019` norm) to distinguish structurally high-utilisation industries from cyclically overheated ones."
                        ),
                    )

                with c_right:
                    fig_3c_ts = go.Figure()
                    for idx_s, sid in enumerate(sub_ids):
                        s = us_win[sid].dropna()
                        if not s.empty:
                            fig_3c_ts.add_trace(
                                go.Scatter(
                                    x=s.index,
                                    y=s.values,
                                    mode="lines",
                                    name=FRED_US_G17_SUBSECTORS[sid],
                                    line=dict(
                                        color=_COUNTRY_PALETTE[idx_s % len(_COUNTRY_PALETTE)],
                                        width=1.9,
                                    ),
                                )
                            )
                    fig_3c_ts.update_layout(
                        title="Manufacturing Sub-Sector Utilisation Trends (%)",
                        yaxis_title="Capacity Utilisation (%)",
                        hovermode="x unified",
                        height=400,
                        margin=dict(l=45, r=15, t=55, b=40),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
                    )
                    show_chart(
                        fig_3c_ts,
                        info=(
                            "**Sub-Sector Cyclical Dispersion**\n\n"
                            "- Notice how **Motor Vehicles (`CAPUTLG3361T3S`)** collapsed near 0–20% during `2020-Q2` plant shutdowns and lagged during the 2021–22 semiconductor shortage while **Tech/Electronics (`CAPUTLG334S`)** and **Chemicals (`CAPUTLG325S`)** surged."
                        ),
                    )
        else:
            st.info("FRED US G.17 industrial capacity utilisation series are unavailable.")

    # =======================================================================
    # SUB-TAB 4: Output vs. Physical Capacity & Raw Data
    # =======================================================================
    with tab_cap:
        if not us_df.empty and {"INDPRO", "CAPB50001S"}.issubset(us_df.columns):
            base_anchor = st.radio(
                "Rebasing Anchor Date (= 100)",
                options=["Pre-Pandemic (2019-12)", "Start of Display Window"],
                index=0,
                horizontal=True,
                key="cap_decomp_base",
            )
            anchor_str = "2019-12-01" if base_anchor.startswith("Pre-Pandemic") else start_ts.strftime("%Y-%m-%d")
            cap_panel = compute_output_vs_capacity_panel(
                indpro=us_df["INDPRO"],
                capacity=us_df["CAPB50001S"],
                tcu=us_df.get("TCU"),
                base_date=anchor_str,
            )
            cp_win = cap_panel.loc[(cap_panel.index >= start_ts) & (cap_panel.index <= end_ts)]

            if not cp_win.empty:
                fig_4 = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.11,
                    row_heights=[0.60, 0.40],
                    subplot_titles=(
                        f"Industrial Output (INDPRO) vs. Installed Physical Capacity (CAPB50001S) — Index ({anchor_str[:7]} = 100)",
                        "Annual Growth of Physical Productive Capacity vs. Output (YoY %)",
                    ),
                )
                fig_4.add_trace(
                    go.Scatter(
                        x=cp_win.index,
                        y=cp_win["indpro_idx"],
                        mode="lines",
                        name="Industrial Production (INDPRO)",
                        line=dict(color=EUROSTAT_BLUE, width=2.4),
                    ),
                    row=1,
                    col=1,
                )
                fig_4.add_trace(
                    go.Scatter(
                        x=cp_win.index,
                        y=cp_win["capacity_idx"],
                        mode="lines",
                        name="Installed Physical Capacity (CAPB50001S)",
                        line=dict(color=EUROSTAT_ORANGE, width=2.6, dash="dash"),
                    ),
                    row=1,
                    col=1,
                )
                fig_4.add_hline(y=100.0, line_dash="dot", line_color="#94A3B8", line_width=1, row=1, col=1)

                fig_4.add_trace(
                    go.Scatter(
                        x=cp_win.index,
                        y=cp_win["capacity_yoy_pct"],
                        mode="lines",
                        name="Physical Capacity Growth (YoY %)",
                        line=dict(color=EUROSTAT_ORANGE, width=2.2),
                    ),
                    row=2,
                    col=1,
                )
                fig_4.add_trace(
                    go.Scatter(
                        x=cp_win.index,
                        y=cp_win["indpro_yoy_pct"],
                        mode="lines",
                        name="Industrial Output Growth (YoY %)",
                        line=dict(color=EUROSTAT_BLUE, width=1.6, dash="dot"),
                    ),
                    row=2,
                    col=1,
                )
                fig_4.add_hline(y=0.0, line_color="#64748B", line_width=1, row=2, col=1)
                fig_4.update_yaxes(title_text="Index (= 100)", row=1, col=1)
                fig_4.update_yaxes(title_text="YoY (%)", row=2, col=1)
                fig_4.update_layout(
                    hovermode="x unified",
                    height=560,
                    margin=dict(l=55, r=20, t=60, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
                )
                show_chart(
                    fig_4,
                    info=(
                        "**Numerator vs. Denominator of Capacity Utilisation (`TCU = INDPRO / Capacity`)**\n\n"
                        "- Capacity utilisation can rise either because **demand/output surges** (`INDPRO` jumps) *or* because **installed physical capacity stagnates/shrinks** (`CAPB50001S` flattens after years of weak capex or plant closures).\n"
                        "- Switching to **Full History (since 1995)** reveals how US physical capacity expanded at ~4–6%/yr during the late-1990s investment boom vs. ~0–1.5%/yr after 2010."
                    ),
                )

        # Collapsible Audit & CSV Export Drawer
        with st.expander("Data Sources, FRED Series IDs & CSV Export", expanded=False):
            audit_df = pd.DataFrame([res_eu.audit_row(), res_us.audit_row()])
            st.dataframe(audit_df, width="stretch", hide_index=True)

            codebook_rows = [
                {"Category": "Europe & US Quarterly Mfg", "Code / Geo": g, "FRED Series ID": sid, "Description": f"{geo_display_name(g)} Manufacturing Capacity Utilisation (%, SA)"}
                for g, sid in FRED_EU_CAPUT_MAP.items()
            ] + [
                {"Category": "US Fed G.17 Monthly", "Code / Geo": sid, "FRED Series ID": sid, "Description": desc}
                for sid, desc in ALL_US_G17_SERIES.items()
            ]
            st.dataframe(pd.DataFrame(codebook_rows), width="stretch", hide_index=True)

            dl1, dl2 = st.columns(2)
            with dl1:
                if not eu_df.empty:
                    st.download_button(
                        "Download Cross-Country Capacity Utilisation (CSV)",
                        data=eu_df.to_csv().encode("utf-8"),
                        file_name="fred_eu_us_capacity_utilisation.csv",
                        mime="text/csv",
                        width="stretch",
                    )
            with dl2:
                if not us_df.empty:
                    st.download_button(
                        "Download US Fed G.17 Capacity & Stage-of-Process (CSV)",
                        data=us_df.to_csv().encode("utf-8"),
                        file_name="fred_us_g17_capacity_utilisation.csv",
                        mime="text/csv",
                        width="stretch",
                    )
