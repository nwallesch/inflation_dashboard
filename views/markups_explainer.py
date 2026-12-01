"""Comprehensive Theory, Data & Calculations Explainer for Markups & Sellers' Inflation.

Renders an academic-grade methodological reference page inside the
"Markups & Sellers' Inflation" section, including a live numerical walkthrough
populated from the user's currently selected Eurostat country and period.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from kalecki_markups import BASELINE_AVG_2015_2019, BASELINE_AVG_YEARS, SYSTEMIC_SECTORS


def render_markups_explainer(
    selected_geo: str,
    geo_label: str,
    unit_used: str,
    base_selection: int | str,
    end_year: int,
    s11_cf: pd.DataFrame,
    a64_markups: pd.DataFrame,
) -> None:
    """Render the full Theory, Data & Calculations Explainer page."""
    st.markdown(
        """
        ## Guide to Kaleckian Markups & Sellers' Inflation

        This page documents the **economic theory**, **Eurostat ESA 2010 national-accounts data**,
        **exact algebraic & computational formulas**, **sectoral aggregation rules**, and
        **methodological caveats** behind every metric and chart in the *Markups & Sellers' Inflation* section.

        ---

        ### Table of Contents
        1. **Motivation: Why Profit Shares $\\neq$ Markups**
        2. **Theoretical Framework: Kalecki, Cost-Plus Pricing & Sellers' Inflation**
        3. **Eurostat Data Sources & ESA 2010 Accounting Architecture**
        4. **Step-by-Step Mathematical & Computational Formulas**
        5. **Live Worked Numerical Walkthrough** *(using your currently selected country & period)*
        6. **Methodological Caveats & Comparison to Alternative Approaches**
        7. **References & Further Reading**
        """
    )

    st.divider()

    # =========================================================================
    # SECTION 1: MOTIVATION
    # =========================================================================
    st.markdown(
        """
        ## 1. Motivation: Why Profit Shares $\\neq$ Markups

        Following the COVID-19 reopening bottlenecks (`2021`) and the European energy price shock (`2022–2023`),
        corporate profit shares in value added rose markedly across the Euro Area. Two competing interpretations
        emerged in macroeconomic and policy debates:

        * **The "Sellers' Inflation" / Profit-Led View** *(Weber & Wasner 2023; Nikiforos, Grothe & Weber 2024)*:
          Supply-chain bottlenecks and salient input shocks gave firms with market power temporary coordination
          cover to protect or expand margins, turning upstream cost impulses into broader domestic inflation.
        * **The Constant-Markup Pass-Through Critique** *(Lavoie 2023; Colonna, Torrini & Viviano 2023)*:
          In an economy where firms use **intermediate inputs** (energy, raw materials, logistics) alongside labour,
          **a rising profit share in value added does not automatically imply a higher percentage markup**. Even if
          every firm holds its percentage markup over unit costs strictly constant, a surge in intermediate input
          costs relative to wages mechanically raises capital's share of value added.

        To evaluate both claims rigorously rather than conflating profit shares with markups, this dashboard:
        1. Measures **gross-output Kaleckian markups ($m$)** explicitly incorporating intermediate consumption (`P2`),
        2. Applies an **exact constant-markup counterfactual** to separate **cost-ratio pass-through ($\\Delta h_{\\text{cost}}$)**
           from **pure markup expansion/compression ($\\Delta h_{\\text{markup}}$)**, and
        3. Pairs the pure **Non-Financial Corporate sector (`S11`)** with **64 detailed NACE industries (`A*64`)**
           so aggregate composition effects do not hide upstream bottleneck windfalls.
        """
    )

    st.divider()

    # =========================================================================
    # SECTION 2: THEORETICAL FRAMEWORK
    # =========================================================================
    st.markdown(
        """
        ## 2. Theoretical Framework: Kalecki, Cost-Plus Pricing & Sellers' Inflation

        ### 2.1 Kaleckian Cost-Plus Pricing & the Degree of Monopoly
        In Post-Keynesian / Kaleckian pricing theory *(Kalecki 1954, Ch. 1–2; Lavoie 2022, Ch. 3; Hein 2014, Ch. 5)*,
        firms operating in imperfectly competitive industrial and service markets set unit price $p$ as a percentage
        markup $m > 0$ over **unit prime (direct) production costs**—unit labour costs plus unit intermediate/material costs:

        $$p = (1 + m)\\,(w\\,\\ell + p_M\\,a_M) = (1 + m)\\,\\text{UC}$$

        where:
        * $w$ = nominal compensation per unit of labour, and $\\ell = L / Q$ = labour input per unit of real gross output $Q$ (so $w\\ell$ is unit labour cost in gross output),
        * $p_M$ = price index of intermediate inputs (energy, raw materials, purchased components & services), and $a_M = M / Q$ = real intermediate input per unit of gross output (so $p_M a_M$ is unit intermediate cost),
        * $m$ = the **Kaleckian percentage markup** over direct unit costs, reflecting Kalecki's *degree of monopoly* (market concentration, barriers to entry, price leadership, overhead obligations, and relative bargaining power of trade unions).

        Multiplying both sides by real gross output $Q$ yields nominal gross output ($P1 = p\\cdot Q$) decomposed into
        nominal labour cost ($W = wL \\equiv D1$), nominal intermediate consumption ($M = p_M M_{\\text{real}} \\equiv P2$),
        and gross operating profits ($\\Pi \\equiv B2G$):

        $$P1 = (1 + m)(W + M) = W + M + \\Pi \\quad\\Longrightarrow\\quad \\Pi = m\\,(W + M) \\quad\\Longrightarrow\\quad m = \\frac{\\Pi}{W + M}$$

        > **Relation to mainstream IO markup notation:** Industrial organization papers *(e.g., De Loecker, Eeckhout & Unger 2020)*
        > typically report the **price-to-cost ratio** $\\mu = p / \\text{UC} = 1 + m$ (so $\\mu = 1.19$ corresponds to
        > $m = 19\\%$), while the **Lerner index** of market power is $L = \\frac{p - \\text{UC}}{p} = \\frac{m}{1 + m}$.

        ---

        ### 2.2 Exact Derivation of the Profit Share ($h$) as a Function of $m$ and $j$
        Domestic income generated within the firm or sector—**Gross Value Added at factor cost** ($Y_{\\text{fc}}$)—equals
        gross output minus intermediate purchases ($Y_{\\text{fc}} = W + \\Pi$). The **profit share in factor-cost value added** ($h$) is:

        $$h \\equiv \\frac{\\Pi}{W + \\Pi} = \\frac{m\\,(W + M)}{W + m\\,(W + M)}$$

        Define the **intermediate-to-labour cost ratio**:

        $$j \\equiv \\frac{M}{W} = \\frac{p_M\\,a_M}{w\\,\\ell}$$

        Dividing numerator and denominator of $h$ by the wage bill $W$ yields the **fundamental Kaleckian distribution identity**:

        $$h(m, j) = \\frac{m\\,(1 + j)}{1 + m\\,(1 + j)}$$

        Taking partial derivatives with respect to $m$ and $j$:

        $$\\frac{\\partial h}{\\partial m} = \\frac{1 + j}{\\big[1 + m(1 + j)\\big]^2} > 0, \\qquad \\frac{\\partial h}{\\partial j} = \\frac{m}{\\big[1 + m(1 + j)\\big]^2} > 0$$

        **Key Theoretical Insight:** Because $\\partial h / \\partial j > 0$ whenever $m > 0$, **the profit share $h$ rises
        mechanically whenever intermediate input costs outpace nominal wages ($j \\uparrow$), even if the percentage
        markup $m$ is completely unchanged.** Intuitively, marking up a larger nominal energy/materials bill by a fixed
        $m\\%$ generates additional nominal euros of profit ($m \\cdot \\Delta M$), whereas nominal wages $W$ do not rise
        automatically unless workers win compensatory wage increases.

        ---

        ### 2.3 Sellers' Inflation: Impulse, Propagation & Conflict *(Weber & Wasner 2023)*
        Weber & Wasner (2023) embed markup pricing into a dynamic three-stage inflation process:
        1. **Impulse Stage (Upstream Bottlenecks):** Supply constraints or commodity shocks hit *systemically significant
           upstream sectors*—fossil extraction (`B`), refining (`C19`), chemicals (`C20`), metals (`C24`), utilities (`D35`),
           and maritime/freight logistics (`H49`–`H52`)—causing sharp spikes in spot prices and windfall markups.
        2. **Propagation & Amplification Stage:** Downstream firms face higher purchased input bills (`P2`). Publicly known
           cost shocks solve the oligopolistic coordination problem: firms can hike prices simultaneously without fearing
           market-share loss to competitors. Passing input shocks through at a constant percentage markup $m$ *already*
           increases unit euro profits and shifts the profit share up ($\\Delta h_{\\text{cost}} > 0$); hiking prices *beyond*
           cost increases—or keeping prices sticky when input costs subsequently fall (**"rockets and feathers"**)—expands
           markups further ($\\Delta h_{\\text{markup}} > 0$).
        3. **Conflict Stage:** Workers seek to restore eroded real wages, raising `D1` (lowering $j$) and either compressing
           markups back toward baseline or triggering further price-wage conflict.

        ---

        ### 2.4 How to Interpret the Constant-$m$ Benchmark: Two Views in the Literature
        * **Positive / Diagnostic Interpretation** *(Colonna, Torrini & Viviano 2023; Lavoie 2023)*:
          Comparing actual $h_t$ against the constant-$m$ counterfactual $h(m_0, j_t)$ tests whether firms changed their
          pricing rule relative to total direct costs. If $h_t \\approx h(m_0, j_t)$, firms maintained historical cost-plus
          pricing rules rather than widening percentage margins.
        * **Distributional / Normative Interpretation** *(Nikiforos, Grothe & Weber 2024; Weber & Wasner 2023)*:
          A constant gross-output percentage markup $m$ is **not distributionally neutral** during an imported energy shock:
          it means firms earn a percentage profit return *on top of dearer imported energy*, insulating real profits while
          shifting 100% of the economy's terms-of-trade loss onto real wages. By contrast, if firms only passed exogenous
          energy costs through *one-for-one in euro terms* (constant unit profit $\\Pi/Q$, so $m$ falls as $j$ rises),
          the profit share $h$ would not surge.
        """
    )

    st.divider()

    # =========================================================================
    # SECTION 3: EUROSTAT DATA ARCHITECTURE
    # =========================================================================
    st.markdown(
        """
        ## 3. Eurostat Data Sources & ESA 2010 Accounting Architecture

        All data are fetched live from the **Eurostat Dissemination Statistics API v1.0** (JSON-stat 2.0 format) across
        three annual **ESA 2010** National Accounts datasets (`1995–latest`):

        | Dataset Code | Official Eurostat Title | Role in Calculations | Key Filters & Variables Pulled |
        | :--- | :--- | :--- | :--- |
        | **`nasa_10_nf_tr`** | Non-financial transactions — annual sector accounts | Pure **Corporate (`S11`)** headline markup, profit share & counterfactual | `sector="S11"`, `P1` (`RECV`), `P2` (`PAID`), `D1` (`PAID`), `B1G`, `B2A3G` (`≡ B2G`), `D29` (`PAID`), `D39` (`RECV`) |
        | **`nama_10_a64`** | Gross value added and income by detailed industry (NACE Rev. 2 `A*64`) | Economy-wide (`TOTAL`, `ex-L68`, `Market Economy`) & **64-industry** markups + identity audit | All 96 NACE codes (64 leaves + 32 aggregates); `P1`, `P2`, `B1G`, `D1`, `B2A3N`, `P51C`, `D29X39` |
        | **`nama_10_a64_e`** | Employment by detailed industry (NACE Rev. 2 `A*64`) | Self-employment wage imputation (`EMP_DC / SAL_DC`) & employee-share flags | `unit="THS_PER"` (thousand persons, domestic concept): `EMP_DC` (total employment), `SAL_DC` (employees) |

        ---

        ### 3.1 Critical Schema Details & How the Code Handles Them

        1. **ESA 2010 Generation of Income Identity & Production Taxes/Subsidies (`D29X39`):**
           In ESA 2010, Gross Output at basic prices (`P1`) and Gross Value Added at basic prices (`B1G`) satisfy:
           $$P1 = P2 + B1G, \\qquad B1G = D1 + B2A3G + \\underbrace{(D29 - D39)}_{D29X39}$$
           where `D29` = *Other taxes on production* (e.g., payroll/property/pollution taxes independent of output volume)
           and `D39` = *Other subsidies on production* (which surged during `2020–2023` due to COVID *Kurzarbeit*/job-retention
           schemes and corporate energy subsidies). Consequently, factor-cost value added is $D1 + B2A3G = B1G - D29X39$.

        2. **Deriving `B2A3G` in `nama_10_a64`:**
           Eurostat's `nama_10_a64` does **not** publish `B2A3G` (Gross operating surplus & mixed income) as a direct `na_item`.
           Instead, it publishes **Net** operating surplus & mixed income (`B2A3N`) and **Consumption of fixed capital** (`P51C`, depreciation).
           Our calculation engine derives `B2A3G` in strict priority order:
           * **Primary:** $B2A3G = B2A3N + P51C$ (independent of `P1`, `P2`, `D1`, and `D29X39`, allowing a genuine independent accounting residual check!).
           * **Fallback:** $B2A3G = B1G - D1 - D29X39$ only on cells where `B2A3N` or `P51C` is missing.

        3. **Why Non-Financial Corporations (`S11`) Are Free of Mixed Income:**
           In household unincorporated enterprises (`S14`), operating surplus and self-employed labour remuneration are merged into
           *Mixed income (`B3G`)*. For incorporated **Non-Financial Corporations (`S11`)**, mixed income is identically zero ($B3G \\equiv 0$),
           so Eurostat's `B2A3G` item for `S11` equals **pure corporate Gross Operating Surplus (`B2G`)** with no self-employment imputation needed.

        4. **Euro Area `S11` Bottom-Up Aggregation (`nasa_10_nf_tr` Coverage Gap):**
           Eurostat publishes `D1` and `B2A3G` on pre-computed `EA21`/`EU27_2020` aggregate rows in `nasa_10_nf_tr`, **but omits `P1` and `P2`**.
           Because `P1`, `P2`, `D1`, and `B2A3G` in `CP_MEUR` are unconsolidated, strictly additive nominal flows across institutional units in ESA 2010,
           our loader queries all constituent member states in `CP_MEUR` and sums them bottom-up (`100%` balanced 20-country panel for `EA20` across `1995–2025`;
           if a member state lacks the latest year—such as Bulgaria `BG` ending in `2022` when `EA21` is selected—it is excluded across the entire
           history so panel-composition jumps never create artificial markup shifts, and logged in the Audit drawer).

        5. **Automatic Currency Unit Selection (`CP_MEUR` vs. `CP_MNAC`):**
           * **Eurozone aggregates & member states** use `CP_MEUR` (current prices, million euro).
           * **Non-Eurozone countries** (`PL`, `SE`, `DK`, `CZ`, `HU`, `RO`, etc.) automatically use `CP_MNAC` (current prices, million units of national currency).
           While single-year ratios cancel out currency units, **multi-year pooled baselines (`2015–2019 Average`)** require `CP_MNAC` so bilateral
           EUR exchange-rate swings between 2015 and 2019 do not reweight individual years!

        6. **Annual Release Lag & `2025` Provisional Coverage:**
           Under the ESA 2010 transmission programme, Eurostat publishes annual sector accounts (`nasa_10_nf_tr`) and high-level `A*10` industry
           aggregates (`TOTAL`, `O-Q`, `K`, `L`, `T`) at **$t + 9$ months**, whereas full 64-industry `A*64` supply-use detail (`C19`, `C20`, `G46`, `H50`, etc.)
           is finalized at **$t + 21$ months**. Thus for the most recent year (`2025`), `S11` and Chart 1 aggregates are complete, while Chart 3
           leaf industries are provisional—automatically detected and flagged by our coverage audit.
        """
    )

    st.divider()

    # =========================================================================
    # SECTION 4: EXACT STEP-BY-STEP CALCULATIONS
    # =========================================================================
    st.markdown(
        """
        ## 4. Step-by-Step Mathematical & Computational Formulas

        ### 4.1 Accounting Identity Audit
        For every country/aggregate, industry $i$, and year $t$, we verify ESA 2010 accounting closure:

        $$\\text{identity\\_residual\\_pct}_{i,t} = \\frac{\\big|P1_{i,t} - (P2_{i,t} + D1_{i,t} + B2A3G_{i,t} + D29X39_{i,t})\\big|}{|P1_{i,t}|}$$

        Any observation with $\\text{identity\\_residual\\_pct}_{i,t} > 0.01$ ($1\\%$) sets `flag_identity_residual = True`
        and is surfaced in the Audit drawer.

        ---

        ### 4.2 Sectoral Markups & Self-Employment Imputation (`nama_10_a64` + `nama_10_a64_e`)
        The calculation engine computes **four** sectoral markup variants for every NACE industry $i$ and year $t$:

        1. **Unadjusted Gross Markup:**
           $$m_{\\text{gross,unadj},i,t} = \\frac{B2A3G_{i,t}}{D1_{i,t} + P2_{i,t}}$$
        2. **Tax-Inclusive Unadjusted Gross Markup** *(including net other production taxes in outlays)*:
           $$m_{\\text{gross,tax},i,t} = \\frac{B2A3G_{i,t}}{D1_{i,t} + P2_{i,t} + D29X39_{i,t}}$$
        3. **Unadjusted Net Markup** *(deducting fixed capital depreciation `P51C` from profits and adding it to costs)*:
           $$m_{\\text{net,unadj},i,t} = \\frac{B2A3N_{i,t}}{D1_{i,t} + P2_{i,t} + P51C_{i,t}}$$
        4. **Self-Employment Adjusted Gross Markup** *(Gollin 2002 industry-specific wage imputation — **default**)*:
           Each self-employed person in industry $i$ ($\\text{EMP\\_DC}_{i,t} - \\text{SAL\\_DC}_{i,t}$) is imputed the
           average annual compensation of salaried employees in **that same industry** ($D1_{i,t} / \\text{SAL\\_DC}_{i,t}$):
           $$s_{\\text{sal},i,t} = \\frac{\\text{SAL\\_DC}_{i,t}}{\\text{EMP\\_DC}_{i,t}}, \\qquad D1_{\\text{adj},i,t} = D1_{i,t}\\cdot\\frac{\\text{EMP\\_DC}_{i,t}}{\\text{SAL\\_DC}_{i,t}}$$
           $$B2G_{\\text{adj},i,t} = B2A3G_{i,t} - \\big(D1_{\\text{adj},i,t} - D1_{i,t}\\big), \\qquad m_{\\text{gross,adj},i,t} = \\frac{B2G_{\\text{adj},i,t}}{D1_{\\text{adj},i,t} + P2_{i,t}}$$

        **Explicit Sectoral Distortion Flags (Never Silently Dropped):**
        * `flag_low_sal_share`: $s_{\\text{sal},i,t} < 0.20$ or $\\text{SAL\\_DC}_{i,t} \\le 0$ (where extrapolating from a tiny salaried minority blows up $D1_{\\text{adj}}$).
        * `flag_neg_b2g_adj`: $B2G_{\\text{adj},i,t} \\le 0$ (occurs in fragmented/family-run sectors like agriculture `A01` or personal services `S95`–`S96` where self-employed proprietors earn less than salaried employees).
        * `flag_real_estate`: `nace_r2` starts with `"L"` (see Section 4.3 below).

        ---

        ### 4.3 Economy-Wide & Market Economy Benchmarks (Chart 1)
        Raw economy-wide `TOTAL` in `nama_10_a64` contains three structural distortions relative to corporate `S11`:
        1. **Real Estate (`L68` / `L`):** Includes **imputed rents of owner-occupied dwellings (`L68A`)**, which ESA 2010 records as
           gross output `P1` and operating surplus `B2A3G` with **zero employees (`D1 = 0`)**—inflating `TOTAL` markups by ~`5–6 pp`.
        2. **Non-Market Public Services (`O-Q`) & Household Employers (`T`):** Government administration (`O84`), education (`P85`),
           and health (`Q86`, `Q87_Q88`) have non-market output valued at production cost by ESA 2010 convention ($B2N = 0$, so
           $B2G = P51C$ depreciation only), artificially dragging economy-wide markups *down* by ~`2–3 pp`.
        3. **Financial & Insurance Activities (`K` / `K64`–`K66`):** Bank output includes FISIM (Financial Intermediation Services
           Indirectly Measured), which behaves differently from industrial/commercial cost-plus pricing during interest-rate cycles.

        To construct clean, non-overlapping benchmarks without double-counting parent and child NACE codes, we subtract disjoint
        sector blocks directly from `TOTAL` on all additive flow and employment variables ($X \\in \\{P1, P2, B1G, D1, B2A3G, B2A3N, P51C, D29X39, \\text{EMP\\_DC}, \\text{SAL\\_DC}\\}$):
        * **`Total Economy ex-L68`:** $X_{\\text{TOTAL}} - X_{L68}$ *(falling back per-year to $X_L$ when `L68` is not yet split out)*.
        * **`Market Economy (ex-L68, O–Q, T)`:** $X_{\\text{TOTAL}} - X_{L68} - X_{O\\text{–}Q} - X_T$ *(falling back to $X_{O84}+X_{P85}+X_{Q86}+X_{Q87\\_Q88}$ if `O-Q` is absent)*.
        * **`Non-Financial Market Economy (ex-L68, O–Q, T, K)`:** Additionally subtracts $X_K$ *(fallback $X_{K64}+X_{K65}+X_{K66}$)*, providing the closest industry-accounts counterpart to institutional sector `S11`.

        ---

        ### 4.4 Constant-Markup Counterfactual & Pooled Baseline Math (Chart 2 & KPIs)
        * **Single-Year Baseline ($t_0$, e.g. `2019`):** Uses $m_{\\text{base}} = m_{t_0}$, $j_{\\text{base}} = j_{t_0}$, $h_{\\text{base}} = h_{t_0}$.
        * **Pooled `2015–2019 Average` Baseline:** Sums nominal flows across $t \\in \\{2015, 2016, 2017, 2018, 2019\\}$ **before** taking ratios:
          $$B2G_{\\text{base}} = \\sum_{t=2015}^{2019} B2G_t, \\qquad D1_{\\text{base}} = \\sum_{t=2015}^{2019} D1_t, \\qquad P2_{\\text{base}} = \\sum_{t=2015}^{2019} P2_t$$
          $$m_{\\text{base}} = \\frac{B2G_{\\text{base}}}{D1_{\\text{base}} + P2_{\\text{base}}}, \\qquad j_{\\text{base}} = \\frac{P2_{\\text{base}}}{D1_{\\text{base}}}, \\qquad h_{\\text{base}} = \\frac{B2G_{\\text{base}}}{D1_{\\text{base}} + B2G_{\\text{base}}}$$
          > *Why pool flows instead of averaging annual markups?* Because $h(m, j) = \\frac{m(1+j)}{1+m(1+j)}$ is strictly concave,
          > Jensen's inequality implies that simple arithmetic averages $\\bar{m}, \\bar{j}, \\bar{h}$ **violate** $\\bar{h} = \\frac{\\bar{m}(1+\\bar{j})}{1+\\bar{m}(1+\\bar{j})}$,
          > creating an artificial discrepancy even inside the baseline! Pooling nominal flows guarantees exact algebraic closure ($< 10^{-15}$).

        For every evaluation year $t$:
        $$h_{\\text{const},m,t} = \\frac{m_{\\text{base}}\\,\\big(1 + j_t\\big)}{1 + m_{\\text{base}}\\,\\big(1 + j_t\\big)}$$
        $$\\underbrace{h_t - h_{\\text{base}}}_{\\Delta h_{\\text{total},t}} \\;=\\; \\underbrace{\\big(h_{\\text{const},m,t} - h_{\\text{base}}\\big)}_{\\Delta h_{\\text{cost\\_ratio},t}} \\;+\\; \\underbrace{\\big(h_t - h_{\\text{const},m,t}\\big)}_{\\Delta h_{\\text{markup},t}}$$

        **Chart 2 Two-Color Crossover Interpolation:** Whenever $g_t = h_t - h_{\\text{const},m,t}$ changes sign between years $t$ and $t+1$ ($g_t \\cdot g_{t+1} < 0$),
        we insert the exact linear root $\\tau = \\frac{|g_t|}{|g_t| + |g_{t+1}|}$, $x_{\\text{cross}} = t + \\tau$, $y_{\\text{cross}} = h_t + \\tau(h_{t+1} - h_t)$,
        so expansion (`Δh_markup > 0`, coral) and compression (`Δh_markup < 0`, teal) polygons meet cleanly with zero overlap.

        ---

        ### 4.5 Sectoral Markup Shifts & Prime-Cost-Weighted Contributions (Chart 3)
        Across the $K$ clean included `A*64` leaf industries:
        * **Raw Markup Shift (percentage points):**
          $$\\Delta m_i = \\big(m_{i,t_1} - m_{i,\\text{base}}\\big) \\times 100$$
        * **Base-Period Prime-Cost Weight** *(computed across all $K$ clean sectors prior to Top/Bottom 15 display slicing)*:
          $$\\omega_{i,\\text{base}} = \\frac{D1_{\\text{eff},i,\\text{base}} + P2_{i,\\text{base}}}{\\sum_{k=1}^{K} \\big(D1_{\\text{eff},k,\\text{base}} + P2_{k,\\text{base}}\\big)}, \\qquad \\sum_{k=1}^{K} \\omega_{k,\\text{base}} = 1$$
        * **Size-Weighted Within-Sector Contribution (percentage points):**
          $$c_i = \\omega_{i,\\text{base}} \\cdot \\Delta m_i$$

        **Relation to Full Shift-Share Aggregate Markup Decomposition:**
        Because the aggregate markup across sectors is a prime-cost-weighted average $m_{\\text{agg},t} = \\sum_{i=1}^{K} \\omega_{i,t}\\,m_{i,t}$,
        its change between $\\text{base}$ and $t_1$ decomposes exactly into:

        $$\\Delta m_{\\text{agg}} = \\underbrace{\\sum_{i=1}^{K} \\omega_{i,\\text{base}}\\,\\Delta m_i}_{\\text{Within-sector markup shift } (\\sum c_i)} \\;+\\; \\underbrace{\\sum_{i=1}^{K} m_{i,t_1}\\,\\big(\\omega_{i,t_1} - \\omega_{i,\\text{base}}\\big)}_{\\text{Between-sector cost-share reallocation}}$$

        Chart 3's **Size-Weighted Contribution** mode isolates each industry's exact term $c_i = \\omega_{i,\\text{base}} \\Delta m_i$ in the
        *within-sector* component, preventing tiny volatile industries (e.g., water transport `H50` with `<1%` of total economy costs)
        from visually dwarfing large industries (e.g., wholesale trade `G46` with `~7–9%` of total prime costs).
        """
    )

    st.divider()

    # =========================================================================
    # SECTION 5: LIVE WORKED NUMERICAL WALKTHROUGH
    # =========================================================================
    st.markdown(
        f"## 5. Live Worked Numerical Walkthrough — {geo_label} (`{base_selection}` → `{end_year}`)"
    )

    s11_valid = (
        s11_cf.dropna(subset=["m_corp_s11", "h_actual", "m_base", "h_actual_base"]).sort_values("year")
        if not s11_cf.empty
        else pd.DataFrame()
    )
    s11_end_rows = s11_valid[s11_valid["year"] <= end_year] if not s11_valid.empty else pd.DataFrame()

    if not s11_end_rows.empty:
        r_end = s11_end_rows.iloc[-1]
        yr_eval = int(r_end["year"])
        unit_lbl = "million EUR" if unit_used == "CP_MEUR" else "million NAC"

        if str(base_selection) == BASELINE_AVG_2015_2019:
            pool_rows = s11_valid[s11_valid["year"].isin(BASELINE_AVG_YEARS)]
            b2_b = pool_rows["B2G"].sum()
            d1_b = pool_rows["D1"].sum()
            p2_b = pool_rows["P2"].sum()
            base_flow_desc = f"Pooled 2015–2019 sum ({len(pool_rows)} years, {unit_lbl})"
        else:
            b_row = s11_valid[s11_valid["year"] == int(base_selection)].iloc[0]
            b2_b = float(b_row["B2G"])
            d1_b = float(b_row["D1"])
            p2_b = float(b_row["P2"])
            base_flow_desc = f"Year {base_selection} ({unit_lbl})"

        b2_e = float(r_end["B2G"])
        d1_e = float(r_end["D1"])
        p2_e = float(r_end["P2"])
        m_b = float(r_end["m_base"])
        j_b = float(r_end["j_base"])
        h_b = float(r_end["h_actual_base"])
        m_e = float(r_end["m_corp_s11"])
        j_e = float(r_end["j"])
        h_e = float(r_end["h_actual"])
        h_cm = float(r_end["h_const_m"])
        dh_tot = float(r_end["delta_h_total"]) * 100.0
        dh_cost = float(r_end["delta_h_cost_ratio"]) * 100.0
        dh_mkp = float(r_end["delta_h_markup"]) * 100.0

        walk_tbl = pd.DataFrame(
            [
                {
                    "Quantity": "Gross Operating Surplus (B2G)",
                    f"Baseline ({base_flow_desc})": f"{b2_b:,.1f}",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{b2_e:,.1f}",
                },
                {
                    "Quantity": "Compensation of Employees (D1)",
                    f"Baseline ({base_flow_desc})": f"{d1_b:,.1f}",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{d1_e:,.1f}",
                },
                {
                    "Quantity": "Intermediate Consumption (P2)",
                    f"Baseline ({base_flow_desc})": f"{p2_b:,.1f}",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{p2_e:,.1f}",
                },
                {
                    "Quantity": "Prime Costs (D1 + P2)",
                    f"Baseline ({base_flow_desc})": f"{(d1_b + p2_b):,.1f}",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{(d1_e + p2_e):,.1f}",
                },
                {
                    "Quantity": "Kaleckian Markup m = B2G / (D1 + P2)",
                    f"Baseline ({base_flow_desc})": f"{m_b * 100:.3f}%",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{m_e * 100:.3f}% ({(m_e - m_b) * 100:+.2f} pp)",
                },
                {
                    "Quantity": "Cost Ratio j = P2 / D1",
                    f"Baseline ({base_flow_desc})": f"{j_b:.4f}",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{j_e:.4f} ({j_e - j_b:+.4f})",
                },
                {
                    "Quantity": "Actual Profit Share h = B2G / (D1 + B2G)",
                    f"Baseline ({base_flow_desc})": f"{h_b * 100:.3f}%",
                    f"Evaluation Year ({yr_eval}, {unit_lbl})": f"{h_e * 100:.3f}% ({dh_tot:+.2f} pp)",
                },
            ]
        )
        st.dataframe(walk_tbl, width="stretch", hide_index=True)

        st.markdown(
            f"""
            **Step-by-Step Counterfactual Plug-In (`S11`, `{base_selection}` → `{yr_eval}`):**
            1. **Hold markup fixed at baseline** $m_{{\\text{{base}}}} = {m_b:.6f}$ ({m_b * 100:.2f}%) and apply `{yr_eval}` cost ratio $j_{{{yr_eval}}} = {j_e:.6f}$:
               $$h_{{\\text{{const}},m,{yr_eval}}} = \\frac{{{m_b:.6f} \\times (1 + {j_e:.6f})}}{{1 + {m_b:.6f} \\times (1 + {j_e:.6f})}} = {h_cm:.6f} \\;\\; ({h_cm * 100:.2f}\\%)$$
            2. **Decompose total profit-share change** ($\\Delta h_{{\\text{{total}}}} = {h_e * 100:.2f}\\% - {h_b * 100:.2f}\\% = {dh_tot:+.2f}\\text{{ pp}}$):
               * **Cost-Ratio Pass-Through:** $\\Delta h_{{\\text{{cost}}}} = {h_cm * 100:.2f}\\% - {h_b * 100:.2f}\\% = \\mathbf{{{dh_cost:+.2f}\\text{{ pp}}}}$
               * **Pure Markup Shift:** $\\Delta h_{{\\text{{markup}}}} = {h_e * 100:.2f}\\% - {h_cm * 100:.2f}\\% = \\mathbf{{{dh_mkp:+.2f}\\text{{ pp}}}}$
               * **Identity Check:** ${dh_cost:+.4f} + ({dh_mkp:+.4f}) = {dh_cost + dh_mkp:+.4f}\\text{{ pp}} \\equiv \\Delta h_{{\\text{{total}}}}$.
            """
        )
    else:
        st.info("Select a country and period with valid Corporate S11 data in the sidebar to populate the live numerical walkthrough.")

    st.divider()

    # =========================================================================
    # SECTION 6: METHODOLOGICAL CAVEATS & ALTERNATIVES
    # =========================================================================
    st.markdown(
        f"""
        ## 6. Methodological Caveats & Comparison to Alternative Approaches

        1. **Unconsolidated `P2` vs. Vertically Integrated Macro Models:**
           In ESA 2010 (`nasa_10_nf_tr` and `nama_10_a64`), `P1` and `P2` are **unconsolidated across establishments/firms**:
           domestic inter-firm intermediate purchases are counted alongside imported inputs, so $j = P2 / D1 \\approx 2.0\\text{{–}}3.8$.
           In closed/open-economy *macro* textbook models *(Lavoie 2022; Hein 2014)*, domestic intermediate sales cancel out in vertical
           integration, leaving only *imported* materials ($j_{{\\text{{imp}}}} = M_{{\\text{{imp}}}} / W \\approx 0.5\\text{{–}}0.8$). Using unconsolidated `P2`
           matches actual firm-level pricing behavior and captures supply-chain cascading across domestic stages *(Colonna et al. 2023; Weber & Wasner 2023)*.
        2. **Production Wages vs. Overhead Salaries & Cyclical Capacity Utilization:**
           Eurostat `D1` combines variable shop-floor production wages with fixed overhead/managerial salaries, and `B2G` includes
           depreciation (`P51C`). Under Post-Keynesian **target-return / normal-cost pricing** *(Lavoie 2022, Ch. 3)*, firms set prices
           at normal capacity utilization; during recessions (`2020`) realized $B2G / (D1 + P2)$ dips and during booms (`2021`) it rebounds
           pro-cyclically even if target normal-capacity markups are unchanged. (Our module also computes $m_{{\\text{{net,unadj}}}} = B2A3N / (D1 + P2 + P51C)$
           to test sensitivity to capital depreciation.)
        3. **Gross Operating Surplus (`B2G`) vs. Net Corporate Retained Earnings:**
           `B2G` is measured *before* corporate income taxes (`D5`), net interest/dividend payments (`D4`), and capital depreciation (`P51C`).
           Monetary tightening in `2022–2024` raised corporate interest outlays, meaning net entrepreneurial profits rose less than `B2G` in leveraged sectors.
        4. **Comparison to ECB / IMF GDP Deflator Decompositions:**
           Central-bank studies *(e.g., Hahn 2023, ECB Economic Bulletin)* decompose annual growth of the **GDP deflator** into contributions
           from Unit Labour Costs, Unit Profits (`B2A3G / Real GDP`), and Unit Net Taxes (`D2X3 / Real GDP`). While useful for accounting for
           domestic value-added inflation, GDP deflator decompositions exclude `P2` and therefore **cannot** test whether rising unit profits
           stemmed from constant-markup pass-through of intermediate input shocks ($j \\uparrow$) or higher percentage markups ($m \\uparrow$).
        5. **Systemically Significant Sectors Filter (`{', '.join(SYSTEMIC_SECTORS)}`):**
           Following Weber & Wasner (2023) and Weber et al. (2024), our systemic preset isolates upstream energy/mining (`B`, `C19`, `D35`),
           key industrial inputs (`C20` Chemicals, `C24` Basic Metals), wholesale/retail distribution (`G46`, `G47`), and freight/warehousing
           bottlenecks (`H49`, `H50`, `H52`). Note that regulated retail price caps or long-term delivery contracts in utilities (`D35`) can cause
           temporary percentage-markup *compression* in `2022` followed by lagged catch-up in `2023–2024`.
        """
    )

    st.divider()

    # =========================================================================
    # SECTION 7: REFERENCES
    # =========================================================================
    st.markdown(
        """
        ## 7. References & Further Reading

        * **Colonna, F., Torrini, R., & Viviano, E. (2023).** *The profit share and firm mark-up: how to interpret them?* Banca d'Italia, Questioni di Economia e Finanza (Occasional Papers), No. 770.
        * **De Loecker, J., Eeckhout, J., & Unger, G. (2020).** The Rise of Market Power and the Macroeconomic Implications. *Quarterly Journal of Economics*, 135(2), 561–644.
        * **Eurostat (2013).** *European System of Accounts — ESA 2010.* Publications Office of the European Union.
        * **Gollin, D. (2002).** Getting Income Shares Right. *Journal of Political Economy*, 110(2), 458–474.
        * **Hahn, E. (2023).** How have unit profits contributed to the recent strengthening of euro area domestic price pressures? *ECB Economic Bulletin*, Issue 4/2023.
        * **Hein, E. (2014).** *Distribution and Growth after Keynes: A Post-Keynesian Guide.* Edward Elgar Publishing.
        * **Kalecki, M. (1954).** *Theory of Economic Dynamics: An Essay on Cyclical and Long-Run Changes in Capitalist Economy.* Allen & Unwin.
        * **Lavoie, M. (2022).** *Post-Keynesian Economics: New Foundations* (2nd ed.). Edward Elgar Publishing (esp. Chapter 3: *Theory of the Firm, Pricing, and Markups*).
        * **Lavoie, M. (2023).** Some controversies in the causes of the post-pandemic inflation. *Monetary Policy Institute Blog / Review of Political Economy* symposium on conflict inflation.
        * **Nikiforos, M., Grothe, S., & Weber, J. D. (2024).** Markups, profit shares, and cost-push-profit-led inflation. *Industrial and Corporate Change*, 33(2), 342–362.
        * **Weber, I. M., & Wasner, E. (2023).** Sellers' inflation, profits and conflict: why can large firms hike prices in an emergency? *Review of Keynesian Economics*, 11(2), 183–213.
        * **Weber, I. M., Lara Jauregui, J., Teixeira, L., & Nassif Pires, L. (2024).** Inflation in times of overlapping emergencies: Systemically significant prices from an input–output perspective. *Industrial and Corporate Change*, 33(2), 297–341.
        """
    )
