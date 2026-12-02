"""AI Macro Assistant UI: dedicated chat section + compact quick-ask panel."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from eurostat_client import GEO_LABELS
from macro_chatbot import (
    PROVIDER_MODELS,
    ChatReply,
    ProviderName,
    ask_macro_assistant,
    list_gemini_models,
)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_gemini_models(api_key: str) -> list[str]:
    return list_gemini_models(api_key)

# ---------------------------------------------------------------------------
# API Key Resolution (st.secrets -> env var -> user session input)
# ---------------------------------------------------------------------------

_SECRET_KEY_MAP: dict[ProviderName, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def _get_configured_secret(provider: ProviderName) -> str | None:
    """Safely look up API key in ``st.secrets`` or environment variables."""
    key_name = _SECRET_KEY_MAP[provider]
    try:
        if key_name in st.secrets:
            val = str(st.secrets[key_name]).strip()
            if val:
                return val
    except Exception:
        # No secrets.toml present locally — fall through to env var
        pass
    env_val = os.getenv(key_name, "").strip()
    return env_val or None


def _render_provider_controls(prefix: str) -> tuple[ProviderName, str, str]:
    """Render compact provider, model, and API key controls; return (provider, model, api_key)."""
    c1, c2, c3 = st.columns([1.2, 1.4, 2.0])

    with c1:
        provider_label = st.selectbox(
            "AI Provider",
            options=["Google Gemini", "OpenAI"],
            index=0,
            key=f"{prefix}_provider",
        )
    provider: ProviderName = "gemini" if provider_label == "Google Gemini" else "openai"

    configured_key = _get_configured_secret(provider)
    secret_env_name = _SECRET_KEY_MAP[provider]

    with c3:
        if configured_key:
            override_key = st.text_input(
                f"{provider_label} API Key (loaded from Secrets/Env — optional override)",
                value="",
                type="password",
                placeholder="Using configured secret key...",
                key=f"{prefix}_key_override_{provider}",
            )
            api_key = override_key.strip() or configured_key
        else:
            api_key = st.text_input(
                f"{provider_label} API Key",
                value=st.session_state.get(f"shared_api_key_{provider}", ""),
                type="password",
                placeholder=f"Paste {secret_env_name} (or add to Streamlit Secrets)",
                key=f"{prefix}_key_input_{provider}",
            ).strip()
            if api_key:
                st.session_state[f"shared_api_key_{provider}"] = api_key

    model_options = (
        _cached_gemini_models(api_key)
        if provider == "gemini" and api_key
        else PROVIDER_MODELS[provider]
    )

    with c2:
        model = st.selectbox(
            "Model",
            options=model_options,
            index=0,
            key=f"{prefix}_model_{provider}",
        )

    return provider, model, api_key


def _render_tool_traces(traces: list[dict[str, Any]]) -> None:
    if not traces:
        return
    with st.expander(f"🔍 Live data tools called ({len(traces)})", expanded=False):
        for t in traces:
            args_str = ", ".join(f"{k}={v!r}" for k, v in (t.get("arguments") or {}).items())
            st.markdown(f"- **`{t['name']}({args_str})`**")
            st.caption(t.get("result_summary", ""))


# ---------------------------------------------------------------------------
# Dedicated Full-Page Section: "🤖 AI Macro Assistant"
# ---------------------------------------------------------------------------


STARTER_PROMPTS: list[str] = [
    "Compare latest headline & core inflation across the Euro Area, Germany, France, and Italy.",
    "Summarize Germany's latest GDP growth contributions, Godley sectoral balances, and fiscal debt.",
    "Was Euro Area corporate (S11) profit-share growth since 2019 driven by markups or cost pass-through?",
    "What are the current BTP–Bund and US–Bund 10Y spreads, 3M Euribor, and Dutch TTF gas prices?",
]


def render_chatbot_section(
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render the dedicated full-page AI Macro Assistant chat section."""
    st.markdown(
        """
        <div class="euro-banner">
            <div class="euro-kicker">AI Macro Assistant · Live Tool-Calling over Dashboard Data</div>
            <div class="euro-headline">Ask Questions About the Macroeconomic &amp; Market Data</div>
            <div class="euro-sub">
                Powered by Google Gemini or OpenAI with live function-calling access to Eurostat (HICP, GDP,
                Sectoral &amp; Fiscal Balances, Wages, Productivity, Kaleckian Markups), ECB, Bundesbank,
                FRED, and Yahoo Finance commodities.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    provider, model, api_key = _render_provider_controls(prefix="chat")

    if not api_key:
        st.info(
            "Enter a **Google Gemini** or **OpenAI** API key above (or configure `GEMINI_API_KEY` / "
            "`OPENAI_API_KEY` in Streamlit Secrets) to start chatting with live dashboard data."
        )

    # Chat history state
    if "macro_chat_history" not in st.session_state:
        st.session_state["macro_chat_history"] = []

    ctrl_l, ctrl_r = st.columns([4, 1])
    with ctrl_l:
        st.caption(
            f"Active sidebar context: Focus = **{GEO_LABELS.get(focus_geo, focus_geo)}** (`{focus_geo}`), "
            f"Window = `{start_month}` → `{end_month}`."
        )
    with ctrl_r:
        if st.button("🗑️ Clear chat", width="stretch", key="chat_clear_btn"):
            st.session_state["macro_chat_history"] = []
            st.rerun()

    # Starter prompt chips when chat is empty
    pending_prompt: str | None = None
    if not st.session_state["macro_chat_history"]:
        st.markdown("**Try asking:**")
        p_cols = st.columns(2)
        for idx, q in enumerate(STARTER_PROMPTS):
            with p_cols[idx % 2]:
                if st.button(q, key=f"starter_q_{idx}", width="stretch"):
                    pending_prompt = q

    # Render existing conversation history
    for msg in st.session_state["macro_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("tool_traces"):
                _render_tool_traces(msg["tool_traces"])

    user_input = st.chat_input(
        "Ask about inflation, GDP contributions, Godley balances, markups, spreads, or commodities...",
        key="macro_chat_input",
    )
    prompt = pending_prompt or user_input

    if prompt:
        if not api_key:
            st.warning("Please enter an API key above before sending a message.")
            return

        st.session_state["macro_chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        view_context = {
            "Active Section": "AI Macro Assistant",
            "Sidebar Focus Country": f"{GEO_LABELS.get(focus_geo, focus_geo)} ({focus_geo})",
            "Sidebar Selected Geos": ", ".join(selected_geos[:10]),
            "Sidebar Date Window": f"{start_month} to {end_month}",
        }
        api_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["macro_chat_history"][-10:]
        ]

        with st.chat_message("assistant"):
            with st.spinner(f"Querying live dashboard data & {provider.title()} ({model})..."):
                try:
                    reply: ChatReply = ask_macro_assistant(
                        messages=api_messages,
                        provider=provider,
                        api_key=api_key,
                        model=model,
                        view_context=view_context,
                    )
                    st.markdown(reply.text)
                    trace_dicts = [
                        {
                            "name": t.name,
                            "arguments": t.arguments,
                            "result_summary": t.result_summary,
                        }
                        for t in reply.tool_traces
                    ]
                    _render_tool_traces(trace_dicts)
                    st.session_state["macro_chat_history"].append(
                        {
                            "role": "assistant",
                            "content": reply.text,
                            "tool_traces": trace_dicts,
                        }
                    )
                except Exception as exc:
                    # Remove the failed user turn so retrying doesn't duplicate it
                    if (
                        st.session_state["macro_chat_history"]
                        and st.session_state["macro_chat_history"][-1].get("role") == "user"
                    ):
                        st.session_state["macro_chat_history"].pop()
                    err_text = f"Could not complete AI request: {exc}"
                    st.error(err_text)


# ---------------------------------------------------------------------------
# Compact Contextual Expander for All Other Dashboard Sections
# ---------------------------------------------------------------------------


def render_quick_ask_panel(
    active_section: str,
    focus_geo: str,
    selected_geos: list[str],
    start_month: str,
    end_month: str,
) -> None:
    """Render a compact, view-aware 'Ask AI about this view' expander on any tab."""
    st.divider()
    with st.expander(f"🤖 Ask AI about {active_section}", expanded=False):
        st.caption(
            f"Context-aware assistant for **{active_section}** "
            f"(Focus: **{GEO_LABELS.get(focus_geo, focus_geo)}**, Window: `{start_month}` → `{end_month}`). "
            "For full multi-turn conversations, open **🤖 AI Macro Assistant** in the sidebar."
        )
        provider, model, api_key = _render_provider_controls(prefix="quick_ai")

        q_col, b_col = st.columns([5, 1])
        with q_col:
            quick_q = st.text_input(
                "Ask a question about this section's data",
                placeholder=f"e.g. Explain the latest trends for {GEO_LABELS.get(focus_geo, focus_geo)} in this view...",
                label_visibility="collapsed",
                key="quick_ai_question",
            )
        with b_col:
            ask_clicked = st.button("Ask AI", type="primary", width="stretch", key="quick_ai_btn")

        if ask_clicked:
            if not api_key:
                st.warning("Enter a Gemini or OpenAI API key above (or configure Streamlit Secrets).")
            elif not quick_q.strip():
                st.warning("Enter a question first.")
            else:
                view_context = {
                    "Active Section": active_section,
                    "Sidebar Focus Country": f"{GEO_LABELS.get(focus_geo, focus_geo)} ({focus_geo})",
                    "Sidebar Selected Geos": ", ".join(selected_geos[:10]),
                    "Sidebar Date Window": f"{start_month} to {end_month}",
                }
                with st.spinner(f"Fetching live data & asking {provider.title()} ({model})..."):
                    try:
                        reply = ask_macro_assistant(
                            messages=[{"role": "user", "content": quick_q.strip()}],
                            provider=provider,
                            api_key=api_key,
                            model=model,
                            view_context=view_context,
                        )
                        st.session_state["quick_ai_last_reply"] = {
                            "section": active_section,
                            "question": quick_q.strip(),
                            "text": reply.text,
                            "tool_traces": [
                                {
                                    "name": t.name,
                                    "arguments": t.arguments,
                                    "result_summary": t.result_summary,
                                }
                                for t in reply.tool_traces
                            ],
                        }
                    except Exception as exc:
                        st.error(f"Could not complete AI request: {exc}")

        last = st.session_state.get("quick_ai_last_reply")
        if last and last.get("section") == active_section:
            st.markdown(f"**Q:** {last['question']}")
            st.markdown(last["text"])
            _render_tool_traces(last.get("tool_traces") or [])
