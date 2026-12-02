"""Unit tests for the multi-provider AI Macro Assistant (Gemini & OpenAI tool calling)."""

from __future__ import annotations

import json
import pytest
import requests

from macro_chatbot import (
    PROVIDER_MODELS,
    ask_macro_assistant,
    execute_tool,
    list_gemini_models,
    tool_get_dashboard_methodology,
)


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.ok = 200 <= status_code < 300
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


def test_gemini_function_calling_roundtrip(monkeypatch):
    calls: list[dict] = []

    def _fake_post(url, params=None, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "params": params, "json": json})
        if len(calls) == 1:
            return _DummyResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "get_dashboard_methodology",
                                            "args": {"topic": "markups"},
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return _DummyResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Kaleckian markup is defined as m = B2G / (D1 + P2)."}
                            ],
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(requests, "post", _fake_post)
    reply = ask_macro_assistant(
        messages=[{"role": "user", "content": "How is the Kaleckian markup defined?"}],
        provider="gemini",
        api_key="test-gemini-key",
        model="gemini-2.5-flash",
        view_context={"Active Section": "Markups"},
    )

    assert len(calls) == 2
    assert "B2G / (D1 + P2)" in reply.text
    assert len(reply.tool_traces) == 1
    assert reply.tool_traces[0].name == "get_dashboard_methodology"
    assert reply.provider == "gemini"


def test_openai_tool_calling_roundtrip(monkeypatch):
    calls: list[dict] = []

    def _fake_post(url, headers=None, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "headers": headers, "json": json})
        if len(calls) == 1:
            return _DummyResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_dashboard_methodology",
                                            "arguments": '{"topic": "sectoral_balances"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return _DummyResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Private + Government + Rest of World = 0% of GDP.",
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(requests, "post", _fake_post)
    reply = ask_macro_assistant(
        messages=[{"role": "user", "content": "Explain Godley sectoral balances."}],
        provider="openai",
        api_key="test-openai-key",
        model="gpt-4o-mini",
    )

    assert len(calls) == 2
    assert "0% of GDP" in reply.text
    assert len(reply.tool_traces) == 1
    assert reply.tool_traces[0].name == "get_dashboard_methodology"
    assert reply.provider == "openai"


def test_validation_and_error_handling(monkeypatch):
    with pytest.raises(ValueError, match="Missing API key"):
        ask_macro_assistant([{"role": "user", "content": "hi"}], provider="gemini", api_key="  ")

    assert "error" in execute_tool("nonexistent_tool", {})
    docs = tool_get_dashboard_methodology("all")
    assert {"markups", "wage_share", "sectoral_balances", "gdp_contributions", "markets"} <= set(docs.keys())

    def _fake_error(*args, **kwargs):
        return _DummyResponse(401, {"error": {"message": "Invalid API key"}})

    monkeypatch.setattr(requests, "post", _fake_error)
    with pytest.raises(RuntimeError, match="Invalid API key"):
        ask_macro_assistant([{"role": "user", "content": "hi"}], provider="openai", api_key="bad-key")


def test_list_gemini_models_filters_and_prioritizes(monkeypatch):
    def _fake_get(url, params=None, timeout=None, **kwargs):
        return _DummyResponse(
            200,
            {
                "models": [
                    {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.6-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                    {"name": "models/gemini-2.5-flash-tts", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-4-argon", "supportedGenerationMethods": ["generateContent"]},
                ]
            },
        )

    monkeypatch.setattr(requests, "get", _fake_get)
    models = list_gemini_models("fake-key")
    assert models[0] == "gemini-3.8-flash"
    assert "gemini-4-argon" in models
    assert "text-embedding-004" not in models
    assert "gemini-2.5-flash-tts" not in models

    # Falls back to default list when key is empty
    assert list_gemini_models("") == PROVIDER_MODELS["gemini"]
