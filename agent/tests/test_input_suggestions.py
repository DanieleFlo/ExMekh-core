from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from nicegui import core

from exmekh_agent.config import AppConfig, config
from exmekh_agent.config.input_suggestions import DEFAULTS
from exmekh_agent.exmekh_bridge.providers import input_suggestions
from exmekh_agent.exmekh_bridge.providers.input_suggestions import (
    InputSuggester,
    SuggestionLimits,
    SuggestionResponse,
    draft_window,
)
from exmekh_agent.ui.chat.input_suggestions import InputSuggestionOverlay

MODEL = "qwen4-35b-a3b"
ENDPOINT = "http://ds4.test/v1"


def answer(*tokens, finish="length"):
    return {
        "tokens": [{"text": text, "probability": p} for text, p in tokens],
        "finish_reason": finish,
    }


@pytest.mark.parametrize(
    "tokens, finish, expected",
    [
        # At most three words, whatever the confidence of the next ones.
        ([(" a", 0.9), (" b", 0.9), (" c", 0.9), (" d", 0.9)], "length", " a b c"),
        # The end of the last word is unknown until something follows it.
        ([(" come", 0.9), (" sta", 0.9)], "length", " come"),
        ([(" come", 0.9), (" stai", 0.9)], "stop", " come stai"),
        # A word is as likely as all its pieces together.
        ([(" ok", 0.9), (" st", 0.7), ("ai", 0.6), (" x", 0.9)], "length", " ok"),
        # Everything after a discarded word is discarded too.
        ([(" ok", 0.9), (" no", 0.1), (" si", 0.9), (" x", 0.9)], "length", " ok"),
        # The rest of a half-typed word.
        ([("ib", 0.9), ("ile", 0.9), (" x", 0.1)], "threshold", "ibile"),
        ([(" l", 0.9), ("'", 0.9), ("altro", 0.9), (" x", 0.1)], "stop", " l'altro"),
        ([(" l", 0.9), ("'", 0.9)], "length", ""),
        ([(" stai", 0.9), ("?", 0.9), (" ", 0.9)], "length", " stai?"),
        ([(" stai", 0.9), ("?", 0.1)], "threshold", " stai"),
        ([(" a", 0.9), (" (", 0.9), ("b", 0.9)], "length", " a"),
        ([(" a", 0.9), ("\n", 0.9), ("b", 0.9)], "length", " a"),
        ([("?", 0.9)], "stop", ""),
        ([], "stop", ""),
    ],
)
def test_only_confident_complete_words_are_suggested(tokens, finish, expected):
    response = SuggestionResponse.model_validate(answer(*tokens, finish=finish))
    limits = SuggestionLimits(min_confidence=0.5, max_words=3, max_tokens=8)
    assert response.confident_words(limits) == expected


def test_long_drafts_keep_a_stable_start_while_typing():
    limit = DEFAULTS["max_draft_characters"]
    draft = "".join(f"{number:04} " for number in range(limit))
    windows = [draft_window(draft[:length]) for length in range(limit + 1, limit + 21)]
    assert all(len(window) <= limit for window in windows)
    assert len({window[:50] for window in windows}) == 1
    assert draft_window(draft[:limit]) == draft[:limit]


@pytest.fixture
def ds4(monkeypatch):
    """Serve scripted answers for the configured DS4 model."""
    requests: list[httpx.Request] = []
    responses: list[httpx.Response | Exception] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = httpx.AsyncClient
    monkeypatch.setattr(
        input_suggestions.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
    )
    monkeypatch.setattr(config, "base_url", ENDPOINT)
    monkeypatch.setattr(config, "default_model", MODEL)
    monkeypatch.setattr(config, "model_owners", {(ENDPOINT, MODEL): "ds4.c"})
    return requests, responses


async def test_suggester_applies_the_configured_limits(ds4, monkeypatch):
    requests, responses = ds4
    monkeypatch.setattr(config, "input_suggestions_min_confidence_percent", 70)
    monkeypatch.setattr(config, "input_suggestions_max_words", 1)
    monkeypatch.setattr(config, "input_suggestions_max_tokens", 5)
    responses.append(
        httpx.Response(200, json=answer((" stai", 0.9), (" oggi", 0.9), (" x", 0.9)))
    )
    async with InputSuggester() as suggester:
        assert await suggester.suggest("Ciao, come") == " stai"
    body = json.loads(requests[0].content)
    assert str(requests[0].url) == f"{ENDPOINT}/suggestions"
    assert (body["text"], body["max_tokens"], body["min_probability"]) == (
        "Ciao, come",
        5,
        0.7,
    )


async def test_disabled_suggester_does_not_send_a_draft(ds4, monkeypatch):
    requests, responses = ds4
    responses.append(httpx.Response(200, json=answer((" stai", 0.9), finish="stop")))
    monkeypatch.setattr(config, "input_suggestions_enabled", False)
    async with InputSuggester() as suggester:
        assert await suggester.suggest("Ciao, come") == ""
    assert not requests


async def test_typed_space_is_not_suggested_twice(ds4):
    requests, responses = ds4
    responses += [
        httpx.Response(200, json=answer((" stai", 0.9), finish="stop")),
        httpx.Response(200, json=answer(("ta", 0.9), finish="stop")),
    ]
    async with InputSuggester() as suggester:
        assert await suggester.suggest("Ciao, come ") == "stai"
        # The model completed the previous word, which the user has already closed.
        assert await suggester.suggest("Ciao, come ") == ""
    assert json.loads(requests[0].content)["text"] == "Ciao, come"


async def test_unavailable_model_only_means_no_suggestion(ds4, monkeypatch):
    requests, responses = ds4
    responses += [
        httpx.Response(409, json={"error": {"message": "busy"}}),
        httpx.Response(200, json={"unexpected": True}),
        httpx.ConnectError("offline"),
    ]
    async with InputSuggester() as suggester:
        for _ in range(3):
            assert await suggester.suggest("Ciao") == ""
        assert await suggester.suggest("   ") == ""
        # A draft never leaves for a server that is not DS4.
        monkeypatch.setattr(config, "model_owners", {})
        assert await suggester.suggest("Ciao") == ""
    assert len(requests) == 3


@pytest.mark.parametrize(
    "name, value",
    [
        ("input_suggestions_min_confidence_percent", 0),
        ("input_suggestions_min_confidence_percent", 101),
        ("input_suggestions_max_words", 0),
        ("input_suggestions_max_tokens", 33),
        ("input_suggestions_max_tokens", True),
    ],
)
def test_limits_are_validated(name, value, tmp_path):
    with pytest.raises(ValueError, match=name):
        AppConfig(**{name: value})
    settings = AppConfig(env_path=tmp_path / ".env")
    with pytest.raises(ValueError, match=name):
        settings.update(**{name: value, "default_model": "changed"})
    assert settings.default_model != "changed"


def test_settings_survive_a_restart(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    AppConfig(env_path=path).update(
        input_suggestions_enabled=False,
        input_suggestions_min_confidence_percent=75,
        input_suggestions_max_words=2,
        input_suggestions_max_tokens=12,
    )
    for line in path.read_text().splitlines():
        if line.startswith("INPUT_SUGGESTIONS_"):
            monkeypatch.setenv(*line.split("=", 1))
    restored = AppConfig()
    assert not restored.input_suggestions_enabled
    assert restored.input_suggestions_min_confidence_percent == 75
    assert restored.input_suggestions_max_words == 2
    assert restored.input_suggestions_max_tokens == 12


async def test_fast_typing_asks_only_for_the_latest_draft(monkeypatch):
    monkeypatch.setattr(core, "loop", asyncio.get_running_loop())
    asked: list[str] = []
    scripts: list[str] = []
    release = asyncio.Event()

    async def suggest(draft: str) -> str:
        asked.append(draft)
        await release.wait()
        return " stai"

    overlay = InputSuggestionOverlay(can_suggest=lambda: True)
    overlay._suggester = SimpleNamespace(suggest=suggest)
    overlay._client = SimpleNamespace(is_deleted=False, run_javascript=scripts.append)
    for draft in ("C", "Ci", "Cia", "Ciao"):
        overlay._handle_request(SimpleNamespace(args={"draft": draft}))
        await asyncio.sleep(0)
    release.set()
    await overlay._request
    assert asked == ["C", "Ciao"]
    assert len(scripts) == 2 and '"Ciao", " stai"' in scripts[1]


async def test_disabling_suggestions_discards_inflight_and_pending_drafts(monkeypatch):
    monkeypatch.setattr(core, "loop", asyncio.get_running_loop())
    monkeypatch.setattr(config, "input_suggestions_enabled", True)
    asked: list[str] = []
    scripts: list[str] = []
    release = asyncio.Event()

    async def suggest(draft: str) -> str:
        asked.append(draft)
        await release.wait()
        return " stai"

    overlay = InputSuggestionOverlay(can_suggest=lambda: True)
    overlay._suggester = SimpleNamespace(suggest=suggest)
    overlay._client = SimpleNamespace(is_deleted=False, run_javascript=scripts.append)
    overlay._handle_request(SimpleNamespace(args={"draft": "Ciao"}))
    await asyncio.sleep(0)
    overlay._handle_request(SimpleNamespace(args={"draft": "Ciao, come"}))
    config.input_suggestions_enabled = False
    release.set()
    await overlay._request
    assert asked == ["Ciao"]
    assert not scripts
    assert overlay._pending is None
