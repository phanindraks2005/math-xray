"""
Tests for backend/llm.py: quota-aware model rotation.
A fake Gemini client is used, so no real API calls are made. Run with:  pytest
"""

from types import SimpleNamespace

import pytest
from google.genai import errors

from backend import llm
from backend.llm import LLMError


def api_error(kind, code, status):
    return kind(code, {"error": {"code": code, "message": status.lower(), "status": status}})


BUSY = api_error(errors.ServerError, 503, "UNAVAILABLE")
QUOTA = api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED")
NOT_FOUND = api_error(errors.ClientError, 404, "NOT_FOUND")
BAD_KEY = api_error(errors.ClientError, 400, "INVALID_ARGUMENT")
TIMEOUT = TimeoutError("read timed out")


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    """LLM on, three known models, a fresh 'exhausted' set, and no real waiting."""
    monkeypatch.setenv("MOCK", "0")
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-tests")  # the client itself is always faked
    monkeypatch.setenv("GEMINI_MODELS", "strong, middle, light")
    monkeypatch.setattr(llm, "exhausted", set())
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)


def fake_gemini(monkeypatch, outcomes):
    """
    Pretend to be Gemini. `outcomes` maps a model name to a list of results,
    one per call: an Exception is raised, a string is returned as the reply.
    Returns the list of models called, in order.
    """
    calls = []

    def generate_content(model, contents, config):
        calls.append(model)
        client.timeouts.append(config.http_options.timeout)
        result = outcomes[model].pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(text=result)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content), timeouts=[])
    monkeypatch.setattr(llm, "_get_client", lambda: client)
    return calls


def timeouts_used():
    return llm._get_client().timeouts


# --- Photos: strongest model first ----------------------------------------------------

def test_first_model_answers(monkeypatch):
    calls = fake_gemini(monkeypatch, {"strong": ["OK"]})
    assert llm.ask_llm("hi") == ("OK", "strong")
    assert calls == ["strong"] and timeouts_used() == [60_000]


def test_busy_model_gets_one_retry_then_the_next_model(monkeypatch):
    calls = fake_gemini(monkeypatch, {"strong": [BUSY, BUSY], "middle": ["OK"]})
    assert llm.ask_llm("hi") == ("OK", "middle")
    assert calls == ["strong", "strong", "middle"]
    assert llm.exhausted == set()  # busy is temporary: not marked exhausted


def test_quota_error_skips_the_model_for_the_rest_of_the_run(monkeypatch):
    calls = fake_gemini(monkeypatch, {"strong": [QUOTA], "middle": ["first", "second"]})
    assert llm.ask_llm("hi") == ("first", "middle")
    assert llm.ask_llm("hi again") == ("second", "middle")   # "strong" is not tried again
    assert calls == ["strong", "middle", "middle"]
    assert llm.available_models() == ["middle", "light"]


def test_unavailable_model_is_skipped_too(monkeypatch):
    calls = fake_gemini(monkeypatch, {"strong": [NOT_FOUND], "middle": ["OK"]})
    assert llm.ask_llm("hi") == ("OK", "middle")
    assert "strong" in llm.exhausted


def test_photo_timeout_moves_on_to_the_next_model(monkeypatch):
    calls = fake_gemini(monkeypatch, {"strong": [TIMEOUT], "middle": ["OK"]})
    assert llm.ask_llm("hi") == ("OK", "middle")


def test_bad_request_stops_at_once(monkeypatch):
    calls = fake_gemini(monkeypatch, {"strong": [BAD_KEY]})
    with pytest.raises(LLMError):
        llm.ask_llm("hi")
    assert calls == ["strong"]


def test_all_models_exhausted_fails_without_any_call(monkeypatch):
    calls = fake_gemini(monkeypatch, {})
    llm.exhausted.update({"strong", "middle", "light"})
    with pytest.raises(LLMError, match="quota"):
        llm.ask_llm("hi")
    assert calls == []


# --- Hints: lightest model first, one try each, short timeout --------------------------

def test_hint_starts_with_the_lightest_model(monkeypatch):
    calls = fake_gemini(monkeypatch, {"light": ["Look at step 2."]})
    assert llm.ask_llm("hint", for_hint=True) == ("Look at step 2.", "light")
    assert timeouts_used() == [10_000]


def test_busy_hint_model_is_not_retried(monkeypatch):
    calls = fake_gemini(monkeypatch, {"light": [BUSY], "middle": ["OK"]})
    assert llm.ask_llm("hint", for_hint=True) == ("OK", "middle")
    assert calls == ["light", "middle"]


def test_hint_timeout_gives_up_at_once(monkeypatch):
    # Waiting 10 s for every model would be far too slow: the tutor uses a template instead.
    calls = fake_gemini(monkeypatch, {"light": [TIMEOUT]})
    with pytest.raises(LLMError):
        llm.ask_llm("hint", for_hint=True)
    assert calls == ["light"]


# --- Settings ---------------------------------------------------------------------------

def test_default_model_list(monkeypatch):
    monkeypatch.delenv("GEMINI_MODELS")
    assert llm.model_list() == ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash",
                                "gemini-3.6-flash", "gemini-3.5-flash-lite"]


def test_mock_mode_never_calls(monkeypatch):
    monkeypatch.setenv("MOCK", "1")
    calls = fake_gemini(monkeypatch, {})
    with pytest.raises(LLMError):
        llm.ask_llm("hi")
    assert calls == []


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        llm.ask_llm("hello")


@pytest.mark.parametrize("key, mock, reason", [
    ("", "0", "no API key"),               # fresh clone: no .env, no key -> mock mode by itself
    ("your-key-here", "0", "no API key"),  # .env copied from .env.example but not filled in
    ("", "", "no API key"),                # MOCK not set at all
    ("real-looking-key", "1", "MOCK=1"),
    ("real-looking-key", "0", None),       # LLM on
])
def test_mock_mode_turns_on_without_a_key(monkeypatch, key, mock, reason):
    monkeypatch.setenv("LLM_API_KEY", key)
    monkeypatch.setenv("MOCK", mock)
    assert llm.mock_reason() == reason
    assert llm.is_mock() == (reason is not None)
