"""
Tests for backend/llm.py: retries and the fallback model.
A fake Gemini client is used, so no real API calls are made. Run with:  pytest
"""

from types import SimpleNamespace

import pytest
from google.genai import errors

from backend import llm
from backend.llm import LLMError

BUSY = errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
NO_MODEL = errors.ClientError(404, {"error": {"code": 404, "message": "no model", "status": "NOT_FOUND"}})


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    """LLM on, known model names, and no real waiting between retries."""
    monkeypatch.setenv("MOCK", "0")
    monkeypatch.setenv("GEMINI_MODEL", "main-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup-model")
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
        result = outcomes[model].pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(text=result)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(llm, "_get_client", lambda: client)
    return calls


def test_answer_from_main_model(monkeypatch):
    calls = fake_gemini(monkeypatch, {"main-model": ["OK"]})
    assert llm.ask_llm("hi") == ("OK", "main-model")
    assert calls == ["main-model"]


def test_busy_model_is_retried(monkeypatch):
    calls = fake_gemini(monkeypatch, {"main-model": [BUSY, BUSY, "OK"]})
    assert llm.ask_llm("hi") == ("OK", "main-model")
    assert calls == ["main-model"] * 3


def test_falls_back_when_main_model_stays_busy(monkeypatch):
    calls = fake_gemini(monkeypatch, {"main-model": [BUSY, BUSY, BUSY], "backup-model": ["OK"]})
    assert llm.ask_llm("hi") == ("OK", "backup-model")
    assert calls == ["main-model"] * 3 + ["backup-model"]


def test_gives_up_when_both_models_stay_busy(monkeypatch):
    fake_gemini(monkeypatch, {"main-model": [BUSY] * 3, "backup-model": [BUSY] * 3})
    with pytest.raises(LLMError, match="main-model, backup-model"):
        llm.ask_llm("hi")


def test_client_errors_are_not_retried(monkeypatch):
    # A 4xx (bad key, unknown model) won't fix itself, so fail at once with a clear message.
    calls = fake_gemini(monkeypatch, {"main-model": [NO_MODEL]})
    with pytest.raises(LLMError, match="404"):
        llm.ask_llm("hi")
    assert calls == ["main-model"]


def test_default_model_names(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL")
    assert llm.models_to_try() == ["gemini-3.5-flash", "gemini-3.8-flash"]


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        llm.ask_llm("hello")
