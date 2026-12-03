"""
Shared test settings. Tests must NEVER call the real Gemini API (free-tier quota).
Every test runs with no API key, so even a test that forgot to use a fake fails
with "No API key" instead of making a real request.
"""

import pytest

from backend import llm


@pytest.fixture(autouse=True)
def no_real_gemini(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)
