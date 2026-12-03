"""
Shared test settings.
- Tests must NEVER call the real Gemini API (free-tier quota). Every test runs with
  no API key, so even a test that forgot to use a fake fails with "No API key"
  instead of making a real request.
- Tests must never touch the real student database: each test gets its own
  empty database file in a temporary folder.
"""

import pytest

from backend import llm


@pytest.fixture(autouse=True)
def no_real_gemini(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)

    def no_real_client():  # a test that sets a fake key still can't reach Gemini
        raise llm.LLMError("Tests never create a real Gemini client.")
    monkeypatch.setattr(llm, "_get_client", no_real_client)


@pytest.fixture(autouse=True)
def temporary_database(monkeypatch, tmp_path):
    monkeypatch.setenv("MATHXRAY_DB", str(tmp_path / "test.db"))
