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


@pytest.fixture(autouse=True)
def temporary_database(monkeypatch, tmp_path):
    monkeypatch.setenv("MATHXRAY_DB", str(tmp_path / "test.db"))
