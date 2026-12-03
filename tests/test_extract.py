"""
Tests for backend/extract.py. They never call the real Gemini API:
a fake ask_llm is swapped in where needed. Run with:  pytest
"""

import json

import pytest

from backend import extract as ex
from backend.llm import LLMError
from backend.validate import validate_steps

PHOTO = b"fake-jpeg-bytes"
GOOD_REPLY = json.dumps({
    "question": "Solve x^2-5x+6=0",
    "question_sympy": "x**2-5*x+6=0",
    "steps": [{"n": 1, "raw": "x^2-5x+6=0", "sympy": "x**2-5*x+6=0", "confidence": 0.9}],
})


@pytest.fixture(autouse=True)
def llm_switched_on(monkeypatch):
    """Every test starts with MOCK off, whatever the local .env says."""
    monkeypatch.setenv("MOCK", "0")


def fake_llm(monkeypatch, replies):
    """Make ask_llm return these replies in order (an Exception in the list is raised).
    Returns a list that records each prompt sent."""
    prompts = []

    def fake(prompt, **kwargs):
        prompts.append(prompt)
        reply = replies[len(prompts) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(ex, "ask_llm", fake)
    return prompts


# --- Checking the JSON --------------------------------------------------------

def test_check_extraction_cleans_up():
    data = {"question": " Solve ", "steps": [
        {"n": 7, "raw": "x^2=4", "sympy": "x**2=4", "confidence": 1.5},
        {"n": 9, "sympy": "x=2 or x=-2", "confidence": "unsure"},
    ]}
    out = ex.check_extraction(data)
    assert out["question"] == "Solve" and out["question_sympy"] == ""
    s1, s2 = out["steps"]
    assert (s1["n"], s1["confidence"], s1["needs_confirm"]) == (1, 1.0, False)  # renumbered, clamped
    assert (s2["n"], s2["raw"], s2["confidence"], s2["needs_confirm"]) == (2, "x=2 or x=-2", 0.0, True)


@pytest.mark.parametrize("bad", [[], {"steps": "x=2"}, {"steps": ["x=2"]}, {"steps": [{"n": 1}]}])
def test_check_extraction_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        ex.check_extraction(bad)


# --- Samples ------------------------------------------------------------------

@pytest.mark.parametrize("name, first_error", [("correct", None), ("sign_error", 2), ("zero_product", 4)])
def test_samples_load_and_validate(name, first_error):
    data = ex.load_sample(name)
    result = validate_steps([s["sympy"] for s in data["steps"]], question=data["question_sympy"])
    assert result["first_error_step"] == first_error


def test_low_confidence_step_needs_confirming():
    steps = ex.load_sample("zero_product")["steps"]
    assert [s["needs_confirm"] for s in steps] == [False, False, True, False]


@pytest.mark.parametrize("name", ["../.env", "nope", ""])
def test_bad_sample_names_are_refused(name):
    with pytest.raises(ValueError):
        ex.load_sample(name)


# --- Reading a photo (with a fake LLM) --------------------------------------------

def test_good_reply_is_used(monkeypatch):
    fake_llm(monkeypatch, [GOOD_REPLY])
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "llm" and out["warning"] is None
    assert out["steps"][0]["sympy"] == "x**2-5*x+6=0"


def test_bad_json_is_retried_once(monkeypatch):
    prompts = fake_llm(monkeypatch, ["not json at all", GOOD_REPLY])
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "llm"
    assert len(prompts) == 2 and "not valid" in prompts[1]


def test_falls_back_to_sample_after_two_bad_replies(monkeypatch):
    fake_llm(monkeypatch, ["{oops", '{"steps": 5}'])
    out = ex.extract(PHOTO, "image/jpeg", sample="correct")
    assert out["source"] == "mock" and "valid JSON" in out["warning"]
    assert out == {**ex.load_sample("correct"), "source": "mock", "warning": out["warning"]}


def test_falls_back_to_sample_when_api_fails(monkeypatch):
    fake_llm(monkeypatch, [LLMError("quota exceeded")])
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "mock" and "quota exceeded" in out["warning"]


def test_mock_mode_never_calls_the_llm(monkeypatch):
    monkeypatch.setenv("MOCK", "1")
    fake_llm(monkeypatch, [AssertionError("LLM must not be called in mock mode")])
    assert ex.extract(PHOTO, "image/jpeg")["source"] == "mock"


@pytest.mark.parametrize("data, mime", [(b"", "image/png"), (PHOTO, "application/pdf"),
                                        (b"x" * (ex.MAX_IMAGE_BYTES + 1), "image/png")])
def test_bad_uploads_are_rejected(data, mime):
    with pytest.raises(ValueError):
        ex.extract(data, mime)


def test_missing_api_key_gives_clear_error(monkeypatch):
    from backend import llm
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        llm.ask_llm("hello")
