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
def setup(monkeypatch, tmp_path):
    """MOCK off (whatever the local .env says), and a temporary cache folder."""
    monkeypatch.setenv("MOCK", "0")
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-tests")  # no key would mean mock mode; ask_llm is faked
    monkeypatch.setattr(ex, "CACHE_DIR", tmp_path / "cache")


def fake_llm(monkeypatch, replies):
    """Make ask_llm return these replies in order (an Exception in the list is raised).
    Returns a list that records each prompt sent."""
    prompts = []

    def fake(prompt, **kwargs):
        prompts.append(prompt)
        reply = replies[len(prompts) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply, "fake-model"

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


# --- Samples (only when picked) ----------------------------------------------------

@pytest.mark.parametrize("name, first_error", [("correct", None), ("sign_error", 2), ("zero_product", 4)])
def test_samples_load_and_validate(name, first_error):
    data = ex.load_sample(name)
    result = validate_steps([s["sympy"] for s in data["steps"]], question=data["question_sympy"])
    assert result["first_error_step"] == first_error


def test_picked_sample_is_labelled_as_a_sample():
    out = ex.extract(None, sample="zero_product")
    assert out["source"] == "sample" and out["warning"].startswith("Sample")
    assert [s["needs_confirm"] for s in out["steps"]] == [False, False, True, False]


@pytest.mark.parametrize("name", ["../.env", "nope", ""])
def test_bad_sample_names_are_refused(name):
    with pytest.raises(ValueError):
        ex.load_sample(name)


# --- Reading a photo (with a fake LLM) --------------------------------------------

def test_good_reply_is_used_and_cached(monkeypatch):
    fake_llm(monkeypatch, [GOOD_REPLY])
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "llm" and out["model"] == "fake-model" and out["warning"] is None
    assert len(list(ex.CACHE_DIR.glob("*.json"))) == 1  # saved as cache/<sha256>.json


def test_same_photo_again_uses_the_cache_without_calling_the_llm(monkeypatch):
    fake_llm(monkeypatch, [GOOD_REPLY])
    first = ex.extract(PHOTO, "image/jpeg")
    fake_llm(monkeypatch, [AssertionError("the LLM must not be called for a cached photo")])
    again = ex.extract(PHOTO, "image/jpeg")
    assert again["source"] == "llm-cached" and again["model"] == "fake-model"
    assert again["steps"] == first["steps"]


def test_cached_reading_works_in_mock_mode_too(monkeypatch):
    fake_llm(monkeypatch, [GOOD_REPLY])
    ex.extract(PHOTO, "image/jpeg")
    monkeypatch.setenv("MOCK", "1")
    assert ex.extract(PHOTO, "image/jpeg")["source"] == "llm-cached"


def test_bad_json_is_retried_once(monkeypatch):
    prompts = fake_llm(monkeypatch, ["not json at all", GOOD_REPLY])
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "llm"
    assert len(prompts) == 2 and "not valid" in prompts[1]


@pytest.mark.parametrize("replies", [
    [LLMError("429 RESOURCE_EXHAUSTED quota exceeded for gemini-3.5-flash")],  # API failure
    ["{oops", '{"steps": 5}'],                                                 # bad JSON twice
])
def test_failed_photo_gives_empty_steps_not_a_sample(monkeypatch, replies):
    fake_llm(monkeypatch, replies)
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "none" and out["steps"] == [] and out["question"] == ""
    assert out["warning"] == ex.MESSAGES["busy"]
    assert "429" not in out["warning"] and "JSON" not in out["warning"]  # no raw error text
    assert list(ex.CACHE_DIR.glob("*.json")) == []                       # failures are not cached


def test_mock_mode_never_calls_the_llm_and_never_swaps_in_a_sample(monkeypatch):
    monkeypatch.setenv("MOCK", "1")
    fake_llm(monkeypatch, [AssertionError("LLM must not be called in mock mode")])
    out = ex.extract(PHOTO, "image/jpeg")
    assert out["source"] == "none" and out["steps"] == []
    assert out["warning"] == ex.MESSAGES["offline"]


@pytest.mark.parametrize("data, mime", [(b"", "image/png"), (PHOTO, "application/pdf"),
                                        (b"x" * (ex.MAX_IMAGE_BYTES + 1), "image/png")])
def test_bad_uploads_are_rejected(data, mime):
    with pytest.raises(ValueError):
        ex.extract(data, mime)
