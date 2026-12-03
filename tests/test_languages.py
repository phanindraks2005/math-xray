"""
Tests for the tutor languages (backend/languages.json + backend/templates/<code>.json).
No Gemini calls: every hint here comes from the fixed templates.
"""

import json
import re
from string import Formatter

import pytest
from fastapi.testclient import TestClient

from backend import languages, tutor
from backend.llm import LLMError
from backend.main import app
from backend.tutor import find_leak, start_tutoring, template_hint
from backend.validate import validate_steps

client = TestClient(app)
CODES = languages.codes()

Q = "x**2 - 5*x + 6 = 0"   # solutions 2 and 3
SIGN = ["x**2 - 5*x + 6 = 0", "(x + 2)*(x - 3) = 0", "x = -2 or x = 3"]
ZERO = ["x**2 - 5*x + 6 = 0", "x**2 - 5*x = -6", "x*(x - 5) = -6", "x = -6 or x - 5 = -6"]
FQ = "x^2 - 8x + 15 = 0"    # quadratic-formula working, roots 3 and 5
COEFFS = "a = 1, b = -8, c = 15"
CASES = [
    (Q, SIGN), (Q, ZERO),
    (FQ, [FQ, "a = 1, b = -8, c = -15"]),
    (FQ, [FQ, COEFFS, "x = (-8 ± sqrt(64 - 60))/2"]),
    (FQ, [FQ, COEFFS, "x = (8 ± sqrt(64 + 60))/2"]),
    (FQ, [FQ, COEFFS, "D = 64 - 30 = 34"]),
    (FQ, [FQ, "x = (-b ± sqrt(b^2 + 4ac))/(2a)"]),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")

    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def placeholders(text):
    return {name for _, name, _, _ in Formatter().parse(text) if name}


# --- The config file -----------------------------------------------------------------------

def test_the_eight_languages_and_who_is_reviewed():
    assert CODES == ["en", "hinglish", "hi", "mr", "bn", "te", "ta", "kn"]
    assert [l["code"] for l in languages.all_languages() if l["reviewed"]] == ["en", "hinglish"]
    for lang in languages.all_languages():
        assert lang["name"] and lang["prompt"] and "font" in lang


@pytest.mark.parametrize("code", CODES)
def test_every_language_has_every_template_with_the_same_placeholders(code):
    english, other = languages.templates("en"), languages.templates(code)
    for group in ("phrases", "concepts", "hints", "diagnostic"):
        assert other[group].keys() == english[group].keys(), (code, group)
        for key, text in english[group].items():
            assert placeholders(other[group][key]) == placeholders(text), (code, group, key)


@pytest.mark.parametrize("code", ["hi", "mr", "bn", "te", "ta", "kn"])
def test_new_languages_are_written_in_their_own_script(code):
    t = languages.templates(code)
    assert re.search(r"[ऀ-෿]", t["hints"]["level0"]), "should not be English or Roman script"
    assert t["hints"]["level0"] != languages.templates("en")["hints"]["level0"]


@pytest.mark.parametrize("code", CODES)
def test_maths_uses_western_digits_only(code):
    text = json.dumps(languages.templates(code), ensure_ascii=False)
    # Devanagari, Bengali, Telugu, Tamil and Kannada digits
    assert not re.search(r"[०-९০-৯౦-౯௦-௯೦-೯]", text)


# --- The leak guard on every template, in every language, at every level -----------------------

@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("question, steps", CASES)
def test_every_template_in_every_language_is_safe(code, question, steps):
    s = start_tutoring(question, steps, validate_steps(steps, question=question), code)
    assert s["language"] == code
    for level in range(5):
        s["diagnostic"] = tutor._make_diagnostic(s) if level == 2 else None
        text = template_hint(s, level)
        if s["diagnostic"]:
            text += " " + s["diagnostic"]["question"] + " " + " ".join(s["diagnostic"]["explain"].values())
        assert find_leak(text, s) is None, (code, level, text)


@pytest.mark.parametrize("code", CODES)
def test_first_hint_is_in_the_chosen_language(code):
    s = start_tutoring(Q, SIGN, validate_steps(SIGN, question=Q), code)
    assert s["messages"][-1]["text"] == languages.text(code, "hints", "level0", label="step 2")


def test_hint_prompt_names_the_language_and_standard_maths():
    s = start_tutoring(Q, SIGN, validate_steps(SIGN, question=Q), "ta")
    prompt = tutor._hint_prompt(s, 0)
    assert "Tamil, written in Tamil script" in prompt and "Western digits 0-9" in prompt


def test_unknown_language_falls_back_to_english():
    s = start_tutoring(Q, SIGN, validate_steps(SIGN, question=Q), "xx")
    assert s["language"] == "en"
    tutor.set_language(s, "zz")
    assert s["language"] == "en"


# --- Through the API -----------------------------------------------------------------------

def test_api_lists_the_languages():
    data = client.get("/api/languages").json()
    assert [l["code"] for l in data] == CODES
    assert set(data[0]) == {"code", "name", "font", "reviewed"}   # no prompts sent to the browser


def test_api_switch_to_kannada():
    d = client.post("/api/check", json={"question": Q, "steps": SIGN, "language": "en"}).json()
    r = client.post("/api/language", json={"session_id": d["session_id"], "language": "kn"})
    assert r.json()["language"] == "kn"
    r = client.post("/api/reply", json={"session_id": d["session_id"], "text": "(x+2)(x+3) = 0"})
    assert re.search(r"[ಀ-೿]", r.json()["messages"][-1]["text"])  # Kannada script
