"""
Regression tests from a real photo where CORRECT working was marked wrong:
the student wrote multiplication as dots (4.1.15, 2.1), a fraction bar, lines
starting with "=", and x1 / x2 answers on separate lines. No API calls.
Run with:  pytest
"""

import pytest

from backend import tutor
from backend.counterexample import find_counterexample
from backend.llm import LLMError
from backend.tutor import respond, start_tutoring
from backend.validate import parse_step, tidy, validate_steps

Q = "x^2-8x+15=0"   # roots 3 and 5

# Exactly as on the photo (as typed in the bug report)
PHOTO = [
    "x^2-8x+15=0",
    "a=1, b=-8, c=15",
    "x1,2 = (-b ± √(b²-4ac))/2a",
    "= (-(-8) ± √((-8)²-4.1.15))/2.1",
    "= (8 ± √(64-60))/2",
    "= (8 ± √4)/2",
    "= (8±2)/2",
    "x1 = (8+2)/2 = 10/2 = 5",
    "x2 = (8-2)/2 = 6/2 = 3",
]

# The same working the way the updated extraction prompt asks Gemini to write "sympy"
PHOTO_AS_SYMPY = [
    "x**2 - 8*x + 15 = 0",
    "a = 1, b = -8, c = 15",
    "x1,2 = (-b ± sqrt(b**2 - 4*a*c))/(2*a)",
    "= (-(-8) ± sqrt((-8)**2 - 4*1*15))/(2*1)",
    "= (8 ± sqrt(64 - 60))/2",
    "= (8 ± sqrt(4))/2",
    "= (8 ± 2)/2",
    "x1 = (8 + 2)/2 = 10/2 = 5",
    "x2 = (8 - 2)/2 = 6/2 = 3",
]


@pytest.fixture(autouse=True)
def llm_off(monkeypatch):
    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def statuses(steps, question=Q):
    r = validate_steps(steps, question=question)
    return [s["status"] for s in r["steps"]], r


@pytest.mark.parametrize("steps", [PHOTO, PHOTO_AS_SYMPY])
def test_the_photo_is_all_correct(steps):
    result, r = statuses(steps)
    assert result == ["valid", "given", "given", "valid", "valid", "valid", "valid", "valid", "valid"]
    assert r["first_error_step"] is None and r["final_answer"] == "correct"


def test_single_dot_reading_is_explained():
    _, r = statuses(PHOTO)
    assert "Read 2.1 as 2 × 1" in r["steps"][3]["note"]


def test_inline_fraction_bar_and_dot_signs():
    # "-(-8) ± √(...) / 2·1" means the whole top over the whole bottom
    steps = [Q, "a=1, b=-8, c=15", "x = -(-8) ± √((-8)² - 4·1·15) / 2·1", "= 8 ± √4 / 2", "x1 = 5", "x2 = 3"]
    result, r = statuses(steps)
    assert "first_error" not in result and r["final_answer"] == "correct"


# --- Dots -------------------------------------------------------------------------------

def test_two_or_more_dots_always_mean_multiplication():
    assert parse_step("x = 4.1.15")["parts"][0][1] == 60


@pytest.mark.parametrize("sign", ["·", "⋅", "×", "∙", "*"])
def test_every_multiplication_sign(sign):
    assert parse_step(f"x = 4{sign}1{sign}15")["parts"][0][1] == 60


def test_a_real_decimal_stays_a_decimal():
    result, r = statuses(["x^2 = 4.41", "x = 2.1 or x = -2.1"], question="x^2 = 4.41")
    assert result == ["valid", "valid"] and r["final_answer"] == "correct"
    assert "Read" not in r["steps"][1]["note"]


def test_error_only_when_both_readings_fail():
    # 2.2 is wrong as a decimal AND as 2 × 2
    result, _ = statuses([Q, "a=1, b=-8, c=15", "x = (8 ± 2)/2.2"])
    assert result[-1] == "first_error"


# --- Lines starting with "=" and chains ----------------------------------------------------

def test_continuation_after_a_discriminant_line_continues_d():
    result, _ = statuses([Q, "a=1, b=-8, c=15", "D = b^2 - 4ac", "= 64 - 60 = 4", "x = (8 ± sqrt(4))/2"])
    assert result == ["valid", "given", "valid", "valid", "valid"]


def test_chain_with_a_wrong_part_is_an_arithmetic_error():
    result, r = statuses([Q, "x = (8 ± 2)/2", "x1 = (8+2)/2 = 12/2 = 6"])
    assert result[-1] == "first_error" and r["error_type"] == "arithmetic_error"


# --- x1 / x2 on separate lines ----------------------------------------------------------

def test_only_one_root_given_is_not_finished():
    result, r = statuses([Q, "x = (8 ± 2)/2", "x1 = 5"])
    assert result == ["valid", "valid", "valid"] and r["final_answer"] == "not_finished"


def test_a_wrong_single_root_is_an_error():
    result, r = statuses([Q, "x = (8 ± 2)/2", "x1 = 4"])
    assert result[-1] == "first_error" and r["final_answer"] == "incorrect"


def test_both_roots_on_one_line_is_not_a_single_root_line():
    assert "partial" not in parse_step("x1 = 5, x2 = 3")
    assert "partial" not in parse_step("x1,2 = (8 ± 2)/2")
    assert parse_step("x₁ = 5")["partial"]


# --- Showing maths: digits are never joined ----------------------------------------------

def test_tidy_keeps_signs_between_numbers():
    assert tidy("4*1*15") == "4·1·15"
    assert tidy("x**2 - 5*x + 6") == "x^2 - 5x + 6"
    assert tidy("(-8)**2 - 4*1*15") == "(-8)^2 - 4·1·15"


def test_counterexample_labels_keep_signs_between_numbers():
    c = find_counterexample("x = 2*1*3", "x = 2*1*4")
    assert c is None or "214" not in c["message"]


# --- The tutor reads typed replies the same way -----------------------------------------------

def test_tutor_accepts_continuation_and_single_root_lines():
    steps = [Q, "a=1, b=-8, c=15", "x = (-8 ± sqrt(64-60))/2"]
    s = start_tutoring(Q, steps, validate_steps(steps, question=Q))
    respond(s, "x = (-(-8) ± sqrt((-8)^2 - 4.1.15))/2.1")   # fixed, with dots
    assert s["phase"] == "continue"
    respond(s, "= (8 ± 2)/2")                               # continues "x = ..."
    respond(s, "x1 = (8+2)/2 = 10/2 = 5")
    assert s["phase"] == "continue"                         # one answer is not enough
    respond(s, "x2 = (8-2)/2 = 6/2 = 3")
    assert s["phase"] == "done"
