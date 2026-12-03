"""
Letter questions: ax^2 + bx + c = 0 and the derivation of the quadratic formula by
completing the square. Steps with letters are compared by putting in 5 seeded sets
of random numbers for a, b, c. No API calls. Run with:  pytest
"""

import pytest
from sympy import Symbol

from backend import tutor
from backend.counterexample import find_counterexample
from backend.llm import LLMError
from backend.tutor import find_leak, start_tutoring
from backend.validate import parse_step, validate_steps

a, b, c, x = Symbol("a"), Symbol("b"), Symbol("c"), Symbol("x")
Q = "ax^2+bx+c=0"
DERIVATION = [
    "ax^2+bx+c=0",
    "a(x^2 + bx/a + c/a) = 0",
    "x^2 + 2(b/(2a))x + (b/(2a))^2 - (b/(2a))^2 + c/a = 0",
    "(x + b/(2a))^2 - (b^2-4ac)/(4a^2) = 0",
    "(x + b/(2a) - sqrt(b^2-4ac)/(2a))(x + b/(2a) + sqrt(b^2-4ac)/(2a)) = 0",
    "x = (-b ± sqrt(b^2-4ac))/(2a)",
]


@pytest.fixture(autouse=True)
def llm_off(monkeypatch):
    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def check(steps):
    r = validate_steps(steps, question=Q)
    return [s["status"] for s in r["steps"]], r


# --- Parsing letters ---------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("ax", a * x), ("bx", b * x), ("4ac", 4 * a * c), ("2a", 2 * a),
    ("b/2a", b / (2 * a)), ("sqrt(b^2-4ac)", (b**2 - 4 * a * c) ** 0.5),
])
def test_letters_side_by_side_multiply(text, expected):
    got = parse_step(text)["expr"]
    assert (got - expected).subs({a: 2, b: 7, c: 3, x: 5}).evalf() == pytest.approx(0)


def test_unknown_words_are_still_refused():
    with pytest.raises(ValueError):
        parse_step("x = hello")


# --- The derivation -------------------------------------------------------------------------

def test_completing_the_square_derivation_is_all_correct():
    statuses, r = check(DERIVATION)
    assert statuses == ["valid"] * 6
    assert r["first_error_step"] is None and r["final_answer"] == "correct"


def test_dividing_by_a_is_noted():
    _, r = check(DERIVATION)
    assert "Assumes a ≠ 0" in r["steps"][1]["note"]
    assert "Assumes" not in r["steps"][2]["note"]   # only said once, where it first happens


def test_results_are_the_same_every_run():
    assert check(DERIVATION) == check(DERIVATION)


@pytest.mark.parametrize("answer", [
    "x = (-b ± sqrt(b^2-4ac))/(2a)",
    "x = -b/(2a) ± sqrt(b^2-4ac)/(2a)",            # the same answer written differently
    "x1 = (-b + sqrt(b^2-4ac))/(2a), x2 = (-b - sqrt(b^2-4ac))/(2a)",
])
def test_final_answer_in_any_equivalent_form(answer):
    statuses, r = check([Q, answer])
    assert statuses == ["valid", "valid"] and r["final_answer"] == "correct"


def test_only_one_root_is_not_finished():
    statuses, r = check([Q, "x1 = (-b + sqrt(b^2-4ac))/(2a)"])
    assert statuses == ["valid", "valid"] and r["final_answer"] == "not_finished"


# --- Broken derivations: flagged on the right line --------------------------------------------

def test_forgetting_to_subtract_the_square():
    steps = DERIVATION[:2] + ["x^2 + 2(b/(2a))x + (b/(2a))^2 + c/a = 0"] + DERIVATION[3:]
    statuses, r = check(steps)
    assert statuses[:3] == ["valid", "valid", "first_error"]
    assert r["first_error_step"] == 3 and r["final_answer"] == "correct"   # the end is still right


def test_plus_4ac_instead_of_minus_4ac():
    steps = DERIVATION[:3] + ["(x + b/(2a))^2 - (b^2+4ac)/(4a^2) = 0"]
    statuses, r = check(steps)
    assert statuses == ["valid", "valid", "valid", "first_error"]
    assert r["error_type"] == "sign_error"


def test_wrong_final_formula():
    statuses, r = check([Q, "x = (-b ± sqrt(b^2+4ac))/(2a)"])
    assert statuses == ["valid", "first_error"] and r["final_answer"] == "incorrect"


# --- Counterexample Lab and leak guard ---------------------------------------------------------

def test_lab_uses_friendly_numbers():
    cx = find_counterexample(DERIVATION[2], "(x + b/(2a))^2 - (b^2+4ac)/(4a^2) = 0")
    assert cx["message"].startswith("Try a = 1, b = -8, c = 15.")


def test_lab_never_shows_the_general_answer():
    cx = find_counterexample(DERIVATION[2], "(x + b/(2a))^2 - (b^2+4ac)/(4a^2) = 0")
    assert "sqrt(b" not in cx["message"] and "4ac" not in cx["message"]


def test_guard_blocks_the_formula_and_the_corrected_step_in_a_letter_question():
    steps = DERIVATION[:3] + ["(x + b/(2a))^2 - (b^2+4ac)/(4a^2) = 0"]
    s = start_tutoring(Q, steps, validate_steps(steps, question=Q))
    assert find_leak("So $x = (-b ± sqrt(b^2-4ac))/(2a)$.", s) is not None
    assert find_leak("It should be $(x + b/(2a))^2 - (b^2-4ac)/(4a^2) = 0$", s) is not None
    assert find_leak("Look again at the sign in front of 4ac in step 4.", s) is None


def test_number_questions_still_use_formula_lines_as_given():
    steps = ["x^2-8x+15=0", "a=1, b=-8, c=15", "x = (-b ± sqrt(b^2-4ac))/(2a)"]
    r = validate_steps(steps, question="x^2-8x+15=0")
    assert [s["status"] for s in r["steps"]] == ["valid", "given", "given"]
