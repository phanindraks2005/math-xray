"""
Quadratic-formula support (validate.py, formula.py, counterexample.py, tutor.py).
Question used throughout: x^2 - 8x + 15 = 0, whose roots are 3 and 5.
No real API calls: the LLM is switched off, so hints come from templates.
Run with:  pytest
"""

import pytest

from backend import tutor
from backend.counterexample import find_counterexample
from backend.llm import LLMError
from backend.tutor import find_leak, respond, start_tutoring, template_hint
from backend.validate import parse_step, validate_steps

Q = "x^2 - 8x + 15 = 0"
COEFFS = "a = 1, b = -8, c = 15"


@pytest.fixture(autouse=True)
def llm_off(monkeypatch):
    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def check(steps):
    r = validate_steps(steps, question=Q)
    return [s["status"] for s in r["steps"]], r["error_type"], r


# --- The four required cases -----------------------------------------------------------

def test_a_correct_formula_solution():
    statuses, error, r = check([Q, COEFFS, "x = (-b ± sqrt(b^2 - 4ac))/(2a)",
                                "x = (8 ± sqrt(64 - 60))/2", "x = (8 ± 2)/2", "x = 5 or x = 3"])
    assert statuses == ["valid", "given", "given", "valid", "valid", "valid"]
    assert error is None and r["final_answer"] == "correct"


def test_b_sign_mistake_in_minus_b():
    # b = -8, so -b = 8; the student wrote -8.
    statuses, error, r = check([Q, COEFFS, "x = (-8 ± sqrt(64 - 60))/2", "x = (-8 ± 2)/2", "x = -3 or x = -5"])
    assert statuses == ["valid", "given", "first_error", "carried", "carried"]
    assert error == "sign_error" and r["final_answer"] == "incorrect"


def test_c_discriminant_computed_as_64_plus_60():
    statuses, error, _ = check([Q, COEFFS, "x = (8 ± sqrt(64 + 60))/2"])
    assert statuses == ["valid", "given", "first_error"] and error == "arithmetic_error"


def test_c_also_in_a_discriminant_line():
    statuses, error, _ = check([Q, COEFFS, "D = b^2 - 4ac = 64 + 60 = 124"])
    assert statuses == ["valid", "given", "first_error"] and error == "arithmetic_error"


def test_d_wrong_coefficient_c():
    # c = -15 instead of 15; the next line follows correctly from that wrong c.
    statuses, error, _ = check([Q, "a = 1, b = -8, c = -15", "x = (8 ± sqrt(64 + 60))/2"])
    assert statuses == ["valid", "first_error", "carried"] and error == "coefficient_error"


# --- More formula lines ----------------------------------------------------------------

def test_wrong_discriminant_value_is_a_discriminant_error():
    statuses, error, _ = check([Q, COEFFS, "D = 64 - 30 = 34"])
    assert statuses[-1] == "first_error" and error == "discriminant_error"


def test_correct_discriminant_line_is_valid_and_not_the_line_before():
    statuses, _, r = check([Q, COEFFS, "D = b^2 - 4ac = 64 - 60 = 4", "x = (8 ± sqrt(4))/2", "x = 5 or x = 3"])
    assert statuses == ["valid", "given", "valid", "valid", "valid"]
    assert r["final_answer"] == "correct"


def test_wrongly_remembered_formula():
    statuses, error, _ = check([Q, "x = (-b ± sqrt(b^2 + 4ac))/(2a)"])
    assert statuses == ["valid", "first_error"] and error == "formula_error"


def test_wrong_bottom_2a():
    statuses, error, _ = check([Q, COEFFS, "x = (8 ± 2)/4"])
    assert statuses[-1] == "first_error" and error == "arithmetic_error"


@pytest.mark.parametrize("line, final", [
    ("x1,2 = (8 ± 2)/2", "not_finished"),     # a ± line still needs working out
    ("x₁,₂ = (8 ± 2)/2", "not_finished"),
    ("x_1,2 = (8 +- 2)/2", "not_finished"),
    ("x = (8 +/- 2)/2", "not_finished"),
    ("x1, x2 = 5, 3", "correct"),
    ("x1 = 5, x2 = 3", "correct"),
])
def test_ways_of_writing_x_equals(line, final):
    statuses, _, r = check([Q, line])
    assert statuses == ["valid", "valid"] and r["final_answer"] == final


def test_value_line_without_x_equals_is_a_set_of_values():
    step = parse_step("(8 ± sqrt(64 - 60))/2")
    assert step["kind"] == "values" and set(step["values"]) == {3, 5}
    statuses, _, r = check([Q, COEFFS, "(8 ± sqrt(64 - 60))/2"])
    assert statuses == ["valid", "given", "valid"] and r["final_answer"] == "not_finished"


def test_coefficient_line_without_commas():
    assert parse_step("a=1 b=-8 c=15")["coefficients"] == (1, -8, 15)


def test_scaled_coefficients_are_still_correct():
    statuses, _, _ = check([Q, "a = -1, b = 8, c = -15"])   # the same equation times -1
    assert statuses == ["valid", "given"]


# --- Counterexample Lab: the wrong piece, never the roots ------------------------------------

def test_lab_for_minus_b():
    c = find_counterexample(COEFFS, "x = (-8 ± sqrt(64 - 60))/2")
    assert c["kind"] == "piece_check" and "-(-8) = ?" in c["message"]
    assert [r["value"] for r in c["rows"]] == ["-8", "?"] and c["expected"] == "8"


def test_lab_for_discriminant():
    c = find_counterexample(COEFFS, "x = (8 ± sqrt(64 + 60))/2")
    assert "b^2 = (-8)^2 = 64" in c["message"] and "64 - 60 = ?" in c["message"]
    assert c["expected"] == "4"


def test_lab_for_coefficient():
    c = find_counterexample(Q, "a = 1, b = -8, c = -15")
    assert "c = -15" in c["message"] and c["rows"][1]["value"] == "?" and c["expected"] == "15"


@pytest.mark.parametrize("wrong", ["a = 1, b = -8, c = -15", "x = (-8 ± sqrt(64 - 60))/2",
                                   "x = (8 ± sqrt(64 + 60))/2", "x = (8 ± 2)/4"])
def test_lab_never_shows_the_roots(wrong):
    before = Q if wrong.startswith("a") else COEFFS
    c = find_counterexample(before, wrong)
    text = c["message"] + " ".join(r["value"] for r in c["rows"])
    assert "x = 3" not in text and "x = 5" not in text


# --- Tutor and leak guard --------------------------------------------------------------------

def session(steps):
    return start_tutoring(Q, steps, validate_steps(steps, question=Q))


def test_tutor_fixes_a_coefficient_mistake():
    s = session([Q, "a = 1, b = -8, c = -15", "x = (8 ± sqrt(64 + 60))/2"])
    assert s["formula_mistake"] and s["error_type"] == "coefficient_error"
    respond(s, "a = 1, b = -8, c = 15")
    assert s["phase"] == "continue"
    respond(s, "D = 64 - 60 = 4")            # a correct side line: checked, then carry on
    assert s["phase"] == "continue" and "Correct" in s["messages"][-1]["text"]
    respond(s, "x = (8 ± 2)/2")
    respond(s, "x = 5 or x = 3")
    assert s["phase"] == "done"


def test_diagnostic_for_minus_b_uses_the_lab():
    s = session([Q, COEFFS, "x = (-8 ± sqrt(64 - 60))/2"])
    respond(s, "x = (-8 ± 2)/2")             # still wrong -> level 1
    respond(s, "x = (-8 ± 3)/2")             # still wrong -> level 2: number question
    assert s["level"] == 2 and "-(-8)" in s["messages"][-1]["text"]
    respond(s, "8")
    assert s["messages"][-1]["text"].startswith("Right, it is 8")


@pytest.mark.parametrize("hint", ["Remember c = 15 here.", "So -b = 8.", "Then $x = (8 ± 2)/2$.",
                                  "x = (8 ± sqrt(4))/2 is next"])
def test_guard_blocks_corrected_pieces_and_formula_answers(hint):
    s = session([Q, "a = 1, b = -8, c = -15", "x = (8 ± sqrt(64 + 60))/2"]) if "c =" in hint else \
        session([Q, COEFFS, "x = (-8 ± sqrt(64 - 60))/2"])
    assert find_leak(hint, s) is not None


@pytest.mark.parametrize("steps", [
    [Q, "a = 1, b = -8, c = -15"],
    [Q, COEFFS, "x = (-8 ± sqrt(64 - 60))/2"],
    [Q, COEFFS, "x = (8 ± sqrt(64 + 60))/2"],
    [Q, COEFFS, "D = 64 - 30 = 34"],
    [Q, "x = (-b ± sqrt(b^2 + 4ac))/(2a)"],
])
@pytest.mark.parametrize("language", ["en", "hinglish"])
def test_every_formula_template_is_safe(steps, language):
    s = start_tutoring(Q, steps, validate_steps(steps, question=Q), language)
    for level in range(5):
        s["diagnostic"] = tutor._make_diagnostic(s) if level == 2 else None
        text = template_hint(s, level) + (" " + s["diagnostic"]["question"] if s["diagnostic"] else "")
        assert find_leak(text, s) is None, (level, text)


def test_formula_worked_example_uses_the_formula_with_other_numbers():
    s = session([Q, COEFFS, "x = (-8 ± sqrt(64 - 60))/2"])
    lines = tutor.worked_example(s)
    # (3, 4) is skipped because 3 is a root of the question, so: x^2 - 7x + 6, roots 1 and 6
    assert lines[1] == "$a = 1$, $b = -7$, $c = 6$"
    assert lines[2] == "$b^2 - 4ac = 49 - 24 = 25$"
    assert lines[-1] == "$x = 1$ or $x = 6$"
