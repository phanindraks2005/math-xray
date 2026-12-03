"""
Bug fixes for wrong verdicts (Group B): no real roots, rounded answers, unsupported
questions, leading words like "∴" or "Ans:", and steps that lose a solution.
No Gemini calls: SymPy decides everything here.
"""

import pytest
from fastapi.testclient import TestClient

from backend import tutor
from backend.llm import LLMError
from backend.main import app
from backend.tutor import respond, start_tutoring
from backend.validate import ROUNDED_NOTE, UNSUPPORTED, strip_leading, validate_steps

client = TestClient(app)
NO_REAL = "x^2 + 2x + 5 = 0"   # b^2 - 4ac = -16: no real roots (complex roots -1 ± 2i)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")

    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def statuses(result):
    return [s["status"] for s in result["steps"]]


# --- 4. No real roots ------------------------------------------------------------------------

def test_no_real_roots_wrong_step_is_still_caught():
    # Before: both lines have no REAL solutions, so this wrong step looked "valid".
    r = validate_steps([NO_REAL, "(x+1)^2 + 3 = 0"], question=NO_REAL)
    assert statuses(r) == ["valid", "first_error"] and r["final_answer"] == "incorrect"


def test_no_real_roots_correct_working_and_answer():
    r = validate_steps([NO_REAL, "(x+1)^2 + 4 = 0", "no real roots"], question=NO_REAL)
    assert statuses(r) == ["valid", "valid", "valid"] and r["final_answer"] == "correct"


@pytest.mark.parametrize("answer", ["No real roots", "no real solution", "Roots are not real",
                                    "D < 0, so no real roots", "∴ no real solutions"])
def test_no_real_roots_wordings(answer):
    r = validate_steps(["D = 4 - 20 = -16", answer], question=NO_REAL)
    assert r["final_answer"] == "correct", answer


def test_no_real_roots_is_wrong_when_there_are_roots():
    r = validate_steps(["x^2 - 5x + 6 = 0", "no real roots"], question="x^2 - 5x + 6 = 0")
    assert statuses(r) == ["valid", "first_error"] and r["final_answer"] == "incorrect"


def test_tutor_accepts_no_real_roots_as_the_final_answer():
    steps = [NO_REAL, "(x+1)^2 + 3 = 0"]
    s = start_tutoring(NO_REAL, steps, validate_steps(steps, question=NO_REAL), "en")
    respond(s, "(x+1)^2 + 4 = 0")
    respond(s, "no real roots")
    assert s["phase"] == "done"


# --- 5. Rounded decimal answers ----------------------------------------------------------------

def test_rounded_answer_is_accepted_with_a_note():
    r = validate_steps(["x^2 = 2", "x = 1.41 or x = -1.41"], question="x^2 = 2")
    assert statuses(r) == ["valid", "valid"] and r["final_answer"] == "correct"
    assert r["steps"][1]["note"] == ROUNDED_NOTE == "Correct (rounded). The exact answer is better."


def test_too_far_off_is_still_wrong():
    r = validate_steps(["x^2 = 2", "x = 1.4 or x = -1.4"], question="x^2 = 2")   # 0.014 away
    assert r["steps"][1]["status"] == "first_error" and r["final_answer"] == "incorrect"


def test_rounded_answers_on_separate_lines():
    q = "x^2 - 4x + 1 = 0"   # 2 ± sqrt(3): 3.732... and 0.2679...
    r = validate_steps([q, "x1 = 3.73", "x2 = 0.27"], question=q)
    assert r["final_answer"] == "correct"


def test_tutor_accepts_a_rounded_final_answer():
    steps = ["x^2 = 2", "x = 1.5 or x = -1.5"]
    s = start_tutoring("x^2 = 2", steps, validate_steps(steps, question="x^2 = 2"), "en")
    respond(s, "x = 1.41 or x = -1.41")
    assert s["phase"] == "done"


# --- 6. Unsupported question types ---------------------------------------------------------------

@pytest.mark.parametrize("question, steps", [
    ("sin(x) = 1/2", ["x = 30"]),                                          # trigonometry
    ("Find the 10th term of the AP 2, 5, 8", ["a = 2, d = 3", "t = 29"]),  # AP word problem
    ("Find the area of a circle of radius 7 cm", ["A = 22/7 × 49"]),       # geometry
    ("x^3 - x = 0", ["x(x^2 - 1) = 0"]),                                   # degree 3
    ("1/x + x = 2", ["1 + x^2 = 2x"]),                                     # not a polynomial
])
def test_unsupported_questions_get_the_message_and_no_red_steps(question, steps):
    r = validate_steps(steps, question=question)
    assert r["unsupported"] and r["message"] == UNSUPPORTED
    assert set(statuses(r)) == {"unclear"} and r["first_error_step"] is None


def test_unsupported_without_a_question_uses_the_first_step():
    assert validate_steps(["sin x = 0.5", "x = 30"])["unsupported"]


@pytest.mark.parametrize("question", ["x^2 - 5x + 6 = 0", "2x + 3 = 7", "Solve x^2 - 5x + 6 = 0",
                                      "ax^2 + bx + c = 0"])
def test_quadratic_and_linear_questions_are_supported(question):
    assert not validate_steps(["x = 2"], question=question).get("unsupported")


def test_api_unsupported_question_has_no_tutor_and_no_crash():
    r = client.post("/api/check", json={"question": "Find the 10th term of the AP 2, 5, 8", "steps": ["t = 29"]})
    assert r.status_code == 200
    data = r.json()
    assert data["validation"]["message"] == UNSUPPORTED and data["tutor"] is None


# --- 7. Leading words and symbols ---------------------------------------------------------------

@pytest.mark.parametrize("line", ["∴ x = 2 or x = 3", "⇒ x = 2 or x = 3", "=> x = 2 or x = 3",
                                  "Ans: x = 2 or x = 3", "Sol: x = 2 or x = 3", "hence x = 2 or x = 3",
                                  "so x = 2 or x = 3", "Therefore, x = 2 or x = 3", "∴ Ans: x = 2 or x = 3"])
def test_leading_words_are_ignored(line):
    q = "x^2 - 5x + 6 = 0"
    r = validate_steps([q, "(x - 2)(x - 3) = 0", line], question=q)
    assert statuses(r) == ["valid", "valid", "valid"] and r["final_answer"] == "correct", line


def test_leading_words_keep_single_answer_lines():
    q = "x^2 - 5x + 6 = 0"
    assert validate_steps([q, "∴ x1 = 2", "∴ x2 = 3"], question=q)["final_answer"] == "correct"


def test_words_inside_maths_are_not_touched():
    assert strip_leading("solve: x = 2") == "x = 2"
    assert strip_leading("x = 2") == "x = 2"
    assert strip_leading("sqrt(4) = 2") == "sqrt(4) = 2"   # "so" only as a whole word


# --- 8. A step that loses a solution ------------------------------------------------------------

def test_dividing_by_x_loses_a_solution():
    r = validate_steps(["x^2 = 5x", "x = 5"], question="x^2 = 5x")
    assert r["error_type"] == "lost_solution"
    assert r["steps"][1]["note"] == "A solution was lost in this step."


def test_dropping_one_root_is_lost_solution_but_a_wrong_root_is_not():
    q = "x^2 - 5x + 6 = 0"
    assert validate_steps([q, "x = 2"], question=q)["error_type"] == "lost_solution"
    assert validate_steps([q, "x = 2 or x = 4"], question=q)["error_type"] != "lost_solution"
