"""
Tests for backend/tutor.py. No real API calls: the LLM is switched off (so the
safe templates are used) or replaced by a fake. Run with:  pytest
"""

import pytest

from backend import tutor
from backend.llm import LLMError
from backend.tutor import find_leak, respond, start_tutoring, template_hint, worked_example
from backend.validate import validate_steps

Q = "x**2 - 5*x + 6 = 0"   # solutions 2 and 3
SIGN = ["x**2 - 5*x + 6 = 0", "(x + 2)*(x - 3) = 0", "x = -2 or x = 3"]
ZERO = ["x**2 - 5*x + 6 = 0", "x**2 - 5*x = -6", "x*(x - 5) = -6", "x = -6 or x - 5 = -6"]


@pytest.fixture(autouse=True)
def llm_off(monkeypatch):
    """By default the LLM is unavailable, so hints come from the safe templates."""
    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def session(steps, language="en"):
    return start_tutoring(Q, steps, validate_steps(steps, question=Q), language)


def last(state):
    return state["messages"][-1]["text"]


# --- The same logic handles a quick learner and a confused learner -----------------------

def test_quick_learner_fixes_it_at_level_0():
    s = session(SIGN)
    assert s["level"] == 0 and "step 2" in last(s)
    respond(s, "(x-2)(x-3)=0")                   # fixes the step
    assert s["phase"] == "continue" and "your next step" in last(s)
    respond(s, "x=2 or x=3")                     # finishes alone
    assert s["phase"] == "done" and "Final answer checked" in last(s)
    assert max(m["level"] or 0 for m in s["messages"]) == 0


def test_confused_learner_climbs_the_ladder():
    s = session(SIGN)
    respond(s, "(x+2)(x+3)=0")
    assert s["level"] == 1                       # concept reminder
    respond(s, "(x-2)(x+3)=0")
    assert s["level"] == 2 and "x = 1" in last(s)  # diagnostic question with a number
    assert s["diagnostic"]["expected"] == "-4"     # (1-2)(1+3), computed by SymPy
    respond(s, "5")                              # wrong answer to the diagnostic
    assert s["level"] == 3 and "different numbers" in last(s)
    respond(s, "(x+2)(x-3)=0")
    assert s["level"] == 4
    respond(s, "(x+1)(x-6)=0")
    assert s["level"] == 4                       # stays at the top level
    respond(s, "(x-3)(x-2)=0")                   # finally right
    assert s["phase"] == "continue"


def test_right_answer_to_diagnostic_keeps_the_level():
    s = session(SIGN)
    respond(s, "(x+2)(x+3)=0")
    respond(s, "(x-2)(x+3)=0")                   # now at level 2
    respond(s, "-4")
    assert s["level"] == 2 and last(s).startswith("Right, it is -4")


def test_repeating_the_line_before_does_not_climb():
    s = session(SIGN)
    respond(s, "x^2-5x+6=0")
    assert s["level"] == 0 and "line before" in last(s)


def test_unreadable_reply_does_not_climb():
    s = session(SIGN)
    respond(s, "(x+2)(x-")             # maths that can't be read (a reply with no maths at all gets
    assert s["level"] == 0 and "couldn't read" in last(s)  # the next hint: see test_student_help.py)


def test_new_mistake_while_carrying_on_restarts_the_ladder():
    s = session(SIGN)
    respond(s, "(x-2)(x-3)=0")                   # fixed
    respond(s, "x=2 or x=-3")                    # new mistake on the next line
    assert s["phase"] == "fix" and s["level"] == 0
    assert s["wrong_label"] == "your new step"


def test_correct_work_is_done_at_once():
    s = session(["x**2 - 5*x + 6 = 0", "(x - 2)*(x - 3) = 0", "x = 2 or x = 3"])
    assert s["phase"] == "done"


def test_unfinished_work_continues():
    s = session(["x**2 - 5*x + 6 = 0", "(x - 2)*(x - 3) = 0"])
    assert s["phase"] == "continue"
    respond(s, "x = 3 or x = 2")
    assert s["phase"] == "done"


def test_unnamed_new_attempt_keeps_the_known_diagnosis():
    # (x+2)(x+3) is not a "one sign off" slip of the line before, but the student's
    # first mistake was a sign error, so the concept hint should still be about signs.
    s = session(SIGN)
    respond(s, "(x+2)(x+3)=0")
    assert s["error_type"] == "sign_error"
    assert "multiplying the brackets" in last(s)


def test_messages_show_school_notation_not_sympy():
    s = session(SIGN)
    respond(s, "(x+2)(x+3)=0")
    respond(s, "(x-2)(x+3)=0")
    respond(s, "7")                              # wrong answer -> explanation shown
    assert all("**" not in m["text"] for m in s["messages"] if m["role"] == "tutor")


def test_switching_language_before_answering_the_diagnostic():
    s = session(SIGN)
    respond(s, "(x+2)(x+3)=0")
    respond(s, "(x-2)(x+3)=0")                   # diagnostic asked in English
    tutor.set_language(s, "hinglish")
    respond(s, "7")
    reply = s["messages"][-2]["text"]            # [-1] is the next hint
    assert reply.startswith("Thoda galat") and "They should be equal" not in reply


# --- Worked example uses different numbers ---------------------------------------------

def test_worked_example_has_different_roots():
    s = session(SIGN)
    lines = worked_example(s)
    assert lines[-1] == "$x = 1$ or $x = 6$"     # (3, 4) is skipped: it shares the root 3
    assert find_leak(" ".join(lines), s) is None
    assert "\n$x^2 - 7x + 6 = 0$\n" in template_hint(s, 3)  # one line of maths per line


def test_zero_product_example_moves_everything_to_one_side_first():
    s = session(ZERO)
    assert s["error_type"] == "zero_product_misuse"
    assert worked_example(s)[:2] == ["$x^2 - 7x = -6$", "$x^2 - 7x + 6 = 0$"]


# --- Answer-leak guard -------------------------------------------------------------------

@pytest.mark.parametrize("hint", [
    "So x = 2.",                                 # states a solution
    "Dekho, x=2 hai",                            # also in Hinglish
    "The bracket (x - 2) is right.",             # a correct factor the student never wrote
    "It should be $(x-2)(x-3) = 0$.",            # the corrected step
    "Try $x(x - 2) - 3(x - 2) = 0$ first.",      # another correct next step
    "So $x = -6 + 8$",                           # SymPy works out that this is x = 2
    "x = 3/1",                                   # ...and that this is x = 3
])
def test_guard_catches_leaks(hint):
    assert find_leak(hint, session(SIGN)) is not None


@pytest.mark.parametrize("hint", [
    "Look again at step 2.",
    "Check $(x+2)(x-3)$ by multiplying it out.",  # the student's own (wrong) line
    "The bracket $(x-3)$ is fine.",               # the student already wrote this factor
    "Remember the question: $x^2 - 5x + 6 = 0$.",
    "Try x = 1: x^2-5x+6 = 2, but (x+2)(x-3) = -6.",  # the counterexample
    "Multiply out to get x^2 - x - 6 and compare.",
])
def test_guard_allows_safe_hints(hint):
    assert find_leak(hint, session(SIGN)) is None


@pytest.mark.parametrize("steps", [SIGN, ZERO])
@pytest.mark.parametrize("language", ["en", "hinglish"])
def test_every_template_is_safe(steps, language):
    s = session(steps, language)
    for level in range(5):
        s["diagnostic"] = tutor._make_diagnostic(s) if level == 2 else None
        text = template_hint(s, level) + (" " + s["diagnostic"]["question"] if s["diagnostic"] else "")
        assert find_leak(text, s) is None, (level, text)


# --- LLM-written hints ---------------------------------------------------------------------

def fake_llm(monkeypatch, replies):
    """Fake LLM returning these replies in order; records the prompts it was sent."""
    prompts = []

    def fake(prompt, **kwargs):
        prompts.append(prompt)
        return replies[len(prompts) - 1], "fake-model"

    monkeypatch.setattr(tutor, "ask_llm", fake)
    return prompts


def test_leaky_hint_is_regenerated_once(monkeypatch):
    prompts = fake_llm(monkeypatch, ["Easy: x = 2 or x = 3.", "Look closely at the signs in step 2."])
    s = session(SIGN)
    assert last(s) == "Look closely at the signs in step 2."
    assert s["messages"][-1]["source"] == "llm" and s["messages"][-1]["model"] == "fake-model"
    assert "rejected" in prompts[1]


def test_every_tutor_message_records_its_source():
    s = session(SIGN)                            # LLM off: hints come from templates
    respond(s, "(x-2)(x-3)=0")
    tutor_messages = [m for m in s["messages"] if m["role"] == "tutor"]
    assert all(m["source"] == "template" for m in tutor_messages)
    assert all(m["source"] is None for m in s["messages"] if m["role"] == "student")


def test_leaking_twice_falls_back_to_template(monkeypatch):
    fake_llm(monkeypatch, ["x = 2.", "It is $(x-2)(x-3) = 0$."])
    s = session(SIGN)
    assert s["messages"][-1]["source"] == "template"
    assert find_leak(last(s), s) is None


def test_prompt_never_contains_the_answer(monkeypatch):
    prompts = fake_llm(monkeypatch, ["Look again at step 2."])
    session(SIGN)
    assert "x = 2" not in prompts[0] and "(x - 2)" not in prompts[0]


def test_unknown_mistake_gets_a_labelled_guess(monkeypatch):
    fake_llm(monkeypatch, ["Possibly the student dropped the constant term.", "Look at step 2."])
    s = session(["x**2 - 5*x + 6 = 0", "x**2 = 5*x"])
    assert s["error_type"] == "unknown"
    assert s["misconception"] == {"text": "Possibly the student dropped the constant term.", "hypothesis": True}


def test_no_guess_without_the_llm():
    s = session(["x**2 - 5*x + 6 = 0", "x**2 = 5*x"])
    assert s["misconception"] is None


# --- Language -----------------------------------------------------------------------------

def test_hinglish():
    s = session(SIGN, language="hinglish")
    assert "dhyan se dekho" in last(s)
    tutor.set_language(s, "en")
    respond(s, "(x-2)(x-3)=0")
    assert "That's right" in s["messages"][-2]["text"]
