"""
Bug fixes for the student experience (Group C): never a dead end after level 4,
and "I don't know" replies get the next hint instead of counting as wrong maths.
(Photo shrinking happens in the browser; it is checked in the browser, not here.)
"""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import db, languages, tutor
from backend.llm import LLMError
from backend.main import app
from backend.tutor import find_leak, respond, start_tutoring
from backend.validate import validate_steps

client = TestClient(app)
Q = "x**2 - 5*x + 6 = 0"   # solutions 2 and 3
SIGN = ["x**2 - 5*x + 6 = 0", "(x + 2)*(x - 3) = 0", "x = -2 or x = 3"]
WRONG_FIXES = ["(x+2)(x+3) = 0", "(x-2)(x+3) = 0", "(x+1)(x-6) = 0", "(x-1)(x-6) = 0", "(x+1)(x+6) = 0"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")

    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def session(language="en"):
    return start_tutoring(Q, SIGN, validate_steps(SIGN, question=Q), language)


def last(s):
    return s["messages"][-1]["text"]


# --- 9. After level 4: a full similar example, one more try, "needs review" -----------------------

def test_still_wrong_after_level_4_shows_a_worked_example_and_the_teacher_line():
    s = session()
    for reply in WRONG_FIXES[:4]:
        respond(s, reply)
    assert s["level"] == 4 and not s.get("needs_review")
    respond(s, WRONG_FIXES[4])
    text = last(s)
    assert s["needs_review"] and s["phase"] == "fix"            # not a dead end: still working on it
    assert text.startswith(languages.text("en", "hints", "level3_intro", label="step 2"))
    assert text.endswith("Try once more, or ask your teacher about this step.")
    assert len(text.splitlines()) >= 5                          # intro, the worked lines, the last line
    assert find_leak(text, s) is None                           # different numbers: no answer given away


def test_one_more_try_after_the_example_can_still_succeed():
    s = session()
    for reply in WRONG_FIXES:
        respond(s, reply)
    respond(s, "(x-2)(x-3) = 0")
    assert "That's right" in s["messages"][-2]["text"]


@pytest.mark.parametrize("code", languages.codes())
def test_teacher_line_in_every_language_and_safe(code):
    s = session(code)
    for reply in WRONG_FIXES:
        respond(s, reply)
    assert last(s).endswith(languages.text(code, "phrases", "ask_teacher"))
    assert find_leak(last(s), s) is None


def test_history_marks_the_attempt_needs_review():
    sid = client.post("/api/students", json={"name": "Meera"}).json()["id"]
    d = client.post("/api/check", json={"question": Q, "steps": SIGN, "student_id": sid}).json()
    for reply in WRONG_FIXES:
        client.post("/api/reply", json={"session_id": d["session_id"], "text": reply})
    [row] = client.get(f"/api/students/{sid}/history").json()
    assert row["needs_review"] is True and row["solved"] is False


def test_old_database_gets_the_new_column(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as con:  # a tutor_sessions table from before this fix
        con.execute("CREATE TABLE tutor_sessions (id INTEGER PRIMARY KEY, attempt_id INTEGER UNIQUE,"
                    " max_level INTEGER, replies INTEGER, solved INTEGER, updated_at TEXT)")
    monkeypatch.setenv("MATHXRAY_DB", str(path))
    with db.connect() as con:
        columns = [r["name"] for r in con.execute("PRAGMA table_info(tutor_sessions)")]
    assert "needs_review" in columns and "diagnostic_failed" in columns


# --- 10. "I don't know" is a request for help, not a wrong answer -----------------------------------

@pytest.mark.parametrize("reply", ["I don't know", "i dont know", "idk", "?", "help", "Help me", "pata nahi",
                                   "samajh nahi aaya", "I am confused", "पता नहीं"])
def test_help_replies_give_the_next_hint(reply):
    s = session()
    respond(s, reply)
    assert s["level"] == 1 and s["messages"][-1]["level"] == 1        # the next hint
    assert not any("couldn't read" in m["text"] for m in s["messages"])
    assert not s.get("diagnostic_failed")


def test_help_during_the_number_question_is_not_a_failed_check():
    s = session()
    respond(s, WRONG_FIXES[0])
    respond(s, WRONG_FIXES[1])                  # level 2: a number question is asked
    assert s["diagnostic"]
    respond(s, "idk")
    assert s["level"] == 3 and not s.get("diagnostic_failed")


def test_maths_that_cannot_be_read_still_says_so():
    s = session()
    respond(s, "x + = 2")
    assert "couldn't read" in last(s) and s["level"] == 0


def test_help_after_the_fix_asks_for_the_next_step():
    s = session()
    respond(s, "(x-2)(x-3) = 0")               # fixed: now carrying on alone
    respond(s, "idk")
    assert last(s) == languages.text("en", "phrases", "carry_on") and s["phase"] == "continue"


def test_no_real_roots_is_an_answer_not_a_request_for_help():
    assert not tutor.asks_for_help("no real roots") and tutor.asks_for_help("no idea")
