"""
Tests for the misconception tracker (backend/misconceptions.py).
No API calls; each test has its own empty database. Run with:  pytest
"""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import db, tutor
from backend.llm import LLMError
from backend.main import app
from backend.misconceptions import confidence, status, track

client = TestClient(app)
Q = "x^2 - 5x + 6 = 0"
SIGN_ERROR = [Q, "(x+2)(x-3) = 0"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")

    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


# --- Status rules -----------------------------------------------------------------------

@pytest.mark.parametrize("occurrences, failed, outcomes, expected", [
    (1, False, ["helped"], "observed"),                                   # one mistake: maybe a slip
    (2, False, ["helped", "helped"], "suspected"),                        # 2 different attempts
    (3, False, ["helped"] * 3, "confirmed"),                              # 3 attempts
    (1, True, ["helped"], "confirmed"),                                   # failed a check question
    (4, False, ["helped", "helped", "alone", "alone"], "improving"),      # suspected, then fixed alone twice
    (3, True, ["helped", "alone", "alone"], "improving"),                 # confirmed by a check, then twice alone
    (2, False, ["alone", "alone"], "suspected"),                          # never suspected BEFORE the two fixes
    (4, False, ["helped", "helped", "alone", "helped"], "confirmed"),     # not twice in a row
])
def test_status_rules(occurrences, failed, outcomes, expected):
    assert status(occurrences, failed, outcomes) == expected


@pytest.mark.parametrize("name, occurrences, expected", [
    ("observed", 1, 25), ("suspected", 2, 60), ("improving", 4, 50),
    ("confirmed", 3, 85), ("confirmed", 4, 90), ("confirmed", 9, 95),   # never above 95%
    ("confirmed", 1, 75),                                                 # confirmed by a check, little evidence
])
def test_confidence(name, occurrences, expected):
    assert confidence(name, occurrences) == expected


# --- Building the list from history ----------------------------------------------------------

def row(attempt_id, error, max_level=2, solved=False, failed=False):
    return {"id": attempt_id, "created_at": "2026-12-03T18:00:00", "question": Q,
            "steps": json.dumps(SIGN_ERROR), "first_error_step": 2, "error_type": error,
            "max_level": max_level, "solved": solved, "diagnostic_failed": failed}


def test_one_mistake_is_never_a_label():
    [item] = track([row(1, "sign_error")])
    assert item["status"] == "observed" and item["summary"] == "Observed once, could be a slip."
    assert item["name"] == "Handling negative signs"


def test_evidence_lists_each_attempt_and_the_wrong_line():
    [item] = track([row(1, "sign_error"), row(2, "sign_error")])
    assert [e["attempt_id"] for e in item["evidence"]] == [1, 2]
    assert item["evidence"][0]["line"] == "(x+2)(x-3) = 0" and item["evidence"][0]["step"] == 2


def test_unknown_mistakes_are_not_tracked():
    assert track([row(1, "unknown")]) == []


def test_separate_misconceptions_are_counted_separately():
    items = track([row(1, "sign_error"), row(2, "arithmetic_error"), row(3, "sign_error")])
    assert {i["key"]: i["status"] for i in items} == {"sign_error": "suspected", "arithmetic_error": "observed"}


def test_fixed_alone_means_solved_with_only_a_nudge():
    rows = [row(1, "sign_error"), row(2, "sign_error"),
            row(3, "sign_error", max_level=0, solved=True), row(4, "sign_error", max_level=0, solved=True)]
    assert track(rows)[0]["status"] == "improving"


# --- Through the real app ------------------------------------------------------------------

def new_student():
    return client.post("/api/students", json={"name": "Riya"}).json()["id"]


def check_and_reply(student_id, replies):
    d = client.post("/api/check", json={"question": Q, "steps": SIGN_ERROR, "student_id": student_id}).json()
    for text in replies:
        client.post("/api/reply", json={"session_id": d["session_id"], "text": text})


def mind(student_id):
    return client.get(f"/api/students/{student_id}/misconceptions").json()


def test_api_one_then_three_attempts():
    sid = new_student()
    check_and_reply(sid, [])
    assert mind(sid)[0]["status"] == "observed"
    check_and_reply(sid, [])
    check_and_reply(sid, [])
    [item] = mind(sid)
    assert item["status"] == "confirmed" and item["confidence"] == 85 and len(item["evidence"]) == 3


def test_api_failed_check_question_confirms():
    sid = new_student()
    # two wrong fixes -> level 2 asks a number question; "5" is the wrong answer
    check_and_reply(sid, ["(x+2)(x+3) = 0", "(x-2)(x+3) = 0", "5"])
    [item] = mind(sid)
    assert item["status"] == "confirmed" and item["failed_diagnostic"]


def test_api_results_are_saved_in_the_table():
    sid = new_student()
    check_and_reply(sid, [])
    mind(sid)
    with db.connect() as con:
        saved = con.execute("SELECT key, status FROM misconceptions WHERE student_id = ?", (sid,)).fetchall()
    assert [tuple(r) for r in saved] == [("sign_error", "observed")]


def test_old_database_gets_the_new_column(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)  # a tutor_sessions table as made in Phase 7
    con.execute("CREATE TABLE tutor_sessions (id INTEGER PRIMARY KEY, attempt_id INTEGER NOT NULL UNIQUE,"
                " max_level INTEGER NOT NULL, replies INTEGER NOT NULL, solved INTEGER NOT NULL,"
                " updated_at TEXT NOT NULL)")
    con.close()
    monkeypatch.setenv("MATHXRAY_DB", str(path))
    with db.connect() as con:
        columns = [r["name"] for r in con.execute("PRAGMA table_info(tutor_sessions)")]
    assert "diagnostic_failed" in columns
