"""
Tests for student profiles and history (backend/db.py and the API routes).
Every test uses its own empty database file (see conftest.py). Run with:  pytest
"""

import pytest
from fastapi.testclient import TestClient

from backend import db, tutor
from backend.llm import LLMError
from backend.main import app

client = TestClient(app)
Q = "x^2 - 5x + 6 = 0"
WRONG = [Q, "(x+2)(x-3) = 0", "x = -2 or x = 3"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")

    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


# --- db.py ------------------------------------------------------------------------------

def test_add_and_list_students():
    db.add_student("Riya")
    db.add_student("  aman   kumar ")          # extra spaces are tidied
    assert [s["name"] for s in db.list_students()] == ["aman kumar", "Riya"]


@pytest.mark.parametrize("name", ["", "   ", "x" * 41])
def test_bad_names_are_refused(name):
    with pytest.raises(ValueError):
        db.add_student(name)


def test_duplicate_names_are_refused_ignoring_case():
    db.add_student("Riya")
    with pytest.raises(ValueError, match="already"):
        db.add_student("riya")


def test_session_stats_from_the_conversation():
    state = {"phase": "done", "messages": [
        {"role": "tutor", "level": 0}, {"role": "student", "level": None},
        {"role": "tutor", "level": 1}, {"role": "student", "level": None},
        {"role": "tutor", "level": None},          # a check message, not a hint
    ]}
    assert db.session_stats(state) == {"max_level": 1, "replies": 2, "solved": True, "diagnostic_failed": False,
                                       "needs_review": False}


def test_no_hints_means_level_minus_one():
    assert db.session_stats({"phase": "done", "messages": []})["max_level"] == -1


def test_history_is_newest_first_with_session_stats():
    sid = db.add_student("Riya")["id"]
    v1 = {"first_error_step": 2, "error_type": "sign_error", "final_answer": "incorrect"}
    v2 = {"first_error_step": None, "error_type": None, "final_answer": "correct"}
    first = db.record_attempt(sid, Q, WRONG, v1)
    db.save_tutor_session(first, {"phase": "fix", "messages": [{"role": "tutor", "level": 0}]})
    db.save_tutor_session(first, {"phase": "done", "messages": [   # updated, not duplicated
        {"role": "tutor", "level": 0}, {"role": "student", "level": None}, {"role": "tutor", "level": 2}]})
    db.record_attempt(sid, Q, [Q], v2)
    rows = db.history(sid)
    assert [r["final_status"] for r in rows] == ["correct", "incorrect"]
    assert (rows[1]["max_level"], rows[1]["replies"], rows[1]["solved"]) == (2, 1, True)
    assert rows[0]["solved"] is True             # no mistake at all counts as solved


def test_history_belongs_to_one_student():
    a, b = db.add_student("A")["id"], db.add_student("B")["id"]
    db.record_attempt(a, Q, [Q], {"first_error_step": None, "error_type": None, "final_answer": "correct"})
    assert len(db.history(a)) == 1 and db.history(b) == []


# --- API --------------------------------------------------------------------------------

def check(steps, student_id=None):
    r = client.post("/api/check", json={"question": Q, "steps": steps, "student_id": student_id})
    assert r.status_code == 200, r.text
    return r.json()


def test_api_students():
    r = client.post("/api/students", json={"name": "Riya"})
    assert r.status_code == 200 and r.json()["name"] == "Riya"
    assert client.post("/api/students", json={"name": "riya"}).status_code == 400
    assert [s["name"] for s in client.get("/api/students").json()] == ["Riya"]


def test_checking_with_a_student_saves_history_and_tutor_progress():
    sid = client.post("/api/students", json={"name": "Riya"}).json()["id"]
    data = check(WRONG, sid)
    client.post("/api/reply", json={"session_id": data["session_id"], "text": "(x+2)(x+3) = 0"})  # wrong: level 1
    client.post("/api/reply", json={"session_id": data["session_id"], "text": "(x-2)(x-3) = 0"})  # fixed
    client.post("/api/reply", json={"session_id": data["session_id"], "text": "x = 2 or x = 3"})  # solved
    [row] = client.get(f"/api/students/{sid}/history").json()
    assert row["error_type"] == "sign_error" and row["first_error_step"] == 2
    assert (row["max_level"], row["replies"], row["solved"]) == (1, 3, True)


def test_guest_work_is_not_saved():
    check(WRONG)
    sid = client.post("/api/students", json={"name": "Riya"}).json()["id"]
    assert client.get(f"/api/students/{sid}/history").json() == []


def test_unknown_student_is_a_clear_error():
    r = client.post("/api/check", json={"question": Q, "steps": WRONG, "student_id": 999})
    assert r.status_code == 404 and "student" in r.json()["detail"]
    assert client.get("/api/students/999/history").status_code == 404


# --- The rule that matters: the profile never changes the tutor ----------------------------

def test_tutor_behaves_the_same_for_every_student_and_for_a_guest():
    riya = client.post("/api/students", json={"name": "Riya"}).json()["id"]
    aman = client.post("/api/students", json={"name": "Aman"}).json()["id"]
    # Give Riya a long history of struggling first
    for _ in range(3):
        d = check(WRONG, riya)
        client.post("/api/reply", json={"session_id": d["session_id"], "text": "(x+2)(x+3) = 0"})

    replies = ["(x+2)(x+3) = 0", "(x-2)(x+3) = 0", "5"]
    conversations = []
    for student in (riya, aman, None):
        d = check(WRONG, student)
        for text in replies:
            last = client.post("/api/reply", json={"session_id": d["session_id"], "text": text}).json()
        conversations.append([(m["role"], m["level"], m["text"]) for m in last["messages"]])
    assert conversations[0] == conversations[1] == conversations[2]
