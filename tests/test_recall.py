"""
Tests for the Recall Key warm-up (backend/recall.py and its API routes).
Offline: SymPy checks the answers, no Gemini calls.
"""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from backend import db, recall
from backend.main import app
from backend.misconceptions import track

client = TestClient(app)
DAY = date(2026, 12, 3)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")


def new_student(name="Riya"):
    return db.add_student(name)["id"]


def saved(student_id, question_id):
    return next(i for i in db.recall_items(student_id) if i["question_id"] == question_id)


# --- 1 / 3 / 7-day gaps ----------------------------------------------------------------

@pytest.mark.parametrize("previous, right, expected", [
    (0, True, 1), (1, True, 3), (3, True, 7), (7, True, 7),   # right: 1 -> 3 -> 7 -> 7
    (3, False, 0), (7, False, 0),                              # wrong: back next session
])
def test_next_interval(previous, right, expected):
    assert recall.next_interval(previous, right) == expected


def test_right_answers_space_out_1_3_7_days():
    sid = new_student()
    today = DAY
    for gap in [1, 3, 7, 7]:
        assert recall.answer(sid, "neg_double", "8", 1, today)["next_in_days"] == gap
        assert saved(sid, "neg_double")["due_date"] == (today + timedelta(days=gap)).isoformat()
        today += timedelta(days=gap)


def test_wrong_answer_resets_the_gap():
    sid = new_student()
    recall.answer(sid, "neg_double", "8", 1, DAY)          # 1 day
    recall.answer(sid, "neg_double", "8", 1, DAY)          # 3 days
    for attempt in (1, 2, 3):
        recall.answer(sid, "neg_double", "-8", attempt, DAY)
    item = saved(sid, "neg_double")
    assert item["interval_days"] == 0 and item["due_date"] == DAY.isoformat()


# --- Which question comes first ------------------------------------------------------------

def test_new_student_gets_the_first_question_in_the_bank():
    assert recall.pick_question(new_student(), DAY)["id"] == recall.load_bank()[0]["id"]


def test_own_misconception_comes_first(monkeypatch):
    sid = new_student()
    monkeypatch.setattr(db, "misconception_keys", lambda student_id: ["coefficient_error"])
    assert recall.pick_question(sid, DAY)["misconception"] == "coefficient_error"


def test_due_question_seen_before_comes_before_new_ones():
    sid = new_student()
    recall.answer(sid, "neg_double", "8", 1, DAY)          # right: not due until tomorrow
    recall.skip(sid, "fraction_add", DAY)                   # skipped: due again today
    assert recall.pick_question(sid, DAY)["id"] == "fraction_add"


def test_nothing_due_means_no_warm_up():
    sid = new_student()
    for q in recall.load_bank():
        recall.answer(sid, q["id"], q["answer"], 1, DAY)
    assert recall.pick_question(sid, DAY) is None
    assert recall.pick_question(sid, DAY + timedelta(days=1)) is not None


# --- Never locked out: clue -> note -> skip for today ----------------------------------------

def test_clue_then_note_then_done_for_today():
    sid = new_student()
    q = recall.find_question("neg_double")
    first = recall.answer(sid, "neg_double", "-8", 1, DAY)
    assert first == {"correct": False, "done": False, "clue": q["clue"]}
    second = recall.answer(sid, "neg_double", "-8", 2, DAY)
    assert second == {"correct": False, "done": False, "note": q["note"]}
    third = recall.answer(sid, "neg_double", "-8", 3, DAY)
    assert third == {"correct": False, "done": True, "next_in_days": 0}
    assert saved(sid, "neg_double")["last_result"] == "wrong"


def test_right_after_the_clue_counts_but_after_the_note_does_not():
    sid = new_student()
    assert recall.answer(sid, "neg_double", "8", 2, DAY)["next_in_days"] == 1
    assert recall.answer(sid, "neg_times", "12", 3, DAY)["next_in_days"] == 0
    assert saved(sid, "neg_times")["last_result"] == "wrong"


def test_any_equivalent_answer_is_accepted():
    sid = new_student()
    assert recall.answer(sid, "neg_bracket", "5 - x", 1, DAY)["correct"]
    assert recall.answer(sid, "zero_product_pair", "x = -5 or x = 2", 1, DAY)["correct"]


def test_skip_brings_it_back_next_session():
    sid = new_student()
    recall.skip(sid, "neg_double", DAY)
    item = saved(sid, "neg_double")
    assert item["last_result"] == "skipped" and item["due_date"] == DAY.isoformat()


# --- Feeding the misconception tracker ---------------------------------------------------------

SIGN_ROW = {"id": 1, "created_at": "2026-12-01T10:00:00", "question": "x^2 - x - 6 = 0",
            "steps": '["x^2 - x - 6 = 0", "(x+2)(x-3) = 0"]', "first_error_step": 2,
            "error_type": "sign_error", "max_level": 2, "solved": False, "diagnostic_failed": False}
BANK = {"neg_double": "sign_error", "coefficient_b": "coefficient_error"}


def warm_up(question_id, result):
    return {"question_id": question_id, "last_result": result, "updated_at": "2026-12-03T09:00:00"}


def test_wrong_warm_up_confirms_a_misconception_already_seen():
    [item] = track([SIGN_ROW], [warm_up("neg_double", "wrong")], BANK)
    assert item["status"] == "confirmed" and len(item["evidence"]) == 2
    assert item["attempts"] == 1   # the warm-up is evidence, not an attempt


def test_warm_up_alone_never_labels_a_student():
    assert track([], [warm_up("coefficient_b", "wrong")], BANK) == []


def test_skip_is_not_evidence():
    [item] = track([SIGN_ROW], [warm_up("neg_double", "skipped")], BANK)
    assert item["status"] == "observed" and len(item["evidence"]) == 1


def test_two_right_warm_ups_after_a_suspected_misconception_mean_improving():
    rows = [SIGN_ROW, SIGN_ROW | {"id": 2}]
    [item] = track(rows, [warm_up("neg_double", "right"), warm_up("neg_double", "right")], BANK)
    assert item["status"] == "improving"


# --- Through the API ---------------------------------------------------------------------------

def test_api_next_question_never_sends_the_answer():
    sid = new_student()
    data = client.get(f"/api/students/{sid}/recall").json()
    assert set(data["question"]) == {"id", "text"}


def test_api_answer_and_skip():
    sid = new_student()
    r = client.post(f"/api/students/{sid}/recall/answer", json={"question_id": "neg_double", "answer": "-8"})
    assert r.status_code == 200 and "clue" in r.json()
    r = client.post(f"/api/students/{sid}/recall/answer",
                    json={"question_id": "neg_double", "answer": "8", "attempt": 2})
    assert r.json() == {"correct": True, "done": True, "next_in_days": 1}
    r = client.post(f"/api/students/{sid}/recall/skip", json={"question_id": "neg_times"})
    assert r.json() == {"skipped": True}


def test_api_bad_requests():
    sid = new_student()
    assert client.get("/api/students/999/recall").status_code == 404
    bad_id = client.post(f"/api/students/{sid}/recall/answer", json={"question_id": "nope", "answer": "1"})
    assert bad_id.status_code == 400
    bad_try = client.post(f"/api/students/{sid}/recall/answer",
                          json={"question_id": "neg_double", "answer": "1", "attempt": 4})
    assert bad_try.status_code == 422
