"""
recall.py - the warm-up question (simple spaced repetition).

When a student is picked, they first get ONE short question from
recall_questions.json. SymPy checks the answer.

  right -> shown again after 1 day, then 3, then 7 (and 7 after that)
  wrong or skipped -> shown again next session (the gap goes back to 0 days)

Never locked out: wrong -> a clue -> wrong -> a revision note -> wrong ->
"skip for today". The student can also skip at any time.
Questions about the student's own misconceptions come first.
"""

import json
from datetime import timedelta
from pathlib import Path

from backend import db
from backend.predictor import same_answer

BANK_FILE = Path(__file__).with_name("recall_questions.json")
INTERVALS = [1, 3, 7]  # days until the question comes back after each right answer


def load_bank():
    return json.loads(BANK_FILE.read_text(encoding="utf-8"))["questions"]


def find_question(question_id):
    for q in load_bank():
        if q["id"] == question_id:
            return q
    return None


def next_interval(previous_days, right):
    """Right: 1 -> 3 -> 7 -> 7 days. Wrong: 0 days (back next session)."""
    if not right:
        return 0
    for days in INTERVALS:
        if days > previous_days:
            return days
    return INTERVALS[-1]


def pick_question(student_id, today):
    """Today's warm-up, or None if nothing is due. Order: due questions about the
    student's own misconceptions, then due questions seen before, then new ones."""
    seen = {item["question_id"]: item for item in db.recall_items(student_id)}
    weak = set(db.misconception_keys(student_id))
    due = [q for q in load_bank()
           if q["id"] not in seen or seen[q["id"]]["due_date"] <= today.isoformat()]
    for q in due:
        if q["misconception"] in weak:
            return q
    for q in due:
        if q["id"] in seen:
            return q
    return due[0] if due else None


def record(student_id, question_id, result, today):
    """Save the result ("right", "wrong" or "skipped") and when the question should come back."""
    item = next((i for i in db.recall_items(student_id) if i["question_id"] == question_id), None)
    days = next_interval(item["interval_days"] if item else 0, result == "right")
    due = (today + timedelta(days=days)).isoformat()
    db.save_recall_item(student_id, question_id, days, due, result)
    return days


def answer(student_id, question_id, given, attempt, today):
    """
    Check one try (attempt 1, 2 or 3). Returns what the student sees next:
      right             -> done (right on try 1-2 counts as known; after the note, not yet)
      wrong on try 1    -> a clue
      wrong on try 2    -> a revision note
      wrong on try 3    -> done for today: it comes back next session
    """
    q = find_question(question_id)
    if q is None:
        raise ValueError("That warm-up question was not found.")
    if same_answer(given, q["answer"], q.get("must_be")):
        # Right after the revision note still counts as wrong: the note gave it away.
        days = record(student_id, question_id, "right" if attempt <= 2 else "wrong", today)
        return {"correct": True, "done": True, "next_in_days": days}
    if attempt == 1:
        return {"correct": False, "done": False, "clue": q["clue"]}
    if attempt == 2:
        return {"correct": False, "done": False, "note": q["note"]}
    record(student_id, question_id, "wrong", today)
    return {"correct": False, "done": True, "next_in_days": 0}


def skip(student_id, question_id, today):
    """Skip for today: it comes back next session. A skip is not evidence of a misconception."""
    record(student_id, question_id, "skipped", today)
