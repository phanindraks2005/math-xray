"""
db.py - student profiles and history, stored in SQLite (Python's built-in sqlite3, no ORM).

IMPORTANT: the profile ONLY stores history. The tutor never reads it: hints and
hint levels still depend only on what the student replies in the current session.

The database file is data/mathxray.db (not committed: see .gitignore). Tests use
a temporary file instead, through the MATHXRAY_DB environment variable.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "mathxray.db"
MAX_NAME = 40

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id                INTEGER PRIMARY KEY,
    student_id        INTEGER NOT NULL REFERENCES students(id),
    question          TEXT NOT NULL,
    steps             TEXT NOT NULL,   -- JSON list of the checked lines
    first_error_step  INTEGER,         -- NULL when there was no mistake
    error_type        TEXT,            -- e.g. sign_error; NULL when there was no mistake
    final_status      TEXT NOT NULL,   -- correct / incorrect / not_finished / unclear
    created_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tutor_sessions (
    id          INTEGER PRIMARY KEY,
    attempt_id  INTEGER NOT NULL UNIQUE REFERENCES attempts(id),
    max_level   INTEGER NOT NULL,      -- highest hint level reached (0-4), -1 if no hints
    replies     INTEGER NOT NULL,      -- how many times the student answered the tutor
    solved      INTEGER NOT NULL,      -- 1 once the final answer was verified
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS misconceptions (   -- filled in by the misconception tracker
    id          INTEGER PRIMARY KEY,
    student_id  INTEGER NOT NULL REFERENCES students(id),
    key         TEXT NOT NULL,
    status      TEXT NOT NULL,
    confidence  REAL NOT NULL,
    evidence    TEXT NOT NULL,         -- JSON list
    updated_at  TEXT NOT NULL,
    UNIQUE (student_id, key)
);
CREATE TABLE IF NOT EXISTS recall_items (     -- filled in by the recall warm-up
    id             INTEGER PRIMARY KEY,
    student_id     INTEGER NOT NULL REFERENCES students(id),
    question_id    TEXT NOT NULL,
    interval_days  INTEGER NOT NULL,
    due_date       TEXT NOT NULL,
    last_result    TEXT,
    updated_at     TEXT NOT NULL,
    UNIQUE (student_id, question_id)
);
"""


def _now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect():
    """Open the database (creating the file and tables if needed); commit at the end."""
    path = Path(os.getenv("MATHXRAY_DB") or DEFAULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row        # rows behave like dicts: row["name"]
    con.execute("PRAGMA foreign_keys = ON")
    try:
        con.executescript(SCHEMA)
        with con:                        # commit on success, roll back on error
            yield con
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Students
# ---------------------------------------------------------------------------

def add_student(name):
    """Add a student by name (no login). Raises ValueError for an empty, long or duplicate name."""
    name = " ".join((name or "").split())
    if not name:
        raise ValueError("Please type a name.")
    if len(name) > MAX_NAME:
        raise ValueError(f"Please keep the name under {MAX_NAME} characters.")
    try:
        with connect() as con:
            cur = con.execute("INSERT INTO students (name, created_at) VALUES (?, ?)", (name, _now()))
            return {"id": cur.lastrowid, "name": name}
    except sqlite3.IntegrityError:
        raise ValueError(f"There is already a student called {name}.")


def list_students():
    with connect() as con:
        rows = con.execute("SELECT id, name FROM students ORDER BY name COLLATE NOCASE").fetchall()
    return [dict(r) for r in rows]


def get_student(student_id):
    with connect() as con:
        row = con.execute("SELECT id, name FROM students WHERE id = ?", (student_id,)).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Attempts and tutor sessions
# ---------------------------------------------------------------------------

def record_attempt(student_id, question, steps, validation):
    """Save one checked piece of work. Returns the new attempt id."""
    with connect() as con:
        cur = con.execute(
            "INSERT INTO attempts (student_id, question, steps, first_error_step, error_type,"
            " final_status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (student_id, question, json.dumps(steps), validation["first_error_step"],
             validation["error_type"], validation["final_answer"], _now()),
        )
        return cur.lastrowid


def session_stats(state):
    """What we keep from a tutor session: highest hint level, number of replies, solved."""
    levels = [m["level"] for m in state["messages"] if m["role"] == "tutor" and m["level"] is not None]
    replies = sum(1 for m in state["messages"] if m["role"] == "student")
    return {"max_level": max(levels, default=-1), "replies": replies, "solved": state["phase"] == "done"}


def save_tutor_session(attempt_id, state):
    """Create or update the stats of the tutor session for this attempt."""
    stats = session_stats(state)
    with connect() as con:
        con.execute(
            "INSERT INTO tutor_sessions (attempt_id, max_level, replies, solved, updated_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (attempt_id) DO UPDATE SET max_level = excluded.max_level,"
            " replies = excluded.replies, solved = excluded.solved, updated_at = excluded.updated_at",
            (attempt_id, stats["max_level"], stats["replies"], int(stats["solved"]), _now()),
        )


def history(student_id):
    """Past attempts, newest first, with what happened in the tutor session."""
    with connect() as con:
        rows = con.execute(
            "SELECT a.id, a.created_at, a.question, a.first_error_step, a.error_type, a.final_status,"
            "       t.max_level, t.replies, t.solved"
            " FROM attempts a LEFT JOIN tutor_sessions t ON t.attempt_id = a.id"
            " WHERE a.student_id = ? ORDER BY a.id DESC",
            (student_id,),
        ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["solved"] = bool(item["solved"]) or item["final_status"] == "correct"
        result.append(item)
    return result
