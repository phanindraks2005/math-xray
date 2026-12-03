"""
misconceptions.py - the misconception tracker (evidence-based).

Every mistake SymPy names (error type) points to a possible misconception.
We never label a student from one mistake. The status grows with the evidence:

  observed   1 attempt with this mistake: could be a one-time slip
  suspected  2+ different attempts with it
  confirmed  3+ attempts, OR a check question about it was answered wrongly
  improving  it was already suspected, and the last 2 times the student
             fixed it alone (solved with only a level-0 nudge)

Everything is worked out again from the saved history each time, so the saved
attempts are the single source of truth.
"""

import json

from backend import db, recall

# Error type (from validate.py) -> the misconception it suggests.
MISCONCEPTIONS = {
    "sign_error": "Handling negative signs",
    "zero_product_misuse": "Zero-product rule only works when one side is 0",
    "arithmetic_error": "Calculation slips",
    "coefficient_error": "Reading a, b, c from the equation",
    "discriminant_error": "Computing b^2 - 4ac",
    "formula_error": "Remembering the quadratic formula",
}
# "unknown" mistakes are not tracked: we don't know which idea is missing.


def status(occurrences, failed_diagnostic, outcomes):
    """
    occurrences:       how many different attempts had this mistake
    failed_diagnostic: was a check question about it answered wrongly?
    outcomes:          per attempt (then per right warm-up), oldest first:
                       "alone" (fixed with only a nudge) or "helped"
    """
    earlier = len(outcomes) - 2  # results before the last two
    if outcomes[-2:] == ["alone", "alone"] and (earlier >= 2 or failed_diagnostic):
        return "improving"
    if occurrences >= 3 or failed_diagnostic:
        return "confirmed"
    if occurrences >= 2:
        return "suspected"
    return "observed"


def confidence(status_name, occurrences):
    """How sure we are (in %) that this is a real misconception, not a slip."""
    if status_name == "observed":
        return 25
    if status_name == "suspected":
        return 60
    if status_name == "improving":
        return 50
    # confirmed: 85% at 3 attempts, 5% more or less for each attempt more or fewer, at most 95%
    return min(95, 85 + 5 * (occurrences - 3))


def summary(item):
    """One sentence for the student / teacher, matching the status."""
    n = item["attempts"]  # real attempts only, not warm-up answers
    if item["status"] == "observed":
        return "Observed once, could be a slip."
    if item["status"] == "suspected":
        return f"Seen in {n} different attempts."
    if item["status"] == "improving":
        return "Fixed it alone (with just a nudge) the last 2 times."
    if item["failed_diagnostic"] and n < 3:
        times = "once" if n == 1 else f"{n} times"
        return f"Seen {times}, and a check question about it was answered wrongly."
    return f"Seen in {n} different attempts."


def track(rows, recall_rows=(), question_misconception=None):
    """
    rows: the student's attempts that had a mistake, oldest first (db.mistakes()).
    recall_rows: their warm-up results (db.recall_items()); question_misconception: question id -> key.
    Returns one entry per misconception, with its status, confidence and evidence.
    """
    found = {}
    for row in rows:
        key = row["error_type"]
        if key not in MISCONCEPTIONS:
            continue
        if key not in found:
            found[key] = {"key": key, "name": MISCONCEPTIONS[key], "evidence": [],
                          "failed_diagnostic": False, "outcomes": []}
        item = found[key]
        steps = json.loads(row["steps"])
        step = row["first_error_step"]
        item["evidence"].append({
            "attempt_id": row["id"], "date": row["created_at"][:10], "question": row["question"],
            "step": step, "line": steps[step - 1] if step and step <= len(steps) else "",
        })
        if row["diagnostic_failed"]:
            item["failed_diagnostic"] = True
        fixed_alone = row["solved"] and row["max_level"] == 0
        item["outcomes"].append("alone" if fixed_alone else "helped")

    for item in found.values():
        item["attempts"] = len(item["evidence"])  # counted before warm-up results are added

    # Warm-up results are extra evidence, but only for a misconception already seen in
    # real work (a warm-up alone never labels a student).
    for r in recall_rows:
        key = question_misconception.get(r["question_id"])
        if key not in found or r["last_result"] == "skipped":  # a skip is not evidence
            continue
        item = found[key]
        item["evidence"].append({"attempt_id": None, "date": r["updated_at"][:10],
                                 "question": f"Warm-up question ({r['last_result']})", "step": None, "line": ""})
        if r["last_result"] == "wrong":
            item["failed_diagnostic"] = True   # a check question about it was answered wrongly
        elif r["last_result"] == "right":
            item["outcomes"].append("alone")   # remembered it without help

    result = []
    for item in found.values():
        item["status"] = status(item["attempts"], item["failed_diagnostic"], item["outcomes"])
        item["confidence"] = confidence(item["status"], item["attempts"])
        item["summary"] = summary(item)
        result.append(item)
    return sorted(result, key=lambda i: -i["confidence"])


def refresh(student_id):
    """Work out the student's misconceptions from their history, save them, and return them."""
    bank = {q["id"]: q["misconception"] for q in recall.load_bank()}
    items = track(db.mistakes(student_id), db.recall_items(student_id), bank)
    db.save_misconceptions(student_id, items)
    return items
