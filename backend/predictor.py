"""
predictor.py - the concept map and the future-mistake predictor.

The map is a small hand-written file, concepts.json: 12 Class 10 concepts and
edges [A, B] meaning "B builds on A".

Prediction (a HYPOTHESIS, not a result): if a misconception is suspected or
confirmed, the concepts that build on its concept are at risk too. We follow
ONE edge, and the confidence is lower than the misconception's own (60% of it).

Check questions exist only for quadratic-related concepts, where SymPy can
check the answer. Other chapters show "diagnostic coming soon".
"""

import json
from pathlib import Path

from backend.validate import LETTERS, equivalent, parse_step

GRAPH_FILE = Path(__file__).with_name("concepts.json")
PREDICTION_SHARE = 0.6  # a prediction is less certain than the evidence it comes from


def load_graph():
    return json.loads(GRAPH_FILE.read_text(encoding="utf-8"))


def find_concept(graph, concept_id):
    for concept in graph["concepts"]:
        if concept["id"] == concept_id:
            return concept
    return None


def predict(graph, misconceptions):
    """For each suspected/confirmed misconception, list the concepts one edge away."""
    predictions = []
    for item in misconceptions:
        if item["status"] not in ("suspected", "confirmed"):
            continue  # observed once (maybe a slip) or improving: no prediction
        home = graph["misconception_concepts"].get(item["key"])
        for start, end in graph["edges"]:
            if start != home:
                continue
            concept = find_concept(graph, end)
            diagnostic = concept["diagnostic"]
            n = len(item["evidence"])
            predictions.append({
                "concept": concept["id"],
                "concept_name": concept["name"],
                "chapter": concept["chapter"],
                "because_of": item["name"],
                "evidence": f"{item['status'].capitalize()}: seen in {n} attempt{'' if n == 1 else 's'}",
                "confidence": round(item["confidence"] * PREDICTION_SHARE),
                "question": diagnostic["question"] if diagnostic else None,  # never the answer
            })
    return sorted(predictions, key=lambda p: -p["confidence"])


def concept_statuses(graph, misconceptions, predictions, has_attempts):
    """
    Colour of each box on the map:
      misconception  home of a suspected/confirmed misconception
      at_risk        predicted (one edge away from a misconception)
      ok             practised: the quadratics the student checked, or a mistake
                     seen only once / now improving
      not_seen       nothing known yet
    """
    statuses = {c["id"]: "not_seen" for c in graph["concepts"]}
    if has_attempts:
        statuses["quadratic_equations"] = "ok"
    for item in misconceptions:
        home = graph["misconception_concepts"].get(item["key"])
        if item["status"] in ("observed", "improving") and statuses[home] == "not_seen":
            statuses[home] = "ok"
    for p in predictions:
        statuses[p["concept"]] = "at_risk"
    for item in misconceptions:  # strongest last, so it wins
        if item["status"] in ("suspected", "confirmed"):
            statuses[graph["misconception_concepts"][item["key"]]] = "misconception"
    return statuses


def same_answer(given_text, expected_text, must_be=None):
    """Is the student's answer the same as the expected one (any equivalent form)? SymPy decides."""
    try:
        given = parse_step(given_text)
    except ValueError:
        return False  # unreadable counts as not right
    right = bool(equivalent(parse_step(expected_text), given, LETTERS["x"]))
    if right and must_be == "product":  # "factorise": x^2 - 7x + 12 itself is not enough
        right = given["kind"] == "expr" and given["expr"].is_Mul
    return right


def check_answer(graph, concept_id, answer):
    """Is the answer to a concept's check question right?"""
    concept = find_concept(graph, concept_id)
    if concept is None or concept["diagnostic"] is None:
        raise ValueError("There is no check question for that concept yet.")
    return same_answer(answer, concept["diagnostic"]["answer"], concept["diagnostic"].get("must_be"))
