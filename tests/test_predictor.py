"""
Tests for the concept map and the predictor (backend/concepts.json, backend/predictor.py).
No API calls; each test has its own empty database. Run with:  pytest
"""

import pytest
from fastapi.testclient import TestClient

from backend import tutor
from backend.llm import LLMError
from backend.main import app
from backend.misconceptions import MISCONCEPTIONS
from backend.predictor import (PREDICTION_SHARE, check_answer, concept_statuses, find_concept,
                               load_graph, predict)

client = TestClient(app)
GRAPH = load_graph()
QUADRATIC_CHAPTERS = ("Ch 2 Polynomials", "Ch 4 Quadratics")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")

    def off(*args, **kwargs):
        raise LLMError("LLM switched off for tests")
    monkeypatch.setattr(tutor, "ask_llm", off)


def item(key, status, confidence=60, attempts=2):
    return {"key": key, "name": MISCONCEPTIONS[key], "status": status, "confidence": confidence,
            "evidence": [{}] * attempts}


# --- The graph file -----------------------------------------------------------------------

def test_graph_has_about_12_concepts_and_valid_edges():
    ids = {c["id"] for c in GRAPH["concepts"]}
    assert len(ids) == len(GRAPH["concepts"]) == 12
    assert all(a in ids and b in ids for a, b in GRAPH["edges"])


def test_every_misconception_has_a_concept():
    assert set(GRAPH["misconception_concepts"]) == set(MISCONCEPTIONS)
    assert all(find_concept(GRAPH, c) for c in GRAPH["misconception_concepts"].values())


def test_check_questions_only_where_sympy_can_check_them():
    for c in GRAPH["concepts"]:
        if c["diagnostic"]:
            assert c["chapter"] in QUADRATIC_CHAPTERS, c["id"]
            assert check_answer(GRAPH, c["id"], c["diagnostic"]["answer"]), c["id"]  # its own answer is right
    assert find_concept(GRAPH, "trig_expressions")["diagnostic"] is None   # no fake coverage


# --- Predictions ----------------------------------------------------------------------------

def test_suspected_sign_errors_predict_the_concepts_that_build_on_negative_numbers():
    preds = predict(GRAPH, [item("sign_error", "suspected", confidence=60)])
    assert {p["concept"] for p in preds} == {"identities", "coefficients", "trig_expressions"}
    assert all(p["confidence"] == round(60 * PREDICTION_SHARE) for p in preds)   # lower than 60
    assert all(p["because_of"] == "Handling negative signs" for p in preds)


@pytest.mark.parametrize("status", ["observed", "improving"])
def test_no_predictions_from_a_single_slip_or_an_improving_misconception(status):
    assert predict(GRAPH, [item("sign_error", status)]) == []


def test_other_chapters_have_no_check_question():
    preds = {p["concept"]: p for p in predict(GRAPH, [item("sign_error", "confirmed", 85, 3)])}
    assert preds["trig_expressions"]["question"] is None
    assert preds["coefficients"]["question"].startswith("In 3x^2")


def test_predictions_never_include_the_answer():
    preds = predict(GRAPH, [item("zero_product_misuse", "confirmed", 85, 3)])
    assert preds and all("answer" not in p for p in preds)


# --- Box colours -----------------------------------------------------------------------------

def test_concept_statuses():
    found = [item("sign_error", "confirmed", 85, 3), item("arithmetic_error", "observed", 25, 1)]
    statuses = concept_statuses(GRAPH, found, predict(GRAPH, found), has_attempts=True)
    assert statuses["negative_numbers"] == "misconception"
    assert statuses["coefficients"] == "at_risk"
    assert statuses["arithmetic"] == "ok"                 # seen once: not a label
    assert statuses["quadratic_equations"] == "ok"        # practised
    assert statuses["ap_formulas"] == "not_seen"


def test_a_guest_sees_everything_as_not_seen():
    assert set(concept_statuses(GRAPH, [], [], has_attempts=False).values()) == {"not_seen"}


# --- Checking answers with SymPy ----------------------------------------------------------------

@pytest.mark.parametrize("concept, answer, right", [
    ("zero_product", "x = -5 or x = 2", True),       # any order
    ("zero_product", "2, -5", True),                 # just the values
    ("zero_product", "x = 2", False),                # one is missing
    ("identities", "x^2 - 6x + 9", True),
    ("identities", "x^2 + 9", False),                # the classic mistake
    ("factorisation", "(x-4)(x-3)", True),
    ("factorisation", "x^2 - 7x + 12", False),       # right value, but not factorised
    ("discriminant", "25", True),
    ("discriminant", "hello", False),                # unreadable is just wrong
])
def test_check_answer(concept, answer, right):
    assert check_answer(GRAPH, concept, answer) is right


def test_no_check_question_is_a_clear_error():
    with pytest.raises(ValueError):
        check_answer(GRAPH, "trig_expressions", "1")


# --- Through the real app --------------------------------------------------------------------

def test_api_concept_map_for_a_student():
    sid = client.post("/api/students", json={"name": "Riya"}).json()["id"]
    for _ in range(2):  # two sign errors -> suspected
        client.post("/api/check", json={"question": "x^2-5x+6=0", "steps": ["x^2-5x+6=0", "(x+2)(x-3)=0"],
                                        "student_id": sid})
    data = client.get(f"/api/concept-map?student_id={sid}").json()
    statuses = {n["id"]: n["status"] for n in data["nodes"]}
    assert statuses["negative_numbers"] == "misconception" and statuses["identities"] == "at_risk"
    assert "answer" not in str(data)                     # answers stay on the server


def test_api_diagnostic():
    assert client.post("/api/diagnostic", json={"concept": "discriminant", "answer": "25"}).json() == {"correct": True}
    assert client.post("/api/diagnostic", json={"concept": "ap_formulas", "answer": "1"}).status_code == 400
