"""
End-to-end tests of the web API (backend/main.py) in offline mode (MOCK=1):
no real Gemini calls. Run with:  pytest
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MOCK", "1")


def check(steps, question="x^2 - 5x + 6 = 0"):
    r = client.post("/api/check", json={"question": question, "steps": steps, "language": "en"})
    assert r.status_code == 200, r.text
    return r.json()


def reply(session_id, text):
    r = client.post("/api/reply", json={"session_id": session_id, "text": text})
    assert r.status_code == 200, r.text
    return r.json()


def test_home_page_is_served():
    r = client.get("/")
    assert r.status_code == 200 and "Math X-Ray" in r.text


def test_status_reports_mock_mode_models_and_samples():
    data = client.get("/api/status").json()
    assert data["mock"] is True and data["mock_reason"] == "MOCK=1"
    assert data["models_total"] == 5 and data["models_available"] <= 5
    assert data["samples"] == ["correct", "sign_error", "zero_product"]


def test_no_key_and_no_mock_setting_means_offline_demo(monkeypatch):
    monkeypatch.delenv("MOCK", raising=False)   # like a fresh clone: no .env at all
    monkeypatch.setenv("LLM_API_KEY", "")
    data = client.get("/api/status").json()
    assert data["mock"] is True and data["mock_reason"] == "no API key"
    png = bytes([0x89]) + b"PNG" + bytes([13, 10, 26, 10]) + b"0" * 100   # a PNG header, then filler
    r = client.post("/api/extract", files={"photo": ("p.png", png, "image/png")})
    assert r.status_code == 200 and r.json()["source"] == "none"   # type-it-yourself, no crash


def test_try_a_sample():
    data = client.post("/api/extract", data={"sample": "zero_product"}).json()
    assert data["source"] == "sample" and data["warning"].startswith("Sample")
    assert [s["needs_confirm"] for s in data["steps"]] == [False, False, True, False]


def test_uploaded_photo_that_cannot_be_read_gives_empty_steps_not_a_sample(tmp_path, monkeypatch):
    from backend import extract as ex
    monkeypatch.setattr(ex, "CACHE_DIR", tmp_path)       # make sure nothing is cached
    r = client.post("/api/extract", files={"photo": ("work.jpg", b"jpeg-bytes", "image/jpeg")})
    data = r.json()
    assert r.status_code == 200 and data["source"] == "none" and data["steps"] == []
    assert "type your steps" in data["warning"]


def test_typed_formula_working_end_to_end():
    data = check(["x^2 - 8x + 15 = 0", "a = 1, b = -8, c = 15", "x = (-8 ± sqrt(64 - 60))/2"],
                 question="x^2 - 8x + 15 = 0")
    assert [s["status"] for s in data["validation"]["steps"]] == ["valid", "given", "first_error"]
    cx = data["tutor"]["counterexample"]
    assert cx["kind"] == "piece_check" and "-(-8)" in cx["message"]
    assert "expected" not in cx and "secret" not in cx   # the corrected value stays on the server


def test_wrong_file_type_gets_a_clear_message():
    r = client.post("/api/extract", files={"photo": ("work.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 400 and "photo" in r.json()["detail"]


def test_full_flow_from_check_to_solved():
    data = check(["x^2 - 5x + 6 = 0", "(x+2)(x-3) = 0", "x = -2 or x = 3"])
    v, t = data["validation"], data["tutor"]
    assert [s["status"] for s in v["steps"]] == ["valid", "first_error", "carried"]
    assert v["final_answer"] == "incorrect"
    assert t["level"] == 0 and t["error_type"] == "sign_error" and t["counterexample"]["x"] == 1

    t = reply(data["session_id"], "(x-2)(x-3) = 0")
    assert t["phase"] == "continue"
    t = reply(data["session_id"], "x = 2 or x = 3")
    assert t["phase"] == "done"


def test_internal_tutor_fields_stay_on_the_server():
    data = check(["x^2 - 5x + 6 = 0", "(x+2)(x-3) = 0"])
    reply(data["session_id"], "(x+2)(x+3) = 0")
    t = reply(data["session_id"], "(x-2)(x+3) = 0")      # level 2: a diagnostic question
    assert t["level"] == 2
    assert "diagnostic" not in t and "before" not in t and "question" not in t


def test_every_tutor_message_has_a_source():
    data = check(["x^2 - 5x + 6 = 0", "(x+2)(x-3) = 0"])
    assert all(m["source"] in ("llm", "template") for m in data["tutor"]["messages"])


def test_language_switch():
    data = check(["x^2 - 5x + 6 = 0", "(x+2)(x-3) = 0"])
    r = client.post("/api/language", json={"session_id": data["session_id"], "language": "hinglish"})
    assert r.json()["language"] == "hinglish"
    t = reply(data["session_id"], "(x+2)(x+3) = 0")
    assert "Har step" in t["messages"][-1]["text"] or "Factorise" in t["messages"][-1]["text"]


@pytest.mark.parametrize("path, body, status", [
    ("/api/reply", {"session_id": "nope", "text": "x=1"}, 404),
    ("/api/check", {"question": "", "steps": []}, 400),
    ("/api/check", {"question": "x^2 ?? 5", "steps": ["x = 2"]}, 400),
])
def test_friendly_errors(path, body, status):
    r = client.post(path, json=body)
    assert r.status_code == status and r.json()["detail"]


def test_empty_reply_is_refused():
    data = check(["x^2 - 5x + 6 = 0", "(x+2)(x-3) = 0"])
    r = client.post("/api/reply", json={"session_id": data["session_id"], "text": "  "})
    assert r.status_code == 400 and "type" in r.json()["detail"]
