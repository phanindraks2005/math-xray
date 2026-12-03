"""
main.py - the web server (FastAPI). It only connects the pieces:

  photo  --/api/extract-->  extract.py   (LLM reads the handwriting)
  steps  --/api/check---->  validate.py  (SymPy finds the first broken step)
                            tutor.py     (hint ladder starts)
  reply  --/api/reply---->  tutor.py     (SymPy checks the reply, next hint)

Run from the project root:   uvicorn backend.main:app --reload
Then open http://127.0.0.1:8000
"""

import logging
import sqlite3
import uuid
from collections import OrderedDict
from pathlib import Path
from datetime import date
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from backend import db, languages, misconceptions, predictor, recall
from backend import extract as ex
from backend.llm import available_models, is_mock, mock_reason, model_list
from backend.tutor import LEVEL_NAMES, respond, set_language, start_tutoring
from backend.validate import validate_steps

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("math_xray.api")

INDEX_HTML = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
MAX_STEPS = 20
MAX_TEXT = 200

app = FastAPI(title="Math X-Ray")

# ---------------------------------------------------------------------------
# Live tutor sessions: kept in memory. Oldest ones are dropped after 200.
# Each one remembers which saved attempt (if any) its progress belongs to.
# ---------------------------------------------------------------------------

MAX_SESSIONS = 200
sessions = OrderedDict()  # session id -> (tutor state, attempt id or None)


def save_session(state, attempt_id=None):
    session_id = uuid.uuid4().hex
    sessions[session_id] = (state, attempt_id)
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return session_id


def load_session(session_id):
    """Returns (tutor state, attempt id or None)."""
    entry = sessions.get(session_id)
    if entry is None:
        raise HTTPException(404, "This session has expired. Please press 'Check my working' again.")
    return entry


def save_progress(attempt_id, state):
    """Store the tutor session's stats in the student's history. A database
    problem must never stop the tutoring, so it is only logged."""
    if attempt_id is None:
        return
    try:
        db.save_tutor_session(attempt_id, state)
    except sqlite3.Error as e:
        log.warning("Could not save tutor progress for attempt %s: %s", attempt_id, e)


def tutor_view(state):
    """The part of the tutor state the browser may see.
    Internal fields (e.g. the expected answer to the diagnostic question) stay here."""
    keys = ("phase", "level", "language", "error_type", "misconception",
            "counterexample", "wrong_label", "messages")
    view = {key: state[key] for key in keys}
    view["level_name"] = LEVEL_NAMES[state["level"]]
    if view["counterexample"]:  # the corrected piece and its value stay on the server
        hidden = ("expected", "secret", "ask")
        view["counterexample"] = {k: v for k, v in view["counterexample"].items() if k not in hidden}
    return view


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class CheckRequest(BaseModel):
    question: str = ""
    steps: list[str]
    language: str = "en"
    student_id: Optional[int] = None  # only used to SAVE history; never changes the tutor


class StudentRequest(BaseModel):
    name: str


class ReplyRequest(BaseModel):
    session_id: str
    text: str


class LanguageRequest(BaseModel):
    session_id: str
    language: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def home():
    return FileResponse(INDEX_HTML)


@app.get("/api/status")
def status():
    """Lets the page show offline mode or how many free-tier models are left, and list the samples."""
    return {"mock": is_mock(), "mock_reason": mock_reason(), "models_total": len(model_list()),
            "models_available": len(available_models()), "samples": ex.list_samples()}


@app.get("/api/languages")
def tutor_languages():
    """The tutor's languages for the menu, from languages.json (UI labels always stay English)."""
    return [{key: lang[key] for key in ("code", "name", "font", "reviewed")} for lang in languages.all_languages()]


@app.post("/api/extract")
def extract_photo(photo: Optional[UploadFile] = File(None), sample: str = Form(ex.DEFAULT_SAMPLE)):
    """Photo -> steps (or empty steps to type by hand). With no photo: the sample the student picked."""
    try:
        if photo is None:
            return ex.extract(None, sample=sample)
        return ex.extract(photo.file.read(), photo.content_type or "", sample=sample)
    except ValueError as e:  # bad file type, too big, unknown sample
        raise HTTPException(400, str(e))


@app.post("/api/check")
def check(req: CheckRequest):
    """Validate the confirmed steps with SymPy and start the tutor."""
    if not req.steps:
        raise HTTPException(400, "Please add at least one step.")
    if len(req.steps) > MAX_STEPS or any(len(s) > MAX_TEXT for s in req.steps + [req.question]):
        raise HTTPException(400, f"Please keep it to {MAX_STEPS} steps of at most {MAX_TEXT} characters.")

    if req.student_id is not None and db.get_student(req.student_id) is None:
        raise HTTPException(404, "That student was not found. Please pick a student again.")

    validation = validate_steps(req.steps, question=req.question or None)
    if validation.get("unsupported"):  # trig, AP, word problems...: say so, no tutor, nothing saved
        return {"session_id": None, "validation": validation, "tutor": None}
    try:
        state = start_tutoring(req.question, req.steps, validation, req.language)
    except ValueError as e:
        raise HTTPException(400, f"Could not read the question: {e}. Please check the question line.")

    attempt_id = None
    if req.student_id is not None:  # history only: the tutor above never saw the student
        try:
            attempt_id = db.record_attempt(req.student_id, req.question, req.steps, validation)
        except sqlite3.Error as e:
            log.warning("Could not save the attempt: %s", e)
        save_progress(attempt_id, state)
    return {"session_id": save_session(state, attempt_id), "validation": validation, "tutor": tutor_view(state)}


@app.post("/api/reply")
def reply(req: ReplyRequest):
    """The student's corrected step or answer -> SymPy check -> next message."""
    state, attempt_id = load_session(req.session_id)
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Please type your step or answer first.")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"Please keep your answer under {MAX_TEXT} characters.")
    respond(state, text)
    save_progress(attempt_id, state)
    return tutor_view(state)


@app.post("/api/language")
def language(req: LanguageRequest):
    state, _ = load_session(req.session_id)
    set_language(state, req.language)
    return tutor_view(state)


# --- Students and history (no login: just a name) -------------------------------

@app.get("/api/students")
def students():
    return db.list_students()


@app.post("/api/students")
def add_student(req: StudentRequest):
    try:
        return db.add_student(req.name)
    except ValueError as e:  # empty, too long, or a name that already exists
        raise HTTPException(400, str(e))


@app.get("/api/students/{student_id}/history")
def student_history(student_id: int):
    if db.get_student(student_id) is None:
        raise HTTPException(404, "That student was not found.")
    return db.history(student_id)


@app.get("/api/students/{student_id}/misconceptions")
def student_misconceptions(student_id: int):
    """Worked out again from the saved history every time (see misconceptions.py)."""
    if db.get_student(student_id) is None:
        raise HTTPException(404, "That student was not found.")
    return misconceptions.refresh(student_id)


@app.get("/api/concept-map")
def concept_map(student_id: Optional[int] = None):
    """The concept map, coloured for a student (or all 'not seen' for a guest), with predictions."""
    graph = predictor.load_graph()
    found, has_attempts = [], False
    if student_id is not None:
        if db.get_student(student_id) is None:
            raise HTTPException(404, "That student was not found.")
        found = misconceptions.refresh(student_id)
        has_attempts = bool(db.history(student_id))
    predictions = predictor.predict(graph, found)
    statuses = predictor.concept_statuses(graph, found, predictions, has_attempts)
    nodes = [{key: c[key] for key in ("id", "name", "chapter", "x", "y")} | {"status": statuses[c["id"]]}
             for c in graph["concepts"]]  # no answers in here
    return {"nodes": nodes, "edges": graph["edges"], "predictions": predictions}


class DiagnosticRequest(BaseModel):
    concept: str
    answer: str


@app.post("/api/diagnostic")
def diagnostic(req: DiagnosticRequest):
    """Check the answer to a concept's check question (the answer itself is never sent out)."""
    try:
        right = predictor.check_answer(predictor.load_graph(), req.concept, req.answer)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"correct": right}


# --- Recall Key: one warm-up question when a student is picked (see recall.py) ---

class RecallAnswerRequest(BaseModel):
    question_id: str
    answer: str
    attempt: int = Field(1, ge=1, le=3)  # 1st try, 2nd (after the clue), 3rd (after the note)


class RecallSkipRequest(BaseModel):
    question_id: str


@app.get("/api/students/{student_id}/recall")
def recall_next(student_id: int):
    """Today's warm-up question, or None if nothing is due. Only the text: never the answer."""
    if db.get_student(student_id) is None:
        raise HTTPException(404, "That student was not found.")
    q = recall.pick_question(student_id, date.today())
    return {"question": {"id": q["id"], "text": q["question"]} if q else None}


@app.post("/api/students/{student_id}/recall/answer")
def recall_answer(student_id: int, req: RecallAnswerRequest):
    if db.get_student(student_id) is None:
        raise HTTPException(404, "That student was not found.")
    try:
        return recall.answer(student_id, req.question_id, req.answer, req.attempt, date.today())
    except ValueError as e:  # an unknown question id
        raise HTTPException(400, str(e))


@app.post("/api/students/{student_id}/recall/skip")
def recall_skip(student_id: int, req: RecallSkipRequest):
    if db.get_student(student_id) is None:
        raise HTTPException(404, "That student was not found.")
    if recall.find_question(req.question_id) is None:
        raise HTTPException(400, "That warm-up question was not found.")
    recall.skip(student_id, req.question_id, date.today())
    return {"skipped": True}


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    """Anything we did not expect: log it, and show the student a calm message."""
    log.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side. Please try again."})
