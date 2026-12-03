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
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend import extract as ex
from backend.llm import available_models, is_mock, model_list
from backend.tutor import LEVEL_NAMES, respond, set_language, start_tutoring
from backend.validate import validate_steps

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("math_xray.api")

INDEX_HTML = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
MAX_STEPS = 20
MAX_TEXT = 200

app = FastAPI(title="Math X-Ray")

# ---------------------------------------------------------------------------
# Sessions: kept in memory (no database). Oldest ones are dropped after 200.
# ---------------------------------------------------------------------------

MAX_SESSIONS = 200
sessions = OrderedDict()


def save_session(state):
    session_id = uuid.uuid4().hex
    sessions[session_id] = state
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return session_id


def load_session(session_id):
    state = sessions.get(session_id)
    if state is None:
        raise HTTPException(404, "This session has expired. Please press 'Check my working' again.")
    return state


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
    return {"mock": is_mock(), "models_total": len(model_list()),
            "models_available": len(available_models()), "samples": ex.list_samples()}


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

    validation = validate_steps(req.steps, question=req.question or None)
    try:
        state = start_tutoring(req.question, req.steps, validation, req.language)
    except ValueError as e:
        raise HTTPException(400, f"Could not read the question: {e}. Please check the question line.")
    return {"session_id": save_session(state), "validation": validation, "tutor": tutor_view(state)}


@app.post("/api/reply")
def reply(req: ReplyRequest):
    """The student's corrected step or answer -> SymPy check -> next message."""
    state = load_session(req.session_id)
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Please type your step or answer first.")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"Please keep your answer under {MAX_TEXT} characters.")
    respond(state, text)
    return tutor_view(state)


@app.post("/api/language")
def language(req: LanguageRequest):
    state = load_session(req.session_id)
    set_language(state, req.language)
    return tutor_view(state)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    """Anything we did not expect: log it, and show the student a calm message."""
    log.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side. Please try again."})
