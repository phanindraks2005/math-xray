"""
extract.py - photo of the student's work -> structured steps (JSON).

The LLM only READS the handwriting here. It must copy mistakes exactly as
written; judging them is SymPy's job (validate.py).

Output shape (same for real photos and for the cached samples):
{
  "question": "Solve x² - 5x + 6 = 0",        as printed on the page
  "question_sympy": "x**2 - 5*x + 6 = 0",      what validate.py checks against
  "steps": [{"n": 1, "raw": "...", "sympy": "...", "confidence": 0.95,
             "needs_confirm": False}, ...],
  "source": "llm" or "mock",
  "model": the Gemini model that read the photo (None for samples),
  "warning": None or a message to show in the UI
}

MOCK MODE: if MOCK=1 in .env, or the LLM fails, we load samples/<name>.json
instead, so the demo never breaks.
"""

import json
import logging
import mimetypes
import re
import sys
from pathlib import Path

from backend.llm import LLMError, ask_llm, is_mock

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
DEFAULT_SAMPLE = "sign_error"
CONFIRM_BELOW = 0.7  # steps read with less confidence than this are shown grey: "Please confirm"

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

PROMPT = """You are reading a photo of a Class 10 student's maths work: a question
(a quadratic equation) and the student's handwritten attempt at solving it.

Your only job is to COPY what is written.
- Do NOT solve the question.
- Do NOT fix the student's mistakes. If they wrote something wrong, copy it wrong.
- Never add, merge, reorder or skip lines.

Reply with ONLY this JSON:
{
  "question": "the question exactly as written",
  "question_sympy": "the question's equation in SymPy syntax, e.g. x**2 - 5*x + 6 = 0",
  "steps": [
    {"n": 1, "raw": "the line exactly as written", "sympy": "the same line in SymPy syntax", "confidence": 0.95}
  ]
}

Rules:
- One entry per line of working, top to bottom, numbered from 1.
- "sympy": use ** for powers, * for multiplication and = for equals. When a line
  gives several answers, write them like "x = 4 or x = -1".
- "confidence" (0 to 1): how sure you are that you read that line correctly.
  Messy, smudged or ambiguous handwriting: below 0.7. Guessing: below 0.4.
- If you cannot read the question, use "" for "question" and "question_sympy".
- If you cannot read any working, use "steps": [].
"""


# ---------------------------------------------------------------------------
# Checking the JSON (from the LLM or from a sample file)
# ---------------------------------------------------------------------------

def check_extraction(data):
    """
    Make sure extracted data has the shape the rest of the app needs.
    Returns a cleaned copy. Raises ValueError if it is unusable.
    """
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    steps = data.get("steps")
    if not isinstance(steps, list):
        raise ValueError('"steps" must be a list')

    clean_steps = []
    for n, step in enumerate(steps, start=1):  # renumber 1, 2, 3... whatever the LLM said
        if not isinstance(step, dict):
            raise ValueError(f"step {n} is not an object")
        raw, sympy_text = step.get("raw"), step.get("sympy")
        if not isinstance(raw, str) and not isinstance(sympy_text, str):
            raise ValueError(f"step {n} has no text")
        try:
            confidence = float(step.get("confidence", 0))
        except (TypeError, ValueError):
            confidence = 0.0  # unknown confidence -> ask the student to confirm
        confidence = min(max(confidence, 0.0), 1.0)
        clean_steps.append({
            "n": n,
            "raw": raw if isinstance(raw, str) else sympy_text,
            "sympy": sympy_text if isinstance(sympy_text, str) else raw,
            "confidence": round(confidence, 2),
            "needs_confirm": confidence < CONFIRM_BELOW,
        })

    def text(key):
        value = data.get(key)
        return value.strip() if isinstance(value, str) else ""

    return {"question": text("question"), "question_sympy": text("question_sympy"), "steps": clean_steps}


# ---------------------------------------------------------------------------
# Samples (mock mode)
# ---------------------------------------------------------------------------

def list_samples():
    """Names of the cached examples in samples/, e.g. ['correct', 'sign_error', ...]."""
    return sorted(p.stem for p in SAMPLES_DIR.glob("*.json"))


def load_sample(name):
    """Load samples/<name>.json. Only simple names are allowed (no paths)."""
    if not re.fullmatch(r"[a-z0-9_]+", name or ""):
        raise ValueError(f"Bad sample name: {name!r}")
    path = SAMPLES_DIR / f"{name}.json"
    if not path.exists():
        raise ValueError(f"No sample called '{name}'. Available: {', '.join(list_samples())}")
    return check_extraction(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Reading a real photo
# ---------------------------------------------------------------------------

def check_image(image_bytes, mime_type):
    """Reject uploads we can't use, with a clear message."""
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")
    if mime_type not in ALLOWED_IMAGE_TYPES:
        raise ValueError(f"Please upload a photo (JPG, PNG, WEBP or HEIC), not '{mime_type}'.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("The photo is larger than 10 MB. Please upload a smaller one.")


def _extract_with_llm(image_bytes, mime_type):
    """Ask Gemini to read the photo. If the JSON is bad, try once more."""
    prompt = PROMPT
    for attempt in (1, 2):
        reply, model = ask_llm(prompt, image_bytes=image_bytes, mime_type=mime_type, json_output=True)
        try:
            result = check_extraction(json.loads(reply))  # json errors are ValueErrors too
            result["model"] = model  # which Gemini model actually read the photo
            return result
        except ValueError as e:
            problem = e
            prompt = PROMPT + f"\n\nYour last reply was not valid ({e}). Reply again with ONLY the JSON."
    raise LLMError(f"Gemini did not return valid JSON after 2 tries: {problem}")


def extract(image_bytes=None, mime_type="image/jpeg", sample=DEFAULT_SAMPLE):
    """
    Main entry point: photo -> steps.

    Uses the cached sample instead of the LLM when MOCK=1, when no photo is
    given, or when the LLM fails. Raises ValueError only for a bad upload
    (wrong file type, too big) or a bad sample name.
    """
    if image_bytes is not None:
        check_image(image_bytes, mime_type)  # a bad file is always reported, even in mock mode

    if is_mock() or image_bytes is None:
        result = load_sample(sample)
        result.update(source="mock", model=None,
                      warning=f"Demo mode: showing the saved example '{sample}'.")
        return result

    try:
        result = _extract_with_llm(image_bytes, mime_type)
        result.update(source="llm", warning=None)
    except LLMError as e:
        result = load_sample(sample)
        result.update(
            source="mock",
            model=None,
            warning=f"Could not read the photo ({e}). Showing the saved example '{sample}' instead.",
        )
    return result


# Try it from the command line:  python -m backend.extract path/to/photo.jpg
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m backend.extract path/to/photo.jpg")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    photo = Path(sys.argv[1])
    mime = mimetypes.guess_type(photo.name)[0] or "application/octet-stream"
    print(json.dumps(extract(photo.read_bytes(), mime), indent=2, ensure_ascii=False))
