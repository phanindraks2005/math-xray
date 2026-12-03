"""
extract.py - photo of the student's work -> structured steps (JSON).

The LLM only READS the handwriting here. It must copy mistakes exactly as
written; judging them is SymPy's job (validate.py).

Output shape:
{
  "question": "Solve x² - 8x + 15 = 0",       as printed on the page
  "question_sympy": "x**2 - 8*x + 15 = 0",     what validate.py checks against
  "steps": [{"n": 1, "raw": "...", "sympy": "...", "confidence": 0.95,
             "needs_confirm": False}, ...],
  "source": "llm" | "llm-cached" | "sample" | "none",
  "model": the Gemini model that read the photo (None otherwise),
  "warning": None or a short, friendly message for the UI
}

  llm         Gemini read the photo just now (and we saved the reading)
  llm-cached  the same photo was read before: loaded from cache/, NO API call
  sample      a saved example picked from the dropdown (no photo involved)
  none        the photo could not be read: empty steps so the student can
              type their working by hand. We never swap in a sample silently.
"""

import hashlib
import json
import logging
import mimetypes
import re
import sys
from pathlib import Path

from backend.llm import LLMError, ask_llm, is_mock

log = logging.getLogger("math_xray.extract")

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
CACHE_DIR = ROOT / "cache"  # saved Gemini readings (not committed: see .gitignore)
DEFAULT_SAMPLE = "sign_error"
CONFIRM_BELOW = 0.7  # steps read with less confidence than this are shown grey: "Please confirm"

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

# Messages shown to the student. Raw error text is only ever written to the server log.
MESSAGES = {
    "busy": "Couldn't read your photo right now: the AI service is busy or out of free quota. "
            "You can type your steps below, or try a sample.",
    "offline": "Photo reading is switched off (offline demo mode). "
               "You can type your steps below, or try a sample.",
    "sample": "Sample: these steps are a saved example, not read from a photo.",
}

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
- Quadratic formula working:
  - keep a line like "a = 1, b = -8, c = 15" as its own step, written exactly like that;
  - write plus-or-minus as ±, square roots as sqrt(...);
  - a fraction bar means the WHOLE top over the WHOLE bottom: put each in brackets,
    e.g. "x = (8 ± sqrt(64 - 60))/(2*1)";
  - dots between numbers in a substitution (4.1.15, 4·1·15, 2.1) mean MULTIPLICATION:
    write them as * in "sympy" (4*1*15, 2*1). A real decimal like 0.5 stays 0.5;
  - write the discriminant like "D = b**2 - 4*a*c = 64 - 60 = 4";
  - keep x1 / x2 labels ("x1 = (8+2)/2 = 10/2 = 5"), writing x₁ as x1 and x₁,₂ as x1,2;
  - a line that starts with "=" continues the line above: keep it starting with "=".
- General (letter) questions like ax^2 + bx + c = 0, e.g. deriving the formula by
  completing the square: a, b, c (and k, m, n, p, q, r) are numbers. In "sympy" write
  products with * (a*x, 4*a*c, 2*a) and put the whole bottom of a fraction in brackets:
  b/2a on the page means b/(2*a).
- "raw" is ALWAYS exactly what is written on the page (dots and all); only "sympy" is converted.
- "confidence" (0 to 1): how sure you are that you read that line correctly.
  Messy, smudged or ambiguous handwriting: below 0.7. Guessing: below 0.4.
- If you cannot read the question, use "" for "question" and "question_sympy".
- If you cannot read any working, use "steps": [].
"""


# ---------------------------------------------------------------------------
# Checking the JSON (from the LLM, the cache or a sample file)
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
# Samples (only when picked from the dropdown)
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
# Cache of real readings: the same photo is never sent to Gemini twice
# ---------------------------------------------------------------------------

def _cache_path(image_bytes):
    return CACHE_DIR / f"{hashlib.sha256(image_bytes).hexdigest()}.json"


def load_cached(image_bytes):
    """A saved reading of exactly this image, or None."""
    path = _cache_path(image_bytes)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = check_extraction(data)
    except (OSError, ValueError) as e:  # damaged cache file: ignore it
        log.warning("Ignoring cache file %s: %s", path.name, e)
        return None
    result["model"] = data.get("model")
    return result


def save_cached(image_bytes, result):
    """Save a successful reading. A failure here must never break the app."""
    keep = {key: result[key] for key in ("question", "question_sympy", "steps", "model")}
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        _cache_path(image_bytes).write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as e:
        log.warning("Could not save the reading to the cache: %s", e)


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


def _type_it_yourself(message):
    """Nothing could be read: empty steps, so the student can type their working."""
    return {"question": "", "question_sympy": "", "steps": [], "source": "none", "model": None,
            "warning": message}


def extract(image_bytes=None, mime_type="image/jpeg", sample=DEFAULT_SAMPLE):
    """
    Main entry point.
      no photo -> the chosen sample (only ever when the student picked one)
      photo    -> cached reading, else Gemini, else empty steps to type by hand
    Raises ValueError only for a bad upload (wrong type, too big) or a bad sample name.
    """
    if image_bytes is None:
        result = load_sample(sample)
        result.update(source="sample", model=None, warning=MESSAGES["sample"])
        return result

    check_image(image_bytes, mime_type)

    cached = load_cached(image_bytes)
    if cached:  # read before: no API call at all
        cached.update(source="llm-cached", warning=None)
        return cached

    if is_mock():
        return _type_it_yourself(MESSAGES["offline"])

    try:
        result = _extract_with_llm(image_bytes, mime_type)
    except LLMError as e:
        log.warning("Could not read the photo: %s", e)  # full reason: server log only
        return _type_it_yourself(MESSAGES["busy"])

    save_cached(image_bytes, result)
    result.update(source="llm", warning=None)
    return result


# Try it from the command line:  python -m backend.extract path/to/photo.jpg
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m backend.extract path/to/photo.jpg")
    photo = Path(sys.argv[1])
    mime = mimetypes.guess_type(photo.name)[0] or "application/octet-stream"
    print(json.dumps(extract(photo.read_bytes(), mime), indent=2, ensure_ascii=False))
