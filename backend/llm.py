"""
llm.py - the ONLY file that talks to the LLM provider (Google Gemini).

The LLM has exactly two jobs in this app:
  1. read handwriting from a photo   (used by extract.py)
  2. write hint text                 (used by tutor.py)
It NEVER decides whether maths is correct - SymPy does that (validate.py).

To switch provider (e.g. to Claude or OpenAI), rewrite ask_llm() below.
Nothing else in the app needs to change.

FREE TIER: each Gemini model allows only a few requests per day. So we keep a
list of models (GEMINI_MODELS in .env) and rotate through them:
  * 429 "quota used up" -> remember the model as exhausted for the rest of this
    server run and move straight on to the next model
  * 503 "busy"          -> photos: one short retry, then the next model
                           hints:  the next model at once (no waiting)
  * timeout             -> photos: the next model; hints: stop (template hint)
  * other errors (bad key, bad request) -> stop: another model won't fix them
Photos try the list in order (strongest first). Hints try it in reverse
(lightest first), so the strong models' daily quota is kept for reading photos.
Full error details are logged on the server only, never shown to the student.
"""

import logging
import os
import time

from dotenv import load_dotenv

load_dotenv()  # reads LLM_API_KEY, MOCK and GEMINI_MODELS from the .env file

log = logging.getLogger("math_xray.llm")

DEFAULT_MODELS = "gemini-3.5-flash,gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash-lite"
TIMEOUT_MS = 60_000       # photos: wait up to 60 s for one request
HINT_TIMEOUT_MS = 10_000  # hints: 10 s (Gemini refuses deadlines under 10 s)
BUSY_RETRY_WAIT = 2       # photos: seconds to wait before the one retry of a busy model

exhausted = set()  # models that said "quota used up" (or "not available") during this server run


class LLMError(Exception):
    """Any problem talking to the LLM. The message is for the server log, not the student."""


def has_key():
    key = os.getenv("LLM_API_KEY", "").strip()
    return bool(key) and key != "your-key-here"


def mock_reason():
    """Why the LLM is switched off: "MOCK=1", "no API key" (e.g. a fresh clone with
    no .env), or None when it is on."""
    if os.getenv("MOCK", "0").strip() == "1":
        return "MOCK=1"
    if not has_key():
        return "no API key"
    return None


def is_mock():
    """True when the LLM is switched off (offline demo): MOCK=1, or no API key at all."""
    return mock_reason() is not None


def model_list():
    """All models from GEMINI_MODELS in .env (comma-separated, strongest first)."""
    raw = os.getenv("GEMINI_MODELS", "").strip() or DEFAULT_MODELS
    return [m.strip() for m in raw.split(",") if m.strip()]


def available_models():
    """Models not yet marked as exhausted in this server run."""
    return [m for m in model_list() if m not in exhausted]


_client = None  # created on first use, then reused


def _get_client():
    global _client
    if _client is None:
        if not has_key():
            raise LLMError("No API key: set LLM_API_KEY in the .env file (or set MOCK=1).")
        from google import genai  # imported here so tests/mock mode work without it
        _client = genai.Client(api_key=os.getenv("LLM_API_KEY").strip())
    return _client


def _try_model(model, contents, config, for_hint):
    """
    Ask ONE model. Returns (text, model) on success, or None to move on to the
    next model. Raises LLMError when no other model could do better.
    """
    from google.genai import errors

    busy_retries = 0 if for_hint else 1
    for attempt in range(busy_retries + 1):
        try:
            response = _get_client().models.generate_content(model=model, contents=contents, config=config)
        except LLMError:
            raise
        except errors.ClientError as e:  # 4xx: a problem with this request
            if e.code in (404, 429):  # quota used up / model not offered to this key
                exhausted.add(model)
                log.warning("%s skipped for the rest of this run (%s): %s", model, e.code, e)
                return None
            log.error("Gemini refused the request (%s): %s", model, e)
            raise LLMError(f"Gemini refused the request ({e.code})") from e
        except errors.ServerError as e:  # 5xx: busy or down
            log.warning("%s is busy (attempt %d): %s", model, attempt + 1, e)
            if attempt < busy_retries:
                time.sleep(BUSY_RETRY_WAIT)
            continue
        except Exception as e:  # timeout or network problem
            log.warning("%s did not answer: %s: %s", model, type(e).__name__, e)
            if for_hint:
                raise LLMError("Gemini is too slow right now") from e
            return None

        if not response.text:
            raise LLMError(f"{model} returned an empty reply (it may have been blocked)")
        log.info("Answered by %s", model)
        return response.text, model
    return None  # still busy after the retry


def ask_llm(prompt, image_bytes=None, mime_type="image/jpeg", json_output=False, for_hint=False):
    """
    Send a prompt (and optionally one image) to Gemini.

    Returns (reply_text, model_that_answered).
    json_output=True asks Gemini to reply with JSON only (we still check it ourselves).
    for_hint=True: lightest model first, one try per model, 10 s timeout.
    Raises LLMError if no model could answer (the caller then uses a fallback).
    """
    if mock_reason() == "no API key":
        raise LLMError("No API key: set LLM_API_KEY in the .env file (or set MOCK=1).")
    if is_mock():
        raise LLMError("MOCK=1 is set, so the LLM is switched off.")

    from google.genai import types

    models = available_models()
    if for_hint:
        models = models[::-1]  # lightest first: save the strong models for photos
    if not models:
        raise LLMError("Every Gemini model has used up its free quota for now.")

    contents = [prompt]
    if image_bytes is not None:
        contents.insert(0, types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
    config = types.GenerateContentConfig(
        temperature=0.2,  # low = more careful and repeatable
        response_mime_type="application/json" if json_output else "text/plain",
        http_options=types.HttpOptions(timeout=HINT_TIMEOUT_MS if for_hint else TIMEOUT_MS),
    )

    for model in models:
        answer = _try_model(model, contents, config, for_hint)
        if answer:
            return answer
    raise LLMError(f"No Gemini model could answer (tried {', '.join(models)}).")
