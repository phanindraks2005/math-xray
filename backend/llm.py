"""
llm.py - the ONLY file that talks to the LLM provider (Google Gemini).

The LLM has exactly two jobs in this app:
  1. read handwriting from a photo   (used by extract.py)
  2. write hint text                 (used by tutor.py, Phase 4)
It NEVER decides whether maths is correct - SymPy does that (validate.py).

To switch provider (e.g. to Claude or OpenAI), rewrite ask_llm() below.
Nothing else in the app needs to change.

Two settings:
  * Reading photos (default): main model, then a fallback model, 2 retries each,
    60 s timeout. Slow is fine here - a good reading matters most.
  * Hints (for_hint=True): one quick model, 1 retry, 10 s timeout. If it fails,
    tutor.py shows a safe template hint instead, so the student never waits long.
"""

import logging
import os
import time

from dotenv import load_dotenv

load_dotenv()  # reads LLM_API_KEY, MOCK and the model names from the .env file

log = logging.getLogger("math_xray.llm")

DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_FALLBACK_MODEL = "gemini-3.8-flash"
DEFAULT_HINT_MODEL = "gemini-3.5-flash-lite"

TIMEOUT_MS = 60_000   # photos: give up on a single request after 60 seconds
RETRY_WAITS = [2, 5]  # photos: if busy, wait 2s and retry, then 5s and retry once more
HINT_TIMEOUT_MS = 10_000  # hints: give up after 10 s (Gemini refuses deadlines under 10 s)
HINT_RETRY_WAITS = [1]   # hints: if busy, wait 1s and retry once


class LLMError(Exception):
    """Any problem talking to the LLM (no key, network down, quota, ...)."""


def is_mock():
    """True when MOCK=1 in .env: skip the LLM entirely (offline demo)."""
    return os.getenv("MOCK", "0").strip() == "1"


def models_to_try():
    """[main model, fallback model] from .env (GEMINI_MODEL, GEMINI_FALLBACK_MODEL)."""
    main = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or DEFAULT_FALLBACK_MODEL
    return [main] if fallback == main else [main, fallback]


def hint_model():
    """The quick model used for hints (GEMINI_HINT_MODEL in .env)."""
    return os.getenv("GEMINI_HINT_MODEL", "").strip() or DEFAULT_HINT_MODEL


_client = None  # created on first use, then reused


def _get_client():
    global _client
    if _client is None:
        key = os.getenv("LLM_API_KEY", "").strip()
        if not key or key == "your-key-here":
            raise LLMError("No API key: set LLM_API_KEY in the .env file (or set MOCK=1).")
        from google import genai  # imported here so tests/mock mode work without it
        from google.genai import types
        _client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    return _client


def _call_with_retries(model, contents, config, waits):
    """
    Call one model. If Gemini says it is busy (5xx), wait and try again
    (waits = seconds to wait before each retry).
    Raises the last ServerError if it is still busy after all tries.
    Other errors (bad key, unknown model: 4xx) are raised at once - retrying won't fix them.
    """
    from google.genai import errors

    for attempt, wait in enumerate(waits + [None], start=1):
        try:
            return _get_client().models.generate_content(model=model, contents=contents, config=config)
        except errors.ServerError as e:
            if wait is None:
                raise
            log.warning("%s is busy (attempt %d: %s). Retrying in %ss.", model, attempt, e.code, wait)
            time.sleep(wait)


def ask_llm(prompt, image_bytes=None, mime_type="image/jpeg", json_output=False, for_hint=False):
    """
    Send a prompt (and optionally one image) to Gemini.

    Returns (reply_text, model_that_answered).
    json_output=True asks Gemini to reply with JSON only (we still check it ourselves).
    for_hint=True uses the quick hint settings (one model, 1 retry, 10 s timeout).
    Raises LLMError with a clear message if anything goes wrong.
    """
    if is_mock():
        raise LLMError("MOCK=1 is set, so the LLM is switched off.")

    from google.genai import errors, types

    contents = [prompt]
    if image_bytes is not None:
        contents.insert(0, types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

    if for_hint:
        models, waits, timeout = [hint_model()], HINT_RETRY_WAITS, HINT_TIMEOUT_MS
    else:
        models, waits, timeout = models_to_try(), RETRY_WAITS, TIMEOUT_MS

    config = types.GenerateContentConfig(
        temperature=0.2,  # low = more careful and repeatable
        response_mime_type="application/json" if json_output else "text/plain",
        http_options=types.HttpOptions(timeout=timeout),
    )

    for model in models:
        try:
            response = _call_with_retries(model, contents, config, waits)
        except errors.ServerError as e:  # still busy after retries: try the next model
            log.warning("%s still busy after %d tries, moving on.", model, len(waits) + 1)
            busy_error = e
            continue
        except LLMError:
            raise
        except Exception as e:  # network error, bad key, unknown model, quota exceeded, ...
            raise LLMError(f"Gemini request failed ({model}): {type(e).__name__}: {e}") from e

        text = response.text
        if not text:
            raise LLMError(f"Gemini ({model}) returned an empty reply (it may have been blocked).")
        log.info("Answered by %s", model)
        return text, model

    raise LLMError(f"Gemini is busy or down (tried {', '.join(models)}): {busy_error}")
