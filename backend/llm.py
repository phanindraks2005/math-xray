"""
llm.py - the ONLY file that talks to the LLM provider (Google Gemini).

The LLM has exactly two jobs in this app:
  1. read handwriting from a photo   (used by extract.py)
  2. write hint text                 (used by tutor.py, Phase 4)
It NEVER decides whether maths is correct - SymPy does that (validate.py).

To switch provider (e.g. to Claude or OpenAI), rewrite ask_llm() below.
Nothing else in the app needs to change.
"""

import os

from dotenv import load_dotenv

load_dotenv()  # reads LLM_API_KEY and MOCK from the .env file

MODEL = "gemini-2.5-flash"
TIMEOUT_MS = 60_000  # give up after 60 seconds


class LLMError(Exception):
    """Any problem talking to the LLM (no key, network down, quota, ...)."""


def is_mock():
    """True when MOCK=1 in .env: skip the LLM entirely (offline demo)."""
    return os.getenv("MOCK", "0").strip() == "1"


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


def ask_llm(prompt, image_bytes=None, mime_type="image/jpeg", json_output=False):
    """
    Send a prompt (and optionally one image) to Gemini and return its reply as text.

    json_output=True asks Gemini to reply with JSON only (we still check it ourselves).
    Raises LLMError with a clear message if anything goes wrong.
    """
    if is_mock():
        raise LLMError("MOCK=1 is set, so the LLM is switched off.")

    from google.genai import types

    contents = [prompt]
    if image_bytes is not None:
        contents.insert(0, types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

    config = types.GenerateContentConfig(
        temperature=0.2,  # low = more careful and repeatable
        response_mime_type="application/json" if json_output else "text/plain",
    )
    try:
        response = _get_client().models.generate_content(
            model=MODEL, contents=contents, config=config
        )
    except LLMError:
        raise
    except Exception as e:  # network error, bad key, quota exceeded, ...
        raise LLMError(f"Gemini request failed: {type(e).__name__}: {e}") from e

    text = response.text
    if not text:
        raise LLMError("Gemini returned an empty reply (it may have been blocked).")
    return text
