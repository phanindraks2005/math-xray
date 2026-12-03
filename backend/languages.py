"""
languages.py - the tutor's languages.

  languages.json        one entry per language: code, name (in its own script),
                        font, reviewed, and how to name it to Gemini
  templates/<code>.json every fixed sentence the tutor says in that language

Adding a language = one entry in languages.json + one templates/<code>.json file.
No code changes. UI labels stay English: only tutor messages change language.
"""

import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent


@lru_cache(maxsize=None)
def all_languages():
    return json.loads((HERE / "languages.json").read_text(encoding="utf-8"))["languages"]


def codes():
    return [lang["code"] for lang in all_languages()]


def get(code):
    """The languages.json entry for this code, or None."""
    return next((lang for lang in all_languages() if lang["code"] == code), None)


@lru_cache(maxsize=None)
def templates(code):
    return json.loads((HERE / "templates" / f"{code}.json").read_text(encoding="utf-8"))


def text(code, group, key, **values):
    """One fixed sentence, e.g. text("hi", "phrases", "fixed"), with {values} filled in."""
    return templates(code)[group][key].format(**values)
