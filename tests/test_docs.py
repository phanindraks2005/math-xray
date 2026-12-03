"""
The README credits and docs/EXPLAIN.md must match the code (final audit, 4 Dec).
- Every library in requirements.txt and every third-party import is credited.
- Every font the page loads (IBM Plex, the Noto Sans fonts in languages.json) is credited.
- EXPLAIN.md describes every backend module and every tutor language.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
CREDITS = README.split("## Credits", 1)[1].lower()
EXPLAIN = (ROOT / "docs" / "EXPLAIN.md").read_text(encoding="utf-8")


def test_every_required_library_is_credited():
    names = {"fastapi": "fastapi", "uvicorn": "uvicorn", "python-multipart": "python-multipart",
             "sympy": "sympy", "python-dotenv": "python-dotenv", "google-genai": "google-genai",
             "pytest": "pytest", "httpx": "httpx"}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        package = line.split("#")[0].split("==")[0].strip().lower()
        if package:
            assert names.get(package, package) in CREDITS, f"{package} is not credited in the README"


def test_every_third_party_import_is_credited():
    standard = {"collections", "contextlib", "datetime", "functools", "hashlib", "itertools", "json",
                "logging", "mimetypes", "os", "pathlib", "random", "re", "sqlite3", "sys", "time",
                "typing", "uuid", "backend"}
    credited_as = {"dotenv": "python-dotenv", "google": "google-genai"}
    for path in (ROOT / "backend").glob("*.py"):
        for module in re.findall(r"^\s*(?:from|import)\s+([a-z_][a-z_0-9]*)", path.read_text(encoding="utf-8"), re.M):
            if module not in standard:
                assert credited_as.get(module, module) in CREDITS, f"{module} ({path.name}) is not credited"


def test_every_font_the_page_loads_is_credited():
    page = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    families = {f.replace("+", " ") for f in re.findall(r"family=([A-Za-z+]+)", page)}
    languages = json.loads((ROOT / "backend" / "languages.json").read_text(encoding="utf-8"))["languages"]
    assert families, "expected the page to load its fonts from Google Fonts"
    for family in families:
        assert family.lower() in CREDITS, f"font {family} is not credited"
    for lang in languages:
        if lang["font"]:
            script = lang["font"].replace("Noto Sans ", "").lower()
            assert "noto sans" in CREDITS and script in CREDITS, f"font {lang['font']} is not credited"


def test_explain_covers_every_backend_module():
    for path in (ROOT / "backend").glob("*.py"):
        assert f"`{path.name}`" in EXPLAIN, f"docs/EXPLAIN.md does not explain {path.name}"


def test_explain_matches_the_tutor_languages():
    languages = json.loads((ROOT / "backend" / "languages.json").read_text(encoding="utf-8"))["languages"]
    assert len(languages) == 8 and "Eight tutor languages" in EXPLAIN
    assert "English and Hinglish, switchable" not in EXPLAIN   # the old, outdated wording
