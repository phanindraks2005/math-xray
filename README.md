# Math X-Ray

**Find the first step where a student's working broke, then guide them to fix it themselves.**

▶ **[Demo video (Loom, under 5 min)](https://www.loom.com/share/5c05e5b6c70f499e8209845de08e32c2)**

A Class 10 student uploads a photo of a maths question and their handwritten attempt.
Math X-Ray reads the handwriting, checks every line, highlights the **first** line where
the reasoning went wrong, and walks the student through fixing it with hints that get
stronger only if they need them. It never gives away the answer.

Built as a prototype for the Seekho AI Intern Stage 1 assignment. Scope: quadratic
equations (factorising, the quadratic formula, and completing the square with letters).

---

## Features

- **Reads handwriting** from a photo (Gemini), with a confidence score per line; unsure
  lines are shown grey to confirm, and every line can be edited or typed by hand.
- **Finds the first broken step** with SymPy: red for the first error, amber for lines
  carried forward from it, blue for given lines, green for correct ones.
- **Names the mistake** (sign error, arithmetic slip, zero-product rule, wrong
  coefficient, discriminant error, wrong formula), or offers an AI *hypothesis*.
- **Counterexample Lab:** a computed number experiment that shows the mistake.
- **Adaptive hint ladder (levels 0-4)** driven only by the student's replies, with an
  **answer-leak guard** that checks every hint with SymPy.
- **Tutor languages:** English, Hinglish, हिन्दी (Hindi), मराठी (Marathi), বাংলা (Bengali),
  తెలుగు (Telugu), தமிழ் (Tamil) and ಕನ್ನಡ (Kannada), picked from a menu and switchable
  mid-session. Only the tutor's messages change language; the page itself stays in English.
  Maths always stays in standard notation (x^2, sqrt, digits 0-9). Every fixed hint, praise
  and check question is written out in every language, so all of them work offline, and the
  answer-leak guard is tested on every template in every language. Languages marked
  **beta** are not yet reviewed by a native speaker (only English and Hinglish are reviewed
  so far). Each script's Noto Sans font loads only when that language is picked. To add a
  language: one entry in [`backend/languages.json`](backend/languages.json) and one
  `backend/templates/<code>.json` file, no code changes.
- **Quadratic equations three ways:** factorising, the quadratic formula, and
  completing the square with letters (`ax^2 + bx + c = 0`).
- **Free-tier friendly:** model rotation, cached readings, offline demo mode.
- **Student profiles and history:** pick or add a student by name (no login). Each
  checked piece of work is saved with its date, question, first mistake, the highest
  hint level reached and whether it was solved, and shown in a **History** view.
  The profile only *stores* history: the tutor never reads it, so hints still depend
  only on the student's replies in the current session.
- **Misconception tracker (evidence-based):** each named mistake points to a
  misconception (e.g. sign error → "Handling negative signs"). A student is never
  labelled from one mistake:

  | Status | Rule | Confidence |
  |---|---|---|
  | Observed | 1 attempt ("observed once, could be a slip") | 25% |
  | Suspected | 2+ different attempts | 60% |
  | Confirmed | 3+ attempts, or a check question about it answered wrongly | 85%, ±5% per attempt more or fewer, max 95% |
  | Improving | already suspected, then fixed alone (only a nudge) the last 2 times | 50% |

  The **Misconceptions** view shows each one with its status, confidence and
  clickable evidence (date, step and the wrong line). It is worked out again from the
  saved history every time, so the history is the single source of truth.
- **Knowledge graph (concept map):** a small hand-written file,
  [`backend/concepts.json`](backend/concepts.json), with 12 Class 10 concepts across
  chapters (negative numbers → identities → factorisation → quadratic equations →
  quadratic formula → discriminant; fractions → AP formulas; negative numbers → trig
  expressions; ...). The **Concept map** view draws it as a plain SVG, each box coloured
  by the student's status (not seen / OK / at risk / misconception, also written in words).
- **Future-mistake predictor:** for each suspected or confirmed misconception, the
  concepts one arrow away are predicted to be at risk, with the original
  misconception, its evidence, and a lower confidence (60% of the misconception's).
  Every prediction is labelled **"Hypothesis, not a result"**. Quadratic-related
  concepts come with a short check question that SymPy marks; other chapters honestly
  say "diagnostic coming soon".
- **Recall Key (warm-up questions):** when a student is picked, they first get one short
  question from [`backend/recall_questions.json`](backend/recall_questions.json) (15
  questions, edit freely). SymPy checks the answer, so any equivalent form counts.
  - **Spaced repetition:** a right answer comes back after 1 day, then 3, then 7 (and
    every 7 after that). A wrong or skipped one comes back next session.
  - **Order:** due questions about the student's own misconceptions first, then due
    questions seen before, then new ones. Nothing due means no warm-up.
  - **Never locked out:** wrong → a clue → wrong → a revision note (with different
    numbers) → wrong → "next time". **Skip for today** is always there.
  - **Feeds the tracker:** a wrong warm-up counts like a failed check question, and a
    right one like a fix made alone, but only for a misconception already seen in real
    work. A warm-up alone never labels a student, and a skip is not evidence.

---

## How it works

```
 photo ──► Gemini reads the handwriting ──► editable steps ──► student confirms
                (extract.py)                                        │
                                                                    ▼
          hints, ladder levels 0-4 ◄── tutor.py ◄── SymPy checks every line
          (Gemini writes the words;          │          (validate.py, formula.py)
           SymPy checks every reply)         ▼
                                    Counterexample Lab: a small number
                                    experiment that shows the mistake
                                    (counterexample.py)
```

1. **Read.** Gemini turns the photo into lines of maths (JSON). It is told to copy
   mistakes exactly and give each line a confidence score. Lines below 70% confidence
   are shown grey with "Please confirm this step". The student can edit any line.
2. **Check.** SymPy compares each line with the line before it. A line is correct when
   it has exactly the same real solutions. The first line that changes them is the
   **first error** (red). Later lines that follow correctly from a wrong line are
   **carried** (amber).
3. **Name the mistake.** Simple, deterministic checks: sign error, arithmetic slip,
   zero-product rule used wrongly, wrong coefficient, discriminant error, wrong formula.
   If none fits, the LLM may suggest a misconception, clearly labelled **Hypothesis**.
4. **Show it.** The Counterexample Lab picks a small number and shows that the two
   lines disagree, e.g. "Your step says (x+2)(x-3) is the same as x^2-5x+6. Try x = 1:
   x^2-5x+6 = 2, but (x+2)(x-3) = -6." Every number is computed, never written by the LLM.
5. **Guide.** A hint ladder: 0 nudge, 1 concept, 2 a small question with a number,
   3 a worked example with different numbers, 4 a fuller explanation. A right reply
   gets brief praise and the student carries on alone. A wrong reply moves one level up,
   explained differently. A quick learner finishes at level 0-1; a confused learner
   climbs to 3-4. Same logic for both: only the student's replies decide.

### Why SymPy decides correctness, not the LLM

Language models are good at reading handwriting and writing friendly explanations, but
they can make arithmetic mistakes and can be talked into agreeing with a wrong answer.
For a tutor that tells a student "this line is wrong", that is not acceptable. So:

- **The LLM never judges maths.** It only reads the photo and writes hint text.
- **SymPy (a computer algebra system) decides** whether every line, every reply and
  the final answer are correct.
- **Every number shown** (in the Counterexample Lab or the level-2 question) is
  computed by substitution.
- **The answer-leak guard** checks every hint with SymPy before it is shown. It rejects
  any hint that states a solution (even disguised, like "x = 6 - 4"), contains a correct
  factor the student never wrote, writes a correct version of the wrong line, or gives a
  corrected value (like "c = 15"). A rejected hint is rewritten once, then replaced by a
  safe built-in template.

### What the checker understands

- Equations, plain expressions, "x = 2 or x = 3", "x = 2, x = 3".
- Quadratic-formula working: coefficient lines `a = 1, b = -8, c = 15`, the formula
  itself, `±` (also `+-`), `D = b^2 - 4ac = 64 - 60 = 4`, value lines with no `x =`.
- How students actually write: `x1,2 =`, `x₁ =` / `x₂ =` answers on separate lines,
  lines starting with `=`, chains like `x1 = (8+2)/2 = 10/2 = 5`, multiplication dots
  (`4.1.15` means 4 × 1 × 15; `2.1` is tried as a decimal and as 2 × 1), a fraction bar
  written on one line.
- Letter questions such as `ax^2 + bx + c = 0` (deriving the formula). Lines with
  letters are compared by putting in 5 sets of random numbers for a, b, c (fixed seed,
  so results are reproducible). Dividing by a letter is allowed and noted
  ("Assumes a ≠ 0").

### Built for the Gemini free tier

- Models rotate from a list (`GEMINI_MODELS`). A model that runs out of quota (429) is
  skipped for the rest of the run; a busy model (503) gets one short retry for photos.
- Hints use the lightest model first, a 10-second limit, and fall back to built-in
  templates at once, so the student never waits long.
- Every successful reading is cached (`cache/<sha256 of the image>.json`): the same
  photo never costs a second API call.
- If a photo can't be read, the student gets empty fields to type their working by
  hand. A sample is never swapped in silently.
- A badge shows how many models still have quota.

---

## Setup

Needs **Python 3.10+**. From the project folder:

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and paste your Gemini API key after `LLM_API_KEY=`
(get one at https://aistudio.google.com). Never commit `.env`; it is in `.gitignore`.

**No key? It still runs.** With no `.env` (or no key in it) the app starts in offline
demo mode by itself and says so in a banner: pick a saved example or type your steps,
and the full check and tutor work (hints come from templates). Only photo reading needs a key.

### Run

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload     # Windows
```

```bash
.venv/bin/python -m uvicorn backend.main:app --reload         # macOS / Linux
```

Open http://127.0.0.1:8000.

**Offline demo (no API calls at all):** set `MOCK=1` in `.env`, or simply have no API key.
You can still pick a sample, type steps by hand, and get the full check and tutor (hints
come from templates).

### Settings (`.env`)

| Setting | Meaning |
|---|---|
| `LLM_API_KEY` | Your Gemini API key |
| `GEMINI_MODELS` | Comma-separated models, strongest first. Photos use this order; hints the reverse. |
| `MOCK` | `1` = never call Gemini (offline demo), `0` = normal. With no key, offline demo is automatic. |

### Test

```powershell
.venv\Scripts\python -m pytest     # Windows
```

```bash
.venv/bin/python -m pytest         # macOS / Linux
```

About 430 tests. They never call Gemini: a fake is used, and `tests/conftest.py`
removes the API key for every test as a safety net. The tests include the exact lines
of real photos that were once mis-marked.

Read one photo from the command line (this **does** call Gemini, unless it is cached):

```powershell
.venv\Scripts\python -m backend.extract C:\path\to\photo.jpg     # Windows
```

```bash
.venv/bin/python -m backend.extract /path/to/photo.jpg           # macOS / Linux
```

---

## Project structure

```
backend/
  main.py            FastAPI routes: /api/extract, /api/check, /api/reply, /api/language, /api/status,
                     /api/students, /api/students/{id}/history, /api/students/{id}/misconceptions,
                     /api/concept-map, /api/diagnostic, /api/students/{id}/recall (+ /answer, /skip),
                     /api/languages
  db.py              student profiles and history (SQLite, Python's built-in sqlite3)
  misconceptions.py  misconception tracker: status rules, confidence, evidence
  concepts.json      the concept map: concepts, edges, check questions (edit freely)
  predictor.py       concept map colours, predictions, checking check-question answers
  recall.py          Recall Key warm-up: question order, 1/3/7-day gaps, clue -> note -> skip
  languages.py       loads languages.json and templates/<code>.json (the tutor's fixed sentences)
  languages.json     the tutor languages: name, font, reviewed (edit freely)
  templates/         every fixed tutor sentence, one file per language
  recall_questions.json  the warm-up questions, answers, clues and notes (edit freely)
  llm.py             the only file that talks to Gemini (model rotation, retries, timeouts)
  extract.py         photo -> steps (prompt, JSON check, retry, cache, samples)
  validate.py        THE CORE: parse each line and check it with SymPy
  formula.py         quadratic-formula checks: -b, b^2 - 4ac, 2a
  counterexample.py  the Counterexample Lab (number experiments)
  tutor.py           hint ladder and answer-leak guard (messages in any language from languages.json)
frontend/index.html  the whole UI (Tailwind + KaTeX + plain JavaScript)
samples/             saved examples: correct, sign_error, zero_product
tests/               pytest tests for every module
```

Student profiles and history are kept in SQLite (`data/mathxray.db`, created on first
use, not committed). Live tutoring sessions are kept in memory.

## Known limits & privacy

### What it can't do yet

- **Quadratic (and linear) equations only**, in one unknown. Other question types (trig,
  AP, geometry, word problems, higher degrees) get a clear "coming soon" message, never a
  wrong verdict.
- **One photo only.** The question and the working must be on the same photo; there is
  no separate upload for a printed question.
- **Handwriting may be misread.** Every line the app read is shown and can be edited
  before checking, and unsure lines are greyed out until the student confirms them.
- The formula-piece checks expect the usual shape `(-b ± sqrt(b^2 - 4ac))/(2a)`; other
  shapes are still checked for correctness, just not named as precisely.
- Letter questions are checked with 5 sets of numbers, not a symbolic proof. With a
  fixed seed this is reproducible, and in practice very reliable for school algebra.
- The leak guard compares parsed maths, so a split middle term written as one line
  (`x^2 - 2x - 3x + 6 = 0`) looks like a harmless restatement of the question.
- A live tutoring session is lost when the server restarts (the saved history is kept).
- Tutor languages other than English and Hinglish are **beta**: not yet reviewed by a
  native speaker.

### Privacy

- **No login.** This is a prototype: anyone using the page can pick any student name,
  and the history is stored in a local SQLite file (`data/mathxray.db`) on the server.
- **Photos are sent to Google Gemini** to read the handwriting (only when a key is set;
  the offline demo sends nothing). Readings are cached locally by a hash of the photo.
- **A real product for students (minors) would need more:** verifiable parental consent
  under India's Digital Personal Data Protection Act, 2023 (DPDP Act), a way for parents
  and students to see and **delete** their data (photos, cached readings, history),
  limits on how long data is kept, and a clear privacy notice. None of this is in the
  prototype.

## Roadmap

- **Check questions for more chapters** in the concept map (AP, trigonometry), so
  predictions there can be tested too.
- **More chapters:** linear equations, polynomials, arithmetic progressions,
  trigonometry identities: the "same solutions as the line before" idea carries over.
- Teacher view: which mistakes are most common in a class.

## Credits

Open-source libraries used (thank you to their authors):

| Library | Used for | License |
|---|---|---|
| [SymPy](https://www.sympy.org) | all maths checking | BSD-3-Clause |
| [FastAPI](https://fastapi.tiangolo.com) | web server | MIT |
| [Uvicorn](https://www.uvicorn.org) | running the server | BSD-3-Clause |
| [python-multipart](https://github.com/Kludex/python-multipart) | photo uploads | Apache-2.0 |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | reading `.env` | BSD-3-Clause |
| [google-genai](https://github.com/googleapis/python-genai) | Gemini API client | Apache-2.0 |
| [pytest](https://pytest.org) | tests | MIT |
| [HTTPX](https://www.python-httpx.org) | API tests (FastAPI TestClient) | BSD-3-Clause |
| [Tailwind CSS](https://tailwindcss.com) | page styling | MIT |
| [KaTeX](https://katex.org) | rendering maths | MIT |
| [Pydantic](https://docs.pydantic.dev) | checking request bodies (comes with FastAPI) | MIT |
| [IBM Plex Sans, IBM Plex Mono](https://github.com/IBM/plex) | page fonts (Google Fonts) | SIL OFL 1.1 |
| [Noto Sans](https://notofonts.github.io) Devanagari, Bengali, Telugu, Tamil, Kannada | tutor messages in those scripts (Google Fonts) | SIL OFL 1.1 |

Handwriting reading and hint wording: Google Gemini.
