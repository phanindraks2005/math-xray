# Math X-Ray: how it works (my own notes)

These notes are for me, to explain the project in a demo or an interview. The README
is for users. This file says **what each backend file does, why it exists, and why it
was built this way**.

## The whole project in 5 sentences

1. A student uploads a photo of their handwritten maths (quadratic equations).
2. Gemini **only reads** the handwriting and turns it into lines of text.
3. SymPy (a computer algebra library) **decides** which line is the first wrong one,
   by checking whether each line has the same solutions as the line before.
4. A tutor gives hints that get stronger one level at a time, and a leak guard makes
   sure a hint never gives away the answer.
5. For a picked student, the app saves history, tracks misconceptions from evidence,
   predicts which topics are at risk next, and asks warm-up questions on a 1/3/7-day schedule.

**The one rule behind everything: the LLM writes words; SymPy decides what is right.**

## How one request flows

```
photo ──> /api/extract ──> extract.py ──> llm.py (Gemini reads it) ──> lines of text
                                                                         │ student checks/edits the lines
lines ──> /api/check ──> validate.py (+ formula.py) ──> first broken step + error name
                     └─> tutor.py (+ counterexample.py) ──> hint level 0
                     └─> db.py (only if a student is picked) ──> saved attempt
reply ──> /api/reply ──> tutor.py checks the reply with SymPy ──> next hint, or "solved"
```

---

## Backend files, one by one

### `main.py`: the web server (FastAPI)

**What it does.** Defines every URL the browser calls (`/api/extract`, `/api/check`,
`/api/reply`, `/api/language`, `/api/languages`, `/api/status`, students, history,
misconceptions, concept map, warm-up). It checks the input, calls the right module, and
returns JSON. It also serves `frontend/index.html`.

**Why it exists.** One place for "web stuff", so the maths files never know about HTTP.
Every other file can be tested without a server.

**3 most important functions**
- `check()`: takes the student's lines, runs `validate_steps()`, starts the tutor, saves
  the attempt if a student is picked, and returns a session id. A question type the
  checker does not support (trig, AP, ...) gets a "coming soon" message: no tutor, nothing saved.
- `reply()`: loads the live tutor session by id, passes the student's reply to
  `tutor.respond()`, and saves the progress in the history.
- `tutor_view()`: picks only the fields the browser is allowed to see. The expected
  answer to the check question stays on the server, so it can't be read in DevTools.

**Design decisions**
- Live tutor sessions are kept **in memory** (an `OrderedDict`, oldest dropped after 200).
  Reason: simple and fast; a session lasts minutes. Saved history goes to SQLite.
- Limits: 20 steps, 200 characters per line. Reason: SymPy can be slow on huge input.
- If saving to the database fails, it is only logged. Reason: a database problem must
  never stop a student from getting help.
- One catch-all error handler returns a friendly message, never a Python traceback.

### `llm.py`: the only file that talks to Gemini

**What it does.** Sends a prompt (and maybe a photo) to Gemini and returns the text.
Handles retries, timeouts, and switching between models.

**Why it exists.** If I ever change provider (Claude, OpenAI), I rewrite **one
function**, `ask_llm()`. Nothing else changes.

**3 most important functions**
- `ask_llm()`: tries the models in order until one answers. Photos go strongest model
  first; hints go lightest model first, to save the strong models' daily quota for photos.
- `_try_model()`: asks one model and decides what an error means: 429 (quota used up)
  marks the model as used up and moves on; 503 (busy) retries once for photos; a bad key
  stops at once because another model won't fix it.
- `is_mock()`: `MOCK=1` **or no API key at all** switches Gemini off completely (offline
  demo, tests). So a fresh clone with no `.env` starts by itself in offline mode, and
  `mock_reason()` tells the page why, for its banner.

**Design decisions**
- Built for the **free tier**: each model only allows a few requests a day, so the app
  rotates through a list of models from `.env`.
- Full error details go to the server log only, never to the student.

### `extract.py`: photo to lines of text

**What it does.** Checks the uploaded image (type, size up to 10 MB), asks Gemini to copy
each line **exactly as written, mistakes included**, checks the JSON that comes back, and
gives each line a confidence score. Lines below 0.7 are shown grey: "please confirm".

**Why it exists.** Reading handwriting is the one hard thing SymPy can't do. This file
keeps that job small and separate from judging the maths.

**3 most important functions**
- `extract()`: the main entry point: a cached reading, else Gemini, else empty lines
  so the student can type by hand.
- `check_extraction()`: makes sure the JSON has the right shape before anything uses it.
  If not, Gemini is asked once more.
- `load_cached()` / `save_cached()`: the same photo (same SHA-256 hash) is never sent to
  Gemini twice. That saves quota and makes demos repeatable.

**Design decisions**
- The prompt says "copy mistakes, don't fix them". If Gemini fixed the student's
  mistake while reading, we could never find it.
- If the photo can't be read, we **never** swap in a sample. The student gets empty
  lines to type into. Showing someone else's working would be dishonest.
- The student can always edit every line before checking, so a reading mistake never
  becomes a wrong "you made an error" message.
- Before uploading, the browser (`shrinkPhoto()` in `index.html`) shrinks a phone photo to
  at most 2000 px on its longest side and turns it upright using its EXIF rotation.
  Reason: phone photos can be 15-20 MB, and the server limit is 10 MB.

### `validate.py`: the core

**What it does.** Turns each written line into SymPy objects and decides, line by line,
whether it is correct. It names the first broken step and the kind of mistake.

**Why it exists.** This is the whole value of the project: a **certain** answer to
"where did it go wrong?", not a guess from an LLM.

**The one idea.** A step is valid if it has **exactly the same real solutions** as the
step before. `x^2 - 5x + 6 = 0` has solutions {2, 3}. If the next line is
`(x+2)(x-3) = 0`, the solutions are {-2, 3}: they changed, so that is the broken step.
We never need to know "the right method"; any correct route passes.

**3 most important functions**
- `parse_step()`: reads one line the way students write it: `2x` means `2*x`, `x²`,
  `±`, `√`, `a = 1, b = -8, c = 15`, `D = b^2 - 4ac = 4`, "x = 2 or x = 3".
- `validate_steps()`: walks through all lines and gives each one a status: valid (green),
  given (blue), first_error (red), carried (amber: correct from a wrong line), new_error,
  unclear (grey).
- `classify_error()` / `classify_mistake()`: names the mistake. Mostly by trying
  **one small change** (flip one sign, nudge one number): if one sign flip makes the
  wrong line correct, it is a sign error. Zero-product misuse, wrong coefficient,
  discriminant and formula errors have their own checks.

**Design decisions**
- Compare **solution sets**, not text. Reason: there are many correct ways to write a
  line, and only one meaning.
- Questions with letters (`ax^2 + bx + c = 0`): instead of solving with letters (slow
  and messy in SymPy), put in 5 sets of random numbers with a **fixed seed** and compare.
  Same result every run, and very reliable for school algebra.
- "Carried forward" (amber): a later line that follows correctly from a wrong line is
  **not** marked wrong again. The student made one mistake, not five.
- A dot between numbers could be a decimal point or a times sign: both readings are tried.
- Leading words carry no maths and are dropped first: `∴`, `=>`, `Ans:`, `so`.
- "No real roots" is understood as an answer (when the discriminant is negative), and a
  rounded answer like `x = 1.41` for `sqrt(2)` counts as right (`rounded_match()`).
- Anything that is not a quadratic or linear equation in one unknown (trig, AP, higher
  degrees, ...) is not guessed at: the result says "coming soon" (`unsupported_result()`).
  Reason: a wrong verdict is worse than no verdict.

### `formula.py`: quadratic-formula checks

**What it does.** For working like `x = (8 ± sqrt(64 - 60))/2`, checks the three pieces
against a, b, c: the top must start with `-b`, under the root must be `b^2 - 4ac`,
the bottom must be `2a`.

**Why it exists.** "Your answer is wrong" is not helpful. "Your `-b` is wrong" is.
Kept out of `validate.py` because it is pure SymPy (no parsing) and easy to test alone.

**3 most important functions**
- `formula_is_correct()`: is the written formula really `(-b ± sqrt(b^2 - 4ac))/(2a)`?
- `classify_formula_line()`: which piece is wrong, checked in order: -b, then b^2 - 4ac, then 2a.
- `bad_discriminant_piece()`: in `D = b^2 - 4ac = 64 - 60 = 4`, the first part that is not equal to b^2 - 4ac.

**Design decision.** It only names errors for the usual shape. For any other shape the
line is still checked for correctness by `validate.py`; we just don't guess a name.

### `counterexample.py`: the Counterexample Lab

**What it does.** Turns the wrong step into a tiny experiment: "Put x = 1 into both lines.
Line 1 gives 2, line 2 gives -6. They should be equal." The student sees the mistake
for themselves.

**Why it exists.** Being shown a contradiction teaches more than being told "wrong".

**3 most important functions**
- `find_counterexample()`: picks the right kind of experiment for this mistake.
- `_compare_values()`: for a rewritten side (like a wrong factorisation), finds a small x
  where the old and new versions give different numbers.
- `_piece_lab()` / `_formula_lab()`: for formula working: "You wrote -8 for -b. Here
  b = -8, so -b = -(-8) = ?" The student finishes it.

**Design decisions**
- Every number is computed by SymPy, never by the LLM.
- Test values are small whole numbers (1, -1, 2, ...), and **never a real solution** of
  the question, because that would give the answer away.
- Formula labs end in "?" and never show the final roots.

### `tutor.py`: the hint ladder and the leak guard

**What it does.** Guides the student to fix their **own** mistake with 5 levels:
0 nudge ("look at step 2"), 1 the idea needed, 2 a small number question, 3 a worked
example with different numbers, 4 a step-by-step explanation (still no answer).
Every reply is checked with SymPy: right means praise and carry on alone, wrong means
one level up.

**Why it exists.** The goal is learning, not answers. The level depends **only on the
student's replies in this session**.

**3 most important functions**
- `respond()`: the student typed something. Is it a fix of the wrong line, the next line,
  an answer to the check question, or the final answer? Check it with SymPy and reply.
- `find_leak()`: the **answer-leak guard**. Before a hint is shown, SymPy checks that it
  doesn't contain a solution, a corrected line, or the corrected value. If it does, the
  LLM is asked once more, then a safe fixed template is used.
- `worked_example()`: builds a similar quadratic with **different** roots and solves it
  line by line, so the student can copy the method, not the answer.

**Design decisions**
- The LLM only writes the wording of the hint. The prompt doesn't even contain the true
  solutions, so it can't leak what it doesn't know. The guard is a second safety net.
- Fixed templates exist for every level, so the tutor works fully offline (`MOCK=1`) and
  when Gemini's quota is gone.
- Eight tutor languages (English, Hinglish, Hindi, Marathi, Bengali, Telugu, Tamil,
  Kannada), switchable mid-session. The fixed sentences come from `templates/<code>.json`
  (see `languages.py`); maths always stays in standard notation.
- **Never a dead end.** Still wrong after level 4: the student gets a fully worked
  *similar* example (different numbers), an invitation to try once more or ask their
  teacher, and the attempt is marked "needs review" in the history. The level stays at 4.
- **Asking for help is not a wrong answer.** "I don't know", "idk", "?", "help",
  "pata nahi", or a reply with no maths in it, just gets the next hint (`asks_for_help()`).
- The tutor never reads the student's history. Reason: fairness and simplicity. Two
  students who reply the same way get the same help.

### `languages.py` + `languages.json` + `templates/`: the tutor's languages

**What it does.** `languages.json` lists each language (code, name in its own script, the
Noto Sans font to load, whether a native speaker has reviewed it, and how to name it to
Gemini). `templates/<code>.json` holds every fixed sentence the tutor says (praise, hints,
check questions) in that language. `languages.py` loads them: `codes()`, `get()`, `text()`.

**Why it exists.** Adding a language should be data, not code: one entry in
`languages.json` plus one templates file. Only the tutor's messages change language; the
page stays in English.

**Design decisions**
- Every template in every language is run through the leak guard in the tests.
- Languages other than English and Hinglish are marked **beta** (not yet reviewed by a
  native speaker), and the page shows that.
- A script's font is loaded only when that language is picked, so the page stays light.

### `db.py`: students and history (SQLite)

**What it does.** Stores students (name only, no login), each checked attempt, the tutor
session stats (highest level reached, solved or not, needs review), saved misconceptions,
and warm-up results.

**Why it exists.** Everything after Phase 7 (history, misconceptions, predictions,
warm-ups) needs memory across sessions.

**3 most important functions**
- `connect()`: opens the database, creates the tables if needed, commits at the end.
  Tests point it at a temporary file through `MATHXRAY_DB`.
- `record_attempt()`: saves one checked piece of work: date, question, lines, first
  wrong step, error type.
- `mistakes()`: every attempt with a mistake, oldest first, joined with what happened in
  its tutor session. This is the input to the misconception tracker.

**Design decisions**
- Python's built-in `sqlite3`, plain SQL, no ORM. Reason: no extra install, one file,
  and I can explain every query.
- `UNIQUE (student_id, question_id)` + `ON CONFLICT ... DO UPDATE` ("upsert") for warm-ups:
  one row per student per question, updated in place.
- Old databases get missing columns added on start (`_add_new_columns`), so nobody
  has to delete their data after an update.

### `misconceptions.py`: the evidence-based tracker

**What it does.** Turns a student's mistakes into misconceptions with a status and a
confidence. Each error type points to one misconception (sign error → "Handling negative signs").

| Status | Rule | Confidence |
|---|---|---|
| observed | seen in 1 attempt (could be a slip) | 25% |
| suspected | 2+ different attempts | 60% |
| confirmed | 3+ attempts, or a check question about it answered wrongly | 85% (±5% per attempt, max 95%) |
| improving | was suspected, then fixed alone the last 2 times | 50% |

**Why it exists.** One mistake is not a pattern. Labelling a student from one slip is
unfair and wrong.

**3 most important functions**
- `track()`: builds the list from the attempts (and warm-up results), with evidence:
  date, step and the exact wrong line.
- `status()`: the rules in the table above.
- `refresh()`: works everything out again from the saved history and saves it.

**Design decisions**
- Recomputed **every time** from the history. Reason: the history is the single source
  of truth; there is no counter that can drift out of sync.
- Warm-up results count as extra evidence **only** for a misconception already seen in
  real work. A warm-up alone never labels a student, and a skip is not evidence.
- Confidence is a plain rule anyone can read, not a trained model. Reason: there is no
  data to train on, and a teacher must be able to see why.

### `predictor.py` + `concepts.json`: concept map and predictions

**What it does.** `concepts.json` is a hand-written map of 12 Class 10 concepts and
arrows "B builds on A" (negative numbers → identities → factorisation → quadratic
equations → quadratic formula → discriminant, and links to AP and trig). `predictor.py`
colours each box for the student and predicts where a misconception may show up next.

**Why it exists.** A sign error today can become a discriminant error next week.
Warning early is the point.

**3 most important functions**
- `predict()`: for each suspected or confirmed misconception, the concepts **one arrow
  away** are "at risk", with 60% of the misconception's confidence.
- `concept_statuses()`: colour of each box: not seen / OK / at risk / misconception
  (also written in words, so colour is never the only signal).
- `same_answer()`: is the student's answer equal to the expected one in any form? SymPy
  decides. Used by check questions and the warm-up.

**Design decisions**
- Every prediction is labelled **"Hypothesis, not a result"**.
- Only one arrow deep, with lower confidence. Reason: going further would be guessing.
- Check questions only where SymPy can mark them (quadratics). Other chapters honestly
  say "diagnostic coming soon".
- The map is a JSON file, not code, so a teacher can edit it. The x/y of each box is
  placed by hand so no arrow passes under another box.

### `recall.py` + `recall_questions.json`: the Recall Key warm-up

**What it does.** When a student is picked, they get **one** short warm-up question.
SymPy checks the answer. Right: it comes back after 1 day, then 3, then 7. Wrong or
skipped: it comes back next session.

**Why it exists.** Fixing a mistake once doesn't mean it is remembered. Spaced repetition
checks that the fix stuck.

**3 most important functions**
- `pick_question()`: order: due questions about the student's own misconceptions first,
  then due questions seen before, then new ones. Nothing due means no warm-up.
- `answer()`: never locked out: wrong → a clue → wrong → a revision note (with
  different numbers) → wrong → "next time". Right after the note counts as "wrong",
  because the note gave it away.
- `next_interval()`: right: 1 → 3 → 7 → 7 days. Wrong: 0 (back next session).

**Design decisions**
- Questions live in a JSON file so a teacher can add them without code.
- The API sends only the question text, never the answer, clue or note in advance.
- 1/3/7 days is a simple fixed schedule (like a basic Leitner box), easy to explain and test.

### `__init__.py`

Empty. It makes `backend` a Python package, so files can write `from backend import db`.

---

## Key design decisions (the short list)

1. **LLM reads and writes; SymPy judges.** LLMs make arithmetic mistakes and can agree
   with a wrong student. SymPy can't be talked into anything.
2. **"Same solutions as the line before"** as the definition of a correct step: it works
   for any method and needs no answer key.
3. **Never give the answer.** Leak guard, hidden fields in the API, counterexamples that
   avoid real solutions, worked examples with different numbers.
4. **Evidence before labels.** One mistake = "observed, could be a slip".
5. **Works offline.** `MOCK=1`, templates, cached photos, samples: the demo never depends
   on the free-tier quota.
6. **Simple tools.** FastAPI, SQLite with plain SQL, one HTML file with plain JavaScript.
   Fewer moving parts, and every line can be explained.
7. **Data in JSON files** (concepts, warm-up questions) so teachers can edit them.
8. **Honest UI.** "Hypothesis, not a result", "diagnostic coming soon", grey lines to
   confirm, never a fake sample in place of an unread photo.

---

## 15 questions an interviewer is likely to ask

**1. What problem does this solve?**
Students and teachers know an answer is wrong, but not *where* the thinking broke. The app
finds the exact first wrong line, names the mistake, and helps the student fix it
themselves, without giving the answer.

**2. Why not just ask the LLM if the working is correct?**
LLMs get arithmetic wrong and often agree with a confident wrong line. A tutor that is
wrong even 5% of the time teaches the wrong thing. SymPy is exact, so the judgement is
always right for what it can read.

**3. How do you decide a step is correct?**
It must have the same real solutions as the line before. If the solutions change, that
line is where the reasoning broke. No answer key or "right method" needed.

**4. What if Gemini misreads the handwriting?**
Each line has a confidence; unsure lines are grey and must be confirmed. The student can
edit every line before checking. Gemini is told to copy mistakes, not fix them.

**5. How do you stop the tutor from giving away the answer?**
Three layers: the hint prompt doesn't contain the solutions; the leak guard checks every
hint with SymPy before it is shown (one retry, then a fixed template); and the API never
sends hidden fields like the expected answer to the browser.

**6. How does the hint ladder decide the level?**
Only from the student's replies in this session. Start at a nudge; each wrong reply (or a
request for help) moves one level up, up to 4. A right reply means praise and "carry on
alone". Still stuck after level 4: a worked similar example, "try once more or ask your
teacher", and the attempt is marked "needs review". Never a dead end.

**7. How do you name the type of mistake?**
Mostly by trying one small change to the wrong line: flip one sign, or nudge one number.
If one sign flip makes it correct, it is a sign error. Formula and discriminant mistakes
are checked piece by piece in `formula.py`.

**8. How does it handle questions with letters, like ax² + bx + c = 0?**
It puts in 5 sets of random numbers for the letters (fixed seed, so the result is the same
every run) and compares the two lines as number problems. Faster and more reliable than
symbolic solving.

**9. How did you deal with the Gemini free tier limits?**
Model rotation (a used-up model is skipped for the rest of the run), photo cache by
SHA-256 hash, hints use the lightest models first, and full offline mode with fixed hint
templates.

**10. How is a misconception different from a mistake?**
A mistake is one wrong line. A misconception is a pattern: the same kind of mistake across
different attempts. The status grows with evidence: observed → suspected → confirmed, and
"improving" when they fix it alone twice in a row.

**11. Isn't predicting future mistakes just guessing?**
It is a hypothesis, and the UI says so. It follows only one arrow in the concept map, uses
a lower confidence (60%), and comes with a check question that tests the prediction.

**12. How does the warm-up (Recall Key) work?**
One short question when a student is picked. Right: back in 1, then 3, then 7 days.
Wrong: back next session. Wrong answers get a clue, then a revision note, then "next time",
so a student is never stuck. Questions about their own misconceptions come first.

**13. Why SQLite and no ORM?**
One file, built into Python, nothing to install or host. Plain SQL is easy to read and
explain. For a single-classroom app it is more than fast enough.

**14. How did you test it without spending API quota?**
About 430 pytest tests. A test setting removes the API key for every test, so a test can't
call Gemini even by accident; fakes are used instead. Each test gets its own temporary
database. The tests include exact lines from real photos that were once marked wrongly.

**15. What are the limits, and what would you do next?**
Only quadratic equations in one unknown; the tutor session is lost if the server restarts;
no login. Next: check questions for more chapters (AP, trig), more chapters in the
validator (the "same solutions" idea carries over), and a teacher view of common mistakes
in a class.
