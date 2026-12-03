"""
tutor.py - the hint ladder: guides the student to fix their OWN mistake.

Every student goes through the same logic. How far up the ladder they climb
depends only on their actual replies:

  level 0  Nudge               "Look again at step 2."
  level 1  Concept             the one maths idea needed for that step
  level 2  Check with a number a small question; SymPy knows the answer
  level 3  Worked example      same kind of problem with DIFFERENT numbers
  level 4  Guided explanation  step by step, but still never the answer

Each reply is checked by SymPy:
  right -> short praise, then the student carries on alone to the final answer
  wrong -> one level up, explained differently

The LLM only WRITES hint text. Before a hint is shown, the ANSWER-LEAK GUARD
(find_leak) checks with SymPy that it does not reveal a solution or a corrected
step. If it does, we ask the LLM once more, then use a safe fixed template.
With MOCK=1 (or if Gemini fails) the templates are used, so the tutor works offline.
"""

import logging
import re

from sympy import FiniteSet, Integer, Symbol, expand, simplify, sympify

from backend.counterexample import find_counterexample, show
from backend.llm import LLMError, ask_llm
from backend import languages
from backend.validate import (PARAMETER_LETTERS, UNICODE, answers_complete, check_line, classify_mistake,
                              continue_line, equivalent, is_formula_line, is_side_line, is_solved_form,
                              NO_REAL_ROOTS, parameters_of, parse_step, pick_variable, rounded_match, solution_set,
                              tidy)

log = logging.getLogger("math_xray.tutor")

MAX_LEVEL = 4
LEVEL_NAMES = ["Nudge", "Concept", "Check with a number", "Worked example", "Guided explanation"]

# What the LLM should write at each level.
LEVEL_TASKS = [
    "Give a small nudge: point the student to {label} and ask them to look at it again. "
    "Do NOT explain what is wrong.",
    "Remind the student of the ONE maths idea needed for {label} (for example: check a "
    "factorisation by multiplying it out; or: the zero-product rule only works when the "
    "product is 0). Do not apply it to their numbers for them.",
    "Write one or two sentences leading into a small experiment with numbers. Do NOT ask "
    "a question yourself; the app adds the exact question after your text.",
    "Walk through the worked example below, which uses DIFFERENT numbers. Then ask the "
    "student to do the same for their own {label}.",
    "Explain more fully, in very simple steps, what goes wrong in {label} and how to check "
    "it, using the number experiment. Stop before writing the corrected step or any answer. "
    "End by asking the student to write {label} again.",
]

# Every fixed sentence (praise, checks, hints, check questions) is in
# templates/<language>.json, so a new language needs no code changes (see languages.py).

def _concept_key(state):
    """Which 'concepts' template fits this mistake (formula working gets its own wording)."""
    kind = state["error_type"]
    concepts = languages.templates("en")["concepts"]
    if state.get("formula_mistake") and f"formula_{kind}" in concepts:
        return f"formula_{kind}"
    return kind if kind in concepts else "unknown"


def _phrase(state, key, **values):
    return languages.text(state["language"], "phrases", key, **values)


def _say(state, text, role="tutor", level=None, source="template", model=None):
    """
    Add a message to the conversation.
    level:  hint level 0-4 for hints, None for other messages (praise, checks).
    source: "llm" if Gemini wrote it (model = which one), "template" if it is a
            fixed sentence from this file. Student messages have source None.
    """
    if role == "student":
        source = None
    state["messages"].append({"role": role, "text": text, "level": level, "source": source, "model": model})


# ---------------------------------------------------------------------------
# Facts computed by SymPy (never by the LLM)
# ---------------------------------------------------------------------------

def _var(state):
    return Symbol(state["var"])


def _letter_question(state):
    """Is the question written with letters, like ax^2 + bx + c = 0?"""
    return bool(parameters_of(parse_step(state["question"]), _var(state)))


def _true_roots(state):
    """The real solutions of the question. Used ONLY by the leak guard, never shown.
    (A letter question has no number solutions: the guard then relies on check 3.)"""
    if _letter_question(state):
        return []
    solutions = solution_set(parse_step(state["question"]), _var(state))
    return list(solutions) if isinstance(solutions, FiniteSet) else []


# Example roots for the level-3 worked example; we use the first pair that
# shares no root with the student's question.
EXAMPLE_ROOTS = [(3, 4), (1, 6), (2, 5), (-2, 5), (1, -4), (7, 8)]


def worked_example(state):
    """A similar quadratic with DIFFERENT roots, solved line by line (each line in $...$)."""
    x, roots = _var(state), set(_true_roots(state))
    p, q = next((p, q) for p, q in EXAMPLE_ROOTS if Integer(p) not in roots and Integer(q) not in roots)
    factored = (x - p) * (x - q)
    expanded = expand(factored)

    def line(left, right):
        return f"${show(left)} = {show(right)}$"

    answer = f"${x} = {p}$ {_phrase(state, 'or')} ${x} = {q}$"
    if state.get("formula_mistake"):  # solve it with the formula, like the student
        b, c = -(p + q), p * q
        d = b * b - 4 * c
        fourac = f"({4 * c})" if c < 0 else str(4 * c)
        return [line(expanded, 0), f"$a = 1$, $b = {b}$, $c = {c}$",
                f"$b^2 - 4ac = {b * b} - {fourac} = {d}$",
                f"${x} = ({-b} ± sqrt({d}))/2 = ({-b} ± {abs(p - q)})/2$", answer]

    lines = []
    if state["error_type"] == "zero_product_misuse":  # show moving everything to one side first
        lines.append(line(expanded - p * q, -p * q))
    return lines + [line(expanded, 0), line(factored, 0), answer]


def _make_diagnostic(state):
    """Level 2: a small question whose answer SymPy already computed (from the Counterexample Lab)."""
    cx = state["counterexample"]
    if not cx:
        return None
    lang = state["language"]

    def in_every_language(key, **values):
        # the student may switch language before answering, so keep every version
        return {code: languages.text(code, "diagnostic", key, **values) for code in languages.codes()}

    if cx["kind"] == "piece_check":  # formula working: work out the correct piece
        question = languages.text(lang, "diagnostic", cx["ask"]["key"], **cx["ask"]["values"])
        explain = in_every_language("piece_explain", yours=cx["rows"][0]["value"])
        return {"question": question, "expected": cx["expected"], "text": cx["rows"][1]["text"],
                "x": None, "explain": explain}
    v, (first, second) = cx["x"], cx["rows"]
    if cx["kind"] == "compare_values":  # ask about the student's own (wrong) expression
        asked = second
        question = languages.text(lang, "diagnostic", "compare_question", text=second["text"], x=v)
        explain = in_every_language("compare_explain", text=first["text"], x=v, value=first["value"])
    else:  # check_solution: test the value the student's step lets in
        asked = first
        question = languages.text(lang, "diagnostic", "solution_question", text=first["text"], x=v)
        explain = in_every_language("solution_explain", value=second["value"], x=v)
    return {"question": question, "expected": asked["value"], "text": asked["text"],
            "x": v, "explain": explain}


# ---------------------------------------------------------------------------
# ANSWER-LEAK GUARD
# ---------------------------------------------------------------------------

def _flat(text):
    """Lower-case, standard symbols, no spaces or $ signs: for simple text matching."""
    t = text.lower()
    for bad, good in UNICODE.items():
        t = t.replace(bad, good)
    return re.sub(r"[\s$]", "", tidy(t)).replace("·", "*")  # 4*1*15 must not become 4115


def _canon(step):
    """An equation written as 'something = 0', ignoring sides and sign, to spot rewrites of the same line."""
    forms = set()
    for lhs, rhs in step["parts"]:
        e = lhs - rhs
        forms.add(-e if e.could_extract_minus_sign() else e)
    return frozenset(forms)


def find_leak(text, state):
    """
    Return a short reason if `text` gives away the answer, or None if it is safe.
    Checks (all with SymPy, using the true solutions that are never shown):
      1. it states a solution, e.g. "x = 2" (or "x = 6 - 4": SymPy works out the value)
      2. it contains a correct factor, e.g. "(x - 2)", that the student never wrote
      3. it contains any equation that is a correct next step from the line before
         the mistake (e.g. the corrected step), unless the student already wrote it
      4. formula mistakes: it gives the corrected piece, e.g. "c = 15" or "-b = 8"
    Known limit: SymPy tidies "x^2 - 2x - 3x + 6" into "x^2 - 5x + 6" (the question
    itself), so a split middle term written as one line is not caught by check 3.
    """
    v, x = state["var"], _var(state)
    flat = _flat(text)
    written_text = _flat(" ".join(state["steps"] + [state["wrong"] or ""]))
    plain = text.lower().replace("$", " ")  # keeps spaces, so "So x = 2" stays separate words
    for bad, good in UNICODE.items():
        plain = plain.replace(bad, good)

    spaced = tidy(plain).replace("·", "*")  # keeps spaces: "c" in "remember c" stays a word
    for label, value in (state["counterexample"] or {}).get("secret", []):
        label_re = r"\s*".join(re.escape(ch) for ch in _flat(label))
        value_re = r"\s*".join(re.escape(ch) for ch in _flat(value))
        if re.search(rf"(?<![a-z0-9^]){label_re}\s*=\s*{value_re}(?![0-9]|\.[0-9])", spaced):
            return "gives away the corrected value"

    roots = _true_roots(state)
    for root in roots:
        number = r"\s*".join(re.escape(ch) for ch in str(root))  # "-2" also matches "- 2"
        if re.search(rf"(?<![0-9a-z]){v}\s*=\s*{number}(?![0-9]|\s*[./]\s*[0-9])", plain):
            return "states a solution of the question"
        if root.is_Integer and root != 0:
            factor = f"({v}-{root})" if root > 0 else f"({v}+{-root})"
            if factor in flat and factor not in written_text:
                return "contains a correct factor"

    written = set()  # equations the student (or the question) already contains
    for s in state["steps"] + [state["question"]]:
        try:
            step = parse_step(s)
        except ValueError:
            continue
        if step["kind"] == "eq":
            written.add(_canon(step))

    before = parse_step(state["before"])
    # Pieces of maths around an '=' sign: only digits, the variable, sqrt and operators
    # (and the letters a, b, c... in a letter question).
    letters = v + (PARAMETER_LETTERS if _letter_question(state) else "")
    maths = rf"(?:sqrt|[0-9{letters}^()+\-*/.±\s])+"
    for piece in re.findall(rf"{maths}={maths}", plain):
        try:
            step = parse_step(piece.strip().rstrip("."))  # a sentence's full stop is not maths
        except ValueError:
            continue
        if step["kind"] == "formula" and letters != v:  # in a letter question the formula IS the answer
            step = step["as_eq"]
        if step["kind"] != "eq":
            continue
        if is_solved_form(step, x):  # "x = -6 + 8" is a solution even if "2" is never written
            values = solution_set(step, x)
            if any(simplify(root - value) == 0 for root in roots for value in values):
                return "states a solution of the question"
        if _canon(step) not in written and equivalent(before, step, x):
            return "writes a correct version of the step"
    return None


# ---------------------------------------------------------------------------
# Writing hints: LLM first, guarded; safe template as the fallback
# ---------------------------------------------------------------------------

def template_hint(state, level):
    """A fixed hint that never contains the answer (used in mock mode or as a fallback)."""
    lang, label = state["language"], state["wrong_label"]

    def hint(key):
        return languages.text(lang, "hints", key, label=label, concept=concept)

    concept = languages.text(lang, "concepts", _concept_key(state), label=label)
    if level == 4 and state.get("formula_mistake"):  # formula working: redo it piece by piece
        return hint("level4_formula")
    if level == 0:
        return hint("level0")
    if level == 1:
        return concept
    if level == 2:
        return hint("level2_question" if state["diagnostic"] else "level2_try")
    if level == 3:
        return "\n".join([hint("level3_intro"), *worked_example(state), hint("level3_outro")])  # one line of maths per line
    return hint("level4")


def _hint_prompt(state, level):
    """Everything the LLM needs to write one hint. The true solutions are NOT included."""
    language = (f"{languages.get(state['language'])['prompt']}. Keep ALL maths in standard notation "
                "(x^2, sqrt, Western digits 0-9), never in words or other digits.")
    working = "\n".join(f"  {i}. {s}" for i, s in enumerate(state["steps"], start=1))
    lines = [
        "You are a kind, patient maths tutor for a Class 10 student in India.",
        "Write ONE short hint (at most 70 words) for the level described at the end.",
        "STRICT RULES:",
        "- Never give the final answer, never say which values of x solve the question, never write the corrected step.",
        "- Write maths in plain school notation between $ signs, like $(x+2)(x-3) = 0$. No backslashes, no * signs.",
        "- No emojis. Speak to the student directly.",
        f"- Language: {language}",
        "",
        f"Question: {state['question']}",
        f"Student's working:\n{working}",
        f"The wrong line is {state['wrong_label']}: {state['wrong']}   (the line before it: {state['before']})",
        f"Mistake type (found by a computer algebra check): {state['error_type']}",
    ]
    if state.get("formula_mistake"):
        lines.append("The student is solving with the quadratic formula. Never give the corrected value "
                     "of a, b, c, -b, b^2 - 4ac or 2a either: let the student work it out.")
    if state["misconception"]:
        lines.append(f"Suspected misconception (only a guess): {state['misconception']['text']}")
    if state["counterexample"]:
        lines.append(f"Number experiment (computed, you may use it): {state['counterexample']['message']}")
    earlier = [m["text"] for m in state["messages"] if m["role"] == "tutor" and m["level"] is not None][-2:]
    if earlier:
        lines.append("Your earlier hints did not work. Explain it differently from these "
                     "(simpler words, maybe an everyday comparison):\n" + "\n".join(f"  - {h}" for h in earlier))
    lines += ["", f"Hint level {level} of 4 ({LEVEL_NAMES[level]}): "
              + LEVEL_TASKS[level].format(label=state["wrong_label"])]
    if level == 3:
        lines.append("Worked example to use (different numbers, already solved correctly):\n"
                     + "\n".join(worked_example(state)))
    return "\n".join(lines)


def _write_hint(state, level):
    """Ask the LLM for a hint that passes the leak guard (2 tries), else use the template.
    Returns (text, source, model): source is "llm" or "template"."""
    prompt = _hint_prompt(state, level)
    for attempt in (1, 2):
        try:
            text, model = ask_llm(prompt, for_hint=True)
        except LLMError as e:
            log.warning("Level %d hint from template: %s", level, e)
            break  # mock mode, Gemini busy or too slow: use the template
        reason = find_leak(text, state)
        if reason is None:
            return text.strip(), "llm", model
        log.warning("Leak guard rejected a level %d hint (it %s).", level, reason)
        prompt += f"\n\nYour last hint was rejected because it {reason}. Write a new hint that does not."
    return template_hint(state, level), "template", None


def suspect_misconception(state):
    """For 'unknown' mistakes only: ask the LLM for a one-sentence GUESS at the misconception."""
    prompt = (
        f"A Class 10 student solving {state['question']} went from the line\n  {state['before']}\n"
        f"to the line\n  {state['wrong']}\nA computer algebra check shows the second line is wrong. "
        "In ONE sentence (at most 25 words), what misconception might have caused this? "
        "It is only a guess. Do not write the corrected line or any solution. No emojis. "
        f"Language: {languages.get(state['language'])['prompt']}; maths in standard notation (x^2, sqrt, digits 0-9)."
    )
    try:
        text, _model = ask_llm(prompt, for_hint=True)
    except LLMError:
        return None
    text = text.strip()
    return None if find_leak(text, state) else {"text": text, "hypothesis": True}


def _give_hint(state):
    """Write the hint for the current level and add it to the conversation."""
    level = state["level"]
    state["diagnostic"] = _make_diagnostic(state) if level == 2 else None
    text, source, model = _write_hint(state, level)
    if state["diagnostic"]:
        text += " " + state["diagnostic"]["question"]  # exact, checkable question added by code
    _say(state, text, level=level, source=source, model=model)


def _set_mistake(state, before_text, wrong_text, label, error_type=None, keep_known_type=False):
    """
    Record the mistake being worked on, with its error type and counterexample.
    keep_known_type: for a new attempt at the SAME line - if the new attempt's mistake
    can't be named, keep the earlier diagnosis (e.g. sign_error) rather than 'unknown'.
    """
    x = _var(state)
    before, wrong = parse_step(before_text), parse_step(wrong_text)
    if wrong["kind"] == "formula" and parameters_of(before, x):  # letter question: an ordinary line
        wrong = wrong["as_eq"]
    new_type = error_type or classify_mistake(before, wrong, x)
    if keep_known_type and new_type == "unknown" and state["error_type"]:
        new_type = state["error_type"]
    state.update(before=before_text, wrong=wrong_text, wrong_label=label, error_type=new_type,
                 formula_mistake=is_formula_line(wrong))
    try:
        state["counterexample"] = find_counterexample(before_text, wrong_text)
    except ValueError:
        state["counterexample"] = None
    state["misconception"] = suspect_misconception(state) if state["error_type"] == "unknown" else None


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------

def start_tutoring(question, steps, validation, language="en"):
    """
    Start a tutoring session after validate_steps().

    question:   the question equation (SymPy form), e.g. "x**2 - 5*x + 6 = 0"
    steps:      the step texts that were validated
    validation: the dict returned by validate_steps(steps, question)
    Returns the session state (a plain dict). state["messages"] holds the conversation.
    Raises ValueError if the question can't be read.
    """
    question = question or (steps[0] if steps else "")
    x = pick_variable(parse_step(question))
    state = {
        "question": question, "steps": list(steps), "var": str(x),
        "language": language if language in languages.codes() else "en",
        "phase": "fix",          # fix -> continue -> done
        "level": 0, "messages": [],
        "before": None, "wrong": None, "wrong_label": None, "error_type": None,
        "counterexample": None, "misconception": None, "diagnostic": None,
        "formula_mistake": False,  # is the wrong line quadratic-formula working?
        "last_good": None,       # last checked-correct line while the student carries on
        "answers": list(validation.get("answers", [])),  # from "x1 = ..." lines so far
        "diagnostic_failed": False,  # recorded for the history; the tutor itself never reads it
    }
    n = validation["first_error_step"]
    if n:
        _set_mistake(state, validation["error_before"], steps[n - 1], f"step {n}", validation["error_type"])
        _give_hint(state)
    elif validation["final_answer"] == "correct":
        state["phase"] = "done"
        _say(state, _phrase(state, "all_correct"))
    else:
        state.update(phase="continue", last_good=validation["last_line"] or question)
        _say(state, _phrase(state, "fix_grey" if validation["final_answer"] == "unclear" else "not_finished"))
    return state


def _as_number(text):
    """The student's reply as a single number, or None if it is not just a number."""
    try:
        step = parse_step(text)
    except ValueError:
        return None
    if step["kind"] == "values" and len(step["values"]) == 1 and "pm_expr" not in step:
        return step["values"][0]
    return None


def _same_line(a, b):
    """True if two parsed lines are the same line, just rearranged."""
    if is_formula_line(b):  # e.g. a corrected "a = 1, b = -8, c = 15" is not "the line before"
        return False
    if a["kind"] == b["kind"] == "eq":
        return _canon(a) == _canon(b)
    return a["kind"] == b["kind"] == "expr" and a["expr"] == b["expr"]


def _finish_if_solved(state, step):
    """If the student reached 'x = ...' and it matches the question, we are done.
    Answers given one per line (x1 = 5, then x2 = 3) are collected until all are there."""
    question, x = parse_step(state["question"]), _var(state)
    if step.get("partial"):
        state["answers"] += [str(v) for _, v in step["parts"]]
        complete = answers_complete(question, [sympify(a) for a in state["answers"]], x)
    else:
        complete = ((is_solved_form(step, x) and equivalent(question, step, x))
                    or (step.get("rounded") and rounded_match(question, step, x)))  # e.g. x = 1.41 for sqrt(2)
    if complete:
        state["phase"] = "done"
        _say(state, _phrase(state, "done"))
        return True
    return False


def _climb(state):
    """Wrong again: one level up (max 4) and a new, different hint.
    Still stuck after level 4: never a dead end. Show a fully worked SIMILAR example
    (different numbers, same method), invite one more try or a question to the teacher,
    and mark the attempt "needs review" in the history."""
    if state["level"] < MAX_LEVEL:
        state["level"] += 1
        _give_hint(state)
        return
    state["needs_review"] = True
    lang, label = state["language"], state["wrong_label"]
    example = [languages.text(lang, "hints", "level3_intro", label=label), *worked_example(state),
               _phrase(state, "ask_teacher")]
    _say(state, "\n".join(example), level=MAX_LEVEL)


# Replies that ask for help instead of trying: they get the next hint, and are not
# counted as a wrong maths answer. Also any reply with no maths in it at all.
HELP = re.compile(r"^\s*(?:i\s*(?:do\s*n[o']?t|dont)\s*know|idk|dunno|no\s*idea|help(?:\s*me)?|hint|"
                  r"pata\s*nahi|nahi\s*pata|samajh\s*nahi\s*(?:aaya|aya)?|\?+)\s*[.!?]*\s*$", re.IGNORECASE)
MATHS = re.compile(r"[0-9=^+*/()±√]|(?<![a-z])x(?![a-z])", re.IGNORECASE)


def asks_for_help(text):
    """'I don't know', 'idk', '?', 'help', 'pata nahi'... or text with no maths at all.
    "No real roots" has no digits or x, but it IS an answer, so it is not a request for help."""
    if NO_REAL_ROOTS.search(text.lower()):
        return False
    return bool(HELP.match(text)) or not MATHS.search(text)


def _check_diagnostic(state, number):
    d = state["diagnostic"]
    state["diagnostic"] = None
    explain = d["explain"][state["language"]]
    if simplify(number - sympify(d["expected"])) == 0:  # right: stay on this level, ask for the step
        _say(state, _phrase(state, "diag_right", value=d["expected"], explain=explain,
                            label=state["wrong_label"]))
    else:
        state["diagnostic_failed"] = True
        key = "diag_wrong" if d["x"] is not None else "diag_wrong_piece"
        _say(state, _phrase(state, key, x=d["x"], text=d["text"], value=d["expected"], explain=explain))
        _climb(state)


def _stays_put(step):
    """Side lines (the formula, D = ...) and single answers (x1 = 5) are checked,
    but never become the 'line before' that later lines are compared with."""
    return is_side_line(step) or step.get("partial", False)


def _check_fix(state, text, attempt, same):
    """The student is trying to fix the wrong line. `same`: is the attempt correct?"""
    if _same_line(parse_step(state["before"]), attempt):
        _say(state, _phrase(state, "same_as_before", label=state["wrong_label"]))
        return
    if same is None:
        _say(state, _phrase(state, "need_equation"))
    elif same:
        _say(state, _phrase(state, "fixed"))
        state.update(phase="continue", diagnostic=None,
                     last_good=state["before"] if _stays_put(attempt) else text)
        if not _finish_if_solved(state, attempt):
            _say(state, _phrase(state, "carry_on"))
    else:
        _set_mistake(state, state["before"], text, state["wrong_label"], keep_known_type=True)
        _climb(state)


def _check_next(state, text, attempt, same):
    """The student is carrying on alone after a fix (or after correct working)."""
    if same is None:
        _say(state, _phrase(state, "need_equation"))
    elif same:
        if not _stays_put(attempt):
            state["last_good"] = text
        if not _finish_if_solved(state, attempt):
            _say(state, _phrase(state, "good_step"))
    else:  # a new mistake: start the ladder again for this line
        state.update(phase="fix", level=0)
        _set_mistake(state, state["last_good"], text, _phrase(state, "new_step"))
        _give_hint(state)


def respond(state, text):
    """The student typed a step or an answer. Check it with SymPy, reply, return the state."""
    text = (text or "").strip()
    _say(state, text, role="student")
    if state["phase"] == "done":
        _say(state, _phrase(state, "already_done"))
        return state
    if asks_for_help(text):  # not a wrong answer: just give the next hint
        if state["phase"] == "fix":
            state["diagnostic"] = None
            _climb(state)
        else:
            _say(state, _phrase(state, "carry_on"))
        return state
    if state["phase"] == "fix" and state["diagnostic"]:
        number = _as_number(text)
        if number is not None:
            _check_diagnostic(state, number)
            return state
    line = continue_line(text, state["var"])  # "= (8 ± 2)/2" continues "x = ..."
    before = parse_step(state["before"] if state["phase"] == "fix" else state["last_good"])
    try:
        attempt, same, used, reading = check_line(before, line, _var(state))
    except ValueError as e:
        _say(state, _phrase(state, "cant_read", error=e))
        return state
    if reading:  # e.g. "(Read 2.1 as 2 × 1.)"
        _say(state, reading)
    if state["phase"] == "fix":
        _check_fix(state, used, attempt, same)
    else:
        _check_next(state, used, attempt, same)
    return state


def set_language(state, language):
    """Switch the tutor's language (any code in languages.json); the next message uses it."""
    if language in languages.codes():
        state["language"] = language
    return state
