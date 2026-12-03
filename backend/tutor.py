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
from backend.validate import (PARAMETER_LETTERS, UNICODE, answers_complete, check_line, classify_mistake,
                              continue_line, equivalent, is_formula_line, is_side_line, is_solved_form,
                              parameters_of, parse_step, pick_variable, solution_set, tidy)

log = logging.getLogger("math_xray.tutor")

MAX_LEVEL = 4
LEVEL_NAMES = ["Nudge", "Concept", "Check with a number", "Worked example", "Guided explanation"]
LANGUAGES = ("en", "hinglish")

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

# ---------------------------------------------------------------------------
# Fixed sentences (both languages). Used for praise, checks and safe fallbacks.
# ---------------------------------------------------------------------------

PHRASES = {
    "fixed": {"en": "Yes! That's right: it has the same solutions as the line before.",
              "hinglish": "Haan! Yeh sahi hai: iske solutions pichli line jaise hi hain."},
    "carry_on": {"en": "Now carry on from here by yourself. What is your next step?",
                 "hinglish": "Ab yahan se khud aage badho. Tumhara agla step kya hai?"},
    "good_step": {"en": "Correct. Keep going: what comes next?",
                  "hinglish": "Sahi hai. Aage badho: ab kya aayega?"},
    "done": {"en": "Final answer checked: it is correct. Well done, you fixed it yourself!",
             "hinglish": "Final answer check kar liya: bilkul sahi hai. Shabaash, tumne khud theek kiya!"},
    "all_correct": {"en": "Every step checks out and the final answer is correct. Well done!",
                    "hinglish": "Har step sahi hai aur final answer bhi sahi hai. Bahut badhiya!"},
    "not_finished": {"en": "Everything so far is correct, but you haven't reached 'x = ...' yet. What is your next step?",
                     "hinglish": "Ab tak sab sahi hai, par abhi 'x = ...' tak nahi pahunche. Agla step kya hoga?"},
    "fix_grey": {"en": "Some lines could not be read. Please correct the grey lines, or type your next step.",
                 "hinglish": "Kuch lines padhi nahi ja saki. Grey lines theek karo, ya apna agla step likho."},
    "same_as_before": {"en": "That is just the line before {label} again. Now write {label} again, changing it correctly.",
                       "hinglish": "Yeh to {label} se pehle wali line hi hai. Ab {label} dobara likho, sahi badlav ke saath."},
    "cant_read": {"en": "I couldn't read that ({error}). Could you type it again?",
                  "hinglish": "Yeh samajh nahi aaya ({error}). Kya tum dobara type kar sakte ho?"},
    "need_equation": {"en": "Please write a full equation with an '=' sign.",
                      "hinglish": "Please '=' ke saath poori equation likho."},
    "diag_right": {"en": "Right, it is {value}. {explain} Now try {label} again.",
                   "hinglish": "Sahi, yeh {value} hai. {explain} Ab {label} phir se try karo."},
    "diag_wrong": {"en": "Not quite: at x = {x}, ${text}$ is {value}. {explain}",
                   "hinglish": "Thoda galat: x = {x} par ${text}$ ka value {value} hai. {explain}"},
    "diag_wrong_piece": {"en": "Not quite: ${text}$ is {value}. {explain}",
                         "hinglish": "Thoda galat: ${text}$ ka value {value} hai. {explain}"},
    "already_done": {"en": "You have already solved it correctly!",
                     "hinglish": "Tum yeh pehle hi sahi solve kar chuke ho!"},
    "new_step": {"en": "your new step", "hinglish": "tumhara naya step"},
    "or": {"en": "or", "hinglish": "ya"},
}

# Level 1: the one idea behind each kind of mistake.
CONCEPTS = {
    "sign_error": {
        "en": "When you factorise, check it by multiplying the brackets back out. Every term and every sign must come back exactly as in the line before.",
        "hinglish": "Factorise karne ke baad brackets ko multiply karke check karo. Har term aur har sign pichli line jaisa hi wapas aana chahiye."},
    "arithmetic_error": {
        "en": "When a term moves to the other side of '=', its sign flips but its size stays the same. Re-check each number in {label}.",
        "hinglish": "Jab koi term '=' ke doosri side jaata hai, uska sign badalta hai par value wahi rehti hai. {label} ka har number dobara check karo."},
    "zero_product_misuse": {
        "en": "If A × B = 0, then A = 0 or B = 0. This rule only works when the product is 0. If A × B equals any other number, first bring everything to one side so that it equals 0.",
        "hinglish": "Agar A × B = 0 ho, tab A = 0 ya B = 0. Yeh rule sirf tab chalta hai jab product 0 ho. Agar A × B kisi aur number ke barabar hai, to pehle sab kuch ek side laao taaki woh 0 ke barabar ho."},
    "unknown": {
        "en": "Every step must keep exactly the same solutions as the line before it. Compare {label} with the line just above it.",
        "hinglish": "Har step ke solutions pichli line jaise hi rehne chahiye. {label} ko uske upar wali line se compare karo."},
    # Quadratic-formula mistakes ("formula_..." is used when the wrong line is formula working)
    "coefficient_error": {
        "en": "First write the equation as ax^2 + bx + c = 0. Then a is the number in front of x^2, b is the number in front of x, and c is the number on its own. Each one keeps its sign.",
        "hinglish": "Pehle equation ko ax^2 + bx + c = 0 ki tarah likho. Phir a, x^2 ke aage wala number hai, b, x ke aage wala number, aur c akela number. Har number apne sign ke saath aata hai."},
    "formula_sign_error": {
        "en": "In the formula the top starts with -b, which means the opposite of b. If b is negative, -b is positive.",
        "hinglish": "Formula mein upar -b aata hai, matlab b ka ulta. Agar b negative hai, to -b positive hoga."},
    "formula_arithmetic_error": {
        "en": "Work out each piece on its own: first b^2, then 4ac, then subtract. Watch every sign, and divide by 2a at the end.",
        "hinglish": "Har hissa alag se nikaalo: pehle b^2, phir 4ac, phir minus karo. Har sign dhyan se dekho, aur aakhir mein 2a se divide karo."},
    "discriminant_error": {
        "en": "The part under the square root is b^2 - 4ac. Put in a, b and c with their signs, work out b^2 and 4ac separately, then subtract.",
        "hinglish": "Square root ke andar b^2 - 4ac aata hai. a, b aur c ko unke sign ke saath rakho, b^2 aur 4ac alag se nikaalo, phir minus karo."},
    "formula_error": {
        "en": "The quadratic formula is x = (-b ± sqrt(b^2 - 4ac))/(2a). Compare what you wrote with it, piece by piece.",
        "hinglish": "Quadratic formula hai x = (-b ± sqrt(b^2 - 4ac))/(2a). Jo tumne likha hai use isse hissa-hissa compare karo."},
}


def _concept_key(state):
    """Which CONCEPTS entry fits this mistake (formula working gets its own wording)."""
    kind = state["error_type"]
    if state.get("formula_mistake") and f"formula_{kind}" in CONCEPTS:
        return f"formula_{kind}"
    return kind if kind in CONCEPTS else "unknown"


def _phrase(state, key, **values):
    return PHRASES[key][state["language"]].format(**values)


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
    if cx["kind"] == "piece_check":  # formula working: work out the correct piece
        yours = cx["rows"][0]["value"]
        explain = {"en": f"So it should be that number, not {yours}.",
                   "hinglish": f"To yeh wahi number hona chahiye, {yours} nahi."}
        return {"question": cx["ask"][lang], "expected": cx["expected"], "text": cx["rows"][1]["text"],
                "x": None, "explain": explain}
    v, (first, second) = cx["x"], cx["rows"]
    if cx["kind"] == "compare_values":  # ask about the student's own (wrong) expression
        asked = second
        question = {"en": f"Work out ${second['text']}$ when x = {v}. What number do you get?",
                    "hinglish": f"x = {v} par ${second['text']}$ ka value nikaalo. Kya number aata hai?"}
        explain = {"en": f"And ${first['text']}$ at x = {v} is {first['value']}. They should be equal, but they are not.",
                   "hinglish": f"Aur x = {v} par ${first['text']}$ ka value {first['value']} hai. Dono barabar hone chahiye, par nahi hain."}
    else:  # check_solution: test the value the student's step lets in
        asked = first
        question = {"en": f"Put x = {v} into ${first['text']}$. What number do you get?",
                    "hinglish": f"${first['text']}$ mein x = {v} rakho. Kya number aata hai?"}
        explain = {"en": f"But the right side is {second['value']}, so x = {v} does not really work.",
                   "hinglish": f"Lekin right side {second['value']} hai, isliye x = {v} sach mein kaam nahi karta."}
    # explain is kept in both languages: the student may switch language before answering
    return {"question": question[lang], "expected": asked["value"], "text": asked["text"],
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
    concept = CONCEPTS[_concept_key(state)][lang].format(label=label)
    if level == 4 and state.get("formula_mistake"):  # formula working: redo it piece by piece
        return {"en": f"Go back to {label} and redo it one piece at a time, slowly. {concept} "
                      f"Check each piece before moving on. Now write {label} again.",
                "hinglish": f"{label} par wapas jao aur use ek-ek hissa karke dheere se dobara karo. {concept} "
                            f"Har hissa check karke hi aage badho. Ab {label} dobara likho."}[lang]
    if level == 0:
        return {"en": f"Look again at {label}. Does it really say the same thing as the line before it?",
                "hinglish": f"{label} ko dhyan se dekho. Kya yeh sach mein pichli line jaisi hi baat kehta hai?"}[lang]
    if level == 1:
        return concept
    if level == 2:
        if state["diagnostic"]:
            return {"en": "Let's test it with a number.", "hinglish": "Chalo ek number se test karte hain."}[lang]
        return {"en": f"Put any small number for x into both {label} and the line before it. Do they agree?",
                "hinglish": f"x ki jagah koi chhota number {label} aur usse pehle wali line dono mein rakho. Kya dono match karte hain?"}[lang]
    if level == 3:
        intro = {"en": "Here is a similar problem with different numbers. Each line keeps the same solutions as the line before:",
                 "hinglish": "Yeh ek milta-julta sawaal hai, alag numbers ke saath. Har line ke solutions pichli line jaise hi hain:"}[lang]
        outro = {"en": f"Now do the same for {label}.", "hinglish": f"Ab {label} ke liye yahi karo."}[lang]
        return "\n".join([intro, *worked_example(state), outro])  # one line of maths per line
    return {"en": f"Go back to the line before {label} and redo just that one change, slowly. {concept} "
                  f"When you have a new version, test it: put a small number for x into it and into the line before. "
                  f"If both agree, you have it. Now write {label} again.",
            "hinglish": f"{label} se pehle wali line par wapas jao aur sirf woh ek badlav dheere se dobara karo. {concept} "
                        f"Naya version likhne ke baad test karo: x ki jagah ek chhota number dono lines mein rakho. "
                        f"Agar dono match karein, to sahi hai. Ab {label} dobara likho."}[lang]


def _hint_prompt(state, level):
    """Everything the LLM needs to write one hint. The true solutions are NOT included."""
    language = ("English" if state["language"] == "en" else
                "Hinglish (Hindi written in Roman script, e.g. 'Dekho, step 2 mein...'). "
                "Keep all maths in standard notation.")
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
        f"Language: {'English' if state['language'] == 'en' else 'Hinglish (Hindi in Roman script)'}."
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
        "language": language if language in LANGUAGES else "en",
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
        complete = is_solved_form(step, x) and equivalent(question, step, x)
    if complete:
        state["phase"] = "done"
        _say(state, _phrase(state, "done"))
        return True
    return False


def _climb(state):
    """Wrong again: one level up (max 4) and a new, different hint."""
    state["level"] = min(state["level"] + 1, MAX_LEVEL)
    _give_hint(state)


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
    """Switch between English and Hinglish; the next message uses the new language."""
    if language in LANGUAGES:
        state["language"] = language
    return state
