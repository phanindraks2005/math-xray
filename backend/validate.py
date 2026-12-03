"""
validate.py - THE CORE of Math X-Ray.

SymPy (not the LLM) decides whether each step of the student's working is
mathematically correct.

The one idea behind it:
    A step is VALID if it has exactly the same real solutions as the step
    before it. (For plain expressions with no "=", the two must be
    algebraically identical instead.)

So we never need to know "the right method". If a student goes from
x^2 - 5x + 6 = 0 to (x+2)(x-3) = 0, the solutions change from {2, 3} to
{-2, 3}, so that step is where the reasoning broke.

Step statuses (also used as colours in the UI):
    valid        green  - same solutions as the step before
    given        blue   - a coefficient line (a = 1, b = -8, c = 15) that matches
                          the equation, or the quadratic formula written correctly
    first_error  red    - the FIRST step where the solutions change
    carried      amber  - follows correctly from the step before, but that
                          step already contained a mistake
    new_error    red    - another break after the first one
    unclear      grey   - we could not read the step as maths

Quadratic-formula working is supported too (checks in formula.py):
    a = 1, b = -8, c = 15          -> the equation ax^2 + bx + c = 0
    x = (8 ± sqrt(64 - 60))/2      -> "x = 5 or x = 3"  (± gives two values)
    (8 ± sqrt(64 - 60))/2          -> the set of values {5, 3}
    D = b^2 - 4ac = 64 - 60 = 4    -> a side calculation, checked on its own
    x = (-b ± sqrt(b^2 - 4ac))/(2a) -> the formula itself
"""

import itertools
import random
import re

from sympy import (Add, FiniteSet, Integer, Mul, Poly, Pow, Rational, S, Set, Symbol, Union, expand,
                   preorder_traversal, simplify, solveset)
from sympy.polys.polyerrors import PolynomialError

from backend import formula
from sympy.parsing.sympy_parser import (
    convert_xor,                          # lets students write x^2 instead of x**2
    implicit_multiplication_application,  # lets students write 5x and x(x-5)
    parse_expr,
    rationalize,                          # turns 0.5 into 1/2 so comparisons are exact
    standard_transformations,
)

# ---------------------------------------------------------------------------
# 1. Parsing: student text -> SymPy objects
# ---------------------------------------------------------------------------

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
    rationalize,
)

# Every single letter is a plain Symbol. Without this, "x(x-5)" would be read
# as a function call x(...) instead of x times (x-5).
LETTERS = {c: Symbol(c) for c in "abcdefghijklmnopqrstuvwxyz"}

# Letters that may stand for numbers in a general question like ax^2 + bx + c = 0.
# x is the unknown; these are "parameters".
PARAMETER_LETTERS = "abcdkmnpqr"
PARAMETERS = {LETTERS[c] for c in PARAMETER_LETTERS}
# Names kept whole; any other run of letters (like "ax") is split into a product (a*x).
FUNCTIONS = {"sqrt", "sin", "cos", "tan"}

# Handwriting / OCR often gives these unicode characters.
# (Δ becomes δ when lower-cased; we read it as D, the discriminant.)
UNICODE = {"−": "-", "–": "-", "×": "*", "·": "*", "⋅": "*", "∙": "*", "÷": "/", "²": "^2", "³": "^3",
           "₁": "1", "₂": "2", "δ": "d"}

# parse_expr uses Python's eval internally, so we only let through characters
# that can appear in school algebra. This blocks any attempt to run code.
ALLOWED_CHARS = re.compile(r"^[0-9a-z\s+\-*/^().±]*$")


def tidy(text):
    """
    SymPy style -> school style, for showing maths to the student:
    x**2 -> x^2 and 5*x -> 5x, but a sign BETWEEN TWO NUMBERS is kept (4*1*15 -> 4·1·15),
    otherwise 4*1*15 would turn into 4115.
    """
    text = text.replace("**", "^")
    text = re.sub(r"(?<=\d)\s*\*\s*(?=\d)", "·", text)
    return text.replace("*", "")


def _parse_expression(text, evaluate=True, pm=False):
    """
    Parse ONE side of an equation (e.g. '(x-2)(x-3)') into a SymPy expression.
    evaluate=False keeps the student's structure ('64 + 60' stays two pieces).
    pm=True reads '±' as the symbol formula.PM, so a formula line can be taken apart.
    """
    text = text.strip()
    if not text:
        raise ValueError("One side of the '=' sign is empty")
    if len(text) > 100 or not ALLOWED_CHARS.match(text):
        raise ValueError(f"Could not read '{text}' (unexpected characters)")
    # Names: single letters, a few function names, or letters written side by side
    # ("ax" = a*x, "4ac" = 4*a*c). Anything else is refused - again for safety.
    text = re.sub(r"[a-z]+", _split_letters, text)
    local = LETTERS
    if pm:  # added AFTER the safety check: "pm" is our own name, not the student's
        text = text.replace("±", "+pm*")
        local = {**LETTERS, "pm": formula.PM}
    try:
        return parse_expr(text, local_dict=local, transformations=TRANSFORMS, evaluate=evaluate)
    except Exception:
        raise ValueError(f"Could not read '{text}' as maths")


def _split_letters(match):
    """'ax' -> 'a*x', '4ac' -> '4a*c' (letters side by side multiply). 'sqrt' stays whole."""
    word = match.group()
    if len(word) == 1 or word in FUNCTIONS:
        return word
    if set(word) <= set("x" + PARAMETER_LETTERS):
        return "*".join(word)
    raise ValueError(f"Could not understand '{word}'")


# Words and symbols students put in front of a line: "∴ x = 2", "=> x = 2", "Ans: x = 2",
# "so x = 2". They carry no maths, so they are dropped before reading the line.
LEADING = re.compile(r"^(?:∴|⇒|=>|→|->|ans(?:wer)?\s*[:.\-]|sol(?:ution)?\s*[:.\-]|solve\s*:?|"
                     r"hence\b|so\b|therefore\b|thus\b)[\s,:]*", re.IGNORECASE)


def strip_leading(text):
    """'∴ Ans: x = 2' -> 'x = 2' (repeated, so several leading words all go)."""
    s = (text or "").strip()
    while True:
        cut = LEADING.sub("", s, count=1)
        if cut == s:
            return s
        s = cut.strip()


def _normalize(text):
    """Lower-case, standard symbols, and the usual ways of writing x = ... as plain 'x ='."""
    s = strip_leading((text or "").strip().lower())
    for bad, good in UNICODE.items():
        s = s.replace(bad, good)
    s = s.replace("+/-", "±").replace("+-", "±")
    s = re.sub(r"√\s*\(", "sqrt(", s)
    s = re.sub(r"√\s*(\d+)", r"sqrt(\1)", s)
    # Dots as multiplication signs: a number with 2+ dots (4.1.15) can't be a decimal,
    # so it always means 4 × 1 × 15. (A single dot, like 2.1, is tried both ways: see check_line.)
    s = re.sub(r"\d+(?:\.\d+){2,}", lambda m: m.group().replace(".", "*"), s)
    # A fraction bar under letters: "b/2a" means b/(2a), "/4a^2" means /(4a^2).
    s = re.sub(rf"/\s*(\d+\s*[{PARAMETER_LETTERS}]+(?:\^\d+)?)(?![\w(])", r"/(\1)", s)
    # "x1,2 =", "x₁,₂ =", "x_1,2 =", "x1, x2 =" all mean "x =" (and so do "x1 =" / "x2 =")
    s = re.sub(r"\b([a-z])\s*_?\s*1\s*,\s*(?:\1\s*_?\s*)?2\s*=", r"\1 =", s)
    s = re.sub(r"\b([a-z])\s*_?\s*[12]\s*=", r"\1 =", s)
    return s


def _bracket_fraction(text):
    """
    A fraction bar written on one line: 'P ± Q / R' means the WHOLE top over the
    WHOLE bottom, (P ± Q)/(R). Only applies when the ± is outside any brackets,
    a '/' comes after it, and none comes before it. So '(8 ± 2)/2' and
    '-b/(2a) ± sqrt(d)/(2a)' (two separate fractions) are left alone.
    """
    depth, pm_seen, slash, slash_before = 0, False, None, False
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch == "±":
            pm_seen = True
        elif depth == 0 and ch == "/":
            if pm_seen:
                slash = i
            else:
                slash_before = True
    if slash is None or slash_before:
        return text
    return f"({text[:slash].strip()})/({text[slash + 1:].strip()})"


def _with_pm(text, step):
    """Parse one side. A '±' gives TWO expressions (with + and with -), and the
    unevaluated ± version is kept in step['pm_expr'] for formula.py."""
    if "±" not in text:
        return [_parse_expression(text)]
    step["has_pm"] = True
    text = _bracket_fraction(text)
    values = [_parse_expression(text.replace("±", "+")), _parse_expression(text.replace("±", "-"))]
    try:  # only used to name a mistake, so a failure here must not make the line unreadable
        step.setdefault("pm_expr", _parse_expression(text, evaluate=False, pm=True))
    except ValueError:
        pass
    return values


COEFFICIENT_LINE = re.compile(r"^a\s*=\s*(.+?)[\s,;]+b\s*=\s*(.+?)[\s,;]+c\s*=\s*(.+?)[\s,;.]*$")


def _coefficient_line(match):
    """'a = 1, b = -8, c = 15' -> the equation x^2 - 8x + 15 = 0 it stands for."""
    a, b, c = (_parse_expression(v) for v in match.groups())
    if a.free_symbols or b.free_symbols or c.free_symbols:
        raise ValueError("a, b and c should be numbers")
    if a == 0:
        raise ValueError("a cannot be 0 in a quadratic")
    x = LETTERS["x"]
    return {"kind": "eq", "parts": [(a * x**2 + b * x + c, S.Zero)], "coefficients": (a, b, c)}


def _formula_statement(s):
    """
    'x = (-b ± sqrt(b^2 - 4ac))/(2a)' -> is it the correct formula?
    In a NUMBER question this line is a side line (status "given"). In a LETTER
    question (ax^2 + bx + c = 0) it is the final answer, so the ordinary
    equation is kept too, in "as_eq".
    """
    lhs, _, rhs = s.partition("=")
    as_eq = {"kind": "eq", "parts": []}
    plus, minus = _with_pm(rhs, as_eq)
    left = _parse_expression(lhs)
    as_eq["parts"] = [(left, plus), (left, minus)]
    return {"kind": "formula", "correct": formula.formula_is_correct(plus, minus), "as_eq": as_eq}


def _discriminant_line(s):
    """'D = b^2 - 4ac = 64 - 60 = 4' -> its pieces after the label, kept unevaluated."""
    pieces = [p for p in s.split("=")[1:] if p.strip()]
    if not pieces:
        raise ValueError("Write what D is equal to")
    exprs = [_parse_expression(p, evaluate=False) for p in pieces]
    if any(e.free_symbols - {formula.A, formula.B, formula.C} for e in exprs):
        raise ValueError("Only a, b, c and numbers can appear in this line")
    return {"kind": "discriminant", "pieces": exprs}


def parse_step(text):
    """
    Turn one written step into SymPy objects.

    Returns one of:
        {"kind": "eq",   "parts": [(lhs, rhs), ...]}  "x = 2 or x = 3" has 2 parts; a
                                                      coefficient line also has "coefficients"
        {"kind": "expr", "expr": expression}          e.g. "(x-2)(x-3)"
        {"kind": "values", "values": [...]}           e.g. "(8 ± sqrt(4))/2" -> [5, 3]
        {"kind": "formula", "correct": True/False}    the quadratic formula itself
        {"kind": "discriminant", "pieces": [...]}     "D = 64 - 60 = 4"
    Lines with ± also keep "pm_expr" (for formula.py).
    "x1 = 5" (one of the answers, on its own line) is marked "partial".
    "x = (8+2)/2 = 10/2 = 5" has "chain_ok": False if its parts are not all equal.
    Raises ValueError with a student-friendly message if it can't be read.
    """
    partial = _is_single_root_line(text)
    s = _normalize(text)
    if not s:
        raise ValueError("This step is empty")
    if NO_REAL_ROOTS.search(s):  # "no real roots", "no real solution", "roots are not real"...
        return {"kind": "no_real_roots"}
    bare = s.replace(" ", "").replace("**", "^").replace("*", "")

    match = COEFFICIENT_LINE.match(s)
    if match:
        return _coefficient_line(match)
    if bare.startswith(("d=", "b^2-4ac=")):
        return _discriminant_line(s)
    if "4ac" in bare and "±" in bare and "=" in bare:
        return _formula_statement(s)

    # "x = 2 or x = 3" and "x = 2, x = 3" both mean: either of these.
    pieces = [p.strip() for p in re.split(r"\bor\b|,", s) if p.strip()]
    if not pieces:
        raise ValueError("This step is empty")
    step = {"kind": "eq", "parts": []}

    if all("=" not in p for p in pieces):  # no "=" at all
        exprs = [e for p in pieces for e in _with_pm(p, step)]
        if len(exprs) == 1 and exprs[0].free_symbols:  # a plain expression being rewritten
            return {"kind": "expr", "expr": exprs[0]}
        if any(e.free_symbols - PARAMETERS for e in exprs):  # values may contain a, b, c...
            raise ValueError("Write each answer as 'x = ...'")
        return {"kind": "values", "values": exprs, **({"pm_expr": step["pm_expr"]} if "pm_expr" in step else {})}

    for piece in pieces:
        if "=" not in piece and step["parts"]:  # "x = 5, 3": the 3 also means "x = 3"
            left, sides = step["parts"][-1][0], [piece]
        elif "=" not in piece:
            raise ValueError(f"'{piece}' needs an '=' sign")
        else:
            lhs, *sides = piece.split("=")
            left = _parse_expression(lhs)
        # A chain "x = (8+2)/2 = 10/2 = 5": every part must be equal; the last one counts.
        values = [_with_pm(side, step) for side in sides]
        first = FiniteSet(*values[0])
        if any(not _same_meaning(first, FiniteSet(*v)) for v in values[1:]):
            step["chain_ok"] = False
        step["parts"] += [(left, right) for right in values[-1]]
    if partial:
        step["partial"] = True
    return step


NO_REAL_ROOTS = re.compile(r"\bno\s+real\s+(?:roots?|solutions?|values?)\b|\b(?:roots?|solutions?)\s+(?:are|is)\s+not\s+real\b|"
                           r"\bnot\s+real\s+(?:roots?|solutions?)\b|\bno\s+(?:roots?|solutions?)\b|\bimaginary\s+roots?\b")


def _is_single_root_line(text):
    """'x1 = 5' or 'x₂ = 3': ONE of the answers on its own line (not 'x1,2 = ...' or 'x1 = 5, x2 = 3')."""
    s = strip_leading((text or "").strip().lower())
    for bad, good in UNICODE.items():
        s = s.replace(bad, good)
    labels = re.findall(r"\b[a-z]\s*_?\s*[12]\s*[=,]", s)
    return bool(re.match(r"[a-z]\s*_?\s*[12]\s*=", s)) and len(labels) == 1


def _free_symbols(step):
    """All letters used in a parsed step (the unknown and any parameters a, b, c...)."""
    if step["kind"] == "expr":
        return step["expr"].free_symbols
    if step["kind"] == "values":
        return set().union(*[v.free_symbols for v in step["values"]])
    if step["kind"] != "eq":  # formula, discriminant: checked separately
        return set()
    return set().union(*[(lhs - rhs).free_symbols for lhs, rhs in step["parts"]])


def pick_variable(step):
    """The unknown we solve for: x if it is there, else the one non-parameter letter."""
    symbols = _free_symbols(step)
    if LETTERS["x"] in symbols or not symbols:
        return LETTERS["x"]
    unknowns = symbols - PARAMETERS
    if len(unknowns) > 1 or (not unknowns and len(symbols) > 1):
        raise ValueError("Only equations with one unknown are supported")
    return (unknowns or symbols).pop()


def parameters_of(step, var):
    """The parameter letters (a, b, c, ...) used in a step: empty for a number question."""
    return _free_symbols(step) - {var}


# ---------------------------------------------------------------------------
# 2. Comparing two steps
# ---------------------------------------------------------------------------

def solution_set(step, var, domain=S.Reals):
    """Real solutions of an equation step. 'A or B' -> solutions of A joined with B."""
    if step["kind"] == "no_real_roots":
        return S.EmptySet
    result = S.EmptySet
    for lhs, rhs in step["parts"]:
        result = Union(result, solveset(lhs - rhs, var, domain))
    return result


def _meaning(step, var, domain=S.Reals):
    """What a step 'means': its solution set (equation), its set of values, or the expression.
    domain=S.Complexes is used when there are no real solutions (see _relation)."""
    if step["kind"] in ("eq", "no_real_roots"):
        return solution_set(step, var, domain)
    if step["kind"] == "values":  # real values only, like solveset over the reals
        return FiniteSet(*[v for v in step["values"] if domain == S.Complexes or v.is_real is not False])
    return step["expr"]


def _same_meaning(a, b):
    """True if two meanings (from _meaning) are mathematically the same."""
    if isinstance(a, Set):
        if isinstance(a, FiniteSet) and isinstance(b, FiniteSet):
            # Compare element by element with simplify, so that e.g.
            # (5+sqrt(13))/2 and 5/2+sqrt(13)/2 count as the same number.
            def inside(p, s):
                return any(simplify(p - q) == 0 for q in s)
            return all(inside(p, b) for p in a) and all(inside(q, a) for q in b)
        return a == b  # EmptySet, Reals, etc.
    return simplify(a - b) == 0


def equivalent(prev, cur, var):
    """
    True  -> cur says the same thing as prev (a valid step).
    False -> cur changed the meaning (a mistake).
    None  -> can't compare (an equation next to a plain expression).
    Equations and value lines are both sets of solutions, so they can be compared.
    """
    sets = ("eq", "values", "no_real_roots")
    if not (prev["kind"] == cur["kind"] == "expr" or (prev["kind"] in sets and cur["kind"] in sets)):
        return None
    return _relation(prev, cur, var)


# ---------------------------------------------------------------------------
# Letter questions (ax^2 + bx + c = 0): compare by putting in numbers
# ---------------------------------------------------------------------------
# Solving with letters in general is slow and messy for SymPy. Instead we put in
# 5 sets of random numbers for a, b, c, ... and compare the two steps as number
# problems each time. If the steps agree for all 5, they are equivalent. The
# random generator has a fixed seed, so the result is the same every run.

CHECKS = 5
SEED = 2024
SMALL = [n for n in range(-9, 10) if n != 0]
FRIENDLY = [{"a": 1, "b": -8, "c": 15}, {"a": 2, "b": -7, "c": 3}, {"a": -1, "b": 3, "c": 4}]


def assignments(params, friendly_first=False):
    """
    Values to put in for the letters: never 0 (so dividing by a is allowed), and
    b^2 - 4ac > 0 when a, b, c are all there (two real solutions).
    friendly_first: start with easy whole numbers, for showing to students.
    """
    names = sorted(params, key=str)
    rng = random.Random(SEED)
    candidates = [{p: Integer(f.get(str(p), 2)) for p in names} for f in FRIENDLY] if friendly_first else []
    candidates += [{p: Rational(rng.choice(SMALL), rng.choice([1, 1, 2])) for p in names} for _ in range(40)]
    for values in candidates:
        a, b, c = (values.get(LETTERS[n]) for n in "abc")
        if None not in (a, b, c) and b**2 - 4 * a * c <= 0:
            continue
        yield values


def substitute(step, values):
    """The step with numbers put in for the letters, or None if that divides by zero."""
    def put(e):
        e = e.subs(values)
        return None if e.has(S.ComplexInfinity, S.NaN) else e

    if step["kind"] == "expr":
        e = put(step["expr"])
        return None if e is None else {**step, "expr": e}
    if step["kind"] == "values":
        vals = [put(v) for v in step["values"]]
        return None if None in vals else {**step, "values": vals}
    if step["kind"] == "eq":
        parts = [(put(l), put(r)) for l, r in step["parts"]]
        return None if any(None in p for p in parts) else {**step, "parts": parts}
    return step


def _relation(before, step, var, inside=False, checks=CHECKS):
    """
    inside=False: do `before` and `step` have the same solutions?
    inside=True:  is every solution of `step` one of the solutions of `before`?
    With letters (a, b, c...) this is checked for `checks` sets of numbers.
    Returns True / False, or None if no set of numbers could be used.
    """
    def compare(b, s):
        mb, ms = _meaning(b, var), _meaning(s, var)
        if "no_real_roots" in (b["kind"], s["kind"]):  # "no real roots" is right when there are none
            return mb == S.EmptySet and ms == S.EmptySet
        if mb == S.EmptySet and ms == S.EmptySet:
            # No real solutions on either side would make every line look "the same",
            # so compare the complex solutions instead (x^2 + 2x + 5 = 0 has -1 ± 2i).
            mb, ms = _meaning(b, var, S.Complexes), _meaning(s, var, S.Complexes)
        return _all_inside(ms, mb) if inside else _same_meaning(mb, ms)

    params = parameters_of(before, var) | parameters_of(step, var)
    if not params:
        return compare(before, step)
    done = 0
    for values in assignments(params):
        b, s = substitute(before, values), substitute(step, values)
        if b is None or s is None:
            continue  # these numbers divide by zero somewhere: try the next ones
        if not compare(b, s):
            return False
        done += 1
        if done == checks:
            return True
    return True if done else None


def is_side_line(step):
    """The formula itself or a 'D = ...' line: checked on its own, never the new 'line before'."""
    return step["kind"] in ("formula", "discriminant")


def is_formula_line(step):
    """Any line of quadratic-formula working."""
    return is_side_line(step) or "coefficients" in step or "pm_expr" in step


def coefficients_of(step, var):
    """(a, b, c) of a quadratic line 'ax^2 + bx + c = 0' (any arrangement), else None."""
    if "coefficients" in step:
        return step["coefficients"]
    if step["kind"] != "eq" or len(step["parts"]) != 1:
        return None
    lhs, rhs = step["parts"][0]
    try:
        poly = Poly(expand(lhs - rhs), var)
    except PolynomialError:
        return None
    return tuple(poly.all_coeffs()) if poly.degree() == 2 else None


def line_ok(before, step, var):
    """
    Is `step` a correct line to write after `before`?  True / False / None (can't tell).
    Normal lines: same solutions (equivalent). The formula: written correctly.
    A 'D = ...' line: every piece equals b^2 - 4ac for the a, b, c of `before`.
    """
    if step.get("chain_ok") is False:  # "x = (8+2)/2 = 12/2": the parts don't agree
        return False
    if step["kind"] == "formula":
        return step["correct"]
    if step["kind"] == "discriminant":
        coeffs = coefficients_of(before, var)
        return None if coeffs is None else formula.bad_discriminant_piece(step["pieces"], coeffs) is None
    if step.get("partial"):  # "x1 = 5": must be ONE of the solutions of the line before
        if before["kind"] not in ("eq", "values"):
            return None
        return _relation(before, step, var, inside=True)
    return equivalent(before, step, var)


def _all_inside(some, solutions):
    """True if every value in `some` is one of `solutions` (both finite sets)."""
    if not (isinstance(some, FiniteSet) and isinstance(solutions, FiniteSet)):
        return False
    return all(any(simplify(p - q) == 0 for q in solutions) for p in some)


def answers_complete(question, values, var):
    """Do the answers given on separate lines (x1 = ..., x2 = ...) make up ALL the solutions?"""
    return bool(_relation(question, {"kind": "values", "values": list(values)}, var))


def answers_inside(question, values, var):
    """Are the answers given on separate lines all real solutions (maybe not all of them)?"""
    return bool(_relation(question, {"kind": "values", "values": list(values)}, var, inside=True))


def divides_by(step):
    """Parameter letters that appear in a denominator, e.g. {a} for 'bx/a'."""
    exprs = [e for pair in step.get("parts", []) for e in pair] + step.get("values", []) + \
            ([step["expr"]] if step["kind"] == "expr" else [])
    found = set()
    for e in exprs:
        for node in preorder_traversal(e):
            if node.is_Pow and node.exp.is_negative:
                found |= node.base.free_symbols & PARAMETERS
    return found


# ---------------------------------------------------------------------------
# Reading a line the way a student means it
# ---------------------------------------------------------------------------

SINGLE_DOT = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])")


def other_readings(text):
    """
    A dot between two numbers may be a decimal point OR a multiplication dot
    (many students write 2.1 for 2 × 1). Yields (text, note) for every OTHER way
    of reading the single-dot numbers in `text` (at most 3 of them, so at most 7 readings).
    """
    spots = list(SINGLE_DOT.finditer(text))[:3]
    for choice in itertools.product([False, True], repeat=len(spots)):
        if not any(choice):
            continue  # all decimals: that is the normal reading
        new, notes = text, []
        for spot, as_times in zip(spots, choice):
            if as_times:
                number = spot.group()
                dot = spot.start() + number.index(".")
                new = new[:dot] + "*" + new[dot + 1:]  # same length, so later positions still fit
                notes.append(f"{number} as {number.replace('.', ' × ')}")
        yield new, "(Read " + " and ".join(notes) + ".)"


def continue_line(text, label):
    """A line starting with '=' continues the line above: '= (8 ± 2)/2' -> 'x = (8 ± 2)/2'."""
    stripped = (text or "").strip()
    if stripped.startswith("=>"):  # "=> x = 2" is a leading arrow, not a continuation
        return text
    return f"{label} {stripped}" if stripped.startswith("=") else text


def _check_letters(step, var):
    if not _free_symbols(step) <= {var} | PARAMETERS:
        raise ValueError(f"This step uses letters other than {var} (and a, b, c, k, m, n, p, q, r)")


def _read(text, before, var):
    """parse_step, but in a LETTER question the formula line is an ordinary step (the answer)."""
    step = parse_step(text)
    if step["kind"] == "formula" and before is not None and parameters_of(before, var):
        step = step["as_eq"]
    _check_letters(step, var)
    return step


ROUNDED_NOTE = "Correct (rounded). The exact answer is better."


def rounded_match(before, step, var, whole=True):
    """
    'x = 1.41 or x = -1.41' after x^2 = 2: is every number within 0.01 of a real solution
    of `before` (and, if whole, is every solution matched)? Only for plain number answers.
    """
    if parameters_of(before, var) or before["kind"] not in ("eq", "values"):
        return False
    if step["kind"] == "eq" and is_solved_form(step, var):
        given = [rhs for _, rhs in step["parts"]]
    elif step["kind"] == "values":
        given = step["values"]
    else:
        return False
    if not given or not all(g.is_number and g.is_real for g in given):
        return False
    roots = _meaning(before, var)
    if not isinstance(roots, FiniteSet) or not roots:
        return False

    def near(a, b):
        return abs(float(a - b)) <= 0.01

    if not all(any(near(g, r) for r in roots) for g in given):
        return False
    return not whole or all(any(near(g, r) for g in given) for r in roots)


def check_line(before, text, var):
    """
    Read one line and check it against `before`.
    If it is wrong as read, and it has a number like 2.1, try reading the dot as
    multiplication; use that reading only if it makes the step correct.
    Returns (step, ok, text_used, note): ok is True / False / None (can't tell),
    note says which reading was used (or ""). Raises ValueError if the line can't be read.
    """
    step = _read(text, before, var)
    ok = line_ok(before, step, var)
    if ok is False:
        for variant, note in other_readings(text):
            try:
                other = _read(variant, before, var)
            except ValueError:
                continue
            if line_ok(before, other, var):
                return other, True, variant, note
        if rounded_match(before, step, var, whole=not step.get("partial")):
            step["rounded"] = True  # e.g. x = 1.41 for sqrt(2): accepted, with a note
            return step, True, text, ""
    return step, ok, text, ""


def is_solved_form(step, var):
    """True for final answers like 'x = 2 or x = 3' (x on one side, no x on the other).
    A line with ± and only numbers ('x = (8 ± 2)/2') is not a final answer yet: the values
    still need working out. With letters ('x = (-b ± sqrt(b^2 - 4ac))/(2a)') it is."""
    if step["kind"] == "no_real_roots":
        return True  # "no real roots" is a finished answer
    if step["kind"] != "eq":
        return False
    if step.get("has_pm") and not any(rhs.free_symbols - {var} for _, rhs in step["parts"]):
        return False
    return all(
        (lhs == var and var not in rhs.free_symbols) or (rhs == var and var not in lhs.free_symbols)
        for lhs, rhs in step["parts"]
    )


# ---------------------------------------------------------------------------
# 3. Error type: simple, deterministic checks on the first wrong step
# ---------------------------------------------------------------------------

def _one_change_variants(expr, change, parent=None):
    """
    Yield copies of `expr` in which exactly ONE part has been changed.
    change(node, parent) returns a list of replacements for that node.
    Example: for (x+2)(x-3) with a sign flip we get (x-2)(x-3), (x+2)(x+3), ...
    """
    for new_node in change(expr, parent):
        yield new_node
    for i, arg in enumerate(expr.args):
        for new_arg in _one_change_variants(arg, change, expr):
            yield expr.func(*expr.args[:i], new_arg, *expr.args[i + 1:])


def _flip_sign(node, parent):
    """Change the sign of one number or one term (never touch powers like x^2)."""
    if isinstance(parent, Pow):
        return []
    if (node.is_Number and node != 0) or isinstance(parent, Add):
        return [-node]
    return []


def _nudge_number(node, parent):
    """Change one whole number by a small amount (-10..10)."""
    if isinstance(parent, Pow) or not node.is_Integer:
        return []
    return [node + d for d in range(-10, 11) if d != 0]


def _step_variants(step, change):
    """All versions of a step with exactly one small change somewhere in it."""
    if step["kind"] == "expr":
        for e in _one_change_variants(step["expr"], change):
            yield {"kind": "expr", "expr": e}
        return
    for i, (lhs, rhs) in enumerate(step["parts"]):
        for side, expr in ((0, lhs), (1, rhs)):
            for new in _one_change_variants(expr, change):
                parts = list(step["parts"])
                parts[i] = (new, rhs) if side == 0 else (lhs, new)
                yield {"kind": "eq", "parts": parts}


def _fixable_by(prev, wrong, var, change):
    """True if ONE small change to the wrong step makes it correct again."""
    target = _meaning(prev, var)
    return any(_same_meaning(target, _meaning(v, var)) for v in _step_variants(wrong, change))


def _is_zero_product_misuse(prev, wrong, var):
    """
    The student had (A)(B) = c with c NOT zero, then split it into
    'A = ... or B = ...'. The zero-product rule only works when the product is 0.
    """
    if prev["kind"] != "eq" or len(prev["parts"]) != 1:
        return False
    if wrong["kind"] != "eq" or len(wrong["parts"]) < 2:
        return False
    lhs, rhs = prev["parts"][0]
    for product, other in ((lhs, rhs), (rhs, lhs)):
        factors_with_x = [f for f in Mul.make_args(product) if f.has(var)]
        if isinstance(product, Mul) and len(factors_with_x) >= 2 and not other.has(var) and other != 0:
            return True
    return False


def classify_error(prev, wrong, var):
    """
    Name the kind of mistake made going from `prev` to `wrong`.
    Returns 'zero_product_misuse', 'sign_error', 'arithmetic_error' or 'unknown'.
    'unknown' means a later phase will ask the LLM for a *suspected* misconception.
    """
    if _is_zero_product_misuse(prev, wrong, var):
        return "zero_product_misuse"
    if _fixable_by(prev, wrong, var, _flip_sign):
        return "sign_error"
    if _fixable_by(prev, wrong, var, _nudge_number):
        return "arithmetic_error"
    return "unknown"


def _classify_with_letters(before, wrong, var):
    """
    A mistake in a letter question: is it ONE sign flip (e.g. +4ac instead of -4ac)?
    Each candidate is tested with 1 set of numbers first (fast), then confirmed with 5.
    Otherwise 'unknown' (the LLM may then suggest a misconception).
    """
    if wrong["kind"] not in ("eq", "expr"):
        return "unknown"
    for variant in _step_variants(wrong, _flip_sign):
        if _relation(before, variant, var, checks=1) and _relation(before, variant, var):
            return "sign_error"
    return "unknown"


def loses_solution(before, wrong, var):
    """True if `wrong` keeps only SOME of the solutions of `before` (e.g. x^2 = 5x -> x = 5:
    dividing by x lost x = 0)."""
    if parameters_of(before, var) | parameters_of(wrong, var):
        return False
    if before["kind"] not in ("eq", "values") or wrong["kind"] not in ("eq", "values"):
        return False
    mb, mw = _meaning(before, var), _meaning(wrong, var)
    return (isinstance(mb, FiniteSet) and isinstance(mw, FiniteSet) and 0 < len(mw) < len(mb)
            and _all_inside(mw, mb))


def classify_mistake(before, wrong, var):
    """
    Name ANY mistake, including quadratic-formula ones:
      coefficient line that doesn't match       -> coefficient_error
      the formula written wrongly               -> formula_error
      'D = ...' or (p ± sqrt(q))/r line         -> formula.py names the wrong piece
      a solution went missing                   -> lost_solution
      everything else                           -> classify_error() above
    """
    if loses_solution(before, wrong, var):
        return "lost_solution"
    if "coefficients" in wrong:
        return "coefficient_error"
    if wrong["kind"] == "formula":
        return "formula_error"
    if wrong.get("chain_ok") is False:  # "(8+2)/2 = 12/2": a calculation inside the line went wrong
        return "arithmetic_error"
    if parameters_of(before, var) | parameters_of(wrong, var):
        return _classify_with_letters(before, wrong, var)
    coeffs = coefficients_of(before, var)
    if wrong["kind"] == "discriminant":
        piece = formula.bad_discriminant_piece(wrong["pieces"], coeffs) if coeffs else None
        return formula.classify_discriminant_piece(piece, coeffs) if piece is not None else "unknown"
    if "pm_expr" in wrong and coeffs:
        found = formula.classify_formula_line(wrong["pm_expr"], coeffs)
        if found:
            return found[0]
    if wrong["kind"] not in ("eq", "expr") or before["kind"] not in ("eq", "expr"):
        return "unknown"
    return classify_error(before, wrong, var)


# ---------------------------------------------------------------------------
# 4. Main entry point
# ---------------------------------------------------------------------------

# Short notes shown under each step. They never reveal the answer.
NOTES = {
    "valid": "Correct: same solutions as the step before.",
    "given": "Given: a, b and c match the equation.",
    "carried": "Follows correctly from the step before, but that step already had a mistake.",
    "first_error": "Something changed here: this step does not have the same solutions as the step before.",
    "new_error": "Another change in the solutions here.",
}


def _note(step, status):
    """The note for a step, worded for formula lines where that reads better."""
    error = status in ("first_error", "new_error")
    if step["kind"] == "formula":
        return "This is not the quadratic formula." if error else "The quadratic formula, written correctly."
    if step["kind"] == "discriminant":
        return "b^2 - 4ac is not worked out correctly here." if error else "Correct: b^2 - 4ac is worked out right."
    if "coefficients" in step and error:
        return "These are not the a, b and c of the equation."
    if step.get("rounded") and not error:
        return ROUNDED_NOTE
    if step.get("lost") and error:
        return "A solution was lost in this step."
    return NOTES[status]


UNSUPPORTED = "Math X-Ray currently checks quadratic (and linear) equations. This question type is coming soon."


def is_supported(step, var):
    """A polynomial equation (or expression) in the unknown of degree 2 or less."""
    if step["kind"] not in ("eq", "expr"):
        return step["kind"] in ("values", "no_real_roots")
    exprs = [l - r for l, r in step["parts"]] if step["kind"] == "eq" else [step["expr"]]
    for e in exprs:
        try:
            poly = Poly(expand(e), var)
        except PolynomialError:
            return False  # sin(x), 1/x, sqrt(x)... not a polynomial in x
        if poly.degree() > 2 or any(c.has(var) for c in poly.all_coeffs()):
            return False
    return True


WORDS = re.compile(r"[a-z]{3,}")


def _unsupported_question(question):
    """Is this question something we can't check yet? (trig, AP, geometry, word problems...)"""
    text = strip_leading(_normalize(question))
    try:
        step = parse_step(question)
        return not is_supported(step, pick_variable(step))
    except ValueError:
        # Can't read it as maths. If it has words (not just a typo in an equation),
        # it is a word problem or another type of question.
        return bool(set(WORDS.findall(text)) - FUNCTIONS)


def unsupported_result(steps):
    """The result for a question type we don't check: no red steps, just the message."""
    return {"variable": None, "unsupported": True, "message": UNSUPPORTED,
            "steps": [{"n": n, "text": t, "status": "unclear", "note": ""} for n, t in enumerate(steps, start=1)],
            "first_error_step": None, "error_type": None, "error_before": None,
            "last_line": None, "answers": [], "final_answer": "unsupported"}


def validate_steps(steps, question=None):
    """
    Check every step of a student's working.

    steps:    list of strings, e.g. ["x^2-5x+6=0", "(x-2)(x-3)=0", "x=2 or x=3"]
    question: the original equation as a string. Step 1 is compared with it.
              If missing or unreadable, step 1 is taken as the starting point.

    Returns a dict:
        variable          the unknown, e.g. "x"
        steps             [{"n", "text", "status", "note"}, ...]
        first_error_step  step number (1-based) of the first mistake, or None
        error_type        e.g. "sign_error", or None if there is no mistake
        error_before      text of the step the first mistake was compared with
                          (used by the Counterexample Lab), or None
        last_line         text of the last readable line that is not a side line
        final_answer      "correct" | "incorrect" | "not_finished" | "unclear"
    """
    if question and _unsupported_question(question):
        return unsupported_result(steps)
    var = None
    start = None  # the parsed question (what the final answer is checked against)
    if question:
        try:
            start = parse_step(question)
            var = pick_variable(start)
        except ValueError:
            start = None

    prev = start          # the last readable step we compare against
    prev_text = question  # ...and how it was written (in the reading we used)
    first_error = None
    error_type = None
    error_before = None   # text of the step the first error was compared with
    rows = []
    label = None          # what a line starting with "=" continues: the unknown (x), or D
    answers = []          # values from "x1 = ...", "x2 = ..." lines at the end

    for n, text in enumerate(steps, start=1):
        row = {"n": n, "text": text, "status": "unclear", "note": ""}
        rows.append(row)
        line = continue_line(text, label or str(var or "x"))

        try:
            if var is None:
                var = pick_variable(parse_step(line))
            if prev is None:
                cur, same, used, reading = parse_step(line), None, line, ""
                _check_letters(cur, var)
            else:
                cur, same, used, reading = check_line(prev, line, var)
        except ValueError as e:
            row["note"] = str(e)
            continue  # skip it; the next step is compared with the last readable one
        if cur["kind"] in ("eq", "discriminant"):
            label = "D" if cur["kind"] == "discriminant" else str(var)

        if prev is None:  # no question given: the first readable step is the start
            if is_side_line(cur):
                row["note"] = "Write the equation first, then this line can be checked."
                continue
            if not is_supported(cur, var):  # no question: the first step decides
                return unsupported_result(steps)
            row.update(status="valid", note="Starting point.")
            prev = start = cur
            prev_text = used
            continue

        if same is None:
            row["note"] = ("Write the equation (or a, b and c) before this line so it can be checked."
                           if is_side_line(cur) else
                           "Can't compare an equation with an expression that has no '=' sign.")
            continue

        if same:
            if cur["kind"] == "formula":
                status = "given"  # a correct formula is never "built on" an error
            elif first_error:
                status = "carried"
            else:
                status = "given" if "coefficients" in cur else "valid"
        elif first_error is None:
            status = "first_error"
            first_error = n
            error_type = classify_mistake(prev, cur, var)
            error_before = prev_text
        else:
            status = "new_error"
        if not same and loses_solution(prev, cur, var):
            cur["lost"] = True
        # Dividing by a letter is allowed (a can't be 0 in a quadratic), but we say so.
        assumed = sorted(str(p) for p in divides_by(cur) - divides_by(prev))
        assumption = f"(Assumes {', '.join(assumed)} ≠ 0.)" if assumed and same else ""
        row.update(status=status, note=" ".join(t for t in (_note(cur, status), reading, assumption) if t))
        if cur.get("partial"):  # "x1 = 5": one answer; it never becomes the "line before"
            answers += [rhs for _, rhs in cur["parts"]]
        elif not is_side_line(cur):  # side lines never become the "line before"
            prev, prev_text = cur, used
            answers = []

    # Final answer, judged on the last readable student step:
    #   different solutions from the question -> incorrect (whatever its form)
    #   same solutions but not yet "x = ..."   -> not_finished
    #   same solutions and "x = ..."           -> correct
    # If it ends with "x1 = ...", "x2 = ..." lines, those answers together are judged.
    if not any(r["status"] != "unclear" for r in rows):  # no student step could be read
        final = "unclear"
    elif answers:
        if answers_complete(start, answers, var) or rounded_match(start, {"kind": "values", "values": answers}, var):
            final = "correct"
        elif answers_inside(start, answers, var):
            final = "not_finished"  # right so far, but a solution is missing
        else:
            final = "incorrect"
    elif prev.get("rounded") and rounded_match(start, prev, var):
        final = "correct"  # rounded, with the note on that line
    elif not equivalent(start, prev, var):  # None (can't compare) also counts as not correct
        final = "incorrect"
    elif not is_solved_form(prev, var):
        final = "not_finished"
    else:
        final = "correct"

    return {
        "variable": str(var) if var is not None else None,
        "steps": rows,
        "first_error_step": first_error,
        "error_type": error_type,
        "error_before": error_before,
        "last_line": prev_text if prev is not None else None,  # where the tutor carries on from
        "answers": [str(a) for a in answers],  # from "x1 = ...", "x2 = ..." lines at the end
        "final_answer": final,
    }
