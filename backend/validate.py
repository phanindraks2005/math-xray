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
    first_error  red    - the FIRST step where the solutions change
    carried      amber  - follows correctly from the step before, but that
                          step already contained a mistake
    new_error    red    - another break after the first one
    unclear      grey   - we could not read the step as maths
"""

import re

from sympy import Add, FiniteSet, Mul, Pow, S, Set, Symbol, Union, simplify, solveset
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

# Handwriting / OCR often gives these unicode characters.
UNICODE = {"−": "-", "–": "-", "×": "*", "·": "*", "÷": "/", "²": "^2", "³": "^3"}

# parse_expr uses Python's eval internally, so we only let through characters
# that can appear in school algebra. This blocks any attempt to run code.
ALLOWED_CHARS = re.compile(r"^[0-9a-z\s+\-*/^().]*$")


def _parse_expression(text):
    """Parse ONE side of an equation (e.g. '(x-2)(x-3)') into a SymPy expression."""
    text = text.strip()
    if not text:
        raise ValueError("One side of the '=' sign is empty")
    if len(text) > 100 or not ALLOWED_CHARS.match(text):
        raise ValueError(f"Could not read '{text}' (unexpected characters)")
    # Only single letters (x, y...) or 'sqrt' are allowed as names - again for safety.
    for word in re.findall(r"[a-z]+", text):
        if len(word) > 1 and word != "sqrt":
            raise ValueError(f"Could not understand '{word}'")
    try:
        return parse_expr(text, local_dict=LETTERS, transformations=TRANSFORMS)
    except Exception:
        raise ValueError(f"Could not read '{text}' as maths")


def parse_step(text):
    """
    Turn one written step into SymPy objects.

    Returns one of:
        {"kind": "eq",   "parts": [(lhs, rhs), ...]}   e.g. "x = 2 or x = 3" has 2 parts
        {"kind": "expr", "expr": expression}           e.g. "(x-2)(x-3)"
    Raises ValueError with a student-friendly message if it can't be read.
    """
    s = (text or "").strip().lower()
    for bad, good in UNICODE.items():
        s = s.replace(bad, good)

    # "x = 2 or x = 3" and "x = 2, x = 3" both mean: either of these.
    pieces = [p.strip() for p in re.split(r"\bor\b|,", s) if p.strip()]
    if not pieces:
        raise ValueError("This step is empty")

    # No "=" at all -> a plain expression being rewritten.
    if len(pieces) == 1 and "=" not in pieces[0]:
        return {"kind": "expr", "expr": _parse_expression(pieces[0])}

    parts = []
    for piece in pieces:
        if piece.count("=") != 1:
            raise ValueError(f"'{piece}' should have exactly one '=' sign")
        lhs, rhs = piece.split("=")
        parts.append((_parse_expression(lhs), _parse_expression(rhs)))
    return {"kind": "eq", "parts": parts}


def _free_symbols(step):
    """All letters used in a parsed step."""
    if step["kind"] == "expr":
        return step["expr"].free_symbols
    return set().union(*[(lhs - rhs).free_symbols for lhs, rhs in step["parts"]])


def pick_variable(step):
    """The unknown we solve for (usually x). Only one unknown is supported."""
    symbols = _free_symbols(step)
    if len(symbols) > 1:
        raise ValueError("Only equations with one unknown are supported")
    return symbols.pop() if symbols else Symbol("x")


# ---------------------------------------------------------------------------
# 2. Comparing two steps
# ---------------------------------------------------------------------------

def solution_set(step, var):
    """Real solutions of an equation step. 'A or B' -> solutions of A joined with B."""
    result = S.EmptySet
    for lhs, rhs in step["parts"]:
        result = Union(result, solveset(lhs - rhs, var, S.Reals))
    return result


def _meaning(step, var):
    """What a step 'means': its solution set (equation) or the expression itself."""
    return solution_set(step, var) if step["kind"] == "eq" else step["expr"]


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
    """
    if prev["kind"] != cur["kind"]:
        return None
    return _same_meaning(_meaning(prev, var), _meaning(cur, var))


def is_solved_form(step, var):
    """True for final answers like 'x = 2 or x = 3' (x on one side, a number on the other)."""
    if step["kind"] != "eq":
        return False
    return all(
        (lhs == var and not rhs.free_symbols) or (rhs == var and not lhs.free_symbols)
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


# ---------------------------------------------------------------------------
# 4. Main entry point
# ---------------------------------------------------------------------------

# Short notes shown under each step. They never reveal the answer.
NOTES = {
    "valid": "Correct: same solutions as the step before.",
    "carried": "Follows correctly from the step before, but that step already had a mistake.",
    "first_error": "Something changed here: this step does not have the same solutions as the step before.",
    "new_error": "Another change in the solutions here.",
}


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
        final_answer      "correct" | "incorrect" | "not_finished" | "unclear"
    """
    var = None
    start = None  # the parsed question (what the final answer is checked against)
    if question:
        try:
            start = parse_step(question)
            var = pick_variable(start)
        except ValueError:
            start = None

    prev = start          # the last readable step we compare against
    prev_text = question  # ...and how it was written
    first_error = None
    error_type = None
    error_before = None   # text of the step the first error was compared with
    rows = []

    for n, text in enumerate(steps, start=1):
        row = {"n": n, "text": text, "status": "unclear", "note": ""}
        rows.append(row)

        try:
            cur = parse_step(text)
            if var is None:
                var = pick_variable(cur)
            if not _free_symbols(cur) <= {var}:
                raise ValueError(f"This step uses letters other than {var}")
        except ValueError as e:
            row["note"] = str(e)
            continue  # skip it; the next step is compared with the last readable one

        if prev is None:  # no question given: the first readable step is the start
            row.update(status="valid", note="Starting point.")
            prev = start = cur
            prev_text = text
            continue

        same = equivalent(prev, cur, var)
        if same is None:
            row["note"] = "Can't compare an equation with an expression that has no '=' sign."
            continue

        if same:
            status = "carried" if first_error else "valid"
        elif first_error is None:
            status = "first_error"
            first_error = n
            error_type = classify_error(prev, cur, var)
            error_before = prev_text
        else:
            status = "new_error"
        row.update(status=status, note=NOTES[status])
        prev, prev_text = cur, text

    # Final answer, judged on the last readable student step:
    #   different solutions from the question -> incorrect (whatever its form)
    #   same solutions but not yet "x = ..."   -> not_finished
    #   same solutions and "x = ..."           -> correct
    if not any(r["status"] != "unclear" for r in rows):  # no student step could be read
        final = "unclear"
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
        "final_answer": final,
    }
