"""
counterexample.py - the Counterexample Lab.

Turns the first wrong step into a tiny experiment the student can do by hand:
put a small whole number in for x and watch the two steps disagree.

Rules:
  * Every number shown is computed by SymPy (substitution), never by the LLM.
  * We never use a real solution of the problem as the test value, because
    that would give the answer away.

Two kinds of experiment:
  1. compare_values - the student rewrote one side (e.g. factorised it).
     "Your step says (x+2)(x-3) is the same as x^2-5x+6. Try x = 1: ..."
  2. check_solution - the student's step lets in a value that does not
     really work. "Your step says x = -1 could be a solution. Put it into
     the step before: ..."
  3. piece_check - quadratic-formula working: the student's value for the
     wrong piece next to the correct working for that SAME piece, left as
     "?" to finish. "You wrote -8 for -b. Here b = -8, so -b = -(-8) = ?"
     Never the final roots.
"""

from sympy import expand, latex, simplify

from backend import formula
from backend.validate import (assignments, coefficients_of, equivalent, is_formula_line, is_side_line,
                              parameters_of, parse_step, pick_variable, substitute, tidy)

# Small numbers are easiest to check by hand: 1, -1, 2, -2, ..., 10, -10, then 0.
TRY_VALUES = sorted(range(-10, 11), key=lambda v: (v == 0, abs(v), v < 0))


def show(expr):
    """Write a SymPy expression the way a student would: x^2 - 5x + 6."""
    return tidy(str(expr))


def _value(expr, var, v):
    """expr with x = v, worked out exactly by SymPy. None if undefined (e.g. 1/0)."""
    result = expr.subs(var, v)
    return result if result.is_finite else None


def _is_true(step, var, v):
    """Does x = v satisfy this equation step? 'A or B' is true if either part is."""
    for lhs, rhs in step["parts"]:
        left, right = _value(lhs, var, v), _value(rhs, var, v)
        if left is not None and right is not None and simplify(left - right) == 0:
            return True
    return False


def _rewritten_side(before, wrong):
    """
    If the student only rewrote ONE side, return which one: 0 = left, 1 = right.
    For plain expressions (no '=') the whole thing counts as side 0.
    e.g. x^2-5x+6 = 0  ->  (x+2)(x-3) = 0   gives 0 (the left side was rewritten).
    Returns None if the step changed more than one side.
    """
    if before["kind"] == "expr" and wrong["kind"] == "expr":
        return 0
    if before["kind"] == "eq" and wrong["kind"] == "eq" \
            and len(before["parts"]) == 1 and len(wrong["parts"]) == 1:
        (l1, r1), (l2, r2) = before["parts"][0], wrong["parts"][0]
        if simplify(r1 - r2) == 0:
            return 0
        if simplify(l1 - l2) == 0:
            return 1
    return None


def _side(step, side):
    """The SymPy expression on one side (0 = left, 1 = right) of a single-part step."""
    return step["expr"] if step["kind"] == "expr" else step["parts"][0][side]


def _compare_values(before, wrong, side, labels, var):
    """Experiment 1: find x where the old and new versions of a side give different numbers."""
    old, new = _side(before, side), _side(wrong, side)
    if not (old.has(var) or new.has(var)):
        return None  # just a number changed (e.g. "= 0" became "= 1"): nothing to plug x into
    old_label, new_label = labels
    for v in TRY_VALUES:
        if before["kind"] == "eq" and _is_true(before, var, v):
            continue  # v is a real solution: using it would give the answer away
        a, b = _value(old, var, v), _value(new, var, v)
        if a is not None and b is not None and simplify(a - b) != 0:
            return {
                "kind": "compare_values",
                "x": v,
                "message": (
                    f"Your step says {new_label} is the same as {old_label}. "
                    f"Try x = {v}: {old_label} = {a}, but {new_label} = {b}. "
                    f"If they were really the same, these numbers would match."
                ),
                "rows": [
                    {"text": old_label, "latex": latex(old), "value": str(a)},
                    {"text": new_label, "latex": latex(new), "value": str(b)},
                ],
            }
    return None


def _check_solution(before, wrong, var):
    """Experiment 2: find x that the wrong step accepts but the step before rejects."""
    for v in TRY_VALUES:
        if _is_true(wrong, var, v) and not _is_true(before, var, v):
            lhs, rhs = before["parts"][0]
            a, b = _value(lhs, var, v), _value(rhs, var, v)
            # "the right side is -6" reads better than "-6 = -6" when it is just a number
            right = f"{show(rhs)} = {b}" if rhs.free_symbols else f"the right side is {b}"
            return {
                "kind": "check_solution",
                "x": v,
                "message": (
                    f"Your step says x = {v} could be a solution. "
                    f"Put x = {v} into the step before: {show(lhs)} = {a}, "
                    f"but {right}. They are not equal, so x = {v} does not really work."
                ),
                "rows": [
                    {"text": show(lhs), "latex": latex(lhs), "value": str(a)},
                    {"text": show(rhs), "latex": latex(rhs), "value": str(b)},
                ],
            }
    return None


def _par(v):
    """Put brackets round negative numbers: -60 -> (-60)."""
    return f"({v})" if v < 0 else str(v)


def _piece_lab(message, ask, your_label, your_value, check_label, expected, secret):
    """Experiment 3: the student's value for one formula piece next to the
    correct working for the same piece, left as '?' for the student to finish."""
    return {
        "kind": "piece_check",
        "message": message,
        "rows": [{"text": your_label, "latex": your_label, "value": str(your_value)},
                 {"text": check_label, "latex": check_label, "value": "?"}],
        "ask": ask,                                  # level-2 question, both languages
        "expected": str(expected),                   # server only: checks the student's answer
        "secret": [[k, str(v)] for k, v in secret],  # server only: the leak guard blocks "k = v"
    }


def _discriminant_lab(yours, coeffs):
    a, b, c = coeffs
    b2, fourac, d = simplify(b**2), simplify(4 * a * c), formula.discriminant(coeffs)
    work = f"{b2} - {_par(fourac)}"
    return _piece_lab(
        f"Under the square root you need b^2 - 4ac. You have {yours}. Here b^2 = {_par(b)}^2 = {b2} "
        f"and 4ac = 4 × {_par(a)} × {_par(c)} = {fourac}, so b^2 - 4ac = {work} = ?",
        {"en": f"Work out ${work}$. What number do you get?",
         "hinglish": f"${work}$ nikaalo. Kya number aata hai?"},
        "your b^2 - 4ac", yours, work, d, [("b^2-4ac", d), ("d", d)])


def _formula_lab(before, wrong, var):
    """Experiment 3 for a wrong line of quadratic-formula working (or None)."""
    coeffs = coefficients_of(before, var)
    if coeffs is None:
        return None
    a, b, c = coeffs

    if "coefficients" in wrong:  # a, b or c copied wrongly from the equation
        equation = f"{show(expand(a * var**2 + b * var + c))} = 0"
        meaning = {"a": "the number in front of x^2", "b": "the number in front of x (with its sign)",
                   "c": "the number on its own (with its sign)"}
        for letter, mine, right in zip("abc", wrong["coefficients"], coeffs):
            if simplify(mine - right) != 0:
                return _piece_lab(
                    f"Your line says {letter} = {mine}. Written as ax^2 + bx + c = 0, the equation is "
                    f"{equation}, so {letter} is {meaning[letter]}. Which number is that?",
                    {"en": f"In ${equation}$, what is {letter}?",
                     "hinglish": f"${equation}$ mein {letter} kya hai?"},
                    f"your {letter}", mine, f"{letter} in {equation}", right, [(letter, right)])
        return None

    if wrong["kind"] == "discriminant":
        piece = formula.bad_discriminant_piece(wrong["pieces"], coeffs)
        return _discriminant_lab(formula.value(piece, coeffs), coeffs) if piece is not None else None

    found = formula.classify_formula_line(wrong["pm_expr"], coeffs) if "pm_expr" in wrong else None
    if not found:
        return None
    p, s, r, _ = formula.split_formula_line(wrong["pm_expr"])
    if found[1] == "-b":
        return _piece_lab(
            f"The top of the formula starts with -b, which means the opposite of b. "
            f"You wrote {formula.value(p)}. Here b = {b}, so -b = -({b}) = ?",
            {"en": f"Work out $-({b})$. What number do you get?",
             "hinglish": f"$-({b})$ nikaalo. Kya number aata hai?"},
            "your -b", formula.value(p), f"-({b})", -b, [("-b", -b)])
    if found[1] == "b^2-4ac":
        return _discriminant_lab(formula.value(s) ** 2, coeffs)
    return _piece_lab(  # the bottom, 2a
        f"The bottom of the formula is 2a. You divided by {formula.value(r)}. Here a = {a}, so 2a = 2 × {_par(a)} = ?",
        {"en": f"Work out $2 × {_par(a)}$. What number do you get?",
         "hinglish": f"$2 × {_par(a)}$ nikaalo. Kya number aata hai?"},
        "your 2a", formula.value(r), f"2 × {_par(a)}", 2 * a, [("2a", 2 * a)])


def _letters_lab(before, wrong, var, params):
    """
    Letter question: put in friendly numbers for a, b, c... where the two steps
    disagree, then run the usual number experiment on that number version.
    "Try a = 1, b = -8, c = 15. Your step says ... Try x = 1: ..."
    """
    for values in assignments(params, friendly_first=True):
        b, w = substitute(before, values), substitute(wrong, values)
        if b is None or w is None or b["kind"] not in ("eq", "expr") or w["kind"] != b["kind"] \
                or equivalent(b, w, var):
            continue  # undefined here, or the two steps happen to agree for these numbers
        result = None
        side = _rewritten_side(b, w)
        if side is not None:
            labels = (show(_side(b, side)), show(_side(w, side)))
            result = _compare_values(b, w, side, labels, var)
        if result is None and b["kind"] == "eq" and len(b["parts"]) == 1:
            result = _check_solution(b, w, var)
        if result:
            where = ", ".join(f"{p} = {v}" for p, v in values.items())
            result["message"] = f"Try {where}. {result['message']}"
            return result
    return None


def find_counterexample(before_text, wrong_text):
    """
    Build an experiment that shows why `wrong_text` does not follow from `before_text`.

    before_text: the step the mistake was compared with (validate's "error_before")
    wrong_text:  the first wrong step
    Returns a dict {"kind", "x", "message", "rows"}. Each row is
    {"text", "latex", "value"}: an expression (plain and LaTeX) and its value at x.
    Formula mistakes return a "piece_check" instead (no "x"; see _piece_lab).
    Returns None if no small whole number exposes the mistake (e.g. the roots
    are not whole numbers).
    Raises ValueError if either step can't be read.
    """
    before, wrong = parse_step(before_text), parse_step(wrong_text)
    var = pick_variable(before)

    if parameters_of(before, var):  # a letter question like ax^2 + bx + c = 0
        if wrong["kind"] == "formula":
            wrong = wrong["as_eq"]
        return _letters_lab(before, wrong, var, parameters_of(before, var) | parameters_of(wrong, var))

    if is_formula_line(wrong):  # quadratic-formula working: check the wrong piece
        result = _formula_lab(before, wrong, var)
        if result or is_side_line(wrong) or "coefficients" in wrong:
            return result

    result = None
    side = _rewritten_side(before, wrong)
    if side is not None:
        # Quote the student's own writing, e.g. "(x+2)(x-3)", not SymPy's reordering
        # (tidied: "x**2 - 5*x" is shown as "x^2 - 5x").
        labels = tuple(tidy(t.split("=")[side].strip()) for t in (before_text, wrong_text))
        result = _compare_values(before, wrong, side, labels, var)
    if result is None and before["kind"] == "eq" and wrong["kind"] == "eq" \
            and len(before["parts"]) == 1:
        result = _check_solution(before, wrong, var)
    return result
