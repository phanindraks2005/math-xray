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
"""

from sympy import latex, simplify

from backend.validate import parse_step, pick_variable

# Small numbers are easiest to check by hand: 1, -1, 2, -2, ..., 10, -10, then 0.
TRY_VALUES = sorted(range(-10, 11), key=lambda v: (v == 0, abs(v), v < 0))


def show(expr):
    """Write a SymPy expression the way a student would: x^2 - 5x + 6."""
    return str(expr).replace("**", "^").replace("*", "")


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


def find_counterexample(before_text, wrong_text):
    """
    Build an experiment that shows why `wrong_text` does not follow from `before_text`.

    before_text: the step the mistake was compared with (validate's "error_before")
    wrong_text:  the first wrong step
    Returns a dict {"kind", "x", "message", "rows"}. Each row is
    {"text", "latex", "value"}: an expression (plain and LaTeX) and its value at x.
    Returns None if no small whole number exposes the mistake (e.g. the roots
    are not whole numbers).
    Raises ValueError if either step can't be read.
    """
    before, wrong = parse_step(before_text), parse_step(wrong_text)
    var = pick_variable(before)

    result = None
    side = _rewritten_side(before, wrong)
    if side is not None:
        # Quote the student's own writing, e.g. "(x+2)(x-3)", not SymPy's reordering
        # (tidied: "x**2 - 5*x" is shown as "x^2 - 5x").
        labels = tuple(t.split("=")[side].strip().replace("**", "^").replace("*", "")
                       for t in (before_text, wrong_text))
        result = _compare_values(before, wrong, side, labels, var)
    if result is None and before["kind"] == "eq" and wrong["kind"] == "eq" \
            and len(before["parts"]) == 1:
        result = _check_solution(before, wrong, var)
    return result
