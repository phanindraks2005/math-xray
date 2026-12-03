"""
formula.py - checks for quadratic-formula working (pure SymPy, no parsing).

A student using the formula writes lines like
    a = 1, b = -8, c = 15                      coefficient line
    x = (-b ± sqrt(b^2 - 4ac))/(2a)            the formula itself
    D = b^2 - 4ac = 64 - 60 = 4                discriminant line
    x = (8 ± sqrt(64 - 60))/2                  formula with numbers put in
validate.py parses these lines; this file checks their pieces against a, b, c:
    the top must start with -b, under the root must be b^2 - 4ac, the bottom 2a.

It expects the usual unsimplified shape (-b ± sqrt(b^2 - 4ac))/(2a). If a line
has some other shape, we simply don't name the error here.
"""

from sympy import Add, Mul, S, Symbol, fraction, preorder_traversal, simplify, sqrt

PM = Symbol("pm")  # stands for "±" while we take a formula line apart
A, B, C = Symbol("a"), Symbol("b"), Symbol("c")


def value(expr, coeffs=None):
    """Work out an expression (it may be unevaluated, like 64 + 60), putting in a, b, c if given."""
    if coeffs:
        expr = expr.subs({A: coeffs[0], B: coeffs[1], C: coeffs[2]})
    return simplify(expr.doit())


def discriminant(coeffs):
    a, b, c = coeffs
    return simplify(b**2 - 4 * a * c)


def formula_is_correct(plus, minus):
    """Is the written formula really x = (-b ± sqrt(b^2 - 4ac))/(2a)?
    plus / minus: the formula with ± read as + and as -."""
    right = [(-B + sqrt(B**2 - 4 * A * C)) / (2 * A), (-B - sqrt(B**2 - 4 * A * C)) / (2 * A)]

    def same(u, v):
        return simplify(u - v) == 0

    return (same(plus, right[0]) and same(minus, right[1])) or \
           (same(plus, right[1]) and same(minus, right[0]))


# ---------------------------------------------------------------------------
# The discriminant b^2 - 4ac
# ---------------------------------------------------------------------------

def bad_discriminant_piece(pieces, coeffs):
    """The first piece of 'D = ... = ...' that is not equal to b^2 - 4ac, or None if all are right."""
    d = discriminant(coeffs)
    for piece in pieces:
        if simplify(value(piece, coeffs) - d) != 0:
            return piece
    return None


def classify_discriminant_piece(piece, coeffs):
    """
    A wrong value for b^2 - 4ac:
      '64 + 60': the two pieces b^2 = 64 and 4ac = 60 are right but were
                 combined wrongly                       -> arithmetic_error
      anything else (wrong b^2, wrong 4ac, ...)         -> discriminant_error
    """
    a, b, c = coeffs
    terms = Add.make_args(piece)
    if len(terms) == 2:
        got = sorted(abs(value(t, coeffs)) for t in terms)
        want = sorted([abs(simplify(b**2)), abs(simplify(4 * a * c))])
        if got == want:
            return "arithmetic_error"
    return "discriminant_error"


# ---------------------------------------------------------------------------
# A formula line with numbers: (p ± s)/r
# ---------------------------------------------------------------------------

def split_formula_line(pm_expr):
    """
    Take (p ± s)/r apart (pm_expr is unevaluated, with PM standing for ±).
    Returns (p, s, r, radicand) or None if the line does not have that shape.
    radicand is what is under the square root in s (or None if there is no root).
    """
    top, bottom = fraction(pm_expr)
    terms = Add.make_args(top)
    with_pm = [t for t in terms if t.has(PM)]
    if len(with_pm) != 1:
        return None
    p = Add(*[t for t in terms if not t.has(PM)], evaluate=False) if len(terms) > 1 else S.Zero
    s = Mul(*[f for f in Mul.make_args(with_pm[0]) if f != PM], evaluate=False)
    roots = [n for n in preorder_traversal(s) if n.is_Pow and n.exp == S.Half]
    return p, s, bottom, (roots[0].base if roots else None)


def classify_formula_line(pm_expr, coeffs):
    """
    Which piece of a wrong (p ± sqrt(q))/r line is wrong, checked in this order:
      p should be -b      (p equal to b instead -> sign_error, e.g. -8 for -b when b = -8)
      q should be b^2-4ac (see classify_discriminant_piece)
      r should be 2a      (-> arithmetic_error)
    Returns (error_type, piece) with piece one of "-b", "b^2-4ac", "2a", or None.
    """
    shape = split_formula_line(pm_expr)
    if shape is None:
        return None
    p, s, r, radicand = shape
    a, b, c = coeffs
    if simplify(value(p) + b) != 0:
        return ("sign_error" if simplify(value(p) - b) == 0 else "arithmetic_error"), "-b"
    if simplify(value(s) ** 2 - discriminant(coeffs)) != 0:
        kind = classify_discriminant_piece(radicand, coeffs) if radicand is not None else "arithmetic_error"
        return kind, "b^2-4ac"
    if simplify(value(r) - 2 * a) != 0:
        return "arithmetic_error", "2a"
    return None
