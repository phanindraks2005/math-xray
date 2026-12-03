"""Tests for backend/validate.py. Run from the project root with:  pytest"""

from sympy import Symbol

from backend.validate import parse_step, validate_steps

QUESTION = "x^2-5x+6=0"


def statuses(result):
    """Just the list of statuses, e.g. ['valid', 'first_error', 'carried']."""
    return [row["status"] for row in result["steps"]]


# --- The three required cases -------------------------------------------------

def test_a_correct_solution():
    r = validate_steps(["x^2-5x+6=0", "(x-2)(x-3)=0", "x=2 or x=3"], question=QUESTION)
    assert statuses(r) == ["valid", "valid", "valid"]
    assert r["first_error_step"] is None
    assert r["error_type"] is None
    assert r["final_answer"] == "correct"


def test_b_sign_error_is_carried_forward():
    r = validate_steps(["x^2-5x+6=0", "(x+2)(x-3)=0", "x=-2 or x=3"], question=QUESTION)
    assert statuses(r) == ["valid", "first_error", "carried"]
    assert r["first_error_step"] == 2
    assert r["error_type"] == "sign_error"
    assert r["final_answer"] == "incorrect"


def test_c_zero_product_misuse():
    steps = ["x^2-5x+6=0", "x^2-5x=-6", "x(x-5)=-6", "x=-6 or x-5=-6"]
    r = validate_steps(steps, question=QUESTION)
    assert statuses(r) == ["valid", "valid", "valid", "first_error"]
    assert r["first_error_step"] == 4
    assert r["error_type"] == "zero_product_misuse"
    assert r["final_answer"] == "incorrect"


# --- Extra cases ----------------------------------------------------------------

def test_arithmetic_error():
    # Moving +6 across should give -6, not -5: one constant is off by 1.
    r = validate_steps(["x^2-5x+6=0", "x^2-5x=-5"], question=QUESTION)
    assert statuses(r) == ["valid", "first_error"]
    assert r["error_type"] == "arithmetic_error"


def test_unreadable_step_is_unclear_and_skipped():
    # Step 2 can't be read; step 3 is then compared with step 1.
    r = validate_steps(["x^2-5x+6=0", "x^2 ?? 5", "(x-2)(x-3)=0"], question=QUESTION)
    assert statuses(r) == ["valid", "unclear", "valid"]
    assert r["first_error_step"] is None


def test_not_finished_when_last_step_is_not_x_equals():
    r = validate_steps(["x^2-5x+6=0", "(x-2)(x-3)=0"], question=QUESTION)
    assert statuses(r) == ["valid", "valid"]
    assert r["final_answer"] == "not_finished"


def test_irrational_roots_and_comma_separator():
    r = validate_steps(["x^2=2", "x=sqrt(2), x=-sqrt(2)"], question="x^2-2=0")
    assert statuses(r) == ["valid", "valid"]
    assert r["final_answer"] == "correct"


def test_expression_rewrite_uses_simplify():
    r = validate_steps(["x^2-5x+6", "(x-2)(x-3)", "(x+2)(x-3)"])
    assert statuses(r) == ["valid", "valid", "first_error"]


def test_second_mistake_is_new_error():
    # Step 2 is wrong, step 3 is then a second, separate mistake.
    r = validate_steps(["x^2-5x+6=0", "(x+2)(x-3)=0", "x=-2 or x=4"], question=QUESTION)
    assert statuses(r) == ["valid", "first_error", "new_error"]


def test_parser_reads_school_notation():
    x = Symbol("x")
    step = parse_step("x(x-5) = -6")
    assert step == {"kind": "eq", "parts": [(x * (x - 5), -6)]}
    assert parse_step("X² − 5x")["expr"] == x**2 - 5 * x  # capital X and unicode


def test_parser_blocks_code():
    # parse_expr uses eval internally; anything that isn't school maths is rejected.
    r = validate_steps(["__import__('os')", "exec(chr(95))"])
    assert statuses(r) == ["unclear", "unclear"]
    assert r["final_answer"] == "unclear"
