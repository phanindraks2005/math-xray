"""Tests for backend/counterexample.py. Run from the project root with:  pytest"""

from sympy import Symbol

from backend.counterexample import find_counterexample
from backend.validate import parse_step, validate_steps

x = Symbol("x")


def test_sign_error_compares_values():
    # Case (b): x^2-5x+6 was factorised wrongly as (x+2)(x-3).
    c = find_counterexample("x^2-5x+6=0", "(x+2)(x-3)=0")
    assert c["kind"] == "compare_values"
    assert c["x"] == 1
    assert [row["value"] for row in c["rows"]] == ["2", "-6"]
    assert "Try x = 1" in c["message"]


def test_zero_product_misuse_checks_a_fake_solution():
    # Case (c): x(x-5) = -6 split into x = -6 or x-5 = -6.
    # x = -1 satisfies "x - 5 = -6", but in the step before x(x-5) = 6, not -6.
    c = find_counterexample("x(x-5)=-6", "x=-6 or x-5=-6")
    assert c["kind"] == "check_solution"
    assert c["x"] == -1
    assert [row["value"] for row in c["rows"]] == ["6", "-6"]


def test_numbers_are_real_substitutions():
    # Independently re-check the numbers with SymPy: nothing is made up.
    c = find_counterexample("x^2-5x+6=0", "(x+2)(x-3)=0")
    v = c["x"]
    assert (x**2 - 5 * x + 6).subs(x, v) == int(c["rows"][0]["value"])
    assert ((x + 2) * (x - 3)).subs(x, v) == int(c["rows"][1]["value"])


def test_never_uses_a_real_solution():
    # Roots of x^2-3x+2=0 are 1 and 2. x = 1 is tried first, so it must be skipped.
    c = find_counterexample("x^2-3x+2=0", "(x+1)(x-2)=0")
    assert c["x"] not in (1, 2)
    before = parse_step("x^2-3x+2=0")
    lhs, rhs = before["parts"][0]
    assert (lhs - rhs).subs(x, c["x"]) != 0


def test_plain_expression_rewrite():
    c = find_counterexample("x^2-5x+6", "(x+2)(x-3)")
    assert c["kind"] == "compare_values"
    assert [row["value"] for row in c["rows"]] == ["2", "-6"]


def test_returns_none_when_no_whole_number_works():
    # x^2-5x = -5 has irrational roots, and both sides changed, so no small
    # whole number shows the difference. Better to show nothing than guess.
    assert find_counterexample("x^2-5x+6=0", "x^2-5x=-5") is None


def test_constant_side_change_uses_solution_check():
    # Only the right side changed (0 -> 2) and it has no x in it, so comparing
    # "2 with 0" would be meaningless. Instead we check a fake solution:
    # x = 3 makes the new step true (9 - 9 + 2 = 2) but the step before false.
    c = find_counterexample("x^2-3x+2=0", "x^2-3x+2=2")
    assert c["kind"] == "check_solution"
    assert c["x"] == 3


def test_works_with_validate_output():
    # The intended flow: validate first, then build the lab from its output.
    steps = ["x^2-5x+6=0", "(x+2)(x-3)=0", "x=-2 or x=3"]
    r = validate_steps(steps, question="x^2-5x+6=0")
    assert r["error_before"] == "x^2-5x+6=0"
    wrong = steps[r["first_error_step"] - 1]
    assert find_counterexample(r["error_before"], wrong)["x"] == 1
