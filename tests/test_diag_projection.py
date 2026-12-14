"""The projection coefficients of the source-spectrum multipoles (eq:src:PJg_eval).

The code generates them by exact polynomial algebra (``components._diag_projection``);
the paper displays them as (2l+1)(-1)^m sqrt[(S+m)!(l'+m)!/((S-m)!(l'-m)!)] times two
Wigner 3j symbols. This test evaluates the 3j closed form exactly (Racah formula in
rational arithmetic) and pins the two against each other for every diagonal structure
of the one-loop source and every l <= 8.
"""
from fractions import Fraction
from math import factorial, isqrt

from ulptkit.ulpt.components import (FACTORIZED_COMPONENTS, LOOP_COMPONENTS,
                                     _diag_projection)


def _wigner3j_parts(j1, j2, j3, m1, m2, m3):
    """(sign_and_sum, squared_prefactor): 3j = sign_and_sum * sqrt(squared_prefactor),
    Racah formula; both factors exact (Fraction). Zero if the symbol vanishes."""
    if m1 + m2 + m3 != 0 or not (abs(j1 - j2) <= j3 <= j1 + j2):
        return Fraction(0), Fraction(0)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return Fraction(0), Fraction(0)
    f = factorial
    delta = Fraction(f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1))
    pref = delta * f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    total = Fraction(0)
    kmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    kmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    for k in range(kmin, kmax + 1):
        den = (f(k) * f(j3 - j2 + m1 + k) * f(j3 - j1 - m2 + k) * f(j1 + j2 - j3 - k)
               * f(j1 - m1 - k) * f(j2 + m2 - k))
        total += Fraction((-1) ** k, den)
    sign = -1 if (j1 - j2 - m3) % 2 else 1
    return sign * total, pref


def _sqrt_fraction(q):
    n, d = q.numerator, q.denominator
    rn, rd = isqrt(n), isqrt(d)
    assert rn * rn == n and rd * rd == d, "not a perfect square"
    return Fraction(rn, rd)


def closed_form(ell, lp, m, S):
    """eq:src:PJg_eval bracket, exact."""
    s1, p1 = _wigner3j_parts(ell, S, lp, 0, 0, 0)
    s2, p2 = _wigner3j_parts(ell, S, lp, 0, m, -m)
    if s1 == 0 or s2 == 0:
        return Fraction(0)
    ratio = Fraction(factorial(S + m) * factorial(lp + m), factorial(S - m) * factorial(lp - m))
    return (2 * ell + 1) * (-1) ** m * s1 * s2 * _sqrt_fraction(ratio * p1 * p2)


def test_closed_form_matches_exact_generation():
    keys = sorted({(l, m, l % 2) for (l, m) in LOOP_COMPONENTS}
                  | {(l, m, S) for (l, m) in FACTORIZED_COMPONENTS
                     for S in ((0, 2) if m == 0 else (2,))})
    assert len(keys) == 20
    nonzero = 0
    for (lp, m, S) in keys:
        gen = _diag_projection(lp, m, S)
        for ell in range(0, 11):
            c = closed_form(ell, lp, m, S)
            assert gen.get(ell, Fraction(0)) == c, (ell, lp, m, S, gen.get(ell), c)
            nonzero += c != 0
    assert nonzero == 44
    assert closed_form(0, 1, 0, 1) == Fraction(1, 3)
    assert closed_form(0, 2, 2, 2) == Fraction(24, 5)
    assert closed_form(2, 2, 0, 0) == 1 and closed_form(4, 2, 0, 0) == 0
