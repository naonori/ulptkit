r"""Exact rational algebra of the real associated-Legendre basis (Sec VI of the paper).

The convolution expansion couples components through products of basis functions

    B_{lm}(eta, phi) = P_l^m(eta) cos(m phi)        (Condon-Shortley P_l^m),

which close under multiplication (eq:cc:product),

    [i^{l1} B_{l1 m1}] [i^{l2} B_{l2 m2}]
        = sum_{lam, mt} i^{lam} G^{lam mt}_{l1 m1, l2 m2} B_{lam mt},

with real rational G carrying the folded phase (-1)^{(l1+l2-lam)/2}.  ``real_gaunt``
evaluates G literally as eq:cc:Gaunt, the closed form through two Wigner 3j
symbols,

    G = (-1)^{(l1+l2-lam)/2} (2 lam + 1)/2
        [ (l1+m1)! (l2+m2)! (lam-mt)! / ((l1-m1)! (l2-m2)! (lam+mt)!) ]^{1/2}
        (l1 l2 lam; 0 0 0) sum_{sigma=+-1} delta_{mt, |m1 + sigma m2|} (-1)^{m_sigma}
        (l1 l2 lam; m1, sigma m2, -m1 - sigma m2),

with m_+ = m1 + m2 and m_- = max(m1, m2).  The 3j symbols are computed by the Racah
formula in exact integer arithmetic; a 3j symbol with integer arguments is a signed
square root of a rational, and the product of the two symbols with the factorial
bracket is a perfect square, so G is returned as an exact ``fractions.Fraction``
(``_exact_sqrt`` asserts the square).  The Legendre projections of mu polynomials
used by the Q tables (eq:cc:Qtab) are exact polynomial integrals below.

Functions of mu are represented as pairs (w, c) meaning (1-mu^2)^{w/2} * poly(c),
with c a tuple of Fractions (ascending powers); w is reduced mod 2 by expanding
(1-mu^2) into the polynomial.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, isqrt

Poly = tuple  # tuple of Fractions, ascending powers of mu


def poly_mul(a: Poly, b: Poly) -> Poly:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] += ai * bj
    return tuple(out)


def poly_add(a: Poly, b: Poly) -> Poly:
    n = max(len(a), len(b))
    return tuple((a[i] if i < len(a) else Fraction(0))
                 + (b[i] if i < len(b) else Fraction(0)) for i in range(n))


def poly_scale(a: Poly, s) -> Poly:
    s = Fraction(s)
    return tuple(ai * s for ai in a)


_ONE_MINUS_MU2: Poly = (Fraction(1), Fraction(0), Fraction(-1))


def reduce_w(w: int, c: Poly):
    """Fold even powers of (1-mu^2)^{1/2} into the polynomial; returns w in {0,1}."""
    while w >= 2:
        w -= 2
        c = poly_mul(c, _ONE_MINUS_MU2)
    return w, c


@lru_cache(maxsize=None)
def legendre(l: int) -> Poly:
    """Legendre polynomial L_l as exact coefficients."""
    if l == 0:
        return (Fraction(1),)
    if l == 1:
        return (Fraction(0), Fraction(1))
    pm2, pm1 = legendre(l - 2), legendre(l - 1)
    a = poly_scale(poly_mul((Fraction(0), Fraction(1)), pm1),
                   Fraction(2 * l - 1, l))
    b = poly_scale(pm2, Fraction(l - 1, l))
    return poly_add(a, poly_scale(b, -1))


@lru_cache(maxsize=None)
def assoc_legendre(l: int, m: int):
    """P_l^m as (w, poly): P_l^m = (-1)^m (1-mu^2)^{m/2} d^m/dmu^m L_l
    (Condon-Shortley phase, matching scipy.special.lpmv)."""
    if m > l:
        return (0, (Fraction(0),))
    c = legendre(l)
    for _ in range(m):
        c = tuple(Fraction(i) * c[i] for i in range(1, len(c)))
        if not c:
            c = (Fraction(0),)
    if m % 2 == 1:
        c = poly_scale(c, -1)
    return reduce_w(m, c)


def integrate(w: int, c: Poly) -> Fraction:
    """int_{-1}^{1} dmu (1-mu^2)^{w/2} poly(mu), exact; w must be even (else the
    integrand is not polynomial and the caller has violated a parity rule)."""
    if w % 2 != 0:
        raise ValueError("odd residual power of sqrt(1-mu^2): parity violation")
    w, c = reduce_w(w, c)
    return sum((2 * c[i] / (i + 1) for i in range(0, len(c), 2)),
               Fraction(0))


@lru_cache(maxsize=None)
def project_assoc(w: int, c: Poly, m: int, lmax: int):
    """Coefficients {lam: Fraction} of (1-mu^2)^{w/2} poly(c) in the basis
    {P_lam^m}, lam <= lmax, by exact orthogonality."""
    out = {}
    for lam in range(m, lmax + 1):
        wl, cl = assoc_legendre(lam, m)
        val = integrate(w + wl, poly_mul(c, cl))
        if val:
            norm = Fraction(2, 2 * lam + 1)
            for i in range(lam - m + 1, lam + m + 1):
                norm *= i
            out[lam] = val / norm
    return out


def _exact_sqrt(x: Fraction) -> Fraction:
    """Square root of a Fraction that is a perfect square (else ValueError)."""
    n, d = x.numerator, x.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn * rn != n or rd * rd != d:
        raise ValueError(f"{x} is not a perfect square")
    return Fraction(rn, rd)


@lru_cache(maxsize=None)
def wigner_3j_parts(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int):
    """Wigner 3j symbol for integer arguments as (sign, S, P) with
    (j1 j2 j3; m1 m2 m3) = sign * S * sqrt(P), S and P exact Fractions (Racah formula)."""
    if m1 + m2 + m3 != 0 or not abs(j1 - j2) <= j3 <= j1 + j2:
        return (1, Fraction(0), Fraction(1))
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return (1, Fraction(0), Fraction(1))
    f = factorial
    P = Fraction(f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1))
    P *= f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    S = Fraction(0)
    for k in range(max(0, j2 - j3 - m1, j1 - j3 + m2),
                   min(j1 + j2 - j3, j1 - m1, j2 + m2) + 1):
        S += Fraction((-1) ** k, f(k) * f(j1 + j2 - j3 - k) * f(j1 - m1 - k) * f(j2 + m2 - k)
                      * f(j3 - j2 + m1 + k) * f(j3 - j1 - m2 + k))
    return ((-1 if (j1 - j2 - m3) % 2 else 1), S, P)


@lru_cache(maxsize=None)
def real_gaunt(l1: int, m1: int, l2: int, m2: int):
    """{(lam, mt): G} of eq:cc:product, evaluated as the closed form
    eq:cc:Gaunt (two Wigner 3j symbols) in exact rational arithmetic.

    Only lam with l1 + l2 + lam even and the triangle condition survive (first 3j),
    and mt in {m1 + m2, |m1 - m2|} with mt <= lam (second 3j); the two terms of the
    sigma sum coincide when m1 or m2 vanishes, which is the (delta + delta)/2 of the
    cosine product."""
    f = factorial
    out: dict = {}
    for lam in range(abs(l1 - l2), l1 + l2 + 1):
        if (l1 + l2 + lam) % 2:
            continue
        s0, S0, P0 = wigner_3j_parts(l1, l2, lam, 0, 0, 0)
        if S0 == 0:
            continue
        for mt in {m1 + m2, abs(m1 - m2)}:
            if mt > lam:
                continue
            F = Fraction(f(l1 + m1) * f(l2 + m2) * f(lam - mt),
                         f(l1 - m1) * f(l2 - m2) * f(lam + mt))
            total = Fraction(0)
            for sig, msig in ((1, m1 + m2), (-1, max(m1, m2))):
                if mt != abs(m1 + sig * m2):
                    continue
                s1, S1, P1 = wigner_3j_parts(l1, l2, lam, m1, sig * m2, -(m1 + sig * m2))
                if S1 == 0:
                    continue
                total += (-1) ** msig * s0 * s1 * S0 * S1 * _exact_sqrt(F * P0 * P1)
            val = (-1) ** ((l1 + l2 - lam) // 2) * Fraction(2 * lam + 1, 2) * total
            if val:
                out[(lam, mt)] = val
    return out


def _real_gaunt_integral(l1: int, m1: int, l2: int, m2: int):
    """Reference route (tests only): the same G as the exact polynomial integral of
    the three associated Legendre functions; an independent route to eq:cc:Gaunt."""
    w1, c1 = assoc_legendre(l1, m1)
    w2, c2 = assoc_legendre(l2, m2)
    w, c = reduce_w(w1 + w2, poly_mul(c1, c2))
    out: dict = {}
    for mt, half in ((m1 + m2, Fraction(1, 2)), (abs(m1 - m2), Fraction(1, 2))):
        proj = project_assoc(w, c, mt, l1 + l2)
        for lam, coef in proj.items():
            if (l1 + l2 + lam) % 2 != 0:
                continue
            sign = (-1) ** ((l1 + l2 - lam) // 2)
            key = (lam, mt)
            out[key] = out.get(key, Fraction(0)) + sign * half * coef
    return {k: v for k, v in out.items() if v}


def legendre_project(w: int, c: Poly, lmax: int):
    """{ell: Fraction} with ell-coefficients (2 ell + 1)/2 int dmu L_ell(mu) *
    (1-mu^2)^{w/2} poly(c), the Legendre projection used by the Q tables."""
    out = {}
    for ell in range(0, lmax + 1):
        val = integrate(w, poly_mul(c, legendre(ell)))
        if val:
            out[ell] = Fraction(2 * ell + 1, 2) * val
    return out
