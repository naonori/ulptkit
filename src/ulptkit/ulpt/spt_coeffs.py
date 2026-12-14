r"""Coefficient tables of the one-loop redshift-space SPT multipoles (auto and cross).

The SPT-matched source of the redshift-space assembly needs the biased one-loop SPT
multipoles P_l2 = tree + P22 + P13. Three ingredient families are tabulated here; the
downstream assembly combines them with the FFTLog machinery of the engine.

Index convention: a function label "nmab" carries mu^{2n} f^m b1^a X^b, with X = b2u for
the 22-type and X = b3u for the 13-type. The Eulerian linear bias is b1 = 1 + b1u.

Cross statistics (cross=True): the same-tracer real--redshift cross spectrum replaces
the redshift-space kernel on one leg with the real-space galaxy kernel. The 13-type
receives both orderings (third-order real x linear redshift and vice versa) and the
linear-leg prefactor is absorbed into the kernels, so the cross multipole weight is
w_{ell,n} = a_{ell,n} (no b1 + f mu^2 fold). Two raw cross 13-type kernels
(B^rs_1220 = B^rs_2310 = -84) are pure infrared constants whose IR-removed versions
vanish identically; the IR content they carry is the genuine line-of-sight breaking
D_rs = (1/2) f^2 mu^2 k^2 sigmabar^2, restored analytically through
``drs_cross_multipole_coeff`` (subtracted from the cross P13 and from the cross DM
term, so it cancels in the source and survives only in the resummation exponent).
In the f -> 0 limit A^rs = A|_{f=0} and B^rs = b1 B|_{f=0}.

* Angle coefficients a_{l,n} = (2l+1)/2 int L_l(mu) mu^{2n} dmu, exact via Fraction:
  (2l+1)(2n)! / ((2n-l)!! (2n+l+1)!!) for even l <= 2n, else 0.

* 22-type: the squared second-order kernel separates into seven configuration-space
  products xi^{gamma}_{l12} xi^{-gamma}_{l12} (the pairs below); each label carries a
  fixed vector of per-pair rational coefficients, and one multipole assembles as
  C^{(L)}_{gamma,l12} = sum_labels a_{L,n} f^m b1^a b2u^b c_{gamma,l12}.

* 13-type: the closed forms below are the FULL-SPHERE angular integral of the standard
  specialized Z_3(k, p, -p). That published kernel is a one-sided representative of the
  loop integrand, obtained by relabelling p -> -p inside the isotropic integral: it is
  not even in p, whereas the symmetrized kernel is (Z_3^sym = [Z_3^rep(p) +
  Z_3^rep(-p)]/2). Integrating it over the full solid angle -- as was done to derive the
  Btilde closed forms -- is exact, and the result is regression-tested at f != 0 against
  a direct quadrature of Z_3^sym in tests/test_rsd_kernels.py. Any rederivation must
  keep the full mu_p range: a half-range quadrature doubled on an assumed-even
  integrand, or reuse of the representative against a non-isotropic weight, is wrong.
  Bounded IR-removed kernels Btilde_label(y), y = q/k, entering a log-space
  Mellin convolution. The closed forms cancel y^4-scale terms against the log at both
  ends of the ratio grid, catastrophically in float64, so exact series take over
  outside 0.05 < y < 20 and the removable y = 1 point uses the finite limit. The
  multipole weight is w_{l,n} = b1 a_{l,n} + f a_{l,n+1} (the b1 + f mu^2 prefactor of
  the 13-type loop folded in).

* Tree (Kaiser): P^tree_l = [(b1 + f mu^2)^2]_l P_lin.

All values are exact rationals validated at the P(k) level by the test suite (the f = 0
monopole must reproduce the real-space SPT loop of ``ulpt.matched``).
"""
from __future__ import annotations

from fractions import Fraction as Fr

import numpy as np

# The seven (gamma, l12) configuration-space product pairs.
PAIRS = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3), (2, 0), (2, 2)]


def _factorial(n: int) -> int:
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def _double_factorial(n: int) -> int:
    if n <= 0:
        return 1
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def a_ln(ell: int, n: int) -> Fr:
    """Angle coefficient a_{l,n} (exact). Zero unless ell is even and ell <= 2n."""
    if ell % 2 or ell > 2 * n:
        return Fr(0)
    return (Fr(2 * ell + 1) * _factorial(2 * n)
            / (_double_factorial(2 * n - ell) * _double_factorial(2 * n + ell + 1)))


# ----------------------------------------------------------------------
# 22-type per-function coefficients c_{gamma,l12}, keyed label -> {pair: Fr}.
# ----------------------------------------------------------------------
def _mk(rows):
    out = {}
    for label, vals in rows.items():
        out[label] = {p: Fr(v) for p, v in zip(PAIRS, vals) if v != 0}
    return out


# label -> (n, m, a, b): mu^{2n} f^m b1^a b2u^b
A22_INDEX = {
    "0002": (0, 0, 0, 2), "0011": (0, 0, 1, 1), "0020": (0, 0, 2, 0),
    "1101": (1, 1, 0, 1), "1110": (1, 1, 1, 0), "1111": (1, 1, 1, 1), "1120": (1, 1, 2, 0),
    "1201": (1, 2, 0, 1), "1210": (1, 2, 1, 0), "1220": (1, 2, 2, 0),
    "2200": (2, 2, 0, 0), "2201": (2, 2, 0, 1), "2210": (2, 2, 1, 0), "2220": (2, 2, 2, 0),
    "2300": (2, 3, 0, 0), "2310": (2, 3, 1, 0), "3300": (3, 3, 0, 0), "3310": (3, 3, 1, 0),
    "2400": (2, 4, 0, 0), "3400": (3, 4, 0, 0), "4400": (4, 4, 0, 0),
}

# Values in PAIRS order [(0,0),(0,2),(0,4),(1,1),(1,3),(2,0),(2,2)].
C22 = _mk({
    "0002": ["32/735", "-64/1029", "32/1715", 0, 0, 0, 0],
    "0011": ["-72/245", "88/343", "64/1715", "-8/35", "8/35", 0, 0],
    "0020": ["1219/1470", "671/1029", "32/1715", "62/35", "8/35", "1/6", "1/3"],
    "1101": ["-152/735", "136/1029", "128/1715", "-8/35", "8/35", 0, 0],
    "1110": ["1003/735", "1606/1029", "128/1715", "116/35", "24/35", "1/3", "2/3"],
    "1111": ["-8/21", "8/21", 0, "-8/35", "8/35", 0, 0],
    "1120": ["41/21", "22/21", 0, "132/35", "8/35", "1/3", "2/3"],
    "1201": ["8/105", "-16/147", "8/245", 0, 0, 0, 0],
    "1210": ["-9/35", "11/49", "8/245", "-1/5", "1/5", 0, 0],
    "1220": ["-1/6", "1/6", 0, 0, 0, "1/6", "-1/6"],
    "2200": ["851/1470", "871/1029", "128/1715", "54/35", "16/35", "1/6", "1/3"],
    "2201": ["-32/105", "40/147", "8/245", "-8/35", "8/35", 0, 0],
    "2210": ["49/15", "397/147", "8/245", "249/35", "31/35", "2/3", "4/3"],
    "2220": ["4/3", "1/6", 0, "2", 0, 0, "1/2"],
    "2300": ["-19/105", "17/147", "16/245", "-1/5", "1/5", 0, 0],
    "2310": ["-2/3", "2/3", 0, "-1/5", "1/5", "1/3", "-1/3"],
    "3300": ["146/105", "227/147", "16/245", "117/35", "23/35", "1/3", "2/3"],
    "3310": ["7/3", "2/3", 0, "19/5", "1/5", 0, "1"],
    "2400": ["1/20", "-1/14", "3/140", 0, 0, 0, 0],
    "3400": ["-7/15", "19/42", "1/70", "-1/5", "1/5", "1/6", "-1/6"],
    "4400": ["21/20", "3/7", "3/140", "9/5", "1/5", 0, "1/2"],
})


# Cross 22-type kernels A^rs_nmab: label -> (n, m, a, b) for mu^{2n} f^m b1^a b2u^b.
A22_CROSS_INDEX = {
    "0002": (0, 0, 0, 2), "0011": (0, 0, 1, 1), "0020": (0, 0, 2, 0),
    "1101": (1, 1, 0, 1), "1110": (1, 1, 1, 0), "1111": (1, 1, 1, 1), "1120": (1, 1, 2, 0),
    "1201": (1, 2, 0, 1), "1210": (1, 2, 1, 0), "2201": (2, 2, 0, 1), "2210": (2, 2, 1, 0),
}

C22_CROSS = _mk({
    "0002": ["32/735", "-64/1029", "32/1715", 0, 0, 0, 0],
    "0011": ["-72/245", "88/343", "64/1715", "-8/35", "8/35", 0, 0],
    "0020": ["1219/1470", "671/1029", "32/1715", "62/35", "8/35", "1/6", "1/3"],
    "1101": ["-76/735", "68/1029", "64/1715", "-4/35", "4/35", 0, 0],
    "1110": ["1003/1470", "803/1029", "64/1715", "58/35", "12/35", "1/6", "1/3"],
    "1111": ["-4/21", "4/21", 0, "-4/35", "4/35", 0, 0],
    "1120": ["41/42", "11/21", 0, "66/35", "4/35", "1/6", "1/3"],
    "1201": ["4/105", "-8/147", "4/245", 0, 0, 0, 0],
    "1210": ["-9/70", "11/98", "4/245", "-1/10", "1/10", 0, 0],
    "2201": ["-16/105", "20/147", "4/245", "-4/35", "4/35", 0, 0],
    "2210": ["89/105", "187/294", "4/245", "25/14", "3/14", "1/6", "1/3"],
})


def c22_multipole(L: int, *, f: float, b1: float, b2u: float,
                  cross: bool = False):
    """C^{(L)}_{gamma,l12} for one multipole L: {pair: float}."""
    index = A22_CROSS_INDEX if cross else A22_INDEX
    ctab = C22_CROSS if cross else C22
    out = {p: 0.0 for p in PAIRS}
    for label, (n, m, a, b) in index.items():
        aLn = a_ln(L, n)
        if aLn == 0:
            continue
        weight = float(aLn) * (f ** m) * (b1 ** a) * (b2u ** b)
        for p, c in ctab[label].items():
            out[p] += weight * float(c)
    return out


# ----------------------------------------------------------------------
# 13-type IR-removed Btilde kernels. Each label maps to (closed form, value at y = 1,
# (n, m, a, b)); Ly = ln|(y+1)/(y-1)|.
# ----------------------------------------------------------------------
def _Ly(y):
    return np.log(np.abs((y + 1.0) / (y - 1.0)))


def _btilde_table():
    def f0001(y):
        return (12 * y**4 - 44 * y**2 - 44 + 12 / y**2
                - 6 * (y - 1)**4 * (y + 1)**4 / y**3 * _Ly(y))

    def f0010(y):
        return (-42 * y**4 + 100 * y**2 + 10 + 12 / y**2
                + 3 * (y - 1)**3 * (y + 1)**3 * (7 * y**2 + 2) / y**3 * _Ly(y))

    def f1100(y):
        return (-18 * y**4 + 12 * y**2 - 78 + 36 / y**2
                + 9 * (y - 1)**3 * (y + 1)**3 * (y**2 + 2) / y**3 * _Ly(y))

    def f1110(y):
        return (-108 * y**4 + 288 * y**2 + 108
                + 54 * (y - 1)**3 * (y + 1)**3 / y * _Ly(y))

    def f1200(y):
        return (27 * y**4 - 99 * y**2 - 99 + 27 / y**2
                - 27 * (y - 1)**4 * (y + 1)**4 / (2 * y**3) * _Ly(y))

    def f2200(y):
        return (-81 * y**4 + 189 * y**2 + 9 + 27 / y**2
                + 27 * (y - 1)**3 * (y + 1)**3 * (3 * y**2 + 1) / (2 * y**3) * _Ly(y))

    return {
        "0001": (f0001, -64.0, (0, 0, 0, 1)),
        "0010": (f0010, 80.0, (0, 0, 1, 0)),
        "1100": (f1100, -48.0, (1, 1, 0, 0)),
        "1110": (f1110, 288.0, (1, 1, 1, 0)),
        "1200": (f1200, -144.0, (1, 2, 0, 0)),
        "2200": (f2200, 144.0, (2, 2, 0, 0)),
    }


_BTILDE = _btilde_table()


def _btilde_cross_table():
    """IR-removed cross 13-type kernels Btilde^rs_nmab(y) (closed forms; the raw
    kernels carry IR constants {0, -168, 0, -168, -168, 0, -168} removed here).
    The pure-constant kernels B^rs_1220 = B^rs_2310 = -84 vanish after IR removal
    and are not tabulated; their IR content is the analytic D_rs correction.

    The two f-independent labels are the auto ones with the bias index shifted by the
    extra b1 of the real leg (0001 -> 0011, 0010 -> 0020): at f = 0 the cross kernel is
    b1 times the auto one, so the y dependence is the same function, not a copy of it.
    Both the closed form and the series are taken from the auto table rather than
    restated, since a restated identity is one that can later be edited on one side."""
    def f1101(y):
        return (6 * y**4 - 22 * y**2 - 22 + 6 / y**2
                - 3 * (y - 1)**4 * (y + 1)**4 / y**3 * _Ly(y))

    def f1110(y):
        return (-30 * y**4 + 56 * y**2 - 34 + 24 / y**2
                + 3 * (y - 1)**3 * (y + 1)**3 * (5 * y**2 + 4) / y**3 * _Ly(y))

    def f1120(y):
        return (-54 * y**4 + 144 * y**2 + 54
                + 27 * (y - 1)**3 * (y + 1)**3 / y * _Ly(y))

    def f1210(y):
        return (9 * (3 * y**6 - 11 * y**4 - 11 * y**2 + 3) / (2 * y**2)
                - 27 * (y - 1)**4 * (y + 1)**4 / (4 * y**3) * _Ly(y))

    def f2210(y):
        return (9 * (-9 * y**6 + 21 * y**4 + y**2 + 3) / (2 * y**2)
                + 27 * (y - 1)**3 * (y + 1)**3 * (3 * y**2 + 1) / (4 * y**3) * _Ly(y))

    return {
        "0011": (_BTILDE["0001"][0], -64.0, (0, 0, 1, 1)),
        "0020": (_BTILDE["0010"][0], 80.0, (0, 0, 2, 0)),
        "1101": (f1101, -32.0, (1, 1, 0, 1)),
        "1110": (f1110, 16.0, (1, 1, 1, 0)),
        "1120": (f1120, 144.0, (1, 1, 2, 0)),
        "1210": (f1210, -72.0, (1, 2, 1, 0)),
        "2210": (f2210, 72.0, (2, 2, 1, 0)),
    }


_BTILDE_CROSS = _btilde_cross_table()

# Exact series outside the well-conditioned window (rational coefficients):
#   small y: Btilde(y) = sum_j c_j y^{2j+2}           (c_0 .. c_6)
#   large y: Btilde(y) = c_0 + sum_{j>=1} c_j y^{-2j} (c_0 .. c_7)
_BT_Y_LO, _BT_Y_HI = 0.05, 20.0

_BTILDE_SMALL = {
    "0001": (-512/5, 1536/35, -512/105, -512/1155, -512/5005, -512/15015, -512/36465),
    "0010": (928/5, -4512/35, 416/21, 2656/1155, 3232/5005, 544/2145, 4384/36465),
    "1100": (-96/5, -288/7, 352/35, 544/385, 2208/5005, 928/5005, 224/2431),
    "1110": (576.0, -1728/5, 1728/35, 192/35, 576/385, 576/1001, 192/715),
    "1200": (-1152/5, 3456/35, -384/35, -384/385, -1152/5005, -384/5005, -384/12155),
    "2200": (1728/5, -1728/7, 192/5, 1728/385, 576/455, 192/385, 576/2431),
}
_BTILDE_LARGE = {
    "0001": (-512/5, 1536/35, -512/105, -512/1155, -512/5005, -512/15015, -512/36465,
             -1536/230945),
    "0010": (352/5, 96/5, -160/21, -1376/1155, -1952/5005, -2528/15015, -3104/36465,
             -2208/46189),
    "1100": (-672/5, 3744/35, -608/35, -160/77, -2976/5005, -1184/5005, -1376/12155,
             -14112/230945),
    "1110": (1728/5, -1728/35, -192/35, -576/385, -576/1001, -192/715, -1728/12155,
             -1728/20995),
    "1200": (-1152/5, 3456/35, -384/35, -384/385, -1152/5005, -384/5005, -384/12155,
             -3456/230945),
    "2200": (576/5, 1728/35, -576/35, -192/77, -576/715, -1728/5005, -192/1105,
             -1728/17765),
}

_BTILDE_SMALL_CROSS = {
    "0011": _BTILDE_SMALL["0001"],
    "0020": _BTILDE_SMALL["0010"],
    "1101": (-256/5, 768/35, -256/105, -256/1155, -256/5005, -256/15015, -256/36465),
    "1110": (416/5, -2976/35, 224/15, 2144/1155, 544/1001, 3296/15015, 352/3315),
    "1120": (288.0, -864/5, 864/35, 96/35, 288/385, 288/1001, 96/715),
    "1210": (-576/5, 1728/35, -192/35, -192/385, -576/5005, -192/5005, -192/12155),
    "2210": (864/5, -864/7, 96/5, 864/385, 288/455, 96/385, 288/2431),
}
_BTILDE_LARGE_CROSS = {
    "0011": _BTILDE_LARGE["0001"],
    "0020": _BTILDE_LARGE["0010"],
    "1101": (-256/5, 768/35, -256/105, -256/1155, -256/5005, -256/15015, -256/36465,
             -768/230945),
    "1110": (-32.0, 2208/35, -1312/105, -1888/1155, -32/65, -608/3003, -3616/36465,
             -12576/230945),
    "1120": (864/5, -864/35, -96/35, -288/385, -288/1001, -96/715, -864/12155,
             -864/20995),
    "1210": (-576/5, 1728/35, -192/35, -192/385, -576/5005, -192/5005, -192/12155,
             -1728/230945),
    "2210": (288/5, 864/35, -288/35, -96/77, -288/715, -864/5005, -96/1105,
             -864/17765),
}


def _bt_poly_small(coeffs, y):
    y2 = y * y
    out = np.zeros_like(y)
    term = y2.copy()
    for c in coeffs:
        out += c * term
        term = term * y2
    return out


def _bt_poly_large(coeffs, y):
    u2 = 1.0 / (y * y)
    out = np.full_like(y, coeffs[0])
    term = u2.copy()
    for c in coeffs[1:]:
        out += c * term
        term = term * u2
    return out


def _eval_btilde(fn, y1, y, small, large):
    """Numerically stable label kernel: series at the grid ends, closed form in the
    middle, finite limit at y = 1."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    lo = y <= _BT_Y_LO
    hi = y >= _BT_Y_HI
    at1 = np.isclose(y, 1.0, rtol=0.0, atol=1e-12)
    mid = ~(lo | hi | at1)
    if lo.any():
        out[lo] = _bt_poly_small(small, y[lo])
    if hi.any():
        out[hi] = _bt_poly_large(large, y[hi])
    out[at1] = y1
    out[mid] = fn(y[mid])
    return out


def btilde_ell(y, ell: int, *, f: float, b1: float, b3u: float,
               cross: bool = False):
    """Assembled IR-removed 13-type kernel Btilde_l(y) at multipole ell.

    Auto folds in the linear-leg prefactor through the multipole weight
    w_{l,n} = b1 a_{l,n} + f a_{l,n+1}; the cross kernels absorb the prefactor,
    so there w_{l,n} = a_{l,n}."""
    y = np.asarray(y, dtype=float)
    total = np.zeros_like(y)
    table = _BTILDE_CROSS if cross else _BTILDE
    smalls = _BTILDE_SMALL_CROSS if cross else _BTILDE_SMALL
    larges = _BTILDE_LARGE_CROSS if cross else _BTILDE_LARGE
    for lab, (fn, y1, (n, m, a, b)) in table.items():
        if cross:
            w = float(a_ln(ell, n))
        else:
            w = float(b1 * a_ln(ell, n) + f * a_ln(ell, n + 1))
        if w == 0.0:
            continue
        coeff = w * (f ** m) * (b1 ** a) * (b3u ** b)
        if coeff == 0.0:
            continue
        total = total + coeff * _eval_btilde(fn, y1, y, smalls[lab], larges[lab])
    return total


# ----------------------------------------------------------------------
# Tree (linear Kaiser) multipole coefficients.
# ----------------------------------------------------------------------
def tree_multipole_coeff(ell: int, *, f: float, b1: float,
                         cross: bool = False) -> float:
    """Coefficient c_l of P_lin(k) in the Kaiser tree multipole.

    Auto: [(b1 + f mu^2)^2]_l = b1^2 a_{l,0} + 2 b1 f a_{l,1} + f^2 a_{l,2}.
    Cross: [b1 (b1 + f mu^2)]_l = b1^2 a_{l,0} + b1 f a_{l,1}."""
    if cross:
        poly = {0: b1 * b1, 1: b1 * f}
    else:
        poly = {0: b1 * b1, 1: 2.0 * b1 * f, 2: f * f}
    return sum(cn * float(a_ln(ell, n)) for n, cn in poly.items())


# ----------------------------------------------------------------------
# Cross IR-breaking constant D_rs.
# ----------------------------------------------------------------------
def drs_cross_multipole_coeff(ell: int, *, f: float, b1: float) -> float:
    """Coefficient of (k^2 sigmabar^2 Plin(k)) in [D_rs P_g^{rs,lin}]_ell,

        [D_rs P_g^{rs,lin}]_ell = (1/2) f^2 k^2 sigmabar^2 b1 Plin(k)
                                  (b1 a_{ell,1} + f a_{ell,2}),

    the r-independent piece the IR removal drops from the cross 13-type kernels
    (the pure-constant B^rs_1220 = B^rs_2310 = -84) and, with the same coefficient,
    from the cross DM term. It is SUBTRACTED from both, so it cancels in the source
    P_J^rs = P_g^rs - P_DM^rs and the net D_rs survives only in the resummation
    exponent. Nonzero only for ell = 0, 2, 4."""
    return 0.5 * f * f * b1 * (b1 * float(a_ln(ell, 1)) + f * float(a_ln(ell, 2)))
