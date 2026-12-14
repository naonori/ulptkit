"""Angular integrals I^[n]_l, their identity, and the Legendre product coefficients."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from ulptkit.ulpt.angular_integrals import I_nl, legendre_coeffs

XVALS = np.array([0.05, 0.3, 1.0, 3.0, 10.0, 30.0])
_MU, _W = leggauss(200)


def _I_direct(n, l, x):
    """I^[n]_l(x) = int dmu/2 e^{-i x mu} [L_2]^n L_l by Gauss-Legendre (complex)."""
    f = np.exp(-1j * x * _MU) * eval_legendre(2, _MU) ** n * eval_legendre(l, _MU)
    return 0.5 * np.sum(_W * f)


@pytest.mark.parametrize("n", [0, 1, 2])
@pytest.mark.parametrize("l", [0, 1, 2])
def test_I_nl_vs_direct(n, l):
    for x in XVALS:
        direct = _I_direct(n, l, x)
        got = float(I_nl(n, l, np.array([x]))[0])
        if l == 1:
            # I^[n]_1 = i * It^[n]_1: pure imaginary, It real.
            assert abs(direct.real) < 1e-14
            assert direct.imag == pytest.approx(got, abs=1e-13)
        else:
            assert abs(direct.imag) < 1e-14
            assert direct.real == pytest.approx(got, abs=1e-13)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_identity_In2_equals_Inp1_0(n):
    """I^[n]_2 = I^[n+1]_0 (L_2 L_2^n = L_2^{n+1}), exactly term by term."""
    x = np.geomspace(0.05, 30.0, 40)
    lhs = I_nl(n, 2, x)
    if n < 2:
        rhs = I_nl(n + 1, 0, x)
        np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-15)
    # against the direct quadrature of [L_2]^{n+1} L_0
    for xv in (0.3, 3.0):
        direct = _I_direct(n + 1, 0, xv)
        assert direct.real == pytest.approx(float(I_nl(n, 2, np.array([xv]))[0]),
                                            abs=1e-13)


def _legendre_coeffs(fvals, lmax):
    """Legendre coefficients c_l of f(mu) sampled on the Gauss nodes."""
    return [np.sum(_W * fvals * eval_legendre(l, _MU)) * (2 * l + 1) / 2.0
            for l in range(lmax + 1)]


def test_one_minus_x2_squared_decomposition():
    """(1 - x^2)^2 = (8/15) L_0 - (16/21) L_2 + (8/35) L_4 (the P22_J reduction)."""
    f = (1.0 - _MU ** 2) ** 2
    c = _legendre_coeffs(f, 5)
    expect = [8 / 15, 0, -16 / 21, 0, 8 / 35, 0]
    np.testing.assert_allclose(c, expect, rtol=0, atol=1e-14)


@pytest.mark.parametrize("expr,expect", [
    ("L2*L1", {1: 2 / 5, 3: 3 / 5}),
    ("L2^2", {0: 1 / 5, 2: 2 / 7, 4: 18 / 35}),
    ("L2^2*L1", {1: 11 / 35, 3: 2 / 5, 5: 2 / 7}),
    ("L2^3", {0: 2 / 35, 2: 3 / 7, 4: 108 / 385, 6: 18 / 77}),
])
def test_legendre_products(expr, expect):
    L1, L2 = _MU, eval_legendre(2, _MU)
    f = {"L2*L1": L2 * L1, "L2^2": L2 ** 2, "L2^2*L1": L2 ** 2 * L1,
         "L2^3": L2 ** 3}[expr]
    c = _legendre_coeffs(f, 7)
    for l, v in enumerate(c):
        assert v == pytest.approx(expect.get(l, 0.0), abs=2e-13)


def test_x_L2_recurrence():
    """x L_2 = (3 L_3 + 2 L_1) / 5 (used in the Bfrak reduction)."""
    f = _MU * eval_legendre(2, _MU)
    c = _legendre_coeffs(f, 4)
    assert c[1] == pytest.approx(2 / 5, abs=2e-13)
    assert c[3] == pytest.approx(3 / 5, abs=2e-13)
    assert abs(c[0]) < 1e-14 and abs(c[2]) < 1e-14 and abs(c[4]) < 1e-14


# ----------------------------------------------------------------------
# The kernel-table generator (external CC audit, stage 1: no hand transcription,
# the l = 0 tower one order beyond n_max, and the invariants that catch a wrong
# coefficient without recomputing the integral).
# ----------------------------------------------------------------------
_PUBLISHED = {           # the table published in the paper (n <= 2 plus I^[3]_0)
    (0, 0): {0: Fraction(1)},
    (1, 0): {2: Fraction(1)},
    (2, 0): {0: Fraction(1, 5), 2: Fraction(2, 7), 4: Fraction(18, 35)},
    (3, 0): {0: Fraction(2, 35), 2: Fraction(3, 7), 4: Fraction(108, 385),
             6: Fraction(18, 77)},
    (0, 1): {1: Fraction(1)},
    (1, 1): {1: Fraction(2, 5), 3: Fraction(3, 5)},
    (2, 1): {1: Fraction(11, 35), 3: Fraction(2, 5), 5: Fraction(2, 7)},
}


@pytest.mark.parametrize("key", sorted(_PUBLISHED))
def test_generator_reproduces_published_table(key):
    """The generated coefficients are exactly the ones printed in the paper."""
    assert dict(legendre_coeffs(*key)) == _PUBLISHED[key]


@pytest.mark.parametrize("n", range(7))
@pytest.mark.parametrize("l", [0, 1, 2])
def test_coefficient_invariants(n, l):
    """sum_L c_L = 1 (value at mu = 1) and sum_L c_L (-1)^L = (-1)^l (at mu = -1),
    plus the degree bound L <= 2n + l and the parity L = l (mod 2)."""
    c = dict(legendre_coeffs(n, l))
    assert sum(c.values()) == Fraction(1)
    assert sum(v * (-1) ** L for L, v in c.items()) == Fraction((-1) ** l)
    assert max(c) <= 2 * n + l
    assert all(L % 2 == l % 2 for L in c)


@pytest.mark.parametrize("n", range(5))
@pytest.mark.parametrize("l", [0, 2])
def test_zero_argument_value(n, l):
    """I^[n]_l(0) = c_0^{(n l)}: catches a wrong L = 0 entry on its own."""
    c0 = dict(legendre_coeffs(n, l)).get(0, Fraction(0))
    assert float(I_nl(n, l, np.array([0.0]))[0]) == pytest.approx(float(c0), abs=1e-15)


@pytest.mark.parametrize("n", range(6))
def test_l0_tower_reaches_one_order_beyond(n):
    """The quadrupole at order n is the l = 0 kernel at n + 1 (bit for bit), the
    off-by-one that a truncated hard-coded table would hide."""
    x = np.geomspace(0.05, 30.0, 40)
    np.testing.assert_array_equal(I_nl(n, 2, x), I_nl(n + 1, 0, x))


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("l", [0, 1, 2])
def test_I_nl_vs_direct_high_order(n, l):
    """The generator is exact beyond the published table as well."""
    for x in XVALS:
        direct = _I_direct(n, l, x)
        got = float(I_nl(n, l, np.array([x]))[0])
        if l == 1:
            assert direct.imag == pytest.approx(got, abs=1e-12)
        else:
            assert direct.real == pytest.approx(got, abs=1e-12)
