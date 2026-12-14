"""The component source (Sec V of the paper) against independent routes.

Every table and master of ``ulpt.components`` is pinned here without going
through the component code itself: the beta kernels against their series limits
and endpoint continuity, the K_i and the 22-type masters I_i against direct
quadrature on a compactly supported spectrum, the two-leg tables against
their published auto collapse, the factorized C table against the closed
direct formula of eq:src:c_quad, and the assembled diagonal P_Jg
(auto and cross legs) against the SPT-matched subtraction P^SPT - P_DM,
which shares only the linear power with the component route.
"""
import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import lpmv

from ulptkit.core.fftlog import FFTLogEngine
from ulptkit.core.grids import k_dense
from ulptkit.ulpt.assembly import source_multipoles
from ulptkit.ulpt.components import (A22_table, B13_table, C_table, I_masters,
                                   K_masters, SourceComponents, beta1, beta2,
                                   beta3, kaiser_components)
from ulptkit.core.grids import trapezoid
from ulptkit.ulpt.source import SourceReal


# ---------------------------------------------------------------------- betas
def _kappa_closed(y):
    """The three closed forms of eq:src:kappa1, kappa2, kappa."""
    lg = np.log(np.abs((1.0 + y) / (1.0 - y)))
    b1c = ((y**2 + 1) * (3 * y**4 - 14 * y**2 + 3) / (378 * y**4)
           - (y - 1)**4 * (y + 1)**4 / (252 * y**5) * lg)
    b2c = ((15 * y**8 - 10 * y**6 - 92 * y**4 - 150 * y**2 + 45)
           / (3360 * y**4)
           - (y - 1)**4 * (y + 1)**4 * (y**2 + 3) / (448 * y**5) * lg)
    b3c = (-(y**2 - 3) * (3 * y**2 + 1) / (28 * y**2)
           + 3 * (y - 1)**3 * (y + 1)**3 / (56 * y**3) * lg)
    return b1c, b2c, b3c


def test_betas_match_the_paper_closed_forms():
    """beta_1,2,3 (stabilized branches included) against eq:src:kappa,
    inside and outside the series switch points."""
    for y in (0.05, 0.29, 0.31, 0.5, 0.999, 1.001, 1.7, 3.1, 3.4, 12.0):
        c1, c2, c3 = _kappa_closed(y)
        ya = np.array([y])
        assert beta1(ya)[0] == pytest.approx(c1, rel=1e-8, abs=1e-14)
        assert beta2(ya)[0] == pytest.approx(c2, rel=1e-8, abs=1e-14)
        assert beta3(ya)[0] == pytest.approx(c3, rel=1e-8, abs=1e-14)


# ------------------------------------------------------------------- masters
def _toy_P(q):
    return q * q * np.exp(-q * q)


def test_K_masters_against_direct_quadrature():
    kg = k_dense()
    P = _toy_P(kg)
    K1, K2, K3 = K_masters(kg, P)
    for p, K, beta in ((0.8, K1, beta1), (0.5, K2, beta2), (1.3, K3, beta3)):
        direct = quad(lambda y: y * y * _toy_P(p * y) * beta(np.array([y]))[0],
                      0.0, 30.0, limit=400)[0] * p**3 / (4.0 * np.pi**2)
        mine = np.interp(p, kg, {beta1: K1, beta2: K2, beta3: K3}[beta])
        assert mine == pytest.approx(direct, rel=2e-5)


def _alpha_kernels(Y, X):
    """The rotated kernel basis of eq:src:alpha22, D = 1 + y^2 - 2xy."""
    D = 1.0 + Y**2 - 2.0 * X * Y
    a1 = (1.0 - X**2) ** 2 / D**2
    a2 = X * (1.0 - X**2) / (Y * D)
    a3 = -(1.0 - X**2) * (2.0 * X + 2.0 * Y - 6.0 * X**2 * Y
                          - 3.0 * X * Y**2 + 5.0 * X**3 * Y**2) / (Y * D**2)
    return a1, a2, a3


def test_I_masters_against_direct_quadrature():
    """The three 22-type masters I_i(p) (eq:src:I_eval, single safe FFTLog
    bilinears) against the defining 2D quadrature of eq:src:master22 with the
    rotated alpha basis of eq:src:alpha22."""
    kg = k_dense()
    P = _toy_P(kg)
    eng = FFTLogEngine(kg)
    eng.set_power(P)
    x00, x02, x04 = eng.xi(0, 0), eng.xi(0, 2), eng.xi(0, 4)
    x1, x3 = eng.xi(-1, 1), eng.xi(-1, 3)
    I1, I2, I3 = I_masters(eng, x00, x02, x04, x1, x3)

    xs, wx = leggauss(200)
    pv = 0.9
    ly = np.linspace(np.log(1e-3), np.log(30.0 / pv), 1200)
    y = np.exp(ly)
    Y, X = np.meshgrid(y, xs, indexing="ij")
    D = 1.0 + Y**2 - 2.0 * X * Y
    PD = _toy_P(pv * np.sqrt(D))
    for a, mine in zip(_alpha_kernels(Y, X), (I1, I2, I3)):
        gy = y**3 * _toy_P(pv * y) * ((a * PD) * wx).sum(axis=1)
        direct = pv**3 / (4.0 * np.pi**2) * trapezoid(gy, ly)
        assert np.interp(pv, kg, mine) == pytest.approx(direct, rel=3e-4)


# Published auto tables, transcribed from App B of the paper
# (strings evaluated at the test's bias point; Tables VIII / IX / X of App B of the paper).
B13_AUTO = {
    (0, 0): ("2*(15*b1**2 + 15*b1*b3u + 20*b1*f + 5*b3u*f + 9*f**2)/5", "-8*f**2/5", "0"),
    (2, 0): ("4*f*(28*b1 + 7*b3u + 18*f)/7", "-4*f*(21*b1 + 11*f)/7", "0"),
    (4, 0): ("144*f**2/35", "-144*f**2/35", "0"),
    (1, 0): ("27*f*(28*b1*f + 21*b1 + 18*f**2 + 9*f)/35", "72*f**2/35", "2*(2*f + 1)*(35*b1**2 + 42*b1*f + 15*f**2)/35"),
    (1, 1): ("-81*f*(7*b1 + 3*f)/70", "48*f**2/35", "2*(35*b1**2 + 14*b1*f + 3*f**2)/35"),
    (3, 0): ("3*f*(9*b1*f - 27*b1 + 19*f**2 - 3*f)/5", "4*f*(45*b1 + 23*f)/15", "8*f*(9*b1 + 5*f)*(2*f + 1)/45"),
    (3, 1): ("-9*f*(3*b1 + 2*f)/5", "4*f*(15*b1 + 7*f)/15", "8*f*(3*b1 + f)/45"),
    (5, 0): ("12*f**2*(f - 3)/7", "80*f**2/21", "16*f**2*(2*f + 1)/63"),
    (5, 1): ("-36*f**2/35", "16*f**2/21", "16*f**2/315"),
}
C_ROWS_AUTO = {
    (0, 0, 0): ("-(25*b1**2*f**2 + 50*b1**2*f + 75*b1**2 + 30*b1*f**3 + 60*b1*f**2 + 50*b1*f + 9*f**4 + 18*f**3 + 11*f**2)/225", "0", "-4*f**2*(3*f**2 + 6*f + 7)/1575"),
    (0, 0, 2): ("-2*f*(5*b1 + 3*f + 2)*(5*b1*f + 10*b1 + 3*f**2 + 4*f)/225", "0", "-8*f**2*(3*f**2 + 6*f + 1)/1575"),
    (2, 0, 0): ("2*f*(5*b1 + 3*f + 2)*(5*b1*f + 10*b1 + 3*f**2 + 4*f)/225", "-4*f*(15*b1*f**2 + 30*b1*f + 35*b1 + 9*f**3 + 18*f**2 + 13*f)/525", "16*f**2*(f**2 + 2*f + 2)/1575"),
    (2, 0, 2): ("2*(50*b1**2*f**2 + 100*b1**2*f + 75*b1**2 + 60*b1*f**3 + 120*b1*f**2 + 70*b1*f + 18*f**4 + 36*f**3 + 19*f**2)/225", "-8*f*(15*b1*f**2 + 30*b1*f + 5*b1 + 9*f**3 + 18*f**2 + 7*f)/525", "16*f**2*(2*f**2 + 4*f + 1)/1575"),
    (2, 1, 2): ("2*(5*b1 + f)*(5*b1 + 3*f)*(f + 1)/225", "-4*f*(5*b1 + 9*f)*(f + 1)/1575", "16*f**2*(f + 1)/4725"),
    (2, 2, 2): ("(5*b1 + f)**2/450", "2*f*(5*b1 + f)/1575", "8*f**2/4725"),
    (4, 0, 0): ("0", "16*f**2*(5*b1*f + 10*b1 + 3*f**2 + 6*f + 2)/525", "-8*f**2*(9*f**2 + 18*f + 11)/5775"),
    (4, 0, 2): ("0", "16*f*(10*b1*f**2 + 20*b1*f + 15*b1 + 6*f**3 + 12*f**2 + 7*f)/525", "-16*f**2*(3*f + 2)*(3*f + 4)/5775"),
    (4, 1, 2): ("0", "8*f*(5*b1 + 2*f)*(f + 1)/525", "-8*f**2*(f + 1)/1925"),
    (4, 2, 2): ("0", "2*f*(5*b1 + f)/1575", "-8*f**2/17325"),
    (6, 0, 0): ("0", "0", "16*f**3*(f + 2)/693"),
    (6, 0, 2): ("0", "0", "16*f**2*(2*f**2 + 4*f + 3)/693"),
    (6, 1, 2): ("0", "0", "16*f**2*(f + 1)/2079"),
    (6, 2, 2): ("0", "0", "4*f**2/10395"),
}


# ------------------------------------------------------ published auto tables
def test_A22_table_collapses_onto_the_published_auto_table():
    """A22_table at fa = fb = f against Table IX of the paper, every component."""
    b1, b2u, f = 1.4, -0.3, 0.7
    bb2 = b1 + b2u
    A = A22_table(b1, b2u, f, f)
    auto = {
        (0, 0): (2 * (60*bb2**2 + 80*bb2*f + 41*f**2) / 735, 0.0, 0.0),
        (2, 0): (-2 * f * (70*bb2 + 67*f) / 1029, 0.0, 0.0),
        (4, 0): (99 * f**2 / 3430, 0.0, 0.0),
        (1, 0): (16 * f * (5*bb2 + 3*f) * (f + 1) / 175,
                 -4 * (f + 1) * (50*b1*bb2 + 25*b1*f + 30*bb2*f
                                 + 18*f**2) / 175,
                 -72 * f**2 * (f + 1) / 1225),
        (1, 1): (-8 * f * (5*bb2 + 6*f) / 175,
                 -2 * (100*b1*bb2 + 75*b1*f + 20*bb2*f + 19*f**2) / 175,
                 -48 * f**2 / 1225),
        (3, 0): (-292 * f**2 * (f + 1) / 1575,
                 2 * f * (75*b1 + 73*f) * (f + 1) / 525,
                 4 * f * (90*bb2 + 71*f) * (f + 1) / 1575),
        (3, 1): (37 * f**2 / 1575,
                 2 * f * (25*b1 + 12*f) / 525,
                 f * (120*bb2 + 91*f) / 1575),
        (5, 0): (8 * f**2 * (f + 1) / 315,
                 -4 * f**2 * (f + 1) / 105,
                 -142 * f**2 * (f + 1) / 2205),
        (5, 1): (8 * f**2 / 1575, -4 * f**2 / 525, -142 * f**2 / 11025),
    }
    assert set(A) == set(auto)
    for ch in auto:
        assert A[ch] == pytest.approx(auto[ch], rel=1e-13, abs=1e-15), ch


def test_C_table_reconstructs_the_direct_factorized_block():
    """The structure-resolved C table against the closed per-leg formula
    (eq:src:c_quad / eq:src:Us_uv; two-leg pairing of Sec VII: each
    factor carries its source leg's Kaiser weight and the OPPOSITE leg's
    k-tilde of eq:src:ktilde), on random geometry and random radial stand-ins."""
    rng = np.random.default_rng(7)
    for _ in range(40):
        b1 = rng.uniform(0.5, 2.0)
        fa, fb = rng.uniform(0.0, 1.2, size=2)
        x1v, x3v = rng.normal(size=2)
        k = rng.uniform(0.05, 0.6)
        mu, eta = rng.uniform(-1.0, 1.0, size=2)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        nu = (mu * eta
              + np.sqrt(1.0 - mu**2) * np.sqrt(1.0 - eta**2) * np.cos(phi))

        def Ur(fX):
            return (-b1 * x1v
                    + fX * (eta**2 * x3v - (x1v + x3v) / 5.0))

        def Un(fX):
            return -(2.0 * fX * eta / 5.0) * (x1v + x3v)

        def contraction(fX, fY):
            # ktilde_1^Y . U^{s,X} / k = nu Ur^X + mu [fY eta Ur^X + (1+fY) Un^X]
            return (nu * Ur(fX)
                    + mu * (fY * eta * Ur(fX) + (1.0 + fY) * Un(fX)))

        direct = -(k**2) * contraction(fa, fb) * contraction(fb, fa)

        bil = {0: x1v * x1v, 1: x1v * x3v, 2: x3v * x3v}
        recon = 0.0
        for (l, m), d in C_table(b1, fa, fb).items():
            coef_mu = 0.0
            for S, cs in d.items():
                coef_mu += (sum(c * bil[i] for i, c in enumerate(cs))
                            * lpmv(m, S, mu))
            recon += ((1j ** l).real * k**2 * coef_mu
                      * lpmv(m, l, eta) * np.cos(m * phi))
        assert recon == pytest.approx(direct, rel=1e-10, abs=1e-13)


# ------------------------------------------------- diagonal vs matched source
@pytest.mark.parametrize("cross", [False, True])
def test_PJg_matches_the_SPT_matched_source(rsd_plin, rsd_ref, cross):
    """The assembled diagonal P_Jg (component route, master 22-type) against the
    SPT-matched subtraction P^SPT - P_DM: the two share only the linear
    power."""
    f = rsd_ref["f"]
    kg = k_dense()
    P = rsd_plin(kg)
    eng = FFTLogEngine(kg)
    eng.set_power(P)
    srcref = SourceReal(eng, P)
    b1u, b2u, b3u = 0.4, 0.3, -0.2
    b1 = 1.0 + b1u
    old = source_multipoles(eng, srcref, f=f, b1=b1, b2u=b2u, b3u=b3u,
                            cross=cross)
    legs = (0.0, f) if cross else (f, f)
    ch = SourceComponents(eng, P, legs)
    new = ch.PJg_multipoles(b1, b2u, b3u, ells=tuple(sorted(old)))
    sel = (kg > 0.02) & (kg < 0.5)
    tol = {0: 5e-6, 2: 1e-5, 4: 1e-4, 6: 2e-4, 8: 5e-4}
    for l2 in sorted(old):
        o, n = old[l2][sel], new[l2][sel]
        scale = np.max(np.abs(o))
        if scale == 0.0:
            assert np.max(np.abs(n)) < 1e-8 * np.max(np.abs(old[0][sel]))
            continue
        assert np.max(np.abs(n - o)) / scale < tol[l2], l2


def test_two_leg_degeneracy_and_kaiser():
    """kaiser_components and the tables collapse correctly: (f, f) equals the
    auto convention, and the tree components reproduce (b1 + f mu^2)^2."""
    b1, f = 1.4, 0.7
    K = kaiser_components(b1, f, f)
    assert K[(0, 0)] == pytest.approx(b1**2 + 2*b1*f/3 + f**2/5)
    assert K[(2, 0)] == pytest.approx(4*b1*f/3 + 4*f**2/7)
    assert K[(4, 0)] == pytest.approx(8*f**2/35)
    Kx = kaiser_components(b1, 0.0, f)
    assert Kx[(0, 0)] == pytest.approx(b1**2 + b1*f/3)
    assert Kx[(4, 0)] == 0.0
    # B13 collapse onto the published auto values at one point
    B = B13_table(b1, 0.3, f, f)
    assert B[(0, 0)][0] == pytest.approx(
        2 * (15*0.3*b1 + 5*0.3*f + 15*b1**2 + 20*b1*f + 9*f**2) / 5)
    # C table collapse: the (2,2) S=2 x1^2 coefficient is (5 b1 + f)^2 / 450
    C = C_table(b1, f, f)
    assert C[(2, 2)][2][0] == pytest.approx((5*b1 + f)**2 / 450.0)


# ------------------------------------------------------ Tables VIII and X
def test_B13_table_collapses_onto_the_published_auto_table():
    """B13_table at fa = fb = f against Table VIII of the paper, every
    component and every coefficient c^{(13)}_{lm,i} (eq:src:B13_table)."""
    for (b1, b3u, f) in ((1.4, -0.3, 0.7), (2.1, 0.8, 0.35), (0.9, 0.0, 1.0)):
        B = B13_table(b1, b3u, f, f)
        assert set(B) == set(B13_AUTO)
        for ch, ref in B13_AUTO.items():
            ref = tuple(float(eval(str(c), {}, {"b1": b1, "b3u": b3u, "f": f}))
                        for c in ref)
            assert B[ch] == pytest.approx(ref, rel=1e-13, abs=1e-15), ch


def test_C_table_matches_the_published_fourteen_rows():
    """C_table at fa = fb = f against Table X of the paper (resolved into the
    fourteen (l, m, S) rows), every coefficient c^F_{lmS,ab} (eq:src:C_table)."""
    for (b1, f) in ((1.4, 0.7), (2.1, 0.35), (0.9, 1.0)):
        C = C_table(b1, f, f)
        seen = set()
        for (l, m, S), ref in C_ROWS_AUTO.items():
            ref = tuple(float(eval(str(c), {}, {"b1": b1, "f": f})) for c in ref)
            assert C[(l, m)][S] == pytest.approx(ref, rel=1e-13, abs=1e-15), (l, m, S)
            seen.add((l, m, S))
        assert seen == {(l, m, S) for (l, m), d in C.items() for S in d}


