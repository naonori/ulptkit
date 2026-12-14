"""The exact-rational angular generator against direct quadrature.

Pins the three angular ingredients of the component convolution assembly (Sec VI of the paper):
the real Gaunt product rule, the Legendre projections, and the two-leg S_2m^{XY}
factors, each against a numerical evaluation that bypasses the generator.
"""
from fractions import Fraction

import math

import numpy as np
import pytest
from scipy.special import lpmv

from ulptkit.ulpt.gaunt import (_real_gaunt_integral, assoc_legendre, legendre,
                                legendre_project, real_gaunt, wigner_3j_parts)
from ulptkit.ulpt.conv_components import _S2m_factors, eval_fpoly, dressed_qtables


def _B(l, m, eta, phi):
    return lpmv(m, l, eta) * np.cos(m * phi)


def test_product_rule_against_direct_evaluation():
    """[i^l1 B][i^l2 B] = sum i^lam G B, checked pointwise on a grid."""
    eta = np.linspace(-0.99, 0.99, 41)
    phi = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    E, PH = np.meshgrid(eta, phi, indexing="ij")
    worst = 0.0
    for l1 in range(0, 7):
        for m1 in range(0, min(l1, 2) + 1):
            for m2 in range(0, 3):
                lhs = _B(l1, m1, E, PH) * _B(2, m2, E, PH)
                rhs = np.zeros_like(lhs)
                for (lam, mt), g in real_gaunt(2, m2, l1, m1).items():
                    sign = (-1.0) ** ((l1 + 2 - lam) // 2)
                    rhs += float(g) * sign * _B(lam, mt, E, PH)
                worst = max(worst, np.max(np.abs(lhs - rhs)))
    assert worst < 1e-12, worst


def test_assoc_legendre_matches_scipy():
    mu = np.linspace(-1.0, 1.0, 101)
    for l in range(0, 9):
        for m in range(0, min(l, 3) + 1):
            w, c = assoc_legendre(l, m)
            poly = sum(float(ci) * mu ** i for i, ci in enumerate(c))
            mine = (1.0 - mu ** 2) ** (w / 2.0) * poly
            ref = lpmv(m, l, mu)
            # P_l^m reaches a few hundred at l = 8, so the bound is relative to its size:
            # an absolute 1e-12 is below the rounding error of the reference there.
            assert np.max(np.abs(mine - ref)) < 1e-12 * max(1.0, np.max(np.abs(ref)))


def test_legendre_projection_reconstructs():
    mu = np.linspace(-1.0, 1.0, 201)
    c = tuple(Fraction(x) for x in (1, -2, 3, 0, 5))
    f = 1 - 2 * mu + 3 * mu ** 2 + 5 * mu ** 4
    rec = sum(float(v) * np.polynomial.legendre.Legendre.basis(l)(mu)
              for l, v in legendre_project(0, c, 8).items())
    assert np.max(np.abs(f - rec)) < 1e-12


def test_two_leg_S2m_factors_collapse_and_direct():
    """S_2m^{XY} evaluated at (f_+, f_x): auto collapse to S_2m of
    eq:cc:sm and the real--redshift values of eq:src:S_cross at legs (0, f)."""
    mu = np.linspace(-0.95, 0.95, 41)
    for fa, fb in ((0.7, 0.7), (0.0, 0.9), (0.3, 0.8)):
        fp, fx = fa + fb, fa * fb
        s = _S2m_factors()
        vals = {}
        for m, (w, c) in s.items():
            acc = np.zeros_like(mu)
            for (i, j, k), v in c.items():
                acc += float(v) * mu ** i * fp ** j * fx ** k
            vals[m] = (1.0 - mu ** 2) ** (w / 2.0) * acc
        # eq:cc:sm (S_2m are the associated-Legendre coefficients of
        # 3(k~_X.r^)(k~_Y.r^) - k~_X.k~_Y, no explicit minus sign)
        ref0 = -1.0 + (3.0 + 2.0 * fp + 2.0 * fx) * mu ** 2
        ref1 = (2.0 + fp) / 3.0 * lpmv(1, 2, mu)
        ref2 = 1.0 / 6.0 * lpmv(2, 2, mu)
        assert np.max(np.abs(vals[0] - ref0)) < 1e-12
        assert np.max(np.abs(vals[1] - ref1)) < 1e-12
        assert np.max(np.abs(vals[2] - ref2)) < 1e-12


def test_dressed_qtables_against_direct_quadrature():
    """q^{(n)}_{lam l'} for a small structure vs the direct (mu, eta, phi)
    quadrature of eq:cc:Qtab with unit radial rows and without the
    1/n! (eq:app:Q_moments; the 1/n! sits in eq:app:Q_assembly)."""
    rng = np.random.default_rng(3)
    struct = ((2, 0, 0, 0), (3, 1, 1, 1), (4, 2, 2, 2))  # (l, m, S, kpow)
    nmax = 2
    lp_check = 12       # range of the direct quadrature check
    fa, fb = 0.35, 0.8
    fp, fx = fa + fb, fa * fb
    tables = dressed_qtables(nmax, struct)

    # direct: T^{(n)} = [dSigma-angular]^n * xi(eta, phi; mu) on a quadrature grid
    nmu, neta, nphi = 24, 24, 48
    xm, wm = np.polynomial.legendre.leggauss(nmu)
    xe, we = np.polynomial.legendre.leggauss(neta)
    ph = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    MU = xm[:, None, None]
    ETA = xe[None, :, None]
    PH = ph[None, None, :]

    def s_direct(m, mu):
        # eq:cc:sm (see the test above)
        if m == 0:
            return -1.0 + (3.0 + 2.0 * fp + 2.0 * fx) * mu ** 2
        if m == 1:
            return (2.0 + fp) / 3.0 * lpmv(1, 2, mu)
        return 1.0 / 6.0 * lpmv(2, 2, mu)

    # i-phases: source term i^l, each dSigma factor i^2, plane-wave (-i)^lam.
    # In the direct sum below all phases are folded exactly as in the paper:
    # xi = sum i^l xi_lm B_lm; dSigma = sum i^2 S_m B_2m; project the product
    # on i^lam B_{lam mt} and then on L_l'(mu).
    # phases carried explicitly: dSigma = sum i^2 S_m B_2m = -sum S_m B_2m,
    # the source term carries i^l, and the coefficient of i^lam B_{lam mt}
    # is extracted below by dividing the projection by i^lam.
    dS = -sum(s_direct(m, MU) * _B(2, m, ETA, PH) for m in (0, 1, 2))
    for n in range(0, nmax + 1):
        for rowid, (l, m, S, kpow) in enumerate(struct):
            src = (1j ** l) * lpmv(m, S, MU) * _B(l, m, ETA, PH)
            integ = src * dS ** n
            for lam in range(0, l + 2 * n + 1):
                for lp in range(0, lp_check + 1):
                    # direct projection: (2lam+1)... use orthogonality over
                    # (eta, phi) for each mt then recombine with P_lam^mt(mu)
                    tot = np.zeros(nmu, dtype=complex)
                    for mt in range(0, min(lam, 2 + 2 * n) + 1):
                        norm = (2.0 / (2 * lam + 1)
                                * math.factorial(lam + mt)
                                / math.factorial(lam - mt))
                        if mt > 0:
                            norm *= 0.5
                        proj = (integ * lpmv(mt, lam, ETA)
                                * np.cos(mt * PH)).sum(axis=2) / nphi
                        proj = (proj * we[None, :]).sum(axis=1) / norm
                        tot += proj * lpmv(mt, lam, xm)
                    tot = tot / (1j ** lam)
                    assert np.max(np.abs(tot.imag)) < 1e-12
                    qdir = (2 * lp + 1) / 2.0 * np.sum(
                        wm * tot.real
                        * np.polynomial.legendre.Legendre.basis(lp)(xm))
                    q = 0.0
                    tab = tables[n].get((lam, lp), {})
                    if (rowid, kpow + 2 * n) in tab:
                        q = eval_fpoly(tab[(rowid, kpow + 2 * n)], fp, fx)
                    # the generator sums rows; here each row is tested alone,
                    # which works because rowid separates them.
                    sign_ok = abs(q - qdir) < 1e-10 * max(1.0, abs(qdir))
                    assert sign_ok, (n, rowid, lam, lp, q, qdir)


# ----------------------------------------------------------------------
# eq:cc:Gaunt: G as two Wigner 3j symbols (Racah formula, exact integers).
# ----------------------------------------------------------------------
def _wigner_3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol for integer arguments by the Racah formula."""
    if m1 + m2 + m3 != 0 or not abs(j1 - j2) <= j3 <= j1 + j2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    f = math.factorial
    pref2 = Fraction(f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1))
    pref2 *= f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    s = Fraction(0)
    for k in range(max(0, j2 - j3 - m1, j1 - j3 + m2), min(j1 + j2 - j3, j1 - m1, j2 + m2) + 1):
        s += Fraction((-1) ** k, f(k) * f(j1 + j2 - j3 - k) * f(j1 - m1 - k) * f(j2 + m2 - k)
                      * f(j3 - j2 + m1 + k) * f(j3 - j1 - m2 + k))
    return (-1) ** (j1 - j2 - m3) * math.sqrt(pref2) * float(s)


def _G_3j(l1, m1, l2, m2, lam, mt):
    """eq:cc:Gaunt evaluated literally."""
    if (l1 + l2 + lam) % 2 or mt > lam:
        return 0.0
    f = math.factorial
    pref = ((-1) ** ((l1 + l2 - lam) // 2) * (2 * lam + 1) / 2.0
            * math.sqrt(Fraction(f(l1 + m1) * f(l2 + m2) * f(lam - mt),
                                 f(l1 - m1) * f(l2 - m2) * f(lam + mt)))
            * _wigner_3j(l1, l2, lam, 0, 0, 0))
    total = 0.0
    for sig, msig in ((1, m1 + m2), (-1, max(m1, m2))):
        if mt == abs(m1 + sig * m2):
            total += (-1) ** msig * _wigner_3j(l1, l2, lam, m1, sig * m2, -(m1 + sig * m2))
    return pref * total


def test_real_gaunt_equals_wigner_3j_closed_form():
    """The exact-rational Gaunt integral of ``real_gaunt`` equals eq:cc:Gaunt
    (two Wigner 3j symbols) over the support the assembly uses: the exponent
    quadrupole (2, m1) against every source component (l2 <= 8, m2 <= 4)."""
    worst = 0.0
    count = 0
    for m1 in (0, 1, 2):
        for l2 in range(0, 9):
            for m2 in range(0, min(l2, 4) + 1):
                G = real_gaunt(2, m1, l2, m2)
                for lam in range(abs(2 - l2), l2 + 3):
                    for mt in {m1 + m2, abs(m1 - m2)}:
                        if mt > lam:
                            continue
                        worst = max(worst, abs(float(G.get((lam, mt), 0)) - _G_3j(2, m1, l2, m2, lam, mt)))
                        count += 1
    assert count > 600
    assert worst < 1e-12


def test_real_gaunt_3j_equals_exact_polynomial_integral():
    """The production 3j route (eq:cc:Gaunt) and the exact polynomial integral of
    the three associated Legendre functions give identical Fractions over the assembly
    support, and beyond it for generic (l1, m1)."""
    count = 0
    for l1, m1 in [(2, 0), (2, 1), (2, 2), (3, 1), (4, 3), (5, 0), (6, 2)]:
        for l2 in range(0, 9):
            for m2 in range(0, min(l2, 4) + 1):
                assert real_gaunt(l1, m1, l2, m2) == _real_gaunt_integral(l1, m1, l2, m2)
                count += len(real_gaunt(l1, m1, l2, m2))
    assert count > 1000


def test_wigner_3j_parts_against_racah_float():
    """(sign, S, P) reconstructs the float Racah value of the local reference."""
    for args in [(2, 3, 3, 1, 2, -3), (2, 4, 4, 0, 2, -2), (2, 6, 6, 2, -4, 2), (4, 3, 5, 2, 1, -3),
                 (2, 2, 4, 0, 0, 0), (2, 5, 5, 1, -1, 0)]:
        sgn, S, P = wigner_3j_parts(*args)
        assert sgn * float(S) * math.sqrt(P) == pytest.approx(_wigner_3j(*args), abs=1e-15)
