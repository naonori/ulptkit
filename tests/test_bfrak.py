r"""Bfrak closed form against a direct double-quadrature evaluation.

    B_i(-r rhat, r rhat) = 2i int_p int_p' (p_i / p^2) J_2(-p, p') P(p) P(p')
                             e^{-i p.r rhat} e^{i p'.r rhat},

with J_2(-p, p') = -(4/21) [1 - L_2(phat.phat')]. Azimuthally averaging about rhat
replaces L_2(phat.phat') by L_2(x) L_2(x') (spherical-harmonic addition; the rest of the
integrand is axially symmetric), after which each momentum factor is an independent
(p, x) double quadrature with the raw plane-wave phase e^{-i p r x} -- no Bessel algebra,
no Legendre recurrences, so the closed form

    Bfrak = (8/21) [ U xi^0_0 + (2/5) U xi^0_2 + (3/5) xi^1_3 xi^0_2 ]

is tested against genuinely independent numerics.
"""
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre
# ``trapezoid`` comes from the package, not from numpy: the NumPy 1.x spelling is
# ``trapz`` and this suite has to run on the declared floor (numpy 1.24), where
# ``np.trapezoid`` does not exist.
from ulptkit.core.grids import trapezoid

_INV_TWOPI2 = 1.0 / (2.0 * np.pi ** 2)


def _bfrak_direct(plin, r, *, npt=2000):
    # The Gauss rule in x must resolve the phase e^{-i p r x}, whose frequency is p r,
    # so the p range is capped adaptively (the j_1-suppressed high-p tail is negligible
    # at the tested r) and the node count scales with the largest phase.
    pmax = min(40.0, 3000.0 / r)
    nx = int(min(2000, max(400, 0.8 * pmax * r)))
    lp = np.linspace(np.log(1e-4), np.log(pmax), npt)
    p = np.exp(lp)
    P = plin(p)
    x, w = leggauss(nx)
    L2 = eval_legendre(2, x)
    phase_m = np.exp(-1j * np.outer(p, x) * r)          # e^{-i p r x}, (npt, nx)
    phase_p = np.conj(phase_m)                           # e^{+i p r x}

    def ang(phase, fx):
        return phase @ (w * fx)                          # int dx fx(x) e^{...}

    # int_p = 1/(2pi)^3 int p^2 dp dphi dx = (2pi)/(2pi)^3 int p^2 dp int dx
    meas = p ** 3 * P / (4.0 * np.pi ** 2)               # p^3: log-grid measure included
    F1 = trapezoid(meas / p * ang(phase_m, x), lp)            # (x/p) leg, e^{-iprx}
    F2 = trapezoid(meas * ang(phase_p, np.ones_like(x)), lp)  # 1 leg, e^{+iprx}
    F3 = trapezoid(meas / p * ang(phase_m, x * L2), lp)       # (x/p) L2 leg
    F4 = trapezoid(meas * ang(phase_p, L2), lp)               # L2 leg
    B = 2.0j * (-4.0 / 21.0) * (F1 * F2 - F3 * F4)
    assert abs(B.imag) < 1e-10 * max(abs(B.real), 1e-30)
    return B.real


@pytest.mark.parametrize("rv", [20.0, 50.0, 90.0, 110.0, 150.0])
def test_bfrak_closed_vs_double_quadrature(model, rv):
    src = model.src
    closed = np.interp(rv, src.r, src.Bfrak)
    direct = _bfrak_direct(model.plin, rv)
    scale = np.max(np.abs(src.Bfrak[(src.r > 10) & (src.r < 200)]))
    assert abs(direct - closed) < 2e-3 * scale


def test_U_vs_direct_quadrature(model):
    """U(r) = -(1/2pi^2) int dp p P(p) j_1(p r) by direct quadrature."""
    from scipy.special import spherical_jn
    src = model.src
    lp = np.linspace(np.log(1e-4), np.log(1e2), 4000)
    p = np.exp(lp)
    P = model.plin(p)
    for rv in (20.0, 50.0, 110.0):
        direct = -_INV_TWOPI2 * trapezoid(p ** 2 * P * spherical_jn(1, p * rv), lp)
        closed = np.interp(rv, src.r, src.U)
        scale = np.max(np.abs(src.U))
        assert abs(direct - closed) < 1e-4 * scale


def test_lfrak_vs_direct_quadrature(model):
    """Lfrak(k) = 3/(28 pi^2 k) int dp p^2 P(p) kk(p/k) at spot wavenumbers."""
    from scipy.integrate import quad
    from ulptkit.ulpt.jacobian import kk_closed, lfrak
    kg, P = model.kg, model.P
    L = lfrak(kg, P)
    for kv in (0.05, 0.2, 1.0):
        f = lambda p: p * p * float(model.plin(p)) * float(kk_closed(np.array([p / kv]))[0])
        v, _ = quad(f, 1e-4, 1e2, limit=800, points=[kv], epsabs=0.0, epsrel=1e-9)
        direct = 3.0 / (28.0 * np.pi ** 2 * kv) * v
        got = np.interp(kv, kg, L)
        assert got == pytest.approx(direct, rel=2e-4)
