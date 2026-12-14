"""Closed-form angular kernels against direct quadrature."""
import numpy as np
import pytest
from scipy.integrate import quad

from ulptkit.ulpt.jacobian import W_kernel, kk_closed
from ulptkit.ulpt.matched import b13_kernel


def _kk_direct(y):
    """K(p, k) with k = 1, p = y, so k K = kk(y): direct adaptive quadrature."""
    f = lambda x: (1.0 - x * x) * (y * x + 1.0) / (y * y + 1.0 + 2.0 * y * x)
    pts = [x for x in (-1.0 / y if y > 1 else None,) if x is not None and -1 < x < 1]
    v, _ = quad(f, -1.0, 1.0, limit=400, points=pts or None)
    return v


@pytest.mark.parametrize("y", np.geomspace(1e-3, 1e2, 41))
def test_kk_closed_vs_quadrature(y):
    num = _kk_direct(float(y))
    cl = float(kk_closed(np.array([y]))[0])
    assert num == pytest.approx(cl, rel=2e-7, abs=1e-12)


def test_kk_series_switch_continuity():
    # Low edge: the closed form is still 8-digit accurate, so the switch is smooth in
    # relative terms. High edge: the closed form has lost most digits to cancellation
    # (that is why the series takes over), so only absolute continuity is meaningful
    # there -- the kernel value itself is ~8e-7 and irrelevant absolutely.
    lo = float(kk_closed(np.array([1.0e-3 * 0.999]))[0])
    hi = float(kk_closed(np.array([1.0e-3 * 1.001]))[0])
    assert lo == pytest.approx(hi, rel=1e-6)
    lo = float(kk_closed(np.array([1.0e3 * 0.999]))[0])
    hi = float(kk_closed(np.array([1.0e3 * 1.001]))[0])
    assert lo == pytest.approx(hi, abs=5e-8)


def test_kk_limits():
    assert float(kk_closed(np.array([1e-8]))[0]) == pytest.approx(4.0 / 3.0, rel=1e-9)
    assert float(kk_closed(np.array([1.0]))[0]) == pytest.approx(2.0 / 3.0 + 0.0, rel=1e-12)


@pytest.mark.parametrize(
    "y", [1e-3, 0.01, 0.1, 0.25, 0.29, 0.5, 0.9, 1.0, 1.1, 2.0, 3.4, 10.0, 100.0])
def test_W_kernel_vs_quadrature(y):
    f = lambda x: (1.0 - x * x) ** 2 / (1.0 + y * y - 2.0 * y * x)
    num, _ = quad(f, -1.0, 1.0, limit=400)
    cl = float(W_kernel(np.array([y]))[0])
    assert num == pytest.approx(cl, rel=5e-7)


def test_W_small_limit():
    assert float(W_kernel(np.array([1e-6]))[0]) == pytest.approx(16.0 / 15.0, rel=1e-10)


@pytest.mark.parametrize("y", [0.02, 0.05, 0.3, 1.0, 3.0, 20.0, 100.0])
def test_b13_kernel_vs_closed(y):
    """The IR-removed 13-type kernel against its closed form (well away from the
    cancellation-dominated grid ends) and the finite y = 1 limit."""
    if abs(y - 1.0) < 1e-12:
        assert float(b13_kernel(np.array([y]))[0]) == pytest.approx(80.0, rel=1e-12)
        return
    lg = np.log(abs((y + 1.0) / (y - 1.0)))
    closed = (-42.0 * y ** 4 + 100.0 * y ** 2 + 10.0 + 12.0 / y ** 2
              + 3.0 * (y ** 2 - 1.0) ** 3 * (7.0 * y ** 2 + 2.0) / y ** 3 * lg)
    assert float(b13_kernel(np.array([y]))[0]) == pytest.approx(closed, rel=1e-6)


# ----------------------------------------------------------------------
# Quadrature convention of the log-space convolutions.
# ----------------------------------------------------------------------
def test_log_convolve_rectangular_rule_first_order(plin):
    """``log_convolve`` is the rectangular rule (eq:src:logconv_discrete).

    The integrand does not vanish at the high-p edge of the grid (p^3 P falls only as
    p^{-2} against the 1/y^2 tail of beta_i), so the sum converges as O(dlnk): halving
    dlnk halves the error. On the production grid (2048 points) the K_i carry a
    relative error of ~1.5e-6 against a 16385-point reference, below every other
    tolerance of the pipeline. This pins both the order and the size, so that a change
    of quadrature convention cannot pass unnoticed.
    """
    import numpy as np
    from ulptkit.ulpt.components import beta1
    from ulptkit.ulpt.jacobian import log_convolve

    def K1_on(N):
        kg = np.geomspace(1e-4, 1e2, N)
        return kg, log_convolve(kg, kg ** 3 * plin(kg), beta1) / (4.0 * np.pi ** 2)

    Nref = 16385
    kr, ref = K1_on(Nref)
    err = {}
    for N in (1025, 2049, 4097):
        step = (Nref - 1) // (N - 1)
        kg, v = K1_on(N)
        sel = (kg > 1e-3) & (kg < 1.0)
        refN = ref[::step]
        assert np.allclose(kg, kr[::step])
        err[N] = np.max(np.abs(v - refN)[sel]) / np.max(np.abs(refN[sel]))
    assert err[2049] < 3e-6
    assert err[2049] == pytest.approx(err[1025] / 2.0, rel=0.15)
    assert err[4097] == pytest.approx(err[2049] / 2.0, rel=0.15)
