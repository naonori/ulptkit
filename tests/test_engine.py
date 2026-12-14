"""FFTLog engine sanity: forward transform against direct quadrature, round trip."""
import numpy as np
import pytest
from scipy.special import spherical_jn
# ``trapezoid`` comes from the package, not from numpy: the NumPy 1.x spelling is
# ``trapz`` and this suite has to run on the declared floor (numpy 1.24), where
# ``np.trapezoid`` does not exist.
from ulptkit.core.grids import trapezoid


def test_xi_forward_vs_direct(model):
    """xi(0, 0) = xi_lin(r) against a direct log-trapezoid quadrature in the BAO band.

    The direct quadrature must resolve the j_0 oscillation (period 2 pi / r in p), so
    the sampling is dense and the p range capped where the oscillatory tail is
    negligible."""
    eng = model.eng
    xi = model.src.xi00
    scale = np.max(np.abs(xi[(eng.r > 10) & (eng.r < 200)]))
    for rv in (20.0, 50.0, 105.0):
        pmax = min(100.0, 4000.0 / rv)
        lp = np.linspace(np.log(1e-4), np.log(pmax), 40000)
        p = np.exp(lp)
        P = model.plin(p)
        direct = trapezoid(p ** 3 * P * spherical_jn(0, p * rv), lp) / (2 * np.pi ** 2)
        got = np.interp(rv, eng.r, xi)
        assert abs(got - direct) < 2e-4 * scale


def test_roundtrip(model):
    """transform_back(xi(0,0)) recovers the input power on interior wavenumbers."""
    eng, P = model.eng, model.P
    back = eng.transform_back(model.src.xi00)
    kg = eng.k
    band = (kg > 1e-2) & (kg < 5.0)
    rel = np.max(np.abs(back[band] / P[band] - 1.0))
    assert rel < 2e-3


def test_transform_basis_convention(model):
    """xi(-n, ell) is the note's xi^[n]_ell: check xi(-1, 1) against direct quadrature."""
    eng = model.eng
    xi = model.src.xi11
    scale = np.max(np.abs(xi))
    for rv in (20.0, 50.0):
        pmax = min(100.0, 4000.0 / rv)
        lp = np.linspace(np.log(1e-4), np.log(pmax), 40000)
        p = np.exp(lp)
        P = model.plin(p)
        direct = trapezoid(p ** 2 * P * spherical_jn(1, p * rv), lp) / (2 * np.pi ** 2)
        got = np.interp(rv, eng.r, xi)
        assert abs(got - direct) < 2e-4 * scale


def test_never_extrapolate_guard(model):
    from ulptkit import LinearPower
    with pytest.raises(ValueError):
        model.plin.assert_covers(np.array([1e-5]))
    with pytest.raises(ValueError):
        LinearPower(np.geomspace(1e-3, 10.0, 100),
                    np.ones(100)).assert_covers(np.array([50.0]))
