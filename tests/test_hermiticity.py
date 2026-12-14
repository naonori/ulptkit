r"""Hermiticity of the source correlator: xi_J(k, -r) = xi_J*(k, r).

Equivalently the even multipoles are purely real and the dipole purely imaginary
(xi_{J,1} = i k D with D real). The angular reduction of P_J must then produce a real
spectrum from the complex mu integral; checking that against the j_0/j_1/j_2 projection
formula validates both the parity bookkeeping and the dipole sign convention.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from ulptkit.ulpt.source import logint, source_power


def _xiJ(src, k, mu):
    """Complex xi_J(k, r, mu) on the r grid from the three multipoles."""
    xi0, D, xi2 = src.multipoles_at_k(k)
    return (xi0[None, :]
            + 1j * k * D[None, :] * mu[:, None]
            + xi2[None, :] * eval_legendre(2, mu)[:, None])


def test_hermiticity_mu_reflection(model):
    src = model.src
    mu, _ = leggauss(24)
    for k in (0.05, 0.2, 0.6):
        f = _xiJ(src, k, mu)
        g = _xiJ(src, k, -mu)
        atol = 1e-14 * np.max(np.abs(f))
        np.testing.assert_allclose(g, np.conj(f), rtol=0, atol=atol)


def test_multipole_reality(model):
    """Even coefficients real, dipole coefficient purely imaginary by construction:
    the underlying radial arrays must all be real and finite."""
    src = model.src
    for arr in (src.a_r, src.D, src.U2, src.xi00):
        assert np.isrealobj(arr) and np.all(np.isfinite(arr))


def test_angular_projection_pointwise(model):
    """The angular average int dmu/2 e^{-i k r mu} xi_J(k, r, mu) is real at every r and
    equals the pointwise j_0 / j_1 / j_2 projection -- the identity behind the P_J
    formula. Tested where the Gauss rule resolves the phase (k r <= ~120)."""
    from scipy.special import spherical_jn
    src = model.src
    mu, w = leggauss(200)
    for k in (0.05, 0.2, 0.6):
        sel = src.r * k <= 120.0
        r = src.r[sel]
        phase = np.exp(-1j * k * r[None, :] * mu[:, None])
        integ = phase * _xiJ(src, k, mu)[:, sel]
        ang = 0.5 * np.tensordot(w, integ, axes=(0, 0))     # int dmu/2 (...) on r
        xi0, D, xi2 = src.multipoles_at_k(k)
        x = k * r
        proj = (xi0[sel] * spherical_jn(0, x) + k * D[sel] * spherical_jn(1, x)
                - xi2[sel] * spherical_jn(2, x))
        scale = np.max(np.abs(proj))
        assert np.max(np.abs(ang.imag)) < 1e-12 * scale
        np.testing.assert_allclose(ang.real, proj, rtol=0, atol=1e-11 * scale)


def test_PJ_projection_consistency(model):
    """source_power reproduces the explicit radial integral of the projection."""
    from scipy.special import spherical_jn
    src = model.src
    r = src.r
    for k in (0.05, 0.2):
        xi0, D, xi2 = src.multipoles_at_k(k)
        x = k * r
        integ = (xi0 * spherical_jn(0, x) + k * D * spherical_jn(1, x)
                 - xi2 * spherical_jn(2, x))
        direct = 4.0 * np.pi * logint(r, r * r * integ)
        assert direct == source_power(k, r, xi0, D, xi2)
