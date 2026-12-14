"""Real--redshift cross spectrum: the cross-specific analytics, pinned from first principles.

This module pins the per-leg linear exponent identity (S_00^rs, delta Sigma^rs), the D_rs
constant, the cross DM angular table against the published exact rationals, the f -> 0
kernel reductions, and the damped self-pair shot noise against direct quadrature.
"""
import numpy as np
import pytest
# ``trapezoid`` comes from the package, not from numpy: the NumPy 1.x spelling is
# ``trapz`` and this suite has to run on the declared floor (numpy 1.24), where
# ``np.trapezoid`` does not exist.
from ulptkit.core.grids import trapezoid

# Looser than its auto counterpart in test_rsd_reference.py, and measured rather than
# guessed. The cross scalar row is built by SUBTRACTION (R_1 = xitilde - FT^{-1}[Delta]),
# so it carries the cancellation of two comparable numbers and is the one quantity in
# either reference module that responds to the floating-point details of the
# environment: against the reference archive it sits at 7.9e-12 on numpy 2.5 / scipy
# 1.18 and at 1.0e-10 on the declared floor (numpy 1.24 / scipy 1.11), while every other
# comparison in the two modules stays a factor of 34 or more inside its own tolerance on
# both. A relative 1e-9 on a radial block is orders below anything the model predicts.
BLOCK_TOL = 1e-9
SOURCE_TOL = 1e-8
PELL_TOL = 1e-8

_LEG_NAMES = ("DAa_r", "DAa_n", "DAb_r", "DAb_n", "DCa_r", "DCa_n", "DCb_r", "DCb_n")


def _relmax(a, b, scale):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) / scale


def _bias_of(rsd_ref, tag):
    if tag == "m":
        return 0.0, 0.0, 0.0
    return (float(rsd_ref["bias_b1u"]), float(rsd_ref["bias_b2u"]),
            float(rsd_ref["bias_b3u"]))






def test_cross_leg_swap_symmetry(rsd_model):
    """P_AB = P_BA for the same tracer: the component tables depend on the legs only
    through the symmetric combinations (f_+, f_x), so swapping (0, f) and (f, 0)
    must give identical source rows and factorized rows."""
    import numpy as np
    from ulptkit.core.fftlog import FFTLogEngine
    from ulptkit.core.grids import k_dense
    from ulptkit.ulpt.components import SourceComponents
    kg = k_dense()
    P = rsd_model.P
    eng = FFTLogEngine(kg)
    eng.set_power(P)
    f = rsd_model.f
    a = SourceComponents(eng, P, (0.0, f))
    b = SourceComponents(eng, P, (f, 0.0))
    ra, rb = a.loop_components_p(1.9, 0.5, 0.3), b.loop_components_p(1.9, 0.5, 0.3)
    assert set(ra) == set(rb)
    for ch in ra:
        np.testing.assert_array_equal(ra[ch], rb[ch])
    qa = {(l, m, S): row for (l, m, S, row) in a.factorized_rows_r(1.9)}
    qb = {(l, m, S): row for (l, m, S, row) in b.factorized_rows_r(1.9)}
    assert set(qa) == set(qb)
    for key in qa:
        np.testing.assert_array_equal(qa[key], qb[key])


# ----------------------------------------------------------------------
# First-principles pins of the cross analytics.
# ----------------------------------------------------------------------
def test_cross_exponent_first_principles(rsd_ref):
    """The per-leg linear exponent identity behind S_00^rs / delta Sigma^rs / D_rs
    (eq:src:S_cross, eq:src:D_rs).

    With one real leg (ktilde^A = k) and one mapped leg (ktilde^B = k + f mu k nhat),
    the r-dependent linear exponent is ktilde^A_i ktilde^B_j C_ij(r) with
    C_ij = delta_ij X0/3 - (rhat_i rhat_j - delta_ij/3) X2, and must equal
    k^2 S_00^rs(mu) sigma_0^2 + delta Sigma^rs with delta Sigma^rs =
    -2 k^2 sigma_2^2 [L_2(nu) + (f/2)(3 nu mu eta - mu^2)], sigma_0^2 = X0/3,
    sigma_2^2 = X2/3 and S_00^rs = 1 + f mu^2. The zero-lag mismatch
    (Sigbar^r + Sigbar^s)/2 - Sigma^rs(r -> 0) must equal
    D_rs = (1/2) f^2 mu^2 k^2 sigbar^2."""
    from scipy.special import spherical_jn
    kp, Pp = rsd_ref["k_plin"], rsd_ref["P_plin"]
    lk = np.log(kp)
    f = float(rsd_ref["f"])
    rng = np.random.default_rng(7)

    def Xl(ell, r):
        return trapezoid(kp * Pp * spherical_jn(ell, kp * r), lk) / (2 * np.pi**2)

    sigbar2 = trapezoid(kp * Pp, lk) / (6 * np.pi**2)
    worst = 0.0
    for r in (5.0, 20.0, 60.0, 110.0):
        X0, X2 = Xl(0, r), Xl(2, r)
        sig0, sig2 = X0 / 3.0, X2 / 3.0
        for _ in range(20):
            kv = rng.normal(size=3)
            nv = rng.normal(size=3)
            rv = rng.normal(size=3)
            kh, nh, rh = (v / np.linalg.norm(v) for v in (kv, nv, rv))
            k = rng.uniform(0.05, 0.5)
            mu, nu, eta = kh @ nh, kh @ rh, rh @ nh
            kA = k * kh
            kB = k * kh + f * mu * k * nh
            C = (np.eye(3) * X0 / 3.0
                 - (np.outer(rh, rh) - np.eye(3) / 3.0) * X2)
            direct = kA @ C @ kB
            S00 = 1.0 + f * mu * mu
            bracket = 0.5 * (3 * nu * nu - 1.0) + 0.5 * f * (3 * nu * mu * eta - mu * mu)
            formula = k * k * (S00 * sig0 - 2.0 * bracket * sig2)
            worst = max(worst, abs(direct - formula) / (k * k * abs(sig0)))
    assert worst < 1e-12
    assert sigbar2 > 0.0

    # D_rs identity: (|kA|^2 + |kB|^2)/2 - kA.kB = (1/2) f^2 mu^2 k^2, exact algebra
    # checked on random geometry.
    worst = 0.0
    for _ in range(50):
        kv, nv = rng.normal(size=3), rng.normal(size=3)
        kh, nh = kv / np.linalg.norm(kv), nv / np.linalg.norm(nv)
        k = rng.uniform(0.05, 0.5)
        mu = kh @ nh
        kA = k * kh
        kB = k * kh + f * mu * k * nh
        lhs = 0.5 * (kA @ kA + kB @ kB) - kA @ kB
        rhs = 0.5 * f * f * mu * mu * k * k
        worst = max(worst, abs(lhs - rhs) / (k * k))
    assert worst < 1e-14


def test_cross_dm_table_pins():
    """dm_tables(cross=True) against the published exact rationals (all Ibar^rs
    entries and a spread of I^rs entries), at two growth rates.

    The published tables are honest-convention ((-i)^{l1} folded only); the module
    tables act on folded-real radials and carry the extra i^{l2}, so the published
    value is multiplied by (-1)^{l2/2} for the comparison."""
    from ulptkit.ulpt import spt as RT
    IBAR_RS = {
        (0, 0, 0): lambda f: 1 + f / 3,
        (0, 2, 2): lambda f: -2 * f / 15,
        (2, 0, 0): lambda f: 2 * f / 3,
        (2, 2, 2): lambda f: -1 - 11 * f / 21,
        (2, 4, 4): lambda f: 4 * f / 21,
        (4, 2, 2): lambda f: -12 * f / 35,
        (4, 4, 4): lambda f: 1 + 39 * f / 77,
        (6, 4, 4): lambda f: 10 * f / 33,
    }
    I_RS = {
        (0, 0, 2): lambda f: f / 15,
        (0, 2, 0): lambda f: -1 - f / 3,
        (2, 0, 2): lambda f: 1 / 5 + 2 * f / 15,
        (2, 2, 2): lambda f: -2 / 7 - 25 * f / 147,
        (2, 4, 2): lambda f: 18 / 35 + 54 * f / 245,
        (4, 2, 4): lambda f: -2 / 7 - 8 * f / 49,
        (4, 6, 4): lambda f: -5 / 11 - 25 * f / 121,
        (6, 6, 4): lambda f: -30 * f / 121,
    }
    for f in (0.4, 0.9):
        Ibar, I = RT.dm_tables(f, cross=True)
        for key, fn in IBAR_RS.items():
            sign = (-1.0) ** (key[2] // 2)
            assert abs(Ibar[key] - sign * fn(f)) < 1e-12, key
        for key, fn in I_RS.items():
            sign = (-1.0) ** (key[2] // 2)
            assert abs(I[key] - sign * fn(f)) < 1e-12, key
        # No ell = 8 rows: the cross table terminates at ell = 6.
        assert not any(e == 8 for (e, _l1, _l2) in Ibar)
        assert not any(e == 8 for (e, _l1, _l2) in I)


def test_cross_kernels_f0_reduction():
    """At f = 0 both legs return to real space and the assembled cross coefficients
    coincide with the auto ones (the raw-kernel relation B^rs|_{f=0} = b1 B|_{f=0}
    is absorbed by the auto multipole weight, which folds the linear-leg b1)."""
    from ulptkit.ulpt.spt_coeffs import PAIRS, btilde_ell, c22_multipole
    b1, b2u, b3u = 1.7, 0.6, -0.4
    for L in (0, 2, 4):
        Ca = c22_multipole(L, f=0.0, b1=b1, b2u=b2u)
        Cx = c22_multipole(L, f=0.0, b1=b1, b2u=b2u, cross=True)
        for p in PAIRS:
            assert abs(Ca[p] - Cx[p]) < 1e-14, (L, p)
    y = np.geomspace(1e-3, 1e3, 300)
    for L in (0, 2, 4):
        Ba = btilde_ell(y, L, f=0.0, b1=b1, b3u=b3u)
        Bx = btilde_ell(y, L, f=0.0, b1=b1, b3u=b3u, cross=True)
        sc = max(np.max(np.abs(Ba)), 1e-300)
        assert np.max(np.abs(Ba - Bx)) < 1e-12 * sc, L


def test_cross_constant_monomial_vanishes(rsd_model):
    """The bias-independent monomial has no support in the cross spectrum: the
    f^2 mu^4 velocity--velocity term of the auto Kaiser square has no counterpart in
    (b1 + f mu^2) b1, and every cross loop kernel carries at least one power of b1,
    b2u or b3u -- so the first row of the eight-monomial cross basis vanishes and the
    effective cross basis has seven members."""
    from ulptkit.ulpt.bias import rsd_cross_bias_basis
    k = np.geomspace(0.02, 0.4, 6)
    basis = rsd_cross_bias_basis(rsd_model, k, (0, 2))
    for ell in (0, 2):
        sc = np.max(np.abs(basis[ell]))
        assert np.max(np.abs(basis[ell][0])) < 1e-9 * sc, ell


def test_cross_shot_multipoles(rsd_model):
    """Damped self-pair shot noise against direct Gauss-Legendre quadrature."""
    from numpy.polynomial.legendre import Legendre, leggauss
    k = np.geomspace(0.02, 0.8, 12)
    N = 3.3e3
    out = rsd_model.cross_shot_multipoles(k, (0, 2, 4, 6), N=N)
    dbar = 0.5 * rsd_model.f ** 2 * rsd_model.src.sigma_bar
    mus, wmu = leggauss(64)
    for ell in (0, 2, 4, 6):
        direct = np.array([
            N * (2 * ell + 1) / 2.0
            * np.sum(wmu * Legendre.basis(ell)(mus)
                     * np.exp(-kk ** 2 * dbar * mus ** 2))
            for kk in k])
        sc = max(np.max(np.abs(direct)), N * 1e-12)
        assert np.max(np.abs(out[ell] - direct)) < 1e-10 * sc, ell


def test_combine_rsd_cross_contracts_the_basis(rsd_model):
    """``combine_rsd_cross``: the basis route reproduces a direct cross evaluation, the
    optional damped shot is added where it is given, and the shot dict may be partial."""
    from ulptkit.ulpt.bias import combine_rsd_cross, rsd_cross_bias_basis

    k = np.geomspace(0.02, 0.35, 9)
    ells = (0, 2)
    bias = dict(b1u=0.8, b2u=-0.5, b3u=0.4)
    basis = rsd_cross_bias_basis(rsd_model, k, ells)

    direct = rsd_model.multipoles(k, ells, cross=True, **bias)
    got = combine_rsd_cross(basis, bias["b1u"], bias["b2u"], bias["b3u"])
    for ell in ells:
        assert np.max(np.abs(got[ell] - direct[ell])) < 1e-10 * np.max(np.abs(direct[ell]))

    shot = rsd_model.cross_shot_multipoles(k, ells, N=1500.0)
    with_shot = combine_rsd_cross(basis, bias["b1u"], bias["b2u"], bias["b3u"], shot=shot)
    for ell in ells:
        assert np.allclose(with_shot[ell] - got[ell], shot[ell], rtol=1e-12)

    # shot=None and an empty dict both mean "deterministic only".
    for empty in (None, {}):
        same = combine_rsd_cross(basis, bias["b1u"], bias["b2u"], bias["b3u"], shot=empty)
        assert all(np.array_equal(same[ell], got[ell]) for ell in ells)

    # A shot dict covering only some multipoles leaves the others alone.
    part = combine_rsd_cross(basis, bias["b1u"], bias["b2u"], bias["b3u"],
                             shot={0: shot[0]})
    assert np.allclose(part[0] - got[0], shot[0], rtol=1e-12)
    assert np.array_equal(part[2], got[2])
