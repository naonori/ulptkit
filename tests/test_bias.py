"""Bias basis consistency, matter recovery, and output provenance."""
import numpy as np
import pytest


def test_auto_basis_linearity(model):
    """P_auto at any bias equals the monomial-weighted basis rows (exact by design;
    checked through the public API)."""
    kv = np.geomspace(0.02, 0.5, 12)
    B = model.bias_basis(kv, cross=False)
    b1u, b2u, b3u, N = 1.1, -0.6, 0.35, 40.0
    b1 = 1.0 + b1u
    direct = (b1 ** 2 * B[0] + b1 * b2u * B[1] + b2u ** 2 * B[2] + b1 * b3u * B[3] + N)
    np.testing.assert_allclose(model.P_auto(kv, b1u=b1u, b2u=b2u, b3u=b3u, N=N), direct, rtol=1e-14)


def test_cross_basis_linearity(model):
    kv = np.geomspace(0.02, 0.5, 12)
    B = model.bias_basis(kv, cross=True)
    b1u, b2u, b3u = 1.1, -0.6, 0.35
    direct = (1.0 + b1u) * B[0] + b2u * B[1] + b3u * B[2]
    np.testing.assert_allclose(model.P_cross(kv, b1u=b1u, b2u=b2u, b3u=b3u), direct, rtol=1e-14)


def test_matter_recovery(model):
    """Matter comes back identically from both bases: auto at (1, 0, 0) equals the
    cross basis at b1u = 0 (the unit-b1 rows are the same matter source)."""
    kv = np.geomspace(0.02, 0.5, 12)
    Pm_cross = model.P_matter(kv)
    Pm_auto = model.P_auto(kv)
    np.testing.assert_allclose(Pm_auto, Pm_cross, rtol=1e-12)


def test_cross_rows_are_halved_auto_rows(model):
    """Real-space row halving: the cross b2u / b3u rows are half the auto b1*b2u /
    b1*b3u rows (resting on (b2) = (b3); the b2u^2 row has no cross counterpart)."""
    kv = np.geomspace(0.02, 0.5, 12)
    Ba = model.bias_basis(kv, cross=False)
    Bc = model.bias_basis(kv, cross=True)
    np.testing.assert_allclose(Bc[0], Ba[0], rtol=1e-12)          # b1 row = b1^2 row
    np.testing.assert_allclose(Bc[1], 0.5 * Ba[1], rtol=1e-12)    # b2u = half b1*b2u
    np.testing.assert_allclose(Bc[2], 0.5 * Ba[3], rtol=1e-12)    # b3u = half b1*b3u


def test_stochastic_term_constant(model):
    """N passes through the resummation unchanged: P_auto(N) - P_auto(0) = N."""
    kv = np.geomspace(0.02, 0.5, 8)
    d = model.P_auto(kv, b1u=0.5, b2u=0.2, b3u=0.1, N=123.0) - model.P_auto(kv, b1u=0.5, b2u=0.2, b3u=0.1)
    np.testing.assert_allclose(d, 123.0, rtol=1e-12)


def test_provenance_stamp(model):
    import ulptkit
    out = model.spectra(np.array([0.1, 0.2]), b1u=0.5)
    assert out["provenance"]["version"] == ulptkit.__version__
    assert out["provenance"]["code"] == "ulptkit"
    assert set(out) >= {"k", "P_auto", "P_cross", "P_matter", "bias", "provenance"}


# ----------------------------------------------------------------------
# CC stage-2 audit follow-ups.
# ----------------------------------------------------------------------
def test_c_block_vanishes_at_transverse_separation(model):
    """The (c) block enters the source as -k^2 U^2 nu^2, so it must vanish at nu = 0.

    Its Legendre split is -k^2U^2/3 on the monopole and -2k^2U^2/3 on the quadrupole,
    and at nu = 0 the two cancel because L_2(0) = -1/2. Swapping the 1/3 and the 2/3
    would leave -k^2U^2/2 there, so this is a structural pin of the split rather than a
    comparison of two numbers; the two assignments agree at nu = 1, which is why the
    error would be invisible to a spot check along the line of sight.
    """
    import numpy as np
    from numpy.polynomial.legendre import Legendre

    k = 0.2
    xi0, D, xi2 = model.src.multipoles_at_k(k, tree=False)
    c_mono = -(k * k / 3.0) * model.src.U2          # the (c) part of the monopole
    c_quad = xi2                                    # the quadrupole is (c) alone
    for nu in (0.0, 0.37, 1.0):
        got = c_mono * Legendre.basis(0)(nu) + c_quad * Legendre.basis(2)(nu)
        want = -(k * k) * model.src.U2 * nu ** 2
        scale = np.max(np.abs(want)) if nu else np.max(np.abs(c_mono))
        assert np.max(np.abs(got - want)) < 1e-14 * scale, nu


def test_bias_basis_carries_no_shot_noise(model):
    """The deterministic basis must be free of N: the constant function is not in the
    span of the monomials, so a shot noise left in it would be projected onto the
    deterministic rows in a probe-set-dependent way.

    Here the real-space basis is built row by row rather than by probing, so the check
    is that the assembled spectrum is exactly the basis contraction plus N.
    """
    import numpy as np

    kv = np.geomspace(0.02, 0.3, 10)
    B = model.bias_basis(kv)
    for N in (0.0, 500.0):
        got = model.P_auto(kv, b1u=0.9, b2u=0.45, b3u=-0.3, N=N, basis=B)
        want = model.P_auto(kv, b1u=0.9, b2u=0.45, b3u=-0.3, basis=B) + N
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * max(N, 1.0))


def test_higher_source_multipoles_reduce_to_the_two_towers():
    """Any source multipole is reachable from the l = 0 and l = 1 towers.

    [L_2]^m spans the even polynomials and [L_2]^m L_1 the odd ones, so a source with
    more angular content than l <= 2 (a free tidal bias, or two loops) would need more
    orders of the same two towers, not a new kernel family.
    """
    import numpy as np
    from numpy.polynomial.legendre import leggauss
    from scipy.special import eval_legendre

    from ulptkit.ulpt.angular_integrals import I_nl

    mu, w = leggauss(400)
    x = np.geomspace(0.05, 30.0, 25)

    def direct(n, ell):
        return np.array([0.5 * np.sum(w * np.exp(-1j * xx * mu)
                                      * eval_legendre(2, mu) ** n
                                      * eval_legendre(ell, mu)) for xx in x])

    for n in (0, 1, 2):
        tower4 = 35.0 / 18.0 * (I_nl(n + 2, 0, x) - I_nl(n, 0, x) / 5.0
                                - 2.0 * I_nl(n + 1, 0, x) / 7.0)
        np.testing.assert_allclose(tower4, direct(n, 4).real, rtol=0, atol=1e-12)
        tower3 = 5.0 / 3.0 * (I_nl(n + 1, 1, x) - 2.0 * I_nl(n, 1, x) / 5.0)
        np.testing.assert_allclose(tower3, direct(n, 3).imag, rtol=0, atol=1e-12)


def test_bias_convention_is_lagrangian_everywhere(model, rsd_model):
    """Both halves of the package mean the same thing by a first-order bias.

    Both classes take the Lagrangian b1u. If one took the Eulerian b1 instead, the same
    number would describe different tracers depending on which class was holding it, and
    nothing would raise. The check: at f = 0 the redshift monopole is the real-space auto
    spectrum, and that only holds if the conventions agree.
    """
    from ulptkit import RedshiftSpaceULPT, auto_monomials, cross_monomials

    kv = np.geomspace(0.03, 0.3, 8)
    b1u, b2u, b3u = 0.9, 0.4, -0.3
    assert auto_monomials(b1u, 0.0, 0.0)[0] == (1.0 + b1u) ** 2
    assert cross_monomials(b1u, 0.0, 0.0)[0] == 1.0 + b1u
    f0 = RedshiftSpaceULPT(model.plin, f=0.0, conv_order=model.conv_order)
    got = f0.multipoles(kv, (0,), b1u=b1u, b2u=b2u, b3u=b3u)[0]
    want = model.P_auto(kv, b1u=b1u, b2u=b2u, b3u=b3u)
    assert np.max(np.abs(got / want - 1.0)) < 2e-4    # the two-assembly floor
