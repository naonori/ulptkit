"""Real space and redshift space must be one implementation, not two.

The two spaces compute the same object at zero growth, so anything that differs between
them is either a bug in one of them or an undeclared convention. These tests pin the
places where they can drift apart:

  * the convolution-free term, which both spaces take from the k-space source directly.
    Obtaining it by transforming the source correlator back to k space instead is wrong at
    the low-k edge, by 70 per cent at k = 1e-4, and only a comparison between the spaces
    catches it.
  * the output grids, k_dense() for the convolution-free term and the 75-point k_fast()
    for the convolution term in both spaces, with no switch to turn them off.
  * the fitting-loop surface (cached basis plus a _fast contraction) and the one-loop SPT
    accessors, which exist in both spaces and must agree where they overlap.
"""
import numpy as np
import pytest

from ulptkit import LinearPower, RealSpaceULPT, RedshiftSpaceULPT

_K = np.geomspace(0.02, 0.30, 12)
_BIAS = dict(b1u=0.8, b2u=0.3, b3u=-0.1)


@pytest.fixture(scope="module")
def spaces(rsd_plin):
    return RealSpaceULPT(rsd_plin), RedshiftSpaceULPT(rsd_plin, f=0.0)


def test_low_k_reaches_the_linear_limit(spaces, rsd_plin):
    """P_matter/P_lin -> 1 at low k, in both spaces.

    This is the check a convolution-free round trip fails, and it is the first thing a
    reader tries. Nothing raises when it is wrong.
    """
    rs, z0 = spaces
    k = np.geomspace(1e-4, 1e-3, 5)
    pl = rsd_plin(k)
    assert np.allclose(rs.P_matter(k) / pl, 1.0, atol=2e-3)
    assert np.allclose(z0.matter_multipoles(k, (0,))[0] / pl, 1.0, atol=2e-3)


def test_matter_agrees_between_the_spaces(spaces):
    """At f = 0 the redshift-space monopole is the real-space matter spectrum.

    Both sides come off the same grids, so what is compared here is the two
    assemblies and nothing else. The tolerance is far below the differences this test
    exists to catch: the convolution-free round trip was 70 per cent wrong at the low-k
    edge, and the auto/cross basis mix-up was 15 to 18 per cent.
    """
    rs, z0 = spaces
    a = rs.P_matter(_K)
    b = z0.matter_multipoles(_K, (0,))[0]
    assert np.max(np.abs(a / b - 1)) < 2e-5


def test_auto_agrees_between_the_spaces(spaces):
    """Same for a biased tracer. The redshift-space cross at f = 0 is the real-space
    AUTO, not P_cross, because both of its legs carry the same tracer."""
    rs, z0 = spaces
    a = rs.P_auto(_K, **_BIAS)
    b = z0.multipoles(_K, (0,), **_BIAS)[0]
    assert np.max(np.abs(a / b - 1)) < 2e-5
    c = z0.cross_multipoles(_K, (0,), **_BIAS)[0]
    assert np.max(np.abs(a / c - 1)) < 5e-4


def test_fast_path_matches_the_direct_one(spaces):
    """Both spaces expose a cached basis and a contraction over it."""
    rs, z0 = spaces
    assert np.allclose(rs.P_auto_fast(_K, **_BIAS), rs.P_auto(_K, **_BIAS), rtol=1e-12)
    assert np.allclose(rs.P_cross_fast(_K, **_BIAS), rs.P_cross(_K, **_BIAS), rtol=1e-12)
    a = z0.multipoles_fast(_K, (0, 2), **_BIAS)
    b = z0.multipoles(_K, (0, 2), **_BIAS)
    for ell in (0, 2):
        assert np.allclose(a[ell], b[ell], rtol=1e-9)


def test_real_space_basis_cache_is_bounded(spaces):
    """The cache follows the redshift-space rule, so a k-grid scan cannot grow it."""
    rs, _ = spaces
    for i in range(40):
        rs.bias_basis(np.geomspace(0.02 + 1e-4 * i, 0.3, 4))
    assert len(rs.__dict__["_basis_cache"]) <= 16


def test_spt_accessors_agree_between_the_spaces(spaces):
    """The biased real-space SPT is the same number the redshift-space route returns at
    zero growth, and its zero-bias case is the matter routine."""
    rs, z0 = spaces
    assert np.allclose(rs.P_auto_spt(_K, **_BIAS),
                       z0.spt_multipoles(_K, (0,), **_BIAS)[0], rtol=1e-12)
    assert np.allclose(rs.P_cross_spt(_K), rs.P_matter_spt(_K), rtol=1e-12)


def test_spt_basis_is_the_ulpt_basis_limit(rsd_plin):
    """Lowering the linear amplitude drives the ULPT basis onto the SPT one."""
    worst = []
    for A in (0.2, 0.1, 0.05):
        m = RealSpaceULPT(LinearPower(rsd_plin.k, A * rsd_plin.P))
        u = m.P_auto(_K, **_BIAS)
        s = m.P_auto_spt(_K, **_BIAS)
        worst.append(np.max(np.abs(u - s)) / A ** 2)
    # The residual is higher order in the amplitude, so it falls as A is lowered.
    assert worst[0] > worst[1] > worst[2]
