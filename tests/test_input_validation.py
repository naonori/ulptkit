"""What happens when a user gets it wrong.

Every path here is an error branch or an option that no other test exercises. They are
worth pinning for the same reason the physics is: a library is only usable if a mistake
produces a message that names the mistake, and a message is a promise like any other.
"""
import numpy as np
import pytest

from ulptkit import (LinearPower, NoWigglePower, RealSpaceULPT, RedshiftSpaceULPT,
                     k_fast, xi_multipoles)
from ulptkit.core.grids import KMAX, KMIN, interp_kout, k_dense


def _good(n=400):
    k = np.geomspace(KMIN, KMAX, n)
    return k, k ** 0.96 / (1.0 + (k / 0.05) ** 2) ** 2


# ---------------------------------------------------------------- LinearPower
@pytest.mark.parametrize("mangle, phrase", [
    (lambda k, P: (k[:3], P[:3]), "length >= 4"),
    (lambda k, P: (k, P[:-1]), "same shape"),
    (lambda k, P: (k[::-1], P), "strictly increasing"),
    (lambda k, P: (k, -P), "positive"),
    (lambda k, P: (k - k[0], P), "positive"),        # increasing, but starts at zero
    (lambda k, P: (k.reshape(2, -1), P.reshape(2, -1)), "1D array"),
])
def test_linear_power_rejects_bad_input(mangle, phrase):
    k, P = _good()
    with pytest.raises(ValueError, match=phrase):
        LinearPower(*mangle(k, P))


def test_linear_power_names_which_end_is_short():
    """The message has to say which end, and by how much, or it is not actionable."""
    k = np.geomspace(1e-3, 10.0, 300)
    lin = LinearPower(k, k ** -1.5)
    with pytest.raises(ValueError) as e:
        lin.assert_covers(k_dense(), name="k_fft")
    msg = str(e.value)
    assert "k_fft min" in msg and "k_fft max" in msg
    assert "below" in msg and "above" in msg
    assert "Widen the k range" in msg
    assert not lin.covers(k_dense()) and lin.covers(np.geomspace(1e-2, 1.0, 5))


def test_linear_power_never_extrapolates():
    """``__call__`` raises outside the table and for non-positive k; inside it
    interpolates, including exactly at the end nodes."""
    k, P = _good()
    lin = LinearPower(k, P)
    with pytest.raises(ValueError, match="Extrapolation detected"):
        lin(2 * KMAX)
    with pytest.raises(ValueError, match="Extrapolation detected"):
        lin(np.array([0.1, 0.5 * KMIN]))
    with pytest.raises(ValueError, match="k > 0"):
        lin(0.0)
    with pytest.raises(ValueError, match="k > 0"):
        lin(-1.0)
    assert lin(k[0]) == pytest.approx(P[0]) and lin(k[-1]) == pytest.approx(P[-1])
    assert np.isscalar(lin(0.1)) or np.ndim(lin(0.1)) == 0


def test_k_fast_is_a_subset_of_k_dense():
    """The convolution term is read off the backward FFTLog at the evaluation points, and
    that read-off is exact only if the points are nodes of the dense grid. 75 points in
    three blocks, both ends on the ends of the dense grid, no node used twice."""
    kf, kd = k_fast(), k_dense()
    assert kf.size == 75 and np.unique(kf).size == 75
    assert np.all(np.isin(kf, kd)) and kf[0] == kd[0] and kf[-1] == kd[-1]
    assert np.all(np.diff(kf) > 0)


def test_interp_kout_refuses_to_extrapolate():
    k = k_fast()
    v = k ** -1.5
    assert np.allclose(interp_kout(k, v, k), v, rtol=1e-12)
    with pytest.raises(ValueError, match="Extrapolation detected"):
        interp_kout(k, v, np.array([2.0 * KMAX]), name="k_out")


# ---------------------------------------------------------------- models
@pytest.fixture(scope="module")
def lin():
    return LinearPower(*_good(1200))


def test_models_reject_a_short_linear_power():
    k = np.geomspace(1e-3, 10.0, 300)
    short = LinearPower(k, k ** -1.5)
    for build in (lambda: RealSpaceULPT(short),
                  lambda: RedshiftSpaceULPT(short, f=0.5)):
        with pytest.raises(ValueError, match="Extrapolation detected"):
            build()


def test_models_accept_a_bare_k_P_pair(lin):
    """(k, P) is accepted wherever a LinearPower is, so a user need not know the class."""
    a = RealSpaceULPT((lin.k, lin.P)).P_matter(np.array([0.1]))
    b = RealSpaceULPT(lin).P_matter(np.array([0.1]))
    assert np.allclose(a, b, rtol=1e-14)


def test_negative_conv_order_message_says_what_to_use_instead(lin):
    for build in (lambda: RealSpaceULPT(lin, conv_order=-1),
                  lambda: RedshiftSpaceULPT(lin, f=0.5, conv_order=-1)):
        with pytest.raises(ValueError) as e:
            build()
        assert "Use 0" in str(e.value)


def test_matter_multipoles_is_the_zero_bias_auto(lin):
    zs = RedshiftSpaceULPT(lin, f=0.5)
    k = np.geomspace(0.02, 0.3, 6)
    got = zs.matter_multipoles(k, (0, 2))
    want = zs.multipoles(k, (0, 2))
    assert all(np.array_equal(got[l], want[l]) for l in (0, 2))


def test_bias_basis_caches_are_bounded(lin):
    """The per-grid caches must not grow without limit inside a long fitting loop."""
    zs = RedshiftSpaceULPT(lin, f=0.5)
    for i in range(18):
        zs.bias_basis(np.geomspace(0.02 + 0.001 * i, 0.3, 4), (0,))
        zs.cross_bias_basis(np.geomspace(0.02 + 0.001 * i, 0.3, 4), (0,))
    assert len(zs._basis_cache) <= 16 and len(zs._cross_basis_cache) <= 16


# ---------------------------------------------------------------- transforms
def test_xi_multipoles_output_grid(lin):
    k = k_fast()
    P = RedshiftSpaceULPT(lin, f=0.5).matter_multipoles(k, (0, 2))
    r, on_grid = xi_multipoles(k, P)
    s = np.linspace(60.0, 150.0, 20)
    got_s, on_s = xi_multipoles(k, P, s=s)
    assert np.array_equal(got_s, s)
    assert np.max(np.abs(np.interp(s, r, on_grid[0]) - on_s[0])) < 0.05 * \
        np.max(np.abs(on_s[0]))
    with pytest.raises(ValueError, match="outside the transform grid"):
        xi_multipoles(k, P, s=np.array([1e6]))
    # unsorted s with an interior out-of-range point: the guard must check min/max,
    # not the first/last elements, or the bad point extrapolates silently
    with pytest.raises(ValueError, match="outside the transform grid"):
        xi_multipoles(k, P, s=np.array([60.0, 1e6, 150.0]))


# ---------------------------------------------------------------- no-wiggle
def test_nowiggle_guards_its_own_grids(lin):
    short = LinearPower(*_good(400))
    NoWigglePower(short)                                     # the full range is fine
    k = np.geomspace(1e-3, 10.0, 300)
    with pytest.raises(ValueError, match="Extrapolation detected"):
        NoWigglePower(LinearPower(k, k ** -1.5))
    with pytest.raises(ValueError, match="Extrapolation detected"):
        NoWigglePower(short, kout=np.array([2.0 * KMAX]))


def test_nowiggle_on_an_explicit_output_grid(lin):
    kout = np.geomspace(1e-3, 1.0, 50)
    nw = NoWigglePower(lin, kout=kout)
    assert np.array_equal(nw.k, kout)
