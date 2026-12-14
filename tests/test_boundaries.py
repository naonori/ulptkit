"""Boundaries the package promises to defend.

The stated design rule is that a wrong answer must not be returned quietly. Each test
here pins a place where that is easy to violate: the input that would be accepted and
silently poison the result, the cache that would grow without limit, the instance two
threads would corrupt.
"""
import threading

import numpy as np
import pytest

from ulptkit import LinearPower, RealSpaceULPT, RedshiftSpaceULPT
from ulptkit.analysis.linear_nuisance import profile_bias_chi2
from ulptkit.ulpt.assembly import _BIAS_CACHE_MAX

_K = np.geomspace(0.02, 0.20, 12)
_BIAS = dict(b1u=0.8, b2u=0.3, b3u=-0.1)


# ---------------------------------------------------------------- input validation
@pytest.mark.parametrize("bad_f", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_growth_rate_is_refused(rsd_plin, bad_f):
    """NaN fails every comparison, so a bare f < 0 test lets it through and every later
    output is NaN with nothing pointing at the growth rate."""
    with pytest.raises(ValueError, match="finite"):
        RedshiftSpaceULPT(rsd_plin, f=bad_f)


def test_negative_multipole_order_is_refused(rsd_model, rsd_plin):
    """Odd orders return zero, which is correct. A negative order would instead give a
    plausible non-zero spectrum from a collapsed Legendre expansion, so it raises."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    assert np.all(zs.multipoles(_K, (1,), **_BIAS)[1] == 0.0)
    for call in (zs.multipoles, zs.cross_multipoles, zs.bias_basis):
        with pytest.raises(ValueError, match="non-negative"):
            call(_K, (-2,))


def test_non_finite_linear_power_says_so(rsd_plin):
    """The message must name the NaN. Blaming the sign sends the reader looking in the
    wrong place."""
    P = rsd_plin.P.copy()
    P[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        LinearPower(rsd_plin.k, P)


# ---------------------------------------------------------------- caches
def test_bias_basis_returns_a_copy(rsd_model, rsd_plin):
    """Applying a survey window to the basis rows is what the documentation tells the
    reader to do. In place, on the cache, that silently poisoned every later result."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    first = zs.bias_basis(_K, (0, 2))
    reference = first[0].copy()
    first[0] *= 2.0
    assert np.array_equal(zs.bias_basis(_K, (0, 2))[0], reference)

    rs = RealSpaceULPT(rsd_plin)
    B = rs.bias_basis(_K)
    ref = B.copy()
    B *= 2.0
    assert np.array_equal(rs.bias_basis(_K), ref)


def test_per_bias_caches_are_bounded(rsd_model, rsd_plin):
    """A chain visits a new bias every step and revisits none, so these hold nothing
    reusable. Unbounded, they retained hundreds of megabytes over a real run."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    for i in range(3 * _BIAS_CACHE_MAX):
        zs.multipoles(_K, (0,), b1u=0.1 * i, b2u=0.3, b3u=-0.1)
    m = zs.model
    assert len(m.__dict__.get("_chrows", {})) <= _BIAS_CACHE_MAX


# ---------------------------------------------------------------- parallelism
def test_one_instance_is_safe_across_threads(rsd_plin, rsd_model):
    """The engine is mutable and several stages install a different power on it. Two
    threads interleaving those windows returned values wrong by tens of per cent."""
    clean = {b: RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
             .multipoles(_K, (0,), b1u=b, b2u=0.3, b3u=-0.1)[0]
             for b in (0.2, 0.5, 0.9, 1.4)}
    shared = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    got = {}

    def work(b):
        got[b] = shared.multipoles(_K, (0,), b1u=b, b2u=0.3, b3u=-0.1)[0]

    threads = [threading.Thread(target=work, args=(b,)) for b in clean]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for b in clean:
        assert np.allclose(got[b], clean[b], rtol=1e-12)


# ---------------------------------------------------------------- closed-form nuisances
def test_cross_needs_its_own_shot_design(rsd_model, rsd_plin):
    """The cross self-pair term is damped along the line of sight, so it reaches every
    even multipole. Profiling it with the white auto column does not raise; it returned
    b3u = -19 for a truth of -0.1."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    ells = (0, 2)
    b1u, b2u, b3u, N = 0.8, 0.3, -0.1, 3000.0
    basis = zs.cross_bias_basis(_K, ells)
    data = zs.cross_multipoles(_K, ells, b1u=b1u, b2u=b2u, b3u=b3u, N=N)
    dv = np.concatenate([data[l] for l in ells])
    cinv = np.diag(1.0 / (1e-3 * np.abs(dv)) ** 2)

    shot = zs.cross_shot_multipoles(_K, ells, N=1.0)
    chi2, b3u_hat, N_hat = profile_bias_chi2(basis, dv, cinv, ells, b1u, b2u,
                                             shot_design=shot)
    assert chi2 == pytest.approx(0.0, abs=1e-6)
    assert b3u_hat == pytest.approx(b3u, rel=1e-6)
    assert N_hat == pytest.approx(N, rel=1e-9)

    # Omitting it is now refused rather than answered. The basis knows which it is.
    with pytest.raises(ValueError, match="cross basis"):
        profile_bias_chi2(basis, dv, cinv, ells, b1u, b2u)


def test_auto_keeps_the_white_default(rsd_model, rsd_plin):
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    ells = (0, 2)
    b1u, b2u, b3u, N = 0.8, 0.3, -0.1, 3000.0
    basis = zs.bias_basis(_K, ells)
    data = zs.multipoles(_K, ells, b1u=b1u, b2u=b2u, b3u=b3u, N=N)
    dv = np.concatenate([data[l] for l in ells])
    cinv = np.diag(1.0 / (1e-3 * np.abs(dv)) ** 2)
    chi2, b3u_hat, N_hat = profile_bias_chi2(basis, dv, cinv, ells, b1u, b2u)
    assert chi2 == pytest.approx(0.0, abs=1e-6)
    assert b3u_hat == pytest.approx(b3u, rel=1e-6)
    assert N_hat == pytest.approx(N, rel=1e-9)
