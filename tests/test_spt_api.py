"""The public one-loop SPT accessors.

``RedshiftSpaceULPT.spt_multipoles`` (and, at f = 0, ``RealSpaceULPT.P_matter_spt`` /
``P_auto_spt`` / ``P_cross_spt``) return the one-loop SPT as P_J + P_DM (Sec II F of the paper,
eq:SPT_ULPT): the production source multipoles plus the one-loop displacement-mapping
term of ``ulpt/dm_term``. What has to hold is that the sum is built from exactly those
two objects, that it agrees with the independent kernel route (tree + P22 + P13 of
``ulpt/spt.py``, and the real-space closed forms of ``ulpt/matched``) to the closure
floor, that the Lagrangian-in / Eulerian-inside bias conversion matches the rest of the
public surface, and that it inherits the never-extrapolate rule. The physics of the SPT
limit itself is pinned by ``test_oneloop_limit``.

Closure floor. The two routes share only the linear power and the FFTLog engine; the
observed agreement is <= 2.1e-5 of max|P_ell| over k in [0.01, 0.5] for f in {0, 0.5,
0.8}, auto and cross, biased and unbiased, the hexadecapole at
f = 0.8 with bias being the worst. The floor is the finite p range of the grid, as for
``test_closure``.
"""
import numpy as np
import pytest

from ulptkit import LinearPower, RealSpaceULPT, RedshiftSpaceULPT
from ulptkit.core.grids import interp_kout
from ulptkit.ulpt.matched import p13_spt, p22_spt
from ulptkit.ulpt.assembly import (spt_p13_multipoles, spt_p22_multipoles,
                                  spt_tree_multipoles)
from ulptkit.ulpt.dm_term import dm_multipoles

_K = np.geomspace(0.03, 0.25, 6)


_SPT_FLOOR = 5e-5   # closure floor of the P_J + P_DM sum against the kernel route


def test_real_spt_matches_the_closed_form_routines(plin):
    """Two routes to the one-loop matter SPT must agree to the closure floor.

    ``P_matter_spt`` is P_J + P_DM through the redshift-space assembly at f = 0;
    ``p22_spt`` and ``p13_spt`` are the real-space closed forms of ``ulpt.matched``. They
    share the linear power and the transforms and nothing else.
    """
    m = RealSpaceULPT(plin)
    want = interp_kout(m.kg, m.P + p22_spt(m.eng) + p13_spt(m.kg, m.P), _K)
    got = m.P_matter_spt(_K)
    assert np.max(np.abs(got - want) / np.abs(want)) < _SPT_FLOOR


def test_real_spt_is_the_zero_bias_auto(plin):
    """``P_matter_spt`` is ``P_auto_spt`` at zero bias, bitwise."""
    m = RealSpaceULPT(plin)
    assert np.array_equal(m.P_matter_spt(_K), m.P_auto_spt(_K))


def test_real_spt_parts_keyword_is_gone(plin):
    """The lin / p22 / p13 split of the kernel route has no counterpart in P_J + P_DM."""
    with pytest.raises(TypeError):
        RealSpaceULPT(plin).P_matter_spt(_K, parts=True)


def test_rsd_spt_is_source_plus_dm_term(rsd_model, rsd_plin):
    """``spt_multipoles`` is the production P_Jg,ell plus P_DM,ell, bitwise."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    m, b1u, b2u, b3u = zs.model, 0.9, 0.4, -0.2
    b1 = 1.0 + b1u                     # the public surface is Lagrangian throughout
    for cross, ells in ((False, (0, 2, 4, 6, 8)), (True, (0, 2, 4))):
        legs = (0.0, m.f) if cross else (m.f, m.f)
        PJ = m._component_src(legs).PJg_multipoles(b1, b2u, b3u, ells=ells)
        dm = dm_multipoles(m.eng, m.src, ells, f=m.f, b1=b1, cross=cross)
        got = zs.spt_multipoles(_K, ells, b1u=b1u, b2u=b2u, b3u=b3u, cross=cross)
        for ell in ells:
            assert np.array_equal(got[ell], interp_kout(m.kg, PJ[ell] + dm[ell], _K))


@pytest.mark.parametrize("cross", [False, True])
def test_rsd_spt_matches_the_kernel_route(rsd_model, rsd_plin, cross):
    """P_J + P_DM against tree + P22 + P13 from the redshift-space kernels, to the closure
    floor: this is the identity of eq:SPT_ULPT held between two independent
    implementations."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    m, b1u, b2u, b3u = zs.model, 0.9, 0.4, -0.2
    b1 = 1.0 + b1u
    ells = (0, 2) if cross else (0, 2, 4)
    tree = spt_tree_multipoles(m.kg, m.P, ells, f=m.f, b1=b1, cross=cross)
    p22 = spt_p22_multipoles(m.eng, ells, f=m.f, b1=b1, b2u=b2u, cross=cross)
    p13 = spt_p13_multipoles(m.kg, m.P, ells, f=m.f, b1=b1, b3u=b3u, cross=cross,
                             sigma_bar=m.src.sigma_bar if cross else None)
    got = zs.spt_multipoles(_K, ells, b1u=b1u, b2u=b2u, b3u=b3u, cross=cross)
    for ell in ells:
        want = interp_kout(m.kg, tree[ell] + p22[ell] + p13[ell], _K)
        assert np.max(np.abs(got[ell] - want)) < _SPT_FLOOR * np.max(np.abs(want))


def test_spt_output_never_calls_the_kernel_route(rsd_model, rsd_plin, monkeypatch):
    """The public SPT output is P_J + P_DM by construction: it must not execute any
    kernel-route function of ``ulpt.spt`` (those stay as the test reference only)."""
    from ulptkit.ulpt import spt as _spt

    def boom(name):
        def _raise(*a, **k):
            raise AssertionError(f"spt_multipoles called ulpt.spt.{name}")
        return _raise

    for name in ("spt_tree_multipoles", "spt_p22_multipoles",
                 "spt_p13_multipoles", "source_multipoles"):
        monkeypatch.setattr(_spt, name, boom(name))
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    zs.spt_multipoles(_K, (0, 2, 4), b1u=0.9, b2u=0.4, b3u=-0.2)
    zs.spt_multipoles(_K, (0, 2), b1u=0.9, cross=True)
    RealSpaceULPT(rsd_plin).P_auto_spt(_K, b1u=0.9, b2u=0.4, b3u=-0.2)


def test_rsd_spt_matter_is_the_zero_bias_case(rsd_model, rsd_plin):
    """Matter is spt_multipoles at zero bias; there is no separate matter accessor."""
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    a = zs.spt_multipoles(_K, (0, 2, 4))
    b = zs.spt_multipoles(_K, (0, 2, 4), b1u=0.0, b2u=0.0, b3u=0.0)
    for ell in (0, 2, 4):
        assert np.array_equal(a[ell], b[ell])


def test_rsd_spt_tree_limit_is_kaiser(rsd_plin):
    """At vanishing linear amplitude the loop terms drop and P0 -> (b1 + f/3)^2 P_lin."""
    lin = LinearPower(rsd_plin.k, 1e-8 * rsd_plin.P)
    f, b1u = 0.5, 1.0
    got = RedshiftSpaceULPT(lin, f=f).spt_multipoles(_K, (0,), b1u=b1u)[0]
    b1 = 1.0 + b1u
    want = (b1 ** 2 + 2.0 * b1 * f / 3.0 + f ** 2 / 5.0) * lin(_K)
    assert np.allclose(got, want, rtol=1e-6)


def test_rsd_spt_rejects_multipoles_it_does_not_carry(rsd_model, rsd_plin):
    zs = RedshiftSpaceULPT(rsd_plin, f=rsd_model.f)
    zs.spt_multipoles(_K, (6,))                       # auto carries l = 6 and 8
    with pytest.raises(ValueError, match="one-loop SPT multipoles are available"):
        zs.spt_multipoles(_K, (6,), cross=True)       # the cross set stops at 4


def test_spt_never_extrapolates(rsd_model, rsd_plin, plin):
    far = np.array([1e3])
    with pytest.raises(ValueError):
        RealSpaceULPT(plin).P_matter_spt(far)
    with pytest.raises(ValueError):
        RedshiftSpaceULPT(rsd_plin, f=rsd_model.f).spt_multipoles(far, (0,))
