"""The analysis layer ported from v1: AP dilation, 2PCF transforms, no-wiggle."""
import numpy as np
import pytest

from ulptkit import NoWigglePower, k_fast, pk2xi, xi_multipoles
from ulptkit.analysis import APDilation, alpha_from_distances, apply_ap


def _toy_multipoles(k):
    return {0: 1.0e4 * (k / 0.1) ** -1.5,
            2: 3.0e3 * (k / 0.1) ** -1.4,
            4: 5.0e2 * (k / 0.1) ** -1.3}


def test_ap_is_the_identity_at_unit_alpha():
    """alpha_perp = alpha_par = 1 must return the input exactly.

    The reference has to be the same cubic-in-log-k interpolation the module uses; a
    linear ``np.interp`` reference makes this look like a 1e-4 transform when the
    transform is in fact exact to 1e-9.
    """
    from scipy.interpolate import CubicSpline

    k = np.geomspace(1e-3, 5.0, 600)
    P = _toy_multipoles(k)
    kout = np.geomspace(0.02, 0.3, 20)
    got = apply_ap(k, P, kout, 1.0, 1.0)
    for ell in (0, 2, 4):
        ref = CubicSpline(np.log(k), P[ell])(np.log(kout))
        assert np.max(np.abs(got[ell] / ref - 1.0)) < 1e-8


def test_ap_dilation_matches_the_one_shot_call():
    """The cached class and the function are the same transform, not two of them."""
    k = np.geomspace(1e-3, 5.0, 600)
    P = _toy_multipoles(k)
    kout = np.geomspace(0.02, 0.3, 20)
    once = apply_ap(k, P, kout, 1.02, 0.97)
    cached = APDilation(k, P)(kout, 1.02, 0.97)
    for ell in (0, 2, 4):
        assert np.array_equal(once[ell], cached[ell])


def test_alpha_from_distances():
    assert alpha_from_distances(1.02, 0.98, 1.0, 1.0) == (1.02, 0.98)


def test_pk2xi_rejects_odd_ell_and_short_input():
    k = k_fast()
    with pytest.raises(ValueError):
        pk2xi(k, np.ones_like(k), 1)
    short = np.geomspace(1e-3, 1.0, 100)
    with pytest.raises(ValueError):
        pk2xi(short, np.ones_like(short), 0)


def test_white_shot_noise_does_not_reach_positive_separations(rsd_plin):
    """A constant on the monopole is a delta at the origin, so xi_0(s > 0) is untouched.

    This is why the auto-spectrum N never has to be removed before transforming. The
    real--redshift cross shot noise is a different object and does contribute at s > 0.
    """
    from ulptkit import RedshiftSpaceULPT

    k = k_fast()
    model = RedshiftSpaceULPT(rsd_plin, f=0.5)
    P = model.multipoles(k, (0, 2), b1u=0.9, b2u=0.4, b3u=-0.3)
    s = np.array([30.0, 60.0, 100.0])
    _, xi = xi_multipoles(k, P, s=s)
    P[0] = P[0] + 5000.0
    _, xi_n = xi_multipoles(k, P, s=s)
    assert np.max(np.abs(xi_n[0] - xi[0])) < 1e-8


def test_nowiggle_preserves_the_broadband(rsd_plin):
    """P / P_nw oscillates by a few per cent and returns to one at both ends."""
    nw = NoWigglePower(rsd_plin)
    k = np.geomspace(0.02, 0.4, 200)
    ratio = rsd_plin(k) / nw(k)
    assert 0.90 < ratio.min() < 1.0 and 1.0 < ratio.max() < 1.10
    for edge in (1e-3, 10.0):
        e = np.array([edge])
        assert abs((rsd_plin(e) / nw(e))[0] - 1.0) < 1e-3


def test_nowiggle_window_dependence_is_bounded(rsd_plin):
    """The split is a definition: changing the window moves P_nw by up to ~2 per cent.

    Pinned so that the docstring's number stays true, and so that a future change which
    made the split *more* window dependent would be caught. Do not read this as an
    accuracy: fix one window and keep it.
    """
    k = np.geomspace(1e-3, 1.0, 300)
    wide = NoWigglePower(rsd_plin)
    narrow = NoWigglePower(rsd_plin, r_lo=80.0, r_hi=170.0)
    assert np.max(np.abs(wide(k) / narrow(k) - 1.0)) < 0.03


def test_template_model_reproduces_the_direct_call_at_unit_alpha(rsd_plin):
    """The template is the same model, precomputed -- not an approximation to it.

    At alpha = 1 the dilation is a resampling of the basis, so the only difference from a
    direct evaluation is the k spline between the model grid and the data grid. Tabulated
    on the dense grid the CF term is exact at the nodes and only the convolution term,
    already smooth, is re-splined, so the two routes agree to 3e-9 (measured); on the
    75-point ``k_fast()`` the CF term goes through the sparse spline it is otherwise
    spared, and the agreement degrades to 1e-4. A linear spline in k would cost 6e-4 on
    a grid running from 1e-4 to 1e2, which is why ``APDilation`` splines in ln k.
    """
    from ulptkit import RedshiftSpaceULPT, k_dense
    from ulptkit.analysis import TemplateModel

    kd = np.geomspace(0.02, 0.25, 18)
    b1u, b2u, b3u, N = 0.9, 0.4, -0.3, 2000.0
    tm = TemplateModel(rsd_plin, 0.5, k_dense(), ells=(0, 2))
    got = tm.model(kd, b1u=b1u, b2u=b2u, b3u=b3u, N=N)
    ref = RedshiftSpaceULPT(rsd_plin, f=0.5).multipoles(kd, (0, 2), b1u=b1u, b2u=b2u,
                                                        b3u=b3u, N=N)
    for ell in (0, 2):
        assert np.max(np.abs(got[ell] / ref[ell] - 1.0)) < 1e-8


def test_stack_multipoles_layout_is_the_fit_ells_order(rsd_plin):
    """The data vector is concatenated in fit_ells order, and that order is the contract.

    Nothing downstream can detect a swapped layout after the fact: the shapes match either
    way and the chi^2 comes back finite. Build the vector with this helper and the
    convention holds by construction."""
    from ulptkit import k_fast
    from ulptkit.analysis import TemplateModel, stack_multipoles

    kd = np.geomspace(0.02, 0.25, 18)
    tm = TemplateModel(rsd_plin, 0.5, k_fast(), ells=(0, 2))
    P = tm.model(kd, b1u=0.9, b2u=0.4, b3u=-0.3, N=2000.0)
    vec = stack_multipoles(P, (0, 2))
    assert vec.shape == (2 * kd.size,)
    assert np.array_equal(vec[:kd.size], P[0])
    assert np.array_equal(vec[kd.size:], P[2])
    # The reversed request gives the reversed layout, not a reordered one.
    assert np.array_equal(stack_multipoles(P, (2, 0))[:kd.size], P[2])


def test_ap_refuses_to_leave_the_tabulated_grid(rsd_plin, rsd_ref):
    """AP dilation raises rather than clamping k', as interp_kout and LinearPower do.

    Clamping is silent, and it is not small: tabulating the template on the fit window and
    dilating by alpha = (1.05, 0.95) moves the quadrupole 31 per cent once 2.5 per cent of
    the (k, mu) nodes leave the grid.
    """
    import pytest

    from ulptkit import k_fast
    from ulptkit.analysis import TemplateModel

    f = float(rsd_ref["f"])
    ells = (0, 2, 4)
    window = np.geomspace(0.02, 0.25, 40)
    narrow = TemplateModel(rsd_plin, f, window, ells)
    with pytest.raises(ValueError, match="outside the tabulated range"):
        narrow.ap_basis(window, 1.05, 0.95)

    # The documented remedy: tabulate wide, and the same call goes through.
    wide = TemplateModel(rsd_plin, f, k_fast(), ells)
    out = wide.ap_basis(window, 1.05, 0.95)
    assert set(out) == set(ells)
    assert np.all(np.isfinite(out[0]))
