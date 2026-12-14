"""Bias sector: eight-monomial basis vs direct evaluation, and the analytic
elimination of the linear nuisances (b3u, N)."""
import numpy as np
import pytest

from ulptkit.ulpt.bias import (combine_rsd, rsd_bias_basis, rsd_monomials,
                               RSD_MONOMIALS, _PROBES, _probe_inverse)
from ulptkit.analysis.linear_nuisance import (bias_linear_design, gaussian_marginal_chi2,
                                              marginal_bias_chi2, profile_bias_chi2,
                                              profile_linear_chi2)

K_TEST = np.geomspace(0.02, 0.4, 10)
BIAS_PT = (0.7, -0.4, 0.6)


def test_probe_inverse_exact():
    """The probe-monomial matrix times its Fraction inverse is the identity."""
    M = np.array([rsd_monomials(*p) for p in _PROBES])
    inv = np.array(_probe_inverse())
    assert np.max(np.abs(inv @ M - np.eye(8))) < 1e-13


@pytest.fixture(scope="module")
def basis(rsd_model):
    return rsd_bias_basis(rsd_model, K_TEST, (0, 2, 4))


def test_basis_matches_direct(rsd_model, basis):
    """Basis contraction reproduces the direct assembly at a non-probe bias point."""
    b1u, b2u, b3u = BIAS_PT
    direct = rsd_model.multipoles(K_TEST, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u)
    fast = combine_rsd(basis, b1u, b2u, b3u)
    for ell in (0, 2, 4):
        sc = np.max(np.abs(direct[ell]))
        assert np.max(np.abs(fast[ell] - direct[ell])) < 1e-10 * sc, ell


def test_shot_on_monopole_only(basis):
    a = combine_rsd(basis, *BIAS_PT, N=1234.5)
    b = combine_rsd(basis, *BIAS_PT)
    assert np.allclose(a[0] - b[0], 1234.5)
    assert np.allclose(a[2], b[2]) and np.allclose(a[4], b[4])


def test_profile_recovers_linear_nuisances(basis):
    """Synthetic data at known (b3u, N): the 2x2 profile solve recovers them exactly
    and reaches chi^2 = 0."""
    b1u, b2u = BIAS_PT[0], BIAS_PT[1]
    b3u_true, N_true = 0.45, 800.0
    data = combine_rsd(basis, b1u, b2u, b3u_true, N=N_true)
    vec = np.concatenate([data[ell] for ell in (0, 2, 4)])
    cinv = np.diag(1.0 / (0.01 * np.abs(vec) + 1.0) ** 2)
    chi2, b3u_hat, N_hat = profile_bias_chi2(basis, vec, cinv, (0, 2, 4), b1u, b2u)
    assert abs(chi2) < 1e-10
    assert abs(b3u_hat - b3u_true) < 1e-8
    assert abs(N_hat - N_true) < 1e-4


def test_marginal_equals_profile_plus_occam(basis):
    """With flat priors the marginal chi^2 differs from the profiled one exactly by
    the ln|F| Occam term."""
    b1u, b2u = 0.2, 0.1
    data = combine_rsd(basis, *BIAS_PT, N=300.0)
    vec = np.concatenate([data[ell] for ell in (0, 2, 4)])
    cinv = np.diag(1.0 / (0.01 * np.abs(vec) + 1.0) ** 2)
    m0, T = bias_linear_design(basis, (0, 2, 4), b1u, b2u)
    chi2_prof, _theta = profile_linear_chi2(vec - m0, cinv, T)
    F = T.T @ cinv @ T
    _, logdet = np.linalg.slogdet(F)
    chi2_marg = marginal_bias_chi2(basis, vec, cinv, (0, 2, 4), b1u, b2u)
    assert abs(chi2_marg - (chi2_prof + logdet)) < 1e-8


def test_design_matches_finite_difference(basis):
    """The (b3u, N) design columns equal finite differences of the full model."""
    b1u, b2u = BIAS_PT[0], BIAS_PT[1]
    m0, T = bias_linear_design(basis, (0, 2, 4), b1u, b2u)
    eps = 1.0
    plus = combine_rsd(basis, b1u, b2u, eps)
    base = combine_rsd(basis, b1u, b2u, 0.0)
    col = np.concatenate([(plus[ell] - base[ell]) / eps for ell in (0, 2, 4)])
    assert np.max(np.abs(col - T[:, 0])) < 1e-9 * max(1.0, np.max(np.abs(col)))
    base_vec = np.concatenate([base[ell] for ell in (0, 2, 4)])
    assert np.max(np.abs(m0 - base_vec)) < 1e-9 * np.max(np.abs(base_vec))


def test_affine_auto_to_cross_identity(rsd_model):
    """The redshift-space auto is exactly quadratic in b = (b1u, b2u, b3u), so the
    tracer-matter cross follows from the auto without new machinery:

        P_gm = P_mm + (1/4)[P_gg(b) - P_gg(-b)],   -b: b1 -> 2-b1, b2u,b3u -> -b2u,-b3u

    which in terms of the eight auto rows is
        R_1 + (1/2)R_b1 + b1 (R_b1^2 + (1/2)R_b1)
        + (1/2) b2u (R_b2u + R_b1b2u) + (1/2) b3u (R_b3u + R_b1b3u).

    This is the exact replacement for the real-space row-halving rule, which is NOT
    valid at f != 0 (already at tree level: P_hm = (b1+f mu^2)K_1 P != b1 P_mm). The
    two routes agreeing pins the quadratic-in-b structure of the whole assembly.
    """
    kv = np.geomspace(0.02, 0.3, 6)
    B = rsd_bias_basis(rsd_model, kv)
    idx = {n: i for i, n in enumerate(RSD_MONOMIALS)}
    b1u, b2u, b3u = BIAS_PT
    b1 = 1.0 + b1u

    Pp = combine_rsd(B, b1u, b2u, b3u)
    Pm = combine_rsd(B, -b1u, -b2u, -b3u)
    Pmm = combine_rsd(B, 0.0, 0.0, 0.0)

    for ell in (0, 2, 4):
        R = {n: B[ell][idx[n]] for n in RSD_MONOMIALS}
        affine = Pmm[ell] + 0.25 * (Pp[ell] - Pm[ell])
        rows = (R["1"] + 0.5 * R["b1"] + b1 * (R["b1^2"] + 0.5 * R["b1"])
                + 0.5 * b2u * (R["b2u"] + R["b1*b2u"])
                + 0.5 * b3u * (R["b3u"] + R["b1*b3u"]))
        sc = np.max(np.abs(affine))
        assert np.max(np.abs(affine - rows)) / sc < 1e-13, f"ell={ell}"
        # the rows naive halving would drop are not small in redshift space
        assert np.max(np.abs(R["1"])) / sc > 1e-3, f"constant row empty at ell={ell}"


# ----------------------------------------------------------------------
# The constant-monomial (pure-RSD) sector.
#
# At b1u = -1, b2u = b3u = 0 the source degenerates to Y_s = delta_Js - delta_J: the
# linear leg is B_1 = f mu^2, the second-order kernel is J_2^s - J_2, and the real-leg
# third-order operator drops. This sector is the ONLY one with no f = 0 anchor -- every
# other check either sits at f = 0 or is proportional to a bias parameter -- so a bug
# proportional to b1 is invisible everywhere else and visible here. Note b1u = -1 is
# outside the probe set {0, 1, 2}, so the comparison is a genuine extrapolation of the
# monomial fit to the point where the constant row IS the whole answer.
# ----------------------------------------------------------------------
def test_constant_monomial_tree_is_pure_velocity():
    """At b1 = 0 the Kaiser tree is the projection of f^2 mu^4 P_lin."""
    from ulptkit.ulpt.assembly import spt_tree_multipoles
    from ulptkit.ulpt.spt_coeffs import a_ln
    import numpy as np
    k = np.geomspace(0.02, 0.3, 6)
    P = k ** -1.5
    for f in (0.5, 0.73):
        tr = spt_tree_multipoles(k, P, (0, 2, 4), f=f, b1=0.0)
        for ell in (0, 2, 4):
            assert np.allclose(tr[ell], f ** 2 * float(a_ln(ell, 2)) * P, rtol=0, atol=0)


def test_constant_monomial_row_isolated(rsd_model):
    """Direct evaluation at b = (-1, 0, 0) must equal the constant basis row alone."""
    kv = np.geomspace(0.02, 0.3, 6)
    B = rsd_bias_basis(rsd_model, kv)
    idx = {n: i for i, n in enumerate(RSD_MONOMIALS)}
    direct = rsd_model.multipoles(kv, (0, 2, 4), b1u=-1.0, b2u=0.0, b3u=0.0)
    for ell in (0, 2, 4):
        row = B[ell][idx["1"]]
        sc = np.max(np.abs(B[ell]))
        assert np.max(np.abs(direct[ell] - row)) < 1e-12 * sc, f"ell={ell}"
        # the sector must have teeth: it is the whole hexadecapole at this bias point
        assert np.max(np.abs(row)) > 1e-2 * sc, f"constant row empty at ell={ell}"


def test_constant_monomial_vanishes_at_f0(rsd_model_f0):
    """At f = 0 the same bias point kills the source outright (B_1 = 0,
    J_2^{s,b} = J_2 - J_2 = 0, J_3^b = 0), so every multipole must be identically zero.
    All rows have to conspire for this."""
    kv = np.geomspace(0.02, 0.3, 6)
    z = rsd_model_f0.multipoles(kv, (0, 2, 4), b1u=-1.0, b2u=0.0, b3u=0.0)
    ref = rsd_model_f0.multipoles(kv, (0, 2, 4), b1u=0.0)
    sc = np.max(np.abs(ref[0]))
    for ell in (0, 2, 4):
        assert np.max(np.abs(z[ell])) < 1e-13 * sc, f"ell={ell}"


def test_public_wrapper_accepted_by_basis_helpers(rsd_plin, rsd_ref):
    """rsd_bias_basis / rsd_cross_bias_basis are exported in __all__, so they must accept
    the public RedshiftSpaceULPT as well as the internal RSDMultipoles: the helpers drive
    the assembly directly (probe biases, the cross flag), which the wrapper's convenience
    API does not expose."""
    from ulptkit import RedshiftSpaceULPT, rsd_bias_basis, rsd_cross_bias_basis
    from ulptkit.ulpt.assembly import RSDMultipoles
    kv = np.geomspace(0.03, 0.2, 4)
    f, cc = float(rsd_ref["f"]), int(rsd_ref["conv_order"])
    pub = RedshiftSpaceULPT(rsd_plin, f, conv_order=cc)
    raw = RSDMultipoles(rsd_plin, f, conv_order=cc)
    for helper in (rsd_bias_basis, rsd_cross_bias_basis):
        a, b = helper(pub, kv), helper(raw, kv)
        for ell in a:
            assert np.allclose(a[ell], b[ell], rtol=0, atol=0), helper.__name__


def test_multipoles_many_matches_pointwise(rsd_model):
    """The batched multi-bias assembly is the pointwise one, term for term.

    ``multipoles_many`` shares the angular tables, the L functions and the weight
    k^e L_{ll'}(k, r) across bias points and batches their backward transforms; the
    arithmetic per point is unchanged, so the two paths must agree bit for bit.
    """
    kv = np.geomspace(0.02, 0.3, 12)
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 1.0)]
    many = rsd_model.multipoles_many(kv, (0, 2, 4), points)
    for (b1u, b2u, b3u), got in zip(points, many):
        one = rsd_model.multipoles(kv, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u)
        for ell in (0, 2, 4):
            np.testing.assert_array_equal(got[ell], one[ell])


def test_gaussian_priors_enter_as_a_precision(basis):
    """The prior branches of the two closed-form helpers, which had no test.

    A Gaussian prior N(0, sig^2) on a linear parameter adds 1/sig^2 to that diagonal of
    F. Three things follow and are checked here: a tight prior pulls the profiled value
    toward zero, sig -> infinity reproduces the flat result, and the marginal chi^2 picks
    up the prior through ln|F| rather than ignoring it.
    """
    b1u, b2u = BIAS_PT[0], BIAS_PT[1]
    b3u_true, N_true = 0.45, 800.0
    data = combine_rsd(basis, b1u, b2u, b3u_true, N=N_true)
    vec = np.concatenate([data[ell] for ell in (0, 2, 4)])
    cinv = np.diag(1.0 / (0.05 * np.abs(vec) + 1.0) ** 2)
    m0, T = bias_linear_design(basis, (0, 2, 4), b1u, b2u)
    r = vec - m0

    # A tight prior on b3u shrinks it; a loose one leaves it alone.
    _, th_flat = profile_linear_chi2(r, cinv, T)
    _, th_tight = profile_linear_chi2(r, cinv, T, np.diag([1e6, 0.0]))
    _, th_loose = profile_linear_chi2(r, cinv, T, np.diag([1e-12, 0.0]))
    assert abs(th_flat[0] - b3u_true) < 1e-8
    assert abs(th_tight[0]) < 0.1 * abs(b3u_true)
    assert abs(th_loose[0] - th_flat[0]) < 1e-6

    # marginal_bias_chi2 routes b3u_sig and N_sig into that same precision.
    got = marginal_bias_chi2(basis, vec, cinv, (0, 2, 4), b1u, b2u,
                             b3u_sig=2.0, N_sig=500.0)
    want = gaussian_marginal_chi2(r, cinv, T, np.diag([1.0 / 4.0, 1.0 / 500.0 ** 2]))
    assert abs(got - want) < 1e-9

    # A prior can only add information, so ln|F| and hence the marginal chi^2 grows.
    flat = marginal_bias_chi2(basis, vec, cinv, (0, 2, 4), b1u, b2u)
    assert got > flat
