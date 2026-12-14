"""The one-loop SPT limit of the resummed spectrum, by amplitude scaling.

This is the implementation counterpart of source stage 0, check items 4 and 6: the
claim that the displacement-mapping factor against this one-loop source is free of
double counting and returns one-loop SPT when re-expanded. Neither cross-check program
audits that claim, and until now nothing tested it either; the only recovery test in the
suite was the tree-level Kaiser limit, with the loop and the exponent switched off.

The test needs no internal knob. Scaling the linear power, P_lin -> A P_lin, orders the
two spectra by construction:

    P_SPT(A)  = A P_lin + A^2 (P_22 + P_13),
    P_ULPT(A) = P_SPT(A) + sum_{n>=2} P_DM^(n-loop),   the sum starting at O(A^3),

so the difference must vanish as A^3. If the exponential regenerated something the
source subtraction had already removed, or removed something it never generated, an
O(A^2) piece would survive and the difference would scale as A^2 instead.

The cancellation is not trivial: at O(A^2) the assembly receives contributions from the
convolution-free part (through -A k^2 sigmabar^2 times the linear source), from the
n = 0 convolution term, and from the n = 1 term, and all three have to combine into
exactly the DM term that was subtracted. The n = 1 term carries
[-2 k^2 sigma_2^2 L_2] x xi^tree, which is one-loop order, so truncating the series at
n_max = 0 must break the limit -- and the control below asserts that it does, which is
what makes the test non-vacuous.
"""
import numpy as np
import pytest

from ulptkit.core.grids import interp_kout
from ulptkit.ulpt.assembly import (SOURCE_L2, SOURCE_L2_CROSS, RSDMultipoles,
                                  spt_p13_multipoles, spt_p22_multipoles,
                                  spt_tree_multipoles)

_KTEST = np.geomspace(0.03, 0.25, 8)
_AMPS = (0.05, 0.1, 0.2)


def _spt_multipoles(m, ells, b1, b2u, b3u, cross):
    """One-loop SPT multipoles: tree + P22 + P13, on the model's dense grid."""
    l2s = SOURCE_L2_CROSS if cross else SOURCE_L2
    tree = spt_tree_multipoles(m.kg, m.P, l2s, f=m.f, b1=b1, cross=cross)
    p22 = spt_p22_multipoles(m.eng, l2s, f=m.f, b1=b1, b2u=b2u, cross=cross)
    p13 = spt_p13_multipoles(m.kg, m.P, l2s, f=m.f, b1=b1, b3u=b3u, cross=cross,
                             sigma_bar=m.src.sigma_bar if cross else None)
    return {l: tree[l] + p22[l] + p13[l] for l in ells}


def _difference_scaling(plin, f, bias, *, cross=False, conv_order=3, ells=(0, 2, 4)):
    """d ln |P_ULPT - P_SPT| / d ln A, fitted over the amplitudes of _AMPS."""
    b1u, b2u, b3u = bias
    worst = []
    for A in _AMPS:
        m = RSDMultipoles((plin.k, A * plin.P), f, conv_order=conv_order)
        pu = m.multipoles(_KTEST, ells, b1u=b1u, b2u=b2u, b3u=b3u, cross=cross)
        ref = _spt_multipoles(m, ells, 1.0 + b1u, b2u, b3u, cross)
        worst.append(max(np.max(np.abs(pu[l] - interp_kout(m.kg, ref[l], _KTEST)))
                         for l in ells))
    return float(np.polyfit(np.log(_AMPS), np.log(worst), 1)[0])


@pytest.mark.parametrize("tag,f,bias,cross,ells", [
    ("real-space matter", 0.0, (0.0, 0.0, 0.0), False, (0,)),
    ("real-space biased", 0.0, (0.9, 0.4, -0.3), False, (0,)),
    ("redshift-space matter", 0.5, (0.0, 0.0, 0.0), False, (0, 2, 4)),
    ("redshift-space biased", 0.5, (0.9, 0.4, -0.3), False, (0, 2, 4)),
    ("real-redshift cross", 0.5, (0.9, 0.4, -0.3), True, (0, 2)),
])
def test_difference_from_spt_is_two_loop(rsd_plin, tag, f, bias, cross, ells):
    """P_ULPT - P_SPT vanishes as A^3, i.e. the one-loop limit is exact.

    An A^2 residue would mean double counting (or a missing piece) between the
    exponential and the source subtraction.
    """
    slope = _difference_scaling(rsd_plin, f, bias, cross=cross, ells=ells)
    assert slope > 2.7, f"{tag}: difference scales as A^{slope:.2f}, not A^3"


def test_one_loop_limit_needs_n_max_at_least_one(rsd_plin):
    """The control: truncating the convolution series at n_max = 0 breaks the limit.

    Without it the test above would pass on a pipeline that never exercised the
    cancellation, since a spectrum that simply returned P_SPT would also show no A^2
    residue. Here the A^2 piece is restored by removing the n = 1 term, and the slope
    must drop accordingly.
    """
    slope = _difference_scaling(rsd_plin, 0.5, (0.0, 0.0, 0.0), conv_order=0)
    assert slope < 2.5, f"n_max = 0 still gives A^{slope:.2f}: the control is vacuous"


def test_the_missing_piece_at_n_max_zero_is_the_n_equal_one_term(rsd_plin):
    """What n_max = 0 loses is exactly the n = 1 term, at one-loop order.

    The source subtraction removes the whole one-loop mapping term, built from the full
    linear exponent A_1 = A_0 + B with A_0 the isotropic part and B the quadrupolar one.
    An assembly that keeps e^{A_0} but drops the series at n = 0 puts back only the A_0
    share, so its deficit against one-loop SPT must be exactly -F_k[B xi_1], which is the
    n = 1 term evaluated on the tree source. The identity holds at O(A^2), so the
    relative residual must vanish linearly in A -- a sharper statement than the slope
    test above, and the one the stage-0 audit supplied.
    """
    ells = (0, 2, 4)
    resid = []
    amps = (0.05, 0.1, 0.2)
    for A in amps:
        m0 = RSDMultipoles((rsd_plin.k, A * rsd_plin.P), 0.5, conv_order=0)
        m1 = RSDMultipoles((rsd_plin.k, A * rsd_plin.P), 0.5, conv_order=1)
        p0 = m0.multipoles(_KTEST, ells)
        p1 = m1.multipoles(_KTEST, ells)
        ref = _spt_multipoles(m0, ells, 1.0, 0.0, 0.0, False)
        worst = 0.0
        for l in ells:
            deficit = p0[l] - interp_kout(m0.kg, ref[l], _KTEST)
            n1 = p1[l] - p0[l]
            worst = max(worst, np.max(np.abs(deficit + n1)) / np.max(np.abs(n1)))
        resid.append(worst)
    # linear in A: halving the amplitude must roughly halve the residual
    assert resid[0] < 0.5 * resid[2], f"residual does not vanish with A: {resid}"
    assert resid[0] < 0.4, f"identity already off by {resid[0]:.2f} at the smallest A"


def test_real_space_tracer_matter_cross_limit(rsd_plin):
    """The remaining configuration: the real-space tracer-matter cross P_gm.

    This is a different statistic from the real-redshift cross above, and the code path
    is independent: the cross basis is assembled from the halved source rows, not from
    the affine identity (which is a separate test). The one-loop SPT reference is built
    from the SPT auto spectra by the bilinearity of the construction,
    P_gm = P_mm + (1/4)[P_gg(b) - P_gg(-b)], which is a property of any bilinear form in
    a field affine in the bias vector and therefore holds for SPT as well; a broken
    reference would leave an O(A^2) mismatch rather than the A^3 measured here.
    """
    from ulptkit import RealSpaceULPT

    bias = (0.9, 0.4, -0.3)

    def spt_auto(m, b):
        b1u, b2u, b3u = b
        b1 = 1.0 + b1u
        return (spt_tree_multipoles(m.kg, m.P, (0,), f=0.0, b1=b1)[0]
                + spt_p22_multipoles(m.eng, (0,), f=0.0, b1=b1, b2u=b2u)[0]
                + spt_p13_multipoles(m.kg, m.P, (0,), f=0.0, b1=b1, b3u=b3u)[0])

    worst = []
    for A in _AMPS:
        plin = (rsd_plin.k, A * rsd_plin.P)
        rs = RealSpaceULPT(plin, conv_order=3)
        m = RSDMultipoles(plin, 0.0, conv_order=3)
        got = rs.P_cross(_KTEST, b1u=bias[0], b2u=bias[1], b3u=bias[2])
        ref = (spt_auto(m, (0.0, 0.0, 0.0))
               + 0.25 * (spt_auto(m, bias) - spt_auto(m, tuple(-x for x in bias))))
        worst.append(np.max(np.abs(got - interp_kout(m.kg, ref, _KTEST))))
    slope = float(np.polyfit(np.log(_AMPS), np.log(worst), 1)[0])
    assert slope > 2.7, f"tracer-matter cross: difference scales as A^{slope:.2f}"
