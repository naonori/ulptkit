r"""The closure check: multipole-assembled P_J against the SPT-matched route.

    LHS(k) = 4pi int dr r^2 [ ((a) - k^2 U^2/3) j_0 + k D j_1 + (2/3) k^2 U^2 j_2 ]
    RHS(k) = P22_SPT + P13_SPT - P_DM        (tree removed on both sides)

is an identity in k. It exercises every ingredient of the direct source computation
(the loop integrals of (a), the dipole scalars Ucal and Bfrak, the (c) closed form)
against an independent derivation route, so it is the strongest single test of the
real-space core.

Accuracy floor, and where it comes from. The identity is exact, but the two routes
share only the analytic content, not the numerics, and the observed closure sits at the
1e-4 level (median ~1e-4, max ~3e-4 on k in [0.05, 1]). That floor was long attributed
to the loop-spectrum chain. It is not: it is the finite p range of the grid. Replacing
P_lin by a log-Gaussian bump whose support fits inside the grid collapses the closure to
2e-9 (width 0.5) and 5e-8 (width 0.6), and widening the bump brings it back monotonically
-- 4e-7 at 0.8, 1e-5 at 1.0, 5e-2 at 1.4, the last already leaking past the grid edge.
The analytics and the two implementations are therefore exact to nine digits on a
spectrum the grid can hold; what the test measures on a real P_lin is the tail the
convolutions truncate, which is gap (b2) of the coverage note. ``test_closure_is_exact_
for_a_compactly_supported_spectrum`` pins this. Low k is excluded: the one-loop source
crosses zero there and relative deviations diverge harmlessly.
"""
import numpy as np

from ulptkit.ulpt.source import source_power
from ulptkit.ulpt.matched import source_power_matched
from ulptkit.core.grids import interp_kout


def test_closure(model):
    src = model.src
    eng = model.eng
    rhs_dense = source_power_matched(eng, src, tree=False)

    kv = np.geomspace(0.05, 1.0, 40)
    rhs = interp_kout(eng.k, rhs_dense, kv)
    lhs = np.array([
        source_power(k, src.r, *src.multipoles_at_k(k, tree=False)) for k in kv
    ])
    rel = np.abs(lhs / rhs - 1.0)
    # Calibration: the brute-force reference pipeline run on this same P_lin gives
    # worst rel 3.7e-4 on k in [0.05, 1] with the same ~+0.015 absolute offset, so the
    # thresholds below are the honest shared-numerics floor, not a derivation margin.
    fit_band = kv <= 0.8
    assert np.max(rel[fit_band]) < 6e-4, (
        f"closure max rel {np.max(rel[fit_band]):.3e} "
        f"at k={kv[fit_band][np.argmax(rel[fit_band])]:.3f}")
    assert np.max(rel) < 1.5e-3
    assert np.median(rel) < 2e-4


def test_partial_check_b_sector(model):
    """P_J^(1-loop) minus the (a) + (c) transforms equals the pure dipole transform:
    the (b)-sector partial check, complete for D(r). Same shared-numerics floor as the
    full closure."""
    from scipy.special import spherical_jn
    from ulptkit.ulpt.source import logint
    from ulptkit.core.fftlog import FOURPI

    src = model.src
    eng = model.eng
    r = src.r
    rhs_dense = source_power_matched(eng, src, tree=False)
    kv = np.geomspace(0.05, 0.8, 20)
    PJ = interp_kout(eng.k, rhs_dense, kv)
    pJJ = interp_kout(eng.k, src.p22 + src.p13, kv)
    for k, PJk, aJk in zip(kv, PJ, pJJ):
        x = k * r
        c_part = FOURPI * logint(
            r, r * r * (-(k * k / 3.0) * src.U2 * spherical_jn(0, x)
                        + (2.0 / 3.0) * k * k * src.U2 * spherical_jn(2, x)))
        lhs = PJk - aJk - c_part
        rhs = FOURPI * k * logint(r, r * r * src.D * spherical_jn(1, x))
        scale = max(abs(PJk), abs(rhs), 1.0)
        assert abs(lhs - rhs) < 6e-4 * scale



def test_closure_is_exact_for_a_compactly_supported_spectrum():
    """With a spectrum the grid can hold, the closure holds to nine digits.

    This separates the identity from the grid. A log-Gaussian bump at k = 0.1 of width
    0.5 in ln k has no support near either edge, so nothing is truncated and both routes
    integrate the same thing; the residual then measures the analytics and the two
    implementations alone. Widening the bump reintroduces the truncation and the residual
    climbs back, which is what identifies the floor of the test above as a tail effect
    rather than an arithmetic one.
    """
    from ulptkit.core.grids import k_dense
    from ulptkit.core.fftlog import FFTLogEngine
    from ulptkit.ulpt.source import SourceReal
    from ulptkit.ulpt.assembly import source_multipoles

    kg = k_dense()
    kout = np.array([0.05, 0.1, 0.2, 0.4])
    worst = {}
    for width in (0.5, 1.4):
        P = 5e3 * np.exp(-(np.log(kg / 0.1)) ** 2 / (2.0 * width ** 2))
        eng = FFTLogEngine(kg)
        eng.set_power(P)
        src = SourceReal(eng, P)
        got = np.array([source_power(k, src.r, *src.multipoles_at_k(k)) for k in kout])
        ref = interp_kout(kg, source_multipoles(eng, src, f=0.0, b1=1.0, b2u=0.0,
                                                b3u=0.0)[0], kout)
        worst[width] = float(np.max(np.abs(got / ref - 1.0)))
    assert worst[0.5] < 1e-7, f"contained spectrum should close exactly: {worst[0.5]:.2e}"
    assert worst[1.4] > 1e-3, f"leaking spectrum should not: {worst[1.4]:.2e}"
