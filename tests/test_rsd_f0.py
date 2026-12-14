"""f = 0 limit: the redshift-space assembly reduces to the real-space model.

``RealSpaceULPT`` is the f = 0 view of ``RedshiftSpaceULPT``, so a redshift-space model
built with f = 0 must agree with it, and the SPT-matched source monopole at f = 0 must
equal the real-space matched P_J with vanishing higher multipoles.
"""
import numpy as np
import pytest


def _relmax(a, b, scale=None):
    s = np.max(np.abs(b)) if scale is None else scale
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) / s


def test_source_multipoles_f0_match_real_space(rsd_model_f0, rsd_plin):
    """The f = 0 SPT-matched source monopole equals the real-space matched P_J, and
    the higher multipoles vanish."""
    from ulptkit.ulpt.matched import source_power_matched
    from ulptkit.ulpt.assembly import source_multipoles
    m = rsd_model_f0
    PJ = source_multipoles(m.eng, m.src, f=0.0, b1=1.0, b2u=0.0, b3u=0.0)
    ref = source_power_matched(m.eng, m.src)
    band = (m.kg > 1e-3) & (m.kg < 10.0)
    assert _relmax(PJ[0][band], ref[band]) < 1e-10
    for l2 in (2, 4, 6, 8):
        assert np.max(np.abs(PJ[l2])) < 1e-10 * np.max(np.abs(ref))


def test_full_assembly_f0_matches_real_space(rsd_model_f0, rsd_plin):
    """A redshift-space model built with f = 0 reproduces the real-space class on the
    evaluation grid: monopole agrees, higher multipoles vanish."""
    from ulptkit import RealSpaceULPT, k_fast
    m = rsd_model_f0
    kf = k_fast()
    k = kf[(kf >= 0.01) & (kf <= 0.6)]
    P = m.multipoles(k, (0, 2, 4), b1u=1.0, b2u=0.5, b3u=0.3)
    rs = RealSpaceULPT(rsd_plin)
    ref = rs.P_auto(k, b1u=1.0, b2u=0.5, b3u=0.3)
    assert np.max(np.abs(P[0] - ref) / np.abs(ref)) < 2e-4
    assert np.max(np.abs(P[2])) < 1e-10 * np.max(np.abs(P[0]))
    assert np.max(np.abs(P[4])) < 1e-10 * np.max(np.abs(P[0]))
