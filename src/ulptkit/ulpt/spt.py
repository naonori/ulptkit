r"""Kernel-based one-loop SPT multipoles and the SPT-matched source: the validation reference.

NOT on the ULPT production path, and NOT the public SPT output either. The public
one-loop SPT multipoles (Sec II F of the paper) are assembled as
P_J + P_DM (``api.RedshiftSpaceULPT.spt_multipoles``, with P_DM from ``ulpt/dm_term``);
this module keeps the standard kernel route, tree + P22 + P13, as the independent
reference that the tests hold that sum against (tests/test_spt_api.py,
tests/test_oneloop_limit.py, tests/test_components.py). ``assembly.RSDMultipoles``
never calls into it for a production evaluation (pinned bitwise in
tests/test_diagonal_blindness.py).

Everything here closes on the same two computational primitives as the source
components of ``components`` (Sec V of the paper), with no machinery of its own:

  tree     : Kaiser multipole coefficients (eq:spt:a_ln route).
  13-type  : the same Mellin log-convolution as the masters K_i
             (``jacobian.log_convolve``, eq:src:logconv), with the
             per-multipole SPT 13-type kernels (not displayed in the paper) in
             place of the three beta_i.
  22-type  : the same FFTLog pair route as the masters I_i
             (eq:src:I22_conv -> eq:src:I_eval), with the seven
             equal-order (gamma, l) pairs of the generic 22-type factorization
             (not displayed in the paper) and a
             single j_0 inverse per multipole.
  matched source: P_J = tree + P22 + P13 - P_DM per multipole
             (eq:SPT_ULPT read for P_J), the independent end-to-end
             reference the closure tests pin the production components against
             (tests/test_components.py). P_DM itself lives in ``dm_term``.
"""
from __future__ import annotations

from functools import partial

import numpy as np
from numpy import pi

from ..core.fftlog import FOURPI
from .jacobian import log_convolve
from .spt_coeffs import (PAIRS, btilde_ell, c22_multipole,
                         drs_cross_multipole_coeff, tree_multipole_coeff)

_P13_DENOM = 252.0 * (2.0 * pi) ** 2

SOURCE_L2 = (0, 2, 4, 6, 8)
# Cross one-loop spectrum: degree four in mu -> l2 <= 4.
SOURCE_L2_CROSS = (0, 2, 4)


# ----------------------------------------------------------------------
# One-loop SPT multipoles (auto) and the DM term, on the dense grid.
# ----------------------------------------------------------------------
def _engine_pairs():
    s = set()
    for g, l in PAIRS:
        s.add((g, l))
        s.add((-g, l))
    return sorted(s)


def spt_tree_multipoles(kg, P, ells, *, f, b1, cross: bool = False) -> dict:
    """Linear Kaiser multipoles c_l(f, b1) P_lin on kg."""
    return {ell: tree_multipole_coeff(ell, f=f, b1=b1, cross=cross) * P
            for ell in ells}


def spt_p22_multipoles(eng, ells, *, f, b1, b2u, cross: bool = False) -> dict:
    """22-type loop multipoles on eng.k via the seven configuration-space products.

    The engine must hold the linear power. The (2, 0) product uses the IR-regularized
    xi^{-2}_{0,reg} leg the engine returns; the removed piece cancels against the
    mirror removal in the 13-type kernel."""
    xi = {p: eng.xi(*p) for p in _engine_pairs()}
    out = {}
    for ell in ells:
        C = c22_multipole(ell, f=f, b1=b1, b2u=b2u, cross=cross)
        J = np.zeros_like(eng.r)
        for p in PAIRS:
            J = J + 2.0 * C[p] * (-1.0) ** p[1] * xi[p] * xi[(-p[0], p[1])]
        out[ell] = eng.transform_back(J)
    return out


def spt_p13_multipoles(kg, P, ells, *, f, b1, b3u, cross: bool = False,
                       sigma_bar: float | None = None) -> dict:
    """13-type loop multipoles on kg via the log-space Mellin convolution with the
    IR-removed Btilde kernels.

    cross=True subtracts the analytic IR-breaking constant [D_rs P_g^{rs,lin}]_ell
    dropped by the IR removal (it requires sigma_bar, the zero-lag displacement
    variance); the mirror subtraction in the cross DM term cancels it in the
    source."""
    pref = kg ** 2 * P / _P13_DENOM
    out = {ell: pref * log_convolve(kg, kg * P,
                                    partial(btilde_ell, ell=ell, f=f, b1=b1,
                                            b3u=b3u, cross=cross))
           for ell in ells}
    if cross:
        if sigma_bar is None:
            raise ValueError("cross P13 needs sigma_bar for the D_rs constant")
        for ell in ells:
            c = drs_cross_multipole_coeff(ell, f=f, b1=b1)
            out[ell] = out[ell] - c * kg ** 2 * float(sigma_bar) * P
    return out



from .dm_term import dm_multipoles, dm_tables  # noqa: E402  (re-export)


def source_multipoles(eng, src, *, f, b1, b2u, b3u, cross: bool = False) -> dict:
    """SPT-matched source multipoles P_{J,l2} = tree + P22 + P13 - P_DM on eng.k."""
    kg, P = eng.k, src.P
    l2s = SOURCE_L2_CROSS if cross else SOURCE_L2
    tree = spt_tree_multipoles(kg, P, l2s, f=f, b1=b1, cross=cross)
    p22 = spt_p22_multipoles(eng, l2s, f=f, b1=b1, b2u=b2u, cross=cross)
    p13 = spt_p13_multipoles(kg, P, l2s, f=f, b1=b1, b3u=b3u, cross=cross,
                             sigma_bar=src.sigma_bar if cross else None)
    dm = dm_multipoles(eng, src, l2s, f=f, b1=b1, cross=cross)
    return {l2: tree[l2] + p22[l2] + p13[l2] - dm[l2] for l2 in l2s}


