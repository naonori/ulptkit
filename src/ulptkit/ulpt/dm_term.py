r"""One-loop displacement-mapping (DM) term: the multipoles of Sec IX of the paper.

    P_DM,l(k) = 4 pi k^2 sum_{l1 l2} T_{l1}[ (-Thetabar_{l l1 l2} sig0reg
                                             - Theta_{l l1 l2} twosig2) xi_g,l2 ](k)
                                                          [eq:spt:P_DM_1loop_l]

with the angular coefficients Theta-bar / Theta of eq:src:Thetabar_func /
eq:src:Theta_func generated from the paper's Wigner-3j closed forms in exact rational
arithmetic (``gaunt.wigner_3j_parts``) as polynomials in f. This is the only object
beyond the source that the one-loop SPT spectrum requires (Sec II F of the paper,
eq:SPT_ULPT):

    P_SPT,l = P_Jg,l + P_DM,l,

which is how ``api.RedshiftSpaceULPT.spt_multipoles`` (and, at f = 0, the real-space SPT
accessors) build the public SPT output. The kernel-based one-loop SPT (tree + P22 + P13,
``ulpt/spt.py``) is retained as the independent reference the tests hold this sum
against; production ULPT evaluations never call either module.

Folded phase convention: the (-i)^{l1} i^{l2} sign is absorbed, so the tables act on
folded-real linear correlation multipoles (code = i^{l2} x paper value).
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..core.fftlog import FOURPI
from .gaunt import wigner_3j_parts
from .spt_coeffs import drs_cross_multipole_coeff

_TOL = 1e-9

def _w3j0_sq(a: int, b: int, c: int) -> Fraction:
    """(a b c; 0 0 0)^2 as an exact Fraction."""
    _sign, S, P = wigner_3j_parts(a, b, c, 0, 0, 0)
    return S * S * P


def _folded_phase(l1: int, l2: int) -> int:
    """Real sign (-i)^{l1} i^{l2} (l1 + l2 even), applied to the paper's (-i)^{l1} R."""
    return (-1) ** ((l2 - l1) // 2) if (l1 + l2) % 2 == 0 else 0


@lru_cache(maxsize=8)
def _dm_poly(cross: bool = False) -> tuple:
    """(Ibar, I) f-polynomial tables {(ell, l1, l2): {p: c}}, folded phase.

    Literal transcription of eq:src:Thetabar_func / eq:src:Theta_func with
    y = 2f + f^2 (auto) or y = f (cross), and, for the cross, the f-linear term of
    Theta halved and the f^2 term absent (Sec IX of the paper / App E)."""
    ells = (0, 2, 4, 6, 8)
    l2s = (0, 2, 4)
    l1s = tuple(range(0, 9))
    # S_00 = 1 + y mu^2:  y = 2f + f^2 (auto), f (cross)
    ypoly = {1: Fraction(1)} if cross else {1: Fraction(2), 2: Fraction(1)}
    Ibar: dict = {}
    I: dict = {}
    for ell in ells:
        for l1 in l1s:
            for l2 in l2s:
                if (l1 + l2) % 2:
                    continue
                ph = _folded_phase(l1, l2)
                # ---- Theta-bar: delta_{l1 l2} [ (1 + y/3) delta_{ell l1} + (2y/3)(2 ell+1)(ell 2 l1;000)^2 ]
                if l1 == l2:
                    w = _w3j0_sq(ell, 2, l1)
                    c0 = Fraction(1) if ell == l1 else Fraction(0)
                    cy = (Fraction(1, 3) if ell == l1 else Fraction(0)) + Fraction(2, 3) * (2 * ell + 1) * w
                    poly = {0: c0}
                    for p, yc in ypoly.items():
                        poly[p] = poly.get(p, Fraction(0)) + cy * yc
                    poly = {p: ph * c for p, c in poly.items() if c}
                    if poly:
                        Ibar[(ell, l1, l2)] = poly
                # ---- Theta: (2 l1 + 1) { delta_{ell l2} (2 l1 l2;000)^2
                #        + 3 f (2 ell+1) sum_{L=l1+-1} (2L+1)(1 l1 L;000)^2 (1 l2 L;000)^2 (1 L ell;000)^2
                #        + (1/3)[ f^2 (2 l1 l2;000)^2 - f delta_{l1 l2}/(2 l1+1) ] [ delta_{ell l1} + 2(2 ell+1)(ell 2 l1;000)^2 ] }
                w2 = _w3j0_sq(2, l1, l2)
                t0 = w2 if ell == l2 else Fraction(0)
                t1 = Fraction(0)
                for L in (l1 - 1, l1 + 1):
                    if L < 0:
                        continue
                    t1 += (2 * L + 1) * _w3j0_sq(1, l1, L) * _w3j0_sq(1, l2, L) * _w3j0_sq(1, L, ell)
                t1 *= 3 * (2 * ell + 1)
                brk = (Fraction(1) if ell == l1 else Fraction(0)) + 2 * (2 * ell + 1) * _w3j0_sq(ell, 2, l1)
                tf = -(Fraction(1, 2 * l1 + 1) if l1 == l2 else Fraction(0)) * brk / 3
                tf2 = w2 * brk / 3
                if cross:
                    poly = {0: t0, 1: (t1 + tf) / 2}
                else:
                    poly = {0: t0, 1: t1 + tf, 2: tf2}
                poly = {p: ph * (2 * l1 + 1) * c for p, c in poly.items() if c}
                if poly:
                    I[(ell, l1, l2)] = poly
    return Ibar, I


def _poly_eval(poly: dict, f: float) -> dict:
    out = {}
    for key, cp in poly.items():
        v = 0.0
        for p, c in cp.items():
            v += float(c) * f ** p
        if abs(v) > _TOL:
            out[key] = v
    return out


@lru_cache(maxsize=32)
def dm_tables(f: float, cross: bool = False) -> tuple:
    """(Ibar, I) DM-term angular tables at growth rate f, folded phase.

    cross=False: auto amplitudes; cross=True: the real--redshift S_00^rs and
    quadrupole bracket of eq:src:S_cross.
    Both are dicts {(ell, l1, l2): float}; l1 + l2 even by the folded phase."""
    Ibar_p, I_p = _dm_poly(bool(cross))
    return _poly_eval(Ibar_p, float(f)), _poly_eval(I_p, float(f))


def dm_multipoles(eng, src, ells, *, f, b1, cross: bool = False) -> dict:
    """P_DM,l(k) = 4pi k^2 sum_{l1 l2} T_{l1}[(-Ibar sig0reg - I twosig2) xi_g,l2] on
    eng.k, with the folded-phase tables of ``dm_tables`` and the linear
    correlation radials xi_g,l2 = K_l2(b1) eng.xi(0, l2).

    cross=True uses the cross (Ibar, I, K) tables and subtracts the r-independent
    IR-breaking piece [D_rs P_g^{rs,lin}]_ell, mirroring the cross P13 subtraction so
    the constant cancels in the source and D_rs survives only in the resummation
    exponent."""
    Ibar, I = dm_tables(float(f), cross=cross)
    # Linear Kaiser coefficients from the SAME implementation production uses
    # (components.kaiser_components, two-leg): no duplicate of eq:src:scalar_coeffs.
    from .components import kaiser_components
    legs = (0.0, float(f)) if cross else (float(f), float(f))
    K = kaiser_components(b1, *legs)
    # Multipoles with a vanishing Kaiser coefficient (l2 = 4 for the cross, l2 = 2, 4
    # at f = 0) are dropped here, so the number of order-l1 transforms taken per ell
    # is the one stated in Sec IX of the paper (2,3,3,2,1 auto; 2,3,2 cross; 2 real).
    R = {l2: K[(l2, 0)] * eng.xi(0, l2) for l2 in (0, 2, 4) if K[(l2, 0)] != 0.0}
    out = {}
    for ell in ells:
        # eq:spt:P_DM_1loop_l evaluated as in the text: for each ell the sum over
        # l2 and over the two radial products is formed in r space, then one Hankel
        # transform of order l1 per nonzero coefficient.
        by_l1: dict = {}
        for (e, l1, l2), c in Ibar.items():
            if e == ell and l2 in R:
                by_l1[l1] = by_l1.get(l1, 0.0) - c * src.sig0reg * R[l2]
        for (e, l1, l2), c in I.items():
            if e == ell and l2 in R:
                by_l1[l1] = by_l1.get(l1, 0.0) - c * src.twosig2 * R[l2]
        if not by_l1:
            out[ell] = np.zeros(eng.k.size)
        else:
            Ls = sorted(by_l1)
            Fs = eng.transform_back_rows(np.stack([by_l1[l1] for l1 in Ls]), Ls)
            out[ell] = FOURPI * eng.k ** 2 * sum(Fs)
        if cross:
            c = drs_cross_multipole_coeff(ell, f=float(f), b1=b1)
            out[ell] = out[ell] - c * eng.k ** 2 * src.sigma_bar * src.P
    return out
