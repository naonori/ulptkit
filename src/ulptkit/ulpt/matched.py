r"""The SPT-matched source spectrum, and the f = 0 matter SPT it is built from.

The matched route defines the one-loop source power spectrum through the identity

    P_J^(1-loop)(k) = P_SPT^(1-loop)(k) - P_DM^(1-loop)(k),

where P_SPT^(1-loop) = P22 + P13 is the standard one-loop matter spectrum and P_DM is
the displacement-map contribution with the linear exponent,

    P_DM^(1-loop)(k) = -k^2 sbar^2 P_lin(k)
                       + int d^3r e^{-i k.r} k^2 [ sigma_0^2(r) - 2 L_2(mu) sigma_2^2 ] xi_lin.

Writing sigma_0^2 = sbar^2 - sigma_0,reg^2 (sigma_0,reg^2 >= 0, eq:src:sigma_0_reg)
the sbar^2 pieces cancel exactly, leaving

    P_DM(k) = 4pi k^2 int dr r^2 [ -sigma_0,reg^2(r) j_0(kr) + 2 sigma_2^2(r) j_2(kr) ] xi_lin(r)

(the L_2 projection carries (-i)^2 = -1, which cancels the explicit minus sign of the
exponent quadrupole; sigma_2^2 = xi^{-2}_2 / 3 as in eq:src:sigma_l_def). This module provides the matched P_J as an
independent route against which the directly assembled source multipoles are closed.

P22 via the FAST-PT reduction: F_2^2 separates into Legendre components with momentum
ratio weights, each term one configuration-space product xi^{gamma}_l xi^{-gamma}_l and a
single inverse Hankel:

    F_2^2 -> {(0,0): 1219/1470, (0,2): 671/1029, (0,4): 32/1715,
              (1,1): 62/35,     (1,3): 8/35,     (2,0): 1/6,     (2,2): 1/3},

keyed by (gamma, l), each entering as 2 c (-1)^l xi^{gamma}_l xi^{-gamma}_l. The (2, 0)
product uses the IR-regularized xi^{-2}_{0,reg} leg (the engine returns the regularized
form), which removes a k^2 sbar^2 P_lin piece from P22; the mirror piece is removed from
the P13 kernel below, and the two removals cancel in the sum, so P22 + P13 here is the
full one-loop SPT.

P13 via a log-space Mellin convolution with the IR-removed kernel B(y), y = q/k:

    P13(k) = k^2 P_lin(k) / (252 (2pi)^2) int dlnq [q P_lin(q)] B(q/k),
    B(y) = -42 y^4 + 100 y^2 + 10 + 12/y^2
           + 3 (y^2 - 1)^3 (7 y^2 + 2) / y^3 * ln|(1+y)/(1-y)|.

The closed form cancels y^4-scale terms against the log at both ends of the ratio grid
(catastrophically in float64), so exact series expansions take over outside
[0.05, 20], and the removable y = 1 point uses the finite limit B(1) = 80.
"""
from __future__ import annotations

import numpy as np

from ..core.fftlog import FOURPI

_P13_DENOM = 252.0 * (2.0 * np.pi) ** 2

# Momentum-separated Legendre coefficients of F_2^2: {(gamma, l): c}.
_F22_PAIRS = {
    (0, 0): 1219.0 / 1470.0,
    (0, 2): 671.0 / 1029.0,
    (0, 4): 32.0 / 1715.0,
    (1, 1): 62.0 / 35.0,
    (1, 3): 8.0 / 35.0,
    (2, 0): 1.0 / 6.0,
    (2, 2): 1.0 / 3.0,
}

# Exact series of the IR-removed 13-type kernel outside the well-conditioned window.
#   small y:  B(y) = sum_j c_j y^{2j+2}          (c_0 ... c_6)
#   large y:  B(y) = c_0 + sum_{j>=1} c_j y^{-2j} (c_0 ... c_7)
_B13_Y_LO, _B13_Y_HI = 0.05, 20.0
_B13_SMALL = (928 / 5, -4512 / 35, 416 / 21, 2656 / 1155, 3232 / 5005, 544 / 2145,
              4384 / 36465)
_B13_LARGE = (352 / 5, 96 / 5, -160 / 21, -1376 / 1155, -1952 / 5005, -2528 / 15015,
              -3104 / 36465, -2208 / 46189)
_B13_AT1 = 80.0


def b13_kernel(y):
    """IR-removed 13-type matter kernel B(y), numerically stable on the full ratio grid."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    lo = y <= _B13_Y_LO
    hi = y >= _B13_Y_HI
    at1 = np.isclose(y, 1.0, rtol=0.0, atol=1e-12)
    mid = ~(lo | hi | at1)

    y2 = y[lo] ** 2
    acc = np.zeros_like(y2)
    term = y2.copy()
    for c in _B13_SMALL:
        acc += c * term
        term = term * y2
    out[lo] = acc

    u2 = 1.0 / y[hi] ** 2
    acc = np.full_like(u2, _B13_LARGE[0])
    term = u2.copy()
    for c in _B13_LARGE[1:]:
        acc += c * term
        term = term * u2
    out[hi] = acc

    out[at1] = _B13_AT1
    ym = y[mid]
    lg = np.log(np.abs((ym + 1.0) / (ym - 1.0)))
    out[mid] = (-42.0 * ym ** 4 + 100.0 * ym ** 2 + 10.0 + 12.0 / ym ** 2
                + 3.0 * (ym ** 2 - 1.0) ** 3 * (7.0 * ym ** 2 + 2.0) / ym ** 3 * lg)
    return out


# ----------------------------------------------------------------------
def p22_spt(eng):
    """One-loop matter P22 (IR-regularized (2,0) leg) on eng.k.

    The engine must currently hold the linear power."""
    xi = {}
    for (g, l) in _F22_PAIRS:
        for a in (g, -g):
            if (a, l) not in xi:
                xi[(a, l)] = eng.xi(a, l)
    J = np.zeros_like(eng.r)
    for (g, l), c in _F22_PAIRS.items():
        J = J + 2.0 * c * (-1.0) ** l * xi[(g, l)] * xi[(-g, l)]
    return eng.transform_back(J)


def p13_spt(kg, P):
    """One-loop matter P13 (IR-removed kernel) on the log grid kg."""
    from .jacobian import log_convolve
    return kg ** 2 * P / _P13_DENOM * log_convolve(kg, kg * P, b13_kernel)


def p_dm(eng, src):
    """P_DM^(1-loop)(k) of matter on eng.k, from the displacement dispersions of src.

    src supplies sig0reg, twosig2 and xi00 (a SourceReal or any object with those
    attributes on eng.r)."""
    stack = np.stack([-src.sig0reg * src.xi00, src.twosig2 * src.xi00])
    T0, T2 = eng.transform_back_rows(stack, [0, 2])
    return FOURPI * eng.k ** 2 * (T0 + T2)


def source_power_matched(eng, src, *, tree: bool = True):
    """P_J(k) on eng.k by SPT matching: [P_lin] + P22 + P13 - P_DM.

    With tree=False the linear piece is omitted (the one-loop-only source used as the
    closure-test reference)."""
    out = p22_spt(eng) + p13_spt(eng.k, src.P) - p_dm(eng, src)
    if tree:
        out = out + src.P
    return out
