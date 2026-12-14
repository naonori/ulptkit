r"""Closed angular kernels and loop integrals of the Jacobian deviation delta_J.

Everything at one loop reduces to one-dimensional transforms plus two log-space Mellin
convolutions; no two-dimensional quadrature survives.

kk(y): the angular kernel of the dipole inner integral,
    K(p, k) = int_-1^1 dx (1-x^2)(p x + k) / (p^2 + k^2 + 2 p k x) = kk(p/k) / k,
    kk(y) = 2/3 + (1 - y^4)/(4 y^2) + (y^2 - 1)^3/(8 y^3) ln|(1+y)/(1-y)|.
The closed form suffers catastrophic pole cancellation at both ends, so the series limits
    kk = 4/3 - (4/5) y^2 + O(y^4)   (y << 1),   kk = (4/5) y^{-2} + O(y^{-4})  (y >> 1)
take over there. At y = 1 the log diverges while its coefficient vanishes; the product
tends to zero, so the term is dropped where the log is not finite.

Lfrak(k) = 3/(28 pi^2 k) int dp p^2 P(p) kk(p/k): a P13-type log convolution (an
intermediate of the real-space dipole row of eq:src:xiJ_l, Sec VIII A; Lfrak and
the Ucal of ``source`` are local names, not paper symbols).

Correspondence with (Sec V A of the paper, App B 2): beta_1(y) = -(4/63) W(y) and
beta_3(y) = (3/7) kk(y) (eq:src:kappa), so the series of W and kk below are the
series eq:app:beta1_small/large and eq:app:beta3_small/large up to those factors;
``components.beta1/beta3`` are those wrappers. W and kk are local names, not paper
symbols: Sec VIII A of the paper (below eq:src:xiJ_l) states the matter Jacobian loop as
(8/49) I_1 + 6 P_lin K_1, which is this module's P22_J + P13_J with W = -(63/4) beta_1
(this module is the independent validation reference for that loop).

P22 of delta_J: with the Jacobian kernel J_2 = -(2/7) U and U(q1, q2) = 1 - x^2,
    J_2^2 = (4/49) (1 - x^2)^2,
    (1 - x^2)^2 = (8/15) L_0(x) - (16/21) L_2(x) + (8/35) L_4(x),
so the addition theorem separates the two momenta and
    int d^3q/(2pi)^3 f1(q) f2(|k-q|) L_l(x) = FT^-1[ (-1)^l Xi1_l(r) Xi2_l(r) ],
    Xi_l(r) = 1/(2pi^2) int dq q^2 f(q) j_l(q r),
one inverse Hankel transform in total.

P13 of delta_J: U(p, k -+ p) = k^2 (1 - x^2)/|k -+ p|^2 gives
    J_3^sym(k, p, -p) = -(2/63) k^2 (1-x^2)^2 [ 1/|k-p|^2 + 1/|k+p|^2 ],
the two terms are equal under x -> -x and the k^2 cancels the denominator scale, leaving
a kernel of y = p/k alone,
    W(y) = int_-1^1 dx (1-x^2)^2 / (1 + y^2 - 2 y x),
    P13_J(k) = -(2 / 21 pi^2) P_lin(k) int dlnp p^3 P(p) W(p/k),
a Mellin convolution in log space.
"""
from __future__ import annotations

import numpy as np

# (1-x^2)^2 = (8/15) L_0 - (16/21) L_2 + (8/35) L_4; the overall 4/49 is J_2^2.
P22J_PREF = 4.0 / 49.0

P13J_PREF = -2.0 / (21.0 * np.pi ** 2)

LFRAK_PREF = 3.0 / (28.0 * np.pi ** 2)


# ------------------------------------------------------------------ series helper
# Below SERIES_Y and above 1/SERIES_Y the closed forms lose accuracy to the
# cancellation between their rational part and the logarithm. The truncated end-point
# series take over there. Switch point and term count are chosen so that both branches
# stay below 1e-13 relative against a direct quadrature (pinned in tests/test_kernels.py).
SERIES_Y = 0.3


def poly_even(coeffs, y):
    """sum_n coeffs[n] y^{2n}, by Horner in y^2."""
    y2 = y * y
    out = np.full(np.shape(y), coeffs[-1], dtype=float)
    for c in coeffs[-2::-1]:
        out = out * y2 + c
    return out


# ------------------------------------------------------------------ kk(y)
_KK_SERIES = (4.0 / 3.0, -4.0 / 5.0, 4.0 / 35.0, 4.0 / 315.0, 4.0 / 1155.0,
              4.0 / 3003.0, 4.0 / 6435.0, 4.0 / 12155.0, 4.0 / 20995.0)
_KK_LARGE = (0.0, 4.0 / 5.0, -4.0 / 35.0, -4.0 / 315.0, -4.0 / 1155.0,
             -4.0 / 3003.0, -4.0 / 6435.0, -4.0 / 12155.0, -4.0 / 20995.0)


def kk_closed(y):
    """The dipole angular kernel kk(y), numerically stable on y in (0, inf).

    Three branches: the small-y series below SERIES_Y, the closed form on
    [SERIES_Y, 1/SERIES_Y], and the large-y series above. Both series are carried to
    nine terms; short truncations leave switch-point errors that the log convolution
    then spreads over every k (a two-terms-short large-y series once cost 1.2e-2).
    The removable y = 1 point drops the vanishing log term.
    """
    y = np.asarray(y, dtype=float)
    out = np.empty(np.shape(y), dtype=float)
    small = y < SERIES_Y
    large = y > 1.0 / SERIES_Y
    mid = ~(small | large)
    if small.any():
        out[small] = poly_even(_KK_SERIES, y[small])
    if large.any():
        out[large] = poly_even(_KK_LARGE, 1.0 / y[large])
    if mid.any():
        ym = y[mid]
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(np.abs((1.0 + ym) / (1.0 - ym)))
        with np.errstate(invalid="ignore"):
            logterm = np.where(np.isfinite(lg),
                               ((ym ** 2 - 1.0) ** 3 / (8.0 * ym ** 3)) * lg, 0.0)
        out[mid] = 2.0 / 3.0 + (1.0 - ym ** 4) / (4.0 * ym ** 2) + logterm
    return out


# ------------------------------------------------------------------ W(y)
_W_SERIES = (16.0 / 15.0, -16.0 / 35.0, 16.0 / 315.0, 16.0 / 3465.0, 16.0 / 15015.0,
             16.0 / 45045.0, 16.0 / 109395.0, 16.0 / 230945.0, 16.0 / 440895.0)
_W_LARGE = (0.0,) + _W_SERIES


def W_kernel(y):
    """The P13-type angular kernel W(y) = int_-1^1 dx (1-x^2)^2 / (1 + y^2 - 2 y x).

        W = [ 4 y^5 (11 - 3 y^2) + 44 y^3 - 12 y
              + 6 (y^2 - 1)^4 ln|(1+y)/(1-y)| ] / (96 y^5).

    The 1/y^5 prefactor cancels against the bracket at both ends, catastrophically in
    floating point, so series limits are used there:
        W -> 16/15 - (16/35) y^2 + (16/315) y^4 + (16/3465) y^6 + ...   (y << 1),
        W -> (16/15)/y^2 - (16/35)/y^4 + (16/315)/y^6 + ...             (y >> 1).
    Both series are carried to nine terms (y^16 and y^-18): the four-term version left
    a 2e-8 relative error at the switch point, which the log convolution then spread
    over every k.
    At y = 1 the log diverges while its coefficient vanishes (product -> 0), so the term
    is dropped where the log is not finite; a log-space convolution always samples y = 1,
    so this is a live code path, not an edge case.
    """
    y = np.asarray(y, dtype=float)
    out = np.empty(np.shape(y), dtype=float)
    small = y < SERIES_Y
    large = y > 1.0 / SERIES_Y
    mid = ~(small | large)

    out[small] = poly_even(_W_SERIES, y[small])
    out[large] = poly_even(_W_LARGE, 1.0 / y[large])
    ym = y[mid]
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(np.abs((1.0 + ym) / (1.0 - ym)))
    with np.errstate(invalid="ignore"):
        logterm = np.where(np.isfinite(lg), 6.0 * (ym ** 2 - 1.0) ** 4 * lg, 0.0)
    out[mid] = (4.0 * ym ** 5 * (11.0 - 3.0 * ym ** 2) + 44.0 * ym ** 3 - 12.0 * ym
                + logterm) / (96.0 * ym ** 5)
    return out


# ------------------------------------------------------------------ log convolution
def log_convolve(kg, weight, kernel_of_y):
    """int dlnp weight(p) K(p/k) on every k of the log-spaced grid kg.

    With p = k e^{m dlnk} the integral is a discrete convolution of the weight with the
    kernel sampled on the 2N-1 ratio lags (App A 4 of the paper, eq:src:logconv_discrete).
    The reversed array ``K[::-1]`` below is the paper's H_{i,a} =
    beta_i(e^{(N-1-a) dlnk}), negative lags first, so that the sum is the element
    n+N-1 of the linear convolution; the FFT length is >= 3N - 2 so no circular
    aliasing occurs.

    Quadrature convention: the rectangular rule, every grid point weighted by the full
    dlnk. The integrand does not vanish at the high-p edge (p^3 P against the 1/y^2
    kernel tail falls only as p^-2), so the sum converges as O(dlnk); on the production
    grid (2048 points) this leaves a relative error of 1.5e-6 in the K_i, measured
    against a 16385-point reference (tests/test_kernels.py). No trapezoidal endpoint
    correction is applied: the paper states the rectangular rule, and the error is below
    every other tolerance of the pipeline.
    """
    N = kg.size
    dlnk = float(np.log(kg[1] / kg[0]))
    m = np.arange(-(N - 1), N)
    y = np.exp(m * dlnk)
    K = kernel_of_y(y)
    L = 1
    while L < 3 * N:
        L *= 2
    conv = np.fft.irfft(np.fft.rfft(weight, L) * np.fft.rfft(K[::-1], L), L)
    return conv[N - 1:2 * N - 1] * dlnk


# ------------------------------------------------------------------ loop integrals
def p22_J(eng):
    """P22 of delta_J on eng.k, via the l = 0, 2, 4 configuration-space products.

    The engine must currently hold the linear power. The Legendre content of J_2^2 =
    (4/49)(1-x^2)^2 is the first master row of eq:src:I_eval (kept once, in
    ``components.I_master_rows``); the factor 2 is the P22 pair count and (-1)^l = +1
    for the three even multipoles.
    """
    from .components import I_master_rows
    row1, _row2, _row3 = I_master_rows(eng.xi(0, 0), eng.xi(0, 2), eng.xi(0, 4),
                                       0.0, 0.0)
    return eng.transform_back(2.0 * P22J_PREF * row1)


def p13_J(kg, P):
    """P13 of delta_J on the log grid kg, via the W(y) Mellin convolution."""
    return P13J_PREF * P * log_convolve(kg, kg ** 3 * P, W_kernel)


def lfrak(kg, P):
    """Lfrak(k) = 3/(28 pi^2 k) int dp p^2 P(p) kk(p/k), as a log convolution
    (int dlnp p^3 P kk)."""
    return LFRAK_PREF / kg * log_convolve(kg, kg ** 3 * P, kk_closed)


