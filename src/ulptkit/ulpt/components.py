r"""Source components: the (l, m) representation of the one-loop source (Sec V of the paper).

The one-loop source correlation function is carried by associated-Legendre components
(Sec II D of the paper, eq:src:assoc_config),

    xi_Jg = sum_{l,m} i^l xi_{lm}(k, r; mu) L_l^m(eta) cos(m phi_r),

with real coefficients xi_{lm}(k, r; mu) and the partial-Fourier components
xitilde_{lm}(k, p; mu) (eq:src:assoc_partial). The Hankel pair between them
(eq:src:assoc_hankel / eq:src:assoc_forward) carries no phase: the i^l of the
plane wave cancels identically (Sec II D of the paper), so every radial row here is an
honest real function with no folded sign.

Each coefficient is a sum of the three structures of eq:app:support_rows, with a
fixed line-of-sight factor L_S^m(mu) and wavevector power k^S per structure
(S = 0, 1, 2; the m = 0 components of the factorized block carry both S = 0 and
S = 2), on the finite one-loop support

    S = 0 (factor 1)          : (l, m) = (0,0), (2,0), (4,0)  [k^0, loop rows]
                                and (l,0) l = 0,2,4,6         [k^2, factorized block]
    S = 1 (factor k L_1^m(mu)): l = 1, 3, 5; m = 0, 1
    S = 2 (factor k^2 L_2^m)  : (l,0) l = 0,2,4,6; (l,1), (l,2) l = 2,4,6.

Content per topology (Sec V of the paper; loop components have S = l mod 2):
  tree      : Kaiser coefficients K_l(f_+, f_x) P_lin on (l, 0), l = 0, 2, 4
              (eq:src:scalar_coeffs / eq:cross:K_rs at legs (0, f)).
  13-type   : [k L_1^m(mu)/p]^{l mod 2} P_lin(p) B_{lm}[beta_i -> K_i(p)] (eq:src:master13_K),
              with the three log convolutions K_i(p) (eq:src:K13) over the kernels
              beta_i(y) (eq:src:kappa; stabilized closed forms below) and the
              bias tables B_{lm} (src_tab_B13 / src_tab_B13_cross).
  22-type       : the master route (Sec V B of the paper). The three master functions
              I_1, I_2, I_3 are single safe FFTLog bilinears in the five Hankel
              rows xi^0_{0,2,4}, xi^{-1}_{1,3} (eq:src:I_eval; every row inside
              the fundamental strip eq:app:fftlog_strip, no analytic continuation), and
              the components are the algebraic statement
              xitilde^{22}_{lm} = [k L_1^m(mu)/p]^{l mod 2} A_{lm}[alpha_i -> I_i(p)]
              (eq:src:master22_I) with the bias tables A_{lm}
              (src_tab_A22 / src_tab_A22_cross).
  factorized: xi^F_{lm}(k, r; mu), the ten components of the factorized block
              (eq:src:c_quad; src_tab_C / src_tab_C_cross): k^2 times bilinears in
              xi^{-1}_1, xi^{-1}_3, resolved into the fourteen radial functions
              xi^F_{lmS}(r) = sum c^F_{lmS,ab} xi^{-1}_a xi^{-1}_b of eq:src:F_split /
              eq:src:C_table (Table X).

Two-leg throughout: (fa, fb) are the growth rates of the two legs; the tables are
transcribed verbatim from the machine-generated paper tables (src_tab_*_cross) in
the symmetric variables f_+ = fa + fb, f_x = fa fb, and the auto source is the
exact collapse fa = fb = f (asserted against the published auto tables in
tests/test_components.py). The real--redshift cross of the same tracer is (0, f).

Everything is k-scalar-free: components are returned as k-independent radial or
partial-Fourier rows tagged (l, m, S, kpow), so the assembly folds the per-output-k
scalars row by row (Sec VI of the paper).

NOTE on symbols: names follow the paper (labels quoted above). Its Sec VII and the cross
blocks of the App B tables present only the real--redshift specialization
(f_+, f_x) = (f, 0) of the two-leg tables carried here.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy import pi

from ..core.fftlog import FOURPI
from .gaunt import assoc_legendre, legendre_project, poly_mul, reduce_w
from .jacobian import W_kernel, kk_closed, log_convolve, poly_even, SERIES_Y

# ---------------------------------------------------------------------------
# Component support (eq:app:support_rows), keyed (l, m); S is the structure.
LOOP_COMPONENTS = [(0, 0), (2, 0), (4, 0),
                 (1, 0), (1, 1), (3, 0), (3, 1), (5, 0), (5, 1)]
FACTORIZED_COMPONENTS = [(0, 0), (2, 0), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2),
                 (6, 0), (6, 1), (6, 2)]

# Universal row template (l, m, S, kpow) of the one-loop support: the loop rows
# (S = kpow = l mod 2) plus every structure of the factorized block. The dressed
# projection tables (conv_components) depend only on this structure, so one
# generation per n_max serves the auto, cross, and tree assemblies alike; rows
# absent from a given case simply carry no radial vector.
SUPPORT_STRUCT = tuple(
    [(l, m, l % 2, l % 2) for (l, m) in LOOP_COMPONENTS]
    + [(l, m, S, 2) for (l, m) in FACTORIZED_COMPONENTS for S in ((0, 2) if m == 0 else (2,))]
)


# ---------------------------------------------------------------------------
# beta_2(y): closed form with series limits at both ends (eq:src:kappa;
# series eq:app:beta2_small / eq:app:beta2_large, Appendix B 2).
_B2_SMALL = (-8.0 / 105, 8.0 / 735, 8.0 / 735, -8.0 / 3465, -8.0 / 28665,
             -8.0 / 105105, -152.0 / 5360355, -184.0 / 14549535, -72.0 / 11316305)
_B2_LARGE = (0.0, -24.0 / 245, 104.0 / 2205, -136.0 / 24255, -8.0 / 15015,
             -8.0 / 63063, -232.0 / 5360355, -8.0 / 440895, -296.0 / 33948915,
             -328.0 / 70984095)


def beta1(y):
    """beta_1(y) of eq:src:kappa, evaluated as -(4/63) W(y) with the local kernel W of
    ``jacobian`` (W is not a paper symbol; series eq:app:beta1_small /
    eq:app:beta1_large = -(4/63) x the stabilized W of ``jacobian``)."""
    return -(4.0 / 63.0) * W_kernel(y)


def beta2(y):
    """beta_2(y) of eq:src:kappa, stabilized like W/kk (series
    eq:app:beta2_small / eq:app:beta2_large at both ends, y = 1 with the
    logarithmic term dropped, eq:app:beta_at_one)."""
    y = np.asarray(y, dtype=float)
    out = np.empty(np.shape(y), dtype=float)
    small = y < SERIES_Y
    large = y > 1.0 / SERIES_Y
    mid = ~(small | large)
    out[small] = poly_even(_B2_SMALL, y[small])
    out[large] = poly_even(_B2_LARGE, 1.0 / y[large])
    ym = y[mid]
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(np.abs((1.0 + ym) / (1.0 - ym)))
    with np.errstate(invalid="ignore"):
        logterm = np.where(np.isfinite(lg),
                           ((ym - 1.0) ** 4 * (ym + 1.0) ** 4 * (ym ** 2 + 3.0)
                            / (448.0 * ym ** 5)) * lg, 0.0)
    out[mid] = ((15.0 * ym ** 8 - 10.0 * ym ** 6 - 92.0 * ym ** 4
                 - 150.0 * ym ** 2 + 45.0) / (3360.0 * ym ** 4)) - logterm
    return out


def beta3(y):
    """beta_3(y) = (3/7) kk(y) of eq:src:kappa (series eq:app:beta3_small /
    eq:app:beta3_large = (3/7) x the stabilized kk of ``jacobian``)."""
    return (3.0 / 7.0) * kk_closed(y)


def K_masters(kg, P):
    """The three log convolutions K_i(p) = (p^3/4pi^2) int dy y^2 P(py) beta_i(y),
    computed as (1/4pi^2) int dlnq q^3 P(q) beta_i(q/p) on the log grid
    (eq:src:K13)."""
    w = kg ** 3 * P
    pref = 1.0 / (4.0 * pi ** 2)
    return (pref * log_convolve(kg, w, beta1),
            pref * log_convolve(kg, w, beta2),
            pref * log_convolve(kg, w, beta3))


# ---------------------------------------------------------------------------
# 22-type master functions I_1, I_2, I_3 (eq:src:I_eval): single safe FFTLog
# bilinears in the five Hankel rows, forward-transformed at j_0, j_1, j_3.
# Coefficients transcribed from eq:src:I_eval; the
# bilinear rows are exact rational combinations, the transform is one FFTLog per
# master, and every leg lies inside the fundamental strip (eq:app:fftlog_strip).
def I_master_rows(x00, x02, x04, x1, x3):
    """The three configuration-space bilinear rows of eq:src:I_eval, in the five
    Hankel rows xi^0_{0,2,4} (x00, x02, x04) and xi^{-1}_{1,3} (x1, x3)."""
    row1 = ((8.0 / 15.0) * x00 * x00 - (16.0 / 21.0) * x02 * x02
            + (8.0 / 35.0) * x04 * x04)
    row2 = ((2.0 / 3.0) * x00 * x1 + (4.0 / 15.0) * x02 * x1
            - (2.0 / 5.0) * x02 * x3)
    row3 = ((4.0 / 15.0) * x00 * x3 - (44.0 / 35.0) * x02 * x1
            - (32.0 / 105.0) * x02 * x3 - (16.0 / 35.0) * x04 * x1
            + (8.0 / 35.0) * x04 * x3)
    return row1, row2, row3


def I_masters(eng, x00, x02, x04, x1, x3):
    """(I_1(p), I_2(p), I_3(p)) on eng.k, per eq:src:I_eval:

        I_1(p) = 4pi     int dr r^2 j_0(pr) row1(r),
        I_2(p) = 4pi p   int dr r^2 j_1(pr) row2(r),
        I_3(p) = 4pi p   int dr r^2 j_3(pr) row3(r).
    """
    row1, row2, row3 = I_master_rows(x00, x02, x04, x1, x3)
    F1, F2, F3 = eng.transform_back_rows(np.stack([row1, row2, row3]), [0, 1, 3])
    p = eng.k
    return FOURPI * F1, FOURPI * p * F2, FOURPI * p * F3


# ---------------------------------------------------------------------------
# Component coefficient tables, transcribed verbatim from the machine-generated
# paper tables in (f_+, f_x); bb2 = bar b_2 = b1 + b2u (Sec V B of the paper). Do not edit
# by hand: the sources are the coefficient tables of App B of the paper (Tables VIII-X), and
# tests/test_components.py pins the auto collapse fa = fb = f of every entry against
# them and against the direct reconstruction of the factorized block.
def A22_table(b1, b2u, fa, fb):
    """{(l,m): (c1, c2, c3)} = c^{(22)}_{lm,i}, the coefficients of the 22-type
    component kernels A_{lm} = sum_i c^{(22)}_{lm,i} alpha_i (eq:src:A22_table,
    Table IX) evaluated on the masters alpha_i -> I_i(p) (eq:src:master22_I;
    src_tab_A22_cross, auto collapse = src_tab_A22)."""
    bb2 = b1 + b2u
    fp, fx = fa + fb, fa * fb
    return {
        (0, 0): (2 * (60 * bb2**2 + 40 * bb2 * fp + 41 * fx) / 735.0, 0.0, 0.0),
        (2, 0): (-2 * (35 * bb2 * fp + 67 * fx) / 1029.0, 0.0, 0.0),
        (4, 0): (99 * fx / 3430.0, 0.0, 0.0),
        (1, 0): (-8 * (10 * bb2 * fx - 5 * bb2 * fp**2 - 5 * bb2 * fp
                       - 3 * fx * fp - 6 * fx) / 175.0,
                 -2 * (50 * b1 * bb2 * fp + 100 * b1 * bb2 + 50 * b1 * fx
                       + 25 * b1 * fp - 60 * bb2 * fx + 30 * bb2 * fp**2
                       + 30 * bb2 * fp + 18 * fx * fp + 36 * fx) / 175.0,
                 -36 * fx * (fp + 2) / 1225.0),
        (1, 1): (-4 * (5 * bb2 * fp + 12 * fx) / 175.0,
                 -(200 * b1 * bb2 + 75 * b1 * fp + 20 * bb2 * fp
                   + 38 * fx) / 175.0,
                 -48 * fx / 1225.0),
        (3, 0): (-146 * fx * (fp + 2) / 1575.0,
                 (150 * b1 * fx + 75 * b1 * fp + 73 * fx * fp
                  + 146 * fx) / 525.0,
                 -2 * (180 * bb2 * fx - 90 * bb2 * fp**2 - 90 * bb2 * fp
                       - 71 * fx * fp - 142 * fx) / 1575.0),
        (3, 1): (37 * fx / 1575.0,
                 (25 * b1 * fp + 24 * fx) / 525.0,
                 (60 * bb2 * fp + 91 * fx) / 1575.0),
        (5, 0): (4 * fx * (fp + 2) / 315.0,
                 -2 * fx * (fp + 2) / 105.0,
                 -71 * fx * (fp + 2) / 2205.0),
        (5, 1): (8 * fx / 1575.0, -4 * fx / 525.0, -142 * fx / 11025.0),
    }


def B13_table(b1, b3u, fa, fb):
    """{(l,m): (c1, c2, c3)} = c^{(13)}_{lm,i}, the coefficients of the 13-type
    component kernels B_{lm} = sum_i c^{(13)}_{lm,i} beta_i (eq:src:B13_table,
    Table VIII) evaluated on the master convolutions beta_i -> K_i(p)
    (eq:src:master13_K; src_tab_B13_cross, auto collapse = src_tab_B13)."""
    return {
        (0, 0): (6*b1**2 + 6*b1*b3u + 4*b1*fa + 4*b1*fb + b3u*fa + b3u*fb
                 + (18/5)*fa*fb,
                 -8/5*fa*fb,
                 0.0),
        (2, 0): (8*b1*fa + 8*b1*fb + 2*b3u*fa + 2*b3u*fb + (72/7)*fa*fb,
                 -6*b1*fa - 6*b1*fb - 44/7*fa*fb,
                 0.0),
        (4, 0): ((144/35)*fa*fb,
                 -144/35*fa*fb,
                 0.0),
        (1, 0): ((54/5)*b1*fa**2 + (81/10)*b1*fa + (54/5)*b1*fb**2
                 + (81/10)*b1*fb + (243/35)*fa**2*fb + (243/35)*fa*fb**2
                 + (243/35)*fa*fb,
                 (72/35)*fa*fb,
                 2*b1**2*fa + 2*b1**2*fb + 2*b1**2 + (6/5)*b1*fa**2
                 + (12/5)*b1*fa*fb + (6/5)*b1*fa + (6/5)*b1*fb**2
                 + (6/5)*b1*fb + (6/7)*fa**2*fb + (6/7)*fa*fb**2
                 + (6/7)*fa*fb),
        (1, 1): (-81/20*b1*fa - 81/20*b1*fb - 243/70*fa*fb,
                 (48/35)*fa*fb,
                 2*b1**2 + (2/5)*b1*fa + (2/5)*b1*fb + (6/35)*fa*fb),
        (3, 0): ((27/10)*b1*fa**2 - 81/10*b1*fa + (27/10)*b1*fb**2
                 - 81/10*b1*fb + (57/10)*fa**2*fb + (57/10)*fa*fb**2
                 - 9/5*fa*fb,
                 6*b1*fa + 6*b1*fb + (92/15)*fa*fb,
                 (4/5)*b1*fa**2 + (8/5)*b1*fa*fb + (4/5)*b1*fa
                 + (4/5)*b1*fb**2 + (4/5)*b1*fb + (8/9)*fa**2*fb
                 + (8/9)*fa*fb**2 + (8/9)*fa*fb),
        (3, 1): (-27/10*b1*fa - 27/10*b1*fb - 18/5*fa*fb,
                 2*b1*fa + 2*b1*fb + (28/15)*fa*fb,
                 (4/15)*b1*fa + (4/15)*b1*fb + (8/45)*fa*fb),
        (5, 0): ((6/7)*fa**2*fb + (6/7)*fa*fb**2 - 36/7*fa*fb,
                 (80/21)*fa*fb,
                 (16/63)*fa**2*fb + (16/63)*fa*fb**2 + (16/63)*fa*fb),
        (5, 1): (-36/35*fa*fb,
                 (16/21)*fa*fb,
                 (16/315)*fa*fb),
    }


# Quadratic block, transcribed verbatim from the cross C table of App B of the paper
# (eq:src:c_quad, ten components). Each bilinear entry of an m = 0 component is the
# printed pair (a, b) meaning a + b mu^2; each m >= 1 component carries the printed
# structure factor L_2^m(mu) with a single coefficient. Bilinears are indexed
# (x1 x1, x1 x3, x3 x3) with x1 = xi^{-1}_1(r), x3 = xi^{-1}_3(r).
def _C_raw(b1, fp, fx):
    z = (0.0, 0.0)
    return {
        (0, 0): ((-(25*b1**2 + 5*b1*fp + fx) / 75.0,
                  -(25*b1**2*fx + 25*b1**2*fp + 15*b1*fx*fp + 15*b1*fp**2
                    + 10*b1*fp + 9*fx**2 + 9*fx*fp + 8*fx) / 75.0),
                 z,
                 (-8*fx / 525.0, -4*fx*(3*fx + 3*fp + 1) / 525.0)),
        (2, 0): ((-(25*b1**2 + 5*b1*fp + fx) / 75.0,
                  (50*b1**2*fx + 50*b1**2*fp + 75*b1**2 + 30*b1*fx*fp
                   + 30*b1*fp**2 + 35*b1*fp + 18*fx**2 + 18*fx*fp
                   + 19*fx) / 75.0),
                 (-4*(5*b1*fp + 2*fx) / 175.0,
                  -2*(15*b1*fx*fp + 15*b1*fp**2 + 5*b1*fp + 18*fx**2
                      + 18*fx*fp + 14*fx) / 175.0),
                 (8*fx / 525.0, 8*fx*(2*fx + 2*fp + 1) / 525.0)),
        (4, 0): (z,
                 (-4*(5*b1*fp + 2*fx) / 175.0,
                  4*(10*b1*fx*fp + 10*b1*fp**2 + 15*b1*fp + 12*fx**2
                     + 12*fx*fp + 14*fx) / 175.0),
                 (-8*fx / 1925.0, -8*fx*(9*fx + 9*fp + 8) / 1925.0)),
        (6, 0): (z, z,
                 (-8*fx / 231.0, 8*fx*(2*fx + 2*fp + 3) / 231.0)),
        (2, 1): ((25*b1**2*fp + 50*b1**2 + 20*b1*fx + 5*b1*fp**2 + 20*b1*fp
                  + 3*fx*fp + 6*fx) / 225.0,
                 2*(70*b1*fx - 20*b1*fp**2 - 5*b1*fp - 9*fx*fp
                    - 18*fx) / 1575.0,
                 8*fx*(fp + 2) / 4725.0),
        (2, 2): ((25*b1**2 + 5*b1*fp + fx) / 450.0,
                 (5*b1*fp + 2*fx) / 1575.0,
                 8*fx / 4725.0),
        (4, 1): (0.0,
                 2*(fp + 2)*(5*b1*fp + 4*fx) / 525.0,
                 -4*fx*(fp + 2) / 1925.0),
        (4, 2): (0.0,
                 (5*b1*fp + 2*fx) / 1575.0,
                 -8*fx / 17325.0),
        (6, 1): (0.0, 0.0, 8*fx*(fp + 2) / 2079.0),
        (6, 2): (0.0, 0.0, 4*fx / 10395.0),
    }


def C_table(b1, fa, fb):
    """{(l,m): {S: (c11, c13, c33)}} = c^F_{lmS,ab}, the coefficients of the fourteen
    radial functions xi^F_{lmS}(r) = sum_{(a,b)} c^F_{lmS,ab} xi^{-1}_a xi^{-1}_b of the
    factorized block (eq:src:C_table, Table X; src_tab_C_cross, auto
    collapse = src_tab_C).

    The component is xi^F_{lm}(k,r;mu) = k^2 sum_S c_S L_S^m(mu) x bilinear.
    For m = 0 the printed a + b mu^2 resolves as S=0: a + b/3, S=2: 2b/3
    (mu^2 = 1/3 + (2/3) L_2(mu)); for m >= 1 the printed L_2^m(mu) factor is
    the S = 2 structure itself."""
    raw = _C_raw(b1, fa + fb, fa * fb)
    out = {}
    for (l, m), entry in raw.items():
        if m == 0:
            c0 = tuple(a + b / 3.0 for (a, b) in entry)
            c2 = tuple(2.0 * b / 3.0 for (_a, b) in entry)
            d = {}
            if any(c != 0.0 for c in c0):
                d[0] = c0
            if any(c != 0.0 for c in c2):
                d[2] = c2
        else:
            d = {2: entry}
        out[(l, m)] = d
    return out


def kaiser_components(b1, fa, fb):
    """Tree-level Kaiser coefficients on the (l, 0) components, two-leg
    (eq:cross:K_rs at legs (0, f); auto = eq:src:scalar_coeffs):
    (b1 + fa mu_p^2)(b1 + fb mu_p^2) expanded in L_l(mu_p)."""
    fs, fp = fa + fb, fa * fb
    return {(0, 0): b1 ** 2 + fs * b1 / 3 + fp / 5,
            (2, 0): 2 * b1 * fs / 3 + 4 * fp / 7,
            (4, 0): 8 * fp / 35}


# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _diag_projection(l: int, m: int, S: int) -> dict:
    """{ell: Fraction} = (2ell+1)/2 int_{-1}^{1} dmu L_ell(mu) L_S^m(mu) L_l^m(mu), the
    exact rational brackets of eq:src:PJg_eval. The two associated Legendre
    functions share the order m, so their product is a polynomial in mu of degree
    S + l <= 8 and only ell <= 8 survive."""
    w1, c1 = assoc_legendre(S, m)
    w2, c2 = assoc_legendre(l, m)
    w, c = reduce_w(w1 + w2, poly_mul(c1, c2))
    return legendre_project(w, c, S + l)


class SourceComponents:
    """The one-loop source components of a biased tracer at fixed (P_lin, legs).

    Two-leg: ``legs = (fa, fb)`` are the growth rates carried by the two points
    of the correlator; the auto source is (f, f) and the same-tracer
    real--redshift cross (0, f). Bias-independent masters (K_i, I_i, the Hankel
    rows) are computed once per linear power; per-bias component spectra and
    radial rows are assembled from the rational two-leg tables above.

    Row tags: every emitted row carries (l, m, S, kpow) with S the structure
    index of eq:app:support_rows (LOS factor L_S^m(mu)) and kpow the explicit
    wavevector power. No phases anywhere (Sec II D of the paper).
    """

    def __init__(self, eng, P, legs) -> None:
        self.eng = eng
        self.kg = eng.k
        self.P = np.asarray(P, dtype=float)
        self.r = eng.r
        self.fa, self.fb = (float(legs[0]), float(legs[1]))
        self.K1, self.K2, self.K3 = K_masters(self.kg, self.P)
        self.x00 = eng.xi(0, 0)          # xi^0_0(r)
        self.x02 = eng.xi(0, 2)          # xi^0_2(r)
        self.x04 = eng.xi(0, 4)          # xi^0_4(r)
        self.x1 = eng.xi(-1, 1)          # xi^{-1}_1(r)
        self.x3 = eng.xi(-1, 3)          # xi^{-1}_3(r)
        self.I1, self.I2, self.I3 = I_masters(eng, self.x00, self.x02,
                                              self.x04, self.x1, self.x3)

    # -------------------------------------------------- partial-Fourier components
    def loop_components_p(self, b1, b2u, b3u):
        """{(l,m): row(p)} with the prefactor of eq:src:master13_K / eq:src:master22_I
        stripped: the k-free content of the tree + 13-type + 22-type components,

            xitilde_{lm}(k, p; mu) = [k L_1^m(mu)/p]^{l mod 2} row(p)

        (the prefactor is attached in ``config_components`` / ``PJg_entries_diag``). The 22-type share is the
        algebraic evaluation of the A tables on the masters I_i(p): no
        transforms beyond the three of ``I_masters``."""
        B = B13_table(b1, b3u, self.fa, self.fb)
        A = A22_table(b1, b2u, self.fa, self.fb)
        Ktree = kaiser_components(b1, self.fa, self.fb)
        out = {}
        for ch in LOOP_COMPONENTS:
            c1, c2, c3 = B[ch]
            row = self.P * (c1 * self.K1 + c2 * self.K2 + c3 * self.K3)
            a1, a2, a3 = A[ch]
            row = row + a1 * self.I1 + a2 * self.I2 + a3 * self.I3
            if ch in Ktree:
                row = row + Ktree[ch] * self.P
            out[ch] = row
        return out

    def factorized_rows_r(self, b1):
        """[(l, m, S, row(r))] of the factorized block, the fourteen radial
        functions xi^F_{lmS}(r) of eq:src:F_split:
        xi^F_{lm}(k,r;mu) = k^2 sum_S L_S^m(mu) xi^F_{lmS}(r)."""
        C = C_table(b1, self.fa, self.fb)
        b11 = self.x1 * self.x1
        b13 = self.x1 * self.x3
        b33 = self.x3 * self.x3
        out = []
        for (l, m), d in C.items():
            for S, (c11, c13, c33) in d.items():
                row = c11 * b11 + c13 * b13 + c33 * b33
                if np.max(np.abs(row)) > 0.0:
                    out.append((l, m, S, row))
        return out

    # -------------------------------------------------- radial rows for the convolution term
    def config_components(self, b1, b2u, b3u):
        """[(l, m, S, kpow, row(r))]: the k-independent configuration-space
        component rows, xi_{lm}(k,r;mu) = sum over entries of
        k^kpow L_S^m(mu) row(r), with no transform phase
        (eq:src:assoc_hankel). A component may appear more than once (the
        loop content and the k^2 factorized structures)."""
        loop = self.loop_components_p(b1, b2u, b3u)
        out = []
        eng = self.eng
        try:
            for (l, m), row in loop.items():
                S = l % 2
                # xitilde = [k L_1^m/p]^S row(p): transform of p^{-S} row.
                eng.set_power(row * self.kg ** (-S) if S else row)
                out.append((l, m, S, S, eng.xi(0, l)))
        finally:
            eng.set_power(self.P)
        for (l, m, S, row) in self.factorized_rows_r(b1):
            out.append((l, m, S, 2, row))
        return out

    # -------------------------------------------------- the source power spectrum
    def PJg_entries_diag(self, b1, b2u, b3u):
        """[(l, m, S, kpow, val(k))]: the entries xitilde_{lmS}(k) of the diagonal
        decomposition xitilde_{lm}(k, k; mu) = sum_S L_S^m(mu) xitilde_{lmS}(k)
        (eq:src:diag_entries), with k^kpow val(k) = xitilde_{lmS}(k). Loop
        rows: S = l mod 2, kpow = 0, val = [K_l + B_lm[K_i]] P_lin + A_lm[I_i] on the
        diagonal (the k/p prefactor of the odd rows reduces to L_1^m(mu)).
        Factorized rows: S = 0, 2, kpow = 2, val = 4pi T_l[xi^F_{lmS}(r)]
        (eq:src:F_diag, no phase)."""
        loop = self.loop_components_p(b1, b2u, b3u)
        out = [(l, m, l % 2, 0, row) for (l, m), row in loop.items()]
        quad = self.factorized_rows_r(b1)
        if quad:
            rows = np.stack([row for (_l, _m, _S, row) in quad])
            ells = [l for (l, _m, _S, _row) in quad]
            Fs = self.eng.transform_back_rows(rows, ells)
            for (l, m, S, _row), F in zip(quad, Fs):
                out.append((l, m, S, 2, FOURPI * F))
        return out

    def PJg_multipoles(self, b1, b2u, b3u, ells=(0, 2, 4, 6, 8)):
        """{ell: P_Jg,ell(k)} of eq:src:PJg_eval,

            P_Jg,ell(k) = sum_{(l,m,S)} [ (2ell+1)/2 int dmu L_ell(mu) L_S^m(mu) L_l^m(mu) ]
                          xitilde_{lmS}(k),

        over the entries of ``PJg_entries_diag``. The bracket is a rational number,
        generated exactly by ``_diag_projection`` (the associated-Legendre algebra of
        ``gaunt``, as for the projection tables of Appendix D). The multipoles vanish
        for ell > 8."""
        entries = self.PJg_entries_diag(b1, b2u, b3u)
        out = {ell: np.zeros(self.kg.size) for ell in ells}
        for (l, m, S, kpow, val) in entries:
            row = val * self.kg ** kpow if kpow else val
            for ell, c in _diag_projection(l, m, S).items():
                if ell in out:
                    out[ell] = out[ell] + float(c) * row
        return out
