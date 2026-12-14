"""Kernel-level identities of the redshift-space mapping.

(1) The full second-order redshift-space density kernel built from the order-dependent
    mapping, ktilde_2 . L_2 + (ktilde_1 . L_1)(ktilde_1 . L_1), must equal 2 Z_2 with
    Z_2 the standard RSD SPT kernel (Scoccimarro 1999) -- an external reference derived
    by an entirely independent route.
(2) The 13-type kernels Btilde_l of the SPT reference against the direct
    full-solid-angle integral of the symmetrized Z_3.
"""
import numpy as np
import pytest


RNG = np.random.default_rng(20260804)


def _unit(v):
    return v / np.linalg.norm(v)


def _U(a, b):
    return 1.0 - (_unit(a) @ _unit(b)) ** 2


def _S2(a, b):
    return (3.0 / 7.0) * _U(a, b)


def _L1(p):
    return p / (p @ p)


def _L2vec(p1, p2):
    k = p1 + p2
    return k / (k @ k) * _S2(p1, p2)


def _J2s(f, n, p1, p2):
    """J_2^s(p1, p2): (1/2) K_2(mu_k) S_2 - (1/2)[K_1 K_1 - Q^2/(p1^2 p2^2)]."""
    k = p1 + p2
    mu = (k @ n) / np.linalg.norm(k)
    mu1 = (p1 @ n) / np.linalg.norm(p1)
    mu2 = (p2 @ n) / np.linalg.norm(p2)
    Q = p1 @ p2 + f * (n @ p1) * (n @ p2)
    return (0.5 * (1.0 + 2.0 * f * mu ** 2) * _S2(p1, p2)
            - 0.5 * ((1.0 + f * mu1 ** 2) * (1.0 + f * mu2 ** 2)
                     - Q ** 2 / ((p1 @ p1) * (p2 @ p2))))


def _Z2(f, n, p1, p2):
    """Scoccimarro 1999: Z_2 = F_2 + f mu^2 G_2 + (f mu k/2)[mu1/p1 Z1(mu2) + <->]."""
    k = p1 + p2
    kk = np.linalg.norm(k)
    mu = (k @ n) / kk
    mu1 = (p1 @ n) / np.linalg.norm(p1)
    mu2 = (p2 @ n) / np.linalg.norm(p2)
    c = _unit(p1) @ _unit(p2)
    r = np.linalg.norm(p1) / np.linalg.norm(p2)
    F2 = 5.0 / 7.0 + 0.5 * c * (r + 1.0 / r) + 2.0 / 7.0 * c * c
    G2 = 3.0 / 7.0 + 0.5 * c * (r + 1.0 / r) + 4.0 / 7.0 * c * c
    Z1 = lambda m: 1.0 + f * m * m
    return (F2 + f * mu * mu * G2
            + 0.5 * f * mu * kk * (mu1 / np.linalg.norm(p1) * Z1(mu2)
                                   + mu2 / np.linalg.norm(p2) * Z1(mu1)))


def _R(f, n, order):
    return np.eye(3) + order * f * np.outer(n, n)


def test_second_order_density_kernel_equals_Z2():
    """ktilde_2 . L_2 + (ktilde_1 . L_1)(ktilde_1 . L_1) = 2 Z_2 to machine precision."""
    worst = 0.0
    for _ in range(60):
        f = RNG.uniform(0.0, 1.2)
        n = _unit(RNG.normal(size=3))
        p1, p2 = RNG.normal(size=3), RNG.normal(size=3)
        k = p1 + p2
        kt1 = _R(f, n, 1) @ k
        kt2 = _R(f, n, 2) @ k
        cmap = (kt2 @ _L2vec(p1, p2)) + (kt1 @ _L1(p1)) * (kt1 @ _L1(p2))
        worst = max(worst, abs(cmap - 2.0 * _Z2(f, n, p1, p2)))
    assert worst < 1e-10


def test_J2s_f0_limit():
    """J_2^s(f = 0) = -(2/7) U."""
    worst = 0.0
    for _ in range(30):
        n = _unit(RNG.normal(size=3))
        p1, p2 = RNG.normal(size=3), RNG.normal(size=3)
        worst = max(worst, abs(_J2s(0.0, n, p1, p2) + (2.0 / 7.0) * _U(p1, p2)))
    assert worst < 1e-13


# ----------------------------------------------------------------------
# (3) The 13-type table against a direct quadrature of the symmetrized Z_3.
#
# The published specialized Z_3(k, p, -p) is a one-sided representative of the loop
# integrand (it is not even in p; the symmetrized kernel is its p-even part). The
# Btilde closed forms of ``_sptcoeffs`` come from integrating it over the FULL solid
# angle, which is exact. At f = 0 the real-space SPT loop pins that step; this test
# pins it at f != 0 directly:
#
#   Z_3^sym(k, p, -p) = [F_3^sym + f mu^2 G_3^sym] + (1/2)[tail(p) + tail(-p)],
#
# the bracket being manifestly even in p, is integrated over Omega_p and projected onto
# Legendre multipoles in mu, and compared with btilde_ell shape by shape. F_3/G_3 come
# from an independently coded EdS recursion, so nothing on the SPT side is imported.
# ----------------------------------------------------------------------
from itertools import permutations

from numpy.polynomial.legendre import leggauss, legval

from ulptkit.ulpt.spt_coeffs import btilde_ell

_NX, _NPHI, _NMU = 400, 48, 24
_EPS = 1e-5          # regularizes the degenerate (p, -p) pair in the F_3/G_3 recursion


def _vdot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _FG_rec(ps):
    """Unsymmetrized EdS F_n/G_n recursion, vectorized over leading axes."""
    n = len(ps)
    if n == 1:
        one = np.ones(np.shape(ps[0])[:-1])
        return one, one
    F = 0.0
    G = 0.0
    for m in range(1, n):
        k1 = sum(ps[:m])
        k2 = sum(ps[m:])
        _Fm, Gm = _FG_rec(ps[:m])
        Fn, Gn = _FG_rec(ps[m:])
        a = _vdot(k1 + k2, k1) / _vdot(k1, k1)
        k12 = k1 + k2
        b = _vdot(k12, k12) * _vdot(k1, k2) / (2.0 * _vdot(k1, k1) * _vdot(k2, k2))
        pref = Gm / ((2 * n + 3) * (n - 1))
        F = F + pref * ((2 * n + 1) * a * Fn + 2 * b * Gn)
        G = G + pref * (3 * a * Fn + 2 * n * b * Gn)
    return F, G


def _FGsym(ps):
    F = 0.0
    G = 0.0
    prs = list(permutations(range(len(ps))))
    for pi in prs:
        Fi, Gi = _FG_rec(tuple(ps[i] for i in pi))
        F = F + Fi
        G = G + Gi
    return F / len(prs), G / len(prs)


def _brute_proj(y, ell, f, b1, xg, wx, phig, mug, wmu):
    """(2l+1)/2 int dmu L_l(mu) Z_1(mu) 6 <Z_3^sym(k, p, -p)>_{Omega_p}, k = zhat."""
    # even part: F_3^sym + f mu^2 G_3^sym, a function of (y, x) only
    kx = np.zeros((xg.size, 3))
    kx[:, 2] = 1.0
    px = np.stack([y * np.sqrt(1 - xg ** 2), np.zeros(xg.size), y * xg], axis=-1)
    F3, G3 = _FGsym((kx, px, -px + _EPS * np.array([0.3, 0.7, -0.2])))
    F3 = 0.5 * np.sum(wx * F3)
    G3 = 0.5 * np.sum(wx * G3)

    X = xg[:, None]
    PH = phig[None, :]
    st = np.sqrt(1 - X ** 2)
    p = np.stack([y * st * np.cos(PH) * np.ones_like(PH),
                  y * st * np.sin(PH) * np.ones_like(PH),
                  y * X * np.ones_like(PH)], axis=-1)
    k = np.zeros(p.shape)
    k[..., 2] = 1.0
    F2km, G2km = _FGsym((k, -p))

    out = 0.0
    for mu, w in zip(mug, wmu):
        n = np.array([np.sqrt(max(0.0, 1 - mu ** 2)), 0.0, mu])
        q = k - p
        ap = _vdot(p, n) / _vdot(p, p)
        qn = _vdot(q, n) / _vdot(q, q)
        # <tail(p)> = <tail(-p)> under the full-sphere average, so one side suffices
        tail = ((2 / 3) * f ** 2 * mu ** 2 * ap * qn * G2km
                + (2 / 3) * b1 * f * mu * qn * G2km
                + (2 / 3) * f * mu * F2km * ap
                - (1 / 6) * f ** 3 * mu ** 4 * ap ** 2
                - (1 / 6) * b1 * f ** 2 * mu ** 2 * ap ** 2)
        tail = 0.5 * np.sum(wx * tail.mean(axis=1))
        z3 = b1 * F3 + f * mu ** 2 * G3 + tail
        out += w * legval(mu, [0.0] * ell + [1.0]) * (b1 + f * mu ** 2) * 6.0 * z3
    return (2 * ell + 1) / 2.0 * out


@pytest.mark.parametrize("ell", [0, 2, 4])
def test_p13_table_vs_brute_force_Z3sym(ell):
    """Btilde_l(y) shapes against the direct full-solid-angle integral of Z_3^sym.

    The IR removal shifts Btilde by an l-dependent constant, so differences in y are
    compared; the single overall normalization (504, the P13 convention) is fixed once
    on the f = 0 monopole. The floor is the O(eps) regularization of the degenerate
    momentum pair, not the table."""
    f, b1 = 0.73, 1.0
    ys = np.array([0.35, 0.7, 1.6, 3.0])
    xg, wx = leggauss(_NX)
    phig = np.linspace(0.0, 2.0 * np.pi, _NPHI, endpoint=False)
    mug, wmu = leggauss(_NMU)
    args = (xg, wx, phig, mug, wmu)

    # normalization from the f = 0 monopole (pure real-space P13, already pinned)
    bt0 = np.array([btilde_ell(np.array([y]), ell=0, f=0.0, b1=1.0, b3u=0.0)[0]
                    for y in ys])
    pj0 = np.array([y ** 2 * _brute_proj(y, 0, 0.0, 1.0, *args) for y in ys])
    C = np.polyfit(pj0, bt0, 1)[0]
    assert abs(C / 504.0 - 1.0) < 1e-4, f"unexpected P13 normalization C = {C}"

    bt = np.array([btilde_ell(np.array([y]), ell=ell, f=f, b1=b1, b3u=0.0)[0]
                   for y in ys])
    pj = np.array([y ** 2 * _brute_proj(y, ell, f, b1, *args) for y in ys])
    dbt = bt - bt[0]
    dpj = C * (pj - pj[0])
    rel = np.max(np.abs(dbt - dpj) / np.maximum(np.abs(dbt), 1e-30))
    assert rel < 1e-3, f"ell={ell}: 13-type table vs brute force, worst rel {rel:.2e}"
