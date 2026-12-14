"""Brute-force one-loop auto/cross spectrum of the ULPT source, from the kernels of
``lpt``. This is the object the package obtains by subtraction.

    P22^{AB} = 2 int d^3p/(2pi)^3 Jc_2^A(p, k-p) Jc_2^B(p, k-p) P(p) P(|k-p|),
    P13^{AB} = 3 P(k) [ Jc_1^A(k) int Jc_3^B(k, p, -p) P(p) + (A <-> B) ],

with the source kernels of the companion paper,

    Y = b_1 delta_J^{(1+2+3)} + b_2u delta_J^{(2)} + b_3u delta_{J,U}^{(3)},

so that, with c2 = b1u + b2u and J_n the REAL-SPACE Jacobian kernels (the Lagrangian bias
field carries no line of sight),

    Jc_1 = b_1 + f mu_p^2,
    Jc_2 = J_2^s + c2 J_2,
    Jc_3 = J_3^s + b1u J_3 + b3u J_{3,U},
    J_{3,U}(k, p, -p) = -(2/63) k^2 (1-x^2)^2 [ 1/|k-p|^2 + 1/|k+p|^2 ],  x = khat.phat.

Quadrature convention: the polar axis is khat, NOT the line of sight. With khat as axis
the factor P(|k-p|) depends on the radial and polar variables only, so all of its
structure is resolved by the Gauss-Legendre nodes in x = khat.phat; the azimuth then
enters solely through nhat.phat, on which the kernels depend polynomially of low degree,
so a uniform azimuthal rule converges spectrally with few nodes. Putting the line of
sight on the axis instead makes P(|k-p|) azimuth-dependent and costs one to two orders of
magnitude in nodes for the same accuracy -- measured, not assumed.
"""
import numpy as np

from ulptkit.core.grids import trapezoid

from .lpt import J_kernels, L_blocks, I3

_FULL3 = frozenset([0, 1, 2])


def frame(k, mu_k):
    """(kvec, nhat) with khat as the polar axis and nhat tilted by mu_k."""
    st = np.sqrt(max(0.0, 1.0 - mu_k ** 2))
    return np.array([0.0, 0.0, k]), np.array([st, 0.0, mu_k])


def _sphere(pmag, xg, ph):
    sx = np.sqrt(1.0 - xg ** 2)
    dirs = np.stack([np.outer(sx, np.cos(ph)).ravel(),
                     np.outer(sx, np.sin(ph)).ravel(),
                     np.repeat(xg, ph.size)], axis=-1)
    return pmag[:, None, None] * dirs[None, :, :]


def J2_pair(p1, p2, f, nhat):
    """The second-order Jacobian kernel; at f = 0 it is the real-space J_2 = -(2/7) U."""
    n1 = np.linalg.norm(p1, axis=-1)
    n2 = np.linalg.norm(p2, axis=-1)
    kk = p1 + p2
    kn = np.linalg.norm(kk, axis=-1)
    mu = np.where(kn > 0, (kk @ nhat) / np.where(kn > 0, kn, 1.0), 0.0)
    mu1, mu2 = (p1 @ nhat) / n1, (p2 @ nhat) / n2
    dot = np.einsum("...i,...i->...", p1, p2)
    Q12 = dot + f * (p1 @ nhat) * (p2 @ nhat)
    U = 1.0 - (dot / (n1 * n2)) ** 2
    return ((3.0 / 14.0) * (1.0 + 2.0 * f * mu ** 2) * U
            - 0.5 * ((1.0 + f * mu1 ** 2) * (1.0 + f * mu2 ** 2)
                     - Q12 ** 2 / (n1 ** 2 * n2 ** 2)))


def Jc2(p1, p2, f, nhat, bias):
    b1u, b2u, _b3u = bias
    return J2_pair(p1, p2, f, nhat) + (b1u + b2u) * J2_pair(p1, p2, 0.0, nhat)


def Jc1(pv, f, nhat, bias):
    mu = (pv @ nhat) / np.linalg.norm(pv, axis=-1)
    return (1.0 + bias[0]) + f * mu * mu


def Jc3_p13(kv, pv, f, nhat, bias):
    """Jc_3 at the P13 configuration (k, p, -p), batched over pv."""
    b1u, _b2u, b3u = bias
    N = pv.shape[0]
    kvb = np.broadcast_to(kv, (N, 3))
    mom = [kvb, pv, -pv]
    Js, _ = J_kernels(mom, f, nhat)
    out = Js[_FULL3]
    if b1u:
        J0, _ = J_kernels(mom, 0.0, nhat)
        out = out + b1u * J0[_FULL3]
    if b3u:
        k = np.linalg.norm(kv)
        pn = np.linalg.norm(pv, axis=-1)
        x = (pv @ kv) / (pn * k)
        km = np.sum((kvb - pv) ** 2, axis=-1)
        kp = np.sum((kvb + pv) ** 2, axis=-1)
        out = out - (2.0 / 63.0) * b3u * k ** 2 * (1.0 - x ** 2) ** 2 * (1.0 / km + 1.0 / kp)
    return out


# ---------------------------------------------------------------- loop integrals
def p22(k, mu_k, Plin, legs, npr=500, nx=250, nphi=8, pmin=1e-4, pmax=1e2):
    """legs = [(f_A, bias_A), (f_B, bias_B)]; equal legs give the auto spectrum."""
    kv, nhat = frame(k, mu_k)
    xg, wx = np.polynomial.legendre.leggauss(nx)
    ph = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    w = np.repeat(wx, nphi) * (2.0 * np.pi / nphi)
    lp = np.linspace(np.log(pmin), np.log(pmax), npr)
    pv = _sphere(np.exp(lp), xg, ph)                       # (npr, nang, 3)
    qv = kv - pv
    qn = np.linalg.norm(qv, axis=-1)
    good = (qn > pmin) & (qn < pmax)
    JA = Jc2(pv, qv, legs[0][0], nhat, legs[0][1])
    JB = JA if legs[0] == legs[1] else Jc2(pv, qv, legs[1][0], nhat, legs[1][1])
    # Plin never extrapolates, so it is evaluated only where the point is kept.
    integ = np.where(good, w * JA * JB * Plin(np.where(good, qn, pmin)), 0.0).sum(axis=1)
    integ = integ * np.exp(lp) ** 3 * Plin(np.exp(lp))
    return 2.0 * trapezoid(integ, lp) / (2.0 * np.pi) ** 3


def p13(k, mu_k, Plin, legs, npr=300, nx=80, nphi=6, pmin=1e-4, pmax=1e2, chunk=40):
    kv, nhat = frame(k, mu_k)
    xg, wx = np.polynomial.legendre.leggauss(nx)
    ph = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    w = np.repeat(wx, nphi) * (2.0 * np.pi / nphi)
    lp = np.linspace(np.log(pmin), np.log(pmax), npr)
    acc = {0: np.zeros(npr), 1: np.zeros(npr)}
    for s in range(0, npr, chunk):
        sl = slice(s, min(s + chunk, npr))
        pv = _sphere(np.exp(lp[sl]), xg, ph)
        flat = pv.reshape(-1, 3)
        for leg in (0, 1):
            if leg == 1 and legs[0] == legs[1]:
                acc[1][sl] = acc[0][sl]
                continue
            J3 = Jc3_p13(kv, flat, legs[leg][0], nhat, legs[leg][1])
            acc[leg][sl] = (J3.reshape(pv.shape[:2]) * w).sum(axis=1)
    pm = np.exp(lp)
    Ik = {leg: trapezoid(acc[leg] * pm ** 3 * Plin(pm), lp) / (2.0 * np.pi) ** 3
          for leg in (0, 1)}
    kb = kv[None, :]
    c1 = {leg: float(Jc1(kb, legs[leg][0], nhat, legs[leg][1])[0]) for leg in (0, 1)}
    return 3.0 * Plin(k) * (c1[0] * Ik[1] + c1[1] * Ik[0])


def source_multipoles_brute(k, Plin, legs, ells=(0, 2, 4, 6, 8), nmu=14, **kw):
    """Legendre multipoles in mu_k of P22 + P13, by quadrature over mu."""
    mus, wm = np.polynomial.legendre.leggauss(nmu)
    vals = np.array([p22(k, m, Plin, legs, **{n: v for n, v in kw.items()
                                              if n in p22.__code__.co_varnames})
                     + p13(k, m, Plin, legs, **{n: v for n, v in kw.items()
                                                if n in p13.__code__.co_varnames})
                     for m in mus])
    from numpy.polynomial.legendre import Legendre
    return {l: float((2 * l + 1) / 2.0 * np.sum(wm * Legendre.basis(l)(mus) * vals))
            for l in ells}
