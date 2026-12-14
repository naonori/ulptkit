"""13-type source loop as a one-dimensional log-space Mellin convolution.

    P13_L(k) = 6 P(k) / (2pi)^3 * int dln p  p^3 P(p)  W_L(p/k),
    W_L(y)   = (2L+1)/2 int dmu L_L(mu) Jc_1(k, mu) * (closed solid-angle integral of
               Jc_3(k, p, -p) at |p| / |k| = y),

so the only cosmology-dependent step is one convolution per multipole, exactly as for the
production Btilde kernels. W_L(y) is dimensionless and scale free -- Jc_3 at the P13
configuration depends on the momenta only through their ratio and their angles -- so it is
computed once at k = 1 and reused for every P_lin. It does depend on f and on the bias,
polynomially; this test implementation recomputes it per (f, bias) rather than tabulating
the polynomial coefficients, and the cost of that step is reported separately.

The solid-angle integral is done with khat as the polar axis: the line of sight then
enters only through nhat.phat, on which the kernel is polynomial of low degree, so a
uniform azimuthal rule is spectrally accurate at a handful of nodes. The kernel has no
singularity at y = 1: the (1 - x^2)^2 factor of the third-order Jacobian vanishes fast
enough to cancel the 1/|k -/+ p|^2 poles, leaving a removable point.
"""
import numpy as np
from numpy.polynomial.legendre import Legendre

from .loops import Jc3_p13, Jc1

_KHAT = np.array([0.0, 0.0, 1.0])


def w13_kernel_table(ys, f, bias, ells=(0, 2, 4, 6, 8), nx=200, nphi=8, nmu=10,
                     leg1=None):
    """(len(ells), len(ys)) table of W_L(y), with the Jc_1 prefactor folded in.

    (f, bias) sets the Jc_3 kernel; leg1 = (f, bias) sets the Jc_1 prefactor and defaults
    to the same leg. They differ for a cross spectrum, where

        P13^{AB} = 3 P(k) [ Jc_1^A int Jc_3^B P + (A <-> B) ],

    so each Jc_1 pairs with the OTHER leg's Jc_3. Folding a leg with its own Jc_3 and
    averaging is what an auto spectrum does, and it is wrong for a cross.
    """
    f1, bias1 = (f, bias) if leg1 is None else leg1
    xg, wx = np.polynomial.legendre.leggauss(nx)
    ph = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    wph = 2.0 * np.pi / nphi
    mus, wm = np.polynomial.legendre.leggauss(nmu)
    sx = np.sqrt(1.0 - xg ** 2)
    dirs = np.stack([np.outer(sx, np.cos(ph)).ravel(),
                     np.outer(sx, np.sin(ph)).ravel(),
                     np.repeat(xg, nphi)], axis=-1)
    wang = np.repeat(wx, nphi) * wph
    kv = _KHAT.copy()

    out = np.zeros((len(ells), len(ys)))
    for j, mu in enumerate(mus):
        st = np.sqrt(max(0.0, 1.0 - mu * mu))
        nhat = np.array([st, 0.0, mu])
        c1 = float(Jc1(kv[None, :], f1, nhat, bias1)[0])
        for i, y in enumerate(ys):
            pv = y * dirs
            solid = float(np.sum(wang * Jc3_p13(kv, pv, f, nhat, bias)))
            for a, L in enumerate(ells):
                out[a, i] += wm[j] * (2 * L + 1) / 2.0 * Legendre.basis(L)(mu) * c1 * solid
    return out


def cross_kernel_table(ys, legs, ells=(0, 2, 4, 6, 8), **kw):
    """W_L(y) for a cross spectrum: the mean of the two mixed (Jc_1, Jc_3) pairings."""
    a, b = legs
    Wab = w13_kernel_table(ys, b[0], b[1], ells, leg1=a, **kw)
    if a == b:
        return Wab
    Wba = w13_kernel_table(ys, a[0], a[1], ells, leg1=b, **kw)
    return 0.5 * (Wab + Wba)


def p13_multipoles(kg, P, f, bias, ells=(0, 2, 4, 6, 8), *, table=None, ny=420,
                   **kw):
    """{L: P13_L(k)} on kg, by one log convolution per multipole.

    The convolution lags span y = exp(m dlnk) over 2N-1 lags; the kernel is evaluated on
    a coarser log-y grid and interpolated in ln y, which is safe because W_L is smooth
    (the y = 1 point is removable, not singular).
    """
    from ulptkit.ulpt.jacobian import log_convolve

    N = kg.size
    dlnk = float(np.log(kg[1] / kg[0]))
    lag = np.arange(-(N - 1), N) * dlnk
    if table is None:
        lny = np.linspace(lag[0], lag[-1], ny)
        table = (np.exp(lny), w13_kernel_table(np.exp(lny), f, bias, ells, **kw))
    from scipy.interpolate import CubicSpline

    ys, W = table
    lny = np.log(ys)
    out = {}
    for a, L in enumerate(ells):
        # Cubic in ln y, not linear: the kernel is smooth (the y = 1 point is removable),
        # so the interpolation error falls as ny^-4 instead of ny^-2 and stops being the
        # limiting term. A callable rather than a precomputed vector, because
        # log_convolve evaluates the kernel on the 2N-1 ratio lags (rectangular rule).
        spl = CubicSpline(lny, W[a], extrapolate=True)

        def kern(yy, _s=spl):
            return _s(np.log(yy))

        out[L] = 6.0 / (2.0 * np.pi) ** 3 * P * log_convolve(kg, kg ** 3 * P, kern)
    return out
