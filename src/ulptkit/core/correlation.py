r"""Correlation-function multipoles: P_ell(k) -> xi_ell(s), standard convention.

    xi_ell(s) = i^ell / (2 pi^2) int dk k^2 j_ell(k s) P_ell(k)

Even ell only, which is all ULPT produces: i^ell = (-1)^{ell/2} is then a real sign and
xi_ell is real. The transform runs on the shared FFTLog grid, so the input must cover the
full range -- the never-extrapolate policy applies here too, and a short table raises
rather than being padded.

A white shot-noise constant contributes only at zero separation, so the auto-spectrum
``N`` never has to be subtracted before transforming. The real--redshift cross shot noise
is not white and does contribute at s > 0; transform it with the deterministic part or
not at all, but do not mix the two conventions.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .grids import k_dense
from .fftlog import FFTLogEngine


def _spline_logk(k, y, kout):
    """Cubic in log k, on the values themselves (they change sign, so not in log y)."""
    return CubicSpline(np.log(np.asarray(k, dtype=float)), np.asarray(y, dtype=float))(
        np.log(kout))


def pk2xi(k, P_ell, ell: int = 0):
    """(s, xi_ell(s)) from a single multipole tabulated on `k`
    (eq:form:xi_multipole; the model's own prediction is transformed as it is).

    The transform always runs on the shared dense grid ``k_dense()``: the FFTLog engine
    requires a log-uniform grid, and routing every construction through ``k_dense``
    is what guarantees that precondition package-wide.

    Returns (s, xi): s in Mpc/h, increasing, on the engine's reciprocal grid, and
    xi_ell(s) dimensionless with the same shape.
    """
    ell = int(ell)
    if ell % 2:
        raise ValueError(f"pk2xi supports even ell only (i^ell must be real); got {ell}")
    kd = k_dense()
    k = np.asarray(k, dtype=float)
    rtol = 1e-12
    if k[0] > kd[0] * (1.0 + rtol) or k[-1] < kd[-1] * (1.0 - rtol):
        raise ValueError(
            f"extrapolation detected: input k = [{k[0]:.3e}, {k[-1]:.3e}] does not cover "
            f"the transform grid [{kd[0]:.3e}, {kd[-1]:.3e}]. Evaluate the multipole on a "
            "full-range grid such as k_dense().")
    Pd = _spline_logk(k, P_ell, kd)
    eng = FFTLogEngine(kd)
    eng.set_power(Pd)
    sign = -1.0 if ell % 4 == 2 else 1.0                    # i^ell, even ell
    return eng.r, sign * eng.xi(0, ell)


def xi_multipoles(k, multipoles: dict, s=None):
    """(s, {ell: xi_ell(s)}) from {ell: P_ell(k)}, on one output separation grid.

    ALWAYS a pair, never the dict alone: write ``s, xi = xi_multipoles(...)``. With `s`
    given, the multipoles are interpolated onto it and it comes back unchanged; with `s`
    omitted the engine's own reciprocal grid takes its place, and there is no other way
    to learn what that grid was. s is in Mpc/h and each xi_ell has its shape; a requested
    s outside the transform grid raises.
    """
    out, r = {}, None
    for ell, P in multipoles.items():
        r, xi = pk2xi(k, P, ell)
        out[ell] = xi
    if s is None:
        return r, out
    s = np.atleast_1d(np.asarray(s, dtype=float))
    # min/max, not s[0]/s[-1]: the input is not required to be sorted, and an interior
    # out-of-range point must raise, not extrapolate (never-extrapolate policy).
    if s.min() < r[0] or s.max() > r[-1]:
        raise ValueError(f"s outside the transform grid [{r[0]:.3e}, {r[-1]:.3e}]")
    return s, {ell: CubicSpline(r, xi)(s) for ell, xi in out.items()}
