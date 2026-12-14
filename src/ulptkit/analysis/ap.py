r"""Alcock-Paczynski (AP) dilation of redshift-space power spectrum multipoles.

A trial cosmology that differs from the fiducial one used to measure the catalogue
rescales the line-of-sight and transverse separations by

    alpha_par = D_H / D_H^fid = H^fid / H,      alpha_perp = D_M / D_M^fid,

so the observed wavevector (k, mu) maps to the model wavevector (k', mu'), with
F = alpha_par / alpha_perp:

    k'  = (k / alpha_perp) sqrt(1 + mu^2 (1/F^2 - 1)),
    mu' = (mu / F) / sqrt(1 + mu^2 (1/F^2 - 1)),
    P^obs(k, mu) = 1/(alpha_perp^2 alpha_par) P^model(k', mu').

`apply_ap` reconstructs P^model(k', mu') from its input multipoles, applies this dilation,
and projects back onto the observed multipoles by Gauss-Legendre integration over mu.
numpy only.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss
from scipy.interpolate import CubicSpline

# Legendre polynomials P_ell(mu) are cheap; cache the basis objects per ell.
_LEG_CACHE: dict[int, Legendre] = {}


def _leg(ell: int) -> Legendre:
    L = _LEG_CACHE.get(ell)
    if L is None:
        L = _LEG_CACHE[ell] = Legendre.basis(ell)
    return L


class APDilation:
    r"""AP dilation of a FIXED multipole set, precomputed for repeated (alpha_perp,
    alpha_par).

    ``apply_ap`` rebuilds the k-splines of the input multipoles on every call. In a
    template fit the multipoles are fixed while the alphas change over thousands of
    optimizer evaluations, so the spline construction belongs in ``__init__`` and each
    call only evaluates. Semantics are identical to ``apply_ap`` (which delegates here).

    Parameters
    ----------
    k_in : array
        Model k grid the input multipoles are tabulated on (monotone increasing).
    multipoles : dict {ell: array}
        Model-frame multipoles P^model_ell(k_in). Each array may carry leading axes (e.g.
        a (n_basis, nk) bias-basis stack); the transform is vectorized over them and the
        last axis must be k_in.
    nmu : int
        Gauss-Legendre nodes over mu in [-1, 1]. 40 is already exact for an ell <= 4
        reconstruction at alpha = 1 and accurate to < 1e-6 for percent-level alphas;
        200 is a conservative default.

    Notes
    -----
    k' outside [k_in[0], k_in[-1]] raises, as everywhere else in the package. For
    alpha != 1 the mapped k' falls outside the input grid near the endpoints, so
    tabulate the input over a k range comfortably wider than the fit window.
    `k_dense()` spans the whole internal range and costs nothing extra; it is also the
    grid on which the convolution-free term is exact, so a template tabulated there
    reproduces the direct evaluation at alpha = 1 to rounding (1e-4 on `k_fast()`).

    The interpolation in k is a cubic spline in ln k, matching ``interp_kout`` and every
    other resampling in the package. On a grid that samples the fit window densely the
    choice does not matter (both reproduce the model to 3e-6), but a spline linear in k
    cannot follow a grid that spans decades: on the 75-point ``k_fast`` grid, which runs
    from 1e-4 to 1e2 h/Mpc, it misses the model by 6e-4 at alpha = 1, where the dilation
    is the identity and the answer should be exact (``k_dense()`` is the grid to hand
    ``TemplateModel``).
    """

    def __init__(self, k_in, multipoles: dict, *, nmu: int = 200) -> None:
        self.k_in = np.asarray(k_in, dtype=float)
        self._lnk_in = np.log(self.k_in)
        self.in_ells = sorted(multipoles)
        self._spl = {ell: CubicSpline(self._lnk_in,
                                      np.asarray(multipoles[ell], dtype=float),
                                      axis=-1) for ell in self.in_ells}
        self.nmu = int(nmu)
        self._mu, self._w = leggauss(self.nmu)

    def __call__(self, k_out, alpha_perp: float, alpha_par: float, *,
                 out_ells=None) -> dict:
        """Observed multipoles on `k_out` for one (alpha_perp, alpha_par); see
        `apply_ap`.

        out_ells defaults to the input multipoles. The model is reconstructed from the
        input set, so include every multipole that the dilation mixes into the fitted
        ones: an (0, 2) input drops the model hexadecapole that AP feeds into P0 and P2.
        Returns {ell: array of shape (..., nk_out)}, leading axes of the input preserved;
        raises when the dilated k' leaves the tabulated grid."""
        k_out = np.asarray(k_out, dtype=float)
        out_ells = list(self.in_ells if out_ells is None else out_ells)
        mu, w = self._mu, self._w

        F = alpha_par / alpha_perp
        denom = np.sqrt(1.0 + mu ** 2 * (1.0 / F ** 2 - 1.0))        # (nmu,)
        kp = (k_out[:, None] / alpha_perp) * denom[None, :]          # (nk, nmu)
        # Never extrapolate, and never clamp either: the same rule interp_kout and
        # LinearPower follow. Clipping k' here is silent and costs 31 per cent on the
        # quadrupole at alpha = (1.05, 0.95) once only 2.5 per cent of the (k, mu) nodes
        # leave the grid, which is what happens as soon as k_out reaches its edges.
        lo, hi = self.k_in[0], self.k_in[-1]
        if kp.min() < lo or kp.max() > hi:
            raise ValueError(
                f"AP dilation maps k_out onto k' in [{kp.min():.4g}, {kp.max():.4g}] "
                f"h/Mpc, outside the tabulated range [{lo:.4g}, {hi:.4g}]. Tabulate the "
                "input multipoles on a wider grid (k_dense() spans the whole internal "
                "range and costs nothing extra), or ask for a narrower k_out.")
        lnkp = np.log(kp)
        mup = (mu / F) / denom                                       # (nmu,)

        # Reconstruct P^model(k', mu') = sum_ell P^model_ell(k') L_ell(mu') on the
        # (nk, nmu) grid.
        pmu = 0.0
        for ell in self.in_ells:
            pmu = pmu + self._spl[ell](lnkp) * _leg(ell)(mup)        # (..., nk, nmu)
        pmu = pmu / (alpha_perp ** 2 * alpha_par)

        # Project back: P^obs_ell(k) = (2ell+1)/2 int_-1^1 P^obs(k, mu) L_ell(mu) dmu.
        out = {}
        for ell in out_ells:
            proj = w * _leg(ell)(mu)                                 # (nmu,)
            out[ell] = (2 * ell + 1) / 2.0 * np.einsum("...m,m->...", pmu, proj)
        return out


def apply_ap(k_in, multipoles: dict, k_out, alpha_perp: float, alpha_par: float, *,
             out_ells=None, nmu: int = 200) -> dict:
    r"""AP-dilate multipoles and return the observed multipoles on `k_out`.

    One-shot convenience wrapper over `APDilation`; when the same multipoles are dilated
    many times (fitting loops), construct an `APDilation` once and call it per alpha
    instead. See `APDilation` for parameter semantics.
    """
    return APDilation(k_in, multipoles, nmu=nmu)(k_out, alpha_perp, alpha_par,
                                                 out_ells=out_ells)


def alpha_from_distances(D_M, D_H, D_M_fid, D_H_fid):
    r"""(alpha_perp, alpha_par) from transverse and Hubble distances vs the fiducial
    cosmology.

        alpha_perp = D_M / D_M^fid,     alpha_par = D_H / D_H^fid,     D_H = c / H,

    with D_M (comoving transverse distance) and D_H both in the SAME units as their
    fiducial values. Express all four in Mpc/h so the returned alphas carry the
    h-rescaling between the trial and fiducial cosmologies (the CLASS-PT /
    velocileptors convention); the ratios are dimensionless either way. The distances
    themselves come from a background/Boltzmann code, kept outside ulptkit; this helper
    is only the (otherwise boilerplate) ratio feeding ``apply_ap``.
    """
    return D_M / D_M_fid, D_H / D_H_fid
