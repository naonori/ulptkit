r"""Fixed-template forward model for the redshift-space multipoles.

At a fixed fiducial ``(P_lin, f)`` the eight-monomial bias basis is computed once. A fit
iteration then only

  1. AP-dilates the eight basis rows for the trial ``(alpha_perp, alpha_par)`` -- no loop
     integral reruns, because the basis is alpha independent and the dilation is a
     resampling of it;
  2. contracts them with the eight bias monomials, plus a shot-noise constant -- a
     length-8 dot product.

That is the compressed, fixed-template analysis: the expensive part happens once, and the
bias sector is linear algebra. Window convolution is deliberately left to the caller,
since a survey window is a linear operator on the basis rows: dilate, convolve, *then*
contract, so the window sees the same object the theory does.
"""
from __future__ import annotations

import numpy as np

from ..ulpt.bias import BiasBasis, rsd_bias_basis, rsd_monomials
from .ap import APDilation


def stack_multipoles(multipoles: dict, fit_ells) -> np.ndarray:
    """Concatenate {ell: array} into the flat data-vector layout the chi^2 helpers expect.

    The `fit_ells` ORDER defines the layout, and the matching precision matrix must be
    ordered the same way. Build the data vector with this function so the convention holds
    by construction: shapes are checked downstream, but an ordering mistake cannot be
    detected after the fact.
    """
    return np.concatenate([np.asarray(multipoles[ell], dtype=float) for ell in fit_ells])


class TemplateModel:
    """Precomputed bias basis plus AP dilation at a fixed (P_lin, f).

    Takes `(plin, f)`, NOT an existing model: the basis is built here, so a
    ``RedshiftSpaceULPT`` you already hold is not reused and its cost is paid again
    (of order a second). Passing a model as `plin` raises a `TypeError`.

    Parameters
    ----------
    plin : LinearPower
    f : float
        The template growth rate, held fixed.
    k_model : array
        Grid to tabulate the basis on. Make it comfortably wider than the fit window, so
        that AP dilation never has to clip a physical scale (see ``APDilation``).
    ells : sequence of int
        Multipoles tabulated in the model frame. Include every multipole that the AP
        dilation mixes into the fitted ones, e.g. (0, 2, 4) for a fit of (0, 2).
    conv_order : int
        Truncation order of the convolution series, as in ``RedshiftSpaceULPT``.
    nmu : int
        Gauss-Legendre nodes for the AP projection.
    """

    def __init__(self, plin, f: float, k_model, ells=(0, 2, 4), *, conv_order: int = 3,
                 nmu: int = 200) -> None:
        from ..api import RedshiftSpaceULPT
        from ..core.grids import LinearPower

        if isinstance(plin, RedshiftSpaceULPT):
            raise TypeError(
                "TemplateModel takes (plin, f, k_model, ells) and builds its own model; "
                "pass the LinearPower (or the (k, P) pair), not a RedshiftSpaceULPT.")
        if not isinstance(plin, LinearPower) and len(plin) != 2:
            raise TypeError("plin must be a LinearPower or a (k, P) pair.")
        if np.ndim(f) != 0:
            raise TypeError(
                f"f must be a scalar growth rate; got an array of shape "
                f"{np.shape(f)}. TemplateModel takes (plin, f, k_model, ells) and does "
                "not accept a model instance, so a RedshiftSpaceULPT passed as plin "
                "would land the k grid here.")
        self.f = float(f)
        self.ells = tuple(ells)
        self.k_model = np.asarray(k_model, dtype=float)
        model = RedshiftSpaceULPT(plin, f=self.f, conv_order=conv_order)
        self.basis = rsd_bias_basis(model, self.k_model, self.ells)
        # The basis splines do not depend on alpha: build once, dilate many times.
        self._dilate = APDilation(self.k_model, self.basis, nmu=nmu)

    def ap_basis(self, k_out, alpha_perp: float = 1.0, alpha_par: float = 1.0) -> BiasBasis:
        """AP-dilate the eight basis rows onto `k_out`: {ell: (8, nk_out)}, tagged with
        the kind of the parent basis and with `k_out`, so that the nuisance helpers can
        check the data grid against it."""
        rows = self._dilate(k_out, alpha_perp, alpha_par, out_ells=self.ells)
        return BiasBasis(rows, kind=self.basis.kind, k=k_out, ells=self.ells)

    def combine(self, ap_basis: dict, *, b1u: float = 0.0, b2u: float = 0.0,
                b3u: float = 0.0, N: float = 0.0) -> dict:
        """Contract a dilated (and, if used, window-convolved) basis with the monomials.

        N is added after the dilation, so it is the observed-frame white amplitude on the
        monopole; the AP volume factor does not act on it."""
        c = np.asarray(rsd_monomials(b1u, b2u, b3u), dtype=float)
        out = {ell: c @ np.asarray(ap_basis[ell]) for ell in ap_basis}
        if N != 0.0 and 0 in out:
            out[0] = out[0] + N
        return out

    def model(self, k_out, *, b1u: float = 0.0, b2u: float = 0.0, b3u: float = 0.0,
              alpha_perp: float = 1.0, alpha_par: float = 1.0, N: float = 0.0) -> dict:
        """The full forward model at the fixed template. Bias is keyword-only, as it is
        on both model classes."""
        return self.combine(self.ap_basis(k_out, alpha_perp, alpha_par),
                            b1u=b1u, b2u=b2u, b3u=b3u, N=N)
