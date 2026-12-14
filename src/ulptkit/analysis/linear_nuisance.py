r"""Analytic elimination of the parameters a model is linear in.

A model that is linear in a subset of its parameters does not have to sample them: at
fixed values of the remaining ones the inner optimization is a small linear solve, and
the marginalization is a Gaussian integral. Here that subset is (b3u, N_eps), so a chain
over the ULPT bias sector runs in two dimensions instead of four.

Nothing in this module knows what the basis rows mean. It takes a design matrix and a
covariance, so the same routines apply to any model with linear nuisances.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------
def profile_linear_chi2(residual, cinv, design, prior_prec=None):
    r"""(chi2_min, theta_hat): chi^2 exactly minimized over linear parameters theta.

    For r = d - m0 and m = m0 + design @ theta,

        theta_hat = F^{-1} b,  chi2_min = r^T Cinv r - b^T F^{-1} b,
        F = design^T Cinv design (+ prior_prec),  b = design^T Cinv r."""
    T = np.asarray(design, dtype=float)
    r = np.asarray(residual, dtype=float)
    cinv = np.asarray(cinv, dtype=float)
    cinvT = cinv @ T
    F = T.T @ cinvT
    if prior_prec is not None:
        F = F + np.asarray(prior_prec, dtype=float)
    b = cinvT.T @ r
    theta = np.linalg.solve(F, b)
    return float(r @ cinv @ r - b @ theta), theta


def gaussian_marginal_chi2(residual, cinv, design, prior_prec=None) -> float:
    r"""Effective chi^2 with the linear parameters analytically marginalized:

        chi^2_eff = r^T Cinv r - b^T F^{-1} b + ln|F|,

    the ln|F| Occam term retained because F depends on the design matrix (hence on
    cosmology). prior_prec is the Gaussian prior precision (None or 0 = flat)."""
    T = np.asarray(design, dtype=float)
    r = np.asarray(residual, dtype=float)
    cinv = np.asarray(cinv, dtype=float)
    cinvT = cinv @ T
    F = T.T @ cinvT
    if prior_prec is not None:
        F = F + np.asarray(prior_prec, dtype=float)
    b = cinvT.T @ r
    _, logdet = np.linalg.slogdet(F)
    return float(r @ cinv @ r - b @ np.linalg.solve(F, b) + logdet)


def bias_linear_design(basis, fit_ells, b1u, b2u, *, shot_design=None):
    r"""(m0, design) of the bias model at fixed (b1u, b2u), linear in (b3u, N).

    ``basis`` is a per-ell 8-row basis on the data k grid {ell: (8, nk)}. Returns the
    theta = 0 model and the (nbins, 2) design matrix [d/d b3u, d/d N], with the
    multipoles concatenated in fit_ells order.

    shot_design is the response of the data to one unit of N, as {ell: array}. The
    default is the white auto convention, N on the monopole and nothing elsewhere. It is
    WRONG for the real--redshift cross, whose self-pair term is damped along the line of
    sight and therefore reaches every even multipole: pass
    ``cross_shot_multipoles(k, fit_ells, N=1.0)`` there. A tagged cross ``BiasBasis`` is
    refused by the check below. A plain dict of the same rows carries no tag and is
    accepted instead, and the fit then returns a wrong b3u with nothing raised."""
    fit_ells = list(fit_ells)
    kind = getattr(basis, "kind", None)
    if kind == "cross" and shot_design is None:
        raise ValueError(
            "this is the cross basis, whose shot noise is not white, but no shot_design "
            "was given. Pass shot_design=cross_shot_multipoles(k, fit_ells, N=1.0). "
            "Falling back to the white column would return a wrong b3u without raising.")
    b1 = 1.0 + b1u
    c0 = np.array([1.0, b1, b1 * b1, b2u, b1 * b2u, b2u * b2u, 0.0, 0.0])
    e_b3u = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, b1])
    m0, t_b3u, t_N = [], [], []
    for ell in fit_ells:
        B = np.asarray(basis[ell], dtype=float)
        m0.append(c0 @ B)
        t_b3u.append(e_b3u @ B)
        if shot_design is None:
            t_N.append(np.ones(B.shape[1]) if ell == 0 else np.zeros(B.shape[1]))
        else:
            col = np.asarray(shot_design[ell], dtype=float)
            if col.shape != (B.shape[1],):
                raise ValueError(f"shot_design[{ell}] has shape {col.shape}, "
                                 f"expected {(B.shape[1],)}")
            t_N.append(col)
    return np.concatenate(m0), np.column_stack([np.concatenate(t_b3u),
                                                np.concatenate(t_N)])


def _check_data(basis, data_vec, fit_ells, k=None) -> None:
    """Refuse a data vector that does not match the basis it is being fitted against."""
    # The closed-form nuisances are the eight-monomial redshift-space sector, so the basis
    # has to be keyed by multipole. A real-space basis is one bare (nmono, nk) array, and
    # indexing it by ell silently yields a row instead of a multipole; without this the
    # failure is an IndexError from deep inside, naming nothing.
    if hasattr(basis, "bias_basis"):
        raise ValueError(
            "the nuisance helpers take a bias basis, not a model: build it first with "
            "bias_basis(k, ells) or cross_bias_basis(k, ells).")
    if not hasattr(basis, "keys"):
        raise ValueError(
            "the nuisance helpers take a redshift-space bias basis keyed by multipole, "
            "{ell: (8, nk)}, from bias_basis or cross_bias_basis; got a bare array of "
            f"shape {np.shape(basis)}. The real-space basis is a different object and "
            "its (b3u, N) sector is not this one.")
    nbin = sum(np.asarray(basis[ell]).shape[1] for ell in fit_ells)
    n = np.asarray(data_vec).size
    if n != nbin:
        raise ValueError(
            f"data_vec has {n} bins but the basis has {nbin} over fit_ells={tuple(fit_ells)}. "
            "The multipoles are concatenated in fit_ells order.")
    kb = getattr(basis, "k", None)
    if k is not None and kb is not None:
        k = np.atleast_1d(np.asarray(k, dtype=float))
        if k.shape != kb.shape or not np.allclose(k, kb, rtol=1e-12):
            raise ValueError(
                "the data k grid differs from the one the basis was tabulated on. With "
                "matching lengths this would otherwise fit one spectrum against another "
                "spectrum's wavenumbers and return a finite chi^2.")


def profile_bias_chi2(basis, data_vec, cinv, fit_ells, b1u, b2u, *, shot_design=None,
                      k=None):
    """(chi2_min, b3u_hat, N_hat) at fixed (b1u, b2u): the inner optimization over the
    linear pair is a 2x2 solve.

    basis is a redshift-space ``BiasBasis`` from ``bias_basis`` or ``cross_bias_basis``
    (a model, or the bare real-space array, raises). data_vec has shape (n_ell * nk,) and
    cinv (n_ell * nk, n_ell * nk), both in the ``stack_multipoles(..., fit_ells)`` order.
    shot_design is the response to N = 1 as {ell: (nk,)}; the default is the white auto
    column (one on the monopole), which is wrong for the real--redshift cross, so pass
    ``cross_shot_multipoles(k, fit_ells, N=1.0)`` there (a tagged cross basis without it
    raises), and pass a windowed design when the data are windowed. Pass k to have the
    data grid checked against the basis grid; without it that check is skipped. The
    likelihood is Gaussian with a covariance independent of the pair."""
    _check_data(basis, data_vec, fit_ells, k)
    m0, T = bias_linear_design(basis, fit_ells, b1u, b2u, shot_design=shot_design)
    r = np.asarray(data_vec, dtype=float) - m0
    chi2, theta = profile_linear_chi2(r, cinv, T)
    return chi2, float(theta[0]), float(theta[1])


def marginal_bias_chi2(basis, data_vec, cinv, fit_ells, b1u, b2u, *,
                       b3u_sig=None, N_sig=None, shot_design=None, k=None) -> float:
    """Chi^2 with (b3u, N) analytically marginalized at fixed (b1u, b2u); each of the
    symmetric Gaussian priors N(0, sig^2) becomes improper flat when None.

    Returns r^T Cinv r - b^T F^{-1} b + ln|F|, with F = T^T Cinv T + prior precision and
    b = T^T Cinv r: minus twice the log marginal likelihood up to a constant independent
    of the model. The prior normalization and the 2 pi factors are dropped, so with
    improper flat priors the value is not an absolute evidence. Changing a prior changes
    both the quadratic term and ln|F|. The other arguments are as in
    ``profile_bias_chi2``."""
    _check_data(basis, data_vec, fit_ells, k)
    m0, T = bias_linear_design(basis, fit_ells, b1u, b2u, shot_design=shot_design)
    r = np.asarray(data_vec, dtype=float) - m0
    prior = np.zeros((2, 2))
    if b3u_sig is not None:
        prior[0, 0] = 1.0 / b3u_sig ** 2
    if N_sig is not None:
        prior[1, 1] = 1.0 / N_sig ** 2
    return gaussian_marginal_chi2(r, cinv, T, prior)
