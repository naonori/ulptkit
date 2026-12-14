"""Integrating out the linear nuisances (b3u, N) in closed form.

The spectrum is linear in the third-order bias and in the stochastic amplitude, so at
fixed (b1u, b2u) the chi^2 is quadratic in that pair and both the frequentist and the
Bayesian treatment reduce to a 2x2 solve. Two helpers do it exactly:

    profile_bias_chi2   chi^2 at the best-fit (b3u, N), for a profile likelihood
    marginal_bias_chi2  chi^2 with (b3u, N) integrated out, Occam term included

Neither samples anything, so a chain over (b1u, b2u, f, alpha, ...) never has to carry
the two linear directions. The priors are optional: None means improper flat.

This script builds a synthetic data vector from the model itself, so the recovered
values should return the input.
"""
import numpy as np

import plin_planck18
from ulptkit import LinearPower, RedshiftSpaceULPT
from ulptkit.analysis import marginal_bias_chi2, profile_bias_chi2


def main():
    # Planck 2018 from CLASS, with the growth rate CLASS reports at this redshift.
    k_lin, P_lin, f = plin_planck18.load(z=0.5)
    lin = LinearPower(k_lin, P_lin)
    model = RedshiftSpaceULPT(lin, f=f)
    k = np.geomspace(0.02, 0.2, 20)
    fit_ells = (0, 2)

    b1u, b2u, b3u, N = 0.8, 0.3, -0.15, 2500.0
    basis = model.bias_basis(k, fit_ells)

    # Synthetic data: the model at the truth, with a diagonal covariance.
    truth = model.multipoles_fast(k, fit_ells, b1u=b1u, b2u=b2u, b3u=b3u, N=N)
    data = np.concatenate([truth[ell] for ell in fit_ells])
    sigma = 0.02 * np.abs(data)
    cinv = np.diag(1.0 / sigma ** 2)

    chi2, b3u_hat, N_hat = profile_bias_chi2(basis, data, cinv, fit_ells, b1u, b2u)
    print(f"profile : chi2 = {chi2:.3e}   b3u = {b3u_hat:+.4f} (input {b3u:+.4f})"
          f"   N = {N_hat:.1f} (input {N:.1f})")

    flat = marginal_bias_chi2(basis, data, cinv, fit_ells, b1u, b2u)
    tight = marginal_bias_chi2(basis, data, cinv, fit_ells, b1u, b2u,
                               b3u_sig=0.5, N_sig=500.0)
    print(f"marginal: flat priors {flat:+.3f}   with priors {tight:+.3f}")
    print("  (a prior the data pull against changes both the quadratic term and the"
          " ln|F| Occam term)")

    # Off the truth in b1u, the profile chi^2 rises and the linear pair absorbs what it
    # can -- which is why their fitted values are conditional on the rest of the model
    # and should not be read as physical measurements.
    for db in (-0.05, 0.0, 0.05):
        c, b3, Nn = profile_bias_chi2(basis, data, cinv, fit_ells, b1u + db, b2u)
        print(f"  b1u = {b1u + db:.2f}: chi2 = {c:9.2f}   b3u -> {b3:+.3f}   N -> {Nn:8.1f}")


if __name__ == "__main__":
    main()
