"""Fixed-template fit: recover (alpha_perp, alpha_par) with the bias handled in closed form.

The template is built once at a fiducial (P_lin, f), which stay fixed: this is a
geometric fit, not a full-shape one. Each trial (alpha_perp, alpha_par) only AP-dilates
the eight precomputed basis rows and contracts them with the bias monomials, so the loop
integrals never rerun. Of the four bias parameters, (b3u, N) enter linearly, so they are
profiled out exactly rather than searched -- the optimizer sees (alpha_perp, alpha_par,
b1u, b2u) only.

The data here are generated from the template itself at a known alpha, so the fit should
return the input. Replace them with a measurement and add your survey window as a linear
operator on ``ap_basis`` before contracting, windowing the shot design the same way
(README, "What ulptkit does not do").
"""
import numpy as np
from scipy.optimize import minimize

import plin_planck18
from ulptkit import LinearPower, k_dense
from ulptkit.analysis import TemplateModel, profile_bias_chi2, stack_multipoles


def main():
    # Planck 2018 from CLASS. A template fit is where the BAO feature earns its keep, so
    # the fiducial spectrum has to be a real one.
    k_lin, P_lin, f = plin_planck18.load(z=0.5)
    lin = LinearPower(k_lin, P_lin)
    fit_ells = (0, 2)
    model_ells = (0, 2, 4)      # AP mixes the model hexadecapole into P0 and P2
    k_data = np.geomspace(0.02, 0.20, 20)

    # The template: one build, then every evaluation is a dilation plus a dot product.
    tm = TemplateModel(lin, f=f, k_model=k_dense(), ells=model_ells)

    # Synthetic data at a known dilation and bias.
    truth = dict(alpha_perp=1.02, alpha_par=0.97, b1u=0.9, b2u=0.4, b3u=-0.3, N=2000.0)
    data = stack_multipoles(
        tm.model(k_data, b1u=truth["b1u"], b2u=truth["b2u"], b3u=truth["b3u"],
                 alpha_perp=truth["alpha_perp"], alpha_par=truth["alpha_par"],
                 N=truth["N"]), fit_ells)
    cinv = np.diag(1.0 / (0.02 * np.abs(data)) ** 2)

    def chi2(theta):
        ap, apar, b1u, b2u = theta
        basis = tm.ap_basis(k_data, ap, apar)
        c, _b3u, _N = profile_bias_chi2(basis, data, cinv, fit_ells, b1u, b2u, k=k_data)
        return c

    start = [1.0, 1.0, 0.8, 0.3]
    res = minimize(chi2, start, method="Nelder-Mead",
                   options=dict(xatol=1e-5, fatol=1e-8, maxiter=4000))
    ap, apar, b1u, b2u = res.x
    _c, b3u, N = profile_bias_chi2(tm.ap_basis(k_data, ap, apar), data, cinv,
                                   fit_ells, b1u, b2u, k=k_data)

    print(f"  chi2 at the minimum : {res.fun:.3e}   ({res.nfev} evaluations)")
    print("  parameter      fit        input")
    for name, got, want in [("alpha_perp", ap, truth["alpha_perp"]),
                            ("alpha_par", apar, truth["alpha_par"]),
                            ("b1u", b1u, truth["b1u"]),
                            ("b2u", b2u, truth["b2u"]),
                            ("b3u (profiled)", b3u, truth["b3u"]),
                            ("N (profiled)", N, truth["N"])]:
        print(f"  {name:<15s} {got:9.4f}  {want:9.4f}")


if __name__ == "__main__":
    main()
