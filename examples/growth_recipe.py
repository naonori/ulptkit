"""Minimal recipe: growth factor D(z) and growth rate f(z) without a Boltzmann code.

ulptkit deliberately carries no cosmology dependency: you supply P_lin at the target
redshift and the growth rate f yourself, and ulptkit uses whatever f you give it. If you
have CLASS, we recommend its outputs directly (P_lin at z, and
`scale_independent_growth_factor_f` for f). If not, this script solves the exact linear
growth ODE for flat LCDM. The common f = Omega_m(z)^0.55 approximation also works as an
input, but its error depends on redshift (see below) and can bias precision RSD fits.

The ODE (in x = ln a, E^2 = Omega_m0 a^-3 + 1 - Omega_m0):

    D'' + [2 + dlnE/dx] D' - (3/2) Omega_m(a) D = 0,

with the matter-domination initial condition D ~ a. Then f = dlnD/dlna, and P_lin at
redshift z follows from a z=0 spectrum by P_lin(k, z) = D(z)^2 P_lin(k, 0).

Accuracy: run the script. It prints f from the ODE and from Omega_m(z)^0.55 against the
CLASS value carried in the headers of the shipped spectra. At that Planck 2018 fiducial
the ODE sits 2e-5 to 3e-4 from CLASS over z = 0 to 1, the residual being the radiation
and massive-neutrino contribution absent from the pure-LCDM ODE. Omega_m^0.55 is worse by
two orders of magnitude at z = 0 (2.7e-3) but comparable to the ODE by z = 0.5, so the
usual "1 per cent" caution against it is a statement about z = 0, not about all redshifts.
"""
import numpy as np
from scipy.integrate import solve_ivp


def growth_D_f(z, Om0: float):
    """(D(z) normalized to D(0)=1, f(z)) for flat LCDM. z may be a scalar or array."""
    z = np.atleast_1d(np.asarray(z, dtype=float))

    def rhs(x, y):
        a = np.exp(x)
        E2 = Om0 * a ** -3 + (1.0 - Om0)
        Oma = Om0 * a ** -3 / E2
        dlnE = -1.5 * Oma                       # dlnE/dlna for flat LCDM
        D, Dp = y
        return [Dp, -(2.0 + dlnE) * Dp + 1.5 * Oma * D]

    x_ini = np.log(1e-3)                        # deep matter domination: D ~ a
    x_out = np.unique(np.append(-np.log(1.0 + z), 0.0))
    sol = solve_ivp(rhs, (x_ini, 0.0), [np.exp(x_ini), np.exp(x_ini)],
                    t_eval=x_out, rtol=1e-8, atol=1e-12, dense_output=True)
    D_of = {x: (D, Dp) for x, D, Dp in zip(sol.t, sol.y[0], sol.y[1])}
    D0 = D_of[0.0][0]
    D = np.array([D_of[x][0] for x in -np.log(1.0 + z)]) / D0
    f = np.array([D_of[x][1] / D_of[x][0] for x in -np.log(1.0 + z)])
    return (D[0], f[0]) if D.size == 1 else (D, f)


if __name__ == "__main__":
    import plin_planck18

    # The fiducial of the shipped spectra: Om0 = (omega_b + omega_cdm) / h^2.
    Om0 = (0.02237 + 0.1200) / 0.6736 ** 2

    print("          ODE      Om^0.55       CLASS   ODE-CLASS  Om^0.55-CLASS")
    for z in plin_planck18.REDSHIFTS:
        D, f = growth_D_f(z, Om0)
        f_class = plin_planck18.load(z)[2]       # header of the shipped table
        E2 = Om0 * (1.0 + z) ** 3 + (1.0 - Om0)
        f_fit = (Om0 * (1.0 + z) ** 3 / E2) ** 0.55
        print(f"z={z:3.1f}: {f:9.6f}  {f_fit:9.6f}  {f_class:9.6f}   "
              f"{f - f_class:+.1e}      {f_fit - f_class:+.1e}   D={D:.5f}")

    # Usage with ulptkit: given (k, P_lin) at z = 0, scale to the target redshift.
    #   D, f = growth_D_f(z, Om0)
    #   model = RedshiftSpaceULPT(LinearPower(k, D**2 * P_lin), f=f)
    # Bias is not stored on the model; it is passed to each call.
