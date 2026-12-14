#!/usr/bin/env python3
"""Generate the linear power spectra at z = 0, 0.5, 1.0 shipped with the examples.

Requires classy (the CLASS Python wrapper). Fiducial: Planck 2018 base-LCDM.
Grid: full shared range [1e-4, 1e2] h/Mpc. The growth rate f(z) is taken from
CLASS scale_independent_growth_factor_f and stored in the header.
"""
from pathlib import Path

import numpy as np
import classy
from classy import Class

HERE = Path(__file__).resolve().parent     # the tables live next to this script

ZS = [0.0, 0.5, 1.0]
PARS = {
    "output": "mPk",
    "P_k_max_h/Mpc": 110.0,
    "z_pk": ", ".join(str(z) for z in ZS),
    "h": 0.6736,
    "omega_b": 0.02237,
    "omega_cdm": 0.1200,
    "ln10^{10}A_s": 3.044,
    "n_s": 0.9649,
}

cosmo = Class()
cosmo.set(PARS)
cosmo.compute()

h = PARS["h"]
k = np.logspace(-4, 2, 2000)  # h/Mpc
for z in ZS:
    P = np.array([cosmo.pk_lin(kk * h, z) * h**3 for kk in k])  # (Mpc/h)^3
    f = cosmo.scale_independent_growth_factor_f(z)
    header = (f"linear P(k) CLASS {classy.__version__}  Planck2018 base-LCDM  z={z}\n"
              f"f = {f:.10f}  (scale_independent_growth_factor_f)\n"
              f"pars: {PARS}\n"
              "k [h/Mpc]    P_lin [(Mpc/h)^3]")
    fn = HERE / f"plin_planck18_z{z:g}.txt"
    np.savetxt(fn, np.column_stack([k, P]), header=header)
    print(f"wrote {fn.name}  f={f:.6f}")
