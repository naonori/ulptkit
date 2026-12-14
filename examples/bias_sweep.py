"""Fitting loops: evaluate the loop integrals once, then sweep the bias for free.

The redshift-space spectrum is exactly linear in eight bias monomials, so the expensive
part -- the loop integrals and the convolution assembly -- depends on (P_lin, f) alone.
``bias_basis`` computes the eight basis spectra once; every later bias point is a
length-8 dot product through ``multipoles_fast``. The basis is exact, not an
interpolation, so the fast route agrees with the direct one to machine precision.

This is what makes MCMC over bias affordable: the chain pays the loop cost once per
cosmology, not once per step.
"""
import time

import numpy as np

import plin_planck18
from ulptkit import LinearPower, RedshiftSpaceULPT


def main():
    # Planck 2018 from CLASS, with the growth rate CLASS reports at this redshift.
    k_lin, P_lin, f = plin_planck18.load(z=0.5)
    lin = LinearPower(k_lin, P_lin)
    model = RedshiftSpaceULPT(lin, f=f)
    k = np.geomspace(0.01, 0.3, 40)
    ells = (0, 2, 4)

    t0 = time.perf_counter()
    basis = model.bias_basis(k, ells)
    t_basis = time.perf_counter() - t0

    points = [(b1u, 0.3, -0.1) for b1u in np.linspace(0.4, 1.2, 200)]
    t0 = time.perf_counter()
    for b1u, b2u, b3u in points:
        model.multipoles_fast(k, ells, b1u=b1u, b2u=b2u, b3u=b3u, N=3000.0)
    t_sweep = time.perf_counter() - t0

    print(f"basis, once      : {1e3 * t_basis:8.1f} ms")
    print(f"{len(points)} bias points : {1e3 * t_sweep:8.1f} ms"
          f"  ({1e3 * t_sweep / len(points):.3f} ms each)")
    print(f"basis build / per-point cost : {t_basis / (t_sweep / len(points)):8.0f}x")

    # The fast route is the same number, not an approximation to it.
    b = (0.8, 0.3, -0.1)
    fast = model.multipoles_fast(k, ells, b1u=b[0], b2u=b[1], b3u=b[2])
    direct = model.multipoles(k, ells, b1u=b[0], b2u=b[1], b3u=b[2])
    worst = max(np.max(np.abs(fast[l] / direct[l] - 1.0)) for l in ells)
    print(f"fast vs direct   : {worst:8.1e}")


if __name__ == "__main__":
    main()
