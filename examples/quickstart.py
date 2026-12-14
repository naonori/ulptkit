"""Minimal ulptkit example: real space, redshift-space auto, and the real-redshift cross.

The linear power spectrum is the Planck 2018 CLASS table shipped in ``data/``, tabulated
over the full range [1e-4, 1e2] h/Mpc -- ulptkit never extrapolates and will raise if the
table stops short. Swap in your own CLASS, CAMB or emulator output the same way.
"""
import numpy as np

import plin_planck18
from ulptkit import LinearPower, RealSpaceULPT, RedshiftSpaceULPT


def main():
    # f comes from CLASS at this redshift, not from Omega_m**0.55.
    k_lin, P_lin, f = plin_planck18.load(z=0.5)
    lin = LinearPower(k_lin, P_lin)
    k = np.geomspace(0.02, 0.3, 8)

    # Bias is Lagrangian throughout: b1 = 1 + b1u. A BOSS-like b1 = 2 galaxy is b1u = 1.
    b1u, b2u, b3u = 0.8, 0.3, -0.1
    N = 3000.0

    rs = RealSpaceULPT(lin)
    zs = RedshiftSpaceULPT(lin, f=f)

    fmt = lambda a: np.array2string(a, precision=1, suppress_small=True)
    print("k                :", np.array2string(k, precision=3))
    print("matter, real     :", fmt(rs.P_matter(k)))
    print("tracer, real     :", fmt(rs.P_auto(k, b1u=b1u, b2u=b2u, b3u=b3u)))
    print("tracer x matter  :", fmt(rs.P_cross(k, b1u=b1u, b2u=b2u, b3u=b3u)))

    auto = zs.multipoles(k, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u)
    auto[0] = auto[0] + N                       # the auto shot noise is white
    print("redshift P0      :", fmt(auto[0]))
    print("redshift P2      :", fmt(auto[2]))

    # The real-redshift cross needs its own shot noise: the self-pair term is damped
    # along the line of sight, so it is not a constant on the monopole.
    cross = zs.cross_multipoles(k, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u)
    shot = zs.cross_shot_multipoles(k, (0, 2, 4), N=N)
    for ell in (0, 2, 4):
        cross[ell] = cross[ell] + shot[ell]
    print("cross P0         :", fmt(cross[0]))
    print("cross shot P0    :", fmt(shot[0]), " (not the constant N =", N, ")")

    # Every output dict carries provenance; an analysis can refuse unknown spectra.
    out = zs.spectra(k, b1u=b1u, b2u=b2u, b3u=b3u, N=N)
    print("provenance       :", out["provenance"])


if __name__ == "__main__":
    main()
