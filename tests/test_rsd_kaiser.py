"""Kaiser recovery: with the loop content and the displacement exponent switched off,
the assembly must return the linear Kaiser multipoles exactly.

This pins the normalization of the L functions (Lbar -> delta at zero exponent), the
vanishing of the convolution ladder, and the CF wiring. Evaluation at the internal k_fast nodes
avoids the coarse-grid interpolation; the remaining floor (~1e-7 of the monopole
scale) is the dense-grid respline of the wiggly linear power, not the assembly."""
import numpy as np

from ulptkit import k_fast
from ulptkit.ulpt.assembly import spt_tree_multipoles


def test_kaiser_recovery_matter(rsd_model, rsd_plin):
    kf = k_fast()
    k = kf[(kf >= 5e-3) & (kf <= 1.0)]
    P = rsd_model.multipoles(k, (0, 2, 4), tree_level=True)
    tree = spt_tree_multipoles(k, rsd_plin(k), (0, 2, 4), f=rsd_model.f, b1=1.0)
    sc = np.max(np.abs(tree[0]))
    for ell in (0, 2, 4):
        assert np.max(np.abs(P[ell] - tree[ell])) < 1e-6 * sc, ell


def test_kaiser_recovery_biased(rsd_model, rsd_plin):
    kf = k_fast()
    k = kf[(kf >= 5e-3) & (kf <= 1.0)]
    b1u = 1.0
    P = rsd_model.multipoles(k, (0, 2, 4), b1u=b1u, tree_level=True)
    tree = spt_tree_multipoles(k, rsd_plin(k), (0, 2, 4), f=rsd_model.f, b1=1.0 + b1u)
    sc = np.max(np.abs(tree[0]))
    for ell in (0, 2, 4):
        assert np.max(np.abs(P[ell] - tree[ell])) < 1e-6 * sc, ell
