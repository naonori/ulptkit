"""The source, checked from the equations of motion rather than from a published kernel.

The rest of the suite tests the package against closed forms, identities and its own
alternative routes. This module starts further back: ``firstprinciples.lpt`` solves the
Lagrangian equations of motion for the displacement kernels, ``firstprinciples.loops``
integrates the resulting Jacobian kernels by brute force, and the package is asked to
agree. Nothing here shares an implementation with ``src``.

Every test but the first needs a multi-dimensional quadrature and is marked ``slow``, so
the default run skips them. Run them with ``pytest -m slow`` (about half an hour).

The spectrum is the z = 0 CLASS table, and f = 0.5 is a test point, not the growth rate
at that redshift. Both match the appendix of the companion paper, whose numbers these
tests are the source of.
"""
import contextlib
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import Legendre

from ulptkit import LinearPower
from ulptkit.core.fftlog import FFTLogEngine
from ulptkit.core.grids import interp_kout, k_dense
from ulptkit.ulpt.assembly import (SOURCE_L2, SOURCE_L2_CROSS, RSDMultipoles,
                                   source_multipoles, spt_tree_multipoles)
from ulptkit.ulpt.source import SourceReal, source_power

from firstprinciples import loops
from firstprinciples.closure import code_a_s
from firstprinciples.lpt import J_kernels, L_blocks

PLIN_Z0 = (Path(__file__).resolve().parents[1] / "examples" / "data"
           / "plin_planck18_z0.txt")

F = 0.5
ZERO = (0.0, 0.0, 0.0)
BIAS = (0.9, 0.4, -0.3)
ELL = (0, 2, 4, 6, 8)
KMU = [(0.05, 0.3), (0.12, 0.7), (0.25, 0.15)]

# The five source configurations the formulation covers. "cross" is the real-redshift
# cross spectrum, whose two legs carry different f.
CONFIGS = [
    ("real matter", 0.0, ZERO, False, [(0.0, ZERO), (0.0, ZERO)]),
    ("real biased", 0.0, BIAS, False, [(0.0, BIAS), (0.0, BIAS)]),
    ("RSD matter", F, ZERO, False, [(F, ZERO), (F, ZERO)]),
    ("RSD biased", F, BIAS, False, [(F, BIAS), (F, BIAS)]),
    ("real-redshift cross", F, BIAS, True, [(0.0, BIAS), (F, BIAS)]),
]


@pytest.fixture(scope="module")
def lin():
    k, P = np.loadtxt(PLIN_Z0, unpack=True)
    return LinearPower(k, P)


def _at(k, mu, model, mult):
    """Sum a multipole dict on model.kg back to a single (k, mu)."""
    return sum(interp_kout(model.kg, d, np.array([k]))[0] * Legendre.basis(l)(mu)
               for l, d in sorted(mult.items()))


@contextlib.contextmanager
def _internal_grid(n):
    """Run the assembly on an FFTLog grid of n points instead of the default.

    The grid is not a constructor argument, so the only way to vary it is the module
    global the assembly reads in __init__. The model has to be built inside the block.
    """
    import ulptkit.ulpt.assembly as asm
    orig = asm.k_dense
    asm.k_dense = lambda *a, **kw: k_dense(n=n)
    try:
        yield
    finally:
        asm.k_dense = orig


def _real_space_closure(kg, P, K, **engine_kw):
    """Relative gap between the direct source power and the assembled multipoles."""
    eng = FFTLogEngine(kg, **engine_kw)
    eng.set_power(P)
    src = SourceReal(eng, P)
    direct = np.array([source_power(k, src.r, *src.multipoles_at_k(k)) for k in K])
    assembled = interp_kout(
        kg, source_multipoles(eng, src, f=0.0, b1=1.0, b2u=0.0, b3u=0.0)[0], K)
    return direct / assembled - 1.0


# ----------------------------------------------------------------------
# The kernels themselves.
# ----------------------------------------------------------------------
def test_displacement_kernels_solve_the_equations_of_motion():
    """L_2 and the Jacobian kernels follow from the equations of motion alone.

    Nothing here imports a published Z_n. The solver is handed L_1 and the two EdS
    equations, and the second-order block has to come out as the textbook
    -(3/7) U k (x) k / k^2 while the equations themselves are satisfied. J_2 at f = 0
    must then be -(2/7) U.
    """
    rng = np.random.default_rng(7)
    p = [rng.normal(size=(400, 3)) for _ in range(3)]
    blocks, residual = L_blocks(p)

    worst_block, worst_j2 = 0.0, 0.0
    Js, _ = J_kernels(p, 0.0, np.array([0.0, 0.0, 1.0]))
    for i in range(3):
        for j in range(i + 1, 3):
            k = p[i] + p[j]
            cos = (np.einsum("ni,ni->n", p[i], p[j])
                   / np.linalg.norm(p[i], axis=-1) / np.linalg.norm(p[j], axis=-1))
            U = 1.0 - cos ** 2
            closed = -(3.0 / 7.0) * (k[:, :, None] * k[:, None, :]
                                     / np.sum(k * k, axis=-1)[:, None, None]) * U[:, None, None]
            worst_block = max(worst_block, np.max(np.abs(blocks[frozenset([i, j])] - closed)))
            worst_j2 = max(worst_j2, np.max(np.abs(Js[frozenset([i, j])] + (2.0 / 7.0) * U)))

    assert worst_block < 1e-12
    assert residual < 1e-10
    assert worst_j2 < 1e-12


# ----------------------------------------------------------------------
# Where the closure floor comes from.
# ----------------------------------------------------------------------
@pytest.mark.slow
def test_closure_floor_is_insensitive_to_the_fftlog_windows(lin):
    """The 1e-4 floor is not the FFTLog tapering.

    Turning the padding window off entirely and opening the c window to its limit moves
    the closure by less than a factor of two, so the floor is not an artefact of the
    smoothing the transform applies at the edges.
    """
    kg = k_dense()
    P = lin(kg)
    K = np.array([0.05, 0.1, 0.2, 0.4, 0.8])

    default = np.max(np.abs(_real_space_closure(kg, P, K)))
    no_window = np.max(np.abs(_real_space_closure(kg, P, K, p_window=None)))
    wide = np.max(np.abs(_real_space_closure(kg, P, K, p_window=None, c_window_frac=0.999)))

    assert default < 1e-3
    assert no_window == pytest.approx(default, rel=1.0)
    assert wide == pytest.approx(default, rel=1.0)


@pytest.mark.slow
def test_closure_floor_is_the_finite_range_of_the_convolutions(lin):
    """Keeping the spectrum inside the convolution range collapses the residual.

    The loop integrals run over a finite p range, so they miss whatever the spectrum
    carries outside it. Tapering P_lin smoothly to zero at both ends, which leaves its
    shape untouched in between, drops the residual by three orders of magnitude.
    Tapering only the ultraviolet end does not: both ends contribute, so one-sided
    suppression leaves the residual where it was.
    """
    from scipy.special import erf

    kg = k_dense()
    P = lin(kg)
    K = np.array([0.05, 0.1, 0.2, 0.4])

    def taper(klo=None, khi=None, w=0.3):
        x = np.ones_like(kg)
        if khi:
            x = x * 0.5 * (1.0 - erf(np.log(kg / khi) / w))
        if klo:
            x = x * 0.5 * (1.0 + erf(np.log(kg / klo) / w))
        return x

    full = np.max(np.abs(_real_space_closure(kg, P, K)))
    uv_only = np.max(np.abs(_real_space_closure(kg, P * taper(khi=10.0), K)))
    both_ends = np.max(np.abs(_real_space_closure(kg, P * taper(klo=0.03, khi=3.0), K)))

    assert full > 1e-4
    assert uv_only > 0.3 * full
    assert both_ends < 1e-6


@pytest.mark.slow
def test_closure_residual_does_not_move_with_the_assembly_grid(lin):
    """Refining the FFTLog grid eightfold leaves the residual where it was.

    If the gap against the brute-force loop were quadrature error of the assembly it
    would fall with the grid spacing. It does not move at all, which places it in the
    finite range of the convolutions instead.
    """
    k, mu = 0.12, 0.70
    brute = (loops.p22(k, mu, lin, [(F, ZERO)] * 2, npr=1200, nx=600, nphi=16)
             + loops.p13(k, mu, lin, [(F, ZERO)] * 2, npr=500, nx=160, nphi=14))

    residuals = []
    for n in (1024, 8192):
        with _internal_grid(n):
            model = RSDMultipoles((lin.k, lin.P), F, conv_order=3)
            a_s = code_a_s(model, ZERO)
        residuals.append((brute - _at(k, mu, model, a_s)) / abs(brute))

    assert max(abs(r) for r in residuals) < 1e-3
    assert residuals[1] == pytest.approx(residuals[0], rel=0.05)
