r"""High-level redshift-space API: P0/P2/P4 of matter and biased tracers.

Mirrors the real-space ``RealSpaceULPT`` interface: one instance per (Plin, f),
spectra as plain dicts with a provenance block stamped in, and an optional cached
bias basis for fitting loops. Besides the auto spectrum, the same-tracer
real--redshift cross spectrum (one leg real, one leg redshift space) is provided by
``cross_multipoles`` together with its damped self-pair shot noise.

The growth rate f is an external input (take it from a Boltzmann solver's
scale-independent growth rate at the sample redshift).
"""
from __future__ import annotations

import numpy as np

from .ulpt.bias import (combine_rsd, combine_rsd_cross, rsd_bias_basis,
                        rsd_cross_bias_basis, rsd_monomials)
from .core.grids import interp_kout
from .ulpt.assembly import RSDMultipoles
from .ulpt.dm_term import dm_multipoles
from .ulpt.spt import SOURCE_L2, SOURCE_L2_CROSS

# There is no tracer-matter cross in redshift space, by omission rather than oversight.
# In real space the cross rows are the auto rows with the b2u and b3u entries halved
# (``real.cross_rows_from_auto``, eq:real:pgm). In redshift space the two orderings
# of a mixed block are still equal for two tracers under the same mapping, but the
# bias-independent velocity rows (1, b1, b2u, b3u) no longer vanish, so the cross is the
# polarization of the auto quadratic form over all eight monomials rather than the
# three-term halving (Sec VIII B of the paper); that assembly is not provided. What is
# provided instead is the SAME-tracer real--redshift cross, where both legs carry the same
# bias and the per-leg construction closes (``cross_multipoles``).


def _check_ells(ells):
    """Reject negative multipole orders.

    Odd orders return exactly zero, which is the right answer and harmless if a typo
    produces one. A negative order is different: the Legendre machinery collapses it onto
    a low order with a wrong normalization and returns a plausible non-zero spectrum, so
    a typo there is silent and damaging."""
    if isinstance(ells, (int, np.integer)):
        raise TypeError(
            f"ells must be a sequence of orders, e.g. (0, 2, 4); got {ells}. A bare "
            f"integer is almost always a forgotten comma: use ({ells},) for one order.")
    ells = tuple(int(e) for e in ells)
    if not ells:
        raise ValueError(
            "ells is empty. Ask for the orders you want, e.g. (0, 2, 4); an empty "
            "request reaches the assembly and fails there on an internal detail.")
    bad = tuple(e for e in ells if e < 0)
    if bad:
        raise ValueError(
            f"ells must be non-negative; got {bad}. Odd orders are exactly zero by "
            "design and are returned as zero, but a negative order is a typo.")
    return ells


def _rebuild(plin, f, conv_order):
    return RedshiftSpaceULPT(plin, f, conv_order=conv_order)


def _provenance() -> dict:
    from . import __version__
    return {"code": "ulptkit", "version": __version__}


class RedshiftSpaceULPT:
    """One-loop redshift-space ULPT multipoles for matter and biased tracers.

    Parameters
    ----------
    plin : LinearPower or (k, P) pair
        Linear power spectrum covering the shared range [KMIN, KMAX].
    f : float
        Linear growth rate at the sample redshift; non-negative (a negative value raises).
    conv_order : int
        Truncation order n_max of the convolution series (default 3, the production
        setting of the paper; the truncation error is quantified there). Zero keeps the
        convolution-free term and the n = 0 convolution only; negative values raise.

    Notes
    -----
    Every spectrum method takes a one-dimensional k array (h/Mpc) of length nk and
    returns ``{ell: ndarray of shape (nk,)}`` in (Mpc/h)^3 on that grid. Odd ``ells`` are
    exactly zero and are returned as zero; negative ones raise. Input validation is shared
    by both spaces: a linear power that does not cover [KMIN, KMAX] raises at
    construction, k outside the computed range or k <= 0 raises (nothing is extrapolated
    or clamped), bias is keyword-only, and the SPT accessors and the correlation-function
    transforms refuse odd ``ells``.
    """

    def __init__(self, plin, f: float, *, conv_order: int = 3) -> None:
        self.model = RSDMultipoles(plin, f, conv_order=conv_order)
        self.f = self.model.f
        self.conv_order = self.model.conv_order

    def __reduce__(self):
        # A model pickles as its inputs and is rebuilt on the other side: the caches it
        # holds are large and the FFTLog engine carries a lock, neither of which should
        # travel to another process.
        return (_rebuild, (self.model.plin, self.f, self.conv_order))

    def __repr__(self) -> str:
        # Mixing up f, conv_order or the grid is the main way results go wrong here, and
        # none of it was visible when an instance was displayed.
        plin = self.model.plin
        return (f"RedshiftSpaceULPT(f={self.f:g}, conv_order={self.conv_order}, "
                f"plin=[{plin.kmin:.1e}, {plin.kmax:.1e}] h/Mpc, "
                f"grid={self.model.kg.size})")

    # ------------------------------------------------------------------
    def multipoles(self, k, ells=(0, 2, 4), *, b1u: float = 0.0, b2u: float = 0.0,
                   b3u: float = 0.0, N: float = 0.0) -> dict:
        """{ell: P_ell(k)} of the tracer auto spectrum (matter at zero bias).

        The shot amplitude N (white) adds to the monopole only."""
        out = self.model.multipoles(k, _check_ells(ells), b1u=b1u, b2u=b2u, b3u=b3u)
        if N != 0.0 and 0 in out:
            out[0] = out[0] + N
        return out

    def matter_multipoles(self, k, ells=(0, 2, 4)) -> dict:
        """{ell: P_ell(k)} of matter."""
        return self.multipoles(k, ells)

    def bias_basis(self, k, ells=(0, 2, 4)) -> dict:
        """{ell: (8, nk)} monomial basis multipoles, cached per (k, ells).

        Returned as a ``BiasBasis`` (a dict subclass tagged kind='auto', carrying k and
        ells) that is a copy independent of the internal cache, so the rows may be
        modified in place (a survey window). Row i multiplies entry i of
        ``rsd_monomials``."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        ells = _check_ells(ells)
        key = (k.tobytes(), ells)
        cache = self.__dict__.setdefault("_basis_cache", {})
        if key not in cache:
            if len(cache) >= 16:
                cache.clear()
            cache[key] = rsd_bias_basis(self.model, k, ells)
        # A copy, not the cache: applying a survey window to the basis rows is what the
        # documentation tells the reader to do, and in place that would poison every
        # later result for this (k, ells) with no sign that anything had happened.
        # BiasBasis.copy keeps the auto/cross tag and the k grid on the copy.
        return cache[key].copy()

    def multipoles_fast(self, k, ells=(0, 2, 4), *, b1u: float = 0.0,
                        b2u: float = 0.0, b3u: float = 0.0, N: float = 0.0) -> dict:
        """Multipoles via the cached bias basis (identical to ``multipoles`` up to
        float summation order); use inside fitting loops where only the bias moves."""
        return combine_rsd(self.bias_basis(k, ells), b1u, b2u, b3u, N)

    # ------------------------------------------------------------------ cross
    def cross_multipoles(self, k, ells=(0, 2, 4), *, b1u: float = 0.0,
                         b2u: float = 0.0, b3u: float = 0.0,
                         N: float = 0.0) -> dict:
        """{ell: P^rs_ell(k)} of the same-tracer real--redshift cross spectrum.

        The shot amplitude N adds the damped self-pair term
        N exp(-(1/2) f^2 mu^2 k^2 sigmabar^2), which contributes to every even
        multipole (the cross shot noise is not white)."""
        out = self.model.multipoles(k, _check_ells(ells), b1u=b1u, b2u=b2u, b3u=b3u,
                                    cross=True)
        if N != 0.0:
            shot = self.model.cross_shot_multipoles(k, ells, N=N)
            for ell in out:
                out[ell] = out[ell] + shot[ell]
        return out

    def cross_shot_multipoles(self, k, ells=(0, 2, 4), *, N: float = 1.0) -> dict:
        """Multipoles of the damped self-pair shot noise of the cross spectrum.

        The term is N exp(-(1/2) f^2 mu^2 k^2 sigmabar^2) with mu = k^.n^ and
        sigmabar^2 = (1/6 pi^2) int dk P_lin(k), the one-dimensional linear displacement
        variance computed from ``plin`` (eq:src:D_rs); it is not an adjustable
        parameter. Pass this, at N = 1, as the ``shot_design`` of ``profile_bias_chi2``
        when fitting the cross: the cross shot noise is not white, and the default design
        column is."""
        return self.model.cross_shot_multipoles(k, _check_ells(ells), N=N)

    def cross_bias_basis(self, k, ells=(0, 2, 4)) -> dict:
        """{ell: (8, nk)} cross basis multipoles, cached per (k, ells). The constant
        monomial row vanishes (seven effective members); the eight-monomial layout
        matches the auto basis. Returned as a ``BiasBasis`` tagged kind='cross', a copy
        independent of the internal cache."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        ells = _check_ells(ells)
        key = (k.tobytes(), ells)
        cache = self.__dict__.setdefault("_cross_basis_cache", {})
        if key not in cache:
            if len(cache) >= 16:
                cache.clear()
            cache[key] = rsd_cross_bias_basis(self.model, k, ells)
        return cache[key].copy()

    def cross_multipoles_fast(self, k, ells=(0, 2, 4), *, b1u: float = 0.0,
                              b2u: float = 0.0, b3u: float = 0.0,
                              N: float = 0.0) -> dict:
        """Cross multipoles via the cached cross bias basis (+ damped shot)."""
        ells = _check_ells(ells)
        shot = self.model.cross_shot_multipoles(k, ells, N=N) if N != 0.0 else None
        return combine_rsd_cross(self.cross_bias_basis(k, ells), b1u, b2u, b3u,
                                 shot=shot)

    # ------------------------------------------------------------------
    def spt_multipoles(self, k, ells=(0, 2, 4), *, b1u: float = 0.0,
                       b2u: float = 0.0, b3u: float = 0.0,
                       cross: bool = False) -> dict:
        """{ell: P_ell(k)} of the one-loop SPT the model reduces to, as P_J + P_DM.

        cross=False is the redshift-space auto spectrum; cross=True the same-tracer
        real--redshift cross (not a tracer--matter cross). No stochastic term is added, so
        compare with the ULPT accessors at N = 0.

        This is the standard Eulerian one-loop result at the same bias and f, without the
        resummation, and it is what ULPT approaches as the linear amplitude is lowered.
        It is assembled as the source multipoles P_Jg,ell of the ULPT calculation plus
        the one-loop displacement-mapping term P_DM,ell (Sec II F of the paper, eq:SPT_ULPT;
        Sec IX), so no loop integral is evaluated beyond those already computed.
        The tests hold this sum against the kernel-based tree + P22 + P13 of
        ``ulpt/spt.py``, which is kept as the independent reference.
        """
        m = self.model
        l2s = SOURCE_L2_CROSS if cross else SOURCE_L2
        ells = _check_ells(ells)
        bad = [ell for ell in ells if ell not in l2s]
        if bad:
            raise ValueError(
                f"one-loop SPT multipoles are available for {l2s}; asked for {tuple(bad)}"
            )
        b1 = 1.0 + b1u                                  # Lagrangian in, Eulerian inside
        legs = (0.0, m.f) if cross else (m.f, m.f)
        PJ = m._component_src(legs).PJg_multipoles(b1, b2u, b3u, ells=ells)
        dm = dm_multipoles(m.eng, m.src, ells, f=m.f, b1=b1, cross=cross)
        k = np.atleast_1d(np.asarray(k, dtype=float))
        return {ell: interp_kout(m.kg, PJ[ell] + dm[ell], k) for ell in ells}

    # ------------------------------------------------------------------
    def spectra(self, k, *, b1u: float = 0.0, b2u: float = 0.0, b3u: float = 0.0,
                N: float = 0.0, ells=(0, 2, 4)) -> dict:
        """Full output dict with provenance stamped in.

        Keys: 'k' (the input grid), 'P_ell' ({ell: (nk,)}, N included on the monopole),
        'f', 'bias' ({'b1u', 'b2u', 'b3u', 'N'}), 'monomials', 'conv_order', and
        'provenance' ({'code': 'ulptkit', 'version': ...})."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        P = self.multipoles(k, ells, b1u=b1u, b2u=b2u, b3u=b3u, N=N)
        return {
            "k": k,
            "P_ell": P,
            "f": self.f,
            "bias": {"b1u": float(b1u), "b2u": float(b2u), "b3u": float(b3u),
                     "N": float(N)},
            "monomials": rsd_monomials(b1u, b2u, b3u),
            "conv_order": self.conv_order,
            "provenance": _provenance(),
        }
