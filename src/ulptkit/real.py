r"""Real-space ULPT as the f = 0 limit of the redshift-space assembly.

There is one implementation in this package, and it carries the growth rate as a
parameter. Real space is that implementation at f = 0, not a second one: setting f = 0
removes the line-of-sight dependence, the four f-dependent monomial rows of the
redshift-space basis vanish identically, and the surviving four are the real-space auto
basis

    auto  : (b1^2, b1 b2u, b2u^2, b1 b3u)   + stochastic constant N.

The tracer-matter cross needs no separate assembly. The source correlator is bilinear in
the two bias vectors, so setting one leg to matter halves the mixed rows,

    P_hm(k) = b1 P_mm(k) + (1/2) b2u P_{b1 b2u}(k) + (1/2) b3u P_{b1 b3u}(k),

which is eq:real:pgm (Eq. (145) of the renormalization-free bias paper); the auto
spectrum is eq:real:phh and the matter spectrum eq:real:pmm. In basis form it is a
relabelling of the auto rows, (b1^2, b1 b2u, b1 b3u) -> (b1, b2u, b3u) with the mixed
rows halved, and no loop integral is repeated.

That halving rests on the real-space source correlator being a quadratic form in
(b1, b2u, b3u) alone. At f != 0 the bias-independent velocity rows enter, so the cross
is the polarization over all eight monomials and the three-term relabelling is wrong
there (Sec VIII B of the paper); the constructor refuses it rather than returning a plausible
number.

The stochastic amplitude passes through the resummation unchanged
(<eps eps'> = N delta_D gives e^{-S_00 k^2 sbar^2} N e^{+S_00 k^2 sigma_0^2(0)} = N,
eq:spt:Peps), so it adds as
a constant to the auto spectrum only.
"""
from __future__ import annotations

import numpy as np

from .api import RedshiftSpaceULPT
from .core.grids import LinearPower
from .ulpt.bias import rsd_bias_basis

AUTO_MONOMIALS = ("b1^2", "b1*b2u", "b2u^2", "b1*b3u")
CROSS_MONOMIALS = ("b1", "b2u", "b3u")

# Positions of the real-space monomials inside the eight redshift-space rows
# (1, b1, b1^2, b2u, b1 b2u, b2u^2, b3u, b1 b3u). The four omitted rows carry the Kaiser
# factor and vanish at f = 0; ``_auto_rows`` checks that rather than assuming.
_AUTO_ROWS = (2, 4, 5, 7)          # b1^2, b1 b2u, b2u^2, b1 b3u
_F_ROWS = (0, 1, 3, 6)             # 1, b1, b2u, b3u  -- zero at f = 0
_F_ROW_TOL = 1e-8                  # relative to the b1^2 row

# Bias points that probe the four auto monomials. The matrix is unimodular, so the
# inversion introduces no conditioning of its own.
_SPT_PROBES = ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 0.0, 1.0))


def auto_monomials(b1u: float, b2u: float, b3u: float) -> np.ndarray:
    """Auto monomial vector (b1^2, b1 b2u, b2u^2, b1 b3u) at b1 = 1 + b1u.

    The argument is the LAGRANGIAN b1u, matching ``rsd_monomials`` and the ULPT bias
    parameters of the paper, so that both spaces mean the same thing by a first-order bias.
    """
    b1 = 1.0 + b1u
    return np.array([b1 * b1, b1 * b2u, b2u * b2u, b1 * b3u], dtype=float)


def cross_monomials(b1u: float, b2u: float, b3u: float) -> np.ndarray:
    """Cross monomial vector (b1, b2u, b3u) at b1 = 1 + b1u; Lagrangian argument."""
    return np.array([1.0 + b1u, b2u, b3u], dtype=float)


def cross_rows_from_auto(auto_rows):
    """(3, nk) cross rows from the (4, nk) auto rows: Eq. (145) as a relabelling.

    (b1^2, b1 b2u, b2u^2, b1 b3u) -> (b1, b2u, b3u) by keeping the b1^2 row, halving the
    two mixed rows, and dropping b2u^2, which has no counterpart with one matter leg.
    Deriving the cross this way rather than evaluating P_gg(+b) - P_gg(-b) keeps the
    identity exact rather than approximate: the difference of two assembled spectra
    carries the numerical error of both.
    """
    a = np.asarray(auto_rows)
    return np.stack([a[0], 0.5 * a[1], 0.5 * a[3]])


def _rebuild(plin, conv_order):
    return RealSpaceULPT(plin, conv_order=conv_order)


class RealSpaceULPT:
    """One-loop real-space ULPT for matter and biased tracers.

    A thin f = 0 view of ``RedshiftSpaceULPT``. Everything is evaluated by the shared
    assembly; this class only selects the monopole, drops the f-dependent rows, and
    applies the cross relabelling.

    Parameters
    ----------
    plin : LinearPower or (k, P) pair
        Linear power spectrum covering the shared range [KMIN, KMAX].
    conv_order : int
        Truncation order n_max of the convolution series (default 3, the production
        setting of the paper); zero keeps the convolution-free term and the n = 0
        convolution only, negative values raise.

    Notes
    -----
    Every spectrum method takes a one-dimensional k array (h/Mpc) of length nk and
    returns an ndarray of shape (nk,) in (Mpc/h)^3. The optional ``basis`` argument of
    ``P_auto`` / ``P_cross`` / ``P_matter`` takes the array returned by ``bias_basis`` for
    the same k (auto rows for ``P_auto``, cross rows for the other two) and skips the
    assembly; its grid is not checked against k. Input validation is the one described in
    ``RedshiftSpaceULPT``.
    """

    def __init__(self, plin, *, conv_order: int = 3) -> None:
        if not isinstance(plin, LinearPower):
            plin = LinearPower(*plin)
        self.plin = plin
        self.conv_order = int(conv_order)
        self.rsd = RedshiftSpaceULPT(plin, 0.0, conv_order=conv_order)
        self.model = self.rsd.model
        self.kg = self.model.kg
        self.eng = self.model.eng
        self.P = self.model.P
        self.src = self.model.src
        self.r = self.eng.r

    def __reduce__(self):
        # As for RedshiftSpaceULPT: pickled as its inputs, rebuilt on arrival.
        return (_rebuild, (self.plin, self.conv_order))

    def __repr__(self) -> str:
        return (f"RealSpaceULPT(conv_order={self.conv_order}, "
                f"plin=[{self.plin.kmin:.1e}, {self.plin.kmax:.1e}] h/Mpc, "
                f"grid={self.kg.size})")

    # ------------------------------------------------------------------ bases
    def _auto_rows(self, kvals) -> np.ndarray:
        """(4, nk) real-space auto basis, read off the f = 0 redshift-space rows."""
        B = rsd_bias_basis(self.model, kvals, (0,))[0]
        scale = np.max(np.abs(B[_AUTO_ROWS[0]]))
        for i in _F_ROWS:
            got = np.max(np.abs(B[i])) / scale
            if got > _F_ROW_TOL:
                raise RuntimeError(
                    f"the f-dependent basis row {i} does not vanish at f = 0 "
                    f"(|row| / |b1^2 row| = {got:.2e} > {_F_ROW_TOL:.0e}). Real space is "
                    "defined here as the f = 0 limit, so a surviving Kaiser row means the "
                    "assembly is not at zero growth.")
        return np.stack([B[i] for i in _AUTO_ROWS])

    def bias_basis(self, kvals, *, cross: bool = False) -> np.ndarray:
        """(nmono, nk) basis spectra: 4 rows for the auto, 3 for the cross.

        Use it, and the ``_fast`` methods built on it, inside a loop where only the bias
        moves: the assembly runs once and every later bias point is a dot product. The
        array is a copy independent of the internal cache; auto rows multiply
        ``auto_monomials``, cross rows ``cross_monomials``, in order.
        """
        kvals = np.atleast_1d(np.asarray(kvals, dtype=float))
        key = kvals.tobytes()
        cache = self.__dict__.setdefault("_basis_cache", {})
        if key not in cache:
            if len(cache) >= 16:
                cache.clear()
            cache[key] = self._auto_rows(kvals)
        auto = cache[key]
        # A copy, for the reason given in the redshift-space counterpart: the documented
        # way to apply a survey window is to act on the basis rows. The cross rows are
        # the halving rule applied to the cached auto rows, so they cost no assembly.
        return cross_rows_from_auto(auto) if cross else auto.copy()

    # ------------------------------------------------------------------ spectra
    def P_auto(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0, N=0.0, basis=None):
        """Tracer auto spectrum P_hh(k) (eq:real:phh). Bias is Lagrangian: b1 = 1 + b1u."""
        B = self.bias_basis(kvals, cross=False) if basis is None else basis
        return auto_monomials(b1u, b2u, b3u) @ B + N

    def P_cross(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0, basis=None):
        """Tracer-matter cross spectrum P_hm(k) (eq:real:pgm); no stochastic term. Lagrangian bias."""
        B = self.bias_basis(kvals, cross=True) if basis is None else basis
        return cross_monomials(b1u, b2u, b3u) @ B

    def P_matter(self, kvals, *, basis=None):
        """Matter spectrum P_mm(k) (eq:real:pmm): the cross basis at b1u = b2u = b3u = 0."""
        return self.P_cross(kvals, basis=basis)

    def P_auto_fast(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0, N=0.0):
        """Auto spectrum via the cached basis; identical to ``P_auto`` up to summation
        order."""
        return auto_monomials(b1u, b2u, b3u) @ self.bias_basis(kvals) + N

    def P_cross_fast(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0):
        """Cross spectrum via the cached basis."""
        return cross_monomials(b1u, b2u, b3u) @ self.bias_basis(kvals, cross=True)

    # ------------------------------------------------------------------ SPT limit
    def spt_basis(self, kvals, *, cross: bool = False) -> np.ndarray:
        """(nmono, nk) one-loop SPT basis, the limit the ULPT basis reduces to.

        The SPT monopole is a polynomial in the same four monomials, so evaluating it at
        four probe biases and inverting the (unimodular) probe matrix gives the rows
        exactly. The cross rows then follow by the same halving as the ULPT basis.
        """
        kvals = np.atleast_1d(np.asarray(kvals, dtype=float))
        cache = self.__dict__.setdefault("_spt_cache", {})
        key = kvals.tobytes()
        if key not in cache:
            rows = np.stack([
                self.rsd.spt_multipoles(kvals, (0,), b1u=b1 - 1.0, b2u=b2u, b3u=b3u)[0]
                for b1, b2u, b3u in _SPT_PROBES])
            M = np.array([[b1 * b1, b1 * b2u, b2u * b2u, b1 * b3u]
                          for b1, b2u, b3u in _SPT_PROBES])
            cache[key] = np.linalg.solve(M, rows)
        auto = cache[key]
        return cross_rows_from_auto(auto) if cross else auto

    def P_auto_spt(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0, N=0.0):
        """One-loop SPT tracer auto spectrum. Lagrangian bias: b1 = 1 + b1u."""
        return auto_monomials(b1u, b2u, b3u) @ self.spt_basis(kvals) + N

    def P_cross_spt(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0):
        """One-loop SPT tracer-matter cross spectrum."""
        return cross_monomials(b1u, b2u, b3u) @ self.spt_basis(kvals, cross=True)

    def P_matter_spt(self, kvals):
        """One-loop SPT matter spectrum, the limit ULPT reduces to, as P_J + P_DM.

        The same f = 0 redshift-space accessor as ``P_auto_spt`` at zero bias
        (``RedshiftSpaceULPT.spt_multipoles``); see there. Only the summed one-loop
        spectrum is returned: P_J + P_DM has no lin / p22 / p13 split.
        """
        return self.rsd.spt_multipoles(kvals, (0,))[0]

    # ------------------------------------------------------------------
    def spectra(self, kvals, *, b1u=0.0, b2u=0.0, b3u=0.0, N=0.0) -> dict:
        """Full output dict (auto, cross, matter) with provenance stamped in.

        Keys: 'k', 'P_auto' (N included), 'P_cross', 'P_matter' (each (nk,)), 'bias'
        ({'b1u', 'b2u', 'b3u', 'N'}), 'conv_order', and 'provenance'
        ({'code': 'ulptkit', 'version': ...})."""
        from .api import _provenance
        kvals = np.atleast_1d(np.asarray(kvals, dtype=float))
        Ba = self.bias_basis(kvals, cross=False)
        Bc = self.bias_basis(kvals, cross=True)
        return {
            "k": kvals,
            "P_auto": self.P_auto(kvals, b1u=b1u, b2u=b2u, b3u=b3u, N=N, basis=Ba),
            "P_cross": self.P_cross(kvals, b1u=b1u, b2u=b2u, b3u=b3u, basis=Bc),
            "P_matter": self.P_matter(kvals, basis=Bc),
            "bias": {"b1u": float(b1u), "b2u": float(b2u), "b3u": float(b3u),
                     "N": float(N)},
            "conv_order": self.conv_order,
            "provenance": _provenance(),
        }
