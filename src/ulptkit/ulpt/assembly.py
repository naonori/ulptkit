r"""Redshift-space one-loop ULPT multipoles: component source and CF/convolution assembly.

PRODUCTION ROUTE (Secs V-VII of the paper): the source is carried by the (l, m)
component rows of ``components.SourceComponents`` (configuration rows tagged
(l, m, S, kpow) plus the diagonal P_Jg), and the convolution term by the Gaunt-dressed
projection tables of ``conv_components`` (eq:cc:Qtab); ``_multipoles_many``
below is that assembly. The observable splits exactly as in real space,

    P_l(k) = P_CF,l(k) + P_C,l(k),
    P_CF,l = sum_l' Lbar_{l l'}(k) P_{Jg,l'}(k),        [eq:cc:PCF_l]

and the mu integral against the exponent monopole is closed by the L functions

    L_{l l'}(k, r) = (2l+1)/2 int dmu e^{-S_00(mu, f) k^2 sig0reg(r)} L_l(mu) L_l'(mu),
    Lbar_{l l'}(k) = the same with sig0reg -> sbar^2,

evaluated analytically through the Gaussian moments E_n(a) = int_0^1 mu^{2n} e^{a mu^2}
(eq:cc:L, with Lbar defined in the text below it; Appendix sec:Lfn).

The SPT-matched closure reference (P_J = tree + P22 + P13 - P_DM) lives in
``ulpt/spt.py``, the one-loop DM term in ``ulpt/dm_term.py``; neither is called by a
production evaluation (pinned in tests/test_diagonal_blindness.py). The public SPT
output is P_J + P_DM (``api.spt_multipoles``; Sec II F of the paper). The closure test runs
the component route against the SPT-matched route, which share nothing but the
linear power.

Real--redshift cross (cross=True): the same-tracer cross spectrum is assembled
by the identical component machinery with the two-leg tables at legs (0, f), the
IR-breaking constant D_rs = (1/2) f^2 mu^2 k^2 sigmabar^2 carried inside the
Gaussian argument of the L functions, and the source multipoles terminating at
l2 = 4. The self-pair shot noise of the cross is NOT white;
``RSDMultipoles.cross_shot_multipoles`` returns its damped multipoles.

Tracer-matter cross multipoles in redshift space: not supported.
"""
from __future__ import annotations

from functools import lru_cache

import threading

import numpy as np
from numpy import pi

from ..core.grids import LinearPower, k_dense, k_fast, interp_kout
from ..core.fftlog import FOURPI, FFTLogEngine
from .source import SourceReal
# Validation reference (kernel route; NOT production) lives in ulpt/spt.py, the DM
# term in ulpt/dm_term.py; re-exported here for compatibility with the tests.
from .dm_term import dm_multipoles
from .spt import (SOURCE_L2, SOURCE_L2_CROSS, source_multipoles,
                  spt_p13_multipoles, spt_p22_multipoles, spt_tree_multipoles)

_EXP_CLIP = 60.0

# Source multipoles of the auto one-loop spectrum (degree eight in mu -> l2 <= 8).
# Ceiling on the per-bias caches. A likelihood visits a new bias point every step and
# never revisits it, so these hold nothing reusable and grow without limit; a chain was
# measured to retain 0.69 MB per step, which is 34 GB over 50,000 steps. The bound is
# eight because a bias basis assembles eight probes in one pass and those do get reused.
_BIAS_CACHE_MAX = 8

# Memory budget for the live (Nk, Nr) integrands of a batched multi-bias
# assembly; bias points are processed in chunks that fit inside it, and the batched
# backward transform below is split against the same number.
_ACC_BUDGET = 512 * 1024 ** 2
# The backward transform pads to the next power of two and works in complex128, so a
# real (Nk, Nr) row costs about this many times its own size while in flight.
_TB_INFLATION = 8


# ----------------------------------------------------------------------
# Shared numerical helpers of the mu closure.
# ----------------------------------------------------------------------
def _safe_exp(x):
    return np.exp(np.clip(x, -_EXP_CLIP, _EXP_CLIP))


def _E_moments(a: np.ndarray, nmax: int) -> list:
    """E_n(a) = int_0^1 mu^{2n} e^{a mu^2} dmu for a <= 0, n = 0..nmax (App C of the paper uses the
    full-range moment M_n(alpha) = int_{-1}^{1} = 2 E_n).

    E_0 = sqrt(pi)/(2 sqrt(-a)) erf(sqrt(-a)); the upward recursion
    E_n = [e^a - (2n-1) E_{n-1}]/(2a) amplifies rounding at small |a|, where the Taylor
    series E_n = sum_j a^j / (j! (2n+2j+1)) takes over."""
    from scipy.special import erf
    a = np.asarray(a, dtype=float)
    x = -a
    ea = np.exp(a)
    sq = np.sqrt(np.where(x > 0.0, x, 1.0))
    E = [np.where(x > 1e-300, np.sqrt(pi) / (2.0 * sq) * erf(sq), 1.0)]
    asafe = np.where(x > 1e-300, a, -1.0)
    inv2a = np.where(x > 1e-300, 1.0 / (2.0 * asafe), 0.0)
    for n in range(1, nmax + 1):
        E.append(inv2a * (ea - (2 * n - 1) * E[-1]))
    small = x < 2.0
    if small.any():
        asm = a[small]
        for n in range(nmax + 1):
            ser = np.zeros_like(asm)
            term = np.ones_like(asm)
            for j in range(22):
                ser = ser + term / (2 * n + 2 * j + 1)
                term = term * asm / (j + 1)
            En = E[n].copy() if E[n].shape == x.shape else np.broadcast_to(
                E[n], x.shape).copy()
            En[small] = ser
            E[n] = En
    return E


def _diag_interp(kdense, F, ks):
    """Row i of F (on kdense) read off at ks[i]: the convolution integrand is per-output-k, so
    only the diagonal of the batched inverse Hankel is meaningful. The production grid
    ``k_fast()`` is a subset of kdense, so the read-off is exact there (t is 0 or 1); the
    linear interpolation only serves a grid that is not."""
    idx = np.clip(np.searchsorted(kdense, ks), 1, kdense.size - 1)
    lo = idx - 1
    t = (ks - kdense[lo]) / (kdense[idx] - kdense[lo])
    ii = np.arange(F.shape[0])
    return F[ii, lo] * (1.0 - t) + F[ii, idx] * t


@lru_cache(maxsize=256)
def _LL_mu2_coeffs(ell: int, ellp: int) -> np.ndarray:
    """mu^{2j} coefficients b_j of L_ell(mu) L_ellp(mu) (even total order only), so
    L_{l l'} = e^{beta} (2l+1)/2 sum_j b_j 2 E_j(alpha)."""
    from numpy.polynomial.legendre import leg2poly
    from numpy.polynomial.polynomial import polymul
    p = polymul(leg2poly([0] * ell + [1]), leg2poly([0] * ellp + [1]))
    return np.asarray(p[0::2], dtype=float)


# ----------------------------------------------------------------------
class RSDMultipoles:
    """Redshift-space one-loop ULPT multipoles of a biased tracer.

    One instance per (Plin, f); the bias is passed per call as (b1u, b2u, b3u) and the
    bias-dependent stages are cached per bias point. conv_order truncates the convolution series
    (default 3, matching the real-space assembly). cross=True on ``multipoles``
    assembles the same-tracer real--redshift cross spectrum instead of the auto one.

    Tracer-matter cross multipoles in redshift space: not supported.
    """

    def __init__(self, plin, f: float, *, conv_order: int = 3) -> None:
        if not isinstance(plin, LinearPower):
            plin = LinearPower(*plin)
        self.plin = plin
        self.f = float(f)
        # NaN fails every comparison, so a bare "< 0" test lets it through and every
        # later output is silently NaN with no hint that the growth rate was the cause.
        if not np.isfinite(self.f):
            raise ValueError(f"f = {self.f}: the growth rate must be finite.")
        if self.f < 0.0:
            raise ValueError(f"f = {self.f} < 0: the growth rate must be non-negative.")
        if int(conv_order) < 0:
            raise ValueError(
                f"conv_order = {conv_order} < 0: a negative truncation silently drops the "
                "whole convolution series and returns the convolution-free term alone, "
                "which is not the model. Use 0 for that diagnostic explicitly.")
        self.conv_order = int(conv_order)
        self.kg = k_dense()
        plin.assert_covers(self.kg)

        self.eng = FFTLogEngine(self.kg)
        self.P = plin(self.kg)
        self.eng.set_power(self.P)
        # Displacement dispersions feed the production exponent; the full
        # SourceReal / RSDRadials stacks belong to the SPT-matched validation
        # reference and are built lazily on first access.
        from .displacement import displacement_sigmas
        self.sigma_bar, self.sig0reg, self.twosig2 = displacement_sigmas(self.eng)
        # The engine is mutable: several stages install a different power on it and
        # restore it afterwards. Two threads on one instance interleave those windows and
        # return values that are wrong by tens of per cent with no exception, so calls on
        # one instance are serialized. Nothing is lost: the work inside is numpy under
        # the GIL and was never parallel. Separate instances remain independent, and the
        # frozen-basis route (``multipoles_fast``) touches no shared state at all.
        self._lock = threading.RLock()
        self.r = self.eng.r

    @property
    def src(self):
        """SPT-matched validation reference (built lazily; not used in production)."""
        if "_src_ref" not in self.__dict__:
            self._src_ref = SourceReal(self.eng, self.P)
        return self._src_ref

    def _tb_rows(self, rows, orders):
        """Batched inverse Hankels T_{l1}[.] on kg (no phase, no 4pi).

        Split so that the transform holds at most ``_ACC_BUDGET`` bytes at once. The
        engine stacks its input, pads it to the next power of two and carries it in
        complex128, so handing it every row of a bias basis in one call costs several
        gigabytes while the answer is a few hundred megabytes. Batching is exact: the rows
        are independent transforms and only the FFT batch axis is being cut.
        """
        rows = list(rows)
        orders = list(orders)
        if not rows:
            return []
        per_row = rows[0].size * rows[0].itemsize * _TB_INFLATION
        step = max(1, int(_ACC_BUDGET // max(per_row, 1)))
        if step >= len(rows):
            return self.eng.transform_back_rows(np.stack(rows), orders)
        out = []
        for lo in range(0, len(rows), step):
            out.extend(self.eng.transform_back_rows(np.stack(rows[lo:lo + step]),
                                                    orders[lo:lo + step]))
        return out

    # ------------------------------------------------------------------ assembly
    def multipoles(self, k, ells=(0, 2, 4), *, b1u: float = 0.0, b2u: float = 0.0,
                   b3u: float = 0.0, cross: bool = False,
                   tree_level: bool = False) -> dict:
        """P_l(k) = P_CF,l + P_C,l for l in ells (matter at zero bias).

        cross=True assembles the same-tracer real--redshift cross spectrum: cross
        angular tables, the D_rs constant inside the exponent, and the per-leg
        source rows with (f_A, f_B) = (0, f). The damped self-pair shot noise is NOT
        included; add ``cross_shot_multipoles`` if the tracer is discrete.

        tree_level=True is the Kaiser recovery configuration: the source is truncated
        to the linear Kaiser multipoles, the loop rows are dropped, and the
        displacement exponent is switched off, so the assembly must return the tree
        multipoles exactly (a normalization test of the L functions and of the CF/C
        wiring, not a physical model)."""
        return self.multipoles_many(k, ells, [(b1u, b2u, b3u)],
                                    cross=cross, tree_level=tree_level)[0]

    def multipoles_many(self, k, ells, biases, *,
                        cross: bool = False, tree_level: bool = False) -> list:
        """``multipoles`` for a list of bias points, assembled in one shared pass.

        The bias enters only the source: the angular tables, the L functions, and the
        factor k^e L_{ll'}(k, r) of every term are common to all the points, so they
        are formed once and consumed by each. Only the (Nk, Nr) integrand and its
        backward transform are intrinsically per point, and those transforms are
        batched into one call per chunk. This is what a bias basis uses; the arithmetic
        is identical to calling ``multipoles`` once per point.

        Points are processed in chunks sized so the live integrands stay under
        ``_ACC_BUDGET`` bytes.

        The grids are not a choice. The CF term is formed on the dense grid ``k_dense()``,
        where P_Jg already lives, and the convolution term, which costs one backward
        transform per output wavenumber, on the sparse ``k_fast()``; each is interpolated
        onto the requested wavenumbers and the two are added, in both spaces, so a result
        never depends on how many of them were asked for. The truncation that costs is
        quantified in the companion paper, not here.
        """
        with self._lock:
            return self._multipoles_many(k, ells, biases, cross=cross,
                                         tree_level=tree_level)

    def _component_src(self, legs):
        """SourceComponents at the given legs, cached (auto (f,f) / cross (0,f))."""
        cache = self.__dict__.setdefault("_chsrc", {})
        if legs not in cache:
            from .components import SourceComponents
            cache[legs] = SourceComponents(self.eng, self.P, legs)
        return cache[legs]

    def _component_rows(self, src, legs, bias, tree_level):
        """(config rows, PJ multipoles on kg) at one bias point, cached.

        tree_level: the Kaiser-only source (the tree recovery configuration)."""
        cache = self.__dict__.setdefault("_chrows", {})
        key = (legs, bias, bool(tree_level))
        if key in cache:
            return cache[key]
        if len(cache) >= _BIAS_CACHE_MAX:
            cache.clear()
        b1u, b2u, b3u = bias
        b1 = 1.0 + b1u
        if tree_level:
            from .components import kaiser_components
            K = kaiser_components(b1, *legs)
            rows = []
            try:
                for (l, m), c in K.items():
                    self.eng.set_power(c * self.P)
                    rows.append((l, m, 0, 0, self.eng.xi(0, l)))
            finally:
                self.eng.set_power(self.P)
            PJ = {l: c * self.P for (l, _m), c in K.items()}
        else:
            rows = src.config_components(b1, b2u, b3u)
            diag = src.PJg_multipoles(b1, b2u, b3u, ells=(0, 2, 4, 6, 8))
            # Drop multipoles that are zero up to round-off: the cross source ends at
            # l = 4 (Sec VII B of the paper) but its P_Jg,6 carries an O(1e-17) residue of the
            # (4, m) row cancellation, which would otherwise set the l' range.
            scale = max(np.max(np.abs(v)) for v in diag.values())
            PJ = {l: v for l, v in diag.items() if np.max(np.abs(v)) > 1e-12 * scale}
        cache[key] = (rows, PJ)
        return cache[key]

    def _multipoles_many(self, k, ells, biases, *, cross, tree_level) -> list:
        """Component-route assembly (Secs V-VII of the paper): per bias, the source is
        carried by (l, m) component rows tagged with their structure S
        (eq:app:support_rows) and the diagonal P_Jg; the convolution term by the
        Gaunt-dressed projection tables of the exponent quadrupole.
        The SPT-matched machinery above remains as the validation reference."""
        from .conv_components import dressed_qtables, eval_fpoly
        k = np.atleast_1d(np.asarray(k, dtype=float))
        ks = k_fast()
        f, cc = self.f, self.conv_order
        legs = (0.0, f) if cross else (f, f)
        src = self._component_src(legs)
        nb = len(biases)

        rowsets, PJs = [], []
        for bias in biases:
            rows, PJ = self._component_rows(src, legs,
                                          tuple(float(b) for b in bias),
                                          tree_level)
            rowsets.append(rows)
            PJs.append(PJ)

        if tree_level:
            A = np.zeros_like(self.sig0reg)
            sbar = 0.0
            sig2sq = np.zeros_like(self.twosig2)
        else:
            A, sbar = self.sig0reg, self.sigma_bar
            # delta-Sigma = k^2 sigma_2^2(r) sum_m i^2 S_2m ... (eq:cc:dSigma_def):
            # each dressing carries sigma_2^2(r) = xi_2^{-2}/3 >= 0; the S_2m (with the
            # i^2 of the basis) live in the projection tables.
            sig2sq = 0.5 * self.twosig2

        fa, fb = legs
        yfac = fa + fb + fa * fb
        dbar = 0.5 * (fa - fb) ** 2 * sbar
        k2 = ks[:, None] ** 2
        # sig0reg >= 0 (eq:src:sigma_0_reg): both Gaussian arguments are <= 0.
        alpha = -k2 * (A * yfac)[None, :] - k2 * dbar
        beta = -k2 * A[None, :]
        abar = ks ** 2 * (-sbar * yfac) - ks ** 2 * dbar
        bbar = ks ** 2 * (-sbar)
        # Lbar is needed on two grids. On ks it enters the n = 0 convolution weight
        # L - Lbar (eq:cc:PCC_0_l). On the dense grid kg it multiplies P_Jg,l'
        # to give the CF term (eq:cc:PCF_l): P_Jg lives on kg and Lbar is a closed
        # form in k, so the CF term needs no per-output-k transform and is not put
        # through the sparse grid. Only the convolution term, which costs one
        # backward transform per output k, is evaluated on ks (Sec VI C of the paper).
        kg = self.kg
        abar_d = kg ** 2 * (-sbar * yfac) - kg ** 2 * dbar
        bbar_d = kg ** 2 * (-sbar)
        # The dressed projection tables of the component structure map
        # (rowid, kpow) to rational coefficients. They are generated once per
        # conv_order on the universal support template (components.SUPPORT_STRUCT)
        # and shared by the auto, cross, and tree assemblies; each case attaches
        # its live radial vectors by template slot and skips the rest. Their l'
        # range is the selection rule of eq:cc:ellp_bound.
        from .components import SUPPORT_STRUCT
        tables = dressed_qtables(cc, SUPPORT_STRUCT)
        lp_tab = max((lp for tab in tables for (_lam, lp) in tab), default=0)
        # Gaussian moments E_j for every L_{l l'} that appears: l' up to the table
        # range in the convolution term and up to the P_Jg support in the CF term.
        l2max = max((max(PJ) for PJ in PJs if PJ), default=0)
        nmax = (max(ells) + max(lp_tab, l2max)) // 2 + 2
        lkey = (bool(cross), bool(tree_level), int(ks.size), nmax)
        lstore = self.__dict__.setdefault("_Lstore", {})
        if lkey not in lstore:
            lstore[lkey] = (_E_moments(alpha, nmax), _E_moments(abar, nmax),
                            _safe_exp(beta), _safe_exp(bbar), {}, {},
                            _E_moments(abar_d, nmax), _safe_exp(bbar_d), {})
        Ea, Eb, e_beta, e_bbar, Lc, Lbc, Ebd, e_bbar_d, Lbdc = lstore[lkey]

        def _Lof(ell, lp, cache, E, epre):
            # L_{ll'} = e^{pre} (2l+1)/2 sum_j b_j 2 E_j (eq:cc:L and the text below it).
            if (ell, lp) not in cache:
                b = _LL_mu2_coeffs(ell, lp)
                cache[(ell, lp)] = epre * ((2 * ell + 1) / 2.0) * sum(
                    b[j] * 2.0 * E[j] for j in range(len(b)))
            return cache[(ell, lp)]

        def Lfunc(ell, lp):
            return _Lof(ell, lp, Lc, Ea, e_beta)

        def Lbar(ell, lp):
            return _Lof(ell, lp, Lbc, Eb, e_bbar)

        def Lbar_dense(ell, lp):
            return _Lof(ell, lp, Lbdc, Ebd, e_bbar_d)

        # [sigma_2^2(r)]^n / n!: the 1/n! of the convolution series enters here,
        # with the radial factors (eq:app:Q_assembly), not in the q tables.
        s2pow = {0: np.ones_like(sig2sq)}
        for n in range(1, cc + 1):
            s2pow[n] = s2pow[n - 1] * sig2sq / n

        # P_CF on the dense grid kg (no interpolation of P_Jg); P_C accumulates on ks.
        CF, Ps = [], []
        for m in range(nb):
            C, P = [], []
            for ell in ells:
                a = np.zeros(kg.size)
                for lp in sorted(PJs[m]):                              # P_CF
                    a = a + Lbar_dense(ell, lp) * PJs[m][lp]
                C.append(a)
                P.append(np.zeros(ks.size))                            # P_C
            CF.append(C)
            Ps.append(P)

        # Per bias: sum the radial vectors per (l', lambda, n = 0 flag, k power)
        # before any (Nk, Nr) product.
        tpl_index = {row: i for i, row in enumerate(SUPPORT_STRUCT)}
        rads = []
        for m in range(nb):
            live = {}
            for (l, mm, S, kp, r) in rowsets[m]:
                live[tpl_index[(l, mm, S, kp)]] = r
            fplus, fcross = fa + fb, fa * fb
            rad: dict = {}
            for n, tab in enumerate(tables):
                for (lam, lp), d in tab.items():
                    for (rowid, kpow), q in d.items():
                        row = live.get(rowid)
                        if row is None:
                            continue
                        qv = eval_fpoly(q, fplus, fcross)
                        if qv == 0.0:
                            continue
                        key = (lp, lam, n == 0, kpow)
                        vec = qv * (s2pow[n] * row)
                        rad[key] = vec if key not in rad else rad[key] + vec
            rads.append(rad)

        by_wk: dict = {}
        for m, rad in enumerate(rads):
            for (lp, lam, is0, e), vec in rad.items():
                by_wk.setdefault((lp, is0, e), []).append((m, lam, vec))

        lamset = {lam for rad in rads for (_lp, lam, _i, _e) in rad}
        per_point = max(1, len(ells) * len(lamset)) * ks.size * self.r.size * 8
        chunk = max(1, int(_ACC_BUDGET // per_point))

        W0: dict = {}
        kpow: dict = {}
        for start in range(0, nb, chunk):
            stop = min(start + chunk, nb)
            acc: dict = {}
            for ei, ell in enumerate(ells):
                for (lp, is0, e), items in by_wk.items():
                    if is0:
                        if (ell, lp) not in W0:
                            W0[(ell, lp)] = Lfunc(ell, lp) - Lbar(ell, lp)[:, None]
                        weight = W0[(ell, lp)]
                    else:
                        weight = Lfunc(ell, lp)
                    if e not in kpow:
                        kpow[e] = (ks ** e)[:, None]
                    wk = None
                    for m, lam, vec in items:
                        if not start <= m < stop:
                            continue
                        if wk is None:
                            wk = kpow[e] * weight
                        term = wk * vec[None, :]
                        key = (m, ei, lam)
                        acc[key] = term if key not in acc else acc[key] + term
            if acc:
                keys = sorted(acc)
                Fs = self._tb_rows([acc[key] for key in keys],
                                   [key[2] for key in keys])
                for (m, ei, _lam), F in zip(keys, Fs):
                    Ps[m][ei] = Ps[m][ei] + FOURPI * _diag_interp(self.kg, F, ks)
            acc.clear()
        return [{ell: interp_kout(kg, CF[m][ei], k) + interp_kout(ks, Ps[m][ei], k)
                 for ei, ell in enumerate(ells)}
                for m in range(nb)]

    # ------------------------------------------------------------------ cross shot
    def cross_shot_multipoles(self, k, ells=(0, 2, 4), *, N: float = 1.0) -> dict:
        r"""Multipoles of the damped self-pair shot noise of the real--redshift cross.

        A discrete tracer pairs with itself at the same Lagrangian position but at
        real- and redshift-space-displaced Eulerian positions, so its Poisson power
        is not white:

            P_eps^rs(k, mu) = N exp(-(1/2) f^2 mu^2 k^2 sigmabar^2),

        with exactly the D_rs damping of the deterministic cross. Returns
        {ell: N (2 ell + 1)/2 int dmu L_ell(mu) e^{-k^2 dbar mu^2}} through the same
        Gaussian moments that close the exponent integrals (odd ells vanish). Add the
        result to the deterministic cross multipoles for a discrete tracer."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        dbar = 0.5 * self.f * self.f * self.sigma_bar
        a = -(k ** 2) * dbar
        nmax = max(ells) // 2 + 1
        E = _E_moments(a, nmax)
        out = {}
        for ell in ells:
            if ell % 2:
                out[ell] = np.zeros_like(k)
                continue
            b = _LL_mu2_coeffs(ell, 0)
            out[ell] = float(N) * ((2 * ell + 1) / 2.0) * sum(
                b[j] * 2.0 * E[j] for j in range(len(b)))
        return out
