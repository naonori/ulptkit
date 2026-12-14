r"""Gaunt-dressed projection tables of the convolution expansion (Sec VI of the paper).

The convolution term couples the exponent quadrupole to the source components
(eq:cc:dSigma_def .. eq:cc:Qtab):

  1. seeding: each configuration-space source row (l, m, S, kpow, row(r))
     contributes at (lam=l, mt=m) with mu factor P_S^m(mu), the structure
     factor of eq:app:support_rows; no phase enters (the plane-wave
     i^l is folded into the basis, Sec II D of the paper);
  2. dressing: each power of the exponent quadrupole delta-Sigma multiplies by
     S_{2m}(mu) k^2 sigma_2^2(r) [eq:cc:sm for the auto spectrum, S^rs_{2m}
     of eq:src:S_cross for the real--redshift cross; the code carries both as one
     two-leg polynomial family in (f_+, f_x) = (f_X + f_Y, f_X f_Y), evaluated at
     legs (f, f) and (0, f) respectively] and couples through the real Gaunt rule
     (module ``gaunt``);
  3. projection: the mu polynomial of every dressed term, times P_lam^mt(mu),
     is projected on Legendre polynomials L_l'(mu) -> the q tables of
     eq:app:Q_moments. The 1/n! of the convolution series is NOT in the tables;
     the assembly applies it with the radial factors (eq:app:Q_assembly).

Everything is exact rational arithmetic end to end: the Gaunt coefficients,
the S_{2m} factors, and the mu integrals are Fractions, so exact zeros are exact
and the emitted coefficients are correctly rounded floats.  The growth rates
enter only through the leg-symmetric combinations f_+ = f_X + f_Y and
f_x = f_X f_Y, carried as polynomial variables: every table entry is a small
coefficient array over (f_+^j f_x^k), and ``dressed_qtables`` depends only on
the component STRUCTURE (the (L, l, m, kpow) list), the truncation, and the l'
range -- not on the growth rates or the bias values.  One cached generation
serves every (f, legs, bias) of a session; the per-model cost is the
sub-millisecond polynomial evaluation ``eval_fpoly``.  The assembly that
consumes the tables lives in ``assembly.RSDMultipoles``.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np

from .gaunt import assoc_legendre, legendre, real_gaunt

# ---------------------------------------------------------------------------
# Sparse exact polynomials: {(i, j, k): Fraction} for mu^i f_+^j f_x^k, paired
# with the residual power w of sqrt(1 - mu^2) as (w, dict).
_ZERO = Fraction(0)


def _pmul(a, b):
    wa, ca = a
    wb, cb = b
    out: dict = {}
    for (i1, j1, k1), v1 in ca.items():
        for (i2, j2, k2), v2 in cb.items():
            key = (i1 + i2, j1 + j2, k1 + k2)
            out[key] = out.get(key, _ZERO) + v1 * v2
    w = wa + wb
    while w >= 2:
        w -= 2
        nxt: dict = {}
        for (i, j, k), v in out.items():
            nxt[(i, j, k)] = nxt.get((i, j, k), _ZERO) + v
            nxt[(i + 2, j, k)] = nxt.get((i + 2, j, k), _ZERO) - v
        out = nxt
    return (w, {k_: v for k_, v in out.items() if v})


def _padd(a, b):
    wa, ca = a
    wb, cb = b
    if wa != wb:
        raise ValueError("mixed sqrt parity at one key")
    out = dict(ca)
    for key, v in cb.items():
        out[key] = out.get(key, _ZERO) + v
    return (wa, {k_: v for k_, v in out.items() if v})


def _pscale(a, s):
    w, c = a
    s = Fraction(s)
    return (w, {k_: v * s for k_, v in c.items()})


def _padd_scaled(dst, src, s):
    """dst += s * src for (w, dict) pairs; dst dict is mutated (caller owns it)."""
    wd, cd = dst
    ws, cs = src
    if wd != ws:
        raise ValueError("mixed sqrt parity at one key")
    s = Fraction(s)
    for key, v in cs.items():
        cd[key] = cd.get(key, _ZERO) + v * s
    return dst


@lru_cache(maxsize=None)
def _mono_leg(i: int, lp: int) -> Fraction:
    """int_{-1}^{1} dmu mu^i L_lp(mu), exact (zero unless lp <= i, i - lp even)."""
    if lp > i or (i - lp) % 2 != 0:
        return _ZERO
    out = _ZERO
    for tpow, c in enumerate(legendre(lp)):
        if c and (i + tpow) % 2 == 0:
            out += Fraction(c) * Fraction(2, i + tpow + 1)
    return out


def _pint(term):
    """int_{-1}^{1} dmu -> {(j, k): Fraction}; w must be even by parity."""
    w, c = term
    if w % 2 != 0:
        raise ValueError("odd residual sqrt(1-mu^2) power: parity violation")
    while w >= 2:
        w -= 2
        nxt: dict = {}
        for (i, j, k), v in c.items():
            nxt[(i, j, k)] = nxt.get((i, j, k), _ZERO) + v
            nxt[(i + 2, j, k)] = nxt.get((i + 2, j, k), _ZERO) - v
        c = nxt
    out: dict = {}
    for (i, j, k), v in c.items():
        if i % 2 == 0 and v:
            out[(j, k)] = out.get((j, k), _ZERO) + v * Fraction(2, i + 1)
    return {k_: v for k_, v in out.items() if v}


@lru_cache(maxsize=None)
def _passoc(l, m):
    w, c = assoc_legendre(l, m)
    return (w, {(i, 0, 0): Fraction(x) for i, x in enumerate(c) if x})


@lru_cache(maxsize=None)
def _pleg(l):
    return (0, {(i, 0, 0): Fraction(x) for i, x in enumerate(legendre(l)) if x})


def _S2m_factors():
    """{m: (w, dict)} of the exponent quadrupole components as exact polynomials in the
    two-leg variables (f_+, f_x); not a paper notation. At legs (f, f), f_+ = 2f and
    f_x = f^2, they are S_{2m}(mu, f) of eq:cc:sm; at legs (0, f) they are
    S^rs_{2m} of eq:src:S_cross (checked in tests/test_gaunt.py). They are the associated-Legendre coefficients of
    the geometric quadrupole 3 (k~_X.r^)(k~_Y.r^) - k~_X.k~_Y (per k^2); the i^2 of the
    basis (Sec II D of the paper) supplies the minus sign of eq:src:Sigma_lin_vec, so
    Sigma_2m = S_2m k^2 sigma_2^2 with no explicit sign:

        S_20 = -1 + (3 + 2 f_+ + 2 f_x) mu^2,
        S_21 = (2 + f_+)/3 L_2^1(mu),
        S_22 = (1/6) L_2^2(mu).
    """
    S20 = (0, {(0, 0, 0): Fraction(-1), (2, 0, 0): Fraction(3),
              (2, 1, 0): Fraction(2), (2, 0, 1): Fraction(2)})
    w1, p21 = _passoc(2, 1)
    c1: dict = {}
    for (i, _j, _k), v in p21.items():
        c1[(i, 0, 0)] = Fraction(2, 3) * v
        c1[(i, 1, 0)] = Fraction(1, 3) * v
    S22 = _pscale(_passoc(2, 2), Fraction(1, 6))
    return {0: S20, 1: (w1, c1), 2: S22}


def eval_fpoly(q, fplus, fcross):
    """Evaluate a (f_+, f_x) coefficient array at numeric growth rates."""
    ns, npow = q.shape
    vs = fplus ** np.arange(ns)
    vp = fcross ** np.arange(npow)
    return float(vs @ q @ vp)


def _to_array(d):
    """{(j, k): Fraction} -> float array (exact zeros stay exact)."""
    jmax = max(j for j, _k in d)
    kmax = max(k for _j, k in d)
    out = np.zeros((jmax + 1, kmax + 1))
    for (j, k), v in d.items():
        out[j, k] = float(v)
    return out


# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def dressed_qtables(nmax: int, struct: tuple):
    """[{(lam, lp): {(rowid, kpow): (f_+, f_x) coefficient array}} for
    n = 0..nmax].

    ``struct``: tuple of (l, m, S, kpow) describing the source rows in order
    (S the structure index of eq:app:support_rows); rowid indexes it.
    Every term of order n carries [sigma_2^2(r)]^n implicitly (applied by the
    assembly, eq:app:Q_assembly). The l' range of each entry is the
    degree of its mu polynomial, i.e. the selection rule of
    eq:cc:ellp_bound.
    Growth-rate independent: evaluate the entries with ``eval_fpoly``.
    """
    S2m = _S2m_factors()
    # state: {(lam, mt, rowid, kpow): (w, dict)}
    state: dict = {}
    for rowid, (l, m, S, kpow) in enumerate(struct):
        term = _passoc(S, m)
        key = (l, m, rowid, kpow)
        state[key] = _padd(state[key], term) if key in state else term

    tables = []
    for n in range(0, nmax + 1):
        if n > 0:
            new: dict = {}
            for (lam, mt, rowid, kpow), mu in state.items():
                for m1 in (0, 1, 2):
                    G = real_gaunt(2, m1, lam, mt)
                    if not G:
                        continue
                    mus = _pmul(mu, S2m[m1])
                    for (lam2, mt2), g in G.items():
                        key = (lam2, mt2, rowid, kpow + 2)
                        if key in new:
                            _padd_scaled(new[key], mus, g)
                        else:
                            new[key] = _pscale(mus, g)
            state = new
        # project: q^{(n)}_{lam l'} = (2l'+1)/2 int L_l' sum_mt t P_lam^mt
        # (eq:app:Q_moments; the 1/n! belongs to eq:app:Q_assembly)
        # The mu integral against L_l' uses the exact monomial moments
        # _mono_leg(i, l') = int mu^i L_l' dmu instead of a polynomial product
        # per l': same rationals, an order of magnitude cheaper.
        tab: dict = {}
        for (lam, mt, rowid, kpow), mu in state.items():
            w, c = _pmul(mu, _passoc(lam, mt))
            if w % 2 != 0:
                raise ValueError(
                    "odd residual sqrt(1-mu^2) power: parity violation")
            while w >= 2:
                w -= 2
                nxt: dict = {}
                for (i, j, k_), v in c.items():
                    nxt[(i, j, k_)] = nxt.get((i, j, k_), _ZERO) + v
                    nxt[(i + 2, j, k_)] = nxt.get((i + 2, j, k_), _ZERO) - v
                c = nxt
            imax = max((i for (i, _j, _k) in c), default=-1)
            for lp in range(0, imax + 1):
                val: dict = {}
                for (i, j, k_), v in c.items():
                    Mi = _mono_leg(i, lp)
                    if Mi:
                        key2 = (j, k_)
                        val[key2] = val.get(key2, _ZERO) + v * Mi
                val = {k2: v for k2, v in val.items() if v}
                if not val:
                    continue
                q = {k_: Fraction(2 * lp + 1, 2) * v
                     for k_, v in val.items()}
                d = tab.setdefault((lam, lp), {})
                if (rowid, kpow) in d:
                    prev = d[(rowid, kpow)]
                    for k_, v in q.items():
                        prev[k_] = prev.get(k_, _ZERO) + v
                else:
                    d[(rowid, kpow)] = q
        tables.append({key: {rk: _to_array(v) for rk, v in d.items()
                             if any(v.values())}
                       for key, d in tab.items()})
    return [{key: d for key, d in tab.items() if d} for tab in tables]
