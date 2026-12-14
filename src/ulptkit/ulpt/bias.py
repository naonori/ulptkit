r"""Redshift-space bias sector: field convention, monomial basis, linear nuisances.

Field convention. The bias expansion is written in the initial conditions, so the
bias operators do not know about the redshift-space map: the source is
delta_Js + delta_b (eq:spt:delta_b), with delta_b built from the real-space
Jacobian blocks. The tracer source kernels (eq:src:Jcal, J_{s,n} = J_n + f Q_n
of eq:pert:Jns_split) are

    J_{g,1}(p)          = b1 + f mu_p^2,                    b1 = 1 + b1u,
    J_{g,2}(p1, p2)     = bar b_2 J_2 + f Q_2,              bar b_2 = b1 + b2u,
    J_{g,3}(k, p, -p)   = (b1 + b3u) J_3 + f Q_3,

i.e. the linear leg carries b1 + f mu_p^2 (NOT b1 K_1), which the Kaiser coefficient
K_0 = b1^2 + (2/3) b1 f + (1/5) f^2 (eq:src:scalar_coeffs) fixes uniquely.

Monomial basis. Every assembled multipole is exactly linear in the eight monomials

    (1, b1, b1^2, b2u, b1 b2u, b2u^2, b3u, b1 b3u):

the loop corrections generate 1, b1, b1^2, bar b_2, bar b_2 b1, bar b_2^2, and
bar b_2 = b1 + b2u keeps them inside the span. The basis is built by evaluating the model at eight probe biases
and inverting the (small, integer) monomial matrix exactly, so a bias sweep costs a
length-8 dot product per multipole instead of a full assembly.

f device. The growth rate is not free after assembly (the resummation exponent is not
polynomial in f), but the f-independent ingredients are computed once per linear power
and reused across f: the dressed projection tables are exact polynomials in (f_+, f_x)
(``conv_components``, Appendix D of the paper) and the radial rows of the source depend on f
only through rational coefficients (``components``). What that buys is a discount, not
freedom: the radial assembly is rebuilt per f. Bias is the parameter that really is
free after one build: a dot product.

Linear nuisances. At fixed (b1u, b2u) the model is exactly linear in (b3u, N): b3u
enters through the monomial columns 6 and 7 and the shot amplitude N adds to the
monopole. Both can therefore be eliminated from a fit in closed form, either profiled
(exact minimization, no Occam term) or marginalized with a Gaussian prior (which keeps
the ln|F| term). ``analysis.linear_nuisance`` implements both against a bias basis.
"""
from __future__ import annotations

import numpy as np

class BiasBasis(dict):
    """{ell: (8, nk)} basis multipoles, carrying what a bare dict cannot.

    The auto and cross bases have identical structure, so on a bare dict passing one where
    the other belongs shifts the answer by about 15 per cent with nothing to catch it, and
    a fit can be run against a basis tabulated on a different k grid of the same length.
    The tag and the grid travel with the basis so that both raise. Subclassing dict rather
    than replacing it keeps ``for ell in basis`` and ``basis[ell]`` working unchanged.
    """

    def __init__(self, mapping, *, kind: str, k=None, ells=None) -> None:
        super().__init__(mapping)
        self.kind = kind
        self.k = None if k is None else np.asarray(k, dtype=float)
        self.ells = None if ells is None else tuple(ells)

    def copy(self) -> "BiasBasis":
        """An independent copy: the arrays are copied too, and kind, k and ells are kept."""
        return BiasBasis({ell: np.array(B, copy=True) for ell, B in self.items()},
                         kind=self.kind, k=self.k, ells=self.ells)

    def __repr__(self) -> str:
        nk = "?" if self.k is None else self.k.size
        return f"BiasBasis(kind={self.kind!r}, ells={self.ells}, nk={nk})"


def _require_kind(basis, want: str, who: str) -> None:
    """Refuse a basis of the wrong kind. Untagged bases pass, so hand-built ones work."""
    kind = getattr(basis, "kind", None)
    if kind is not None and kind != want:
        raise ValueError(
            f"{who} needs the {want} basis but was given the {kind} one. The two have "
            "the same shape, so this would otherwise return a plausible spectrum that "
            f"is wrong by around 15 per cent. Use "
            f"{'bias_basis' if want == 'auto' else 'cross_bias_basis'}.")


# Eight monomials, ordered to match _PROBES.
RSD_MONOMIALS = ("1", "b1", "b1^2", "b2u", "b1*b2u", "b2u^2", "b3u", "b1*b3u")

# Probe biases (b1u, b2u, b3u), chosen so the monomial matrix is a small integer
# matrix invertible exactly over Fractions.
_PROBES = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0),
           (0.0, 1.0, 0.0), (0.0, 2.0, 0.0), (1.0, 1.0, 0.0),
           (0.0, 0.0, 1.0), (1.0, 0.0, 1.0))


def rsd_monomials(b1u: float, b2u: float, b3u: float) -> tuple:
    """The eight monomials at a bias point (b1 = 1 + b1u), in the order
    (1, b1, b1^2, b2u, b1 b2u, b2u^2, b3u, b1 b3u); row i of a redshift-space basis
    multiplies entry i."""
    b1 = 1.0 + b1u
    return (1.0, b1, b1 * b1, b2u, b1 * b2u, b2u * b2u, b3u, b1 * b3u)


def _probe_inverse() -> list:
    """Exact inverse of the 8x8 probe-monomial matrix (Gauss-Jordan over Fractions)."""
    from fractions import Fraction as Fr
    n = len(_PROBES)
    rows = []
    for (b1u, b2u, b3u) in _PROBES:
        b1 = Fr(1) + Fr(b1u)
        b2, b3 = Fr(b2u), Fr(b3u)
        rows.append([Fr(1), b1, b1 * b1, b2, b1 * b2, b2 * b2, b3, b1 * b3])
    A = [row + [Fr(1 if i == j else 0) for j in range(n)] for i, row in enumerate(rows)]
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                fac = A[r][c]
                A[r] = [x - fac * y for x, y in zip(A[r], A[c])]
    return [[float(A[i][n + j]) for j in range(n)] for i in range(n)]


def _assembly_of(model):
    """The assembly layer of a model.

    Accepts either an ``RSDMultipoles`` or the public ``RedshiftSpaceULPT`` wrapper,
    which holds it as ``.model``. The helpers below drive the assembly directly (probe
    biases, the cross flag), neither of which the wrapper's convenience
    API exposes, so the wrapper is unwrapped here rather than at every call site."""
    return getattr(model, "model", model)


def rsd_bias_basis(model, k, ells=(0, 2, 4)) -> dict:
    """{ell: (8, nk)} basis multipoles of an ``RSDMultipoles`` model.

    A ``RedshiftSpaceULPT`` instance is also accepted and is unwrapped to its assembly.
    The eight probes are assembled in one shared pass
    (``RSDMultipoles.multipoles_many``): the angular tables, the L functions and the
    weight of every term are bias independent and are formed once, and the backward
    transforms of all the probes are batched into one call."""
    model = _assembly_of(model)
    probes = model.multipoles_many(k, ells, _PROBES)
    inv = _probe_inverse()
    n = len(probes)
    return BiasBasis({ell: np.stack([sum(inv[a][j] * probes[j][ell] for j in range(n))
                                     for a in range(n)]) for ell in ells},
                     kind="auto", k=k, ells=ells)


def combine_rsd(basis: dict, b1u: float, b2u: float, b3u: float,
                N: float = 0.0) -> dict:
    """Contract a bias basis with the monomials (+ shot amplitude N on the monopole)."""
    _require_kind(basis, "auto", "combine_rsd")
    c = np.asarray(rsd_monomials(b1u, b2u, b3u), dtype=float)
    out = {ell: c @ basis[ell] for ell in basis}
    if N != 0.0 and 0 in out:
        out[0] = out[0] + N
    return out


def rsd_cross_bias_basis(model, k, ells=(0, 2, 4)) -> dict:
    """{ell: (8, nk)} basis multipoles of the real--redshift cross spectrum.

    Same eight-probe construction as ``rsd_bias_basis`` on the cross assembly. The
    constant monomial has no support in the cross (its Kaiser factor is
    (b1 + f mu^2) b1 and every loop kernel carries at least one power of b1, b2u or
    b3u), so the first basis row vanishes to numerical precision and the effective
    cross basis has seven members; the eight-monomial layout is kept so auto and
    cross bases contract with the same monomial vector. A ``RedshiftSpaceULPT`` instance
    is also accepted and is unwrapped to its assembly."""
    model = _assembly_of(model)
    probes = model.multipoles_many(k, ells, _PROBES, cross=True)
    inv = _probe_inverse()
    n = len(probes)
    return BiasBasis({ell: np.stack([sum(inv[a][j] * probes[j][ell] for j in range(n))
                                     for a in range(n)]) for ell in ells},
                     kind="cross", k=k, ells=ells)


def combine_rsd_cross(basis: dict, b1u: float, b2u: float, b3u: float,
                      shot: dict | None = None) -> dict:
    """Contract a cross bias basis with the monomials.

    The cross shot noise is not white; pass the damped multipoles from
    ``RedshiftSpaceULPT.cross_shot_multipoles`` as `shot` to include a discrete
    tracer's self-pair term."""
    _require_kind(basis, "cross", "combine_rsd_cross")
    c = np.asarray(rsd_monomials(b1u, b2u, b3u), dtype=float)
    out = {ell: c @ basis[ell] for ell in basis}
    if shot:
        for ell in out:
            if ell in shot:
                out[ell] = out[ell] + shot[ell]
    return out

