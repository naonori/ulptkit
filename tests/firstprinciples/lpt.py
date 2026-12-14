"""LPT displacement kernels from the Lagrangian equations of motion, and the Jacobian
deviation kernels J_n^s built from them. Batched over momentum configurations.

The two EdS equations (dropping the common (3/2) Omega H^2),

    adj(M)_{ji} S_{i,j} = J - 1,          S = sum_n alpha_n Psi^(n),
    eps_{ijk} adj(M)_{lj} S_{k,l} = 0,    alpha_n = n(2n+1)/3,

with M_ij = delta_ij + Psi_{i,j} and J = det M, determine L_2 and L_3 from L_1 alone.
Solving them here rather than importing a published Z_3 keeps the whole chain on one
derivation and gives two independent checks: L_2 must come out as (3/7) U k/k^2, and the
resulting real-space P13 of delta_J must reproduce ulptkit's p13_J.

Fields are carried as multilinear polynomials in bookkeeping variables eps_1..eps_n, one
per momentum, so that "the order-n part with each momentum used exactly once" is the
coefficient of eps_1...eps_n. Monomials with a repeated eps are dropped on
multiplication, which makes the expansion finite and exact.

Conventions. Psi^(n) has kernel L_n, so the displacement gradient in Fourier is
A_ij = d Psi_i / d q_j -> i (sum p)_j L_{n,i}. With L_1 = i p/p^2 every A is real:
A^(1)[p] = -(p x p)/p^2, and the order-n block is written A^(n) = -W (x) k with W real,
which leaves the transverse part of L_3 free rather than assuming it away.

The multilinear coefficient of eps_1...eps_n is n! times the symmetric kernel, since a
symmetric kernel integrated against n copies of the linear field contributes once per
ordering. ``J_kernels`` divides it out, putting J_n on the convention of the standard
loop formulas P22 = 2 int [J_2]^2 P P and P13 = 6 J_1 P int J_3 P.

All matrices have shape (N, 3, 3) and all momenta (N, 3); N configurations are solved at
once, which is what makes the P13 loop integral affordable.
"""
import itertools
from math import factorial

import numpy as np

I3 = np.eye(3)


def _tr(M):
    return np.trace(M, axis1=-2, axis2=-1)


def _mm(d1, d2):
    """Matrix product of two multilinear dicts, dropping repeated eps."""
    out = {}
    for k1, v1 in d1.items():
        for k2, v2 in d2.items():
            if k1 & k2:
                continue
            k = k1 | k2
            out[k] = out.get(k, 0.0) + v1 @ v2
    return out


def _ss(s1, s2):
    out = {}
    for k1, v1 in s1.items():
        for k2, v2 in s2.items():
            if k1 & k2:
                continue
            k = k1 | k2
            out[k] = out.get(k, 0.0) + v1 * v2
    return out


def _sm(s, M):
    out = {}
    for k1, v1 in s.items():
        for k2, v2 in M.items():
            if k1 & k2:
                continue
            k = k1 | k2
            out[k] = out.get(k, 0.0) + v1[..., None, None] * v2
    return out


def _add(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0.0) + v
    return out


def _neg(d):
    return {k: -v for k, v in d.items()}


def _traces(d):
    return {k: _tr(v) for k, v in d.items()}


def _det_minus_one(A):
    """det(I + A) - 1, exact for 3x3."""
    tA = _traces(A)
    A2 = _mm(A, A)
    tA2 = _traces(A2)
    tA3 = _traces(_mm(A2, A))
    q = _ss(tA, tA)
    out = dict(tA)
    for k, v in q.items():
        out[k] = out.get(k, 0.0) + 0.5 * v
    for k, v in tA2.items():
        out[k] = out.get(k, 0.0) - 0.5 * v
    for k, v in _ss(q, tA).items():
        out[k] = out.get(k, 0.0) + v / 6.0
    for k, v in _ss(tA, tA2).items():
        out[k] = out.get(k, 0.0) - 0.5 * v
    for k, v in tA3.items():
        out[k] = out.get(k, 0.0) + v / 3.0
    return out


def _adj(A, eye):
    """adj(I + A) = I - A + A^2 + (trA) I - (trA) A + (1/2)[(trA)^2 - trA^2] I."""
    tA = _traces(A)
    A2 = _mm(A, A)
    tA2 = _traces(A2)
    Id = {frozenset(): eye}
    half = {k: 0.5 * v for k, v in _ss(tA, tA).items()}
    for k, v in tA2.items():
        half[k] = half.get(k, 0.0) - 0.5 * v
    return _add(Id, _neg(A), A2, _sm(tA, Id), _neg(_sm(tA, A)), _sm(half, Id))


def _alpha(n):
    return n * (2 * n + 1) / 3.0


def _A1(p):
    return -p[..., :, None] * p[..., None, :] / np.sum(p * p, axis=-1)[..., None, None]


def _residual(terms, full, eye):
    """(E1, E2) at the full monomial, shape (N, 4)."""
    Sg = {s: _alpha(len(s)) * v for s, v in terms.items()}
    prod = _mm(_adj(terms, eye), Sg)
    e1 = _tr(prod.get(full, 0.0 * eye)) - _det_minus_one(terms).get(full, 0.0)
    B = _mm(Sg, _adj(terms, eye)).get(full, 0.0 * eye)
    return np.stack([e1, B[..., 2, 1] - B[..., 1, 2],
                     B[..., 0, 2] - B[..., 2, 0],
                     B[..., 1, 0] - B[..., 0, 1]], axis=-1)


def L_blocks(momenta, soft_tol=1e-12):
    """{frozenset: (N,3,3) block} for every subset, orders 1..n. Also the worst residual.

    A subset whose total momentum vanishes carries no displacement: the ansatz
    A = -W (x) k degenerates there and the physical block is zero. For a pair this is
    L_2(p, -p) = 0, since U(p, -p) kills the numerator faster than k^2 kills the
    denominator. The P13 configuration (k, p, -p) hits it exactly.
    """
    n = len(momenta)
    N = momenta[0].shape[0]
    eye = np.broadcast_to(I3, (N, 3, 3)).copy()
    out = {frozenset([i]): _A1(momenta[i]) for i in range(n)}
    worst = 0.0
    scale = max(float(np.max(np.sum(m * m, axis=-1))) for m in momenta)
    for size in range(2, n + 1):
        for sub in itertools.combinations(range(n), size):
            ksub = sum(momenta[i] for i in sub)
            k2 = np.sum(ksub * ksub, axis=-1)
            soft = k2 < soft_tol * scale
            # Where the total momentum vanishes the ansatz A = -W (x) k is identically
            # zero, so the linear system degenerates. Solve with a placeholder direction
            # and discard the answer: the physical block is zero there anyway.
            ksub = np.where(soft[..., None], np.array([0.0, 0.0, 1.0]), ksub)
            ren = {v: i for i, v in enumerate(sub)}
            terms = {frozenset(ren[j] for j in s): out[frozenset(s)]
                     for m in range(1, size)
                     for s in itertools.combinations(sub, m)}
            full = frozenset(range(size))
            base = _residual({**terms, full: np.zeros((N, 3, 3))}, full, eye)
            cols = []
            for e in I3:
                W = np.broadcast_to(e, (N, 3))
                blk = -W[..., :, None] * ksub[..., None, :]
                cols.append(_residual({**terms, full: blk}, full, eye) - base)
            Jac = np.stack(cols, axis=-1)                       # (N, 4, 3)
            JT = np.swapaxes(Jac, -1, -2)
            W = np.linalg.solve(JT @ Jac, (JT @ (-base)[..., None]))[..., 0]
            blk = -W[..., :, None] * ksub[..., None, :]
            res = _residual({**terms, full: blk}, full, eye)
            worst = max(worst, float(np.max(np.abs(res[~soft]))) if (~soft).any() else 0.0)
            out[frozenset(sub)] = np.where(soft[..., None, None], 0.0, blk)
    return out, worst


def J_kernels(momenta, f, nhat, soft_tol=1e-12):
    """Symmetric kernels J_n^s of delta_Js = 1 - det(I + A^s).

    The redshift-space rotation is ORDER DEPENDENT. With EdS growth Psi^(n) ~ D^n the
    peculiar velocity carries a factor n, so

        Psi^s = sum_n R^(n) Psi^(n),   R^(n) = I + n f nhat (x) nhat,

    not a single R applied to the whole displacement. Applying R^(1) at every order
    instead is wrong from second order on: it turns the 1 + 2 f mu^2 coefficient of the
    second-order Jacobian kernel, which descends from the trace of R^(2) d Psi^(2), into
    the linear Kaiser factor, and it drops the 3 f term at third order.
    """
    blocks, resid = L_blocks(momenta, soft_tol)
    nn = np.outer(nhat, nhat)
    A = {s: (I3 + len(s) * f * nn) @ v for s, v in blocks.items()}
    d = _det_minus_one(A)
    return {s: -v / factorial(len(s)) for s, v in d.items()}, resid
