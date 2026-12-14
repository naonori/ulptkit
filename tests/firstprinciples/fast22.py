"""22-type source loop by the FAST-PT route: products of configuration-space transforms.

The second-order source kernel factorizes exactly between the two internal momenta. With
Ehat_ij = p_i p_j / p^2 on each leg, s = nhat . Ehat . nhat, v_j = (Ehat nhat)_j, and
beta = 1/2 - (3/14)(1 + 2 f mu^2) + (2/7) c2 (mu = khat.nhat, external),

    Jc_2(p1, p2) = -beta + beta (Ehat_1 : Ehat_2) - (f/2)(s_1 + s_2) + f (v_1 . v_2).

Every term is a per-leg tensor of degree two in phat contracted with the other leg or with
the line of sight; the f^2 s_1 s_2 pieces cancel identically, which is the structural form
of the cancellation the companion paper notes for the same product. The product of two such kernels therefore
factorizes as well, with per-leg monomials in phat of degree at most four.

Given that,

    int d^3p1 d^3p2 delta_D(p1 + p2 - k) F(p1) G(p2)
        = (2pi)^3 int d^3r e^{-i k.r} f(r) g(r),

so the loop becomes a product of configuration-space transforms of phat monomials,

    T^(M)_{i1..iM}(r) = int d^3p/(2pi)^3 e^{i p.r} phat_{i1}..phat_{iM} P(p),

which are isotropic tensors built from delta, rhat and the three transforms xi_0, xi_2,
xi_4. Contracting them gives Pi(r, eta) with eta = nhat.rhat, and since Pi does not depend
on khat.rhat the plane wave integrates by the addition theorem to

    P22_L(k) = 2 . 4pi (-i)^L int dr r^2 Pi_L(r) j_L(k r),

one Hankel transform per multipole and no two-dimensional quadrature anywhere.
"""
import numpy as np
from numpy.polynomial.legendre import Legendre

_I3 = np.eye(3)
_RHAT = np.array([0.0, 0.0, 1.0])
_LABELS = "abcdefgh"


def leg_tensors(xi0, xi2, xi4):
    """(T0, T2, T4) of the phat monomials, with rhat along z."""
    d, z = _I3, _RHAT
    zz = np.outer(z, z)
    T2 = ((xi0 + xi2)[:, None, None] / 3.0 * d - xi2[:, None, None] * zz)
    a = xi0 / 15.0 + 2.0 * xi2 / 21.0 + xi4 / 35.0
    b = -(xi2 + xi4) / 7.0
    c = xi4
    dd = (np.einsum("ij,kl->ijkl", d, d) + np.einsum("ik,jl->ijkl", d, d)
          + np.einsum("il,jk->ijkl", d, d))
    dz = (np.einsum("ij,kl->ijkl", d, zz) + np.einsum("ik,jl->ijkl", d, zz)
          + np.einsum("il,jk->ijkl", d, zz) + np.einsum("jk,il->ijkl", d, zz)
          + np.einsum("jl,ik->ijkl", d, zz) + np.einsum("kl,ij->ijkl", d, zz))
    zzzz = np.einsum("ij,kl->ijkl", zz, zz)
    T4 = (a[:, None, None, None, None] * dd + b[:, None, None, None, None] * dz
          + c[:, None, None, None, None] * zzzz)
    return xi0, T2, T4


def kernel_terms(f, bias):
    """[(coef, mu-power q, slots1, slots2)] of Jc_2, one entry per factorized term."""
    b1u, b2u, _b3u = bias
    c2 = b1u + b2u
    bc = 2.0 / 7.0 + (2.0 / 7.0) * c2
    bm = -(3.0 / 7.0) * f
    return [(-bc, 0, (), ()),
            (-bm, 1, (), ()),
            (+bc, 0, ("a", "b"), ("a", "b")),
            (+bm, 1, ("a", "b"), ("a", "b")),
            (-0.5 * f, 0, ("n", "n"), ()),
            (-0.5 * f, 0, (), ("n", "n")),
            (+f, 0, ("a", "n"), ("a", "n"))]


def _contract(T, slots, nhat):
    """Contract the rank-len(slots) tensor: 'n' slots with nhat, others left free.

    nhat carries a leading node axis, so every line of sight is done in one call; the
    per-node Python loop was the whole cost of this module before.
    """
    if not slots:
        return np.broadcast_to(T[:, None], (T.shape[0], nhat.shape[0]))
    ops = [T]
    subs = ["r" + "".join(_LABELS[i] for i in range(len(slots)))]
    out = ""
    for i, s in enumerate(slots):
        if s == "n":
            ops.append(nhat)
            subs.append("e" + _LABELS[i])
        else:
            out += _LABELS[i]
    if not any(s == "n" for s in slots):
        val = np.einsum(",".join(subs) + "->r" + out, *ops)
        return np.broadcast_to(val[:, None], (val.shape[0], nhat.shape[0]) + val.shape[1:])
    return np.einsum(",".join(subs) + "->re" + out, *ops)


def _term_value(tens, slots, nhat):
    T = tens[{0: 0, 2: 1, 4: 2}[len(slots)]]
    return _contract(T, slots, nhat)


def pi_of_eta(xis, legs, etas, qmax=2):
    """Pi^{(q)}(r, eta) for q = 0..qmax, shape (qmax+1, n_eta, nr)."""
    tens = leg_tensors(*xis)
    A = kernel_terms(*legs[0])
    B = kernel_terms(*legs[1])
    nr = xis[0].size
    st = np.sqrt(np.maximum(0.0, 1.0 - etas * etas))
    nhat = np.stack([st, np.zeros_like(etas), etas], axis=-1)
    out = np.zeros((qmax + 1, etas.size, nr))
    if True:
        for cA, qA, s1A, s2A in A:
            for cB, qB, s1B, s2B in B:
                ren = {lb: lb.upper() for lb in set(s1B) | set(s2B) if lb != "n"}
                s1 = s1A + tuple(ren.get(s, s) for s in s1B)
                s2 = s2A + tuple(ren.get(s, s) for s in s2B)
                v1 = _term_value(tens, s1, nhat)
                v2 = _term_value(tens, s2, nhat)
                # The einsum label of a free slot is fixed by its POSITION in the slot
                # tuple, not by its rank among the free slots: an 'n' slot in between
                # shifts them. Keying the lookup on the position is the whole of it, and
                # getting it wrong is invisible unless both legs carry an interleaved
                # 'n', which happens only when both tracers have f != 0.
                pos1 = [i for i, s in enumerate(s1) if s != "n"]
                free2 = [s for s in s2 if s != "n"]
                if pos1:
                    i1 = "re" + "".join(_LABELS[i] for i in pos1)
                    lut = {s1[i]: _LABELS[i] for i in pos1}
                    i2 = "re" + "".join(lut[s] for s in free2)
                    val = np.einsum(f"{i1},{i2}->re", v1, v2)
                else:
                    val = v1 * v2
                out[qA + qB] += cA * cB * val.T
    return out


def pi_quadratic_form(legs, etas, qmax=2):
    """C^{(q)}_{ab}(eta) with Pi^{(q)} = sum_{ab} C_ab xi_a xi_b, a, b in {0, 2, 4}.

    Every leg tensor is linear in (xi_0, xi_2, xi_4), so Pi is a quadratic form in that
    triple and the whole tensor algebra collapses to six radial products. Extracting the
    form once and reusing it is what the production C22 table does for the SPT kernel;
    doing it here removes the per-cosmology tensor work entirely.
    """
    e = np.eye(3)
    Q = {}
    for a in range(3):
        Q[a] = pi_of_eta([np.array([e[a][i]]) for i in range(3)], legs, etas, qmax)[..., 0]
    C = np.zeros((qmax + 1, etas.size, 3, 3))
    for a in range(3):
        C[..., a, a] = Q[a]
        for b in range(a + 1, 3):
            v = [np.array([e[a][i] + e[b][i]]) for i in range(3)]
            cross = pi_of_eta(v, legs, etas, qmax)[..., 0] - Q[a] - Q[b]
            C[..., a, b] = C[..., b, a] = 0.5 * cross
    return C


def p22_multipoles_fast(eng, kg, legs, ells=(0, 2, 4, 6, 8), n_eta=12, l2max=8,
                        form=None):
    """Same as p22_multipoles, with the quadratic form precomputed."""
    etas, wet = np.polynomial.legendre.leggauss(n_eta)
    C = pi_quadratic_form(legs, etas) if form is None else form
    xis = np.stack([eng.xi(0, 0), eng.xi(0, 2), eng.xi(0, 4)])
    prod = np.einsum("ar,br->abr", xis, xis)
    Pi = np.einsum("qeab,abr->qer", C, prod)
    return _assemble(eng, kg, Pi, etas, wet, ells, l2max)


def _assemble(eng, kg, Pi, etas, wet, ells, l2max):
    nq = Pi.shape[0]
    l2s = list(range(0, l2max + 1, 2))
    rows, meta = [], []
    for q in range(nq):
        for l2 in l2s:
            proj = (2 * l2 + 1) / 2.0 * (wet * Legendre.basis(l2)(etas))
            rows.append(proj @ Pi[q])
            meta.append((q, l2))
    F = eng.transform_back_rows(np.stack(rows), [m[1] for m in meta])
    mus, wm = np.polynomial.legendre.leggauss(2 * (l2max + nq) + 4)
    Pkmu = np.zeros((mus.size, kg.size))
    for (q, l2), Fi in zip(meta, F):
        ph = (1j ** l2).real
        Pkmu += np.outer(mus ** (2 * q) * Legendre.basis(l2)(mus), 8.0 * np.pi * ph * Fi)
    return {L: (2 * L + 1) / 2.0 * ((wm * Legendre.basis(L)(mus)) @ Pkmu) for L in ells}


def p22_multipoles(eng, kg, legs, ells=(0, 2, 4, 6, 8), n_eta=12, l2max=8):
    """{L: P22_L(k)} on kg, by one Hankel transform per (q, l2) and a mu projection."""
    etas, wet = np.polynomial.legendre.leggauss(n_eta)
    xis = [eng.xi(0, 0), eng.xi(0, 2), eng.xi(0, 4)]
    Pi = pi_of_eta(xis, legs, etas)
    return _assemble(eng, kg, Pi, etas, wet, ells, l2max)
