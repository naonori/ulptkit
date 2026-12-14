r"""Real-space source correlator multipoles of one-loop ULPT (Sec VIII of the paper; the
SPT-matched verification reference, not on the production path).

The one-loop source correlator is an exact second-degree polynomial in nu = khat . rhat
(eq:src:xiJ_multipole),

    xi_J^(1-loop)(k, r) = sum_{l<=2} xi_{J,l}(k, r) L_l(nu),
    xi_{J,0}(k, r) = xi_lin(r) + (a)(r) - (1/3) k^2 U^2(r)      (tree included),
    xi_{J,1}(k, r) = i k D(r),      D = 2 [ Ucal(r) + Bfrak(r) ],
    xi_{J,2}(k, r) = -(2/3) k^2 U^2(r),
    xi_{J,l>=3} = 0 exactly,

with the radial ingredients (all one-dimensional transforms of the linear power):

    U(r)    = -xi^{-1}_1(r)                         (the f = 0 limit of eq:src:Us_uv),
    Ucal(r) = 1/(2pi^2) int dp p^2 P(p) Lfrak(p) j_1(p r)   (local name: the K_3 dipole
              term of eq:src:xiJ_l, written through jacobian.lfrak),
    Bfrak(r)= (8/21) [ U xi^0_0 + (2/5) U xi^0_2 + (3/5) xi^{-1}_3 xi^0_2 ]  (local name: the
              I_2 dipole term of eq:src:xiJ_l, i.e. -(4/7) times the j_1 bilinear of eq:src:I_eval),
    (a)(r)  = inverse transform of P_JJ^(1-loop)(p) = P22_J + P13_J.

(a) is the only piece whose inverse transform is legitimate: it is the auto correlator of
delta_J and carries no external wavevector. The factorized piece -k^2 nu^2 U^2 supplies
both k^2 terms via nu^2 = 1/3 + (2/3) L_2 (xi^gamma_l = eng.xi(gamma, l),
eq:spt:xi_l_gamma).

Biased tracers reuse every block with bias prefactors. With b1 = 1 + b1u the source field
is Y^(1) = b1 dJ^(1), Y^(2) = (b1 + b2u) dJ^(2), Y^(3) = (b1 + b3u) dJ_U^(3) (the V piece
drops at one loop), so per monomial:

  auto  (b1^2, b1 b2u, b2u^2, b1 b3u):
      xi_{J,0}: b1^2 (xi_lin + a22 + a13) + 2 b1 b2u a22 + b2u^2 a22 + b1 b3u a13
      D       : 2 b1^2 (Ucal + Bfrak) + 2 b1 b2u Bfrak
      k^2 U^2 : b1^2 only
  cross (b1, b2u, b3u):
      xi_{J,0}: b1 (xi_lin + a22 + a13) + b2u a22 + (b3u/2) a13
      D       : 2 b1 (Ucal + Bfrak) + b2u Bfrak
      k^2 U^2 : b1 only

The cross rows are the auto rows with the b2u / b3u entries halved; in the dipole this
rests on (b2) = (b3) as functions of r (an identity of the real-space kernels, not an
inheritance from the loop sector). Matter is the cross basis at b1 = 1, b2u = b3u = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn

from .displacement import displacement_sigmas
from ..core.fftlog import FOURPI
from ..core.grids import trapezoid
from .jacobian import lfrak, p13_J, p22_J


class SourceReal:
    """Radial source ingredients on the engine grid, computed once per linear power.

    The engine must hold the linear power on entry; it is left holding it on exit.
    Attributes (all on r = eng.r unless noted): xi00, xi02, xi11, xi13, U, U2, Ucal,
    Bfrak, D, a22_r, a13_r, a_r, and the k-space p22, p13 on eng.k; the displacement
    dispersions sigma_bar (scalar), sig0reg, twosig2.
    """

    def __init__(self, eng, P) -> None:
        self.eng = eng
        self.P = np.asarray(P, dtype=float)
        self.r = eng.r
        self.kg = eng.k

        self.sigma_bar, self.sig0reg, self.twosig2 = displacement_sigmas(eng)

        self.xi00 = eng.xi(0, 0)
        self.xi02 = eng.xi(0, 2)
        self.xi11 = eng.xi(-1, 1)
        self.xi13 = eng.xi(-1, 3)
        self.U = -self.xi11
        self.U2 = self.U ** 2

        # Loop integrals of the (a) term, then back to configuration space.
        self.p22 = p22_J(eng)
        self.p13 = p13_J(self.kg, self.P)
        self.a22_r = self._inverse(self.p22)
        self.a13_r = self._inverse(self.p13)
        self.a_r = self.a22_r + self.a13_r

        # Dipole scalars.
        L = lfrak(self.kg, self.P)
        eng.set_power(self.P * L)
        self.Ucal = eng.xi(0, 1)
        eng.set_power(self.P)
        self.Bfrak = (8.0 / 21.0) * (self.U * self.xi00
                                     + 0.4 * self.U * self.xi02
                                     + 0.6 * self.xi13 * self.xi02)
        self.D = 2.0 * (self.Ucal + self.Bfrak)

    def _inverse(self, Pk):
        """Inverse transform of a k-independent spectrum; legitimate for (a) only."""
        self.eng.set_power(Pk)
        out = self.eng.xi(0, 0)
        self.eng.set_power(self.P)
        return out

    # ------------------------------------------------------------------
    def basis_arrays(self, cross: bool):
        """(xi0, D, has_k2) per unit bias monomial, each a stack of r-grid rows.

        xi0 rows are the k-independent part of xi_{J,0}; the k^2 U^2 pieces ride on the
        monomial rows flagged by has_k2 (b1^2 for auto, b1 for cross) and are attached at
        assembly time where k is known.
        """
        z = np.zeros_like(self.r)
        base0 = self.xi00 + self.a22_r + self.a13_r
        baseD = 2.0 * (self.Ucal + self.Bfrak)
        if cross:
            xi0 = np.array([base0, self.a22_r, 0.5 * self.a13_r])
            Dc = np.array([baseD, self.Bfrak, z])
            has_k2 = np.array([1.0, 0.0, 0.0])
        else:
            xi0 = np.array([base0, 2.0 * self.a22_r, self.a22_r, self.a13_r])
            Dc = np.array([baseD, 2.0 * self.Bfrak, z, z])
            has_k2 = np.array([1.0, 0.0, 0.0, 0.0])
        return xi0, Dc, has_k2

    def multipoles_at_k(self, k: float, *, tree: bool = True):
        """(xi_{J,0}, D, xi_{J,2}) of MATTER at one k, on the r grid.

        xi_{J,1} = i k D (D real); with tree=False the linear monopole is removed
        (the closure-test convention).
        """
        xi0 = self.a_r - (k * k / 3.0) * self.U2
        if tree:
            xi0 = xi0 + self.xi00
        xi2 = -(2.0 * k * k / 3.0) * self.U2
        return xi0, self.D, xi2


# --------------------------------------------------------------------- projection
def logint(r, y):
    """int dr y(r) on a log-spaced grid, done as int dlnr (r y) for accuracy."""
    return trapezoid(r * y, np.log(r))


# ----------------------------------------------------------------------
def source_power(k, r, xi0, D, xi2):
    """P_J(k) = 4pi int dr r^2 [ xi0 j0 + k D j1 - xi2 j2 ] at one k (scalar)."""
    x = k * r
    integ = (xi0 * spherical_jn(0, x) + k * D * spherical_jn(1, x)
             - xi2 * spherical_jn(2, x))
    return FOURPI * logint(r, r * r * integ)


