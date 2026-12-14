r"""Linear displacement dispersions: the exponent of the displacement-mapping factor.

    Sigma^lin_00(k, r; mu) = S_00(mu, f) k^2 sigma_0^2(r),
    Sigma^lin_2m(k, r; mu) = S_2m(mu, f) k^2 sigma_2^2(r),   m = 0, 1, 2,
    Sigma^lin_bar(k, mu)   = S_00(mu, f) k^2 sbar^2                  (zero lag),

(eq:src:Sigma_lin_channels / eq:src:Sigma_bar_lin; at f = 0 the quadrupole,
including the i^2 of the basis, collapses to -2 L_2(nu) k^2 sigma_2^2(r)), with
sigma_l^2 = xi^{-2}_l / 3 of eq:src:sigma_l_def (no phase factor; sigma_2^2 >= 0 for a
LCDM spectrum) and
sigma_0,reg^2 = sbar^2 - sigma_0^2 of eq:src:sigma_0_reg,

both built from the LINEAR power alone -- the mapping factor is resummed with the
Gaussian (linear) displacement, so no loop kernel enters here. This is the one place the
displacement field itself is turned into numbers, which makes it the entry point for any
change to the displacement (reconstruction shifts it; modified gravity changes the growth
that feeds it).
"""
from __future__ import annotations

# ------------------------------------------------------------------ dispersions
def displacement_sigmas(eng):
    """(sigma_bar^2, sigma_0,reg^2(r), 2 sigma_2^2(r)) on eng.r.

    sigma_0,reg^2(r) = sigma_bar^2 - sigma_0^2(r) = -(1/3) xi^{-2}_{0,reg} >= 0 is the
    regularized monopole dispersion of eq:src:sigma_0_reg (the engine returns
    the regularized xi^{-2}_{0,reg} <= 0 with the kernel j_0 - 1; the zero-lag sigma_bar^2
    restores the full sigma_0^2 = sigma_bar^2 - sigma_0,reg^2 when needed). It vanishes at
    r = 0 and approaches sigma_bar^2 at large r, so the monopole of the mapping factor,
    exp(-S_00 k^2 sigma_0,reg^2), damps at every separation. 2 sigma_2^2 = (2/3) xi^{-2}_2
    (eq:src:sigma_l_def, no phase factor and no zero-lag piece; the sign of the
    exponent quadrupole is carried by the i^2 of the basis, eq:src:Sigma_lin_vec). The
    engine must currently hold the linear power.
    """
    sigma_bar = eng.sigma_bar
    sig0reg = -(1.0 / 3.0) * eng.xi(-2, 0)
    twosig2 = (2.0 / 3.0) * eng.xi(-2, 2)
    return sigma_bar, sig0reg, twosig2
