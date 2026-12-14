"""Build the no-wiggle linear spectrum (correlation-function spline method).

Unlike the Eisenstein-Hu analytic no-wiggle, this preserves the broadband of the input
linear P(k) (CLASS/CAMB) itself and removes only the BAO oscillations. Template-free.

Method (correlation-function spline, reusing FFTLog):
  1. Transform P(k) to xi(r) = (1/2pi^2) int dk k^2 j_0(kr) P(k) via FFTLog.
  2. Replace the BAO feature of f(r) = r^2 xi(r) (r ~ 100-160 Mpc/h) by a cubic spline
     anchored on the points outside the window -> xi_nw(r).
     **Area-preserving correction**: the BAO feature is asymmetric (positive peak at
     r~105 + long negative trough at r~130-200), and window replacement tends to leave a
     net area int r^2 dxi dr. That would shift the P_nw(k->0) monopole (large-scale
     broadband), so a parabola vanishing at both window ends is added to enforce
     int_window (f - f_nw) dr = 0.
  3. Transform **both** xi and xi_nw back to k-space and take the ratio
        R(k) = P_nw^{rt}(k) / P_wig^{rt}(k).
     FFTLog round-trip systematics pass through the same kernel and largely cancel in the ratio.
  4. P_nw(k) = P_lin(k) * R(k). The broadband matches the input P_lin exactly and only the
     BAO oscillation is divided out.

BAO location: the sound horizon is comoving ~150 Mpc, which for a Planck-like h is
~100 Mpc/h; the correlation-function BAO peak sits there, with a negative trough tailing
out to ~200 Mpc/h. The default window [r_lo, r_hi] = [70, 200] brackets the whole feature.

Window dependence, measured rather than assumed: narrowing the window to [80, 170] moves
P_nw by up to 1.9 per cent, worst near k = 0.04 h/Mpc, and by 0.8 per cent or less above
k = 0.1. That is not negligible against a BAO amplitude of about 6 per cent, so the
no-wiggle spectrum is a definition, not a measurement: fix one window and keep it. The
area-preserving correction removes the *systematic* shift of the k -> 0 broadband, which
is what it was introduced for -- the ratio P/P_nw returns to 1 at both ends of the range
to five digits -- but it does not make the split unique.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .grids import KMAX, KMIN, N_DENSE, LinearPower, k_dense, trapezoid
from .fftlog import FFTLogEngine


class NoWigglePower(LinearPower):
    """No-wiggle linear power P_nw(k) built from an input linear power (is-a ``LinearPower``).

    Template-free: keeps the broadband of the input ``plin`` and divides out only the BAO
    oscillation (see the module docstring for the correlation-function spline method).
    The split is a definition, not a measurement: it depends on the separation window
    (r_lo, r_hi), which moves P_nw by up to about 2 per cent, so use one window throughout
    a comparison and record it.
    The result is a ``LinearPower``, so it can be fed straight into the models, e.g.
    ``RedshiftSpaceULPT(NoWigglePower(plin), f=...)``, with the bias passed per call.

    Parameters
    ----------
    plin : LinearPower
        Input linear power spectrum (e.g. from CLASS).
    kmin_fft, kmax_fft, n_fft : float, float, int
        FFTLog log-k grid (wide range, high resolution needed).
    r_lo, r_hi : float
        BAO-bump window removed in the correlation function [Mpc/h].
    k_apply : (float, float)
        k band [h/Mpc] where the BAO-removal ratio R(k) is applied; R=1 outside.
        Avoids round-trip breakdown at low/high k reached by FFTLog edge ringing.
        BAO oscillations are effectively zero for k<~2e-3 and k>~1, so fixing this is safe.
    kout : np.ndarray, optional
        Output k grid. If None, use the input ``plin.k`` as-is.
    """

    def __init__(
        self,
        plin: LinearPower,
        *,
        kmin_fft: float = KMIN,
        kmax_fft: float = KMAX,
        n_fft: int = N_DENSE,   # canonical dense k grid: [KMIN, KMAX], N=N_DENSE
        r_lo: float = 70.0,
        r_hi: float = 200.0,
        k_apply: tuple[float, float] = (2e-3, 1.0),
        kout: np.ndarray | None = None,
    ) -> None:
        kq, P_nw = _nowiggle_arrays(
            plin, kmin_fft=kmin_fft, kmax_fft=kmax_fft, n_fft=n_fft,
            r_lo=r_lo, r_hi=r_hi, k_apply=k_apply, kout=kout,
        )
        super().__init__(kq, P_nw)
        self.window = (float(r_lo), float(r_hi))

    def __reduce__(self):
        return (_rebuild, (self.k, self.P, self.window))

    def __repr__(self) -> str:
        # The window is part of the answer, not a setting: two NoWigglePower objects with
        # different windows are different definitions of the same thing (see the module
        # docstring), and inheriting LinearPower's repr hid which one an object was.
        return (f"NoWigglePower(window=[{self.window[0]:g}, {self.window[1]:g}] Mpc/h, "
                f"k=[{self.kmin:.2e}, {self.kmax:.2e}] h/Mpc, n={self.k.size})")


def _rebuild(k, P, window):
    """Unpickle: the stored table and window, without redoing the transform."""
    obj = LinearPower.__new__(NoWigglePower)
    LinearPower.__init__(obj, k, P)
    obj.window = window
    return obj


def _nowiggle_arrays(
    plin: LinearPower,
    *,
    kmin_fft: float,
    kmax_fft: float,
    n_fft: int,
    r_lo: float,
    r_hi: float,
    k_apply: tuple[float, float],
    kout: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (k, P_nw) arrays for the no-wiggle spectrum. See NoWigglePower for the method."""
    # --- 1. P(k) -> xi(r) ----------------------------------------------
    # FFTLog uses the FAST-PT engine. Forward (xi) and backward (transform_back) share one
    # engine so round-trip systematics cancel in the ratio R(k).
    k = k_dense(kmin_fft, kmax_fft, n_fft)
    # Never-extrapolate guard: the FFTLog grid (and any custom kout below) must lie inside the
    # range on which Plin was generated. Raises loudly instead of silently extrapolating.
    plin.assert_covers(k, name="k_fft (the internal no-wiggle FFTLog grid)")
    if kout is not None:
        plin.assert_covers(kout, name="kout")
    P = plin(k)
    eng = FFTLogEngine(k, nu=-1.5).set_power(P)
    r = eng.r
    xi = eng.xi(0, 0)

    # --- 2. Spline-replace the BAO window of r^2 xi --------------------
    f = r * r * xi
    win = (r >= r_lo) & (r <= r_hi)
    keep = ~win
    # win needs >= 4 points too: the area-preserving correction below divides by the
    # trapezoid integral of the parabola over the window, which is zero for a single point.
    if keep.sum() < 4 or win.sum() < 4:
        raise ValueError("Invalid BAO window (too few points inside / outside the window).")
    # Spline in log r using only the points outside the window and interpolate inside.
    # r^2 xi can change sign, so f stays linear (not log-transformed).
    spl = CubicSpline(np.log(r[keep]), f[keep])
    f_nw = f.copy()
    f_nw[win] = spl(np.log(r[win]))
    # Area preservation: add a parabola g = (r-r_lo)(r_hi-r), zero at both ends, to enforce
    # int_window (f - f_nw) dr = 0 (= preserve the P_nw monopole = large-scale broadband).
    rw = r[win]
    g = (rw - r_lo) * (r_hi - rw)
    resid_area = trapezoid(f[win] - f_nw[win], rw)
    f_nw[win] = f_nw[win] + (resid_area / trapezoid(g, rw)) * g
    xi_nw = f_nw / (r * r)

    # --- 3. Transform both xi and xi_nw back to k-space and take the ratio (cancel round-trip) ---
    # transform_back = 4pi int dr r^2 j_0(kr) xi(r), i.e. the ell = 0 inverse of pk2xi.
    # Output lives on eng.k = k.
    k_rt = k
    P_wig_rt = eng.transform_back(xi)
    P_nw_rt = eng.transform_back(xi_nw)
    ratio = P_nw_rt / P_wig_rt              # = P_nw/P_lin (round-trip systematics cancel)

    # --- 4. P_nw(k) = P_lin(k) * R(k) ----------------------------------
    # Use R(k) only inside the k_apply band; R=1 outside (BAO oscillations vanish at the edges).
    # Build the interpolator on that band only (avoid edge-ringing contamination).
    k_a, k_b = k_apply
    band = (k_rt >= k_a) & (k_rt <= k_b)
    if band.sum() < 4:
        raise ValueError("Too few FFTLog grid points in the k_apply band.")
    Rspl = CubicSpline(np.log(k_rt[band]), ratio[band])

    kq = plin.k if kout is None else np.asarray(kout, dtype=float)
    R = np.ones_like(kq)
    inside = (kq >= k_a) & (kq <= k_b)
    R[inside] = Rspl(np.log(kq[inside]))
    P_nw = plin(kq) * R
    return kq, P_nw
