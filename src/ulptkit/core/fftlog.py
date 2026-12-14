r"""The FFTLog engine: Hankel transforms on the shared log grid.

The engine implements the FAST-PT flavour of FFTLog (McEwen et al. 2016, JCAP 1609:015;
mcfit-style Mellin kernels), written from the published formulas. The naive FFTLog is
stabilized in three ways:
  1. smoothly taper both log-k ends of the input (p-window),
  2. zero-pad to twice the length to suppress non-periodicity artifacts,
  3. taper the high-frequency rfft coefficients (c-window).

The spherical-Bessel kernel is the gamma-function ratio of its Mellin transform,
    int_0^inf x^q j_ell(x) dx = sqrt(pi/2) 2^{q-1/2} Gamma((ell+1+q)/2) / Gamma((ell+2-q)/2)
    (eq:app:fftlog_mellin; ``_g_m(ell+1/2, q-1/2)`` below is that Gamma ratio).

Provided transforms (P is the currently set power):
    eng.xi(a, ell)        = int dk k^2/(2pi^2) k^a j_ell(k r) P(k)   on r = eng.r
    eng.transform_back(J) = 4pi int dr r^2 j_0(k r) J(r)             on k = eng.k

This is the family xi^gamma_ell(r) of eq:spt:xi_l_gamma with a = gamma:
xi^gamma_ell(r) = int dp p^2/(2pi^2) p^gamma j_ell(p r) P(p) = eng.xi(gamma, ell).

This module is pure numerics: it knows nothing about ULPT, bias, or the growth rate.
"""
from __future__ import annotations

import numpy as np
from numpy import pi
from scipy.integrate import simpson
from scipy.special import loggamma

# Normalization of the forward transform P(k) = 4 pi int dr r^2 j_ell(k r) xi(r),
# shared by every module that assembles a spectrum from configuration space.
FOURPI = 4.0 * pi


# ----------------------------------------------------------------------
def _g_m(mu: float, q: np.ndarray) -> np.ndarray:
    """Mellin kernel g(mu, q) = Gamma((mu+1+q)/2) / Gamma((mu+1-q)/2), stable via loggamma."""
    return np.exp(loggamma((mu + 1.0 + q) / 2.0) - loggamma((mu + 1.0 - q) / 2.0))


def _p_window(k: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Input taper: ramp log10 k smoothly 0 -> 1 over lo (left) and hi (right) dex."""
    logk = np.log10(k)
    lkmin, lkmax = logk.min(), logk.max()
    W = np.ones_like(k)
    li = logk <= lkmin + lo
    if li.any():
        left = logk[li]
        x = (lkmin - left) / (lkmin - left[-1])
        W[li] = x - np.sin(2.0 * pi * x) / (2.0 * pi)
    ri = logk >= lkmax - hi
    if ri.any():
        right = logk[ri]
        x = (right - right[-1]) / (right[0] - lkmax)
        W[ri] = x - np.sin(2.0 * pi * x) / (2.0 * pi)
    return W


def _c_window(m: np.ndarray, n_cut: int) -> np.ndarray:
    """rfft coefficient taper: roll the highest n_cut frequencies smoothly 1 -> 0."""
    m = np.asarray(m)
    W = np.ones(m.shape, dtype=float)
    if n_cut <= 0:
        return W
    m_max = int(m[-1])
    n_cut = min(int(n_cut), max(m_max - 1, 1))
    m_right = m_max - n_cut
    idx = m > m_right
    if idx.any():
        theta = (m_max - m[idx]) / float(m_max - m_right - 1)
        W[idx] = theta - np.sin(2.0 * pi * theta) / (2.0 * pi)
    return W


def _pad(a: np.ndarray, N: int, Nin: int) -> np.ndarray:
    """Zero-pad the last axis with the input-side split (left = Npad // 2).

    Leading axes pass through untouched, so one transform serves a single row and a
    batch alike."""
    Npad = N - Nin
    left = Npad // 2
    head = a.shape[:-1]
    return np.concatenate((np.zeros(head + (left,)), a,
                           np.zeros(head + (Npad - left,))), axis=-1)


def _unpad(a: np.ndarray, N: int, Nin: int) -> np.ndarray:
    """Unpad the last axis with the output-side split (left = Npad - Npad//2);
    asymmetric to _pad so the phases of the forward and reciprocal grids match."""
    Npad = N - Nin
    left = Npad - (Npad // 2)
    return a[..., left:N - (Npad // 2)]


# ----------------------------------------------------------------------
class FFTLogEngine:
    """FFTLog engine on a log-spaced k grid: xi^a_ell and the inverse Hankel transforms.

    One instance per k grid; ``set_power`` installs the spectrum all subsequent transforms
    act on (callers that temporarily transform a derived spectrum must restore the linear
    power afterwards). (a, ell) kernels are cached lazily.
    """

    def __init__(self, k: np.ndarray, *, nu: float = -1.5,
                 p_window=(0.2, 0.2), c_window_frac: float = 0.75) -> None:
        self.k = np.asarray(k, dtype=float)
        self.nu = float(nu)
        self.p_window = p_window
        self.c_window_frac = float(c_window_frac)

        self.Nin = self.k.size
        self.Delta = float(np.log(self.k[-1] / self.k[0]) / (self.Nin - 1))
        Nfft = int(2 ** np.ceil(np.log2(self.Nin * 2.0)))
        self.Nfft = Nfft
        self.Nfft2 = Nfft // 2
        self.r = np.exp(-self.Delta) / self.k[::-1]
        self.omega = 2.0 * pi / (self.Nfft * self.Delta)
        self.m = np.arange(0, self.Nfft2 + 1)
        self.eta_m = self.omega * self.m

        # (a, ell) kernels are built on first use and kept; there is no warm-up list to
        # declare, since building one costs the same whenever it happens.
        self._pow2Q = {}
        self._g = {}
        Qm = 1.5 + self.nu + 1j * self.eta_m
        self._Qm = Qm
        self._pow2Q_m = 2.0 ** Qm
        self._g_inv = {0: _g_m(0.5, Qm)}

        self._c_rfft = None
        self.sigma_bar = None

    # ------------------------------------------------------------------
    # Both halves of every transform act on the last axis and broadcast over whatever
    # leads it, so a single row and a batch of them take the same path. Keeping two
    # spellings of these, one for each rank, is how the batched and unbatched results
    # would eventually drift apart.
    def _biased_pad_rfft(self, x, f):
        """rfft of the biased, tapered, zero-padded input; f is (Nin,) or (..., Nin)."""
        fb = f * x ** (-self.nu)
        if self.p_window is not None:
            fb = fb * _p_window(x, self.p_window[0], self.p_window[1])
        c = np.fft.rfft(_pad(fb, self.Nfft, self.Nin), axis=-1)
        if self.c_window_frac is not None:
            c = c * _c_window(self.m, int(self.c_window_frac * self.Nfft2))
        return c

    def _hfft_unpad(self, x, spec):
        """The inverse half: unbias, unpad and rescale onto the reciprocal grid x."""
        spec = spec.copy()
        spec[..., 0] = spec[..., 0].real + 0j
        spec[..., -1] = spec[..., -1].real + 0j
        fp = np.fft.hfft(spec, axis=-1) / float(self.Nfft)
        fo = np.real(_unpad(fp, self.Nfft, self.Nin))
        return fo * (np.sqrt(pi / 2.0) * x ** (-self.nu - 3.0))

    # ------------------------------------------------------------------
    def set_power(self, P):
        """Install the power spectrum acted on by subsequent transforms.

        Also precomputes the zero-lag displacement variance sigma_bar^2 = int P/(6 pi^2)
        of the installed spectrum."""
        P = np.asarray(P, dtype=float)
        self._c_rfft = self._biased_pad_rfft(self.k, P)
        self.sigma_bar = float(simpson(P, x=self.k) / (6.0 * pi ** 2))
        return self

    def xi(self, a: int, ell: int) -> np.ndarray:
        """xi^a_ell(r) = int dk k^2/(2pi^2) k^a j_ell(k r) P(k), on r = self.r.

        This is xi^gamma_ell of eq:spt:xi_l_gamma with a = gamma; at
        (a, ell) = (-2, 0) it is the regularized member eq:app:xi_reg. Kernels for new
        (a, ell) pairs are built and cached on first use.
        """
        g = self._g.get((a, ell))
        if g is None:
            Q = 1.5 + self.nu + a + 1j * self.eta_m
            g = _g_m(float(ell) + 0.5, Q)
            self._g[(a, ell)] = g
        if a not in self._pow2Q:
            self._pow2Q[a] = 2.0 ** (1.5 + self.nu + a + 1j * self.eta_m)
        spec = self._c_rfft * self._pow2Q[a] * g
        xi = self._hfft_unpad(self.r, spec)
        return (1.0 / (2.0 * pi ** 2)) * self.r ** (-float(a)) * xi

    def transform_back(self, J_r: np.ndarray) -> np.ndarray:
        """P(k) = 4pi int dr r^2 j_0(k r) J(r), on k = self.k.

        The l = 0 member of ``transform_back_multipole`` with the 4pi measure supplied;
        it is spelled out here because it is the one the callers name."""
        return 4.0 * pi * self.transform_back_multipole(J_r, [0])[0]

    # ------------------------------------------------------------------
    # Inverse Hankels along axis=-1 (arbitrary leading dimensions). No i^ell and no 4pi
    # are included; the caller supplies the phase and measure.
    # ------------------------------------------------------------------
    def _g_m_inv(self, ell: int) -> np.ndarray:
        g = self._g_inv.get(ell)
        if g is None:
            g = _g_m(float(ell) + 0.5, self._Qm)
            self._g_inv[ell] = g
        return g

    def transform_back_multipole(self, J_r: np.ndarray, ells):
        """F_ell(k) = int dr r^2 j_ell(k r) J(r) for several ell of one input (batched).

        J_r is (Nr,) or (..., Nr) on self.r; returns {ell: F on self.k}. i^ell and 4pi
        are NOT included."""
        c = self._biased_pad_rfft(self.r, J_r)
        out = {}
        for ell in ells:
            spec = self._pow2Q_m * c * self._g_m_inv(ell)
            out[ell] = self._hfft_unpad(self.k, spec)
        return out

    def transform_back_rows(self, J_stack: np.ndarray, ells):
        """Row i of J_stack inverse-transformed with order ells[i] (rfft in one batch).

        J_stack is (n, ..., Nr), ells a length-n sequence; returns [F_i on self.k].
        i^ell and 4pi are NOT included."""
        c = self._biased_pad_rfft(self.r, J_stack)
        out = []
        for i, ell in enumerate(ells):
            spec = self._pow2Q_m * c[i] * self._g_m_inv(ell)
            out.append(self._hfft_unpad(self.k, spec))
        return out
