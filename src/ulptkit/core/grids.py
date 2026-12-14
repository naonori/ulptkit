r"""The shared k range, the grids on it, and the linear power spectrum input convention.

The whole package runs on ONE shared k range,

    Plin  ==  k_dense  ==  [KMIN, KMAX] = [1e-4, 1e2]  (h/Mpc),

so every downstream evaluation is an interpolation and nothing is ever extrapolated.
The input linear power spectrum must cover this range; each constructor guards its grid
with ``LinearPower.assert_covers``.

Nothing here knows about the physics: these are the grids the transforms run on and the
guard that keeps a caller from extrapolating off them.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

# ``np.trapezoid`` is the NumPy 2.0 spelling of what NumPy 1.x calls ``np.trapz``.
# Cosmology environments are often pinned below NumPy 2 by a Boltzmann code or an
# emulator, and this package declares support for NumPy 1.24, so the name is resolved
# once here instead of requiring NumPy 2 through the back door. Use this, not np.trapezoid.
trapezoid = getattr(np, "trapezoid", None) or np.trapz

# ==== Single source of truth for the shared k range. Never hard-code the range elsewhere.
KMIN: float = 1e-4
KMAX: float = 1e2
N_DENSE: int = 2048

# BAO-concentrated grid split: low k (sparse) / BAO band (dense) / high k (sparse).
_K_LO = 0.02
_K_BAO_HI = 0.5


def k_dense(kmin: float = KMIN, kmax: float = KMAX, n: int = N_DENSE) -> np.ndarray:
    """Dense log grid (2048 pt) for FFTLog / heavy integrals, on the shared range.

    The arguments serve the grid constructors; a model's internal grids are fixed, so
    call this without arguments to get the grid the package uses."""
    return np.geomspace(kmin, kmax, n)


def _bao_grid(n_lo, n_bao, n_hi, kmin, kmax):
    """BAO-concentrated grid whose points are nodes of ``k_dense(kmin, kmax)``.

    The three log-uniform blocks are laid out first and each point is then moved to the
    nearest dense node (in log k). The convolution term is evaluated at these points by
    one backward FFTLog per point, which returns the transform on the dense grid; with
    the evaluation points on that grid the value is read off exactly, and no
    interpolation between dense nodes is needed (Sec. VI C of the paper). The block spacings
    are far coarser than the dense spacing, so no two points collapse onto one node.
    """
    target = np.concatenate([
        np.geomspace(kmin, _K_LO, n_lo, endpoint=False),
        np.geomspace(_K_LO, _K_BAO_HI, n_bao, endpoint=False),
        np.geomspace(_K_BAO_HI, kmax, n_hi),
    ])
    kd = k_dense(kmin, kmax)
    idx = np.rint(np.interp(np.log(target), np.log(kd), np.arange(kd.size))).astype(int)
    if np.unique(idx).size != idx.size:
        raise ValueError("BAO grid blocks are too fine for the dense grid: two points "
                         "snapped onto one node.")
    return kd[idx]


def k_fast(kmin: float = KMIN, kmax: float = KMAX) -> np.ndarray:
    """Fast baseline: 75-pt BAO-concentrated grid (low 12 / BAO 51 / high 12), a subset
    of ``k_dense()``. As for ``k_dense``, call it without arguments for the grid the
    package uses."""
    return _bao_grid(12, 51, 12, kmin, kmax)


class LinearPower:
    """Log-log cubic interpolator for P_lin(k). Never extrapolates.

    k must be strictly increasing and positive and P positive (both finite); in normal
    operation the table spans at least [KMIN, KMAX]. Every evaluation is checked against the table range
    (``assert_covers``): a request outside it raises instead of returning an
    extrapolated value, and so does a non-positive k.
    """

    def __init__(self, k: np.ndarray, P: np.ndarray) -> None:
        k = np.asarray(k, dtype=float)
        P = np.asarray(P, dtype=float)
        if k.ndim != 1 or k.size < 4:
            raise ValueError("k must be a 1D array of length >= 4.")
        if k.shape != P.shape:
            raise ValueError("k and P must have the same shape.")
        if not np.all(k[1:] > k[:-1]):
            raise ValueError("k must be strictly increasing.")
        if not (np.all(k > 0) and np.all(P > 0)):
            if not (np.all(np.isfinite(k)) and np.all(np.isfinite(P))):
                nbad = int(np.sum(~np.isfinite(k)) + np.sum(~np.isfinite(P)))
                raise ValueError(
                    f"k, P must be finite; found {nbad} non-finite entries. "
                    "A NaN in the tabulated spectrum is the usual cause, not a "
                    "sign error.")
            raise ValueError("k, P must be positive (log interpolation).")

        self.k = k
        self.P = P
        self.logk = np.log(k)
        self.logP = np.log(P)
        self._spl = CubicSpline(self.logk, self.logP, extrapolate=False)
        self.kmin = float(k[0])
        self.kmax = float(k[-1])

    def __reduce__(self):
        # Pickled as its table, so that a model built on it travels to another process
        # as its inputs and is rebuilt there.
        return (LinearPower, (self.k, self.P))

    def __repr__(self) -> str:
        return (f"LinearPower(k=[{self.kmin:.2e}, {self.kmax:.2e}] h/Mpc, "
                f"n={self.k.size})")

    def covers(self, k, *, rtol: float = 1e-12) -> bool:
        """Whether every requested k lies inside [kmin, kmax]."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        return bool(k.min() >= self.kmin * (1.0 - rtol)
                    and k.max() <= self.kmax * (1.0 + rtol))

    def assert_covers(self, k, *, name: str = "k") -> None:
        """Raise if any requested k would extrapolate."""
        if not self.covers(k):
            k = np.atleast_1d(np.asarray(k, dtype=float))
            parts = []
            if k.min() < self.kmin:
                parts.append(f"{name} min {k.min():.9e} is below the Plin lower end "
                             f"{self.kmin:.9e}")
            if k.max() > self.kmax:
                parts.append(f"{name} max {k.max():.9e} is above the Plin upper end "
                             f"{self.kmax:.9e}")
            raise ValueError(
                "Extrapolation detected: " + "; ".join(parts) + ". Widen the k range of "
                f"the input linear power spectrum so that it covers the requested {name}.")

    def __call__(self, kq) -> np.ndarray:
        """P_lin at k (h/Mpc), in (Mpc/h)^3: a scalar for a scalar k, otherwise an array
        of the same shape. Raises for k <= 0 or k outside the table."""
        scalar = np.isscalar(kq)
        x = np.atleast_1d(np.asarray(kq, dtype=float))
        if x.size == 0:
            return x
        if not np.all(x > 0.0):
            raise ValueError("P_lin(k) is defined for k > 0 only.")
        self.assert_covers(x)
        # Within the covers() tolerance a point may sit a rounding error outside the
        # table; pin it to the end node rather than let the spline return NaN.
        lk = np.clip(np.log(x), self.logk[0], self.logk[-1])
        out = np.exp(self._spl(lk))
        return out[0] if scalar else out


def interp_kout(k_src, vals, k_out, *, name: str = "k"):
    """Log-k cubic interpolation of a computed quantity onto the requested output grid.

    Never extrapolates: k_out outside k_src raises (a silent endpoint clamp would return
    plausible-looking wrong values). Points within 1e-9 relative of the ends are on-grid.
    """
    k_src = np.asarray(k_src, dtype=float)
    vals = np.asarray(vals, dtype=float)
    k_out = np.asarray(k_out, dtype=float)
    rtol = 1e-9
    if k_out.size and (k_out.min() < k_src[0] * (1.0 - rtol)
                       or k_out.max() > k_src[-1] * (1.0 + rtol)):
        raise ValueError(
            f"Extrapolation detected: requested {name}=[{k_out.min():.6e},"
            f"{k_out.max():.6e}] lies outside the computed range "
            f"[{k_src[0]:.6e},{k_src[-1]:.6e}].")
    lnk = np.log(np.clip(k_out, k_src[0], k_src[-1]))
    return CubicSpline(np.log(k_src), vals)(lnk)
