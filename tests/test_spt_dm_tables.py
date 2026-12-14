"""The DM-term angular tables (Sec IX of the paper / App E, eq:src:Thetabar_func / eq:src:Theta_func).

``dm_term._dm_poly`` transcribes the paper's Wigner-3j closed forms. This file keeps the
Gauss-quadrature projection of the defining integrals as the independent reference,
and pins a few entries literally.
"""
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss, legval

from ulptkit.ulpt.dm_term import _dm_poly, dm_tables

_N_MU, _N_NU, _N_PHI = 64, 64, 96
_MU, _WMU = leggauss(_N_MU)
_NU, _WNU = leggauss(_N_NU)
_PHI = np.linspace(0.0, 2.0 * np.pi, _N_PHI, endpoint=False)
_MU3 = _MU[:, None, None]
_NU3 = _NU[None, :, None]
_ETA = (_MU3 * _NU3 + (np.sqrt(1.0 - _MU ** 2)[:, None, None]
                       * np.sqrt(1.0 - _NU ** 2)[None, :, None]) * np.cos(_PHI)[None, None, :])


def _leg(l, x):
    return legval(x, [0.0] * l + [1.0])


def _L2(x):
    return 0.5 * (3.0 * x * x - 1.0)


def _quadrupole_bracket_components(cross):
    mu2 = _MU3 * _MU3
    trace_free = 3.0 * _NU3 * _MU3 * _ETA - mu2
    l2nu = np.broadcast_to(_L2(_NU3), _ETA.shape)
    if cross:
        return [(0, l2nu), (1, 0.5 * trace_free)]
    return [(0, l2nu), (1, trace_free), (2, mu2 * _L2(_ETA))]


def _S00_components(cross):
    mu2 = np.broadcast_to(_MU3 * _MU3, _ETA.shape)
    one = np.ones(_ETA.shape)
    if cross:
        return [(0, one), (1, mu2)]
    return [(0, one), (1, 2.0 * mu2), (2, mu2)]


def _project(grid, ells, l1s, l2s):
    lmu = np.stack([_leg(ell, _MU) for ell in ells])
    lnu = np.stack([_leg(l1, _NU) for l1 in l1s])
    Wmu = lmu * _WMU[None, :]
    Wnu = lnu * _WNU[None, :]
    out = {}
    for l2 in l2s:
        mean_phi = (_leg(l2, _ETA) * grid).mean(axis=2)
        val = 0.5 * (Wmu @ mean_phi @ Wnu.T)
        for i, ell in enumerate(ells):
            for j, l1 in enumerate(l1s):
                c = (2 * l1 + 1) * (2 * ell + 1) / 2.0 * float(val[i, j])
                if abs(c) > 1e-12:
                    out[(ell, l1, l2)] = c
    return out


def _folded_phase(l1, l2):
    val = (-1j) ** l1 * 1j ** l2
    return float(val.real) if abs(val.imag) < 1e-12 else 0.0


def _dm_poly_quadrature(cross):
    ells, l2s, l1s = (0, 2, 4, 6, 8), (0, 2, 4), tuple(range(0, 9))

    def scan(components):
        out = {}
        for p, grid in components:
            g = grid if isinstance(grid, np.ndarray) else grid * np.ones(_ETA.shape)
            for (ell, l1, l2), c in _project(g, ells, l1s, l2s).items():
                ph = _folded_phase(l1, l2)
                if ph == 0.0:
                    continue
                out.setdefault((ell, l1, l2), {})[p] = ph * c
        return out

    return scan(_S00_components(cross)), scan(_quadrupole_bracket_components(cross))


@pytest.mark.parametrize("cross", [False, True])
def test_3j_closed_forms_match_quadrature_projection(cross):
    """Every polynomial coefficient of Theta-bar and Theta from the 3j closed forms equals
    the Gauss-quadrature projection of the defining integrals; no entry is missing on
    either side."""
    for closed, quad in zip(_dm_poly(cross), _dm_poly_quadrature(cross)):
        keys = set(closed) | set(quad)
        for key in keys:
            cp, qp = closed.get(key, {}), quad.get(key, {})
            for p in set(cp) | set(qp):
                assert float(cp.get(p, 0)) == pytest.approx(qp.get(p, 0.0), abs=1e-10)


def test_table_entries():
    """Literal entries of the tables, in the folded-phase convention."""
    f = 0.37
    Ibar, I = dm_tables(f)
    assert Ibar[(0, 0, 0)] == pytest.approx(1 + 2 * f / 3 + f * f / 3)
    assert I[(0, 2, 0)] == pytest.approx(-(1 + 2 * f / 3 + 2 * f * f / 15))
    Ibar_c, I_c = dm_tables(f, cross=True)
    assert Ibar_c[(0, 0, 0)] == pytest.approx(1 + f / 3)
    # Folded phase: code = i^{l2} x paper value, so l2 = 2 flips the sign and l2 = 0, 4 keep it.
    assert Ibar_c[(2, 2, 2)] == pytest.approx(-(-1 - 11 * f / 21))
    assert I_c[(2, 4, 2)] == pytest.approx(-(18 / 35 + 54 * f / 245))
    assert I_c[(4, 6, 4)] == pytest.approx(-5 / 11 - 25 * f / 121)
    assert (8, 6, 4) not in I_c and (8, 6, 4) in I
