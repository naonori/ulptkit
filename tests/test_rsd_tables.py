"""DM-term angular tables of the SPT reference: the tables that feed the SPT-matched
source, and production-level checks.
"""
import numpy as np
import pytest

from ulptkit.ulpt import spt as RT

F_TEST = 0.73


def test_dm_tables_folded_parity():
    """DM tables carry the folded (-i)^{l1} i^{l2} sign: l1 + l2 is always even."""
    Ibar, I = RT.dm_tables(F_TEST)
    for tab in (Ibar, I):
        for (_ell, l1, l2) in tab:
            assert (l1 + l2) % 2 == 0


def test_dm_kaiser_uses_the_production_implementation():
    """The DM term's linear Kaiser coefficients come from components.kaiser_components
    (production, two-leg); pin the auto and cross values it consumes."""
    from ulptkit.ulpt.components import kaiser_components
    b1, f = 1.3, 0.7
    K = kaiser_components(b1, f, f)
    assert abs(K[(0, 0)] - (b1*b1 + 2*f*b1/3 + f*f/5)) < 1e-14
    assert abs(K[(2, 0)] - (4*f*b1/3 + 4*f*f/7)) < 1e-14
    assert abs(K[(4, 0)] - 8*f*f/35) < 1e-14
    Kx = kaiser_components(b1, 0.0, f)
    assert abs(Kx[(0, 0)] - (b1*b1 + f*b1/3)) < 1e-14
    assert abs(Kx[(2, 0)] - 2*f*b1/3) < 1e-14
    assert Kx[(4, 0)] == 0.0
