"""Production independence: table linearity, and the SPT firewall.

(1) A fractional error in a production component table moves the spectrum linearly
(no absorption by construction), and (2) a production evaluation never executes the
SPT reference module.
"""
import numpy as np
import pytest

from ulptkit.ulpt import components as _components
from ulptkit.ulpt.assembly import RSDMultipoles

_K = np.geomspace(0.05, 0.30, 6)
_BIAS = (0.9, 0.4, -0.3)
_ELLS = (0, 2, 4)


@pytest.fixture
def scaled_A22(monkeypatch):
    """Scale the 22-type master-route component table of production by 1 + eps."""
    original = _components.A22_table

    def apply(eps):
        if eps == 0.0:
            return
        def patched(*args, **kw):
            return {key: tuple((1.0 + eps) * c for c in coefs)
                    for key, coefs in original(*args, **kw).items()}
        monkeypatch.setattr(_components, "A22_table", patched)

    return apply


def _run(plin, eps, scale):
    scale(eps)
    m = RSDMultipoles((plin.k, plin.P), 0.5, conv_order=3)
    P = m.multipoles(_K, _ELLS, b1u=_BIAS[0], b2u=_BIAS[1], b3u=_BIAS[2])
    return P, None


def test_production_has_no_blind_block(rsd_plin, scaled_A22):
    """A fractional error eps in the 22-type master-route table moves the
    monopole, linearly; the direct organization absorbs nothing by
    construction."""
    P0, _ = _run(rsd_plin, 0.0, scaled_A22)
    gains = []
    for eps in (0.01, 0.05):
        P1, _ = _run(rsd_plin, eps, scaled_A22)
        gains.append(np.max(np.abs(P1[0] - P0[0])) / np.max(np.abs(P0[0])) / eps)
    assert gains[0] == pytest.approx(gains[1], rel=0.05), f"not linear: {gains}"
    assert gains[0] > 1e-3, f"monopole did not respond: {gains[0]:.3e}"

def test_production_never_calls_the_spt_module(rsd_plin, monkeypatch):
    """A production evaluation (auto, cross, tree recovery, real f=0) must not
    execute ANY function of ulpt.spt, nor the DM term of ulpt.dm_term: the SPT
    reference is a validation-only module, the DM term belongs to the SPT output
    only, and the ULPT power is computed without either by construction."""
    from ulptkit.ulpt import spt as _spt
    from ulptkit.ulpt import dm_term as _dm

    def boom(name):
        def _raise(*a, **k):
            raise AssertionError(f"production called ulpt.spt.{name}")
        return _raise

    for name in ("spt_tree_multipoles", "spt_p22_multipoles",
                 "spt_p13_multipoles", "dm_multipoles", "source_multipoles"):
        monkeypatch.setattr(_spt, name, boom(name))
        # assembly re-exports them by value; patch those references too.
        import ulptkit.ulpt.assembly as _asm
        monkeypatch.setattr(_asm, name, boom(name))
    monkeypatch.setattr(_dm, "dm_multipoles", boom("dm_multipoles"))
    m = RSDMultipoles((rsd_plin.k, rsd_plin.P), 0.5, conv_order=2)
    m.multipoles(_K, _ELLS, b1u=0.4, b2u=0.2, b3u=-0.1)
    m.multipoles(_K, (0, 2), b1u=0.4, cross=True)
    m.multipoles(_K, _ELLS, tree_level=True)
    m2 = RSDMultipoles((rsd_plin.k, rsd_plin.P), 0.0, conv_order=2)
    m2.multipoles(_K, (0,), b1u=0.4)

