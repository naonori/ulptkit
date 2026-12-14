"""Shared inputs: the linear power the tests run on, and prepared model instances.

The spectrum is the CLASS Planck 2018 table shipped in ``examples/data``, the same input
the published analyses use. Only inputs live here: every assertion in this suite is
against a closed form, a direct quadrature, an identity, or another route through the
package itself. ``f``, ``conv_order`` and the bias point below are test settings, not
properties of the cosmology.
"""
from pathlib import Path

import numpy as np
import pytest


def pytest_configure(config):
    # Registered here as well as in pyproject.toml, so that the suite behaves the same
    # when the tests directory is run from outside the checkout.
    config.addinivalue_line("markers", "slow: multi-dimensional quadrature; run with -m slow")

PLIN_TABLE = (Path(__file__).resolve().parents[1] / "examples" / "data"
              / "plin_planck18_z0.5.txt")

SETTINGS = {"f": 0.5, "conv_order": 2,
            "bias_b1u": 1.0, "bias_b2u": 0.5, "bias_b3u": 0.3}


@pytest.fixture(scope="session")
def ref():
    """Linear power and the settings the tolerances in this suite were set against."""
    k, P = np.loadtxt(PLIN_TABLE, unpack=True)
    return dict(SETTINGS, k_plin=k, P_plin=P, k_plin_rsd=k, P_plin_rsd=P)


@pytest.fixture(scope="session")
def plin(ref):
    from ulptkit import LinearPower
    return LinearPower(ref["k_plin"], ref["P_plin"])


@pytest.fixture(scope="session")
def model(plin):
    from ulptkit import RealSpaceULPT
    return RealSpaceULPT(plin, conv_order=SETTINGS["conv_order"])


@pytest.fixture(scope="session")
def rsd_ref(ref):
    return ref


@pytest.fixture(scope="session")
def rsd_plin(plin):
    return plin


@pytest.fixture(scope="session")
def rsd_model(rsd_plin):
    from ulptkit.ulpt.assembly import RSDMultipoles
    return RSDMultipoles(rsd_plin, SETTINGS["f"], conv_order=SETTINGS["conv_order"])


@pytest.fixture(scope="session")
def rsd_model_f0(rsd_plin):
    """An f = 0 instance (shares the block caches with rsd_model)."""
    from ulptkit.ulpt.assembly import RSDMultipoles
    return RSDMultipoles(rsd_plin, 0.0)
