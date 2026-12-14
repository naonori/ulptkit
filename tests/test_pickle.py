"""Models pickle as their inputs, so that a process pool can carry them.

The objects themselves hold a lock and large caches; what travels is the linear power,
the growth rate and the truncation order, and the receiving process rebuilds the model.
"""
import pickle

import numpy as np

from ulptkit import LinearPower, NoWigglePower, RealSpaceULPT, RedshiftSpaceULPT


def test_linear_power_round_trips(rsd_plin):
    lin = pickle.loads(pickle.dumps(rsd_plin))
    k = np.geomspace(1e-3, 10.0, 50)
    np.testing.assert_array_equal(lin(k), rsd_plin(k))


def test_nowiggle_round_trips(rsd_plin):
    nw = NoWigglePower(rsd_plin)
    nw2 = pickle.loads(pickle.dumps(nw))
    assert isinstance(nw2, NoWigglePower) and nw2.window == nw.window
    np.testing.assert_array_equal(nw2.P, nw.P)


def test_models_round_trip(rsd_plin):
    k = np.geomspace(0.02, 0.3, 8)
    zs = RedshiftSpaceULPT(rsd_plin, f=0.5, conv_order=2)
    zs2 = pickle.loads(pickle.dumps(zs))
    assert zs2.f == zs.f and zs2.conv_order == zs.conv_order
    a, b = zs.multipoles(k, (0, 2), b1u=0.8), zs2.multipoles(k, (0, 2), b1u=0.8)
    for ell in (0, 2):
        np.testing.assert_array_equal(a[ell], b[ell])
    rs = RealSpaceULPT(rsd_plin, conv_order=2)
    rs2 = pickle.loads(pickle.dumps(rs))
    np.testing.assert_array_equal(rs.P_auto(k, b1u=0.8), rs2.P_auto(k, b1u=0.8))
