"""High-level redshift-space API: consistency with the assembly layer, provenance."""
import numpy as np
import pytest

from ulptkit import RedshiftSpaceULPT


@pytest.fixture(scope="module")
def api(rsd_ref, rsd_plin):
    return RedshiftSpaceULPT(rsd_plin, float(rsd_ref["f"]),
                             conv_order=int(rsd_ref["conv_order"]))


K = np.geomspace(0.02, 0.4, 8)



def test_fast_path_matches_direct(api):
    b = dict(b1u=0.7, b2u=-0.4, b3u=0.6)
    direct = api.multipoles(K, (0, 2, 4), **b)
    fast = api.multipoles_fast(K, (0, 2, 4), **b)
    for ell in (0, 2, 4):
        sc = np.max(np.abs(direct[ell]))
        assert np.max(np.abs(fast[ell] - direct[ell])) < 1e-10 * sc


def test_spectra_provenance(api):
    out = api.spectra(K, b1u=1.0, N=500.0)
    assert out["provenance"]["code"] == "ulptkit"
    assert "version" in out["provenance"]
    assert out["bias"]["N"] == 500.0
    assert set(out["P_ell"]) == {0, 2, 4}
    base = api.multipoles(K, (0, 2, 4), b1u=1.0)
    assert np.allclose(out["P_ell"][0] - base[0], 500.0)


def test_negative_f_rejected(rsd_plin):
    with pytest.raises(ValueError):
        RedshiftSpaceULPT(rsd_plin, -0.5)


def test_negative_conv_order_is_rejected(rsd_plin):
    """A negative truncation must raise, not silently return the CF term alone.

    An accepted conv_order = -1 drops every convolution term and returns the convolution-free
    piece alone, which sits 34 per cent below the model at k = 0.1. So does -5, so the size
    of the error does not even scale with the typo. conv_order = 0 is legal, since that is
    the documented diagnostic.
    """
    import pytest

    from ulptkit import RealSpaceULPT, RedshiftSpaceULPT

    RedshiftSpaceULPT(rsd_plin, f=0.5, conv_order=0)
    RealSpaceULPT(rsd_plin, conv_order=0)
    for bad in (-1, -5):
        with pytest.raises(ValueError):
            RedshiftSpaceULPT(rsd_plin, f=0.5, conv_order=bad)
        with pytest.raises(ValueError):
            RealSpaceULPT(rsd_plin, conv_order=bad)


def test_cross_fast_path_matches_direct(api):
    """The cross bias basis and the damped shot noise, through the public wrappers.

    ``cross_multipoles_fast`` contracts a cached basis and adds ``cross_shot_multipoles``;
    ``cross_multipoles`` assembles and adds the same shot. Neither the basis route nor the
    shot addition had a test at the public layer, which is where a user meets them.
    """
    b = dict(b1u=0.7, b2u=-0.4, b3u=0.6, N=1800.0)
    direct = api.cross_multipoles(K, (0, 2), **b)
    fast = api.cross_multipoles_fast(K, (0, 2), **b)
    for ell in (0, 2):
        sc = np.max(np.abs(direct[ell]))
        assert np.max(np.abs(fast[ell] - direct[ell])) < 1e-10 * sc

    # The shot amplitude is genuinely in there, and it is not white.
    nosh = api.cross_multipoles(K, (0, 2), b1u=0.7, b2u=-0.4, b3u=0.6)
    shot = api.cross_shot_multipoles(K, (0, 2), N=b["N"])
    for ell in (0, 2):
        assert np.allclose(direct[ell] - nosh[ell], shot[ell], rtol=1e-12)
    assert np.max(np.abs(shot[0] / b["N"] - 1.0)) > 1e-3      # damped, not a constant
    assert np.max(np.abs(shot[2])) > 1e-3 * b["N"]            # and it populates l = 2

    # N = 0 must take the shot-free branch and return the deterministic part unchanged.
    assert np.array_equal(api.cross_multipoles(K, (0, 2), b1u=0.7, b2u=-0.4, b3u=0.6,
                                               N=0.0)[0], nosh[0])


def test_cross_basis_cache_is_keyed_on_the_grid(api):
    """Two different output grids must not return each other's basis."""
    ka, kb = np.geomspace(0.02, 0.3, 6), np.geomspace(0.03, 0.25, 6)
    Ba = api.cross_bias_basis(ka, (0, 2))
    Bb = api.cross_bias_basis(kb, (0, 2))
    assert Ba[0].shape == Bb[0].shape == (8, 6)
    assert not np.allclose(Ba[0][2], Bb[0][2])
    assert np.array_equal(api.cross_bias_basis(ka, (0, 2))[0], Ba[0])
