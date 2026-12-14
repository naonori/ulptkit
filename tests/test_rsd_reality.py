"""Reality and parity of the redshift-space assembly ingredients.

Every surviving term of the assembly must be manifestly real: the source rows carry
fixed eta parities, the tensor contractions of the pole module produce real (rhat,
nhat) components, and the phase bookkeeping reduces to signs (tested in
test_rsd_tables). Here the radial side of those statements is pinned."""
import numpy as np


def test_multipoles_finite_and_real(rsd_model):
    """Assembled multipoles are finite floats over the full output range."""
    k = np.geomspace(5e-3, 1.0, 24)
    P = rsd_model.multipoles(k, (0, 2, 4))
    for ell in (0, 2, 4):
        assert P[ell].dtype == np.float64
        assert np.all(np.isfinite(P[ell]))
