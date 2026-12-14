"""ulptkit: fast one-loop power spectrum multipoles in ULPT."""

__version__ = "2.0.0"

from .core.grids import LinearPower, k_dense, k_fast
from .real import RealSpaceULPT, auto_monomials, cross_monomials
from .ulpt.bias import (BiasBasis, combine_rsd, combine_rsd_cross, rsd_bias_basis,
                        rsd_cross_bias_basis, rsd_monomials)
from .core.nowiggle import NoWigglePower
from .api import RedshiftSpaceULPT
from .core.correlation import pk2xi, xi_multipoles

# The engine internals (FFTLogEngine, interp_kout, KMIN, KMAX) and the monomial
# name tuples stay in their modules. Anyone who needs one can reach it at
# ``ulptkit.core.grids`` / ``ulptkit.core.fftlog`` or ``ulptkit.ulpt.bias``; nothing here depends on them.
__all__ = [
    "__version__", "LinearPower", "k_dense", "k_fast",
    "RealSpaceULPT", "RedshiftSpaceULPT",
    "auto_monomials", "cross_monomials", "rsd_monomials",
    "BiasBasis", "rsd_bias_basis", "combine_rsd",
    "rsd_cross_bias_basis", "combine_rsd_cross",
    "NoWigglePower", "pk2xi", "xi_multipoles",
]
