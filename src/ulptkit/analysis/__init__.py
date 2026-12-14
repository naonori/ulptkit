"""Analysis helpers: AP dilation, fixed-template forward models, nuisance handling.

NumPy and SciPy only -- no Boltzmann solver and no sampler. The closed-form treatment of
the linear nuisances lives in ``linear_nuisance``; its two entry points are exported here
so that everything an analysis needs is reachable from one namespace, and the primitives
they are built from (``bias_linear_design``, ``profile_linear_chi2``,
``gaussian_marginal_chi2``) stay in that module, for a caller supplying its own design
matrix.
"""
from .linear_nuisance import marginal_bias_chi2, profile_bias_chi2
from .ap import APDilation, alpha_from_distances, apply_ap
from .template import TemplateModel, stack_multipoles

__all__ = [
    "APDilation", "apply_ap", "alpha_from_distances",
    "profile_bias_chi2", "marginal_bias_chi2",
    "TemplateModel", "stack_multipoles",
]
