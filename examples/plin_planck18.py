"""Loader for the Planck 2018 linear power spectra shipped with the examples.

The tables in ``data/`` are CLASS v3.3.4 output for Planck 2018 base-LCDM
(TT,TE,EE+lowE+lensing), tabulated on the full internal range [1e-4, 1e2] h/Mpc so that
ulptkit never has to extrapolate. Each file's header carries the growth rate ``f`` that
CLASS reports at that redshift through ``scale_independent_growth_factor_f``, which is
the number to use: the common ``Omega_m(z)**0.55`` approximation differs from it by
2.7e-3 at z = 0 for this cosmology and by much less at z = 0.5 (``growth_recipe.py``
prints the comparison), and the difference biases precision RSD fits.

``data/gen_plin_class.py`` regenerates the tables and is the place to change cosmology or
add redshifts.
"""
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
REDSHIFTS = (0.0, 0.5, 1.0)


def load(z=0.5):
    """Return ``(k, P_lin, f)`` for one of the tabulated redshifts.

    ``k`` is in h/Mpc and ``P_lin`` in (Mpc/h)^3, on 2000 log-spaced points covering
    [1e-4, 1e2] h/Mpc. ``f`` is read from the file header, not recomputed.
    """
    path = DATA / f"plin_planck18_z{z:g}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"no tabulated spectrum at z = {z:g}; shipped redshifts are "
            f"{', '.join(f'{zz:g}' for zz in REDSHIFTS)}. Add one with "
            f"{DATA / 'gen_plin_class.py'}."
        )
    k, P = np.loadtxt(path, unpack=True)

    # The growth rate travels with the spectrum so that the two cannot drift apart.
    header = path.read_text().split("\n", 4)[:4]
    match = re.search(r"f\s*=\s*([0-9.eE+-]+)", "\n".join(header))
    if match is None:
        raise ValueError(f"{path} has no growth rate in its header")
    return k, P, float(match.group(1))
