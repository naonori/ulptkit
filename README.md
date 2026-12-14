# ulptkit

Unified Lagrangian Perturbation Theory (ULPT) toolkit for cosmological power spectra.

`ulptkit` is a dependency-minimal Python implementation of one-loop power spectrum
calculations in ULPT. It computes the **real-space**, **redshift-space auto**, and
**real--redshift cross** multipoles for matter and for biased tracers, together with the
one-loop SPT that the model reduces to.

The only inputs are your own linear power spectrum `P_lin(k)` (CLASS, CAMB, an emulator,
anything) and a growth rate `f`. `ulptkit` carries no cosmology of its own and needs only
NumPy and SciPy.

**The model in one paragraph.** ULPT writes the redshift-space tracer density as a source
field, the volume Jacobian of the displacement plus the Lagrangian bias field, carried to
its final position by the displacement. The power spectrum factorizes into the correlation
function of that source, computed through one loop, and a displacement-mapping factor, the
exponential of the linear displacement variance, which is kept unexpanded (Sec. II of
the paper cited [below](#citation); the section numbers in this README refer to it).
Expanded consistently through one loop, the expression reproduces one-loop SPT exactly;
the resummed prediction differs from it by the higher orders of that exponential.
The line-of-sight damping of the multipoles comes from the same factor, so there is no
Fingers-of-God parameter. The dark-matter sector carries no free parameter. The tracer
sector has four parameters: the Lagrangian linear bias `b1u`, the coefficients `b2u` and
`b3u` of the second- and third-order Galileon operators, and a constant stochastic
amplitude `N`. The bias expansion is renormalization-free: the Galileon operators have
zero mean and no zero mode individually, so no bias renormalization step is needed and
the parameters are the ones that enter the fit (Sec. III of the paper). The displacement
kernels are the Einstein--de Sitter ones, so `P_lin` and `f` must refer to the same matter
component, cosmology and redshift, and a single scale-independent growth rate is assumed.

> **Version 2.0 supersedes version 1.** Version 2 corrects an error in the source
> correlator of version 1: the dependence of its nonlinear part on the external wavevector,
> which enters through the mixed source--displacement cumulants, was omitted. The corrected
> correlator changes the prediction, so v2 is not a bug-fix release that reproduces the v1
> numbers more accurately but a different prediction; the companion papers state what
> changed and why, and which published numbers it affects.

---

## Features

- **Real space** through `RealSpaceULPT`: auto `P_auto`, tracer--matter cross `P_cross`,
  matter `P_matter`, and the monomial `bias_basis` behind them.
- **Redshift space** through `RedshiftSpaceULPT`: auto `multipoles`, matter
  `matter_multipoles`, and the same-tracer real--redshift cross `cross_multipoles`. Even
  multipoles to any order, not just `(0, 2, 4)`; odd ones are exactly zero and are
  returned as zero rather than refused (the SPT accessors and `pk2xi`, which have no
  odd multipoles to return, refuse them). Since the cross is between the *same* tracer in
  the two frames, at `f = 0` it reduces to the real-space **auto**, not to `P_cross` --
  which is the check to run if the word "cross" suggested tracer times matter.
- **The one-loop SPT limit, side by side**: `RedshiftSpaceULPT.spt_multipoles` and
  `RealSpaceULPT.P_auto_spt` / `P_cross_spt` / `P_matter_spt` return the one-loop SPT at
  the same bias. Expanded consistently through one loop, the ULPT expression reproduces
  it exactly, and the resummed prediction approaches it as the linear amplitude is
  lowered. It is assembled as the source power spectrum P_J (the correlator of the source
  field) plus the one-loop displacement-mapping term P_DM, so it costs nothing beyond the
  ULPT calculation
  (Sec. II F of the paper); the test suite holds that sum against a standard kernel-based
  evaluation to 5e-5 of max|P_ell| (measured 2e-5). Compare the two at `N = 0`: the SPT
  accessors carry no stochastic term except the `N` of `P_auto_spt`. The two spaces
  return the same number to machine precision where they overlap.
- **Bias basis for fitting loops, in both spaces**: `bias_basis` evaluates the loop
  integrals once and caches them, after which a bias sweep is a dot product through
  `multipoles_fast` in redshift space and `P_auto_fast` / `P_cross_fast` in real space.
  The bases are exact in the bias, not interpolated in it.
- **Shot noise kept outside the model**: the auto spectrum takes a white `N` on the
  monopole, in (Mpc/h)^3, while the real--redshift cross needs the line-of-sight-damped
  self-pair term from `cross_shot_multipoles`, which is *not* white. Whether `N` is the
  full Poisson term or the residual after the estimator's own subtraction is a convention
  of your measurement, not of the model.
- **Closed-form nuisance handling**: the chi^2 is exactly quadratic in `(b3u, N)`, so
  `profile_bias_chi2` minimizes over the pair analytically, for frequentist template fits,
  and `marginal_bias_chi2` integrates it out analytically, Occam term included, for
  Bayesian sampling. Both assume a Gaussian likelihood whose covariance does not depend
  on the pair. Fitting the real--redshift cross, pass
  `shot_design=cross_shot_multipoles(k, ells, N=1.0)`, since its shot noise is not white.
- **Correlation-function multipoles**: `pk2xi` / `xi_multipoles` transform any even
  multipole to `xi_ell(s)`. Both return the separation grid alongside the result --
  `s, xi = xi_multipoles(k, P, s)` -- so that the grid is available when you let them
  choose it. A white shot noise never reaches `s > 0`, so the auto `N` need not be
  removed first. The transform needs the multipole on a full-range grid, not on a fit
  window: evaluate it on `k_dense()` first.
- **Template-free no-wiggle**: `NoWigglePower` divides the BAO oscillation out of *your*
  `P_lin`, keeping its broadband, rather than fitting an analytic form. The split is a
  definition that depends on the separation window: fix one window and keep it across a
  comparison.
- **Fixed-template analyses** in `ulptkit.analysis`: `apply_ap` / `APDilation` for
  Alcock--Paczynski dilation, and `TemplateModel` for the precomputed basis-plus-AP
  forward model, where an evaluation is a resampling and a dot product rather than a new
  set of loop integrals.
- **Self-contained FFTLog engine**: no third-party transform library.
- **One instance per process**: an instance serializes its own calls internally, so a
  threaded caller gets correct numbers but no speed-up, and separate instances in threads
  gain nothing either. Parallelism is by process. A model pickles as its inputs
  `(P_lin, f, conv_order)` and is rebuilt on arrival, so a process pool can carry it.
- **Provenance**: `spectra()` stamps the package version into every output dict, so an
  analysis can refuse a spectrum of unknown origin.

---

## Requirements

- Python >= 3.10
- numpy >= 1.24
- scipy >= 1.11

## Installation

```bash
git clone https://github.com/naonori/ulptkit
cd ulptkit
pip install -e .
```

To check the install against the suite the package is developed with, which is also the
closest thing to a specification of what it computes:

```bash
pip install -e ".[test]"
pytest -q
```

`pytest -m slow` runs only the tests that rebuild the source from the Lagrangian equations of
motion and compare it against a brute-force loop integral. They take about a minute and
are skipped by default.

---

## Quick start

This block is a sketch. For something you can run as is, see `examples/quickstart.py`.

```python
import numpy as np
from ulptkit import LinearPower, RealSpaceULPT, RedshiftSpaceULPT

# Your own linear spectrum at the redshift you want to model, as two arrays on a log-k
# grid covering [1e-4, 1e2] h/Mpc (see below); k in h/Mpc, P in (Mpc/h)^3.
k_lin, P_lin, f = your_boltzmann_output()        # CLASS, CAMB, an emulator, a table; f at the same z
# (to try it with the shipped tables: from examples/, `k_lin, P_lin, f = plin_planck18.load(0.5)`)
lin = LinearPower(k_lin, P_lin)
k = np.geomspace(0.01, 0.3, 30)

# --- matter -------------------------------------------------------------------------
# f is the growth rate from your Boltzmann code at the sample redshift (see below).
rs = RealSpaceULPT(lin)
zs = RedshiftSpaceULPT(lin, f=f)

p_real = rs.P_matter(k)                          # real-space P(k)
auto = zs.matter_multipoles(k, (0, 2, 4))        # {0: P0, 2: P2, 4: P4}

# --- biased tracer ------------------------------------------------------------------
# Bias is Lagrangian everywhere: b1 = 1 + b1u. A BOSS-like "b1 = 2" galaxy is b1u = 1,
# not b1u = 2. b2u and b3u multiply the second- and third-order Galileon operators of the
# ULPT bias basis (Sec. III C of the paper); they are not the Eulerian b2 and bK2, which both
# descend from b2u (b2 = -(8/21) b2u, bK2 = (2/7) b2u).
b1u, b2u, b3u = 0.8, 0.3, -0.1

p_gg = rs.P_auto(k, b1u=b1u, b2u=b2u, b3u=b3u)   # real-space auto
p_gm = rs.P_cross(k, b1u=b1u, b2u=b2u, b3u=b3u)  # real-space tracer x matter
pss = zs.multipoles(k, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u)      # redshift auto
prs = zs.cross_multipoles(k, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u)  # real x redshift

# --- shot noise ---------------------------------------------------------------------
# Not baked into the model, so the deterministic theory and the fitted stochastic term
# stay separate. The auto is white; the cross is not. Adding the cross term by hand as
# below is equivalent to passing N= to cross_multipoles -- do one or the other, since
# doing both counts it twice.
N = 3000.0
pss[0] = pss[0] + N
shot = zs.cross_shot_multipoles(k, (0, 2, 4), N=N)
for ell in (0, 2, 4):
    prs[ell] = prs[ell] + shot[ell]

# --- bias sweeps --------------------------------------------------------------------
zs.bias_basis(k, (0, 2, 4))                      # loop integrals once, kept internally
for b1u in (0.6, 0.8, 1.0):                      # each step is a dot product
    p = zs.multipoles_fast(k, (0, 2, 4), b1u=b1u, b2u=b2u, b3u=b3u, N=N)

rs.bias_basis(k)                                 # real space: a (4, nk) array, not a dict
for b1u in (0.6, 0.8, 1.0):
    p = rs.P_auto_fast(k, b1u=b1u, b2u=b2u, b3u=b3u)
```

---

## The linear power spectrum grid

Internally every quantity lives on one shared log-k grid, `[1e-4, 1e2]` h/Mpc, and
nothing is ever extrapolated. Your `P_lin` **must cover this full range**;
`LinearPower.assert_covers` raises a clear error otherwise, rather than silently filling
in a tail. The loop integrals are truncated at the two ends of that fixed range; a table
that extends beyond it is not used there, and the range is not an argument.

Sampling density inside the range is up to you: the values are cubic-spline interpolated
in log-log onto 2048 internal points, and a couple of thousand log-spaced points is
comfortable. Log spacing matters more than the raw count. If your table stops short of
the range, widen it at the source rather than padding it with a power-law tail.

**Getting a spectrum out of CLASS.** Three settings and one trap.

```python
from classy import Class

z = 0.5                                                    # the redshift you model
your_cosmology = {"h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.12,
                  "ln10^{10}A_s": 3.044, "n_s": 0.9649}      # yours, not ours
c = Class()
c.set({**your_cosmology, "output": "mPk", "P_k_max_h/Mpc": 110,   # 1 or 10 is refused
       "z_pk": z})                                               # without it, z = 0 only
c.compute()
h = c.h()
k = np.geomspace(1e-4, 1e2, 2000)                          # ask on your own grid
P = np.array([c.pk_lin(kk * h, z) for kk in k]) * h ** 3
f = c.scale_independent_growth_factor_f(z)
```

`P_k_max_h/Mpc` has to reach 100, since the loop integrals run that far, and `z_pk` has to
name the redshift, since without it CLASS tabulates P(k) at z = 0 only and `pk_lin`
refuses any other z. The trap is on
the other accessor: `get_pk_and_k_and_z` returns a *grid* of redshifts, and the node
nearest the one you asked for is not the one you asked for, which shifts the amplitude.
`pk_lin(k, z)` evaluates at the redshift you name.

**Redshift and growth rate.** `P_lin` is understood at the redshift you want to model, and
the growth rate `f` is an input. ulptkit carries no cosmology of its own and uses whatever
`f` you supply as is, provided it is non-negative (a negative `f` raises). `P_lin` and `f`
must describe the same matter component, cosmology and redshift, and `f` is one
scale-independent number. Take `f` from your Boltzmann code, not from `Omega_m(z)^0.55`: the
approximation is worst at low redshift, where precision RSD fits are most sensitive to it.
`examples/growth_recipe.py` prints the two against each other and integrates the exact
flat-LCDM growth ODE, for when there is no Boltzmann code at hand.

---

## Examples

Six runnable scripts in [`examples/`](examples/), plus the loader `plin_planck18.py` they
share. None needs a Boltzmann code installed: they read the Planck 2018 CLASS tables
shipped in [`examples/data/`](examples/data/) at
`z = 0`, `0.5` and `1`, each covering the full `[1e-4, 1e2]` h/Mpc range and carrying the
CLASS growth rate in its header. `examples/data/gen_plin_class.py` regenerates them, and
is where to change cosmology or add a redshift.

| Script | What it shows |
|---|---|
| `quickstart.py` | real space, redshift auto, real--redshift cross, and why the cross shot noise is not the constant `N` |
| `bias_sweep.py` | the bias basis: one build, then a dot product per bias point, exact rather than interpolated |
| `nuisance_chi2.py` | closed-form profiling and marginalization of `(b3u, N)`, and how they absorb an error in `b1u` |
| `template_fit.py` | a fixed-template fit that recovers `(alpha_perp, alpha_par, b1u, b2u)` while `(b3u, N)` are profiled in closed form |
| `nowiggle_bao.py` | the template-free no-wiggle split: the wiggle in `P_lin/P_nw`, the acoustic peak in `xi - xi_nw`, and how much the window choice moves the answer |
| `growth_recipe.py` | `D(z)` and `f(z)` from the exact flat-LCDM ODE, if you have no Boltzmann code |

```bash
python examples/quickstart.py
```

---

## What ulptkit does not do

Stated up front, so that none of it comes as a surprise mid-analysis.

- **No cosmology.** No Boltzmann solver, no distances, no growth. `P_lin` and `f` are
  inputs, and the AP dilation takes distance *ratios*, not distances.
- **No sampler and no likelihood.** `profile_bias_chi2` and `marginal_bias_chi2` give a
  chi^2; the chain around it is yours.
- **No survey window, no wide-angle terms, no fiber collisions.** Plane-parallel, periodic
  box conventions. A survey window is a linear operator on the multipoles, so it can be
  applied to the output of ulptkit, or once to the rows of the bias basis, after which a
  bias sweep under the window is still a dot product. Keep the windowed basis a
  `BiasBasis` (it carries the auto/cross tag the nuisance helpers check), window the shot
  noise through the same operator, and pass that as `shot_design=` to the nuisance
  helpers.
- **No tracer--matter cross in redshift space.** Real space has it (`P_cross`); redshift
  space provides the *same-tracer* real--redshift cross only.
- **No odd multipoles and no bispectrum.**
- **No post-reconstruction spectra.** The fast implementation covers the
  pre-reconstruction power spectrum only.
- **No Fingers-of-God parameter and no EFT counterterms.** The line-of-sight damping
  comes from the displacement-mapping factor. The dark-matter sector has no nuisance
  parameter: no stress-tensor counterterms, no higher-derivative bias.
- **No complete two-loop calculation and no independent tidal-bias coefficient.** The
  source is kept through one loop (the resummed mapping factor carries selected higher
  orders), and the tidal part of the quadratic bias is fixed by the Galileon operator,
  bK2 = (2/7) b2u. Three bias parameters and one stochastic amplitude, by construction.

## Settings that affect accuracy

Two numerical truncations sit between the model and what you get back. Neither is the
accuracy of the one-loop model itself, which is what the companion papers quantify
against simulations.

**The convolution series, `conv_order`** (default 3, the production setting of the papers).
The convolution term is a series in powers of the separation-dependent part of the
displacement variance, and `conv_order` is the order `n_max` at which that series is
truncated; it is a numerical setting, not a perturbative loop order. The truncation error
grows with the multipole order and with `k`. At the default, the residual against the
converged series over `k <= 0.3` h/Mpc at `z = 0` reaches 5.1e-5 for `l = 0`, 3.6e-4 for
`l = 2` and 2.0e-2 for `l = 4` (matter and two biased tracers), in units of the linear
Kaiser multipole of the no-wiggle spectrum (Sec. X of the paper). An analysis that needs a
smaller truncation error can raise `conv_order` at modest cost: going from 3 to 5 takes
one evaluation of `l = 0, 2` from 0.17 to 0.28 s (Sec. XII of the paper). Changing it and
re-running is the direct way to see what it is worth on your own spectrum and `k` range.

**The output grids.** The model is evaluated on fixed internal grids, the 2048-point
`k_dense()` for the convolution-free term and its 75-point BAO-concentrated subset
`k_fast()` for the convolution term (Sec. VI C of the paper), and interpolated onto the
wavenumbers you ask for. Any wavenumbers within `1e-4 <= k <= 1e2` h/Mpc are fine: a
result never depends on which or how many were requested, and neither does the cost.
When you tabulate the model once and resample it afterwards (a template, a window, a
transform to `xi`), tabulate on `k_dense()`: the convolution-free term is exact there.

## Citation

If you use `ulptkit`, please cite the paper that describes the method and this
implementation: N. Sugiyama, "ulptkit: Fast One-Loop Redshift-Space Galaxy
Power-Spectrum Multipoles in Unified Lagrangian Perturbation Theory", Zenodo (2026),
[doi:10.5281/zenodo.25199750](https://doi.org/10.5281/zenodo.25199750).
[`CITATION.cff`](CITATION.cff) carries the reference in machine-readable form.

## License

MIT. See [LICENSE](LICENSE).
