# ulptkit architecture

A map of the package: what each module computes, what it depends on, and where the
corresponding equations of the accompanying paper (doi:10.5281/zenodo.25199750) live.
The source comments cite the equations of that paper by their LaTeX labels, such as
`eq:cc:L`. The equation-to-implementation table at the end lists every labelled equation
of that paper, with its number, its label, and its role in the code.
The document is written bottom-up, in the order the modules are meant
to be read. Module paths are relative to `src/ulptkit/`.

## Layers

| Layer | Modules | Role |
|---|---|---|
| Public surface | `api.py`, `real.py`, `analysis/` | What a user calls |
| Assembly | `ulpt/assembly.py` | Puts the blocks together into multipoles |
| Physics blocks | `ulpt/` | The ULPT ingredients |
| Numerical tools | `core/` | Grids and transforms; no physics |

## Dependency graph

From the import statements, leaves at the top.

```
core/grids              (no internal deps)
core/fftlog             (no internal deps)
ulpt/gaunt              (no internal deps)
ulpt/spt_coeffs         (no internal deps)
ulpt/displacement       (no internal deps)
ulpt/bias               (no internal deps)
ulpt/angular_integrals  (no internal deps; not on the production path)
    |
ulpt/jacobian           <- components (lazily, inside p22_J only)
ulpt/conv_components    <- gaunt
ulpt/components         <- fftlog, gaunt, jacobian
core/correlation        <- grids, fftlog
core/nowiggle           <- grids, fftlog
    |
ulpt/dm_term            <- fftlog, gaunt, spt_coeffs, components
ulpt/spt                <- fftlog, jacobian, spt_coeffs, dm_term      (verification)
ulpt/matched            <- fftlog, jacobian                           (verification)
ulpt/source             <- fftlog, grids, displacement, jacobian      (verification)
    |
ulpt/assembly           <- fftlog, grids, components, conv_components,
                           displacement, dm_term, source, spt (multipole lists only)
    |
api                     <- grids, assembly, bias, dm_term, spt (multipole lists only)
real                    <- api, grids, bias
analysis/template       <- api, bias, analysis/ap
```

The production path is `grids -> fftlog -> jacobian -> components -> gaunt ->
conv_components -> assembly -> api/real`, plus `displacement` and `dm_term`. The modules
marked verification are not called when a spectrum is produced; a test replaces every
function of `ulpt/spt` by one that raises and checks that all public outputs still
evaluate (`tests/test_spt_api.py`, `tests/test_diagonal_blindness.py`).

## Reading order

1. `core/grids`, `core/fftlog`, `ulpt/jacobian`, `ulpt/displacement`
2. `ulpt/components` (Sec. V), `ulpt/gaunt`, `ulpt/conv_components` (Sec. VI, App. D)
3. `ulpt/assembly` (Sec. VI, App. C), `core/correlation`, `core/nowiggle`
4. `ulpt/dm_term` (Sec. IX, App. E), then the verification references `ulpt/source`,
   `ulpt/matched`, `ulpt/spt`, `ulpt/spt_coeffs`, `ulpt/angular_integrals`
5. `api`, `real`, `ulpt/bias`, `analysis/`

---

## `core/grids.py`

The single shared k range and the grids on it. Deliberately free of physics: it owns
the range, the two grids, the linear-power input convention, and the guard that keeps
callers from extrapolating.

- `KMIN = 1e-4`, `KMAX = 1e2`, `N_DENSE = 2048`. Single source of truth for the range;
  it is not hard-coded anywhere else.
- `k_dense()`: the 2048-point uniform log grid. It is the FFTLog grid, the internal
  evaluation grid of the assembly, and the grid on which the convolution-free term is
  formed. Exported, since it is the grid to tabulate on before resampling.
- `k_fast()`: the 75-point BAO-concentrated grid, split 12 / 51 / 12 across
  `[KMIN, 0.02]`, `[0.02, 0.5]`, `[0.5, KMAX]`, each point moved to the nearest node of
  `k_dense()`. The convolution term costs one backward FFTLog per output wavenumber and
  is assembled on this grid; it is not a user choice. Because the points are dense
  nodes, the diagonal read-off of the batched backward transform
  (`assembly._diag_interp`) is exact at them.
- `trapezoid`: the NumPy 1.x / 2.x spelling resolved once.
- `LinearPower`: log-log cubic spline of the input P_lin, with input validation
  (strictly increasing, positive, finite). It never extrapolates: evaluation outside the
  table raises, and `assert_covers` enforces the range at the entry points.
- `interp_kout`: log-k cubic interpolation of a computed quantity onto a requested
  output grid. It refuses to extrapolate, since a silent endpoint clamp would return
  plausible-looking wrong values.

`assert_covers` fires in three places: the no-wiggle FFTLog grid and its output grid
(`core/nowiggle.py`), the assembly's internal dense grid (`ulpt/assembly.py`), and
`LinearPower.__call__` itself.

**Paper correspondence.** No equations. The dense FFTLog grid and its range are those of
App. A 1 (`app:fftlog_grid`); the sparse convolution grid is the subset described under
`k_fast()` above and in Sec. VI C. (Sec. X studies convergence in `n_max`, not in the
grids.)

---

## `core/fftlog.py`

Hankel transforms on the shared log grid, in the FAST-PT flavour of FFTLog, written
from the formulas of App. A. Pure numerics: it knows nothing about ULPT, bias, or the
growth rate.

**The two transforms**

- `xi(a, ell)` = `int dk k^2/(2 pi^2) k^a j_ell(k r) P(k)`, returned on the reciprocal
  grid `eng.r`. The transform basis of the paper, `xi^[n]_ell`, is `xi(-n, ell)`.
- `transform_back(J)` = `4 pi int dr r^2 j_0(k r) J(r)`, returned on `eng.k`. Its
  multipole generalizations are `transform_back_multipole` (several `ell` of one input)
  and `transform_back_rows` (row `i` transformed with order `ells[i]`). Neither includes
  `i^ell` or the `4 pi`; the caller supplies both, taking `FOURPI` from this module.

**Stabilization.** Three devices, all inside `_biased_pad_rfft`: a p-window tapering
both log-k ends of the input (0.2 dex per side), zero padding to twice the length, and
a c-window tapering the highest rfft frequencies (the top 75 per cent of the
half-spectrum). The Mellin kernel `g(mu, q) = Gamma((mu+1+q)/2) / Gamma((mu+1-q)/2)` is
evaluated through `loggamma`. The bias exponent is `nu = -1.5` everywhere.

**State.** `set_power(P)` installs the spectrum all subsequent transforms act on and
precomputes `sigma_bar^2 = int P / (6 pi^2)` of it. The engine is therefore stateful: a
caller that transforms a derived spectrum restores the linear power afterwards. Kernels
are cached per `(a, ell)` on first use.

**Precondition: log-uniform grid.** The engine derives its log step from the grid
endpoints and does not check uniformity. The guarantee is by construction: every
`FFTLogEngine` in the package is built on a `k_dense()` grid, which is always a
`geomspace`. The class is not part of the public API.

**Batching.** Both halves of a transform act on the last axis and broadcast over
everything leading it, so a single row and a stack of rows take the same code path.
`_pad` and `_unpad` split the padding asymmetrically (`Npad // 2` on the input side,
`Npad - Npad // 2` on the output side) so that the phases of the forward and reciprocal
grids match.

**Paper correspondence.** App. A 1 defines `xi^gamma_ell(r)` and the convergence
condition `-ell-1 < 2 + nu + gamma < 1`; App. A 3 derives the backward transform. The
condition is not checked in code. With `nu = -1.5` it reads `-ell - 1.5 < a < 0.5`,
which every `(a, ell)` pair used in the package satisfies except `xi(-2, 0)`. That one
is the regularized case of App. A 1: the engine returns the regularized correlator
`xi^{-2}_{0,reg} = xi^{-2}_0 - 3 sigma_bar^2 = -3 sigma_{0,reg}^2` (Eq. A12), with the
zero-lag piece subtracted, and `ulpt/displacement` obtains `sigma_{0,reg}^2` from it by
multiplying by `-1/3`; no zero-lag term is added back there.

---

## `core/correlation.py`

The P_ell(k) -> xi_ell(s) transform of Sec. II C (`form:xi_multipole`), and nothing
else. `pk2xi` converts one multipole; `xi_multipoles` converts a dict of them and aligns
the result on one output separation grid. Even ell only (i^ell is then a real sign),
which is all ULPT produces. The transform always runs on the shared `k_dense()` grid;
the input must cover it, and a requested output `s` must lie inside the reciprocal
grid, checked with min/max so an unsorted `s` cannot pass an out-of-range point.
`xi_multipoles` always returns the `(s, dict)` pair: with `s` omitted, the engine's
reciprocal grid is the only record of where the values live. The module docstring
fixes the shot-noise convention: white auto shot noise contributes only at zero
separation and need not be subtracted; the real-redshift cross shot noise is not white
and must be transformed with the deterministic part or not at all. The inverse
direction (xi -> P) is deliberately not public: the model is born in k space.

---

## `core/nowiggle.py`

`NoWigglePower`: the no-wiggle linear spectrum by the correlation-function spline
method, template-free. Unlike Eisenstein-Hu, it keeps the broadband of the input
spectrum exactly and removes only the BAO oscillation: transform to xi(r), replace the
BAO feature of r^2 xi over the window [70, 200] Mpc/h by a cubic spline anchored
outside it, add an area-preserving parabola (the feature is asymmetric, and a net
residual area would shift the k -> 0 broadband), transform both xi and xi_nw back with
the same engine and take the ratio, so that round-trip systematics cancel, and apply
the ratio to the input P_lin inside the band [2e-3, 1] h/Mpc only (R = 1 outside, where
BAO oscillations vanish, keeping FFTLog edge ringing out of the answer).

The window dependence is measured, not assumed: narrowing to [80, 170] moves P_nw by
up to 1.9 per cent, so the no-wiggle spectrum is a definition, not a measurement. For
that reason the window is part of `repr`, and both the broadband preservation and the
window-dependence bound are pinned in `tests/test_analysis.py`. The class is-a
`LinearPower`, so it feeds straight into the models. In the paper, P_nw is the
normalization unit of the convergence and decomposition figures and enters the
discussion of the tree-level IR-resummed limit in Sec. II G.

---

## `ulpt/jacobian.py`

The closed angular kernels of the one-loop Jacobian deviation delta_J and the log-space
Mellin convolution engine every 13-type integral in the package runs on. Everything at
one loop reduces to one-dimensional transforms plus log convolutions; no
two-dimensional quadrature survives.

| Code | Paper |
|---|---|
| `kk_closed(y)` | the kernel of beta_3, `beta_3 = (3/7) kk` (`src:kappa`); closed form and series branches (App. B) |
| `W_kernel(y)` | the kernel of beta_1, `beta_1 = -(4/63) W` (`src:kappa1`), with the reflection `W(y) = W(1/y) / y^2` |
| `log_convolve` | the Mellin convolution in ln p of App. A 4 (`src:logconv_discrete`) |
| `lfrak`, `p13_J`, `p22_J` | the matter one-loop Jacobian pieces; used only by the real-space closed form of `ulpt/source` (verification) |

**Numerical guards in the kernels.** Both closed forms cancel catastrophically at
small and large y, so truncated series take over below `SERIES_Y = 0.3` and above its
reciprocal; switch point and term count are pinned to 1e-13 relative against direct
quadrature in `tests/test_kernels.py`. The large-y branch of `kk` evaluates the
truncated series `_KK_LARGE` in `1/y` (Eq. B7 through `beta_3 = (3/7) kk`), whose
coefficients follow from the exact reflection `kk(y) + kk(1/y) = 4/3`. At `y = 1`
the log diverges while its coefficient vanishes; the product tends to zero and the term
is dropped where the log is not finite. A log-space convolution always samples `y = 1`,
so this is a live code path.

**`log_convolve`.** `int dlnp weight(p) K(p/k)` on every k of a log-uniform grid, as
one linear FFT convolution (length >= 3N, so no circular aliasing). Quadrature
convention: the rectangular rule, every grid point weighted by the full dlnk, exactly
as App. A 4 states. The integrand does not vanish at the high-p edge (`p^3 P` against
the `1/y^2` kernel tail falls only as `p^-2`), so the sum converges as O(dlnk); on the
production grid the `K_i` carry about 1.5e-6 relative error against a 16385-point
reference, below every other tolerance of the pipeline, and `tests/test_kernels.py`
pins the order and the size. Like the FFTLog engine, `log_convolve` assumes a
log-uniform grid; all callers pass `k_dense()`-derived grids.

---

## `ulpt/gaunt.py`

Exact rational algebra of the real associated-Legendre basis `B_{lm} = P_l^m(eta)
cos(m phi)`. `real_gaunt` returns the coefficients of the product rule (`cc:product`)
for the phased basis: it expands `(i^l1 B_l1m1)(i^l2 B_l2m2)` in `i^lambda B_lambda,m`,
so the coefficients carry the folded phase `(-1)^((l1+l2-lambda)/2)` of `cc:Gaunt` and
are not the phase-free coefficients of `B_l1m1 B_l2m2` (for `l1 = l2 = 2`, `m = 0`, the
`lambda = 2` entry is `-2/7`). It evaluates the Wigner 3j closed form as it stands: the 3j
symbols are decomposed by the Racah formula in integer arithmetic into
`sign * S * sqrt(P)`, and `_exact_sqrt` checks that the product with the factorial
bracket is a perfect square, so the result is a `Fraction` and no irrational number
ever appears. The direct route, integrating the triple product of associated Legendre
polynomials as an exact polynomial, is kept as `_real_gaunt_integral` and
`tests/test_gaunt.py` holds the two equal over the whole support. `legendre_project`
projects a polynomial in mu onto Legendre polynomials exactly; `assoc_legendre` fixes
the Condon-Shortley convention used throughout (Sec. II D).

---

## `ulpt/components.py`

The one-loop source power spectrum of Sec. V, organized by `(l, m)` components of the
associated-Legendre expansion (Sec. II D). Each term carries a tag `(l, m, S, kpow)`,
where `S` labels the line-of-sight factor `L_S^m(mu)` and `kpow` the power of k
(`src:assoc_config`, App. D 2). No phase is carried: the Hankel transforms of
`src:assoc_hankel` and `src:assoc_forward` are phase-free, the `i^l` of the plane wave
being absorbed in the basis.

- `beta1`, `beta2`, `beta3`: the kernels of `src:kappa1`, `src:kappa2`, `src:kappa`,
  closed forms with the series branches of App. B.
- `K_masters`: the 13-type master functions `K_i(k)` by `jacobian.log_convolve`
  (`src:K13`, App. A 4).
- `I_master_rows`, `I_masters`: the three 22-type master integrals `I_i` of
  `src:I_eval`, built from five Hankel rows (`gamma` in {0, -1}, all inside the
  fundamental strip) with a single stabilized FFTLog bilinear; forward transforms of
  `j_0`, `j_1`, `j_3` only.
- `B13_table`, `A22_table`, `C_table`: the coefficient tables of App. B, transcribed
  verbatim with two legs `(f_a, f_b)` so that the auto `(f, f)` and the cross `(0, f)`
  come from the same table (`tests/test_components.py` holds the auto collapse against
  the published auto tables, and reconstructs the C table from `src:c_quad` with random
  geometry to 1e-10).
- `SourceComponents`: `loop_components_p` (the 13- and 22-type terms in p space,
  `src:master13_K`, `src:master22_I`), `factorized_rows_r` (the factorized block
  `xi^F`, `src:F_split`), `config_components` (the r-space terms consumed by the
  convolution series), `PJg_entries_diag` and `PJg_multipoles` (the diagonal source
  spectrum `P_Jg` and its multipoles, `src:diag_entries`, `src:PJg_eval`; the Legendre
  brackets come from `gaunt` as exact rationals).

At `f = 0` the same tables give the real-space source (Sec. VIII); the closed
real-space forms of `ulpt/source` are a separate verification route.

---

## `ulpt/conv_components.py`

Generator of the angular coefficient tables `q^(n)` (App. D, `app:Q_moments`) from
which the assembly builds the projection tables `Q^(n)_{lambda l'}(k, r)` of the
convolution expansion (`cc:Qtab`): the tables exclude the source radial rows, the
explicit powers of `k` and the factor `[sigma_2^2(r)]^n / n!`, all of which the assembly
restores. The tables are built as sparse exact polynomials in
`(mu, f_+, f_x)` and returned as `(f_+, f_x)` coefficient arrays, independent of the
growth rate and of the bias, so one generation per `conv_order` serves every
multipole, the auto and the cross; `dressed_qtables` is `lru_cache`d and `eval_fpoly`
evaluates a table in well under a millisecond. The seed `t^(0)` and the dressing
`t^(n+1)` (App. D 4) are one routine; the mu integral of the projection (App. D 7) is a
contraction against the exact monomial moments `_mono_leg(i, l') = int mu^i L_l' dmu`,
and the `l'` loop stops at the mu degree of the state, which is the selection rule
`cc:ellp_bound` itself. The tables carry no `1/n!`; the assembly applies
`[sigma_2^2]^n / n!` (App. D 9). `_S2m_factors` gives the associated-Legendre
coefficients `S_2m` of the geometric quadrupole (`cc:sm`).

---

## `ulpt/assembly.py`

`RSDMultipoles`: the master formula `Pg_ULPT` assembled as the convolution-free term
plus the convolution series (`cc:Pg_split`), for the auto, the real-redshift cross
(`cross=True`) and the tree level, all on one route (`_multipoles_many`). Per bias
point it takes the r-space source terms (`SourceComponents.config_components`) and the
diagonal spectrum (`PJg_multipoles`), contracts the terms with the projection tables
grouped by `(l', lambda, n, kpow)` into radial vectors, and closes with one batched
backward Hankel transform per `(l, lambda)` followed by the diagonal read-off
(`cc:PCC_merged`, `cc:planewave`).

- The convolution-free term is formed on the dense grid `k_dense()`, where `P_Jg`
  already lives and `L-bar(k)` is closed form (`cc:PCF_l`). Only the convolution term,
  which needs one backward transform per output wavenumber, is built on `k_fast()`.
  The two are interpolated onto the requested wavenumbers separately and added
  (Sec. VI C), so neither the result nor the cost depends on the output grid.
- The L functions of App. C (`cc:L`, `app:L_moments`) are the local closures `Lfunc`
  and `Lbar` inside `_multipoles_many`, built from the Gaussian moments `_E_moments`
  (erf branch, upward recursion, small-argument series; App. C 7-9) and the
  `_LL_mu2_coeffs`. Two sets are kept in `_Lstore`: `L - L-bar` on `k_fast()` for the
  `n = 0` weight and `L-bar` on `k_dense()` for the convolution-free term.
- The cross uses legs `(0, f)`: `yfac = f`, the damping constant `dbar` (`src:D_rs`)
  built into both terms (`cross:PCF_C`), and the cross coefficient tables of Sec. VII B.
  `cross_shot_multipoles` is the line-of-sight-damped self-pair shot noise
  (`src:Prs_shot_l`).
- `multipoles_many` evaluates several bias points at once for the bias basis of
  `ulpt/bias`.

---

## `ulpt/dm_term.py`

The one-loop displacement-mapping term `P_DM` of Sec. IX, which added to the source
spectrum gives the one-loop SPT multipoles the public SPT accessors return
(`SPT_ULPT`). `dm_tables` evaluates the angular coefficients `Theta-bar`, `Theta` of
App. E from their Wigner 3j closed forms in exact rationals (`tests/test_spt_dm_tables.py`
holds them against the Gauss-quadrature projection of the integral form).
`dm_multipoles` forms, per output multipole, the `l_2` sum and the two radial products
in r space and then runs one backward Hankel transform per `l_1` with a non-zero
coefficient, exactly the counts stated in App. E (auto 2, 3, 3, 2, 1; cross 2, 3, 2;
real 2). The phase convention is `code = i^{l_2} x paper` (folded into the tables).

---

## Verification references (not on the production path)

- `ulpt/spt.py`: the kernel-based one-loop SPT multipoles (tree + P22 + P13, with the
  coefficient tables of `ulpt/spt_coeffs`) and the SPT-matched source
  (`source_multipoles` = tree + P22 + P13 - P_DM). The test suite holds the public
  `P_J + P_DM` route against it to 5e-5 of max |P_ell|, measured 2e-5
  (`tests/test_spt_api.py`). The
  multipole lists `SOURCE_L2`, `SOURCE_L2_CROSS` are the only names the production
  modules import from it.
- `ulpt/matched.py`: the f = 0 matter version of the same identity, `P_J = P_SPT -
  P_DM` with the one-loop DM term (`DM_1loop`, `src:P_DM_1loop`).
- `ulpt/source.py`: the real-space source correlator in closed form (Sec. VIII A,
  `src:xiJ_l`), consumed by `tests/test_closure.py` and by the f = 0 parity tests.
- `ulpt/angular_integrals.py`: the closed-form angular integrals `I^[n]_l` of the
  real-space convolution expansion (`cc:In_real`), with exact Legendre coefficients.
- `ulpt/spt_coeffs.py`: coefficient tables of the one-loop redshift-space SPT
  multipoles; its `a_ln` and `drs_cross_multipole_coeff` are also used in production
  (App. D 8, App. E 6).

---

## Public surface

`RealSpaceULPT` and `RedshiftSpaceULPT` share the assembly; a change to it changes both,
and `tests/test_space_parity.py` pins the identities the two have to satisfy.

- `api.RedshiftSpaceULPT`: `multipoles`, `matter_multipoles`, `cross_multipoles`,
  `cross_shot_multipoles`, `spt_multipoles`, the cached bases `bias_basis` /
  `cross_bias_basis` with their dot-product evaluators `multipoles_fast` /
  `cross_multipoles_fast`, and `spectra` (every output stamped with the version).
- `real.RealSpaceULPT`: the f = 0 view of the same assembly; `P_auto`, `P_cross`,
  `P_matter`, the SPT accessors, and the real-space bias basis. The tracer-matter
  cross is the halving rule `real:pgm` applied to the auto rows
  (`cross_rows_from_auto`).
- `ulpt/bias.py`: the eight redshift-space bias monomials (`num:monomials`), the basis
  construction by probing the assembly at a few bias points and inverting exactly
  (`num:basis`), and the tagged `BiasBasis` container that refuses to be contracted with
  the wrong monomial set.
- `analysis/`: Alcock-Paczynski dilation (`ap.py`), closed-form profiling and
  marginalization of the linear nuisances `(b3u, N)` (`linear_nuisance.py`), and the
  fixed-template forward model (`template.py`).

## Conventions that cross module boundaries

- Bias is Lagrangian everywhere, `b1 = 1 + b1u` (`pert:linear_bias_exact`).
- `sigma_l^2(r) = xi_l^{-2}(r) / 3` without the phase `i^l` (`src:sigma_l_def`), so
  `sigma_2^2 >= 0` for a LCDM spectrum; `displacement_sigmas` returns `2 sigma_2^2` as
  `twosig2`, and `sig0reg = sigma_bar^2 - sigma_0^2(r) >= 0` (`src:sigma_0_reg`). The
  sign of the exponent quadrupole sits in the `S_2m` coefficients and the `i^2` of the
  basis, not in `sigma_2^2`.
- `transform_back_multipole` and `transform_back_rows` exclude `4 pi` and `i^l`; their
  callers multiply by `FOURPI` and handle the phase through the basis. The monopole
  wrapper `transform_back` includes the `4 pi` (its callers do not add it).
- The `1/n!` of the convolution series is applied in the assembly, not in the
  projection tables (App. D 7 and D 9).
- Nothing is extrapolated, on input or on output; the guards raise.

<!-- EQMAP:BEGIN (generated by gen_eqmap.py; do not edit by hand) -->

## Equation-to-implementation table

Every labelled equation of the paper, with its role in the package. Roles: P = production code (the equation is evaluated on this path); V = verification reference inside the package; T = pinned by a test; D -> x = derivation step carried by equation x; Def = definition or convention; Property = an analytic identity or constraint used by the formulation, with no separate evaluator; n/a = outside the implementation. Module paths are relative to `src/ulptkit/`.

### Sec. II  Formulation
| Eq. | Label | Role and implementation |
|---|---|---|
| 1 | s_red | D -> eq:src:Rn (the mapping enters the tables as R^(n) and k~_n) |
| 2 | Psi_s_def | D -> eq:src:Rn |
| 3 | volume | D -> eq:delta_Js_def |
| 4 | delta_g | Def |
| 5 | rho_g_rho_b | D -> eq:delta_g_delta_b |
| 6 | delta_g_delta_b | D -> eq:delta_g_lag |
| 7 | delta_g_lag | D -> eq:form:eulerian_identity |
| 8 | form:eulerian_identity | D -> eq:form:source_origin (change of variables s' = q + Psi_s) |
| 9 | form:source_origin | D -> eq:delta_g_ULPT (the source 1 + delta_b - J_s) |
| 10 | delta_g_ULPT | D -> eq:delta_g_ULPT_fourier |
| 11 | delta_Js_def | D -> eq:spt:dJ_n_def (perturbative kernels of delta_Js) |
| 12 | delta_g_ULPT_fourier | Def -> eq:cumulant |
| 13 | deltaJs | D -> eq:spt:dJ_n_def |
| 14 | linear_kaiser | P: components.kaiser_components, spt_coeffs.tree_multipole_coeff |
| 15 | form:recon_shift | n/a (reconstruction; structural statement only) |
| 16 | form:Psi_rec | n/a (same) |
| 17 | form:recon | n/a (same) |
| 19 | P_l | P: assembly.RSDMultipoles.multipoles (multipole output), api.RedshiftSpaceULPT |
| 20 | form:xi_multipole | P: core/correlation.pk2xi, xi_multipoles |
| 22 | form:XYY_def | D -> eq:cumulant |
| 23 | cumulant | D -> eq:Pg_ULPT (truncated at one loop in eq:Pg_ULPT_1loop) |
| 24 | source_corr | Def -> components.SourceComponents |
| 25 | form:DM_factor | Def (displacement-mapping factor <e^X> = e^{-Sigma_bar + Sigma}) -> eq:Sigma_def |
| 26 | Sigma_def | D -> eq:src:sigma_l_def and following |
| 27 | Pg_ULPT | P: assembly.RSDMultipoles (master formula) |
| 28 | SigmaBar_Sigma | Def (auto-correlation zero-lag identity, Sigma-bar = Sigma(r = 0); it need not hold for two different mappings). Realized in assembly by taking sigma_bar^2 and sigma_ell^2(r) from the same displacement_sigmas |
| 29 | src:assoc_pair | D -> eq:src:assoc_partial |
| 30 | form:P_Jg_def | Def -> eq:src:assoc_diagonal |
| 31 | src:assoc_config | P: components ((l, m, S, kpow) tags of the source terms) |
| 32 | form:Sigma_assoc | D -> eq:src:Sigma_lin_channels |
| 33 | form:mu_eta | Def (mu = k^.n^, eta = r^.n^). P: assembly (mu projection), conv_components (eta basis) |
| 34 | src:nu_def | Def (geometry) |
| 35 | src:assoc_parity | T: tests/test_space_parity.py, tests/test_rsd_reality.py |
| 37 | src:mu_p | Def (mu_p = p^.n^) |
| 38 | src:assoc_partial | P: components.SourceComponents.loop_components_p supplies the stripped tree/13/22 rows (the prefactor [k L_1^m(mu)/p]^{l mod 2} is restored in config_components / PJg_entries_diag); the factorized block comes separately from factorized_rows_r |
| 39 | src:assoc_hankel | P: components.SourceComponents.config_components (FFTLogEngine.xi(0, l); no phase) |
| 40 | src:assoc_forward | P: components.SourceComponents.PJg_entries_diag (transform_back_rows; no phase) |
| 41 | src:assoc_diagonal | P: components.SourceComponents.PJg_entries_diag, PJg_multipoles |
| 44 | Pg_ULPT_1loop | P: assembly.RSDMultipoles._multipoles_many (CF + C assembly) |
| 45 | DM_1loop | P: dm_term.dm_multipoles. V: matched.p_dm |
| 46 | SPT_ULPT | P: api.RedshiftSpaceULPT.spt_multipoles = P_J + P_DM. V: spt.source_multipoles, matched.source_power_matched (the inverse direction). T: tests/test_spt_api.py (the two routes agree to 2e-5) |
| 47 | Pg_ULPT_1loop_ver2 | D -> eq:Pg_ULPT_1loop (the resummed spectrum written as P_Jg + the DM contribution; evaluated by assembly.RSDMultipoles, not by spt_multipoles). T: tests/test_oneloop_limit.py (P_ULPT - P_SPT = O(A^3) under P_lin -> A P_lin) |
| 48 | Pg_DM_def | Def (the total displacement-mapping contribution; its n = 1 term is eq:DM_1loop). V: matched.p_dm evaluates that n = 1, f = 0 matter term only |

### Sec. III  Perturbation theory and bias
| Eq. | Label | Role and implementation |
|---|---|---|
| 49 | src:Psi_kernels | Def (displacement-kernel normalization: i/n! multiplies L_n). D -> coefficient tables eq:src:B13_table, eq:src:A22_table, eq:src:C_table. T: tests/test_firstprinciples.py (kernels solved from the equations of motion) |
| 50 | spt:U_V_def | D -> eq:src:L2_kernel, eq:pert:L3, eq:spt:J2_U, eq:spt:J3_UV |
| 51 | src:L2_kernel | D -> eq:spt:J2_U, eq:src:J2s |
| 52 | pert:L3 | D -> eq:spt:J3_UV (real space; the transverse part drops out of the divergence) and eq:pert:J3s (redshift space, the W term). T: tests/test_firstprinciples.py |
| 53 | spt:dJ_n_def | Def (Jacobian-kernel normalization: neither i nor 1/n! multiplies J_n). D -> eq:pert:Jns_split |
| 54 | spt:J2_U | D -> eq:src:Jcal (n = 2). T: tests/test_kernels.py |
| 55 | spt:J3_UV | D -> eq:src:Jcal (n = 3, one-loop configuration) |
| 56 | spt:dJ3_split | D -> eq:src:Jcal (n = 3; UU term, the V term vanishes at one loop) |
| 57 | pert:dJ_zero_mode_exact | Property (the zero mode of delta_J vanishes exactly); not evaluated |
| 58 | spt:zero_mean_blocks | Property; not evaluated |
| 59 | pert:linear_bias_exact | Def (b1 = 1 + b1u; the convention of every public bias argument). P: api, real, ulpt/bias |
| 60 | spt:delta_b | Def (bias field: b1u multiplies the Jacobian fluctuation at every retained order, b2u and b3u are the additional nonlinear weights, giving the b1 + b2u and b1 + b3u of eq:src:Jcal; at one loop b3u = b3,U^u and b3,V^u drops out) |
| 61 | pert:potentials | Def (rescaled potentials) |
| 62 | pert:galileon_def | Def (Galileon operators) |
| 63 | pert:dJ_galileon | Def (Jacobian--Galileon correspondence and normalization: delta_J^(2) = (2/7) G2, delta_J,U^(3) = Gamma3/6, delta_J,V^(3) = G3/9) |
| 64 | pert:second_order_split | D -> eq:pert:dJ2_local_tidal |
| 65 | pert:dJ2_local_tidal | D -> eq:pert:bias_b2bK2_map |
| 66 | pert:bias_b2bK2_map | Def (Eulerian conversion b2 = -(8/21) b2u, bK2 = (2/7) b2u; the API takes b2u) |
| 67 | pert:bK2_b2_rel | Def (bK2 = -(3/4) b2: the two Eulerian coefficients are not independent inputs) |
| 70 | spt:ee | Def (stochastic term) |
| 71 | spt:Peps | P: api.RedshiftSpaceULPT.multipoles (auto spectrum: N = N_eps on ell = 0 only). The damped cross shot noise is a separate formula (Sec. VII C) |
| 72 | src:Rn | P: enters every table as the two-leg f coefficients |
| 73 | src:ktilde | P: k~ projection in the tables (mu structure of the C table, S_2m) |
| 74 | pert:Jns_split | D -> eq:src:J2s, eq:pert:J3s |
| 75 | pert:Q1 | D -> eq:src:Jcal (n = 1), hence eq:linear_kaiser; carried by components.kaiser_components |
| 76 | src:J2s | D -> eq:src:Jcal (n = 2) |
| 77 | pert:p_pm | Def (p_+- = k +- p and mu_+-, used in eq:pert:J3s) |
| 78 | pert:J3s | D -> eq:src:Jcal (n = 3) |
| 79 | src:Jcal | D -> eq:linear_kaiser and the coefficient tables eq:src:B13_table, eq:src:A22_table, eq:src:C_table (weights b1 + f mu_p^2, (b1 + b2u) J2 + f Q2, (b1 + b3u) J3 + f Q3) |

### Sec. IV  Displacement-mapping factor
| Eq. | Label | Role and implementation |
|---|---|---|
| 80 | src:Psi_corr_lin | D -> eq:src:Sigma_lin_vec -> eq:src:Sigma_lin_channels (radial functions defined in eq:src:sigma_l_def) |
| 81 | src:sigma_l_def | P: ulpt/displacement.displacement_sigmas (sigma_l^2 = xi_l^{-2}/3, no phase; twosig2 = (2/3) xi_2^{-2} >= 0) |
| 82 | spt:xi_l_gamma | P: core/fftlog.FFTLogEngine.xi |
| 83 | src:Sigma_lin_vec | D -> eq:src:Sigma_lin_channels |
| 84 | src:Sigma_lin_channels | P: conv_components._S2m_factors (Sigma_2m = S_2m k^2 sigma_2^2), assembly (S_00 = 1 + yfac mu^2 with yfac = f_a + f_b + f_a f_b) |
| 85 | cc:sm | P: conv_components._S2m_factors (S_2m; T: tests/test_gaunt.py pins the auto collapse), assembly (S_00 = 1 + yfac mu^2, yfac = 2f + f^2 for the auto) |
| 86 | src:Sigma_bar_lin | P: assembly (abar, bbar) |
| 87 | src:sigma_bar_def | P: displacement.displacement_sigmas (sigma_bar^2 by Simpson's rule / 6 pi^2) |
| 88 | src:sigma_0_reg | P: displacement.displacement_sigmas (sig0reg = -(1/3) xi^{-2}_{0,reg} >= 0) |
| 89 | src:exp_rel_disp | D (the exponent as minus one half of the projected pairwise displacement variance; sig0reg = <|Psi(q) - Psi(q')|^2> / 6 for the unprojected linear field) |
| 90 | src:ir_expansion | D (infrared behaviour of the exponent); not evaluated |

### Sec. V  Source power spectrum
| Eq. | Label | Role and implementation |
|---|---|---|
| 91 | src:topology_split | P: components.SourceComponents.loop_components_p, factorized_rows_r (four-part assembly) |
| 92 | src:xilin | P: components.kaiser_components (two-leg product) |
| 93 | src:scalar_coeffs | P: components.kaiser_components |
| 94 | src:a_1loop | D (Wick) -> eq:src:xi13_wick and eq:src:xi22_wick, carried into eq:src:master13_K and eq:src:master22_I |
| 95 | src:b_1loop | D (Wick) -> eq:src:xi13_wick and eq:src:xi22_wick, as for eq:src:a_1loop |
| 96 | src:c_1loop | D (Wick) -> eq:src:Us_def |
| 97 | src:xi13_wick | D -> eq:src:master13 |
| 98 | src:master13 | D -> eq:src:master13_K (component integral form; the production path evaluates the shared K_i and combines them algebraically) |
| 99 | src:kappa1 | P: components.beta1 (closed form; series branches of App. B) |
| 100 | src:kappa2 | P: components.beta2 |
| 101 | src:kappa | P: components.beta3 (jacobian.kk_closed) |
| 102 | src:B13_table | P: components.B13_table (T: tests/test_components.py pins the auto collapse) |
| 103 | src:K13 | P: components.K_masters (jacobian.log_convolve) |
| 104 | src:master13_K | P: components.SourceComponents.loop_components_p (13-type assembly, beta_i -> K_i) |
| 105 | src:xi22_wick | D -> eq:src:master22 |
| 106 | src:master22 | D -> eq:src:master22_I. T: tests/test_components.py (direct 2D quadrature) |
| 107 | src:alpha22 | D -> eq:src:I_eval |
| 108 | src:A22_table | P: components.A22_table (T: tests/test_components.py) |
| 109 | src:I22 | Def -> eq:src:I_eval. T: tests/test_components.py (2D quadrature) |
| 110 | src:master22_I | P: components.SourceComponents.loop_components_p (A22[alpha_i -> I_i]); prefactor as for the 13-type |
| 111 | src:I22_conv | D -> eq:src:I_eval (momentum-convolution form) |
| 112 | src:triangle | D -> eq:src:I_eval (momentum-triangle identities) |
| 113 | src:alpha12_triangle | D -> eq:src:I_eval (the Legendre coefficients 8/15, -16/21, 8/35 of alpha_1 are those of I_1) |
| 114 | src:I_eval | P: components.I_master_rows, I_masters (T: tests/test_components.py) |
| 115 | src:Us_def | D -> eq:src:c_quad |
| 116 | src:C_decomp | Def (r^ / n^ decomposition of C) |
| 117 | src:Us_uv | D -> eq:src:C_table. T: tests/test_components.py (C reconstruction) |
| 118 | src:XY_factor | D -> eq:src:c_quad |
| 119 | src:c_quad | D -> eq:src:F_split -> eq:src:C_table. T: tests/test_components.py (direct reconstruction to 1e-10) |
| 120 | src:F_split | P: components.SourceComponents.factorized_rows_r ((l, m, S) terms = S decomposition of the C table) |
| 121 | src:C_table | P: components.C_table (14 (l, m, S) terms) |
| 122 | src:diag_split | P: components.SourceComponents.PJg_entries_diag (diagonal amplitudes as (l, m, S, kpow, val) with xi~_{lmS}(k) = k^kpow val(k); PJg_multipoles applies the k^kpow) |
| 123 | src:diag_entries | P: components.SourceComponents.PJg_entries_diag (lin + B13[K] + A22[I] + F per S; the F entries carry kpow = 2) |
| 124 | src:F_diag | P: components.SourceComponents.factorized_rows_r, FFTLogEngine.transform_back_rows (forward transform of the 14 terms), PJg_entries_diag (4 pi, tagged kpow = 2), PJg_multipoles (the explicit k^2) |
| 125 | src:PJg_eval | P: components.SourceComponents.PJg_multipoles, _diag_projection (brackets generated exactly by gaunt) |

### Sec. VI  Convolution expansion
| Eq. | Label | Role and implementation |
|---|---|---|
| 126 | cc:Pg_split | P: assembly (CF + C split) |
| 127 | cc:PCF | P: assembly (L-bar times P_Jg) |
| 128 | cc:PCC | D -> eq:cc:PCC_0, eq:cc:PCC_n |
| 129 | cc:dSigma_def | P: assembly (sig2sq, s2pow: amplitude of delta Sigma), conv_components._S2m_factors |
| 130 | cc:PCC_sum | P: assembly (sum over conv_order) |
| 131 | cc:PCC_0 | D -> eq:cc:PCC_0_l |
| 132 | cc:PCC_n | D -> eq:cc:PCC_n_l |
| 133 | cc:product | P: ulpt/gaunt.real_gaunt (product rule) |
| 134 | cc:Tn | P: conv_components.dressed_qtables (dressing step, App. D4, for the angular coefficients; the factor k^2 sigma_2^2(r) of the recursion is restored by the assembly) |
| 135 | cc:planewave | D -> eq:cc:master0, eq:cc:master_n (analytic angular integral; the phases cancel). The resulting radial Hankel transforms are assembly.RSDMultipoles._tb_rows in eq:cc:PCC_0_l / eq:cc:PCC_n_l |
| 136 | cc:master0 | D -> eq:cc:PCC_0_l |
| 137 | cc:master_n | D -> eq:cc:PCC_n_l |
| 138 | cc:selection | P: gaunt (parity), assembly (lambda range) |
| 139 | cc:L | P: assembly.RSDMultipoles._multipoles_many (local Lfunc, Lbar), _E_moments, _LL_mu2_coeffs (App. C) |
| 140 | cc:PCF_l | P: assembly (CF accumulation) |
| 141 | cc:Qtab | P: conv_components.dressed_qtables (projection step, App. D7 via _mono_leg) gives the angular coefficients q^(n); the assembly completes Q^(n)(k, r) with the k powers and [sigma_2^2]^n / n!, so Q^(n) as defined here includes 1/n! exactly once |
| 142 | cc:ellp_bound | P: conv_components.dressed_qtables (the mu degree of each term fixes the l' range), assembly (number of E_j moments) |
| 143 | cc:PCC_0_l | P: assembly (W0 = [L - L-bar] times the Q^0 term; batched FFTLog; diagonal read-off) |
| 144 | cc:PCC_n_l | P: assembly (accumulator -> _tb_rows -> _diag_interp) |
| 145 | cc:PCC_merged | P: assembly (sum over l' and n first, then one backward transform per (l, lambda)) |

### Sec. VII  Real--redshift cross
| Eq. | Label | Role and implementation |
|---|---|---|
| 146 | cross:X_def | D (X, Y, Y' of the cross; implemented as per-leg terms with legs (0, f)) |
| 147 | cross:Sigma_lin | P: assembly (yfac = f at legs (0, f)) |
| 148 | src:D_rs | P: assembly (dbar), cross_shot_multipoles |
| 149 | cross:Sigma_lin_channels | P: assembly (yfac at legs (0, f)), conv_components._S2m_factors at (f, 0) |
| 150 | src:S_cross | P: assembly (S_00^rs = 1 + yfac mu^2 with yfac = f at legs (0, f)), conv_components._S2m_factors at (f_+, f_x) = (f, 0) for S^rs_2m |
| 151 | cross:PCF_C | P: assembly (cross=True: dbar built into CF and C) |
| 152 | cross:K_rs | P: components.kaiser_components at legs (0, f) |
| 153 | cross:B13_table | P: components.B13_table at legs (0, f) |
| 154 | cross:A22_table | P: components.A22_table at legs (0, f) |
| 155 | cross:C_table | P: components.C_table at legs (0, f) |
| 156 | src:Prs_shot | P: assembly.RSDMultipoles.cross_shot_multipoles |
| 157 | src:Prs_shot_l | P: same |

### Sec. VIII  Real space
| Eq. | Label | Role and implementation |
|---|---|---|
| 158 | src:f0_tables | T: tests/test_rsd_f0.py (collapse of the tables at f = 0) |
| 159 | src:c_closed | V (real-space closed form, matter specialization b1 = 1, b2u = b3u = 0): source.SourceReal.multipoles_at_k; production is the C table at f = 0 |
| 160 | src:xiJ_multipole | V (real-space closed form): source.SourceReal; production is components at f = 0 |
| 161 | src:xiJ_l | P (equivalent component form): components.SourceComponents.config_components at f = 0. V (real-space closed form, matter): source.SourceReal.multipoles_at_k returns (xi_J,0, D, xi_J,2) with xi_J,1 = i k D |
| 162 | real:L_diag | P: assembly.RSDMultipoles._multipoles_many reached through real.py (at f = 0, L = exp(-k^2 sig0reg) delta_{ll'} and L-bar = exp(-k^2 sigma_bar^2) delta_{ll'}; same route) |
| 163 | cc:In_real | V: ulpt/angular_integrals.I_nl (closed-form I^[n]; returns I^[n]_0 and I^[n]_2 directly and I^[n]_1 / i for l = 1); production is the C route at f = 0 |
| 164 | cc:I_ident | V: angular_integrals.I_nl (l = 2 is evaluated as n -> n + 1, l -> 0); _l2_times supplies the general Legendre-product recursion |
| 165 | cc:PJ_real | P: components.SourceComponents.PJg_multipoles at f = 0 (linear, 13- and 22-type parts in closed k-space form; only the factorized terms go through transform_back_rows). V (r-integral form): source.source_power (used by tests/test_closure.py) |
| 166 | cc:CC0_real | P (as the f = 0 case of eq:cc:PCC_0_l): assembly.RSDMultipoles._multipoles_many. V (angular kernels only): angular_integrals.I_nl. T: tests/test_rsd_f0.py |
| 167 | cc:CCn_real | P (as the f = 0 case of eq:cc:PCC_n_l): assembly.RSDMultipoles._multipoles_many. V (angular kernels only): angular_integrals.I_nl |
| 168 | real:pmm | P: real.RealSpaceULPT.P_matter (cross basis at zero bias) |
| 169 | real:phh | P: real.RealSpaceULPT.P_auto (four-term bias basis) |
| 170 | real:pgm | P: real.RealSpaceULPT.P_cross (halving rule, cross_rows_from_auto) |

### Sec. IX  One-loop SPT
| Eq. | Label | Role and implementation |
|---|---|---|
| 171 | spt:P_DM_1loop_l | P: ulpt/dm_term.dm_multipoles (per l: the l_2 sum and the two radial products are formed in r space, then one backward Hankel transform per l_1 with a non-zero coefficient; auto 2,3,3,2,1 / cross 2,3,2 / real 2 transforms) |

### Secs. X--XI  Convergence and bias basis
| Eq. | Label | Role and implementation |
|---|---|---|
| 172 | conv:Pn_trunc | P: conv_order truncation (api.RedshiftSpaceULPT, real.RealSpaceULPT) |
| 173 | conv:cc_resid | n/a (paper-side convergence diagnostic of Sec. X; reference n_max = 9, normalized by K_l P_nw) |
| 174 | num:basis | P: ulpt/bias.rsd_bias_basis |
| 175 | num:monomials | P: ulpt/bias.rsd_monomials |

### Sec. XIII  Demonstration (not part of the implementation)
| Eq. | Label | Role and implementation |
|---|---|---|
| 176 | cc:ir_general | n/a (IR-resummed approximation shown in the demonstration figures) |
| 177 | cc:ir_rsd | n/a (its exponent in redshift space) |
| 178 | cc:sigma_bao | n/a (BAO damping estimate of the demonstration figures) |

### App. A  FFTLog
| Eq. | Label | Role and implementation |
|---|---|---|
| A1 | app:fftlog_target | P: core/fftlog.FFTLogEngine.xi (target integral xi^gamma_l for a general P) |
| A2 | app:fftlog_grid | P: core/fftlog.FFTLogEngine.__init__ (k, Delta) |
| A3 | app:fftlog_series | P: core/fftlog (power-series representation; c_m from _biased_pad_rfft) |
| A4 | app:fftlog_eta | P: core/fftlog (omega m, rfft half-array) |
| A5 | app:fftlog_mellin | P: core/fftlog._g_m |
| A6 | app:fftlog_strip | Def (convergence condition of the Mellin integral; not checked at runtime; the pair (-2, 0) is handled by the regularized route of A11--A12) |
| A7 | app:fftlog_Q | P: core/fftlog.FFTLogEngine (_Qm, _pow2Q) |
| A8 | app:fftlog_sum | D -> eq:app:fftlog_forward (sum at continuous r; implemented in the discrete form) |
| A9 | app:fftlog_forward | P: core/fftlog.FFTLogEngine.xi, _hfft_unpad |
| A10 | app:fftlog_rgrid | P: core/fftlog.FFTLogEngine (r) |
| A11 | app:fftlog_mellin_reg | P: core/fftlog (regularized kernel) |
| A12 | app:xi_reg | P: core/fftlog (regularized xi), displacement.displacement_sigmas |
| A13 | app:fftlog_Wp | P: core/fftlog._p_window (0.2 dex, x - sin(2 pi x) / 2 pi) |
| A14 | app:fftlog_input | P: core/fftlog._pad, FFTLogEngine._biased_pad_rfft (paper: N/2 on each side, N_fft = 2N; for general N, left = Npad // 2 and right = Npad - left) |
| A15 | app:fftlog_decomp | P: core/fftlog.FFTLogEngine._biased_pad_rfft (rfft times c-window) |
| A16 | app:fftlog_Wc | P: core/fftlog._c_window (c_window_frac = 0.75, m_c = N_fft / 8) |
| A17 | app:fftlog_inverse_def | P: core/fftlog.FFTLogEngine.transform_back (4 pi included); transform_back_multipole, transform_back_rows (without 4 pi; the callers in components, assembly, dm_term and matched multiply by FOURPI) |
| A18 | app:fftlog_inverse | P: same (rfft once, hfft per row; 4 pi included by transform_back and supplied by the callers of the multipole/row variants) |
| A19 | src:logconv | P: components.K_masters (w = k^3 P, 1 / 4 pi^2) |
| A20 | src:logconv_arrays | P: jacobian.log_convolve (weight; H_{i,a} = beta_i(e^{(N-1-a) Delta}) is K[::-1]) |
| A21 | src:logconv_discrete | P: jacobian.log_convolve (rectangular rule times dlnk, (F * H_i)_{n+N-1}; evaluated by FFT with L >= 3N) |

### App. B  Source coefficient tables and the beta_i series
| Eq. | Label | Role and implementation |
|---|---|---|
| B1 | app:beta_at_one | P: jacobian.W_kernel, kk_closed; components.beta2 (the log term is dropped at y = 1) |
| B2 | app:beta1_small | P: jacobian._W_SERIES (beta_1 = -(4/63) W, 9 terms) |
| B3 | app:beta2_small | P: components._B2_SMALL (9 terms) |
| B4 | app:beta3_small | P: jacobian._KK_SERIES (beta_3 = (3/7) kk, 9 terms) |
| B5 | app:beta1_large | P: jacobian._W_LARGE (to y^-18) |
| B6 | app:beta2_large | P: components._B2_LARGE (to y^-18) |
| B7 | app:beta3_large | P: jacobian._KK_LARGE (to y^-16) |

### App. C  L functions
| Eq. | Label | Role and implementation |
|---|---|---|
| C1 | app:L_general | P: assembly.RSDMultipoles._multipoles_many (Lfunc, Lbar, Lbar_dense), evaluated through C5 and the moments C7--C9. Def: L_{ll'}(k, r) with Gaussian argument sig0reg(r); L-bar is the same with sigma_bar^2 |
| C2 | app:L_gaussian | D -> eq:app:L_moments |
| C3 | app:Lfn_args | P: assembly (alpha, beta: arguments of the E moments) |
| C4 | cc:alpha_cross | P: assembly (alpha^rs, beta^rs of the cross) |
| C5 | app:L_moments | P: assembly (_LL_mu2_coeffs times 2 E_n(alpha)) |
| C6 | app:M_def | Def (full-range moments M_j(alpha) = 2 E_j(alpha); assembly._E_moments returns the half-range E_j and the factor 2 is applied in C5) |
| C7 | app:M0 | P: assembly._E_moments (erf branch; alpha <= 0 only; returns E_0 = M_0 / 2) |
| C8 | app:M_rec | P: assembly._E_moments (upward recursion on E_j = M_j / 2) |
| C9 | app:M_series | P: assembly._E_moments (small-|alpha| Taylor branch, for E_j = M_j / 2) |

### App. D  Projection tables
| Eq. | Label | Role and implementation |
|---|---|---|
| D1 | app:Q_row | Def (term decomposition xi_{lm} = sum_rho k^{p_rho} R B L^m_{S_rho}; rho indexes the terms, i^l not included) |
| D2 | app:support_rows | P: components.LOOP_COMPONENTS, FACTORIZED_COMPONENTS, SUPPORT_STRUCT (term list and S structure) |
| D3 | app:T_terms | Def (T^(n) in terms of the angular coefficients t^(n)). P: conv_components.dressed_qtables (t), assembly (radial factors) |
| D4 | app:Q_dress | P: conv_components.dressed_qtables (seed t^(0) and dressing t^(n+1); _padd_scaled) |
| D5 | cc:Gaunt | P: gaunt.real_gaunt (Wigner 3j closed form, Racah formula in exact integer arithmetic). T: tests/test_gaunt.py (agreement with the polynomial integral _real_gaunt_integral and with lpmv quadrature) |
| D6 | app:Q_integrand | P: conv_components.dressed_qtables (coefficient collection) |
| D7 | app:Q_moments | P: conv_components.dressed_qtables (_mono_leg contraction; q carries no 1/n!) |
| D8 | spt:a_ln | P: spt_coeffs.a_ln; equivalently (2 l + 1) / 2 times conv_components._mono_leg(2 n, l), the normalization being applied in dressed_qtables |
| D9 | app:Q_assembly | P: assembly (terms times s2pow times k^{kpow+2n} times eval_fpoly(q); s2pow[n] = [sigma_2^2]^n / n!) |

### App. E  Angular coefficients of the DM term
| Eq. | Label | Role and implementation |
|---|---|---|
| E1 | src:P_DM_1loop | V: matched.p_dm (the DM term before the multipole projection). P: dm_term.dm_multipoles through E2--E7 |
| E2 | spt:xi_lin_l | P: dm_term.dm_multipoles (K_{l_2} from components.kaiser_components, xi^0_{l_2} from FFTLogEngine.xi; the folded phase i^{l_2} is in dm_tables) |
| E3 | src:Theta_def | Def (integral form). T: tests/test_spt_dm_tables.py (Gauss-quadrature reference of this form) |
| E4 | src:Thetabar_func | P: dm_term.dm_tables (Theta-bar; 3j closed form in exact rationals) |
| E5 | src:Theta_func | P: dm_term.dm_tables (Theta; for the cross y -> f, the f term halved, no f^2 term) |
| E6 | spt:Drs_l | P: dm_term.dm_multipoles subtracts c_l k^2 sigma_bar^2 P_lin; spt_coeffs.drs_cross_multipole_coeff supplies c_l = f^2 b1 (b1 a_{l,1} + f a_{l,2}) / 2 without the sign or the radial factors (a_{l,n} = spt_coeffs.a_ln) |
| E7 | spt:P_DM_real | P: dm_term.dm_multipoles at f = 0 (real.RealSpaceULPT.P_matter_spt via api.RedshiftSpaceULPT.spt_multipoles; only Theta-bar_000 = 1 and Theta_020 = -1 survive) |

<!-- EQMAP:END -->
