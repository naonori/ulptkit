# CLAUDE.md: guidance for Claude Code and other coding agents

This file is for an agent working *with* `ulptkit`, not on it, and it holds one thing:
the constraints that are easy to get wrong. The API itself is in the docstrings; the
introduction and the input conventions (grid range, units, Lagrangian bias, the growth
rate, shot noise, which cross is which) are in `README.md`, which is authoritative where
the two overlap. The items below condense what is most often got wrong, so some overlap
with `README.md` is deliberate. Every number below is checked by the test suite.

`ulptkit` is a one-loop power spectrum calculator in Unified Lagrangian Perturbation
Theory. Given a linear power spectrum and a growth rate it returns real-space spectra,
redshift-space multipoles, and the same-tracer real--redshift cross multipoles, for matter
and for biased tracers. NumPy and SciPy only. `dir(ulptkit)` and `dir(ulptkit.analysis)`
are the whole public surface; everything under `ulptkit.core` and `ulptkit.ulpt` is
internal.

## Must-know constraints (the common mistakes)

1. **Only even multipoles are non-zero.** Odd `ells` return exactly zero rather than
   raising, so a typo in the `ells` tuple is silent. Ask for `(0, 2, 4)`. The SPT
   accessors and `pk2xi` refuse odd multipoles instead.

2. **Bias is keyword-only.** `rs.P_auto(k, b1u=0.8, b2u=0.3, b3u=-0.1)`, in both spaces.
   A positional call raises rather than silently reassigning the arguments.

3. **`conv_order` truncates the convolution series** (default 3, the production setting
   of the paper, where the truncation error is quantified). `conv_order = 0` is a legal
   diagnostic that keeps the convolution-free term and the n = 0 convolution only.
   Negative values raise, since they drop the whole series and would return a spectrum
   34 per cent low.

4. **Never-extrapolate applies to the output side too.** Requesting `k` outside the
   computed range raises instead of clamping, and `k <= 0` raises in both spaces. The
   same holds for the AP dilation: if `alpha` maps `k_out` off the grid the template was
   tabulated on, `APDilation` raises. Clamping there is silent and costs 31 per cent on
   the quadrupole at `alpha = (1.05, 0.95)`, so tabulate on `k_dense()` and not on the fit
   window.

5. **The two spaces are one implementation.** `RealSpaceULPT` is the f = 0 view of
   `RedshiftSpaceULPT`: the same assembly forms the convolution-free term on `k_dense()`
   and the convolution term on `k_fast()`, and interpolates both onto the requested
   wavenumbers, so both spaces cost the same regardless of how many of those there are.
   `tests/test_space_parity.py` pins their agreement at f = 0.

6. **`NoWigglePower` is a definition, not a measurement.** Changing its separation
   window moves `P_nw` by up to 2 per cent, against a BAO amplitude of about 6. Fix one
   window and keep it; do not compare results obtained with different ones.

7. **`(b3u, N)` should never be searched numerically.** The chi^2 is exactly quadratic in
   them, so `profile_bias_chi2` and `marginal_bias_chi2` handle them in a 2x2 solve. They
   also absorb errors in the other parameters, so their fitted values are conditional on
   the rest of the model and are not physical measurements.

8. **Bias is passed per call, not stored.** There is no `rebias`, so no aliasing trap: two
   calls with different bias on the same instance are independent. A direct call re-runs
   the assembly (of order 0.2 s); a sweep goes through the basis and `multipoles_fast`
   (microseconds). The internal caches are bounded in count, not in bytes.

9. **Bases are handed out as copies.** Applying a survey window to the basis rows is the
   documented workflow (README, "What ulptkit does not do") and must not reach the
   cache. Keep the `BiasBasis` object when
   you do it: a dict comprehension returns a plain dict, which drops the auto/cross tag,
   and a cross fit against an untagged basis without `shot_design` runs without error
   and returns a wrong `b3u`. After windowing, build the result as a `BiasBasis` with
   `k=` the output grid and pass `k=` to the nuisance helpers; omitting `k=` skips the
   grid check. Window the shot design the same way.

10. **The SPT accessors return the observable multipoles, not the source.** No P_DM
    subtraction enters them; that subtraction belongs to the source correlator. The bias
    convention is the public one (Lagrangian `b1u`), converted internally.

11. **`TemplateModel` and `APDilation` resample in ln k.** Tabulate the basis on a grid
    wide enough that the AP-mapped `k'` never leaves it. `k_dense()` is the grid to
    tabulate on: the convolution-free term is exact there.

12. **The closed-form nuisance helpers take a BASIS, not a model.**
    `profile_bias_chi2(basis, data_vec, cinv, fit_ells, b1u, b2u, *, shot_design=None,
    k=None)`. Passing a `RedshiftSpaceULPT` as the first argument raises a `ValueError`
    that says so. Build the basis with `bias_basis` or `cross_bias_basis` first. The
    real-space `bias_basis` returns a bare `(nmono, nk)` array, which these helpers do
    not take.

13. **`TemplateModel` takes `(plin, f, k_model, ells)` and builds its own basis.** An
    existing `RedshiftSpaceULPT` is not reused, so the basis is paid for again (of order a
    second). Passing a model as `plin` raises a `TypeError` that says so.

14. **Models are not shared across processes; they are rebuilt.** A model pickles as its
    inputs `(P_lin, f, conv_order)` and the receiving process rebuilds it, caches and all,
    at the cost of one model build. Threads
    gain nothing, with one instance or several.
