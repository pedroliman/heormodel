# Changelog

All notable changes to `heormodel` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow
[Semantic Versioning](https://semver.org/).

Each entry links to the pull request that introduced it. Add a line under
`[Unreleased]` in the same PR that makes the change; see
[RELEASING.md](RELEASING.md) for how `[Unreleased]` turns into a release.

## [Unreleased]

### Fixed

- `LifeTable.life_expectancy` returned -10.0 for `hazard_ratio=-1.0` and raised `ZeroDivisionError` for `hazard_ratio=0.0`, and `Beta.from_mean_se` accepted a negative `se` (using `se**2`) and raised `ZeroDivisionError` for `se=0.0`. Both now raise `ValueError`, consistent with `sample_time_to_death`, `Gamma`, and `LogNormal`
  ([#133](https://github.com/pedroliman/heormodel/issues/133)).

- `splice` returned NaN, with a `RuntimeWarning`, when the late curve's survival at the cutpoint underflowed to zero: `splice(exponential(0.2), exponential(1000.0), 4.0).survival(np.array([3., 5.]))` gave `[0.5488, nan]`. The spliced curve is now built on the cumulative hazard scale, `H_early(cutpoint) + H_late(t) - H_late(cutpoint)`, which gives `[0.5488, 0.0]` and is identical to the previous result wherever the old formula was finite
  ([#132](https://github.com/pedroliman/heormodel/issues/132)).

- `MarkovModel` and `MicrosimModel` accepted a zero or negative `cycle_length` and a `discount_rate` outside [0, 1], which gave silently wrong discounting: for a two-state model with 10 cycles and a 3% rate, `cycle_length=1.0` gave a cost of 61.27, `0.0` gave 68.62 (no discounting), and `-1.0` gave 77.48 (discount factor above one). A `discount_rate` typed as a percent (3.0) also ran. `cycle_length` must now be positive and finite, and `discount_rate` must lie between 0 and 1; otherwise a `ValueError` is raised. The `discount_rate` check applies to every engine, including `DESModel`
  ([#131](https://github.com/pedroliman/heormodel/issues/131)).

- `evppi`, `evppi_ranking`, and `evsi_regression` overstated the value of information for groups of many parameters. The default `"spline"` metamodel was an unpenalised least-squares fit, so a group of irrelevant parameters fitted noise: with 1,000 draws, pure-noise groups of 1, 3, 5, and 8 parameters gave EVPPI of 0.006, 0.073, 0.192, and 0.325 against a true value of 0, and 12 noise parameters with 500 draws returned the full EVPI because the fit was exactly determined. The spline basis is now fitted by ridge regression with the penalty chosen by leave-one-out cross-validation, which brings the same cases to 0.002 or less (0.005 for 12 parameters), and a `UserWarning` is issued when the basis has more columns than there are draws. Estimates for informative parameters shrink slightly when the signal is weak relative to the noise, so rankings and sample-size curves in the tutorials change in the lower digits
  ([#130](https://github.com/pedroliman/heormodel/issues/130)).

- Discrete `MicrosimModel` accepted transition probabilities outside [0, 1] when the rows summed to 1, so a row such as `[1.3, -0.3]` never moved anyone, and the continuous clock accepted negative or NaN event times, which ran the clock backwards and returned negative cost and QALYs. Both paths now raise `ValueError`, as `MarkovModel` does. `SeedManager.child_sequence` used the same spawn key as `SeedManager.spawn`, so mixing the two repeated streams; it now has its own key space, which changes the streams it returns for a given seed. `run_psa` with `batch_size=0` raised `ZeroDivisionError` and now raises `ValueError`
  ([#127](https://github.com/pedroliman/heormodel/issues/127)).

- `MarkovModel` multiplied one-time transition rewards by the within-cycle correction weight, so `"half_cycle"` and `"simpson"` changed the total cost of an event such as dying (a cost of 100 on alive to dead over two cycles with `p_die = 0.2` gave 28.0 under `"half_cycle"` instead of 36.0). Transition rewards are now discounted but not reweighted, so they total the expected number of events times the amount under every correction setting; state rewards keep the correction. The module and `CohortSpec` docstrings state the convention
  ([#126](https://github.com/pedroliman/heormodel/issues/126)).

- `sample_params` in `heormodel.survival` drew every parameter from a multivariate normal on the natural scale, so positive-only parameters such as the Weibull `lambda_` and `rho_` could be negative in small samples. Positive-only parameters (Weibull, exponential, log-normal `sigma_`, log-logistic, piecewise exponential) are now sampled on the log scale with the delta-method covariance and exponentiated; location parameters stay on the natural scale, and the docstring states the sampling scale
  ([#121](https://github.com/pedroliman/heormodel/issues/121)).

- `one_way`, `one_at_a_time`, and `grid` in `heormodel.dsa` raised `TypeError` ("Invalid value 0.5 for dtype int64") when the base `Series` had an integer dtype and a swept value was a float. The builders now cast the base to float on entry, as `single_draw` does
  ([#120](https://github.com/pedroliman/heormodel/issues/120)).

- `iteration_key` returned a negative integer iteration label unchanged, and `SeedManager.child_sequence` rejects negative spawn keys, so a draws table indexed by `[-1, 0]` raised an unhelpful "expected non-negative integer" `ValueError` in `run_psa` for a stochastic engine, while the cohort engine accepted it. A negative label is now mapped to a fixed hashed key, as non-numeric labels already are; keys for non-negative labels are unchanged
  ([#119](https://github.com/pedroliman/heormodel/issues/119)).

- `Outcomes` stored its intervention names as strings but left the data index with the original labels, so integer intervention labels passed to `Outcomes.from_tidy` raised `KeyError` in `costs_wide`, `effects_wide`, and `select`, and therefore in `ceac`, `nmb`, and `icer_table`. The constructor now converts the intervention index level to strings
  ([#118](https://github.com/pedroliman/heormodel/issues/118)).

- `MicrosimModel`'s `_state_index` truncated a non-integer float `initial_state`
  with `int()` instead of raising, so `initial_state=1.9` silently started the
  cohort in state index 1 rather than failing. `_state_index` now raises
  `ValueError`, naming the offending value, when a float state index is not
  integer-valued; integer indices, integer-valued floats (`2.0`), and state
  names are unchanged
  ([#115](https://github.com/pedroliman/heormodel/issues/115)).

- `running_means` built its wide matrix for the cost column with
  `Outcomes.costs_wide`, which reindexes to the constructor's iteration order,
  but for any other column, an effect or a disaggregated component, it
  unstacked the column directly and returned `DataFrame.unstack`'s own sort
  order instead, silently, with no error raised. For iterations run in the
  order 5, 1, 3 with quality-adjusted life-years (QALYs) 0.1, 0.2, 0.3, the
  correct running mean is 0.1, 0.15, 0.2; the cost trace used the run order
  and got this right, while the QALY trace resorted to iteration order 1, 3,
  5 first and returned 0.2, 0.25, 0.2 instead. `running_means` now calls
  `Outcomes.effects_wide` for every non-cost column, the same reindexed
  accessor `costs_wide` uses, so the trace follows the actual run order
  regardless of which column is requested
  ([#114](https://github.com/pedroliman/heormodel/issues/114)).

- `evppi`'s `method="spline"` metamodel fit an additive cubic-spline basis,
  one spline per parameter summed by a linear model, with no term for a
  product between grouped parameters. Grouping parameters in `params` is
  meant to value their interaction as well as their marginal effects, so a
  joint net benefit driven by one parameter multiplying another, a relative
  risk applied to a baseline probability, fitted as if the parameters acted
  independently and understated the joint expected value of partial perfect
  information (EVPPI), silently and with no warning: a synthetic case with a
  pure interaction and no additive main effects returned 0.0195 against the
  0.317 that `method="gp"` and the expected value of perfect information
  (EVPI) upper bound agree on, a 94% understatement.
  `heormodel.voi._metamodel` now builds a tensor-product spline basis when
  more than one parameter is grouped: alongside each parameter's own spline
  basis, it adds the pairwise products of every two parameters' bases, so
  the linear model can represent their interaction. On the case above,
  `method="spline"` now returns 0.317, matching `method="gp"` and the EVPI
  upper bound. A single grouped parameter has no pair to interact with, so
  its fitted values, and every existing single-parameter EVPPI and expected
  value of sample information (EVSI) result, are unchanged
  ([#106](https://github.com/pedroliman/heormodel/issues/106)).

- `Outcomes.__init__` derived the canonical iteration index by unstacking the
  cost column, and `DataFrame.unstack` always sorts the level it unstacks, so
  `Outcomes.iterations`, `n_iterations`, `costs_wide`, and `effects_wide` came
  back ordered ascending by iteration regardless of the order the
  constructor's input rows were in. This broke `run_psa`'s contract that a
  returned outcomes' iteration index equals the parameter draw index in the
  same order: any `draws` table not already sorted ascending, such as one
  `read_draws` built from an unsorted subject identifier column, raised
  `Model violated the output contract: outcome iteration index does not
  match the parameter draw index` even though the model function was
  correct. It also broke the row-by-row alignment that `evppi` and
  `evsi_regression` rely on between the parameter draws (or study summaries)
  and `costs_wide`/`effects_wide`, silently mismatching rows for a
  non-ascending iteration index. `Outcomes` now takes the iteration order
  from the first intervention's own rows, and `costs_wide`/`effects_wide`
  follow the same order; an outcomes table with an already-ascending or
  `RangeIndex` iteration index, the common case, is unaffected
  ([#107](https://github.com/pedroliman/heormodel/issues/107)).

- `Dirichlet.__post_init__` checked that `names` matched the concentration
  count but not that its entries were unique. A copy-paste typo in a longer
  transition-probability vector's names, such as `("stay", "stay", "die")`,
  passed construction and silently produced two identically named columns in
  the sampled draw matrix (`p[stay]`, `p[stay]`, `p[die]`); indexing that
  column name then returned a `DataFrame` instead of a `Series`, far from the
  actual mistake. Constructing a `Dirichlet` with duplicate `names` now
  raises `ValueError` naming the duplicated label. `names=None` and unique
  names are unaffected
  ([#102](https://github.com/pedroliman/heormodel/issues/102)).

- `MarkovModel._transition_reward` did not validate the shape of
  `transition_cost` or `transition_effect`; it multiplied the raw array
  against the transition flow, so a per-state vector of shape `(n_states,)`,
  the same shape as `state_cost`, broadcast silently across the flow matrix
  instead of raising. Its sibling, `_state_reward`, already caught this class
  of mistake. `_transition_reward` now validates the same way, raising
  `ValueError` naming the expected and received shapes for anything other
  than `(n_states, n_states)` or `(n_cycles, n_states, n_states)`. Correctly
  shaped transition-attached rewards, constant or per-cycle, the "cost of
  dying" pattern used in the package's Sick-Sicker replications, are
  unaffected ([#101](https://github.com/pedroliman/heormodel/issues/101)).

- `MarkovModel` checked only that a resolved `initial_state` summed to 1, not
  that each entry lay in `[0, 1]`. A data-derived starting distribution with a
  sign or rounding error, such as `[-0.5, 1.5]`, passed construction and
  propagated into negative occupancy, negative cost, and negative
  quality-adjusted life-years with no exception anywhere in the run. Building
  `MarkovModel` now raises `ValueError`, naming the offending state and its
  value, when `initial_state` (given as a state name, an array, or a mapping)
  resolves to an entry outside `[0, 1]` beyond the same tolerance `_trace`
  already uses for transition probabilities. A valid initial state is
  unaffected ([#100](https://github.com/pedroliman/heormodel/issues/100)).

- `iteration_key` truncated a non-integer float `iteration` label instead of
  raising, so two distinct labels sharing an integer part, `12.1` and `12.9`,
  both keyed to `12` and received the identical random stream in
  `MicrosimModel` and `DESModel`, silently correlating draws meant to be
  independent. This only affected a user-supplied float `iteration` column
  reaching `run_psa` (for example via `heormodel.params.read_draws`); the
  built-in draw-matrix constructors all produce integer `RangeIndex`es and
  were unaffected. `iteration_key` now raises `ValueError`, naming the
  offending label, when a float label is not integer-valued; integer-valued
  floats (`12.0`), integer labels, and non-numeric labels (still hashed) are
  unchanged ([#97](https://github.com/pedroliman/heormodel/issues/97)).

- `gen_wcc`'s docstring called the `"simpson"` weights "Simpson's 1/3 rule"
  without qualification. They are not: the textbook rule's weights sum to
  `n_cycles`, so a constant reward stream integrates exactly, while
  `"simpson"`'s weights sum to less than `n_cycles` and swap the textbook
  rule's interior 2/3 and 4/3 coefficients. `gen_wcc` now documents that
  `"simpson"` reproduces one specific published replication's convention,
  not the textbook rule, and states the resulting underestimate on a
  constant reward stream: 933.33 instead of 1000 for a cost of 100 per
  cycle over 10 cycles with no discounting, against `"half_cycle"`.
  `MarkovModel` and `MicrosimModel.discrete` now each document their own
  `cycle_correction` default (`"simpson"` and `"half_cycle"` respectively)
  and note that the other engine's default differs, so building both from
  the same rates does not silently diverge. `gen_wcc`'s numeric weights are
  unchanged; the pinned Sick-Sicker replication in `tests/test_markov.py`
  still passes ([#96](https://github.com/pedroliman/heormodel/issues/96)).

### Added

- Survival analysis bridge, phase 1 (roadmap item 18): `examples/survival_bridge.py`
  turns a fitted parametric survival curve into engine inputs, sampled event times
  for `MicrosimModel.continuous` and per-cycle death probabilities for
  `MarkovModel`, and carries fitted-parameter uncertainty onto the iteration index.
  Bespoke Weibull helpers (survival, hazard, inverse-transform sampling, per-cycle
  transition probabilities, maximum-likelihood fitting, and asymptotic parameter
  sampling) reproduce the reference table (undiscounted life expectancy 5.64394,
  discounted 4.92709, quality-adjusted 4.18803) and pass a parameter recovery
  exercise: as the simulated sample grows the fit converges to shape 1.2 and scale
  6.0 and both the fitted-model and probabilistic discounted life expectancies
  converge to 4.92709. A website tutorial and closed-form and convergence tests ship
  with it. Items 19 and 20 reuse these helpers before any of it becomes a public
  module ([#58](https://github.com/pedroliman/heormodel/issues/58)).

### Fixed

- `state_occupancy` silently dropped any `(intervention, iteration)` pair
  with no rows in `events`, e.g. an iteration in which nobody transitioned
  during the horizon. It now takes two required keyword-only arguments,
  `interventions` and `iterations`, naming the full set the caller ran; a
  pair with no events appears in the result, entirely in `initial_state` at
  every requested time, instead of being silently omitted. Every call site
  in the package's examples and tutorials is updated to pass both
  ([#93](https://github.com/pedroliman/heormodel/issues/93)).

- `run_psa`'s default batch count now scales with `joblib.effective_n_jobs`
  instead of a fixed 4 batches. Previously `_split_batches` computed
  `abs(n_jobs) * 4`, so the default `n_jobs=-1` always produced 4 batches
  regardless of the machine's core count; on a machine with more than 4
  cores, most `joblib.Parallel` workers received no batch and stayed idle
  for the whole run ([#92](https://github.com/pedroliman/heormodel/issues/92)).

- A stray, unmatched closing code fence at the end of `docs/tutorials/microsim.qmd`
  opened a never-closed code block that swallowed Quarto's hidden navigation
  markup, so the rendered microsimulation tutorial showed that markup as raw
  text at the bottom of the page
  ([#76](https://github.com/pedroliman/heormodel/issues/76)).

- The site-wide social preview image resolved to a 404 on every tutorial
  page: `docs/_quarto.yml` used a document-relative `image` path, which
  Quarto resolves against each page's own directory rather than the project
  root, so pages under `tutorials/` picked up an extra `tutorials/` segment.
  Switched to a project-relative path
  ([#74](https://github.com/pedroliman/heormodel/issues/74)).

### Added

- 95% uncertainty intervals in the incremental cost-effectiveness ratio (ICER)
  table. When `icer_table` receives a probabilistic `Outcomes` with more than
  one iteration, each of `cost`, `effect`, `inc_cost`, `inc_effect`, and `icer`
  gains `_lo`/`_hi` interval columns; the level is set by `interval=` (default
  0.95) and `interval=None` omits them. Dominance and the frontier are settled
  once on the mean costs and effects, and the incremental measures, which are
  differences between interventions, are formed within each parameter draw in a
  paired way before being summarized by percentiles. Incremental cost and effect
  are now shown for every intervention against its comparator, the cheapest
  frontier intervention still above it in cost, so a dominated intervention
  carries the negative incremental effect or excess cost that marks it; the ICER
  stays a frontier quantity, blank for dominated interventions. `heormodel.report`
  gains `format_icer_table`, which renders that table for reading, with each
  estimate rounded and written as `point (low, high)`
  ([#81](https://github.com/pedroliman/heormodel/issues/81)).

- Search-engine metadata across the documentation website: a site-wide meta
  description, Open Graph and Twitter card tags with a preview image, a
  `robots.txt` that points to the generated sitemap, `WebSite` and
  `SoftwareSourceCode` structured data, a keyword-rich home-page title with a
  lead paragraph describing the package, and `keywords` on the main tutorials
  covering the cost-effectiveness and value-of-information terms readers search
  for. An `llms.txt` file gives answer engines and language models a curated map
  of the site, and `robots.txt` names the major answer-engine and language-model
  crawlers as welcome
  ([#72](https://github.com/pedroliman/heormodel/issues/72)).

- Three calibration tutorials and example scripts that, with the surrogate
  tutorial, form a sequence on one shared three-state Markov model and one
  observed survey, so the posteriors are comparable across methods:
  `examples/calibrate_abc.py` (approximate Bayesian computation on the model),
  `examples/calibrate_sbi.py` (neural posterior estimation on the model), and
  `examples/calibrate_microsim.py` (a stochastic microsimulation whose replicate
  noise a Gaussian process surrogate carries into a posterior that is wider than
  the deterministic one and narrows as the simulated population grows)
  ([#66](https://github.com/pedroliman/heormodel/issues/66)).

### Changed

- The documentation website's theme (`docs/theme.scss`) now uses Source
  Serif 4 for body text and headings, JetBrains Mono for code, a slate-blue
  accent (`#2C5F7C`), and a warm off-white background, with both fonts
  self-hosted under the SIL Open Font License. A wide output table or a
  computed figure now stays inside the content column instead of
  overflowing into the page margin
  ([#86](https://github.com/pedroliman/heormodel/issues/86)).

- `plot_ce_plane` now draws each intervention's iterations as nested
  highest-density regions, the 50%, 80% and 95% regions of the cloud, rather
  than a scatter of points, which reads the spread more clearly once there are
  many iterations. An intervention with too few iterations falls back to a
  scatter, and `kind="scatter"` restores a point per iteration
  ([#73](https://github.com/pedroliman/heormodel/pull/73)).

- The documentation website renders its plots in the Poppins font at a higher
  figure resolution. The font is installed by the documentation workflow and
  styles the built site only, so it is not added to the installed package
  ([#73](https://github.com/pedroliman/heormodel/pull/73)).

- The documentation website now uses a top navigation bar with a contextual
  sidebar per section, the tutorials are grouped into an ordered learning path
  (getting started, model engines, sensitivity and value of information,
  calibration, replications) with prerequisites first, and a new tutorials
  landing page (`docs/tutorials/index.qmd`) shows a card grid per group. The
  home page keeps the runnable quickstart with a title banner and a card grid,
  and a `docs/theme.scss` layer adds one accent color and typography polish over
  the flatly and darkly themes. The engine concept page moved out of the website
  to `devdocs/engines.md`
  ([#70](https://github.com/pedroliman/heormodel/issues/70)).

- The surrogate-accelerated calibration tutorial now runs both approximate
  Bayesian computation and neural posterior estimation against the same Gaussian
  process surrogate and matches them to a direct calibration, a like-for-like
  comparison that replaces pairing one method with the surrogate and the other
  with the model. The calibration target is a binomial survey of 1,000 people
  rather than an added measurement error, so the sampling error in the data and
  the noise in the model are represented separately
  ([#66](https://github.com/pedroliman/heormodel/issues/66)).

### Added

- Survival analysis bridge, phase 2 (roadmap item 18): the bespoke phase-1 helpers
  are promoted to `heormodel.survival`, a new optional-dependency extra
  (`heormodel[survival]`). `SurvivalCurve` wraps a cumulative hazard function; the
  three families `exponential`, `weibull`, and `gompertz` build one from
  distribution parameters, and `from_lifelines` builds one from a fitted `lifelines`
  model, duck-typed against the fitted model's public interface so
  `heormodel.survival` imports cleanly whether or not `lifelines` is installed.
  `sample_params` draws parameter sets from a fit's asymptotic covariance onto the
  canonical `iteration` index. The curve algebra `apply_hazard_ratio`,
  `apply_acceleration_factor`, `mix`, and `splice` each build a new `SurvivalCurve`
  from one or more existing curves, and `to_transition_matrix` converts one curve,
  or several cause-specific curves for competing risks, into the per-cycle
  transition array `MarkovModel` consumes; `SurvivalCurve.sample_time` is the
  matching entry point for `MicrosimModel.continuous`. `examples/survival_models.py`
  reproduces every phase-1 number through the new public interface, this time
  fitting with `lifelines` in place of the phase-1 hand-rolled maximum-likelihood
  fit, and a website tutorial replaces the phase-1 one, which stays under
  Replications as a validation exhibit
  ([#60](https://github.com/pedroliman/heormodel/issues/60)).

## [0.7.4] - 2026-07-18

### Added

- Surrogate-accelerated calibration tutorial and `examples/surrogate_calibration.py`:
  train a Gaussian process surrogate of a three-state Markov model on a 60-point
  Latin hypercube design, then calibrate two transition probabilities with neural
  posterior estimation from the `sbi` package using the surrogate as the simulator.
  The posterior matches an `abc_calibrate` reference run to within about 0.001 on
  every parameter mean and standard deviation, at more than a hundred times fewer
  model runs (60 versus several thousand). Adds a `surrogate` optional dependency
  extra for `sbi` ([#61](https://github.com/pedroliman/heormodel/issues/61)).

## [0.7.3] - 2026-07-12

### Changed

- Releases publish to PyPI from `.github/workflows/release.yml` directly: the
  separate `tag-release.yml` workflow is folded into `release.yml`, so the
  publish job's PyPI trusted-publisher identity is always `release.yml`
  regardless of which job triggered it, fixing the `invalid-publisher`
  failure `v0.7.2`'s publish hit. The tag and GitHub release are also now
  attributed to the repository owner instead of `github-actions[bot]`
  ([#54](https://github.com/pedroliman/heormodel/issues/54)).

## [0.7.2] - 2026-07-12

### Added

- An "Open in Colab" badge on every tutorial with executable code, backed by a
  runnable notebook under `docs/_notebooks/` that `docs/build_colab_notebooks.py`
  generates from the tutorial. Each notebook opens with a setup cell that installs
  `heormodel` from PyPI; the discrete-event simulation replication also clones the
  repository for the model code and mortality table it reads
  ([#45](https://github.com/pedroliman/heormodel/issues/45)).
- An "Open in Colab" badge on the Quickstart section of the homepage, with a
  sentence pointing readers to it as the way to run any tutorial in Google
  Colab without installing anything locally
  ([#49](https://github.com/pedroliman/heormodel/issues/49)).
- `MarkovModel.trace(params, intervention)` returns the cohort occupancy trace
  (a `cycle` column and one occupancy column per state), the public parallel to
  `ODEModel.trajectory`, for inspecting and validating a cohort model
  ([#43](https://github.com/pedroliman/heormodel/issues/43)).

### Fixed

- The Colab badge on every tutorial page no longer shows a stray "Open In
  Colab" caption underneath it. Pandoc turned the markdown image link into a
  `<figure>` with the alt text as caption when it was the sole content of a
  paragraph; the badge now renders as raw HTML instead
  ([#49](https://github.com/pedroliman/heormodel/issues/49)).

## [0.7.1] - 2026-07-11

### Added

- `.zenodo.json` and `CITATION.cff` so every GitHub release archives to
  Zenodo with a DOI once the one-time Zenodo integration is enabled; see
  [RELEASING.md](RELEASING.md#zenodo-archive) ([#39](https://github.com/pedroliman/heormodel/issues/39)).

## [0.7.0] - 2026-07-11

### Changed

- Renamed the package's arm vocabulary to PICOTS terms (Population,
  Intervention, Comparator, Outcomes, Timing, Setting): `Strategy` is now
  `Intervention` everywhere (the `interventions=` constructor argument, the
  `intervention` outcome index level, `Outcomes.interventions`, and every
  model-function callback's second argument), and `Strategy.overrides` is now
  `Intervention.decision_levers`. `Intervention` gained an `is_comparator`
  flag: at most one intervention in a sequence may set it, and
  `heormodel.models._interventions.comparator_of` reads it back. Every
  engine resolves the flag at construction and carries the comparator name on
  the `Outcomes` it returns (`Outcomes.comparator`); `heormodel.cea.ce_plane`
  and `heormodel.report.plot_ce_plane` fall back to it, then to the first
  intervention, when their own `comparator` argument is omitted. No
  deprecated aliases: every call site must switch to the new names.

### Added

- Ordinary differential equation engine ([#33](https://github.com/pedroliman/heormodel/issues/33)):
  `heormodel.models.ODEModel` integrates a user-supplied system of ordinary
  differential equations over population compartments and returns the standard
  `Outcomes` structure, for transmission models where a force of infection
  couples the compartments non-linearly. `ODESpec` carries one intervention's
  right-hand side, initial compartment sizes, per-compartment cost and effect
  rates, and an optional flow-event channel for one-time costs attached to a
  rate of movement (a dose administered, an infection treated). The engine
  augments the system with two accumulator equations and integrates the
  discounted reward flows with `scipy.integrate.solve_ivp`, reusing
  `heormodel.models._accrual` for discounting; it is deterministic, so it
  satisfies `ModelEngine` with no random streams. `ODEModel.trajectory` returns
  compartment occupancy over time for inspection and plotting.
  `examples/seir_vaccination.py` and a website tutorial run a
  susceptible-exposed-infectious-recovered vaccination cost-effectiveness
  analysis end to end: the program nearly eliminates the modelled epidemic and
  buys quality-adjusted life-years at an incremental cost-effectiveness ratio
  around 3,200, and the expected value of perfect information at a 50,000
  threshold is driven almost entirely by the basic reproduction number. A
  stochastic compartmental counterpart is planned in
  [`devdocs/roadmap/16-stochastic-compartmental-engine.md`](https://github.com/pedroliman/heormodel/blob/main/devdocs/roadmap/16-stochastic-compartmental-engine.md).
- Continuous-time Sick-Sicker replication (roadmap item 13):
  `examples/mdm_des/` (a folder of building blocks composed by `run.py`) and a
  website tutorial reproduce the published figures of the discrete-event
  simulation tutorial of Lopez-Mendez, Goldhaber-Fiebert, and Alarid-Escudero
  (Medical Decision Making 2026;46(5):533-548) on the continuous clock of
  `MicrosimModel`, with the base case, epidemiological outcomes, and a 1,000-set
  probabilistic analysis with acceptability, expected loss, and EVPI curves. It
  matches the companion code on the two points that move the numbers: each
  one-time transition amount (onset cost, onset disutility, cost of dying)
  accrues over the sojourn that ends in it (reconstructed from the event
  history), and six parameters the companion draws but never reads are held at
  their base case. Three framework additions carry it:
  `heormodel.models.LifeTable` samples time to death from piecewise-constant
  age-specific mortality rates by exact cumulative-hazard inversion under a
  hazard ratio; `MicrosimModel` returns the event history via
  `evaluate(trace="events")` on either clock, which `heormodel.models.state_occupancy`
  turns into state occupancy over time; and `heormodel.cea.expected_loss` with
  `heormodel.report.plot_expected_loss` adds expected loss curves whose minimum
  equals EVPI. A test cross-validates the replication's all-exponential variant,
  including the sojourn-accrued transition amounts, against the continuous-time
  Markov chain closed form ([#27](https://github.com/pedroliman/heormodel/pull/27)).

- `MicrosimModel` callbacks renamed for clarity: `hazards` is now `event_times`,
  `transition` is now `transition_probabilities`, and `payoffs` is now
  `state_costs_and_utilities`, each named for what the caller supplies
  ([#27](https://github.com/pedroliman/heormodel/pull/27)).

- Value-of-information tutorial: `examples/voi_tutorial.py` and a website tutorial
  run EVPI, EVPPI, and EVSI end to end on the Gaussian linear decision model that
  anchors the regression VoI literature (Strong, Oakley & Brennan, 2014; Strong,
  Oakley, Brennan & Breeze, 2015), framed as a two-intervention cost-effectiveness
  decision at 30,000 per QALY. Its incremental net benefit is Normal, so EVPI,
  per-parameter EVPPI, and the EVSI of a proposed effect study have closed forms
  via the unit normal loss integral. Every estimate lands within about one percent
  of its closed form at 100,000 iterations, and a test asserts the EVPI, the EVPPI
  ranking, and the EVSI against those closed forms as a second published reference
  point ([#20](https://github.com/pedroliman/heormodel/pull/20)).

- Markov vs microsimulation cross-validation: `examples/markov_vs_microsim.py` and
  a website tutorial build one Sick-Sicker-style model twice, as a `MarkovModel`
  cohort trace and a `MicrosimModel` individual simulation from the same rates.
  The homogeneous microsimulation mean converges to the cohort trace within a
  fraction of a percent at 40,000 individuals, cross-validating the two engines.
  A mean-1 frailty on the progression and mortality hazards then raises the
  microsimulation QALYs about 8% above the cohort on unchanged mean rates, the
  risk heterogeneity a cohort averages away, with duration-dependent mortality as
  a short second example. A test asserts both the convergence and the divergence
  ([#18](https://github.com/pedroliman/heormodel/pull/18)).
- Parameter inputs from data in `heormodel.params`: `single_draw` wraps one named
  set of point values as a one-row draw matrix (iteration 0) for a base-case
  run, and `ParameterSet.at_means` is the same call on a distribution set's
  analytic means. `read_draws` validates a CSV path or DataFrame as a draw
  matrix, honouring an explicit `iteration` column and rejecting non-numeric
  columns. `resample_posterior` resamples a weighted parameter table into an
  unweighted draw matrix by drawing whole rows with replacement in proportion
  to the weights, so joint correlation survives. Each result flows through
  `run_psa` unchanged. `examples/parameter_inputs.py` and the parameter-inputs
  tutorial run all three end to end
  ([#13](https://github.com/pedroliman/heormodel/pull/13)).
- Deterministic sensitivity analysis: `heormodel.dsa` builds scenario designs that
  run through `run_psa` unchanged. `one_way` sweeps a single parameter,
  `one_at_a_time` sweeps each parameter in turn (the tornado design), and `grid`
  takes the full factorial of several parameters (the heatmap design). Each
  returns a `(design, descriptor)` pair: the design is a draw matrix of
  scenarios, the descriptor a tidy table naming what each scenario varied.
  `heormodel.report.tornado_data` now reads a one-way or one-at-a-time DSA result as
  well as a PSA, and `heatmap_data` reshapes a two-parameter grid into a matrix.
  `examples/dsa.py` and a website tutorial run all three forms on the
  Sick-Sicker model ([#14](https://github.com/pedroliman/heormodel/pull/14)).

### Changed

- Documentation narrative order: the tutorials now climb from the analysis
  layer to the most detailed engine. The sequence is bring your own outputs,
  the Markov cohort model, the microsimulation engine, Markov vs
  microsimulation models, discrete-event simulation, the full pipeline, and the
  calibration workflow. The Markov cohort tutorial moves from Replications into
  Tutorials; the time-dependent cohort and microsimulation replications stay
  under Replications as validation exhibits. Each tutorial's forward link,
  `get-started.qmd`, and the README follow the same order
  ([#19](https://github.com/pedroliman/heormodel/pull/19)).
- `run_psa` runs in parallel over all cores by default (`n_jobs=-1`). Pass
  `sequential=True` for an in-process run (the readable off switch for
  debugging and reproducibility checks), or `n_jobs` for an explicit worker
  count; a run with one iteration or one available core falls back to
  sequential. The numbers are identical whichever way the run is split,
  because each iteration is seeded by its index. A `progress` argument shows a
  completed-count and time-remaining readout on `stderr` as experiments
  finish, driven by the mean throughput of finished work; it is on when
  `stderr` is a terminal and quiet otherwise, so CI logs and docs builds stay
  silent unless `progress=True` is explicit
  ([#15](https://github.com/pedroliman/heormodel/pull/15)).

### Changed

- The `Intervention` value object, and one canonical spelling for interventions
  ([#28](https://github.com/pedroliman/heormodel/issues/28)). `interventions=` now
  accepts a sequence of names or `Intervention(name, decision_levers={})` objects
  everywhere; a bare string is shorthand for a decision-lever-free intervention.
  The name-to-decision-levers mapping form is removed, so there is exactly one
  canonical spelling plus the string shorthand. The microsimulation examples and
  tutorials now branch on the intervention name for the treatment arm instead of
  encoding it as an `{"on_treatment": 1.0}` pseudo-parameter, which kept a float
  flag out of the `ParameterSet` where `evppi_ranking` and the deterministic
  sensitivity builders could not see it. Decision levers stay for genuine numeric
  scenario knobs such as a discrete-event server count. `Timeline` and
  `Population` value objects are deferred until a new engine lands (noted in
  `devdocs/architecture.md`).

- The runner owns execution, a clean break with no aliases
  ([#28](https://github.com/pedroliman/heormodel/issues/28)). Seeding and the
  event side channel move out of the engines and into `run_psa`:
  - Stochastic engines (`MicrosimModel`, `DESModel`) no longer take
    `seed_manager` at construction, and `evaluate(draws)` no longer takes a
    `trace` flag. `evaluate(draws)` returns `Outcomes` only, matching the
    `ModelEngine` protocol, so the `# type: ignore` the discrete-event example
    needed is gone.
  - `run_psa` gains `seed` and `collect` and returns a `RunResult` with
    `outcomes`, `events`, and `individuals` fields (unset fields are `None`).
    Read the panel with `run_psa(model, draws, seed=...).outcomes`. `RunResult`
    is deliberately not iterable, so it cannot be mistaken for the old
    `(outcomes, trace)` tuple. `collect="events"` gathers the state-change or
    resource history and `collect="individuals"` the per-individual accruals,
    working identically for every engine and in parallel.
  - `run_psa` builds the per-iteration streams from `seed` and hands them to a
    stochastic engine through the wider `StochasticEngine` protocol
    (`evaluate_streamed(draws, streams=..., collect=...) -> EngineResult`);
    deterministic engines keep the plain `ModelEngine` shape and ignore seeding.
    Because streams stay keyed by iteration index, outcomes and the collected
    log are invariant to `batch_size` and `n_jobs`. `SeedManager` stays public
    (it is the record `capture_run` stores) but is no longer a constructor
    argument. Stream derivation reproduces the previous numbers exactly, so the
    replication gallery is unchanged.

- One vocabulary across the engines, a clean break with no aliases
  ([#28](https://github.com/pedroliman/heormodel/issues/28)). Every engine now
  spells a shared concept the same way:
  - `MarkovModel`: `model_fn` is now `transitions_and_rewards`, `start` is now
    `initial_state`, and `half_cycle_correction` is now `cycle_correction` (its
    `"half-cycle"` option is now `"half_cycle"`).
  - `MicrosimModel` no longer takes a `clock` argument. Build the two kernels
    through `MicrosimModel.discrete(...)` and `MicrosimModel.continuous(...)`;
    each constructor carries only its kernel's parameters, so a parameter that
    belongs to the other clock is a `TypeError` at the call site. The discrete
    clock takes `n_cycles` (was `horizon`) and per-cycle `state_rewards` (was
    `state_costs_and_utilities`); the continuous clock takes `horizon` and
    per-year `state_reward_rates`. `half_cycle_correction=True` is now
    `cycle_correction="half_cycle"`, sharing the string with `MarkovModel`.
  - `DESModel`: `entities` is now `population` and `n_entities` is now
    `n_individuals`, matching `MicrosimModel`.
  - Every engine accepts `interventions` as either a sequence of names or a
    name-to-decision-levers mapping, and every user-supplied model function receives
    the intervention name. Microsimulation callbacks gain it as their second
    argument: `transition_probabilities(params, intervention, state, attrs, rng)`,
    `state_rewards(params, intervention, state, attrs)`, and
    `event_times(params, intervention, state, attrs, rng)`.
  - A discrete-event `process` reads the run's horizon back as `toolkit.horizon`
    instead of duplicating it as a module constant.
  The replication examples reproduce their published numbers unchanged, since
  nothing numeric changed.

### Fixed

- `heormodel.__version__` reported `0.0.0` on every install because the package
  read its version from `version("heval")`, the pre-rename distribution name.
  It now reads `version("heormodel")`. The stale `heval` name is also gone from
  every module docstring, cross-reference, and error message in `src/`, so the
  optional-dependency hints now point at `heormodel[des]` and
  `heormodel[calibration]` ([#28](https://github.com/pedroliman/heormodel/issues/28)).

## [0.6.0] - 2026-07-05

### Changed

- Resonant engine names and clearer parameters (breaking, no aliases). The
  engines are now `MarkovModel` (was `MarkovCohortEngine`), `MicrosimModel`
  (folds `DiscreteTimeMicrosimEngine` and `ContinuousTimeMicrosimEngine` into
  one class with a `clock` argument, `"discrete"` by default, `"continuous"`
  for the competing-hazards path), and `DESModel` (was `DESEngine`). The Markov
  structure callback is `model_fn` in place of `build`. Every engine takes one
  `discount_rate` (annual, default `0.03`, applied to costs and effects) in
  place of `discount_cost` and `discount_effect`; `cycle_length` scales the
  annual clock. The pre-0.6 names are removed outright rather than deprecated
  ([#11](https://github.com/pedroliman/heormodel/pull/11)).

## [0.5.0] - 2026-07-05

### Added

- Cohort state-transition engine: `MarkovCohortEngine` sweeps a cohort trace
  across PSA iterations and emits `Outcomes`. Transitions may be one matrix or a
  per-cycle array (age-varying rates); rewards accrue per state and, optionally,
  per transition (a one-time cost of dying or disutility of onset). Supports
  Simpson's 1/3, half-cycle, or no within-cycle correction, reusing
  `heormodel.models._accrual` for discounting. `CohortSpec` carries one intervention's
  matrices, and `gen_wcc` builds the correction weights
  ([#9](https://github.com/pedroliman/heormodel/pull/9)).
- `duration_groups` on `DiscreteTimeMicrosimEngine`: a per-individual counter of
  consecutive cycles spent in a set of states, so a sojourn that progresses
  (Sick to Sicker) keeps counting where `time_in_state` would reset
  ([#9](https://github.com/pedroliman/heormodel/pull/9)).
- Three replications of published Sick-Sicker cost-effectiveness tutorials, each
  matching the source's deterministic results, with runnable scripts and website
  tutorials: cohort state-transition (`examples/mdm_cohort.py`), time-dependent
  cohort with age-varying mortality (`examples/mdm_cohort_timedep.py`), and
  microsimulation (`examples/mdm_microsim.py`). A replication gallery page
  collects them with citations ([#9](https://github.com/pedroliman/heormodel/pull/9)).

## [0.4.0] - 2026-07-04

### Added

- Discrete-event simulation engine: `DESEngine` wraps SimPy. The environment,
  process functions, and resources stay the user's own code; the engine adds a
  per-entity toolkit for discounted cost and utility accrual, per-iteration
  seeding from a `SeedManager` so results do not depend on `n_jobs`, and an
  optional event log. It reuses `heormodel.models._accrual` and uses common random
  numbers across interventions by default, staying coherent with the
  microsimulation engines ([#8](https://github.com/pedroliman/heormodel/pull/8)).
- `heormodel.models.queue_waits`: derive per-request waiting times from a `DESEngine`
  trace, so queueing reports come from the event log rather than engine
  internals ([#8](https://github.com/pedroliman/heormodel/pull/8)).
- `simpy` as an optional dependency behind the `des` extra
  (`uv pip install 'heormodel[des]'`) ([#8](https://github.com/pedroliman/heormodel/pull/8)).
- Discrete-event example (`examples/des.py`) and website tutorial, validated
  against an M/M/1 queue and the exponential cohort solution
  ([#8](https://github.com/pedroliman/heormodel/pull/8)).

## [0.3.0] - 2026-07-04

### Added

- Microsimulation engines: `DiscreteTimeMicrosimEngine` advances an
  individual-level population on a cycle grid with history-dependent
  transitions and heterogeneity, and `ContinuousTimeMicrosimEngine` races
  competing time-to-event samplers between events. Both emit the standard
  `Outcomes` schema, seed each iteration from a `SeedManager` so results do not
  depend on `n_jobs`, and use common random numbers across interventions by
  default ([#7](https://github.com/pedroliman/heormodel/pull/7)).
- `heormodel.models._accrual`: shared cost and utility accrual, discounting, and
  aggregation to `Outcomes`, used by both engines and reserved for the
  discrete-event engine ([#7](https://github.com/pedroliman/heormodel/pull/7)).
- `SeedManager.child_sequence` returns a per-key seed sequence, so
  iteration-indexed streams stay identical however a run is chunked across
  workers ([#7](https://github.com/pedroliman/heormodel/pull/7)).
- Microsimulation example (`examples/microsim.py`) and website tutorial,
  validated against the closed-form cohort solution it mirrors
  ([#7](https://github.com/pedroliman/heormodel/pull/7)).

## [0.2.0] - 2026-07-04

### Added

- Documentation website built with Quarto and quartodoc, published to GitHub
  Pages from CI on every merge to `main`: executed tutorials, concept pages, a
  generated API reference, the roadmap, and this changelog
  ([#3](https://github.com/pedroliman/heormodel/pull/3)).
- `heormodel.params.mix_draws` combines draw matrices from different sources
  (a calibrated posterior and literature draws) into one PSA matrix,
  resampling whole rows so joint correlation survives and sources stay
  independent ([#5](https://github.com/pedroliman/heormodel/pull/5)).
- `capture_run` records a `draw_sources` map, so the run report shows where
  each parameter's draws came from
  ([#5](https://github.com/pedroliman/heormodel/pull/5)).
- Calibration workflow example (`examples/calibration_workflow.py`) and
  website tutorial: calibrate a natural-history model's rates, mix them with
  literature parameters, and run CEA and VoI on the result
  ([#5](https://github.com/pedroliman/heormodel/pull/5)).

### Changed

- Docstring cross-references use plain backticks instead of Sphinx roles, so
  they render cleanly on the website and in `help()`
  ([#3](https://github.com/pedroliman/heormodel/pull/3)).
- Distribution spec strings format floats at 6 significant digits, so
  provenance records and run reports stay readable
  ([#3](https://github.com/pedroliman/heormodel/pull/3)).
- `RunRecord.model_card()` renamed to `to_markdown()`, titled "Run report":
  "model card" is ML documentation jargon, not a HEOR term
  ([#6](https://github.com/pedroliman/heormodel/pull/6)).

## [0.1.0] - 2026-07-04

Initial release: parameter sampling (`heormodel.params`), the `Outcomes` schema
and `ModelEngine` protocol (`heormodel.models`), the PSA run loop and
bring-your-own-outputs ingestion (`heormodel.run`), cost-effectiveness analysis
(`heormodel.cea`), value-of-information analysis (`heormodel.voi`), optional ABC
calibration (`heormodel.calibrate`), and reporting plots (`heormodel.report`).

[Unreleased]: https://github.com/pedroliman/heormodel/compare/v0.7.4...HEAD
[0.7.4]: https://github.com/pedroliman/heormodel/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/pedroliman/heormodel/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/pedroliman/heormodel/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/pedroliman/heormodel/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/pedroliman/heormodel/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/pedroliman/heormodel/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/pedroliman/heormodel/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/pedroliman/heormodel/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/pedroliman/heormodel/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/pedroliman/heormodel/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/pedroliman/heormodel/releases/tag/v0.1.0
