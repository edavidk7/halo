# lensenv: agentic strong-lens modeling environment

An RL environment and eval in which an agent models a galaxy-scale strong gravitational lens the way a working
astrophysicist does: look at the data, start simple, read the residuals, add complexity only when the data ask
for it, stop when the model is adequate. The agent acts through a JSON DSL that drives a JAX lens-modeling stack,
and its final submission is scored against the hidden truth. The policy to train is Inkling 2 Small via Tinker;
observations carry PNGs.

## Status

As of 10 December 2026, level 1 runs end to end and Claude Opus 5.5 has played all 12 of its evaluation episodes.
The real-telescope evaluation needs a fix before its scores count. No model has been trained on the environment.

### What is done

- The environment: three levels, eight categories of modeling decision (A to H), the `fit`, `compare` and `submit`
  tools, budgets and scoring. It runs on a Colab T4 through `colab/`.
- The simulator, with a salt held only on the runner, so a player with this code cannot recompute an answer.
- Light amplitudes solved by weighted least squares at every step. Fits with a shapelet source now reach the
  likelihood of the true model on the six clumpy systems I tested, where they used to stop 800 to 180,000 nats
  short. [To do](#to-do) lists a flaw in this solve.
- Level-3 systems labelled with a free slope (E) or multipoles (H) are redrawn until that feature can be detected.
- An importer for public Project Dinos lenses (Tan et al. 2024). Ten Hubble systems are loaded on the runner, under
  anonymous names.
- Tests: 104 pass locally, and the 6 skipped there need JAX.

### Opus results

Each episode was played once by a fresh Claude Opus 5.5 agent through `colab/play.py`, with images on. A score is
between 0 and 1.

| Evaluation | Systems | Mean score | Detail |
|---|---|---|---|
| Simulated, level 1 | 12 of 12 | 0.967 | every claim right on 11 of 12, theta_E within 0.004" on all |
| Real Hubble images | 4 of 10 | not valid yet | see below |

On level-1 episodes 0 to 5 the mean was 0.833 before the latest changes to the fitting code and tools, and it is
0.987 now. The lowest score of the 12 is 0.804, for one claimed subhalo that is not there. Scores this high leave
little room to show an improvement at level 1. I searched all 12 agents' commands for reads of the source, the
scores or other episodes, and found none.

The four real systems scored 1.0, 1.0, 0.5 and 0.0. These scores do not count: the start message was longer than
the agents' terminal shows, so none of the four got the full instructions at first, and three of them lost turns
guessing the action format. An earlier Opus run over all ten averaged 0.43 under scoring rules that have since
changed.

### To do

1. ~~Shorten the start message, which prints the whole PSF as numbers~~ (done in `geometry.psf_summary` / `session.py`), then play all ten real systems.
2. ~~Stop the amplitude solve returning negative light~~ (done via active-set `_box_masked_solve` + `z`-space polish/Laplace + VI bound clamping in `inference.py`). Rerun the E and H category tests afterwards.
3. Rerun the category tests and the baselines at every level. Except for E and H at level 3, the numbers below
   predate the amplitude solve.
4. Run the level-3 E test with a clumpy source, which is the harder case.
5. Find out why the Laplace error bars fail on 7 of the 12 level-3 fits I checked.
6. Play Opus at levels 2 and 3, then Sonnet and Haiku.
7. Decide the theta_E tolerance on real systems, now 2 sigma or 2%. Published models of some of them differ by up
   to 4.5%. The choice has to be made before the next run.
8. Grow the real set to 50 public systems, mask cosmic rays in the importer, and test whether a model recognises
   the systems from memory.
9. Enforce the agents' limits in a sandbox. Today they are instructions, checked afterwards.
10. Train a policy on the environment with Halo (`thinkingmachines/Inkling-2-Mini`, Path 1 Iterative Offline RL in
    `halo_configs/`, `scripts/run_iterative_offline_rl.sh`, `scripts/run_halo_modal.py`; see `../competition/WORKLOG.md`)
    and score it before and after.

## Layout

| Path | What it owns |
|---|---|
| `lensenv/configs/levels.yaml` | levels, budgets, score weights, every threshold (fixed before any run) |
| `lensenv/components.py` | components the DSL can name, their parameters, bounds, transforms, the flat layout |
| `lensenv/dsl.py` | the spec JSON Schema (`schema/*.json`) and the validator |
| `lensenv/budget.py`, `claims.py`, `scoring.py` | budget units, claims, the episode score (pure numpy) |
| `lensenv/truth.py` | truth sampling, counterfactual pairs, seed splits, balanced episode sets (pure numpy) |
| `lensenv/physics/`, `inference.py`, `problem.py` | herculens rendering, noise, likelihood, MAP/VI fits with a per-structure compile cache |
| `lensenv/tasks.py` | a truth or real system as a task, the truth summary the scorer reads |
| `lensenv/feature_specs.py` | a truth's own spec and its models with and without one feature |
| `lensenv/episodes.py` | the detectability check, `make_task`, `make_counterfactual_pair` |
| `lensenv/session.py`, `env.py` | the fit/compare/submit tools (JSON in/out), and the gym wrapper |
| `lensenv/diagnostics.py`, `plots.py` | what a fit reports about its residuals, and the PNGs |
| `lensenv/baselines.py`, `category_tests.py`, `policy_eval.py` | scripted baselines, per-category readiness tests, LLM eval |
| `lensenv/jobs.py`, `runner/` | every heavy job behind one interface; local, Colab and (unexecuted) Modal runners |
| `lensenv/real_systems.py`, `data/real_systems/` | loader for real modeled systems; one labeled FAKE example |
| `colab/` | bootstrap and stage scripts for the Colab runtime |

## Library choice: herculens 0.4.0

Candidates were jaxtronomy, GIGA-Lens and herculens. I read the released source of each package (the sdists
pip resolves today) before choosing; the Colab `smoke` job re-checks every assumption below against the
installed copy before anything else runs.

- herculens has every profile the categories need: `SIS`, `SIE`, `EPL` (Tessore & Metcalf, JAX), `Shear`,
  `Multipole` (truth-only, category H), `Sersic`, `Shapelets`, `GaussianLight` (truth-only clumps, category G).
- `LensImage.model(...)` is a pure jitted function of the parameter kwargs, so the likelihood, its gradient,
  its Hessian and a reparameterized ELBO all compose with `jax.jit`, `jax.grad`, `jax.hessian` and `jax.vmap`.
  `unconvolved=True` returns the supersampled-then-binned image, which lets the PSF stay a runtime array.
- Its dependencies are light (numpy, scipy, jax, scikit-image, utax). jaxtronomy pins `lenstronomy==1.14.1` and
  pulls six sampler packages; GIGA-Lens is built around TensorFlow Probability with a partial JAX backend.
- Two profiles avoid herculens' NIE backend, which returns NaN in float32 for a round lens (its axis-ratio clip
  rounds to exactly 1): the SIE runs on the EPL backend at slope 2, and SIS and subhalo use a small
  `SphericalIsothermal` profile in `physics/render.py`, an analytic SIS softened at 1e-6". The `smoke` job checks
  both against herculens' own profiles. An exact e1 = e2 = 0 is nudged to 1e-6, since the ellipticity angle has
  no derivative there.

Inference (MAP with a Laplace posterior, mean-field and full-rank VI) is written here in plain JAX rather than
through numpyro or optax, so fixed and tied parameters, priors and inits are runtime arrays and never force a
recompile: one compile per model structure, ahead of time, timed apart from the fit.

## The DSL and the tools

A spec names `mass`, `lens_light` and `source` components, a `noise` model (`given` or `free`), `priors`, `init`,
`inference` settings, and at level 3 `fixed`, `tied` and a likelihood `mask`. Parameter paths read
`<section>.<index>.<param>`. The schema is in `schema/` (`lensenv schema --level N` regenerates it); the
validator reports every problem at once, each with what to change.

```json
{"mass": [{"type": "SIE"}, {"type": "SHEAR"}, {"type": "SUBHALO"}],
 "source": [{"type": "SERSIC"}],
 "noise": {"model": "given"},
 "init": {"mass.2.center_x": 0.92, "mass.2.center_y": -0.41},
 "inference": {"steps": 1000}}
```

- `reset` observation: data PNG, PSF kernel and PNG, stated background rms and exposure (and the correlation
  kernel at level 3), pixel scale, sky statistics from the four empty corners, a description, the budget, the
  DSL description for the level and the claims it requires.
- `fit(spec, method, init)`: `method` is `MAP` or `VI`; `init` names an earlier fit whose values seed matching
  components. Returns the posterior summary, a convergence flag, reduced chi2 overall, under the stated noise,
  per region (centre, four ring quadrants, outskirts) and split by model flux, the BIC, the top residual peaks
  with positions, ring harmonics m=1..4 of the residuals, the radial residual profile across the arcs, residual
  coherence on the arcs, derived quantities (axis ratio, shear angle and its misalignment with the mass), and
  PNGs of the model and the normalized residuals.
- Modality is a run setting, not a level setting: `observation.visual` in `levels.yaml` is the default, and
  `LensEnv(..., visual=)`, `eval_policy(..., visual=)`, the `session_start` job and `colab/play.py --visual/--text`
  override it. With it off no PNG is rendered or sent and the briefing says the data arrive only as numbers, so
  the same episodes can be scored with and without images.
- `compare(fit_a, fit_b)` (level 2+): differences in ELBO, BIC, log-likelihood and per-region chi2.
- `submit(fit, claims)` ends the episode.

`LensEnv(runner, level).reset(seed)` / `.step(action)` wraps the tools; `python -m lensenv.runner <job>` is the
command-line entry for every job (`smoke`, `warm`, `session_start`, `session_step`, `episode`,
`category_tests`, `baselines`, `eval_policy`).

## Levels and categories

Each category is one modeling decision with the signal it leaves:

| | Category | Signal | Levels |
|---|---|---|---|
| A | mass family, SIS vs SIE | quadrupole residual on the ring | 1, 2, 3 |
| B | external shear | quadrupole misaligned with the mass axis | 1, 2, 3 |
| C | noise model | chi2 far from 1 with structureless residuals (wrong rms), or chi2 rising with flux (wrong exposure) | 1, 2, 3 |
| D | substructure | localized arc residual that survives a converged smooth model | 1, 2, 3 |
| E | free slope (EPL) | radial residual structure across the arcs | 2, 3 |
| F | lens light | central residuals; mass and light centroids | 2, 3 |
| G | source complexity | coherent residuals inside the arcs after the mass converges | 2, 3 |
| H | misspecification | m=3/m=4 multipoles, outside the DSL | 3 |

- Level 1: A-D. One Sersic source, no lens light, mass from {SIS, SIE} with optional shear and subhalo: 8 model
  structures (the noise model is a runtime mask, not a structure), all precompiled by the `warm` job. Subhalos
  have theta_E 0.15-0.25" and sit on the major arc.
- Level 2: adds E, F, G, full-rank VI, `compare`, shapelet sources up to order 10, and two confounders: a clumpy
  source with no subhalo, and wrong stated noise on a simple system.
- Level 3: adds H, likelihood masks, fixed and tied parameters, an asymmetric Moffat PSF, correlated background
  noise, subhalos of theta_E 0.06-0.12", fainter arcs.

`make_task(level, categories, seed, split)` samples feature flags for the categories; `make_counterfactual_pair`
gives two tasks that share every draw (amplitudes, noise realizations, PSF) and differ only in one feature.
A system labelled with a slope (E) or multipoles (H) is redrawn until the feature is detectable: fitted to the
noiseless image, the model with it must beat the model without it by an expected BIC of 10 (`detectability` in
levels.yaml). Every sampler takes that check as a required `accept` argument. Evaluation sets
(`truth.episode_truths`) cycle through the level's categories, one episode with the slot's feature and one
without, each with its own seed, so no fixed answer beats chance on any claim and no two episodes share a lens. Train seeds are [0, 1e6), eval seeds [1e6, 2e6). Parameter draws are
salted with a secret held only by the runner (`LENSENV_TRUTH_SALT`, else `~/.lensenv_salt`, which
`colab/make_salt.py` creates on the VM), so a player with this code cannot recompute a truth; without one the
public dev salt applies, which is fine for development and never for an eval. The truth never leaves the runner
process: the agent side holds a session id.

## Budget

A fit costs `steps x evals_per_step x (1 + n_free / 10)` units: MAP evaluates one gradient per step plus
`n_free` for its Laplace Hessian, VI one per sample per step, full-rank VI twice that. JIT time is never charged,
and a fit that would exceed the remaining budget is rejected before it runs. Budgets are 25k, 60k and 70k units
for levels 1-3: a staged sequence of MAP fits plus a final mean-field VI fits comfortably (a unit test pins this
at level 2), while a full-rank VI fit of the maximal model does not.

## Reward

One scalar in [0, 1] per episode, with its components; weights are in `levels.yaml`. Every term compares the
submission with the truth; the ELBO, the BIC and the training image's chi2 never enter.

- Level 1: `0.7 x claim accuracy + 0.3 x exp(-|d theta_E| / 0.03")`. Claims: mass family, shear yes/no,
  subhalo yes/no (a yes counts only with a position within 0.3" of the true subhalo), noise as given yes/no.
- Levels 2 and 3: claims 0.35 (level 2 adds lens light and source complexity; level 3 adds model adequacy),
  theta_E 0.10, convergence profile 0.15 (mean |d kappa| at 0.5-1.5 theta_E around the true centre), shear 0.10,
  source position 0.05, calibration 0.10 (CRPS of the Gaussian posterior at the true theta_E, shear and source
  position), predictive log-likelihood 0.15 (per-pixel gap to the true model on a second noise realization the
  agent never sees, under the true noise).
- Unused budget is a tiebreaker only: `score = 0.99 x weighted + 0.01 x unused fraction`. An episode that ends
  without a submission scores 0.

## Per-category tests

`test_category(category, level, n_pairs)` fits each counterfactual pair's two members with the model that has the
feature and the one that lacks it, from the true values. It reports how often the BIC picks the correct model on
both members, how often chi2 and the category's own diagnostic (read off the simpler fit) order the pair, the
diagnostic's accuracy at the staged baseline's fixed threshold, recovery of the true parameters under the correct
model, fit time after compile, and the oracle score's spread across inference seeds. Example data, model and
residual PNGs go to `<out>/level<N>/<category>/`. A category is ready only if the BIC separation and the
diagnostic separation both reach 0.8; those thresholds were fixed before any run. B and H are tested on an
elliptical lens, since their signals are defined against one.

Results, where the bar is 0.8 on both separations:

| Level | Category | Pairs | BIC separation | Diagnostic separation | Ready |
|---|---|---|---|---|---|
| 2 | A, B, C, D, F, G | 6 each | 1.0 | 1.0 | yes |
| 2 | E | 6 | 1.0 | 1.0 | yes |
| 3 | A | 6 | 1.0 | 0.83 | yes |
| 3 | B, D, F | 6 each | 1.0 | 1.0 | yes |
| 3 | C | 6 | 1.0 | 1.0 | yes |
| 3 | G | 6 | 0.83 | 1.0 | yes |
| 3 | E | 20 | 0.95 | 0.95 | provisionally |
| 3 | H | 20 | 1.0 | 0.95 | provisionally |

The level-3 E and H rows use the current code and redrawn pairs. Before the redraw rule E separated 0.75 and H 0.70,
so neither was ready. They stay provisional until the negative-amplitude flaw is fixed. The other rows predate the
amplitude solve, and no level-1 result file was kept.

## Baselines

oracle fits the true structure (as far as the DSL reaches) from the true values and claims the truth; staged starts
from SIS, escalates one decision at a time on the diagnostics with thresholds fixed in `levels.yaml`, keeps a
change only if the BIC drops by more than 10, and reuses the previous fit as init; oneshot fits the most flexible
model the level allows with the richest inference the budget affords and reads its claims off the posterior. All
three play through the same tool calls and the same budget. A level is trainable only if oracle beats staged and
staged beats oneshot.

Mean scores over 12 episodes, with the standard error, all from before the amplitude solve:

| Level | Oracle | Staged | Oneshot |
|---|---|---|---|
| 1 | 0.983 ± 0.004 | 0.693 ± 0.094 | 0.641 ± 0.083 |
| 2 | 0.851 ± 0.033 | 0.666 ± 0.068 | 0.245 ± 0.026 |
| 3 | 0.790 ± 0.041 | 0.507 ± 0.054 | 0.259 ± 0.020 |

The order holds at every level, but at level 1 staged and oneshot are within their errors of each other.

## Base-model eval

`eval_policy(model, level, n_episodes, client="openai"|"tinker")` runs an LLM through the balanced eval set, logs
each episode as one JSONL line (observation, every reply, tool call and result, budget, claims, score components;
PNGs saved beside it) and reports mean reward beside the baselines, by category. Keys come from the
environment: `LENSENV_LLM_API_KEY`/`OPENAI_API_KEY` and `LENSENV_LLM_BASE_URL`/`OPENAI_BASE_URL`, or
`TINKER_API_KEY`. The Tinker client follows tinker-cookbook's renderer API and has not run.

## Running

```bash
pip install -e '.[dev]' && pytest            # local, JAX-free tests
bash colab/bootstrap.sh                       # on the GPU runtime
bash colab/run_stage.sh smoke                 # checks the herculens assumptions, one end-to-end fit pair
bash colab/run_stage.sh category 1            # every level-1 category; then 2 and 3
bash colab/run_stage.sh baselines 1 24
bash colab/run_stage.sh eval <model> 1 24 openai
```

JAX reads its own settings from the environment: `JAX_ENABLE_X64=1` turns on float64, and `JAX_COMPILATION_CACHE_DIR` (which `run_stage.sh` sets) keeps compiled fits across runs.

## Known weaknesses

- The correlated-noise likelihood whitens the whole residual with the background kernel, which is exact for the
  background term and approximate for the Poisson term.
- The subhalo is an SIS, not a truncated NFW; detectability thresholds depend on that choice.
- Diagnostics regions are drawn from the fit's own theta_E and centre, so a badly wrong fit misplaces them.
- Category tests start fits from the true values, so they measure whether the models can be told apart, not
  whether a search finds the right one; the baselines measure the search.
- The truth uses the same renderer and supersampling as the fitter; real data would add model-error residuals
  the simulations lack.
- Convergence is judged from the loss trajectory with a decaying learning rate; a fit stuck in a local optimum
  can be flagged converged.
- The amplitude solve does not enforce the bounds on a light amplitude, so a component can go negative.
- The Modal runner and the Tinker client are written but not run.
