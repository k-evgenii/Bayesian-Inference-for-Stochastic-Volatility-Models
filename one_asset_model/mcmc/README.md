# one_asset_model/mcmc

Three MCMC samplers, written as in their papers: AM (adaptive Metropolis), DR (delayed rejection) and DRAM (both together). They run on the v2 linear-Gaussian dataset, and the comparison is across the number of iterations and across the dataset sizes N = 5000 to 40000, against the analytic posterior stored with each dataset.

The stage-1 code is kept in [`mcmc_v0/`](mcmc_v0/README.md) for reference.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | One-line docstring only. Import from the submodules below. |
| `loss.py` | The inference problem: `LossConfig`, the maths (`forward`, `misfit_all_rows`, `misfit_sample_mean`, `prior_penalty`, `least_squares`, `misfit_covariance`) and the wrapper `Loss` (`from_folder`, call it as `loss(x)`, `x_start`, `cov_start`). |
| `samplers.py` | `SamplerConfig`, `ChainRecord`, the steps (`metropolis_prob`, `dr_prob`, `update_mean_cov`, `adapted_cov`, `mh_step`, `dr_step`) and the three samplers `am`, `dr`, `dram` (collected in `SAMPLERS`). |
| `diagnostics.py` | `discard_first_half`, `acceptance_rate`, `effective_sample_size`, `mcse`, `loss_evaluations`. |
| `run.py` | Wrappers and command line: `run_chain`, `build`, `main`. Writes the chains. |
| `coverage.py` | Coverage over repeated data: `CoverageConfig`, the maths (`replicate_rows`, `central_interval`, `analytic_interval`, `covers`, `binomial_band`) and the wrappers `replicate_intervals`, `build_coverage`, `main`. Writes the intervals of every replicate. |
| `compare_samplers.ipynb` | Loads the 15 chains and the coverage results and compares them with the analytic posterior (sections below). Its last cell saves the PDF below. |
| `reports/linear_gaussian_samplers.pdf` | The notebook's report. |
| `notes.tex` | Maths note for this folder. Compile it locally to `notes.pdf`, a git-ignored build product. |
| `mcmc_v0/` | Stage-1 DRAM code (see its README). |

Every module has three parts: 1. init (settings), 2. the algorithms in their purest form (plain functions), 3. short wrappers.

## Data on disk

`uv run python -m one_asset_model.mcmc.run` reads `data/linear_gaussian/n_XXXXX` (built by `dataset/build.py`) and writes `data/mcmc/linear_gaussian/<sampler>/n_XXXXX` for `<sampler>` = `am`, `dr`, `dram` and the five sizes (git-ignored). Each folder holds one `.npy` per array plus `meta.json`. With the defaults (n = 50000 iterations, d = 5):

| File | Shape | Content |
|---|---|---|
| `chain.npy` | (50001, 5) | The states; row 0 is the start x_0. |
| `loss.npy` | (50001,) | L at each state. |
| `stage.npy` | (50000,) | How each iteration ended: 0 stayed, 1 first try accepted, 2 second try accepted. |
| `first_try.npy` | (50000, 5) | Every first try y_1, accepted or not. |
| `second_try.npy` | (50000, 5) | Every second try y_2; NaN where there was none (always NaN for AM). |
| `cov_trace.npy` | (51, 5, 5) | The proposal covariance C_t at t = 0, 1000, 2000, ... (constant for DR). |
| `meta.json` | | Sampler, dataset folder, N, both configs, x_start, cov_start, run time, loss evaluations, acceptance rate. |

```python
import numpy as np

chain = np.load("data/mcmc/linear_gaussian/dram/n_05000/chain.npy")     # one array on its own
post_mean = np.load("data/linear_gaussian/n_05000/post_mean.npy")       # the analytic posterior of the same size
```

## Coverage over repeated data

`uv run python -m one_asset_model.mcmc.coverage` repeats the experiment R times (default 200) with the same A, x_true, prior and noise level and new noise rows (seed 1000 + r; chains seeded r). On every replicate it runs AM, DR and DRAM (20000 iterations, first half discarded) at N = 5000 and N = 40000, builds the central q-intervals for q = 0.5, 0.8, 0.9, 0.95 and counts how often they contain x_true. It takes about 9 minutes. Options: `--n-rep`, `--n-iter`, `--sizes`, `--data`, `--out`. The maths is in `notes.tex`, section "Coverage over repeated data".

It writes `data/mcmc/linear_gaussian/coverage/n_05000/` and `n_40000/` (git-ignored), each with:

| File | Shape | Content |
|---|---|---|
| `<method>_lower.npy`, `<method>_upper.npy` | (R, 4, 5) | Interval end points per replicate, level and parameter, for `<method>` = `analytic`, `am`, `dr`, `dram`. |
| `levels.npy` | (4,) | The levels q. |
| `x_true.npy` | (5,) | The true parameter. |
| `post_mean.npy` | (R, 5) | The analytic posterior mean of every replicate. |
| `meta.json` | | Size, config, seeds, run time. |

## Notebook sections

`compare_samplers.ipynb` has these sections:
1. Setup and loading.
2. One chain up close (DRAM, N = 5000).
3. Inside the chains: the path.
4. Marginals against the analytic posterior. Per parameter, the three samplers' histograms as filled bars on shared bins (density, about 40 bins), overlaid at low alpha; the analytic density as a black curve; each sampler's chain mean as a thin faint line in its colour; mu_N thin black; x_true grey dashed.
5. Coverage over repeated data.
6. Across iterations.
7. Across dataset sizes.
8. Summary table.
9. Save the PDF.

## Constants and defaults

| Setting | Value | Source |
|---|---|---|
| `n_iter` | 50000 | Our choice; the chain has 50001 states. |
| `t0` | 1000 | AM's initial period t_0 (Haario et al. 2001); the paper leaves its size free. Ours is a choice. |
| `eps` | 1e-12 | AM's ε (Haario et al. 2001). It only keeps C_t invertible, and is far below the smallest posterior variance, 4e-8 (N = 40000). |
| `dr_scale` | 5 | The second try has covariance C / 5². This is the default `drscale` of `mcmcstat`, the reference DRAM code. |
| s_d | 2.4² / d | Gelman, Roberts & Gilks (1996); d = 5. |
| `seed` | 0 | Our choice. One generator per chain. |
| `cov_every` | 1000 | Our choice; how often C_t is saved in `cov_trace`, for the plots. |
| `likelihood` | `sample_mean` | The sample-mean form of the misfit, which has the same chain as `all_rows` and is far cheaper (see below). |
| start x_0 | least squares | (AᵀA)⁻¹Aᵀȳ, the minimiser of the misfit. |
| C_0 | σ²/N (AᵀA)⁻¹ | The inverse Hessian of the misfit; close to the posterior covariance for large N. |
| burn-in | first half | Gelman et al., *Bayesian Data Analysis*, 3rd ed., ch. 11. |

## Design decisions
- **The loss is in its own script**, `loss.py`. It holds the whole inference problem, and a sampler only calls `loss(x)`. It has two forms of the misfit, all rows and sample mean. They differ by a constant that does not depend on x, so the acceptance probabilities, and hence the chain for the same seed, are the same. The sample-mean form is about 1.5 µs per call against 4.3 ms for all rows at N = 40000.
- **Each sampler is written as in its paper**: `am` follows AM steps 1 to 4, `dr` the two tries with the α_2 of Tierney & Mira, and `dram` is the two together. The maths is in `notes.tex`.
- **Welford's update** instead of the AM paper's recursion for the covariance. It gives the same Cov(x_0..x_t), without subtracting large nearly equal terms.
- **The second try is centred at the current x** (not at the rejected first try). Then the second-stage densities in α_2 cancel.
- **Prefix property**: one generator, with the draws in a fixed order (z_1, u_1, then z_2, u_2 only after a rejection). A chain of n steps is exactly the first n steps of a longer chain with the same seed, so one 50000-step run contains every shorter run.
- **No transforms, truncation or reference samples.** The chain moves on x in R^5, the vector the data were generated from, and the prior is not truncated. The reference is the analytic posterior stored with each dataset.
- **NumPy only.** A chain is sequential, so a GPU does not help.

## How it fits
- `coverage.py` reads the dataset folder of the largest size for A, x_true and the prior, and uses `loss.py`, `samplers.py` and `diagnostics.py`.
- `loss.py` imports `LinearGaussianDataset` from `../dataset/linear_gaussian.py`; `run.py` uses `save_folder` from `../dataset/storage.py`.
- Nothing else imports this folder. `mcmc_v0/` imports the stage-1 `dataset_v0/`.
- Tests: `../../tests/one_asset_model/mcmc/` (this folder) and `../../tests/one_asset_model/mcmc_v0/` (stage 1).

## Usage
```
uv run python -m one_asset_model.mcmc.run                                      # 3 samplers x 5 sizes
uv run python -m one_asset_model.mcmc.run --samplers dram --sizes 5000 --n-iter 10000
uv run python -m one_asset_model.mcmc.run --likelihood all_rows                # the literal form, slow
uv run python -m one_asset_model.mcmc.coverage                                 # 200 replicates, about 9 minutes
uv run pytest tests/one_asset_model/mcmc -q
```
Options of `run`: `--samplers` (`am dr dram`), `--sizes`, `--likelihood` (`sample_mean` or `all_rows`), `--n-iter`, `--seed`, `--data`, `--out`. Then open `compare_samplers.ipynb`.

## Maths
See [`notes.tex`](notes.tex).

## Later
The Heston loss, in the same pattern: a `loss` script holding the whole problem, with the same three samplers. There is no sufficient statistic there, so it uses the all-rows form.
