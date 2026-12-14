# one_asset_model/mcmc/mcmc_v0

Stage-1 code, kept for reference. The v2 sampler code is being rebuilt in the parent folder.

Delayed Rejection Adaptive Metropolis (DRAM) sampler, written for any log posterior over phi-space vectors, plus a known-answer run on the linear debug problem. The algorithm (`dram.py`) knows nothing about Heston; targets live in `targets.py` and the application in `main.py`. There is no Heston target yet (the pricer and observation model are not rebuilt).

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Docstring listing the modules; no re-exports. |
| `config.py` | Frozen `DRAMConfig` (chain length, burn-in, seed, adaptation and delayed-rejection settings) with `to_dict` / `from_dict`. |
| `dram.py` | The sampler: proposal, the two acceptance probabilities, covariance adaptation, `run_dram`, and summaries. |
| `targets.py` | Log posteriors: repo prior in phi-space and the linear debug posterior. |
| `main.py` | `run_linear_debug` (chain + exact reference samples) and a smoke test. |
| `dram_linear_debug.ipynb` | Notebook (executed, with outputs): inference report of DRAM against exact posterior samples (the "floor") over all 32 ground-truth corners. Shows distance of the mean, MAP and per-parameter marginal mode to theta*, a marginal-mode error box plot, one convergence plot (log posterior of corner 0, burn-in shaded) and 90% credible-interval coverage. Everything is in phi-space. |
| `notes.tex` | Maths: Metropolis-Hastings, delayed rejection, adaptation, effective sample size, comparison with the exact reference (standard error of the difference of means, acceptance rates). |

## Key functions and classes
- `DRAMConfig` (`config.py`): all tuning constants; `scale_factor(P)` returns s_d.
- `run_dram(cfg, log_post, phi_0, cov_0, rng) -> dict` (`dram.py`): `chain (n_steps, P)`, `log_post`, `stage` (0 stayed, 1 first-stage accept, 2 second-stage accept), `n_evals`, `final_cov`, `final_running_cov`. `phi_0` is not stored in the chain.
- `initial_covariance(cfg, sigma) -> (P, P)`: C_0 = diag((init_scale * sigma)^2). `proposal_cholesky(...)`: Cholesky factor of the proposal covariance. `propose(phi, chol, rng) -> (P,)`: Gaussian random-walk step.
- `log_alpha_first`, `log_alpha_second` (`dram.py`): the two acceptance probabilities, in log form.
- `update_moments`: Welford recursion for the running mean and covariance (repeated states are counted).
- `acceptance_rates(stage, n_burn)`, `effective_sample_size(x)` (batch means).
- `log_prior_phi(cfg, phi) -> float` (`targets.py`): unnormalised truncated-Gaussian log prior, -inf outside the box.
- `linear_debug_log_posterior(cfg_sim, A, s_hat)` (`targets.py`): `A (d, P)`, `s_hat (d,)`; returns a callable `(P,) -> float`.
- `run_linear_debug(cfg_sim, cfg_dram, corner=0, n_ref=100_000) -> dict` (`main.py`): `run_dram` output plus `reference (n_ref, P)`, `phi_star (P,)`, `post_mean (P,)`, `post_cov (P, P)`, `phi_0 (P,)`, `config`.
- `_streams(cfg)` (`main.py`): one seed -> independent chain and reference generators. `main() -> int`: smoke test, returns 0 if all checks pass.

## Constants and defaults
`DRAMConfig` defaults (`config.py`; validated in `__post_init__`):

| Constant | Value | Unit | Meaning |
|---|---|---|---|
| `n_steps` | 20000 | iterations | Chain length, burn-in included. |
| `n_burn` | 5000 | iterations | Discarded in summaries (the stored chain is complete); `0 <= n_burn < n_steps`. |
| `seed` | 0 | - | Master seed, split into chain and reference streams. |
| `init_scale` | 0.1 | fraction of prior sd | Initial proposal sd per coordinate, C_0 = diag((init_scale * sigma)^2). |
| `adapt_start` | 500 | states | Adaptation starts once this many states exist (>= 2). |
| `cov_scale` | None | - | s_d; None means 2.4^2 / P. |
| `epsilon` | 1e-6 | - | Added as s_d * eps * I to keep C_t positive definite. |
| `dr_shrink` | 0.2 | - | gamma in (0, 1): second-stage covariance is gamma * C_t. |
| `use_dr` | True | - | False gives adaptive Metropolis. |
| `use_adapt` | True | - | False keeps C_0 fixed; both flags off give plain random-walk Metropolis. |

Other defaults: `run_linear_debug(corner=0, n_ref=100_000)`; the smoke test uses `SimulationConfig(seed=42)`, `DRAMConfig(seed=0)`; the notebook uses `N_CORNERS=32`, `N_REF=20_000` and 90% central intervals (5% and 95% quantiles).

## Design decisions
- **Plain functions plus one frozen config** (user decision), same style as `dataset/dataset_v0/`. "Algorithm separate from application" is the module split `dram.py` / `targets.py` / `main.py`.
- **Second stage is centred at the current state** with covariance gamma * C_t (Haario et al. 2006), not at the rejected candidate. Its proposal densities then cancel in the acceptance ratio; the first-stage densities do not (see `notes.tex`).
- **Follows Haario et al. 2006 and Tierney & Mira 1999, not the general ratio printed in Wang et al. 2020**: that paper prints the Metropolis-Hastings proposal ratio inverted and writes "rejection ratio xi_2" where 1 - xi_2 is meant. The dense-formula unit test guards the orientation.
- **Adaptation counts repeated states**, so the running covariance equals `np.cov` of the whole history (checked in the smoke test).
- **Fixed rng order per iteration** (z1, u1, then z2, u2 only if needed): the stream does not depend on the acceptance outcome of the first stage.
- **`log_post` must be deterministic.** A noisy estimate (particle filter) would break the delayed-rejection ratio, which reuses the stored value at y1; revisit when the likelihood becomes stochastic.
- **Separate rng streams** (`_streams`, `SeedSequence.spawn(2)`): the reference sample size cannot change the chain (checked in the smoke test).
- **Start at the prior centre mu**, not at the truth, so the chain has to travel in the known-answer test.
- **ESS by batch means** (Flegal, Haran & Jones 2008): simple, no extra dependency.
- **The notebook reports fixed metrics only** (mean, MAP and marginal-mode error against theta*, plus coverage) and one convergence plot, each computed for DRAM and for exact samples. The exact column is the floor: the distance to theta* is not zero even for the exact posterior because the data are noisy, so DRAM is good when it matches it.
- **DRAM's MAP estimate is the highest-log-posterior state of the post-burn chain**; the exact MAP maximises the Gaussian on the prior box (L-BFGS-B).

## How it fits
- `targets.py` imports `phi_box`, `prior_moments` and `SimulationConfig` from `dataset/dataset_v0/`; `main.py` also uses `dataset.dataset_v0.main.generate_linear_debug` and `sample_reference_posterior`.
- No other package module imports `mcmc/` yet; only the notebook and the tests do. A Heston target and the particle filter (PMMH, the planned baseline) are future additions.
- The notebook `dram_linear_debug.ipynb` imports `run_linear_debug`, `DRAMConfig`, `SimulationConfig` and `phi_box`; it is the lean inference report (committed).
- Tests: `../../../tests/one_asset_model/mcmc_v0/test_dram.py`.

## Usage
```python
from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.mcmc.mcmc_v0.config import DRAMConfig
from one_asset_model.mcmc.mcmc_v0.main import run_linear_debug

out = run_linear_debug(SimulationConfig(seed=42), DRAMConfig(seed=0), corner=0)
out["chain"][DRAMConfig().n_burn:]     # posterior samples in phi-space
```
Any other target: `run_dram(cfg, log_post, phi_0, cov_0, rng)` with `log_post` returning -inf outside the support.
Notebook (runs DRAM once per corner, 32 chains): open `dram_linear_debug.ipynb` in VS Code with the project `.venv` kernel (or `uv run jupyter lab`); re-execute with `uv run jupyter nbconvert --to notebook --execute --inplace one_asset_model/mcmc/mcmc_v0/dram_linear_debug.ipynb`.
Smoke test (about 10 s): `uv run python -m one_asset_model.mcmc.mcmc_v0.main`. Tests: `uv run pytest tests/one_asset_model/mcmc_v0 -q`.

## Maths
See [`notes.tex`](notes.tex).
