# one_asset_model/mcmc

Delayed Rejection Adaptive Metropolis (DRAM) sampler, written for any log posterior over phi-space vectors, plus a known-answer run on the linear debug problem. The algorithm (`dram.py`) knows nothing about Heston; targets live in `targets.py` and the application in `main.py`. There is no Heston target yet (the pricer and observation model are not rebuilt).

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Docstring listing the modules; no re-exports. |
| `config.py` | Frozen `DRAMConfig` (chain length, burn-in, seed, adaptation and delayed-rejection settings) with `to_dict` / `from_dict`. |
| `dram.py` | The sampler: proposal, the two acceptance probabilities, covariance adaptation, `run_dram`, and summaries. |
| `targets.py` | Log posteriors: repo prior in phi-space and the linear debug posterior. |
| `main.py` | `run_linear_debug` (chain + exact reference samples) and a smoke test. |
| `dram_linear_debug.ipynb` | Notebook (executed, with outputs): DRAM vs AM vs plain random-walk Metropolis on the linear debug problem - traces, stages, acceptance, adaptation, comparison with the exact posterior, autocorrelation and ESS. Runs in about 10 s. |
| `notes.tex` | Maths: Metropolis-Hastings, delayed rejection, adaptation, effective sample size. |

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
All in `DRAMConfig`: `n_steps=20000`, `n_burn=5000`, `seed=0`, `init_scale=0.1` (initial proposal sd as a fraction of the prior sd), `adapt_start=500`, `cov_scale=None` (meaning s_d = 2.4^2 / P), `epsilon=1e-6`, `dr_shrink=0.2` (gamma), `use_dr=True`, `use_adapt=True`. `use_dr=False` gives adaptive Metropolis; both flags off give plain random-walk Metropolis.

## Design decisions
- **Plain functions plus one frozen config** (user decision), same style as `dataset/`. "Algorithm separate from application" is the module split `dram.py` / `targets.py` / `main.py`.
- **Second stage is centred at the current state** with covariance gamma * C_t (Haario et al. 2006), not at the rejected candidate. Its proposal densities then cancel in the acceptance ratio; the first-stage densities do not (see `notes.tex`).
- **Follows Haario et al. 2006 and Tierney & Mira 1999, not the general ratio printed in Wang et al. 2020**: that paper prints the Metropolis-Hastings proposal ratio inverted and writes "rejection ratio xi_2" where 1 - xi_2 is meant. The dense-formula unit test guards the orientation.
- **Adaptation counts repeated states**, so the running covariance equals `np.cov` of the whole history (checked in the smoke test).
- **Fixed rng order per iteration** (z1, u1, then z2, u2 only if needed): the stream does not depend on the acceptance outcome of the first stage.
- **`log_post` must be deterministic.** A noisy estimate (particle filter) would break the delayed-rejection ratio, which reuses the stored value at y1; revisit when the likelihood becomes stochastic.
- **Separate rng streams** (`_streams`, `SeedSequence.spawn(2)`): the reference sample size cannot change the chain (checked in the smoke test).
- **Start at the prior centre mu**, not at the truth, so the chain has to travel in the known-answer test.
- **ESS by batch means** (Flegal, Haran & Jones 2008): simple, no extra dependency.

## How it fits
- `targets.py` imports `phi_box`, `prior_moments` and `SimulationConfig` from `dataset/`; `main.py` also uses `dataset.main.generate_linear_debug` and `sample_reference_posterior`.
- Nothing imports `mcmc/` yet. A Heston target and the particle filter (PMMH, the planned baseline) are future additions.
- The notebook `dram_linear_debug.ipynb` is staged but not yet committed; the tests are committed.
- Other defaults in `main.py`: `corner=0`, `n_ref=100_000` reference samples; the smoke test uses `SimulationConfig(seed=42)`.
- Tests: `../../tests/one_asset_model/mcmc/test_dram.py`.

## Usage
```python
from one_asset_model.dataset.config import SimulationConfig
from one_asset_model.mcmc.config import DRAMConfig
from one_asset_model.mcmc.main import run_linear_debug

out = run_linear_debug(SimulationConfig(seed=42), DRAMConfig(seed=0), corner=0)
out["chain"][DRAMConfig().n_burn:]     # posterior samples in phi-space
```
Any other target: `run_dram(cfg, log_post, phi_0, cov_0, rng)` with `log_post` returning -inf outside the support.
Notebook: open `dram_linear_debug.ipynb` in VS Code with the project `.venv` kernel (or `uv run jupyter lab`); re-execute with `uv run jupyter nbconvert --to notebook --execute --inplace one_asset_model/mcmc/dram_linear_debug.ipynb`.
Smoke test (about 10 s): `uv run python -m one_asset_model.mcmc.main`. Tests: `uv run pytest tests/one_asset_model/mcmc -q`.

## Maths
See [`notes.tex`](notes.tex).
