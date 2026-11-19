# one_asset_model/dataset

Synthetic single-asset Heston data: draws parameters from a prior, simulates `(S_t, v_t)` paths, builds the option strike grid, and provides the known-answer test sets (32 ground-truth corners and a linear-Gaussian debugging problem). This is the rebuild of `legacy/data_generation_underlying.py`.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Package docstring only, no re-exports, so import from the submodules listed below. The docstring lists only `config`, `prior`, `simulation`, `strike_grid` and `main`; it predates `ground_truth` and `linear_debug`. |
| `config.py` | Frozen dataclasses (`PriorConfig`, `TimeGridConfig`, `MarketConfig`, `OptionGridConfig`, `GroundTruthConfig`, `LinearDebugConfig`, `SimulationConfig`) holding every modelling assumption; validation in `__post_init__`; JSON round-trip via `to_dict` / `from_dict`. |
| `prior.py` | Truncated Gaussian prior in φ-space (log for `v_0, κ, θ, ξ`, identity for `ρ`): `log_mask`, `prior_moments`, `sample_parameters`. |
| `simulation.py` | Full-truncation Euler scheme for log-price and variance: `time_grid`, `correlated_increments`, `full_truncation_step`, `simulate_paths`. |
| `strike_grid.py` | `strike_grid(cfg)`: strikes `K[m, j]` on a maturity × standardised-moneyness grid. |
| `ground_truth.py` | Known-answer parameters θ*: the 2⁵ = 32 corners at `offset` × half-width from the prior centre, and `n` rows cycling through them: `corner_phi`, `corner_parameters`, `ground_truth_parameters`. |
| `linear_debug.py` | Linear-Gaussian debugging problem `S_hat = A φ + ε` with an exactly known (box-truncated Gaussian) posterior: `phi_box`, `design_matrix`, `make_training_pairs`, `make_test_observations`, `gaussian_posterior`, `sample_reference_posterior`. |
| `main.py` | `generate(cfg)` (Heston dataset), `generate_linear_debug(cfg)` (debugging dataset), and `main()` smoke test. |
| `underlying_visualiser.ipynb` | Visual and numerical debugging notebook (stored with outputs). Part A: five Heston paths plus checks (mean reversion, martingale, correlation, truncation vs Feller ratio). Part B: five draws of the linear debug model, residual and posterior-coverage checks. Reports failing checks, never patches library code. |
| `notes.tex` | Maths note for this folder. Compile it locally to `notes.pdf`, which is a build product: git-ignored and not tracked. |

## Key functions and classes

Shapes: `n` = paths, `A` = assets (1), `P` = 5 parameters (`v_0, kappa, theta, xi, rho`), `T = n_steps + 1` time points, `M` maturities, `J` z-values, `K = 2^P = 32` corners, `d` = `obs_dim`.

### `config.py`
| Name | Description |
|---|---|
| `PriorConfig` | `names`, `ranges`, `log_params`, `truncation`; checks lengths, `lo < hi`, `log_params ⊆ names`, `truncation > 0`. |
| `TimeGridConfig` | `horizon_days`, `trading_days_per_year`, `steps_per_day`; properties `steps_per_year`, `n_steps`, `horizon` (years). |
| `MarketConfig` | `S_0`, `drift` (r − q). |
| `OptionGridConfig` | `maturities` (years), `z_grid`. |
| `GroundTruthConfig` | `offset`, `n_parameters`. |
| `LinearDebugConfig` | `obs_dim`, `noise_sd`, `n_train`. |
| `SimulationConfig` | `seed`, `n_paths`, `n_assets` + the six sub-configs. Raises `ValueError` if the grid is shorter than the longest maturity, `offset >= truncation` or `n_paths < 1`; `NotImplementedError` if `n_assets != 1`. `to_dict() -> dict`, `from_dict(d) -> SimulationConfig` (restores tuples after JSON). |

### `prior.py`
| Signature | Description |
|---|---|
| `log_mask(prior) -> (P,) bool` | True for log-scale parameters. |
| `prior_moments(prior) -> (mu, sigma)`, each `(P,)` | Centre and half-width of the range in φ-space (`mu = (lo+hi)/2`, `sigma = (hi-lo)/2`). |
| `sample_parameters(prior, n_samples, n_assets, rng) -> (n, A, P)` | Truncated-Gaussian draws in physical units, by rejection (not clipping). |

### `simulation.py`
| Signature | Description |
|---|---|
| `time_grid(grid) -> (times (T,), dt)` | Uniform grid `0..horizon` in years; `dt = 1/steps_per_year`. |
| `correlated_increments(n_paths, dt, rho (n, A), rng) -> (dW_S, dW_v)`, each `(n, A)` | Brownian increments with correlation `rho` (Cholesky mixing). |
| `full_truncation_step(x, v, kappa, theta, xi, drift, dt, dW_S, dW_v) -> (x_next, v_next)`, each `(n, A)` | One Euler step of log-price and raw variance. |
| `simulate_paths(cfg, parameters (n, A, 5), rng) -> (prices, variances)`, each `(n, A, T)` | Full paths; stored variance is floored at 0. Raises `ValueError` on bad parameters, `FloatingPointError` on invalid output. |

### `strike_grid.py`
| Signature | Description |
|---|---|
| `strike_grid(cfg) -> (M, J)` | `K = F(tau) exp(z sigma_ref sqrt(tau))`, `sigma_ref = sqrt(exp(mu_{v_0}))`; same grid for every simulated economy. |

### `ground_truth.py`
| Signature | Description |
|---|---|
| `corner_phi(cfg) -> (K, P)` | The 32 corners `mu + s * offset * sigma` in φ-space (last parameter flips fastest). |
| `corner_parameters(cfg) -> (K, P)` | Same corners in physical units (`exp` on log-scale columns). |
| `ground_truth_parameters(cfg, rng) -> (parameters (n_truth, A, P), corner_id (n_truth,))` | Rows cycle through corners (counts differ by at most 1), shuffled by `rng`. |

### `linear_debug.py`
| Signature | Description |
|---|---|
| `phi_box(cfg) -> (lo, hi)`, each `(P,)` | Prior support in φ-space. |
| `design_matrix(cfg, rng) -> (d, P)` | `A` with i.i.d. `N(0, 1/P)` entries; drawn once. |
| `make_training_pairs(cfg, A, rng) -> (phi (n_train, P), s_hat (n_train, d))` | φ from the prior, `S_hat = A φ + ε`. |
| `make_test_observations(cfg, A, rng) -> (phi_star (K, P), s_hat (K, d))` | One noisy observation per corner. |
| `gaussian_posterior(cfg, A, s_hat) -> (m, C)` | `m`: `(P,)` or `(K, P)`; `C`: `(P, P)` (untruncated; independent of `s_hat`). |
| `sample_reference_posterior(cfg, m (P,), C, n, rng) -> (n, P)` | Exact truncated-posterior samples by rejection to the box. |

### `main.py`
| Signature | Description |
|---|---|
| `generate(cfg) -> dict` | Keys: `parameters (n, A, 5)`, `prices (n, A, T)`, `variances (n, A, T)`, `times (T,)`, `strikes (M, J)`, `truth_parameters (n_truth, A, 5)`, `truth_corner_id (n_truth,)`, `config` (dict). |
| `generate_linear_debug(cfg) -> dict` | Keys: `A (d, P)`, `phi_train (n_train, P)`, `s_hat_train (n_train, d)`, `phi_star (K, P)`, `s_hat_test (K, d)`, `post_mean (K, P)`, `post_cov (P, P)`. |
| `main() -> int` | Smoke test; prints PASS/FAIL per check, returns 0 if all pass. |
| `_streams(cfg)`, `_same(a, b)` | Private: seed → 4 generators; exact equality of parameters, prices, variances. |

## Constants and defaults

| Constant | Value | Unit | Meaning |
|---|---|---|---|
| `SimulationConfig.seed` | 42 | – | Master seed. |
| `SimulationConfig.n_paths` | 1000 | paths | Parameter draws / simulated paths. |
| `SimulationConfig.n_assets` | 1 | assets | Asset axis size (only 1 supported). |
| `PriorConfig.names` | `v_0, kappa, theta, xi, rho` | – | Column order of every parameter array. |
| Prior range `v_0` | 0.05 – 0.50 | variance | Log-scale. |
| Prior range `kappa` | 0.05 – 5.00 | 1/year | Log-scale. |
| Prior range `theta` | 0.01 – 0.50 | variance | Log-scale. |
| Prior range `xi` | 0.05 – 1.50 | vol of vol | Log-scale. |
| Prior range `rho` | −0.95 – 0.10 | correlation | Identity scale. |
| `PriorConfig.truncation` | 1.0 | std devs | With 1, draws fill exactly `[lo, hi]`. |
| `TimeGridConfig.horizon_days` | 567 | trading days | = 2.25 years = 9 × 63. |
| `TimeGridConfig.trading_days_per_year` | 252 | days/year | Calendar convention. |
| `TimeGridConfig.steps_per_day` | 4 | steps/day | `dt = 1/1008` year; `steps_per_year = 1008`, `n_steps = 2268` (2269 grid points). |
| `MarketConfig.S_0` | 1.0 | price | Prices relative to spot. |
| `MarketConfig.drift` | 0.0 | 1/year | Risk-neutral `r − q`; 0 makes `S` a martingale. |
| `OptionGridConfig.maturities` | 0.05, 0.10, 0.25, 0.50, 1.00, 2.00 | years | ≈ 2.5 weeks to 2 years. |
| `OptionGridConfig.z_grid` | −2, −1.25, −0.5, 0, 0.5, 1.25, 2 | std devs | Standardised moneyness; 0 = at-the-money-forward. |
| `GroundTruthConfig.offset` | 0.75 | half-widths σ_i | Distance of θ* from the prior centre. |
| `GroundTruthConfig.n_parameters` | 10000 | rows | = 312 × 32 + 16, so 16 corners appear 313 times; minimum 32. |
| `LinearDebugConfig.obs_dim` | 20 | – | Dimension `d` of `S_hat`. |
| `LinearDebugConfig.noise_sd` | 0.1 | – | Std of the noise ε. |
| `LinearDebugConfig.n_train` | 10000 | pairs | Training pairs `(φ, S_hat)`. |
| Smoke test | `seed=42`, `n_paths=200` | – | Fast check size; tolerances: martingale 4 SE, noise std 5%, strikes `atol=1e-15`. |
| Notebook paths | `seed=42`, `n_paths=5` | paths | The five parameter vectors inspected in Part A and the five draws in Part B. |
| Notebook replicates | 1000 per parameter vector, `default_rng(123)` | paths | Re-simulation for the statistical checks. |
| Notebook tolerances | CIR mean and `E[S_T]` max &#124;z&#124; < 4; correlation within 0.03 of ρ; residual std within 3% of `noise_sd`; normaltest p > 0.01; `A` variance within 40% of 1/P; truth coverage inside ±2 between 85% and 100% | – | Pass/fail thresholds of the notebook checks. |

## Design decisions

- **Frozen, validated configs:** a run is fully described by `SimulationConfig` (incl. seed) and can be regenerated from its saved JSON; invalid configs fail at construction.
- **Horizon in whole days:** `horizon_days` × `steps_per_day` gives an integer number of steps, no rounding. 567 days = 2.25 years exactly (`d/252` has a finite decimal only when `d` is a multiple of 63), just beyond the longest maturity (2 years); the config rejects grids shorter than that.
- **Separate rng streams:** `SeedSequence(seed).spawn(4)` → prior, paths, truth, linear-debug. Changing the time grid does not change the parameter draws, and `spawn(k)` children do not depend on `k`, so adding a stream leaves earlier ones unchanged.
- **Off-centre ground truth:** θ* sits at `|z| = 0.75` in every coordinate. The centre makes the inverse problem too easy and the border is outside the well-covered prior region. All 32 corners are enumerated (not drawn) so the set is reproducible and covers the whole box.
- **Rejection, not clipping:** truncated draws (prior and reference posterior) are redrawn so no mass piles up on the bounds.
- **Full truncation:** the Euler state `v` stays raw (can recover through mean reversion), `max(v, 0)` is used in drift and diffusion, and the stored variance is floored at 0.
- **Fixed strike grid:** `sigma_ref` uses the geometric centre of the `v_0` prior, so every simulated economy shares the same strikes.
- **Asset axis everywhere:** all arrays carry axis `A`; only `correlated_increments` would need to change for cross-asset correlation.
- **Notebook as a reporter, not a fixer:** `underlying_visualiser.ipynb` only calls the library (`generate`, `generate_linear_debug`, `simulate_paths`); a failing check is printed, never patched. Statistical checks use 1000 replicates per parameter vector because five paths are too few for statistics.
- **Legacy equivalence:** defaults reproduce `legacy/data_generation_underlying.py`. The legacy grid has one step per day, so the smoke test compares with `steps_per_day=1`.
- **Linear debug problem:** known truncated-Gaussian posterior; if flow matching or MCMC cannot recover it, the code has a bug. Nothing is solved in this folder.

## How it fits

- Data flow: `config` → `prior.sample_parameters` → `simulation.simulate_paths`; `strike_grid` from the same config; `ground_truth` reuses `prior_moments`/`log_mask`; `linear_debug` reuses the prior and `ground_truth.corner_phi`. `main.generate` and `main.generate_linear_debug` assemble the outputs.
- Uses: `numpy` only in the library; `main.main` imports `../legacy/data_generation_underlying.py` lazily for the equivalence check. The notebook also needs `pandas`, `scipy`, `matplotlib` and `IPython`.
- Used by: the notebook `underlying_visualiser.ipynb` (imports `config`, `main`, `simulation`); `../mcmc/` (`main.py` and `targets.py` import `config.SimulationConfig`, `linear_debug.phi_box` / `sample_reference_posterior`, `main.generate_linear_debug` and `prior.prior_moments`); `tests/one_asset_model/mcmc/test_dram.py` (imports `SimulationConfig`). Intended consumers of the Heston part are option pricing and flow matching (not rebuilt yet). No pytest suite exists for this folder; `main.py` is the check.
- Only `n_assets = 1` is supported.

## Usage

```
uv run python -m one_asset_model.dataset.main    # smoke test, exits 0 if all checks pass
```
```python
from one_asset_model.dataset.config import SimulationConfig
from one_asset_model.dataset.main import generate, generate_linear_debug

cfg = SimulationConfig(seed=42, n_paths=1000)
out = generate(cfg)               # paths, strikes, ground-truth parameters
lin = generate_linear_debug(cfg)  # linear-Gaussian debugging dataset
```
Notebook: open `underlying_visualiser.ipynb` in Jupyter/VS Code. It finds the repository root itself (the folder holding `pyproject.toml`), so the kernel can start in this folder.

## Maths
See [`notes.tex`](notes.tex).
