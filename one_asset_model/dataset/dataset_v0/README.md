# one_asset_model/dataset/dataset_v0

> Stage-1 dataset code, kept for reference and for `mcmc/mcmc_v0/`. Moved here from `one_asset_model/dataset/` on branch `one-asset-model-v2`; the v2 rebuild lives in the parent folder.

Synthetic single-asset Heston data: draws parameters from a prior, simulates `(S_t, v_t)` paths, builds the option strike grid, prices daily option surfaces exactly (COS method, NumPy or CuPy), adds relative noise under a boolean mask, and provides the known-answer test sets (32 ground-truth corners and a linear-Gaussian debugging problem). The path part is the rebuild of `legacy/data_generation_underlying.py`; the option layer is new (no legacy source).

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Package docstring only, no re-exports, so import from the submodules listed below. The docstring lists only `config`, `prior`, `simulation`, `strike_grid` and `main`; it predates `ground_truth`, `linear_debug` and the option modules. |
| `config.py` | Frozen dataclasses (`PriorConfig`, `TimeGridConfig`, `MarketConfig`, `OptionGridConfig`, `GroundTruthConfig`, `LinearDebugConfig`, `COSConfig`, `ObservationConfig`, `OptionNoiseConfig`, `SimulationConfig`) holding every modelling assumption; validation in `__post_init__`; JSON round-trip via `to_dict` / `from_dict`. |
| `prior.py` | Truncated Gaussian prior in φ-space (log for `v_0, κ, θ, ξ`, identity for `ρ`): `log_mask`, `prior_moments`, `sample_parameters`. |
| `simulation.py` | Full-truncation Euler scheme for log-price and variance: `time_grid`, `correlated_increments`, `full_truncation_step`, `simulate_paths`. |
| `strike_grid.py` | `strike_grid(cfg)`: strikes `K[m, j]` on a maturity × standardised-moneyness grid. |
| `ground_truth.py` | Known-answer parameters θ*: the 2⁵ = 32 corners at `offset` × half-width from the prior centre, and `n` rows cycling through them: `corner_phi`, `corner_parameters`, `ground_truth_parameters`. |
| `linear_debug.py` | Linear-Gaussian debugging problem `S_hat = A φ + ε` with an exactly known (box-truncated Gaussian) posterior: `phi_box`, `design_matrix`, `make_training_pairs`, `make_test_observations`, `gaussian_posterior`, `sample_reference_posterior`. |
| `heston_cf.py` | Heston characteristic function of the log-return and its first two cumulants (NumPy): `heston_cf`, `log_return_cumulants`. |
| `cos_method.py` | COS (Fourier-cosine) put pricer, NumPy: `put_coefficients`, `cos_put_rows`. |
| `cos_method_cupy.py` | Line-for-line CuPy (GPU) duplicate of `heston_cf.py` + `cos_method.py`; its `cos_put_rows` moves inputs to the GPU and returns a NumPy array. Keep the three files in sync. |
| `option_surfaces.py` | Clean out-of-the-money quotes for every path, date, maturity and strike: `observation_days`, `strike_ratios`, `otm_quotes`, `price_surfaces`. |
| `option_noise.py` | Boolean noise mask and relative log-noise: `noise_mask`, `add_relative_noise`. |
| `build_options.py` | Writes the option dataset to disk (clean quotes, mask, noisy quotes, small arrays, `config.json`): `build`, `cli`. |
| `main.py` | `generate(cfg)` (Heston dataset, no options), `generate_linear_debug(cfg)` (debugging dataset), and `main()` smoke test (also builds a tiny option dataset). |
| `OPTIONS_TASK.md` | Step-by-step task file (decisions, ground rules, steps) from which the option layer was built; a planning record, not code. |
| `underlying_visualiser.ipynb` | Visual and numerical debugging notebook (stored with outputs). Part A: five Heston paths plus checks (mean reversion, martingale, correlation, truncation vs Feller ratio). Part B: five draws of the linear debug model, residual and posterior-coverage checks. Reports failing checks, never patches library code. |
| `options_visualiser.ipynb` | Visual and numerical debugging notebook of the option layer (stored with outputs), on the same five paths: surfaces vs variance path, snapshots, heat map, noise histogram and mask, COS accuracy vs a high-accuracy run, 10 hard checks, CuPy/NumPy timing table. Reports failing checks, never patches library code. |
| `notes.tex` | Maths note for this folder. Compile it locally to `notes.pdf`, which is a build product: git-ignored and not tracked. |

## Key functions and classes

Shapes: `n` = paths, `A` = assets (1), `P` = 5 parameters (`v_0, kappa, theta, xi, rho`), `T = n_steps + 1` time points, `M` maturities, `J` z-values, `D` observation days (surfaces per path), `N` = COS terms, `K = 2^P = 32` corners, `d` = `obs_dim`.

### `config.py`
| Name | Description |
|---|---|
| `PriorConfig` | `names`, `ranges`, `log_params`, `truncation`; checks lengths, `lo < hi`, `log_params ⊆ names`, `truncation > 0`. |
| `TimeGridConfig` | `horizon_days`, `trading_days_per_year`, `steps_per_day`; properties `steps_per_year`, `n_steps`, `horizon` (years). |
| `MarketConfig` | `S_0`, `drift` (r − q), `rate` (r; dividend yield q = rate − drift). |
| `OptionGridConfig` | `maturities` (years), `z_grid`. |
| `GroundTruthConfig` | `offset`, `n_parameters`. |
| `LinearDebugConfig` | `obs_dim`, `noise_sd`, `n_train`. |
| `COSConfig` | `n_terms` (N, ≥ 16), `range_multiplier` (L > 0), `c2_floor` (> 0). |
| `ObservationConfig` | `every_days` (≥ 1): a surface every this many trading days. |
| `OptionNoiseConfig` | `sd` (≥ 0), `noisy_fraction` (in [0, 1]). |
| `SimulationConfig` | `seed`, `n_paths`, `n_assets` + the nine sub-configs. Raises `ValueError` if `offset >= truncation` or `n_paths < 1`; `NotImplementedError` if `n_assets != 1`. `to_dict() -> dict`, `from_dict(d) -> SimulationConfig` (restores tuples after JSON). |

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
| `strike_grid(cfg) -> (M, J)` | `K = F(tau) exp(z sigma_ref sqrt(tau))` with `F(tau) = S_0 exp(drift tau)`, `sigma_ref = sqrt(exp(mu_{v_0}))`; same grid for every simulated economy. |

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

### `heston_cf.py` (same functions in `cos_method_cupy.py`)
| Signature | Description |
|---|---|
| `heston_cf(w, v, tau, kappa, theta, xi, rho, mu) -> complex array` | `E[exp(i w ln(S_T/S_t))]` given the variance `v` now (Fang & Oosterlee 2008); all arguments broadcast. |
| `log_return_cumulants(v, tau, kappa, theta, xi, rho, mu) -> (c1, c2)` | Mean and variance of the log-return, broadcast shape. Uses `theta (4 e1 - 5)` in `c2` (the paper's `6 e1 - 7` is a typo, checked against the characteristic function). |

### `cos_method.py` (CuPy twin: `cos_method_cupy.py`)
| Signature | Description |
|---|---|
| `put_coefficients(a, b, n_terms) -> (w, U)`, each `(..., N)` | Frequencies `w_k = kπ/(b−a)` and put payoff coefficients `U_k`; `a, b` have shape `(..., 1)`. |
| `cos_put_rows(v (c,D,1), tau (1,1,M), kappa, theta, xi, rho (c,1,1), ratios (1,1,M,J), mu, r, n_terms, L, c2_floor) -> (c, D, M, J)` | Put prices per unit spot for every strike ratio; not clipped to no-arbitrage bounds. Loops over the `J` strikes to keep memory at `(c, D, M, N)`. The CuPy version has the same signature and returns NumPy (and frees the GPU memory pool). |

### `option_surfaces.py`
| Signature | Description |
|---|---|
| `observation_days(cfg) -> (D,) int` | Trading days `every, 2·every, …` up to the horizon (day `d` = Euler step `d · steps_per_day`). |
| `strike_ratios(cfg) -> (M, J)` | `K / S_0`; same on every date because strikes are re-centred on the current spot. |
| `otm_quotes(cfg, puts (c,D,M,J)) -> (c,D,M,J)` | Clips puts to the no-arbitrage bounds; put for `z < 0`, call (put-call parity) for `z >= 0`. |
| `price_surfaces(cfg, variances (n,A,T), parameters (n,A,5), backend="numpy", chunk_paths=None, out=None) -> (n, A, D, M, J)` | Clean quotes per unit spot, in path chunks; `out` may be a memory map. Raises `NotImplementedError` if `A != 1`, `ValueError` for a bad backend or parameter columns, `FloatingPointError` for non-finite quotes. |

### `option_noise.py`
| Signature | Description |
|---|---|
| `noise_mask(noise, shape, rng) -> bool array` | True with probability `noisy_fraction` per quote. |
| `add_relative_noise(noise, clean, mask, rng) -> array` | `clean · exp(sd · ε)` where the mask is True, `clean` elsewhere; `ε` is drawn for every quote. |

### `build_options.py`
| Signature | Description |
|---|---|
| `build(cfg, out_dir, backend="cupy", verbose=False) -> dict` | Runs `generate`, `price_surfaces` (into memory maps), adds noise in chunks of `NOISE_CHUNK` paths, saves everything (files under Usage). Returns the arrays by key; `quotes_clean`, `noise_mask`, `quotes` are memory maps `(n, A, D, M, J)`, `config` is `cfg.to_dict()`. |
| `cli() -> int` | Command line `--n-paths`, `--out`, `--backend`, `--seed`; builds verbosely and prints array shapes. |

### `main.py`
| Signature | Description |
|---|---|
| `generate(cfg) -> dict` | Keys: `parameters (n, A, 5)`, `prices (n, A, T)`, `variances (n, A, T)`, `times (T,)`, `strikes (M, J)`, `truth_parameters (n_truth, A, 5)`, `truth_corner_id (n_truth,)`, `config` (dict). Does not price options. |
| `generate_linear_debug(cfg) -> dict` | Keys: `A (d, P)`, `phi_train (n_train, P)`, `s_hat_train (n_train, d)`, `phi_star (K, P)`, `s_hat_test (K, d)`, `post_mean (K, P)`, `post_cov (P, P)`. |
| `main() -> int` | Smoke test; prints PASS/FAIL per check, returns 0 if all pass. |
| `_streams(cfg)`, `_same(a, b)` | Private: seed → 6 generators (prior, paths, truth, linear debug, option mask, option noise); exact equality of parameters, prices, variances. `build_options` and the options notebook import `_streams`. |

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
| `MarketConfig.rate` | 0.0 | 1/year | Risk-free rate `r` used to discount option prices; `q = rate − drift`. |
| `OptionGridConfig.maturities` | 0.05, 0.10, 0.25, 0.50, 1.00, 2.00 | years | ≈ 2.5 weeks to 2 years. |
| `OptionGridConfig.z_grid` | −2, −1.25, −0.5, 0, 0.5, 1.25, 2 | std devs | Standardised moneyness; 0 = at-the-money-forward. |
| `GroundTruthConfig.offset` | 0.75 | half-widths σ_i | Distance of θ* from the prior centre. |
| `GroundTruthConfig.n_parameters` | 10000 | rows | = 312 × 32 + 16, so 16 corners appear 313 times; minimum 32. |
| `LinearDebugConfig.obs_dim` | 20 | – | Dimension `d` of `S_hat`. |
| `LinearDebugConfig.noise_sd` | 0.1 | – | Std of the noise ε. |
| `LinearDebugConfig.n_train` | 10000 | pairs | Training pairs `(φ, S_hat)`. |
| `COSConfig.n_terms` | 2048 | terms | COS terms `N` (minimum 16); measured max error 1e-5 (units of spot) with `L = 48`. |
| `COSConfig.range_multiplier` | 48.0 | – | `L`: truncation interval `c1 ∓ L √|c2|`, widened by the strikes. |
| `COSConfig.c2_floor` | 1e-10 | variance | Lower bound on `|c2|` so the interval never collapses. |
| `ObservationConfig.every_days` | 1 | trading days | Daily surfaces: `D = 567` dates (days 1..567). |
| Surface size | 6 maturities × 7 z-values | 42 quotes/date | Quotes are per unit spot (dimensionless): put for `z < 0`, call for `z >= 0`. |
| `OptionNoiseConfig.sd` | 0.005 | log-units | 0.5% relative error; `sd = 0` means no noise. |
| `OptionNoiseConfig.noisy_fraction` | 1.0 | – | Probability a quote is perturbed (1 = all). |
| `build_options.NOISE_CHUNK` | 100 | paths | Noise chunk size; the result does not depend on it. |
| `build_options` CLI | `--n-paths` = 1000 (config default), `--out data/options`, `--backend cupy`, `--seed` = 42 | – | `data/` is git-ignored. |
| `price_surfaces` `chunk_paths` | `1.5e9 // (D·M·N·16·8)` | paths | Default chunk: complex work arrays of about 1.5 GB. |
| Smoke test | `seed=42`, `n_paths=200` | – | Fast check size; tolerances: martingale 4 SE, noise std 5%, strikes `atol=1e-15`. |
| Smoke test, option build | 4 paths, `every_days=63` (9 surfaces), `N=256`, `L=12`, `noisy_fraction=0.5`, NumPy backend | – | Tiny build, run twice to check reproducibility. |
| Underlying notebook paths | `seed=42`, `n_paths=5` | paths | The five parameter vectors inspected in Part A and the five draws in Part B. |
| Underlying notebook replicates | 1000 per parameter vector, `default_rng(123)` | paths | Re-simulation for the statistical checks. |
| Underlying notebook tolerances | CIR mean and `E[S_T]` max &#124;z&#124; < 4; correlation within 0.03 of ρ; residual std within 3% of `noise_sd`; normaltest p > 0.01; `A` variance within 40% of 1/P; truth coverage inside ±2 between 85% and 100% | – | Pass/fail thresholds of the notebook checks. |
| Options notebook | `seed=42`, `n_paths=5`; accuracy reference `N=8192`, `L=96`; noise mean within 4 SE of 0, std within 2% of `sd` | – | Same five paths as the underlying notebook; 10 hard checks. |

## Design decisions

- **Frozen, validated configs:** a run is fully described by `SimulationConfig` (incl. seed) and can be regenerated from its saved JSON; invalid configs fail at construction.
- **Horizon in whole days:** `horizon_days` × `steps_per_day` gives an integer number of steps, no rounding. 567 days = 2.25 years exactly (`d/252` has a finite decimal only when `d` is a multiple of 63), just beyond the longest maturity (2 years).
- **Separate rng streams:** `SeedSequence(seed).spawn(6)` → prior, paths, truth, linear-debug, option mask, option noise. Changing the time grid does not change the parameter draws, and `spawn(k)` children do not depend on `k`, so adding the two option streams left the first four (and all existing data) unchanged. Mask and noise have their own streams, so changing the mask never moves the paths or the noise values.
- **Off-centre ground truth:** θ* sits at `|z| = 0.75` in every coordinate. The centre makes the inverse problem too easy and the border is outside the well-covered prior region. All 32 corners are enumerated (not drawn) so the set is reproducible and covers the whole box.
- **Rejection, not clipping:** truncated draws (prior and reference posterior) are redrawn so no mass piles up on the bounds.
- **Full truncation:** the Euler state `v` stays raw (can recover through mean reversion), `max(v, 0)` is used in drift and diffusion, and the stored variance is floored at 0.
- **Fixed strike grid:** `sigma_ref` uses the geometric centre of the `v_0` prior, so every simulated economy shares the same strikes.
- **Asset axis everywhere:** all arrays carry axis `A`; only `correlated_increments` would need to change for cross-asset correlation. The option layer supports `A = 1` only.
- **Clean quotes first, noise as an overlay:** `quotes_clean` is exact; `quotes` is derived from it with a boolean `noise_mask`. `eps` is drawn for every quote and used only where the mask is True, and noise is drawn in path order, so the result depends on neither the mask nor the chunk size.
- **Relative noise:** `clean · exp(sd ε)` gives every quote the same percentage error, keeps prices positive and leaves exact zeros at zero. The underlying is meant to get noise of the same form and size later (not built).
- **Markov surfaces:** a surface depends on the path only through `v_t` and the four parameters, so each date is priced independently from the stored variance. Strikes are re-centred on the current spot and maturities are constant, so every date has the same `(M, J)` shape and quotes are per unit spot (absolute price = quote · `S_t`).
- **Out-of-the-money quotes:** puts for `z < 0`, calls (via put-call parity) for `z >= 0`, clipped to the no-arbitrage bounds; this removes the tiny negative values the COS sum can give far out of the money.
- **COS settings tuned for this prior:** about a quarter of the prior draws have Feller ratio below 0.1, and there the error is set by `L`, not `N` (they must grow together). Hence `N = 2048`, `L = 48` instead of the paper's ≈ 200 terms, `L = 12`. The largest errors sit in paths with a tiny Feller ratio.
- **NumPy and CuPy duplicates:** CuPy on the GPU is the production backend (about 33× faster than one NumPy core for daily surfaces: 0.078 vs 2.61 s per path, so 10,000 paths ≈ 13 min vs 7.3 h; measured 2026-11-19 in the options notebook). The NumPy files are the same code for reading, testing and CPU use; keep them in sync. CuPy is imported only when `cos_method_cupy` is.
- **Disk-backed quotes:** the three `(n, A, D, M, J)` arrays are written through `.npy` memory maps (readable with `np.load`), so they can exceed RAM; pricing fills the clean map in place.
- **Notebooks as reporters, not fixers:** `underlying_visualiser.ipynb` and `options_visualiser.ipynb` only call the library; a failing check is printed, never patched. Statistical checks use many replicates because five paths are too few for statistics.
- **Legacy equivalence:** defaults reproduce `legacy/data_generation_underlying.py`. The legacy grid has one step per day, so the smoke test compares with `steps_per_day=1`.
- **Linear debug problem:** known truncated-Gaussian posterior; if flow matching or MCMC cannot recover it, the code has a bug. Nothing is solved in this folder.

## How it fits

- Data flow: `config` → `prior.sample_parameters` → `simulation.simulate_paths`; `strike_grid` from the same config; `ground_truth` reuses `prior_moments`/`log_mask`; `linear_debug` reuses the prior and `ground_truth.corner_phi`. `main.generate` and `main.generate_linear_debug` assemble the outputs.
- Option flow: `main.generate` (variances, parameters) → `option_surfaces.price_surfaces` (uses `strike_grid` and `cos_method` or `cos_method_cupy`, which use `heston_cf`) → `option_noise` (streams 5 and 6 of `main._streams`) → `build_options.build` writes to disk.
- Uses: `numpy` in the library; `cupy` only for the `"cupy"` backend (a dependency in `pyproject.toml`); `main.main` imports `../../legacy/data_generation_underlying.py` lazily for the equivalence check. The notebooks also need `pandas`, `scipy`, `matplotlib` and `IPython`.
- Used by: the notebook `underlying_visualiser.ipynb` (imports `config`, `main`, `simulation`); `options_visualiser.ipynb` (imports `config`, `main`, `option_noise`, `option_surfaces`); `../../mcmc/mcmc_v0/` (`main.py` and `targets.py` import `config.SimulationConfig`, `linear_debug.phi_box` / `sample_reference_posterior`, `main.generate_linear_debug` and `prior.prior_moments`); `tests/one_asset_model/mcmc_v0/test_dram.py` (imports `SimulationConfig`); `tests/one_asset_model/dataset_v0/test_options.py` (option layer). Intended consumers of the Heston and option data are the MCMC Heston target and flow matching (not built yet).
- Checks: the smoke test `main.py`, plus the pytest suite for the option layer (the underlying part has no pytest suite).
- Only `n_assets = 1` is supported.

## Usage

```
uv run python -m one_asset_model.dataset.dataset_v0.main    # smoke test, exits 0 if all checks pass
uv run pytest tests/one_asset_model/dataset_v0 -q   # option-layer unit tests
uv run python -m one_asset_model.dataset.dataset_v0.build_options --n-paths 10000 --out data/options --backend cupy
```
`build_options` writes into `--out`:
- `quotes_clean.npy`, `noise_mask.npy`, `quotes.npy`: each `(n, A, D, M, J)` (clean quotes, bool mask, observed quotes).
- Small arrays: `parameters`, `prices`, `variances`, `times`, `obs_days (D,)` trading days, `obs_steps (D,)` same days as Euler indices, `obs_times (D,)` years, `strike_ratios (M, J)`, `is_call (J,)`, `truth_parameters`, `truth_corner_id`.
- `config.json`: `cfg.to_dict()`, so the run can be rebuilt.

```python
from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.main import generate, generate_linear_debug
from one_asset_model.dataset.dataset_v0.option_surfaces import price_surfaces

cfg = SimulationConfig(seed=42, n_paths=1000)
out = generate(cfg)               # paths, strikes, ground-truth parameters
lin = generate_linear_debug(cfg)  # linear-Gaussian debugging dataset
quotes = price_surfaces(cfg, out["variances"], out["parameters"], backend="numpy")   # (n, 1, D, M, J)
```
Notebooks: open `underlying_visualiser.ipynb` or `options_visualiser.ipynb` in Jupyter/VS Code. They find the repository root themselves (the folder holding `pyproject.toml`), so the kernel can start in this folder.

## Maths
See [`notes.tex`](notes.tex).
