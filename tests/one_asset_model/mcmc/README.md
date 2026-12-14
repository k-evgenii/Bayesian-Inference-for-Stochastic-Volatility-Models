# tests/one_asset_model/mcmc

Unit tests of the v2 code in `one_asset_model/mcmc/`: the loss, AM, DR and DRAM, the diagnostics, the run wrappers and the coverage experiment. They use the N = 5000 linear-Gaussian dataset generated with the NumPy backend and fixed seeds, so each test runs in seconds. The stage-1 tests are in [`../mcmc_v0/`](../mcmc_v0/README.md).

## Contents

| Entry | Description |
|---|---|
| `test_loss.py` | `loss.py`: the misfit forms, the loss against the analytic posterior, the start point and covariance. |
| `test_samplers.py` | `samplers.py`, one step: acceptance probabilities, detailed balance of the second try, the DR step's wiring, the covariance recursion and adaptation. |
| `test_chains.py` | `samplers.py`, whole chains: correctness against the analytic posterior, adaptation from a bad C_0, reproducibility, output format. |
| `test_mcmc_run.py` | `diagnostics.py` and `run.py`: ESS, MCSE, burn-in, acceptance, loss evaluations, and the saved chain folders. |
| `test_coverage.py` | `coverage.py`: intervals, hits, the binomial band, replicate noise, calibration of the analytic intervals, and a tiny `build_coverage` run. |

## What is covered
- **Loss** (`test_loss.py`):
  - the all-rows and sample-mean misfits differ by a constant;
  - L(x) − L(μ_N) = ½ (x − μ_N)ᵀ Σ_N⁻¹ (x − μ_N), which is completing the square;
  - `least_squares` has zero gradient of the misfit, and `misfit_covariance` is close to Σ_N;
  - an unknown `likelihood` is rejected.
- **Acceptance probabilities**:
  - `metropolis_prob` is 1 when the loss decreases and exp(−increase) otherwise;
  - `dr_prob` equals the brute-force formula with all four Gaussian densities written out, including the second-stage ones;
  - `dr_prob` is 0 when α₁(y₂, y₁) = 1;
  - detailed balance of the second try on a non-Gaussian (quartic) target: π(x) q₁(y₁|x)(1 − α₁(x, y₁)) q₂(y₂|x) α₂ is unchanged when x and y₂ swap, at 200 random points. This checks the property DR needs, independently of the formula.
- **The DR step** (`dr_step`), with a loss that rejects every move: the first tries have covariance C, the second tries C / dr_scale², and `dr_prob` receives C⁻¹.
- **Covariance** (`test_samplers.py`):
  - the `update_mean_cov` recursion equals `np.mean` and `np.cov` of the history;
  - `adapted_cov` is s_d · Cov + s_d ε I;
  - for AM and DRAM, `cov_trace` is C_0 at every t ≤ t0 and s_d · Cov(x_0..x_{t−1}) + s_d ε I at t0 + 1, t0 + 2 and the last step (recorded at every step);
  - DR keeps C fixed, and AM never has a second try.
- **Correctness** (`test_chains.py`):
  - on the N = 5000 problem each sampler's post-burn-in mean is within a few MCSE of μ_N, its sd within 10% and its correlations within 0.1;
  - on a 1-D N(0, 1) target all three recover mean 0 and variance 1;
  - with the same too-wide fixed C, DR accepts more often than plain Metropolis (Peskun).
  - adaptation repairs a bad start: from C_0 = diag(Σ_N)/25 (relative error 0.97), AM's and DRAM's learned C_t / s_d ends within 20% of Σ_N.
- **Reproducibility** (`test_chains.py`):
  - the same seed gives an identical chain, a different seed a different one;
  - the prefix property: a short chain equals the first steps of a longer one;
  - both loss forms give the same chain.
- **Output format** (`test_chains.py`): shapes and dtypes, `stage` takes only the values 0, 1, 2, a stage-1 move goes to the first try and a stage-2 move to the second.
- **Diagnostics** (`test_mcmc_run.py`):
  - batch-means ESS is about n for independent samples, and about n(1−ρ)/(1+ρ) for an AR(1) chain with ρ = 0.9;
  - MCSE is sd/√ESS; burn-in keeps the second half; acceptance and loss-evaluation counts on hand-made arrays.
- **Run** (`test_mcmc_run.py`): `build` writes one folder per sampler with exactly the six `.npy` files and `meta.json`, they load back equal to a direct `run_chain`, and no file is left open.
- **Coverage** (`test_coverage.py`):
  - `central_interval` of 10^6 N(0, 1) draws is ∓z_q for q = 0.5, 0.8, 0.9, 0.95;
  - `analytic_interval` is μ ∓ 1.959964 sd at q = 0.95;
  - `covers` counts the end points as inside and rejects points just outside;
  - `binomial_band(0.95, 200)` is 1.96 √(0.95 · 0.05 / 200);
  - `replicate_rows` has shape (n, m), is reproducible per seed, differs between seeds, and averages to A x_true;
  - over 2000 replicates the analytic intervals cover at q within 3 binomial sd, for every q and parameter (no MCMC);
  - `build_coverage` on a tiny dataset writes both size folders with arrays of shape (R, 4, 5), `levels`, `x_true`, `post_mean` and lower ≤ upper.

## How it fits
- Imports `loss`, `samplers`, `diagnostics`, `run` and `coverage` from `one_asset_model.mcmc`, and `LinearGaussianDataset` from `one_asset_model.dataset`.
- Mirrors `one_asset_model/mcmc/` (not `mcmc_v0/`); nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model/mcmc -q
```
