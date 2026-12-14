# tests/one_asset_model/mcmc_v0

Stage-1 code, kept for reference. The v2 sampler code is being rebuilt in the parent folder.

Unit tests of `one_asset_model/mcmc/mcmc_v0/` (DRAM sampler), finer and heavier than the seconds-long smoke test `uv run python -m one_asset_model.mcmc.mcmc_v0.main`.

## Contents

| File | Description |
|---|---|
| `test_dram.py` | All DRAM tests (below). |
| `notes.tex` | Maths of the tests. |

## Key functions and classes

| Test | Checks |
|---|---|
| `test_log_alpha_second_matches_dense_formula` | `log_alpha_second` equals the full Tierney-Mira ratio with all four proposal densities (guards the inverted-ratio typo in Wang et al. 2020); 50 random SPD cases. |
| `test_log_alpha_second_edges` | `-inf` target at y2 gives `-inf`; a reverse first try that would accept y1 gives `-inf`; `-inf` at y1 is finite. |
| `test_update_moments_matches_np_cov` | Recursive mean/scatter equals batch mean and `np.cov` (200 x 4 draws). |
| `test_plain_mh_on_1d_gaussian` | Plain Metropolis on N(1, 2^2): mean within 4 ESS-based std errors, std within 10%. |
| `test_dram_recovers_truncated_gaussian[corner]` | DRAM on the linear debug posterior (truncated to the prior box), corners 0 and 31: means within 3 combined std errors, stds within 5%. |
| `test_config_validation` | Invalid `DRAMConfig` overrides raise `ValueError`. |
| `test_reproducible_and_stream_separation` | Same seeds give identical chains; a different sampler seed changes it; `n_ref` does not. |

Helper: `_log_alpha1(lp_x, lp_y) -> float`, first-stage log acceptance for a symmetric proposal.

## Constants and defaults

| Constant | Value | Meaning |
|---|---|---|
| Debug-test chain | 100 000 steps, 10 000 burn-in, sampler seed 5 | Known-answer runs. |
| Dataset seed | `SimulationConfig(seed=42)` | Dataset for the debug problem. |
| Corners | 0, 31 | Two of the 2^5 = 32 ground-truth corners. |
| Plain-MH test | 50 000 steps, 2 000 burn-in, `init_scale=1.0`, seed 3 | `use_dr=False`, `use_adapt=False`. |
| Reproducibility test | 2 000 steps, 100 burn-in; `n_ref=20` vs default 100 000 | Small runs. |
| Tolerances | 3 combined std errors (mean), 5% (std); 4 std errors / 10% (1-d) | Pass thresholds. |
| `gamma` in formula test | 0.2 | Second-stage covariance shrink. |

## Design decisions
- Cheap targets with exact answers (1-d Gaussian, linear-Gaussian debug posterior), so failures point to the sampler, not the model.
- Monte Carlo errors use the effective sample size, not the raw chain length.
- The second-stage ratio is tested against a brute-force formula that assumes no proposal cancellations.

## How it fits
- Imports `DRAMConfig` (`mcmc/mcmc_v0/config.py`), `run_dram`, `log_alpha_second`, `update_moments`, `initial_covariance`, `effective_sample_size` (`mcmc/mcmc_v0/dram.py`), `run_linear_debug` (`mcmc/mcmc_v0/main.py`) and `SimulationConfig` (`dataset/dataset_v0/config.py`).
- Nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model/mcmc_v0 -q
```

## Maths
See `notes.tex` here and `one_asset_model/mcmc/mcmc_v0/notes.tex`.
