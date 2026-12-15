# tests/one_asset_model/flow_matching

Unit tests of `one_asset_model/flow_matching/`: the training pairs, the CLFM and OTFM algorithms, training and the coverage experiment. Everything uses tiny datasets, networks and sample counts on CPU with fixed seeds, so the whole folder runs in about ten seconds.

## Contents

| Entry | Description |
|---|---|
| `test_fm_pairs.py` | `pairs.py`: the 80/20 split, the truncated and full prior draws, the summary simulator, the proposal box and `build_pairs`. |
| `test_fm_flows.py` | `flows.py`: the standardiser, the path and its velocity, the random and OT pairings, the RK4 sampler, and training on a toy problem with a known posterior. |
| `test_fm_train.py` | `train.py`: the learning-rate schedule, a tiny `build` (files and shapes), reloading a model, reproducibility. |
| `test_fm_coverage.py` | `coverage.py`: a tiny `build_coverage` run (shapes, lower <= upper). |

## What is covered
- **Split** (`test_fm_pairs.py`): test, val and fit are disjoint and together are exactly 0..n-1, with sizes round(0.2 n) and round(0.1 (n - n_test)); the same seed gives the same split.
- **Proposals** (`test_fm_pairs.py`):
  - truncated draws stay inside the box, and their column means and variances match `scipy.stats.truncnorm`;
  - prior draws have mean mu_0 and sd sqrt(diag(Sigma_0));
  - `proposal_box` is the least-squares estimate -+ box_sd times the misfit sd.
- **Simulator** (`test_fm_pairs.py`): s - theta A^T has mean 0 and sd noise_sd / sqrt(n).
- **`build_pairs`** (`test_fm_pairs.py`): shapes, both proposals, truncated theta inside the box, an unknown proposal raises `ValueError`.
- **Path** (`test_fm_flows.py`): x_0 = z, x_1 = x1 (sigma_min = 0) or sigma_min z + x1; the target velocity is the finite-difference derivative of the path.
- **Pairings** (`test_fm_flows.py`):
  - CLFM returns x1 unchanged;
  - OTFM returns a permutation of the rows of x1;
  - at beta = 0 its cost equals the minimum over all 720 permutations of 6 rows, and is no worse than the identity;
  - at beta = 1e6 it returns x1 unchanged.
- **Sampler** (`test_fm_flows.py`): RK4 is exact for a constant field, and gives x(0) exp(-1) for the field -x (20 steps, 1e-6).
- **Known posterior** (`test_fm_flows.py`): for x ~ N(0, I_5), y = x + 0.5 e, both methods learn p(x | y) = N(0.8 y, 0.2 I): mean error below 0.12, mean sd in (0.36, 0.55).
- **Schedule** (`test_fm_train.py`): the warm-up is linear and the decay ends at 5%.
- **Build** (`test_fm_train.py`): every documented file of a method folder exists with the right shape, as does the pairs folder; a reloaded `model.pt` samples reproducibly; two runs of `train` with one seed have identical loss histories.
- **Coverage** (`test_fm_coverage.py`): `analytic_`, `clfm_` and `otfm_` lower and upper arrays have shape (R, 4, 5) with lower <= upper, `x_true` has shape (5,) and `post_mean` (R, 5).

## How it fits
- Imports `pairs`, `flows`, `train` and `coverage` from `one_asset_model.flow_matching`, `LinearGaussianDataset` from `one_asset_model.dataset` and the loss from `one_asset_model.mcmc`.
- Mirrors `one_asset_model/flow_matching/`; nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model/flow_matching -q
```
