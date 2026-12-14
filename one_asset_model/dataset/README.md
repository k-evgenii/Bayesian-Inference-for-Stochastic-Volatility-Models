# one_asset_model/dataset

The v2 dataset, deliberately simple. Phase A is a linear-Gaussian debugging dataset: one fixed true parameter `x_true` (a corner of the Heston prior box, in φ-space) is observed N times through a fixed random matrix, `y = A x_true + noise`. The posterior is Gaussian and known exactly, so MCMC and flow matching can be checked against it. The sizes N = 5000, 10000, 20000, 30000 and 40000 are nested (each is the first rows of the next), so dataset size is a clean comparison axis.

Phase B (a Heston path dataset with a "hard" observation, the spot path S only, and an "easy" one, S together with the variance v) comes next. The stage-1 code is kept in [`dataset_v0/`](dataset_v0/README.md) for reference and because `mcmc/mcmc_v0/` imports it.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | One-line docstring only. Import from the submodules below. |
| `backend.py` | NumPy / CuPy switch: `array_module(name)`, `to_numpy(a)`. |
| `prior.py` | Prior box, φ map and corners: `NAMES`, `RANGES`, `LOG_SCALE`, `to_phi`, `from_phi`, `prior_moments`, `corners`. |
| `storage.py` | Folder save and load: `save_folder`, `load_folder`. |
| `linear_gaussian.py` | `LinearGaussianConfig`, the maths (`gaussian_prior`, `draw_design_matrix`, `draw_observations`, `gaussian_posterior`) and the wrapper `LinearGaussianDataset` (`generate`, `subset`, `posterior`, `summary`, `save`, `load`). |
| `build.py` | Command line: `build_linear`, `main`. Writes the data only. |
| `explore_linear_gaussian.ipynb` | Loads the five folders; overview table, validity checks, comparison across N. Its last cell saves the PDF below. It has a "2b. What the rows look like" cell: a few rows from each size, plotted against the noise-free signal A x†. |
| `reports/linear_gaussian_overview.pdf` | Six pages (one per size, plus a comparison page), written by the notebook. |
| `notes.tex` | Maths note for this folder. Compile it locally to `notes.pdf`, a git-ignored build product. |
| `dataset_v0/` | Stage-1 dataset code (see its README). |

Every module has three parts: 1. init (constants or config), 2. the algorithms in their purest form (plain functions), 3. short wrappers.

## Data on disk

`uv run python -m one_asset_model.dataset.build linear` writes `data/linear_gaussian/n_05000`, `n_10000`, `n_20000`, `n_30000` and `n_40000` (git-ignored). Each folder holds one `.npy` per array plus `meta.json`:

| File | Shape | Content |
|---|---|---|
| `A.npy` | (20, 5) | Design matrix, i.i.d. `N(0, 1/5)` entries; the same in every folder. |
| `mu_0.npy`, `Sigma_0.npy` | (5,), (5, 5) | Gaussian prior in φ-space. |
| `x_true.npy` | (5,) | True parameter in φ-space. |
| `y.npy` | (N, 20) | Observations `y_k = A x_true + noise`. |
| `post_mean.npy`, `post_cov.npy` | (5,), (5, 5) | Exact posterior given the N rows. |
| `meta.json` | | Config, true and posterior values by parameter name, prior; readable in any editor. |

```python
import numpy as np
from one_asset_model.dataset.linear_gaussian import LinearGaussianDataset

y = np.load("data/linear_gaussian/n_05000/y.npy")                # one array on its own
ds = LinearGaussianDataset.load("data/linear_gaussian/n_05000")  # everything; print(ds) gives a summary
```

## Constants and defaults

| Setting | Value | Meaning |
|---|---|---|
| `corner_id` | 14 | Which of the 32 prior corners is the truth: signs `(-,+,+,+,-)`, physical `v_0 = 0.0667, kappa = 2.812, theta = 0.3066, xi = 0.9805, rho = -0.8188`. |
| corner offset | 0.75 | Corners sit at 75% of the half-width from the box centre (`prior.corners`). |
| `obs_dim` (m) | 20 | Length of one observation. |
| `noise_sd` (σ_n) | 0.1 | Observation noise. |
| `seed` | 42 | One seeded RNG; `A` is drawn first, then all rows. |
| `backend` | `"cupy"` | `"numpy"` also works. The two give different numbers for the same seed. |
| sizes | 5000, 10000, 20000, 30000, 40000 | One run of 40000 rows; each size is the first N rows. |
| Prior box | `v_0` 0.05–0.50, `kappa` 0.05–5, `theta` 0.01–0.50, `xi` 0.05–1.5, `rho` −0.95–0.10 | φ is log for the first four, identity for `rho`. |

## Design decisions
- **Three-part layout** in every module: init, pure algorithms, short wrappers. The maths can be read, and tested, without the wrapper.
- **Nested sizes**: one run draws 40000 rows and each smaller dataset is its first rows. Differences between sizes are then due to N alone, not to a different draw.
- **Untruncated Gaussian prior** centred on the box: the Gaussian likelihood then gives an exactly Gaussian posterior (`dataset_v0` truncates to the box, so its posterior is only known up to truncation).
- **One code path for NumPy and CuPy**: the generation functions take an array module and run unchanged on either; results are copied back to NumPy before use. The backends differ in random streams, so numbers differ between them.
- **One `.npy` file per array**: every array opens with `np.load` and no custom reader; `meta.json` is readable text. The posterior is saved next to the data.
- **Analysis lives in the notebook**: there is no report module; `build.py` only writes data.

## How it fits
- `prior.py` agrees numerically with `dataset_v0.prior.prior_moments` and `dataset_v0.ground_truth.corner_parameters` (tested).
- Tests: `../../tests/one_asset_model/dataset/` (v2) and `../../tests/one_asset_model/dataset_v0/` (stage 1).
- `mcmc/loss.py` imports `LinearGaussianDataset`, and `mcmc/run.py` uses `save_folder`. The flow-matching comparison across N is the other planned consumer.

## Usage
```
uv run python -m one_asset_model.dataset.build linear                      # all five sizes, CuPy
uv run python -m one_asset_model.dataset.build linear --backend numpy --sizes 5000 10000
uv run pytest tests/one_asset_model/dataset -q
```
Then open `explore_linear_gaussian.ipynb`.

## Maths
See [`notes.tex`](notes.tex).
