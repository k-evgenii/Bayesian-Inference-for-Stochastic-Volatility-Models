# tests/one_asset_model/dataset

Unit tests of the v2 dataset in `one_asset_model/dataset/` (phase A, the linear-Gaussian debugging dataset). They use the NumPy backend and fixed seeds, so they run on any machine in a few seconds. The stage-1 option layer is tested in [`../dataset_v0/`](../dataset_v0/README.md).

## Contents

| Entry | Description |
|---|---|
| `test_linear_gaussian.py` | The pytest module, grouped as below. |

## What is covered
- **Prior and corners** (`prior.py`): box centre and half-width, the 32 corners in order, the φ round trip, and agreement with `dataset_v0`.
- **Backend** (`backend.py`): unknown backend rejected, `to_numpy` on NumPy and CuPy arrays.
- **Generation** (`linear_gaussian.py`): shapes, the pure functions against hand formulas, the whole dataset against an independent reference built directly from the seeded RNG, seed and `corner_id` sensitivity, residual noise sd equal to `noise_sd`.
- **Posterior formulas**: the precision form against the Woodbury and Joseph-form updates and against a brute-force joint Gaussian; no data gives the prior; the covariance shrinks as N grows.
- **Calibration**: posterior means over replicated data fall in the 50, 90 and 95% chi-square ellipsoids at the nominal rate.
- **Nesting**: `subset(n)` is the first n rows of the full run and rejects out-of-range n.
- **Storage**: one `.npy` per array plus `meta.json`, plain NumPy files, save and load round trip, `meta.json` keys and values, `build_linear` writing all sizes to a temporary folder.
- **CuPy**: the GPU backend returns NumPy float64 arrays with the right noise level; skipped when CuPy or a GPU is missing.

## How it fits
- Imports `backend`, `build`, `linear_gaussian` and `prior` from `one_asset_model.dataset`. Also needs `scipy`.
- Mirrors `one_asset_model/dataset/` (not `dataset_v0/`); nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model/dataset -q
```
