# one_asset_model/legacy

The original single-asset Heston pipeline: simulate paths, price option surfaces, write datasets, train an OT flow-matching posterior.

## Contents

| File | Description |
|---|---|
| `__init__.py` | Empty; package marker. |
| `data_generation_underlying.py` | Parameter names/prior bounds, option grid (`MATURITIES`, `Z_GRID`), `sample_parameters`, and the full-truncation Euler–Maruyama simulator `euler_maruyama_sim`. |
| `data_generation_options.py` | Fourier Heston call pricer (Gao–Hyndman, Gauss–Legendre: `heston_call`, `heston_put`) and the Lewis-form panel pricer `heston_call_surface` used for dataset labels. |
| `mc_pricer.py` | Nested Monte Carlo surface labeller on the GPU (`mc_price_surface`), antithetic, with standard errors. |
| `dataset.py` | Combines simulator and pricer into a dataset directory: `DatasetConfig`, `generate_dataset`, `load_dataset`, Feller-floor prior, no-arbitrage `valid` mask. |
| `otfm_core.py` | OTFM algorithm: parameter transform, observation noise, condition encoder, vector-field network, loss, RK4 posterior sampler. |
| `otfm_train.py` | Training and evaluation: splits, EMA, checkpoints, calibration diagnostics (coverage, rank KS, relative RMSE, contraction). |
| `otfm_plan.md` | Original proposal and build plan; written earlier, so some file names and "next step" items are out of date. |
| `two_heston_samples.ipynb` | Notebook (course micro-project) simulating and plotting two Heston samples. |
| `notes.tex` | The maths of the modules above. |

## How it fits
- Data flow: `data_generation_underlying` → (`data_generation_options` or `mc_pricer`) → `dataset` → dataset directory → `otfm_train` (uses `otfm_core`).
- `otfm_core` takes the prior bounds from `data_generation_underlying`; `mc_pricer` imports `MATURITIES` from it.
- Tested by `../../tests/one_asset_model/legacy/`.
- Source material for the rebuilt `../dataset/`, `../flow_matching/` and `../mcmc/`.

## Maths
See [`notes.tex`](notes.tex).

## Usage
Run from the repository root:
```
uv run python -m one_asset_model.legacy.dataset --n-samples 10000 --out data/heston_fourier_n10000 [--labeller mc] [--workers N]
uv run python -m one_asset_model.legacy.otfm_train --dataset data/heston_fourier_n10000 --out data/runs/otfm_fourier
uv run python -m one_asset_model.legacy.otfm_train --dataset ... --epochs 3 --max-train-samples 1000   # quick run
uv run python -m one_asset_model.legacy.data_generation_underlying                                       # smoke test
```
Main classes/functions: `DatasetConfig`, `generate_dataset`, `euler_maruyama_sim`, `heston_call`, `BoundedParameterTransform`, `ConditionalVectorField`, `fit`, `evaluate`.
