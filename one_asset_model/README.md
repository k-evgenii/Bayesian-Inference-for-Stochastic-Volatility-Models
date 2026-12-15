# one_asset_model

Python package for Bayesian inference of single-asset Heston parameters `(v_0, κ, θ, ξ, ρ)` from the observed spot path and option surfaces. It holds one child folder per algorithm or component.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Empty; marks the folder as a package. |
| `notes.tex` | Maths overview: the Heston SDE and how the child folders fit together. |
| `legacy/` | Original working pipeline (simulator, Fourier and Monte Carlo pricers, dataset writer, OTFM posterior) that we rebuild from. |
| `dataset/` | v2 dataset rebuild (deliberately simple): `backend.py` (NumPy/CuPy switch), `prior.py` (prior box, φ map, 32 corners), `storage.py` (one `.npy` per array plus `meta.json`), `linear_gaussian.py` (phase A: one fixed true parameter, exact Gaussian posterior, nested sizes N = 5000 to 40000), `build.py` (writes the data) and the notebook `explore_linear_gaussian.ipynb` (overview, checks, comparison; saves a PDF). Phase B (Heston paths, hard S-only and easy S+v observations) comes later. |
| `dataset/dataset_v0/` | Stage-1 dataset, kept for reference and for `mcmc/mcmc_v0/`: config, truncated Gaussian prior, Euler path simulation, strike grid, ground-truth corners, linear-Gaussian debugging problem, `generate` pipelines; plus the option layer (Heston characteristic function, COS pricer in NumPy and CuPy, daily option surfaces, masked relative noise, `build_options` writer to disk) and two visual-debugging notebooks (`underlying_visualiser.ipynb`, `options_visualiser.ipynb`). |
| `flow_matching/` | v2 rebuild: `pairs.py` (simulated training pairs, truncated proposal, 80/20 split), `flows.py` (CLFM and OTFM: network, path, pairings, loss, RK4 sampler), `train.py` (trains and samples every method and size), `coverage.py` (coverage over the same 200 repeated datasets as `mcmc/`), and the notebook `compare_flow_matching.ipynb` (the flows against the analytic posterior and the MCMC samplers; saves a PDF). |
| `mcmc/` | v2 rebuild: `loss.py` (the inference problem), `samplers.py` (AM, DR and DRAM), `diagnostics.py`, `run.py` (writes the chains), `coverage.py` (coverage of the intervals over 200 repeated datasets), and the notebook `compare_samplers.ipynb` (the samplers against the analytic posterior across iterations and dataset sizes, plus coverage; saves a PDF). No Heston loss yet. |
| `mcmc/mcmc_v0/` | Stage-1 DRAM sampler (`dram.py`), `config.py`, `targets.py`, `main.py` and the notebook `dram_linear_debug.ipynb`, kept for reference. |
| `studies/` | Reading list (`reading_list.md`, sections A–F, incl. DRAM references) with the agreed observation, pricer and inference design; no code. The root `.gitignore` lists `studies/`, so new files there are not picked up (existing files stay tracked). |

## Key functions and classes
None at package level: `__init__.py` is empty and re-exports nothing. Import from the child folders; see [`dataset/README.md`](dataset/README.md), [`dataset/dataset_v0/README.md`](dataset/dataset_v0/README.md) and [`legacy/README.md`](legacy/README.md).

## Constants and defaults
None at package level. Parameter order `(v_0, kappa, theta, xi, rho)` is used throughout the code. Prior ranges, grid sizes, COS settings, noise level and other defaults are in [`dataset/dataset_v0/README.md`](dataset/dataset_v0/README.md) (stage-1 rebuild), [`dataset/README.md`](dataset/README.md) (v2) and [`legacy/README.md`](legacy/README.md) (original).

## Design decisions
- **One folder per component**: `dataset/`, `flow_matching/`, `mcmc/` and so on, plus `studies/` and `legacy/`, so each method is rebuilt and tested on its own.
- **`legacy/` stays as the reference**: the rebuilt code is checked against it (`dataset/dataset_v0/main.py` smoke test compares draws, paths and strikes with `legacy.data_generation_underlying`).
- **Agreed direction** (see `studies/reading_list.md`): the MCMC baseline and flow matching share the same data and the same option pricer, for a fair comparison. The data and the pricer exist in `dataset/dataset_v0/` (COS method, clean quotes plus a noise overlay); the Heston loss in `mcmc/` and the Heston flow-matching posterior are not built yet; both exist for the linear-Gaussian set.

## How it fits
- `dataset/dataset_v0/` is the first component rebuilt from `legacy/`. Its smoke test imports `legacy.data_generation_underlying` lazily; the notebook `dataset/dataset_v0/underlying_visualiser.ipynb` imports it, and `mcmc/mcmc_v0/` imports `dataset/dataset_v0/`. Its option layer is new (no legacy source) and is tested in `../tests/one_asset_model/dataset_v0/`. The v2 rebuild in `dataset/` (phase A: linear-Gaussian debug set) is tested in `../tests/one_asset_model/dataset/`.
- `mcmc/` holds AM, DR and DRAM and imports `LinearGaussianDataset` from `dataset/` (v2) in `loss.py`; `mcmc/mcmc_v0/` is the stage-1 DRAM and imports the config, prior and linear debug problem from `dataset/dataset_v0/`. Nothing imports `mcmc/` back, except its notebook and tests and `flow_matching/`, which uses `least_squares` and `misfit_covariance` from `mcmc/loss.py` for its proposal box and the interval helpers from `mcmc/coverage.py`.
- `studies/` is reference material; nothing imports it.
- Tests live in `../tests/one_asset_model/`, mirroring this tree (currently `dataset/` for the v2 linear-Gaussian dataset, `dataset_v0/` for the stage-1 option layer, `legacy/`, `flow_matching/` for the v2 flows, `mcmc/` for the v2 samplers and `mcmc_v0/` for the stage-1 DRAM).

## Usage
```python
from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.legacy import data_generation_underlying
```
Option dataset to disk: `uv run python -m one_asset_model.dataset.dataset_v0.build_options --n-paths 10000 --out data/options --backend cupy` (see [`dataset/dataset_v0/README.md`](dataset/dataset_v0/README.md)). The v2 linear-Gaussian datasets: `uv run python -m one_asset_model.dataset.build linear` (see [`dataset/README.md`](dataset/README.md)).
Commands and examples are in the child READMEs; run the tests from the repository root with `uv run pytest`.

## Maths
See [`notes.tex`](notes.tex).
