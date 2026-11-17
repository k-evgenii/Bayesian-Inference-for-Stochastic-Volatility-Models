# one_asset_model

Python package for Bayesian inference of single-asset Heston parameters `(v_0, κ, θ, ξ, ρ)` from the observed spot path and option surfaces.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Empty; marks the folder as a package. |
| `notes.tex` | Maths overview: the Heston SDE and how the child folders fit together. |
| `legacy/` | Original working pipeline (simulator, Fourier and Monte Carlo pricers, dataset writer, OTFM posterior) that we rebuild from. |
| `dataset/` | Rebuilt data generation: config, truncated Gaussian prior, Euler path simulation, strike grid, ground-truth corners, linear-Gaussian debugging problem, `generate` pipelines, and a visual-debugging notebook (`underlying_visualiser.ipynb`). |
| `flow_matching/` | Placeholder for the rebuilt flow-matching posterior. |
| `mcmc/` | Placeholder for the likelihood-based MCMC baseline. |
| `studies/` | Placeholder for the studies we reference. |

## How it fits
- Layout: one child folder per algorithm or component, plus `studies/` and `legacy/`.
- `dataset/` is the first component rebuilt from `legacy/`; its smoke test (`dataset/main.py`) imports `legacy.data_generation_underlying` to check equivalence. Only the notebook `dataset/underlying_visualiser.ipynb` imports `dataset/` so far.
- `flow_matching/`, `mcmc/` and `studies/` contain only a `README.md` stub ("filled as we rebuild from `../legacy/`").
- Tests live in `../tests/one_asset_model/`, mirroring this tree (currently only `legacy/`).

## Maths
See [`notes.tex`](notes.tex).

## Usage
Import as `one_asset_model.dataset.<module>` or `one_asset_model.legacy.<module>`; see [`dataset/README.md`](dataset/README.md) and [`legacy/README.md`](legacy/README.md) for the commands.
