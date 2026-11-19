# one_asset_model

Python package for Bayesian inference of single-asset Heston parameters `(v_0, κ, θ, ξ, ρ)` from the observed spot path and option surfaces. It holds one child folder per algorithm or component.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Empty; marks the folder as a package. |
| `notes.tex` | Maths overview: the Heston SDE and how the child folders fit together. |
| `legacy/` | Original working pipeline (simulator, Fourier and Monte Carlo pricers, dataset writer, OTFM posterior) that we rebuild from. |
| `dataset/` | Rebuilt data generation: config, truncated Gaussian prior, Euler path simulation, strike grid, ground-truth corners, linear-Gaussian debugging problem, `generate` pipelines; plus the option layer (Heston characteristic function, COS pricer in NumPy and CuPy, daily option surfaces, masked relative noise, `build_options` writer to disk) and two visual-debugging notebooks (`underlying_visualiser.ipynb`, `options_visualiser.ipynb`). |
| `flow_matching/` | Placeholder (README stub only) for the rebuilt flow-matching posterior. |
| `mcmc/` | DRAM sampler (`dram.py`, target-agnostic), `config.py`, `targets.py` (prior and linear-debug log posteriors), `main.py` (`run_linear_debug` and a known-answer smoke test), and the notebook `dram_linear_debug.ipynb` (inference report: DRAM vs exact posterior over the 32 corners); no Heston target yet. |
| `studies/` | Reading list (`reading_list.md`, sections A–F, incl. DRAM references) with the agreed observation, pricer and inference design; no code. The root `.gitignore` lists `studies/`, so new files there are not picked up (existing files stay tracked). |

## Key functions and classes
None at package level: `__init__.py` is empty and re-exports nothing. Import from the child folders; see [`dataset/README.md`](dataset/README.md) and [`legacy/README.md`](legacy/README.md).

## Constants and defaults
None at package level. Parameter order `(v_0, kappa, theta, xi, rho)` is used throughout the code. Prior ranges, grid sizes, COS settings, noise level and other defaults are in [`dataset/README.md`](dataset/README.md) (rebuilt) and [`legacy/README.md`](legacy/README.md) (original).

## Design decisions
- **One folder per component**: `dataset/`, `flow_matching/`, `mcmc/` and so on, plus `studies/` and `legacy/`, so each method is rebuilt and tested on its own.
- **`legacy/` stays as the reference**: the rebuilt code is checked against it (`dataset/main.py` smoke test compares draws, paths and strikes with `legacy.data_generation_underlying`).
- **Agreed direction** (see `studies/reading_list.md`): the MCMC baseline and flow matching share the same data and the same option pricer, for a fair comparison. The data and the pricer now exist in `dataset/` (COS method, clean quotes plus a noise overlay); the Heston target in `mcmc/` and the flow-matching posterior are not built yet.

## How it fits
- `dataset/` is the first component rebuilt from `legacy/`. Its smoke test imports `legacy.data_generation_underlying` lazily; the notebook `dataset/underlying_visualiser.ipynb` imports it, and `mcmc/` imports `dataset/`. Its option layer is new (no legacy source) and is tested in `../tests/one_asset_model/dataset/`.
- `mcmc/` holds the DRAM sampler and imports the config, prior and linear debug problem from `dataset/` (nothing imports `mcmc/` back yet, except its notebook and tests); `flow_matching/` contains only a `README.md` stub ("filled as we rebuild from `../legacy/`").
- `studies/` is reference material; nothing imports it.
- Tests live in `../tests/one_asset_model/`, mirroring this tree (currently `dataset/` for the option layer, `legacy/` and `mcmc/`).

## Usage
```python
from one_asset_model.dataset.config import SimulationConfig
from one_asset_model.legacy import data_generation_underlying
```
Option dataset to disk: `uv run python -m one_asset_model.dataset.build_options --n-paths 10000 --out data/options --backend cupy` (see [`dataset/README.md`](dataset/README.md)).
Commands and examples are in the child READMEs; run the tests from the repository root with `uv run pytest`.

## Maths
See [`notes.tex`](notes.tex).
