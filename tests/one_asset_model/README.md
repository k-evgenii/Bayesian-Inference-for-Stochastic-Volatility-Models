# tests/one_asset_model

Tests for the `one_asset_model` package, one child folder per tested component.

## Contents

| Entry | Description |
|---|---|
| `dataset/` | Tests for the v2 dataset in `one_asset_model/dataset/`: linear-Gaussian debug set, exact posterior, storage round trip (`test_linear_gaussian.py`). |
| `dataset_v0/` | Tests for the option layer of the stage-1 dataset `one_asset_model/dataset/dataset_v0/`: characteristic function, COS pricer, surfaces, quote noise (`test_options.py`, with `notes.tex`). |
| `legacy/` | Tests for `one_asset_model/legacy/`: dataset writer, Fourier pricer, OTFM. |
| `mcmc/` | Tests for `one_asset_model/mcmc/`: DRAM sampler (`test_dram.py`). |

## Key functions and classes
None at this level; see the child folders.

## Constants and defaults
None at this level.

## Design decisions
- Mirrors `../../one_asset_model/`. `flow_matching/` has no test folder yet; one is added when its tests are written. `dataset_v0/` is tested only for the option layer (the underlying part is covered by the smoke test `python -m one_asset_model.dataset.dataset_v0.main`); `dataset/` holds the tests of the v2 linear-Gaussian dataset.

## How it fits
- Tests code in `one_asset_model/dataset/` (v2), `one_asset_model/dataset/dataset_v0/` (options), `one_asset_model/legacy/` and `one_asset_model/mcmc/` (the latter also uses the `one_asset_model/dataset/dataset_v0/` config).
- Nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model
```

## Maths
No `notes.tex` at this level; see `dataset_v0/notes.tex`, `legacy/notes.tex` and `mcmc/notes.tex`.
