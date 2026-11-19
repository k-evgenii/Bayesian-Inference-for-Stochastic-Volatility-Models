# tests/one_asset_model

Tests for the `one_asset_model` package, one child folder per tested component.

## Contents

| Entry | Description |
|---|---|
| `dataset/` | Tests for the option layer of `one_asset_model/dataset/`: characteristic function, COS pricer, surfaces, quote noise (`test_options.py`, with `notes.tex`). |
| `legacy/` | Tests for `one_asset_model/legacy/`: dataset writer, Fourier pricer, OTFM. |
| `mcmc/` | Tests for `one_asset_model/mcmc/`: DRAM sampler (`test_dram.py`). |

## Key functions and classes
None at this level; see the child folders.

## Constants and defaults
None at this level.

## Design decisions
- Mirrors `../../one_asset_model/`. `flow_matching/` has no test folder yet; one is added when its tests are written. `dataset/` is tested only for the option layer (the underlying part is covered by the smoke test `python -m one_asset_model.dataset.main`).

## How it fits
- Tests code in `one_asset_model/dataset/` (options), `one_asset_model/legacy/` and `one_asset_model/mcmc/` (the latter also uses the `one_asset_model/dataset/` config).
- Nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model
```

## Maths
No `notes.tex` at this level; see `dataset/notes.tex`, `legacy/notes.tex` and `mcmc/notes.tex`.
