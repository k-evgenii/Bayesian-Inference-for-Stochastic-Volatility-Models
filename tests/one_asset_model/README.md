# tests/one_asset_model

Tests for the `one_asset_model` package, one child folder per tested component.

## Contents

| Entry | Description |
|---|---|
| `legacy/` | Tests for `one_asset_model/legacy/`: dataset writer, Fourier pricer, OTFM. |
| `mcmc/` | Tests for `one_asset_model/mcmc/`: DRAM sampler (`test_dram.py`). |

## Key functions and classes
None at this level; see the child folders.

## Constants and defaults
None at this level.

## Design decisions
- Mirrors `../../one_asset_model/`. The rebuilt `dataset/` and `flow_matching/` have no test folder yet; one is added when their tests are written.

## How it fits
- Tests code in `one_asset_model/legacy/` and `one_asset_model/mcmc/` (the latter also uses the `one_asset_model/dataset/` config).
- Nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model
```

## Maths
No `notes.tex` at this level; see `legacy/notes.tex` and `mcmc/notes.tex`.
