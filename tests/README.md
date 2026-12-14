# tests

`pytest` suite for the project; the folder tree mirrors the code it tests.

## Contents

| Entry | Description |
|---|---|
| `one_asset_model/` | Tests for the `one_asset_model` package: the v2 linear-Gaussian dataset (`dataset/`, `test_linear_gaussian.py`), the stage-1 option layer (`dataset_v0/`), the `legacy/` code, the v2 samplers (`mcmc/`) and the stage-1 DRAM (`mcmc_v0/`). |

## Key functions and classes
None at this level (no test modules here); see the child folders.

## Constants and defaults

| Setting | Value | Meaning |
|---|---|---|
| `testpaths` | `["tests"]` | Where pytest looks for tests (`../pyproject.toml`). |
| `pythonpath` | `["."]` | Repository root on the path, so `one_asset_model...` imports work. |

## Design decisions
- The test tree mirrors the code tree, so each component's tests sit in a matching folder.

## How it fits
- Imports `one_asset_model...` from the repository root.
- Nothing imports from here.

## Usage
```
uv run pytest
```

## Maths
No `notes.tex` at this level; see `one_asset_model/dataset/notes.tex`, `one_asset_model/dataset/dataset_v0/notes.tex`, `one_asset_model/legacy/notes.tex` and `one_asset_model/mcmc/notes.tex`. The option-test maths is in `one_asset_model/dataset/dataset_v0/notes.tex` and in `tests/one_asset_model/dataset_v0/notes.tex`.
