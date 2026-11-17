# tests/one_asset_model

Tests for the `one_asset_model` package, one child folder per tested component.

## Contents

| Entry | Description |
|---|---|
| `legacy/` | Tests for `one_asset_model/legacy/`: dataset writer, Fourier pricer, OTFM. |

## How it fits
- Mirrors `../../one_asset_model/`. Tests for the rebuilt `dataset/`, `flow_matching/` and `mcmc/` folders will get matching folders here as they are written.

## Maths
No `notes.tex` at this level; see `legacy/notes.tex`.

## Usage
```
uv run pytest tests/one_asset_model
```
