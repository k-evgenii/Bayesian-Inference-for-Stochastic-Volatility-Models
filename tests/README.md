# tests

`pytest` suite for the project; the folder tree mirrors the code it tests.

## Contents

| Entry | Description |
|---|---|
| `one_asset_model/` | Tests for the `one_asset_model` package (currently only its `legacy/` code). |

## How it fits
- Configured in `../pyproject.toml` (`testpaths = ["tests"]`, `pythonpath = ["."]`), so tests import `one_asset_model...` from the repository root.
- Nothing imports from here.

## Maths
No `notes.tex` at this level; see `one_asset_model/legacy/notes.tex` for the test maths.

## Usage
```
uv run pytest
```
