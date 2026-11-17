# tests/one_asset_model/legacy

`pytest` checks for the modules in `one_asset_model/legacy/`.

## Contents

| File | Description |
|---|---|
| `test_dataset.py` | `dataset.py`: shapes and ranges, Feller floor, worker-count independence, seed sensitivity, input validation, Monte Carlo vs Fourier labeller. |
| `test_heston_pricer.py` | `data_generation_options.py`: Gao–Hyndman Table 4.1, quadrature convergence, put–call parity, strike monotonicity, Monte Carlo cross-check, Black–Scholes limits (short maturity, small `ξ`), no-arbitrage on prior draws. |
| `test_otfm.py` | `otfm_core.py` and `otfm_train.py`: transform round trip, noise statistics, condition tensor, flow matching on a toy Gaussian with a known posterior, sampling, splits, tiny end-to-end run. |
| `notes.tex` | The maths behind each test. |

## How it fits
- Imports `one_asset_model.legacy.{dataset, data_generation_options, data_generation_underlying, otfm_core, otfm_train}`.
- `test_otfm.py` builds a tiny dataset with `generate_dataset`; the `mc` tests in `test_dataset.py` run torch (GPU if present).
- No `__init__.py`; nothing imports from here.

## Maths
See [`notes.tex`](notes.tex).

## Usage
```
uv run pytest tests/one_asset_model/legacy
uv run pytest tests/one_asset_model/legacy/test_heston_pricer.py
```
