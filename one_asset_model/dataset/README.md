# one_asset_model/dataset

Synthetic single-asset Heston data: draws parameters from a prior, simulates `(S_t, v_t)` paths, and builds the option strike grid. This is the rebuild of `legacy/data_generation_underlying.py`.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Docstring only; lists the modules. No re-exports, so import from the submodules. |
| `config.py` | Frozen dataclasses (`PriorConfig`, `TimeGridConfig`, `MarketConfig`, `OptionGridConfig`, `SimulationConfig`) holding every modelling assumption; JSON round-trip via `to_dict` / `from_dict`. |
| `prior.py` | Truncated Gaussian prior in φ-space (log for `v_0, κ, θ, ξ`, identity for `ρ`): `log_mask`, `prior_moments`, `sample_parameters`. |
| `simulation.py` | Full-truncation Euler scheme for log-price and variance: `time_grid`, `correlated_increments`, `full_truncation_step`, `simulate_paths`. |
| `strike_grid.py` | `strike_grid(cfg)`: strikes `K[m, j]` on a maturity × standardised-moneyness grid. |
| `main.py` | `generate(cfg)` runs the pipeline end to end; `main()` is a smoke test (shapes, reproducibility, stream separation, martingale, legacy equivalence). |
| `notes.tex` | Maths note for this folder. |

## How it fits
- Data flow: `config` → `prior.sample_parameters` → `simulation.simulate_paths`, with `strike_grid` built from the same config. `main.generate` returns a dict with `parameters`, `prices`, `variances`, `times`, `strikes` and `config`.
- One seed is split into independent prior and path streams, so changing the time grid does not change the parameter draws.
- Defaults reproduce `../legacy/data_generation_underlying.py`; the smoke test imports that module to check equivalence.
- Intended consumers are option pricing, flow matching and MCMC. Those folders are placeholders for now, so nothing imports this package yet.
- Only `n_assets = 1` is supported.

## Maths
See [`notes.tex`](notes.tex).

## Usage
```
uv run python -m one_asset_model.dataset.main    # smoke test, exits 0 if all checks pass
```
```python
from one_asset_model.dataset.config import SimulationConfig
from one_asset_model.dataset.main import generate

out = generate(SimulationConfig(seed=42, n_paths=1000))
```
