# one_asset_model

Python package for Bayesian inference of single-asset Heston parameters `(v_0, κ, θ, ξ, ρ)` from the observed spot path and option surfaces.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | Empty; marks the folder as a package. |
| `notes.tex` | Maths overview: the Heston SDE and how the child folders fit together. |
| `legacy/` | Original working pipeline (simulator, Fourier and Monte Carlo pricers, dataset writer, OTFM posterior) that we rebuild from. |
| `dataset/` | Placeholder for the rebuilt data generation. |
| `flow_matching/` | Placeholder for the rebuilt flow-matching posterior. |
| `mcmc/` | Placeholder for the likelihood-based MCMC baseline. |
| `studies/` | Placeholder for the studies we reference. |

## How it fits
- Layout: one child folder per algorithm or component, plus `studies/` and `legacy/`.
- Today all working code is in `legacy/`; the other child folders contain only a `README.md` stub ("filled as we rebuild from `../legacy/`").
- Tests live in `../tests/one_asset_model/`, mirroring this tree.

## Maths
See [`notes.tex`](notes.tex).

## Usage
Import as `one_asset_model.legacy.<module>`; see [`legacy/README.md`](legacy/README.md) for the commands.
