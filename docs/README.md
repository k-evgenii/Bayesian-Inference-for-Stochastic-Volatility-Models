# docs

Supervisor-style working notes on the asset model and conditional flow matching (CFM), kept outside the code folders.

## Contents

| File | Description |
|---|---|
| `asset_model_cfm_notes.tex` | LaTeX source: Black–Scholes-type asset SDE, Gaussian observation likelihood, how the training set `(θ_j, Ŝ_j)` is generated, and CFM notation. Contains open `TODO`s (index range, eq. (23) of the CFM paper, bibliography). |
| `asset_model_cfm_notes.pdf` | Compiled PDF of the `.tex` file above. |

## How it fits
- Standalone: no code imports anything here.
- It is the source for the Gaussian log-likelihood that the legacy flow-matching code (`../one_asset_model/legacy/otfm_core.py`) refers to, and that the future `mcmc/` baseline will use.

## Maths
There is no separate `notes.tex` here; `asset_model_cfm_notes.tex` is itself the maths.

## Usage
Rebuild the PDF with a LaTeX engine, e.g. `pdflatex asset_model_cfm_notes.tex` from this folder.
