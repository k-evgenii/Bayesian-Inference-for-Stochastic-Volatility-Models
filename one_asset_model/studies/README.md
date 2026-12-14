# one_asset_model/studies

Studies and papers we reference for the single-asset Heston model: currently one reading list covering the option pricer, observation noise, the MCMC baseline and flow matching. No code, no `notes.tex`.

## Contents

| Entry | Description |
|---|---|
| `README.md` | This file. |
| `reading_list.md` | Annotated reading list (20 references in sections A–F) with the agreed design it supports and a reading order. |

Local only, not tracked by git (`.gitignore` ignores `studies/`): `2507.08482v1.pdf` and `Flow_matching.pdf` (papers not yet reviewed), the Wang et al. (2020) PDF cited as entry 19, and `cos_method_explained.tex` with its LaTeX build files.

## Key functions and classes
None; the folder holds no code.

## Constants and defaults
None in code. The only numeric value is a design proposal in `reading_list.md`:

| Value | Unit | Meaning |
|---|---|---|
| `s = 0.02` | implied-volatility units | Proposed noise level on option quotes (not implemented yet). |

## Design decisions
Recorded in `reading_list.md` as "agreed design (to be implemented next)":
- **Observations** are exact log-returns plus option quotes with noise on implied volatility. Exact prices would reveal `v_t` and remove the filtering problem.
- **Clean option price**: the Heston (1993) formula in the Albrecher et al. (2007) form, used for both the data and the MCMC likelihood, so both methods share one pricing function `g`. The Monte Carlo pricer is kept only as a validation check.
- **MCMC baseline**: particle marginal Metropolis–Hastings, with a particle filter for the hidden `v_t`.
- **OTFM**: flow matching conditioned on the data (likelihood-free).
- **DRAM first**: the AM, DR and DRAM samplers (section F) are built first, on the linear-Gaussian dataset; PMMH stays the planned baseline once a particle filter exists.
- Entry 19 (Wang et al.) is application only; the list flags errors in its formulas, so take no formulas from it.

## Reading list at a glance

| Section | Topic | Entries |
|---|---|---|
| A | Model and simulation | 1–2 (Heston 1993; Lord et al. 2010) |
| B | Option pricer | 3–5 (Gatheral; Albrecher et al.; Fang & Oosterlee) |
| C | Observation noise, implied volatility | 6–7 (Hull; Eraker 2004) |
| D | MCMC with hidden variance | 8–10 (Doucet & Johansen; Andrieu et al.; Jacquier et al.) |
| E | Flow matching for inference | 11–14 (Cranmer et al.; Lipman et al.; Tong et al.; Wildberger et al.) |
| F | MCMC sampler: DRAM | 15–20 (Haario et al. 2006 and 2001; Tierney & Mira; Mira; Wang et al.; Flegal et al.) |

Suggested order: B3 → A1 (§1–2) → B4 → C6 → A2 → C7 → D8 → D9 → E11 → E12–14.

## How it fits
- Reference material only: nothing imports from here.
- It motivates the rebuild of `../mcmc/` (D, F; `mcmc/samplers.py` implements entries 15–18, and `mcmc/diagnostics.py` entry 20; the stage-1 `dram.py` is in `mcmc/mcmc_v0/`), `../flow_matching/` (E) and the option part of `../dataset/dataset_v0/` (B, C).
- `A2` is the source of the full-truncation scheme that `../dataset/dataset_v0/simulation.py` implements as `full_truncation_step`.

## Usage
Read `reading_list.md` in order. Add new references there, keeping the A–E sections.

## Maths
No `notes.tex` here; the maths of the cited methods lives in the references and in the sibling folders' `notes.tex`.
