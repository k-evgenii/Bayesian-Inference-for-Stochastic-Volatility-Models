# Bayesian-Inference-for-Stochastic-Volatility-Models
**Research goal:** Compare classical sampling (MCMC) and learned methods (optimal-transport flow matching) for Bayesian inference of Heston stochastic-volatility parameters from spot paths and option prices.
**Current stage:** Branch `stage-1/one-asset-model`: the single-asset legacy pipeline is being rebuilt into per-component folders; `dataset/` is rebuilt, with ground-truth parameters, a linear debug problem and a visualiser notebook; `studies/` holds a reading list with the agreed observation, pricer and inference design; `mcmc/` has a target-agnostic DRAM sampler with a known-answer run on the linear debug problem, unit tests and a slimmed inference-report notebook (no Heston target yet); `flow_matching/` is still a placeholder. Latest commit: "Remove root main.py and notes.tex, update gitignore and visualiser".

## Repository guide

```
.
├── docs/                    # working notes on the asset model and conditional flow matching (.tex, .pdf)
├── one_asset_model/         # single-asset Heston package
│   ├── dataset/             # rebuilt data generation: config, prior, Euler simulation, strike grid, ground truth, linear debug, visualiser notebook
│   ├── flow_matching/       # (placeholder) rebuilt flow-matching posterior
│   ├── legacy/              # original pipeline: simulator, pricers, dataset, OTFM, notebook
│   ├── mcmc/                # DRAM sampler, targets, linear-debug known-answer run, inference-report notebook
│   └── studies/             # reading list (sections A–F) for the studies we reference (no code)
├── tests/
│   └── one_asset_model/     # tests mirroring the package
│       ├── legacy/          # pytest suite for one_asset_model/legacy
│       └── mcmc/            # pytest suite for the DRAM sampler (test_dram.py)
└── pyproject.toml           # dependencies and pytest config
```

### How to navigate
Every folder has a `README.md` (what is there) and a `notes.tex` (the maths). Each `notes.tex` is compiled locally to `notes.pdf`, which is a build product: git-ignored and not tracked. `docs/` is the exception: `asset_model_cfm_notes.tex` there is the maths itself, and its PDF is tracked. The repository root has no `notes.tex` or `main.py` any more (removed in the latest commit). `studies/` and `hooks/` are listed in `.gitignore`; the files already tracked in `studies/` stay tracked. Some folders (`tests/`, `tests/one_asset_model/`) have no `notes.tex` of their own, and neither do `studies/` (it holds `reading_list.md` instead) or the placeholder folders.

### Layout convention
`one_asset_model/` holds one child folder per algorithm or component (`dataset/`, `flow_matching/`, `mcmc/`, ...), plus `studies/` for the studies we reference and `legacy/` for the original code we rebuild from. `tests/` mirrors this tree.

### Setup and tests
```
uv sync
uv run pytest
```
