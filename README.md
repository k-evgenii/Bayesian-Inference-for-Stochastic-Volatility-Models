# Bayesian-Inference-for-Stochastic-Volatility-Models
**Research goal:** Compare classical sampling (MCMC) and learned methods (optimal-transport flow matching) for Bayesian inference of Heston stochastic-volatility parameters from spot paths and option prices.
**Current stage:** Branch `one-asset-model-v2`: the single-asset legacy pipeline is being rebuilt into per-component folders. The stage-1 dataset (config, prior, Euler simulation, strike grid, ground truth, linear debug problem, option layer with COS pricer on NumPy and CuPy, daily surfaces, masked relative noise, disk builder, two visualiser notebooks) now lives in `one_asset_model/dataset/dataset_v0/`, kept for reference and for `mcmc/mcmc_v0/`. `dataset/` itself is being rebuilt as a deliberately simple v2 dataset; phase A is a linear-Gaussian debugging set (one fixed true parameter, nested sizes N = 5000 to 40000, exact Gaussian posterior), and phase B (Heston paths with hard S-only and easy S+v observations) comes later. `studies/` holds a reading list with the agreed observation, pricer and inference design; `mcmc/` has been rebuilt: AM, DR and DRAM samplers on the v2 linear-Gaussian dataset, a loss script, a coverage experiment over repeated datasets, tests, and a notebook comparing them with the analytic posterior across iterations and dataset sizes (the stage-1 DRAM code is kept in `mcmc/mcmc_v0/`; no Heston loss yet); `flow_matching/` has been rebuilt on the same dataset: CLFM and OTFM posteriors trained on simulated (parameter, sample mean) pairs with an 80/20 split, coverage on the test split and over the same repeated datasets as MCMC, tests, and a notebook comparing them with the analytic posterior and the MCMC samplers.

## Repository guide

```
.
├── docs/                    # working notes on the asset model and conditional flow matching (.tex, .pdf)
├── one_asset_model/         # single-asset Heston package
│   ├── dataset/             # v2 dataset rebuild: linear-Gaussian debug set (phase A), builder, explore notebook with PDF overview; Heston paths later (phase B)
│   │   └── dataset_v0/      # stage-1 dataset: config, prior, Euler simulation, strike grid, ground truth, linear debug; option layer (Heston CF, COS pricer, surfaces, noise, builder); two visualiser notebooks
│   ├── flow_matching/       # CLFM and OTFM posteriors on the v2 linear-Gaussian dataset: pairs, flows, train, coverage, comparison notebook with PDF
│   ├── legacy/              # original pipeline: simulator, pricers, dataset, OTFM, notebook
│   ├── mcmc/                # AM, DR and DRAM samplers on the v2 linear-Gaussian dataset: loss, samplers, diagnostics, run, comparison notebook with PDF
│   │   └── mcmc_v0/         # stage-1 DRAM sampler, targets, linear-debug run, report notebook
│   └── studies/             # reading list (sections A–F) for the studies we reference (no code)
├── tests/
│   └── one_asset_model/     # tests mirroring the package
│       ├── dataset/         # pytest suite for the v2 linear-Gaussian dataset (test_linear_gaussian.py)
│       ├── dataset_v0/      # pytest suite for the stage-1 option layer (test_options.py)
│       ├── flow_matching/   # pytest suite for the v2 flow matching (test_fm_pairs.py, test_fm_flows.py, test_fm_train.py, test_fm_coverage.py)
│       ├── legacy/          # pytest suite for one_asset_model/legacy
│       ├── mcmc/            # pytest suite for the v2 loss and samplers (test_loss.py, test_samplers.py)
│       └── mcmc_v0/         # pytest suite for the stage-1 DRAM sampler (test_dram.py)
└── pyproject.toml           # dependencies and pytest config
```

### How to navigate
Every folder has a `README.md` (what is there) and a `notes.tex` (the maths). Each `notes.tex` is compiled locally to `notes.pdf`, which is a build product: git-ignored and not tracked. `docs/` is the exception: `asset_model_cfm_notes.tex` there is the maths itself, and its PDF is tracked. The repository root has no `notes.tex` or `main.py` any more. `studies/` and `hooks/` are listed in `.gitignore`; the files already tracked in `studies/` stay tracked. Some folders (`tests/`, `tests/one_asset_model/`) have no `notes.tex` of their own (`tests/one_asset_model/dataset_v0/` does), and neither do `studies/` (it holds `reading_list.md` instead) or the placeholder folders.

### Layout convention
`one_asset_model/` holds one child folder per algorithm or component (`dataset/`, `flow_matching/`, `mcmc/`, ...), plus `studies/` for the studies we reference and `legacy/` for the original code we rebuild from. `tests/` mirrors this tree.

### Setup and tests
```
uv sync
uv run pytest
```
