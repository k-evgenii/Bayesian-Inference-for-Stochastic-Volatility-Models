# one_asset_model/flow_matching

Two flow-matching posteriors on the v2 linear-Gaussian dataset, converted from the legacy OTFM scripts (`../legacy/otfm_core.py`, `../legacy/otfm_train.py`) and the linear debug (`../dataset/dataset_v0/linear_debug.py`):
- **CLFM**: conditional flow matching with random pairing of noise and training pairs (Lipman et al. 2023).
- **OTFM**: the same path, with noise and training pairs paired by minibatch optimal transport (Tong et al. 2024), using the conditional cost of Chemseddine et al. 2024.

A network learns the posterior of any observation, so it is trained on simulated (parameter, sample mean) pairs, split 80/20 into training and test. The comparison is against the analytic posterior stored with each dataset and against the MCMC samplers in `../mcmc/`, on the same datasets and the same repeated-data experiment.

## Contents

| Entry | Description |
|---|---|
| `__init__.py` | One-line docstring only. Import from the submodules below. |
| `pairs.py` | The training pairs: `PairsConfig`, the maths (`sample_prior`, `sample_truncated_prior`, `proposal_box`, `simulate_summary`, `split_indices`) and the wrapper `build_pairs`. |
| `flows.py` | The two algorithms: `FlowConfig`, `Standardiser`, the network `VectorField`, `path`, `target_velocity`, the pairings `random_pairing` (CLFM) and `ot_pairing` (OTFM), collected in `PAIRINGS`, `batch_loss` and the RK4 `sample`. |
| `train.py` | Wrappers and command line: `TrainConfig`, `lr_scale`, `FlowPosterior` (a trained network with its standardisers: `sample`, `save`, `load`), `train`, `run`, `build`, `main`. Writes the pairs and the trained flows. |
| `coverage.py` | Coverage over repeated data: `FMCoverageConfig`, `replicate_summaries`, `build_coverage`, `main`. Uses the replicates and interval helpers of `../mcmc/coverage.py`. |
| `compare_flow_matching.ipynb` | Loads the pairs, the flows, the MCMC chains and both coverage experiments and compares them with the analytic posterior (sections below). Its last cell saves the PDF below. |
| `reports/linear_gaussian_flow_matching.pdf` | The notebook's report. |
| `notes.tex` | Maths note for this folder. Compile it locally to `notes.pdf`, a git-ignored build product. |

Every module has three parts: 1. init (settings), 2. the algorithms in their purest form (plain functions), 3. short wrappers.

## Data on disk

`uv run python -m one_asset_model.flow_matching.train` reads `data/linear_gaussian/n_XXXXX` (built by `dataset/build.py`) and writes under `data/flow_matching/linear_gaussian/<proposal>/` (git-ignored), for the five sizes:

`pairs/n_XXXXX/`: the training pairs, J = 40000.

| File | Shape | Content |
|---|---|---|
| `theta.npy` | (40000, 5) | Parameters drawn from the proposal. |
| `s.npy` | (40000, 20) | Their simulated sample means, s = A theta + sigma_n / sqrt(N) eps. |
| `s_obs.npy` | (20,) | The sample mean of the observed dataset. |
| `box_lower.npy`, `box_upper.npy` | (5,) | The truncation box x_LSQ -+ 20 sd_LSQ (stored for both proposals). |
| `fit_idx.npy`, `val_idx.npy`, `test_idx.npy` | (28800,), (3200,), (8000,) | The split: 20% test, the other 80% split 90/10 into fit and validation. |
| `meta.json` | | N, noise sd, config, split sizes. |

`<method>/n_XXXXX/` for `<method>` = `clfm`, `otfm`:

| File | Shape | Content |
|---|---|---|
| `model.pt` | | The EMA weights of the best validation epoch, the network shape and the two standardisers. Load with `FlowPosterior.load`. |
| `train_loss.npy`, `val_loss.npy` | (300,) | Mean loss per epoch on the fit split; validation loss of the EMA weights with fixed noise. |
| `samples.npy` | (25000, 5) | Independent posterior draws for the observed dataset. |
| `test_theta.npy` | (500, 5) | The parameters of the first 500 test pairs. |
| `test_lower.npy`, `test_upper.npy` | (500, 4, 5) | Central intervals from 1000 draws per test pair, per level and parameter. |
| `levels.npy` | (4,) | 0.5, 0.8, 0.9, 0.95. |
| `meta.json` | | Method, size, all configs, best epoch, training and sampling seconds, number of weights. |

```python
from one_asset_model.flow_matching.train import FlowPosterior
import numpy as np

flow = FlowPosterior.load("data/flow_matching/linear_gaussian/truncated/clfm/n_05000/model.pt")
y_bar = np.load("data/linear_gaussian/n_05000/y.npy").mean(axis=0)
draws = flow.sample(y_bar[None], n_samples=10_000, n_steps=50)[0]      # (10000, 5)
```

## Coverage over repeated data

`uv run python -m one_asset_model.flow_matching.coverage [--proposal truncated|prior]` uses the same R = 200 replicates as `../mcmc/coverage.py` (same A, x_true, prior and noise level; replicate r draws its noise with seed 1000 + r), at N = 5000 and 40000. The trained flows are not retrained: each replicate needs 2000 new draws at its sample mean. It writes `data/flow_matching/linear_gaussian/<proposal>/coverage/n_XXXXX/` in the layout of the MCMC coverage folders: `<method>_lower.npy` and `<method>_upper.npy` of shape (R, 4, 5) for `analytic`, `clfm`, `otfm`, plus `levels.npy`, `x_true.npy`, `post_mean.npy` (R, 5) and `meta.json`.

## Notebook sections

`compare_flow_matching.ipynb` has these sections:
1. Setup and loading.
2. The training pairs: split sizes, proposal box against prior and posterior.
3. Training: loss curves and the kept epoch.
4. Marginals against the analytic posterior (CLFM, OTFM, DRAM; same style as the MCMC notebook) and the accuracy table for all five sizes.
5. Coverage on the 20% test split.
6. Coverage over repeated data, side by side with AM, DR and DRAM.
7. Cost: training once against sampling per dataset.
8. Why OTFM equals CLFM here (OT pairing statistics against beta) and OTFM with beta = 0.
9. The whole prior as proposal.
10. Summary table.
11. Save the PDF.

## Constants and defaults

| Setting | Value | Source |
|---|---|---|
| `n_pairs` | 40000 | Our choice. |
| `test_fraction`, `val_fraction` | 0.2, 0.1 | The 80/20 split asked for, with a 90/10 validation split inside the 80% (Pipeline B notebook). |
| `proposal` | `truncated` | Truncated prior, Deistler et al. 2022 (TSNPE). |
| `box_sd` | 20 | Our choice: the box is about 40 posterior sd wide. |
| `hidden`, `layers` | 256, 3 | Pipeline B notebook. |
| `sigma_min` | 0 | Straight paths; the legacy default. |
| `beta` | 20 | OTFM only. Default of the code of Chemseddine et al. (`cOT_mixtures.py`). |
| `epochs`, `batch_size` | 300, 256 | Batch from the Pipeline B notebook. Pipeline B trains 100 epochs; here the best epoch at 100 was always the last and the posterior sd was 5-10% too small, at 300 it is within 2%. |
| `learning_rate`, `weight_decay` | 1e-3, 1e-6 | Pipeline B notebook. |
| `warmup_steps`, `gradient_clip`, `ema_decay` | 200, 5, 0.999 | Legacy `otfm_train.py`. |
| `n_steps` | 50 | RK4 steps for sampling; our choice. |
| `n_samples` | 25000 | The number of post-burn-in MCMC states. |
| `n_test`, `n_test_samples` | 500, 1000 | Our choice. |

## Design decisions
- **Training pairs, not the dataset's rows.** All rows share one x_true, so a network trained on them could only learn that one value. The pairs are drawn as in the legacy linear debug; the simulated sample mean has exactly the law of the dataset's sample mean, which is sufficient. One pair set and one network per size and method.
- **Truncated proposal.** The posterior is 900 to 8300 times narrower than the prior. The box comes from the least-squares estimate and its covariance (the start information of the MCMC chains), not from a first-round flow as in TSNPE; this is our deviation. `--proposal prior` runs the legacy whole-prior version for comparison.
- **OTFM uses the conditional cost.** Plain minibatch OT would move noise between different observations, and the flow would then ignore the observation. With the authors' beta = 20 no row is ever re-paired in a batch of 256, so OTFM gives the same draws as CLFM; OTFM with beta = 0 is trained once as a control (`--beta 0`). See `notes.tex` and notebook section 8.
- **Exact OT by the Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`). Between two equal batches with uniform weights the optimal plan is a permutation, so this is the exact plan of Tong et al.'s Algorithm 3 without the POT dependency.
- **Standardised inputs and outputs** with the mean and sd of the fit split (Pipeline B). The network never sees phi-space scales.
- **Same experiment as MCMC.** The same replicates, levels and output layout as `../mcmc/coverage.py`, so the notebook puts the flows next to AM, DR and DRAM.
- **GPU.** All training and sampling run on CUDA (`TrainConfig.device`, `FMCoverageConfig.device`, `--device`); torch comes from the CUDA 13.2 wheel index set in `pyproject.toml`. Only the OT assignment of OTFM goes through SciPy on the CPU. The networks are small (about 140k weights) and the batch is 256, so training is bound by kernel launches: about 70 s per CLFM model. Sampling 25000 draws takes 0.2 s.

## How it fits
- `pairs.py` imports `least_squares` and `misfit_covariance` from `../mcmc/loss.py`; `train.py` and `coverage.py` use `LinearGaussianDataset` from `../dataset/`, `save_folder` from `../dataset/storage.py` and the interval helpers of `../mcmc/coverage.py`.
- Nothing else imports this folder.
- Tests: `../../tests/one_asset_model/flow_matching/`.

## Usage
```
uv run python -m one_asset_model.flow_matching.train                              # CLFM and OTFM, 5 sizes, truncated proposal
uv run python -m one_asset_model.flow_matching.coverage                           # 200 replicates, N = 5000 and 40000
uv run python -m one_asset_model.flow_matching.train --proposal prior             # the whole prior as proposal
uv run python -m one_asset_model.flow_matching.coverage --proposal prior
uv run python -m one_asset_model.flow_matching.train --methods otfm --beta 0 --sizes 5000 40000 --out data/flow_matching/linear_gaussian/otfm_beta_0
uv run pytest tests/one_asset_model/flow_matching -q
```
Options of `train`: `--methods` (`clfm otfm`), `--sizes`, `--proposal` (`truncated` or `prior`), `--n-pairs`, `--epochs`, `--beta`, `--data`, `--out`, `--device` (default `cuda`). Options of `coverage`: `--proposal`, `--sizes`, `--n-rep`, `--data`, `--out`. Then open `compare_flow_matching.ipynb`.

## Maths
See [`notes.tex`](notes.tex).

## Later
The Heston posterior, in the same pattern: pairs simulated from the Heston model, with no sufficient statistic, so the network will need a summary of the paths and option surfaces.
