"""Training pairs (theta, s) for flow matching on the linear-Gaussian problem, and the 80/20 split.

A flow-matching posterior learns the map from an observation to the parameter, so it is
trained on many pairs with DIFFERENT parameters (the rows of our dataset all share one
x_true, so they cannot be used). This is the linear debug of dataset_v0/linear_debug.py:

    theta_j ~ proposal,   s_j = A theta_j + (sigma_n / sqrt(N)) eps_j,   eps_j ~ N(0, I_m).

s_j is distributed as the sample mean of N rows y^(k) (the sample mean is sufficient;
dataset/notes.tex), so a network conditioned on s learns p(theta | N rows).

Proposals:
    "prior"      theta ~ N(mu_0, Sigma_0), the whole prior (the legacy linear debug).
    "truncated"  the prior restricted to the box x_LSQ -+ box_sd * sd_LSQ around the observed
                 dataset (Deistler et al. 2022, Truncated proposals for scalable and
                 hassle-free simulation-based inference: under a truncated prior the posterior
                 is the true posterior restricted to the box). The posterior is 900-8300 times
                 narrower than the prior, so the box is what makes the problem learnable.
                 Deviation from the paper: the box comes from the least-squares estimate and
                 its covariance (mcmc/loss.py, the same start information MCMC uses), not from
                 a first-round flow.

Split: 20% test, the remaining 80% split 90/10 into fit and validation (Pipeline B notebook).

Layout: 1. init (PairsConfig), 2. algorithms (proposals, simulator, split), 3. wrapper (build_pairs).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import truncnorm

from one_asset_model.mcmc.loss import least_squares, misfit_covariance

# --- 1. init ------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairsConfig:
    """How the training pairs are drawn and split."""

    n_pairs: int = 40_000  # J, the number of (theta, s) pairs
    proposal: str = "truncated"  # "truncated" or "prior"
    box_sd: float = 20.0  # truncated: half-width of the box in least-squares standard deviations
    test_fraction: float = 0.2  # held out for coverage, never trained on
    val_fraction: float = 0.1  # share of the remaining 80% used to pick the best epoch
    seed: int = 0


DEFAULT = PairsConfig()


# --- 2. algorithms ------------------------------------------------------------------------


def sample_prior(mu_0, Sigma_0, n, rng):
    """n draws from N(mu_0, Sigma_0) with diagonal Sigma_0: shape (n, d)."""
    sd = np.sqrt(np.diag(Sigma_0))  # (d,)
    return mu_0 + sd * rng.standard_normal((n, len(mu_0)))


def sample_truncated_prior(mu_0, Sigma_0, lower, upper, n, rng):
    """n draws from N(mu_0, Sigma_0) restricted to the box [lower, upper]: shape (n, d).

    Sigma_0 is diagonal, so the coordinates are independent truncated normals.
    """
    sd = np.sqrt(np.diag(Sigma_0))
    a, b = (lower - mu_0) / sd, (upper - mu_0) / sd  # the box in prior standard deviations
    return truncnorm.rvs(a, b, loc=mu_0, scale=sd, size=(n, len(mu_0)), random_state=rng)


def proposal_box(A, y_bar, n, noise_sd, box_sd):
    """The box x_LSQ -+ box_sd * sd_LSQ: (lower (d,), upper (d,))."""
    centre = least_squares(A, y_bar)
    sd = np.sqrt(np.diag(misfit_covariance(A, n, noise_sd)))
    return centre - box_sd * sd, centre + box_sd * sd


def simulate_summary(A, theta, noise_sd, n, rng):
    """Sample mean of n rows for every theta (J, d): A theta + sigma_n / sqrt(n) eps, shape (J, m)."""
    return theta @ A.T + noise_sd / np.sqrt(n) * rng.standard_normal((len(theta), A.shape[0]))


def split_indices(n_pairs, test_fraction, val_fraction, seed):
    """Disjoint random index sets {"fit", "val", "test"} covering 0..n_pairs-1."""
    order = np.random.default_rng(seed).permutation(n_pairs)
    n_test = round(n_pairs * test_fraction)
    n_val = round((n_pairs - n_test) * val_fraction)
    return {"test": order[:n_test], "val": order[n_test : n_test + n_val], "fit": order[n_test + n_val :]}


# --- 3. wrapper ---------------------------------------------------------------------------


def build_pairs(dataset, cfg: PairsConfig = DEFAULT) -> tuple[dict, dict]:
    """Pairs for the size N of `dataset` (a LinearGaussianDataset); return (arrays, meta)."""
    if cfg.proposal not in ("truncated", "prior"):
        raise ValueError(f"proposal must be 'truncated' or 'prior', got {cfg.proposal!r}.")
    rng = np.random.default_rng(cfg.seed)
    noise_sd, s_obs = dataset.config.noise_sd, dataset.y.mean(axis=0)  # s_obs: the observed dataset
    lower, upper = proposal_box(dataset.A, s_obs, dataset.n, noise_sd, cfg.box_sd)
    if cfg.proposal == "truncated":
        theta = sample_truncated_prior(dataset.mu_0, dataset.Sigma_0, lower, upper, cfg.n_pairs, rng)
    else:
        theta = sample_prior(dataset.mu_0, dataset.Sigma_0, cfg.n_pairs, rng)
    s = simulate_summary(dataset.A, theta, noise_sd, dataset.n, rng)
    split = split_indices(cfg.n_pairs, cfg.test_fraction, cfg.val_fraction, cfg.seed)
    arrays = {"theta": theta, "s": s, "s_obs": s_obs, "box_lower": lower, "box_upper": upper,
              "fit_idx": split["fit"], "val_idx": split["val"], "test_idx": split["test"]}
    meta = {"n": dataset.n, "noise_sd": noise_sd, "config": asdict(cfg),
            "sizes": {name: len(index) for name, index in split.items()}}
    return arrays, meta
