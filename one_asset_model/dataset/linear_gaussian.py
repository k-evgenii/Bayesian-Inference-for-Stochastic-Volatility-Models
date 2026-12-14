"""Linear-Gaussian debug dataset: y = A x_true + noise, with an exact Gaussian posterior.

One true parameter x_true (corner `corner_id` of the prior box, in phi-space) is observed
N times through a fixed random matrix A (m, 5):

    y^(k) = A x_true + eta^(k),   eta^(k) ~ N(0, noise_sd^2 I),   k = 1..N.

The prior N(mu_0, Sigma_0) is Gaussian, so the posterior is Gaussian in closed form and
MCMC / flow matching can be checked against the exact answer.

Layout: 1. init (the config), 2. algorithms (the maths as plain functions),
3. wrapper (LinearGaussianDataset: generate, subset, posterior, save, load).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from one_asset_model.dataset import prior
from one_asset_model.dataset.backend import array_module, to_numpy
from one_asset_model.dataset.storage import load_folder, save_folder

# --- 1. init: configuration ---------------------------------------------------------------


@dataclass(frozen=True)
class LinearGaussianConfig:
    """One generation run. Smaller datasets are the first rows of this run."""

    corner_id: int = 14  # which of the 32 prior corners is the true parameter
    n_samples: int = 40000  # rows y^(k) drawn in total (the largest dataset)
    obs_dim: int = 20  # m, the length of one observation y^(k)
    noise_sd: float = 0.1  # sigma_n
    seed: int = 42
    backend: str = "cupy"  # "cupy" (GPU) or "numpy" (CPU); they give different numbers


# --- 2. algorithms: the maths -------------------------------------------------------------


def gaussian_prior() -> tuple[np.ndarray, np.ndarray]:
    """Prior N(mu_0, Sigma_0) in phi-space: centre of the prior box and diag(half-width^2)."""
    mu_0, sigma = prior.prior_moments()  # each (5,)
    return mu_0, np.diag(sigma**2)


def draw_design_matrix(rng, m: int, d: int = 5):
    """A (m, d) with independent N(0, 1/d) entries."""
    return rng.standard_normal((m, d)) / np.sqrt(d)


def draw_observations(rng, A, x_true, noise_sd: float, n: int):
    """n observations y^(k) = A x_true + eta^(k), stacked as rows: shape (n, m)."""
    noise = noise_sd * rng.standard_normal((n, A.shape[0]))  # (n, m)
    return x_true @ A.T + noise  # A x_true (m,) is added to every row


def gaussian_posterior(A, mu_0, Sigma_0, noise_sd, y_bar, N) -> tuple[np.ndarray, np.ndarray]:
    """Exact posterior N(mu_N, Sigma_N) after N observations with sample mean y_bar.

    Sigma_N = (Sigma_0^-1 + N/sigma_n^2 A^T A)^-1
    mu_N    = Sigma_N (Sigma_0^-1 mu_0 + N/sigma_n^2 A^T y_bar)
    """
    if N == 0:
        return mu_0.copy(), Sigma_0.copy()  # no data: the posterior is the prior
    prior_precision = np.linalg.inv(Sigma_0)  # (5, 5)
    data_precision = (N / noise_sd**2) * A.T @ A  # (5, 5), information from N observations
    Sigma_N = np.linalg.inv(prior_precision + data_precision)
    mu_N = Sigma_N @ (prior_precision @ mu_0 + (N / noise_sd**2) * A.T @ y_bar)
    return mu_N, Sigma_N


# --- 3. wrapper: the dataset --------------------------------------------------------------


class LinearGaussianDataset:
    """The fixed inputs (A, prior, x_true) and n observations y (n, m)."""

    def __init__(self, config, A, mu_0, Sigma_0, x_true, y):
        self.config = config
        self.A = A  # (m, 5)
        self.mu_0 = mu_0  # (5,)
        self.Sigma_0 = Sigma_0  # (5, 5)
        self.x_true = x_true  # (5,), phi-space
        self.y = y  # (n, m)

    @property
    def n(self) -> int:
        return self.y.shape[0]

    @classmethod
    def generate(cls, config: LinearGaussianConfig) -> LinearGaussianDataset:
        """Draw A, then all n_samples observations, from one seeded RNG on config.backend."""
        if not 0 <= config.corner_id < 32:
            raise ValueError(f"corner_id must be in 0..31, got {config.corner_id}.")
        xp = array_module(config.backend)
        rng = xp.random.default_rng(config.seed)
        x_true = prior.to_phi(prior.corners()[config.corner_id])  # (5,)
        A = draw_design_matrix(rng, config.obs_dim)  # (m, 5), drawn first
        y = draw_observations(rng, A, xp.asarray(x_true), config.noise_sd, config.n_samples)
        mu_0, Sigma_0 = gaussian_prior()
        return cls(config, to_numpy(A), mu_0, Sigma_0, x_true, to_numpy(y))

    def subset(self, n: int) -> LinearGaussianDataset:
        """The first n observations (the config still describes the full run)."""
        if not 0 <= n <= self.n:
            raise ValueError(f"n must be in 0..{self.n}, got {n}.")
        return LinearGaussianDataset(self.config, self.A, self.mu_0, self.Sigma_0, self.x_true, self.y[:n])

    def posterior(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact (mu_N (5,), Sigma_N (5, 5)) given the n observations."""
        return gaussian_posterior(self.A, self.mu_0, self.Sigma_0, self.config.noise_sd, self.y.mean(0), self.n)

    def summary(self) -> dict:
        """Readable numbers by parameter name: true value, posterior mean and sd, prior."""
        mu_N, Sigma_N = self.posterior()

        def named(values):  # (5,) -> {parameter name: float}
            return {name: float(v) for name, v in zip(prior.NAMES, values)}

        return {
            "n": self.n,
            "config": dataclasses.asdict(self.config),
            "x_true_phi": named(self.x_true),
            "x_true_physical": named(prior.from_phi(self.x_true)),
            "posterior_mean_phi": named(mu_N),
            "posterior_mean_physical": named(prior.from_phi(mu_N)),
            "posterior_sd_phi": named(np.sqrt(np.diag(Sigma_N))),
            "prior_mean_phi": named(self.mu_0),
            "prior_sd_phi": named(np.sqrt(np.diag(self.Sigma_0))),
        }

    def save(self, folder):
        """One .npy file per array, plus meta.json (the summary)."""
        mu_N, Sigma_N = self.posterior()
        arrays = {"A": self.A, "mu_0": self.mu_0, "Sigma_0": self.Sigma_0, "x_true": self.x_true,
                  "y": self.y, "post_mean": mu_N, "post_cov": Sigma_N}
        return save_folder(folder, arrays, self.summary())

    @classmethod
    def load(cls, folder) -> LinearGaussianDataset:
        """Rebuild a dataset saved by `save`."""
        arrays, meta = load_folder(folder)
        return cls(LinearGaussianConfig(**meta["config"]), A=arrays["A"], mu_0=arrays["mu_0"],
                   Sigma_0=arrays["Sigma_0"], x_true=arrays["x_true"], y=arrays["y"])

    def __repr__(self) -> str:
        c = self.config
        sd = np.sqrt(np.diag(self.posterior()[1]))  # (5,)
        truth = ", ".join(f"{k}={v:.4g}" for k, v in zip(prior.NAMES, prior.from_phi(self.x_true)))
        return (f"LinearGaussianDataset(n={self.n}, m={c.obs_dim}, noise_sd={c.noise_sd}, "
                f"corner={c.corner_id}, backend={c.backend}, seed={c.seed})\n"
                f"  x_true (physical): {truth}\n"
                f"  posterior sd (phi): {sd.min():.2e} .. {sd.max():.2e}")
