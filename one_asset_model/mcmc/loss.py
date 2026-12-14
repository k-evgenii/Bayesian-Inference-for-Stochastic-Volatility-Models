"""The inference problem: the loss L(x) whose exp(-L) is the posterior the samplers draw from.

The formulas follow the spec linear_gaussian_posterior_chat.md, summarised in notes.tex.
Prior x ~ N(mu_0, Sigma_0); N observations

    y^(k) = A x + eta^(k),   eta^(k) ~ N(0, sigma_n^2 I),   k = 1..N.

Bayes' theorem gives  pi(x) = p(x | y^(1..N))  proportional to  exp(-L(x))  with

    L(x) = misfit(x) + prior_penalty(x)          (the negative log-posterior, up to a constant)

The misfit has two equal forms (they differ by a constant that does not depend on x;
notes.tex, 'The inference problem'):
    all rows:     1/(2 sigma_n^2) sum_k ||y^(k) - A x||^2
    sample mean:  N/(2 sigma_n^2) ||y_bar - A x||^2
so both give the same acceptance probabilities. A sampler only ever calls L(x).

Layout: 1. init (LossConfig), 2. algorithms (forward model, misfits, prior penalty, start
point and start covariance), 3. wrapper (Loss).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from one_asset_model.dataset.linear_gaussian import LinearGaussianDataset

# --- 1. init: which misfit ---------------------------------------------------------------


@dataclass(frozen=True)
class LossConfig:
    """Which form of the misfit to use; both give the same chain."""

    likelihood: str = "sample_mean"  # "sample_mean" (fast) or "all_rows"


DEFAULT = LossConfig()


# --- 2. algorithms: the maths -------------------------------------------------------------


def forward(x, A):
    """Forward model: the noise-free observation A x, shape (m,)."""
    return A @ x


def misfit_all_rows(x, A, y, noise_sd):
    """1/(2 sigma_n^2) sum_k ||y^(k) - A x||^2 over all N rows of y (N, m)."""
    residuals = y - forward(x, A)  # (N, m): A x is subtracted from every row
    return 0.5 * np.sum(residuals**2) / noise_sd**2


def misfit_sample_mean(x, A, y_bar, n, noise_sd):
    """N/(2 sigma_n^2) ||y_bar - A x||^2 (misfit_all_rows minus a constant)."""
    residual = y_bar - forward(x, A)  # (m,)
    return 0.5 * n * (residual @ residual) / noise_sd**2


def prior_penalty(x, mu_0, prior_precision):
    """1/2 (x - mu_0)^T Sigma_0^-1 (x - mu_0): minus the log prior, up to a constant."""
    d = x - mu_0  # (5,)
    return 0.5 * d @ prior_precision @ d


def least_squares(A, y_bar):
    """(A^T A)^-1 A^T y_bar, the minimiser of the misfit. Every chain starts here."""
    return np.linalg.solve(A.T @ A, A.T @ y_bar)


def misfit_covariance(A, n, noise_sd):
    """sigma_n^2 / N (A^T A)^-1: the inverse Hessian of the misfit, the first proposal covariance.

    See notes.tex, 'Start point and first proposal covariance'.
    """
    return noise_sd**2 / n * np.linalg.inv(A.T @ A)


# --- 3. wrapper: the loss of one dataset folder -------------------------------------------


class Loss:
    """L(x) for one dataset. Call it like a function: loss(x) -> float."""

    def __init__(self, dataset: LinearGaussianDataset, config: LossConfig = DEFAULT):
        if config.likelihood not in ("sample_mean", "all_rows"):
            raise ValueError(f"likelihood must be 'sample_mean' or 'all_rows', got {config.likelihood!r}.")
        self.config = config
        self.A = dataset.A  # (m, 5)
        self.y = dataset.y  # (N, m)
        self.y_bar = dataset.y.mean(axis=0)  # (m,)
        self.n = dataset.n
        self.noise_sd = dataset.config.noise_sd
        self.mu_0 = dataset.mu_0  # (5,)
        self.prior_precision = np.linalg.inv(dataset.Sigma_0)  # (5, 5)

    @classmethod
    def from_folder(cls, folder, config: LossConfig = DEFAULT) -> Loss:
        """The loss of a dataset folder written by dataset/build.py."""
        return cls(LinearGaussianDataset.load(folder), config)

    def __call__(self, x) -> float:
        if self.config.likelihood == "all_rows":
            misfit = misfit_all_rows(x, self.A, self.y, self.noise_sd)
        else:
            misfit = misfit_sample_mean(x, self.A, self.y_bar, self.n, self.noise_sd)
        return float(misfit + prior_penalty(x, self.mu_0, self.prior_precision))

    def x_start(self):
        """Start point of every chain: the least-squares estimate."""
        return least_squares(self.A, self.y_bar)

    def cov_start(self):
        """First proposal covariance C_0 of every chain."""
        return misfit_covariance(self.A, self.n, self.noise_sd)
