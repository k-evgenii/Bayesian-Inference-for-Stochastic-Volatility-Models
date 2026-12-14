"""Linear-Gaussian debugging problem with an exactly known posterior.

    S_hat = A phi + eps,    eps ~ N(0, noise_sd^2 I_d),    A in R^{d x p}

phi is the Heston parameter vector in phi-space (p = 5) with the same truncated
Gaussian prior as the Heston dataset. Prior x Gaussian likelihood gives a posterior
that is a Gaussian N(m, C) truncated to the prior box, so flow matching and MCMC must
recover it. If they cannot on this problem, the code has a bug. Nothing is solved here.

Posterior (Sigma_0 = diag(sigma^2), prior centre mu):
    C = (Sigma_0^{-1} + A^T A / noise_sd^2)^{-1}
    m = C (Sigma_0^{-1} mu + A^T S_hat / noise_sd^2)
(the Gaussian prior is used before truncation; the truncation to the box applies to
the posterior as well, because the box is the prior's support).

Pipeline position: independent of the Heston simulation; shares the prior and the
ground-truth corners.

Functions:
    phi_box              - prior support (lo, hi) in phi-space.
    design_matrix        - the fixed matrix A.
    make_training_pairs  - (phi, S_hat) pairs with phi drawn from the prior.
    make_test_observations - one S_hat per ground-truth corner.
    gaussian_posterior   - m and C of the untruncated posterior.
    sample_reference_posterior - exact posterior samples by rejection to the box.
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.ground_truth import corner_phi
from one_asset_model.dataset.dataset_v0.prior import log_mask, prior_moments, sample_parameters


def phi_box(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    """Prior support in phi-space, (lo, hi) each (P,): mu -/+ truncation * sigma.

    Args:
        cfg: run configuration (uses the prior).
    Returns:
        lo, hi: lower and upper corner of the box, each shape (P,). With the default
        truncation 1 this is the log of the configured ranges (rho: the range itself).
    """
    mu, sigma = prior_moments(cfg.prior)
    return mu - cfg.prior.truncation * sigma, mu + cfg.prior.truncation * sigma


def design_matrix(cfg: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    """A in R^{d x p} with i.i.d. N(0, 1/p) entries; drawn once and then kept fixed.

    The 1/sqrt(p) scaling keeps each noiseless observation component A[i] @ phi at a
    variance of about |phi|^2 / p, independent of the number of parameters.

    Args:
        cfg: run configuration (uses linear_debug.obs_dim and the number of parameters).
        rng: numpy Generator that draws the entries.
    Returns:
        (d, p) design matrix.
    """
    p = len(cfg.prior.names)
    return rng.standard_normal((cfg.linear_debug.obs_dim, p)) / np.sqrt(p)


def make_training_pairs(
    cfg: SimulationConfig, A: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """n_train pairs (phi, S_hat): phi from the prior, S_hat = A phi + eps.

    Args:
        cfg: run configuration (uses prior and linear_debug.n_train / noise_sd).
        A: (d, P) design matrix from `design_matrix`.
        rng: numpy Generator for the prior draws and the noise.
    Returns:
        phi: (n_train, P) in phi-space; s_hat: (n_train, d).
    """
    n = cfg.linear_debug.n_train
    theta = sample_parameters(cfg.prior, n, 1, rng)[:, 0, :]          # (n, 1, P) -> (n, P), physical units, one asset
    phi = theta.copy()
    mask = log_mask(cfg.prior)                                        # (P,) boolean, True for log-scale columns
    phi[:, mask] = np.log(phi[:, mask])                               # back to phi-space
    # (n, P) @ (P, d) -> (n, d): row i is A phi_i; plus i.i.d. Gaussian noise of sd noise_sd
    s_hat = phi @ A.T + cfg.linear_debug.noise_sd * rng.standard_normal((n, A.shape[0]))
    return phi, s_hat


def make_test_observations(
    cfg: SimulationConfig, A: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """One noisy observation per ground-truth corner.

    Args:
        cfg: run configuration.
        A: (d, P) design matrix from `design_matrix`.
        rng: numpy Generator for the observation noise.
    Returns:
        phi_star: (2^P, P) corners in phi-space; s_hat: (2^P, d), A phi* + noise.
    """
    phi_star = corner_phi(cfg)                                        # (2^P, P)
    s_hat = phi_star @ A.T + cfg.linear_debug.noise_sd * rng.standard_normal((len(phi_star), A.shape[0]))
    return phi_star, s_hat


def gaussian_posterior(
    cfg: SimulationConfig, A: np.ndarray, s_hat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean m and covariance C of the untruncated Gaussian posterior.

    Conjugate update: precisions add, C^{-1} = Sigma_0^{-1} + A^T A / noise_var, and
    m = C (Sigma_0^{-1} mu + A^T s_hat / noise_var). C does not depend on s_hat.

    Args:
        cfg: run configuration (uses the prior and linear_debug.noise_sd).
        A: (d, P) design matrix.
        s_hat: (d,) or (K, d) observations.
    Returns:
        m: (P,) or (K, P); C: (P, P), the same for every observation.
    """
    mu, sigma = prior_moments(cfg.prior)                              # each (P,)
    prior_precision = np.diag(1.0 / sigma**2)                         # (P, P) Sigma_0^{-1}, diagonal prior covariance
    noise_var = cfg.linear_debug.noise_sd**2
    C = np.linalg.inv(prior_precision + A.T @ A / noise_var)          # (P, P); P = 5 so a plain inverse is fine
    m = (prior_precision @ mu + (s_hat @ A) / noise_var) @ C          # C symmetric, so right-multiplying is fine
    return m, C


def sample_reference_posterior(
    cfg: SimulationConfig, m: np.ndarray, C: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact posterior samples (n, P): N(m, C) redrawn until all lie in the prior box.

    Rejection (not clipping), so the samples follow the truncated Gaussian exactly.

    Args:
        cfg: run configuration (defines the box via `phi_box`).
        m: (P,) posterior mean for a single observation.
        C: (P, P) posterior covariance.
        n: number of samples wanted.
        rng: numpy Generator.
    Returns:
        (n, P) samples in phi-space, all inside the box.
    """
    lo, hi = phi_box(cfg)
    out = np.empty((0, len(m)))                                       # accepted samples so far
    while len(out) < n:
        # oversample by 2x the shortfall (min 16) to absorb rejections; keeps the loop short
        draw = rng.multivariate_normal(m, C, size=max(2 * (n - len(out)), 16))
        # keep a row only if every coordinate is inside [lo, hi]
        out = np.vstack([out, draw[np.all((draw >= lo) & (draw <= hi), axis=1)]])
    return out[:n]      # may have collected more than n; truncating the i.i.d. sample keeps it exact
