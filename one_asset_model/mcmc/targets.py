"""Log posteriors the sampler can be pointed at.

Only the linear-Gaussian debugging problem exists for now (its exact posterior is known,
see `dataset/dataset_v0/linear_debug.py`). A Heston target will be added here once the option pricer
and observation model are rebuilt; it only has to provide the same kind of callable.

A target is a callable `log_post(phi) -> float` on phi-space vectors of shape (P,),
returning -inf outside the prior support and deterministic (same input, same output).

Pipeline position: stage 3 of the mcmc package; its output feeds `dram.run_dram`.

Functions:
    log_prior_phi                - repo prior (truncated Gaussian in phi-space), unnormalised.
    linear_debug_log_posterior   - prior x Gaussian likelihood for S_hat = A phi + eps.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.linear_debug import phi_box
from one_asset_model.dataset.dataset_v0.prior import prior_moments


def log_prior_phi(cfg: SimulationConfig, phi: np.ndarray) -> float:
    """Unnormalised log prior in phi-space: Gaussian N(mu, sigma^2) truncated to the prior box.

    Uses the same mu, sigma and box as the dataset (`prior_moments`, `phi_box`), so data and
    MCMC share one prior. The normalising constant is dropped (it cancels in every ratio).

    Args:
        cfg: run configuration (defines the prior).
        phi: (P,) point in phi-space.
    Returns:
        -0.5 sum(((phi - mu) / sigma)^2), or -inf if phi is outside the box.
    """
    lo, hi = phi_box(cfg)
    if np.any(phi < lo) or np.any(phi > hi):
        return -np.inf
    mu, sigma = prior_moments(cfg.prior)                             # (P,) each; independent Gaussian components
    return float(-0.5 * np.sum(((phi - mu) / sigma) ** 2))


def linear_debug_log_posterior(
    cfg: SimulationConfig, A: np.ndarray, s_hat: np.ndarray
) -> Callable[[np.ndarray], float]:
    """Log posterior of the linear debug problem for one observation.

    log pi(phi) = log prior(phi) - 0.5 ||s_hat - A phi||^2 / noise_sd^2 (up to a constant).
    Its exact form is a Gaussian (`linear_debug.gaussian_posterior`) truncated to the prior
    box, which `linear_debug.sample_reference_posterior` samples exactly.

    Args:
        cfg: run configuration (prior and linear_debug.noise_sd).
        A: (d, P) design matrix.
        s_hat: (d,) one observation.
    Returns:
        Callable (P,) -> float.
    """
    noise_var = cfg.linear_debug.noise_sd**2

    def log_post(phi: np.ndarray) -> float:
        lp = log_prior_phi(cfg, phi)
        if not np.isfinite(lp):
            return -np.inf                                           # skip the likelihood outside the support
        residual = s_hat - A @ phi                                   # (d,)
        return float(lp - 0.5 * residual @ residual / noise_var)

    return log_post
