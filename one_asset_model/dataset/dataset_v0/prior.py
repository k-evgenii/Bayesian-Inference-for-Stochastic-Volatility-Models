"""Truncated Gaussian prior on the Heston parameters (v_0, kappa, theta, xi, rho).

Each parameter is mapped to phi-space: phi = log(V) for positive parameters,
phi = rho for rho. In phi-space the prior is N(mu, sigma^2) truncated to
|phi - mu| <= truncation * sigma, where [lo, hi] = [mu - sigma, mu + sigma].
Every asset draws its parameters independently from the same prior.

Legacy source: `make_prior_spec` and `sample_parameters` in
`one_asset_model/legacy/data_generation_underlying.py`.

Pipeline position: stage 2 (after `config`, before `simulation`). The drawn parameters
feed `simulation.simulate_paths`; `prior_moments` is also used by `strike_grid`.

Functions:
    log_mask          - which parameters are on the log scale.
    prior_moments     - mean and std of the Gaussian in phi-space.
    sample_parameters - truncated-Gaussian draws in physical units.
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.config import PriorConfig


def log_mask(prior: PriorConfig) -> np.ndarray:
    """Boolean mask over parameters marking the log-scale ones.

    Args:
        prior: prior configuration (uses `names` and `log_params`).
    Returns:
        (P,) bool array, P = number of parameters; True where phi = log(parameter).
    """
    return np.array([name in prior.log_params for name in prior.names])


def prior_moments(prior: PriorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of the (untruncated) Gaussian in phi-space.

    The range [lo, hi] (mapped to phi-space) is placed at mu -/+ sigma, so
    mu = (lo + hi) / 2 and sigma = (hi - lo) / 2. For log parameters, exp(mu) is
    therefore the geometric centre of the physical range.

    Args:
        prior: prior configuration.
    Returns:
        (mu, sigma), each a (P,) float array.
    """
    phi_bounds = np.array(prior.ranges, dtype=float)                # (P, 2) lo, hi
    mask = log_mask(prior)
    phi_bounds[mask] = np.log(phi_bounds[mask])                     # log-scale rows -> phi-space
    lo, hi = phi_bounds[:, 0], phi_bounds[:, 1]
    return (lo + hi) / 2, (hi - lo) / 2


def sample_parameters(
    prior: PriorConfig, n_samples: int, n_assets: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw parameters of shape (n_samples, n_assets, P) in physical units.

    Maths: z ~ N(0, 1) truncated to |z| <= truncation, phi = mu + sigma z, then
    parameter = exp(phi) for log-scale parameters and phi itself otherwise.

    Truncation by rejection, not clipping: clipping would pile mass on the bounds.
    With n_assets = 1 this uses exactly the same random draws as legacy `sample_parameters`.

    Args:
        prior: prior configuration.
        n_samples: number of parameter vectors per asset (>= 1).
        n_assets: size of the asset axis A; assets are drawn independently.
        rng: numpy Generator (consumed in place).
    Returns:
        (n_samples, n_assets, P) array; column order follows `prior.names`.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    mu, sigma = prior_moments(prior)
    t = prior.truncation

    z = rng.standard_normal((n_samples, n_assets, len(mu)))        # standardised draws (n, A, P)
    rejected = np.abs(z) > t                                        # entries outside the truncation window
    while np.any(rejected):
        # Redraw only the rejected entries until all lie in [-t, t].
        z[rejected] = rng.standard_normal(np.count_nonzero(rejected))
        rejected = np.abs(z) > t

    parameters = mu + sigma * z                                     # phi-space; (P,) broadcasts over (n, A, P)
    mask = log_mask(prior)
    parameters[..., mask] = np.exp(parameters[..., mask])           # back to physical units
    return parameters
