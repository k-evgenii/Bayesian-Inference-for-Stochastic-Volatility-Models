"""Ground-truth parameters theta*: the known answer the posterior is tested against.

Each parameter sits at  phi*_i = mu_i + s_i * offset * sigma_i,  s_i in {-1, +1}, in
phi-space (log for v_0, kappa, theta, xi; identity for rho). So theta* lies at
|z| = offset (default 3/4) of the prior's half-width: close to a border but never on
it, and never at the centre, where the inverse problem is too easy.

All 2^5 = 32 sign patterns ("corners") are enumerated, not drawn at random, so the
set is reproducible and covers every corner of the box. Only parameters are produced
here; paths are simulated later from these rows.

Pipeline position: parallel to `prior` (it reuses `prior_moments`, `log_mask`); its
rows are what the synthetic-dataset builder will simulate.

Functions:
    corner_phi             - the 32 corners in phi-space.
    corner_parameters      - the 32 corners in physical units.
    ground_truth_parameters - n rows cycling through the corners, shuffled by the seed.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.prior import log_mask, prior_moments


def corner_phi(cfg: SimulationConfig) -> np.ndarray:
    """The 2^P corners mu + s * offset * sigma in phi-space, shape (2^P, P).

    Row k uses sign pattern k of itertools.product((-1, +1), repeat=P): row 0 is all
    minus, the last row all plus, and the last parameter (rho) flips fastest.

    Args:
        cfg: run configuration (uses the prior and ground_truth.offset).
    Returns:
        (2^P, P) array in phi-space (log for log-scale parameters, identity for rho).
    """
    mu, sigma = prior_moments(cfg.prior)                              # each (P,): prior centre and half-width in phi-space
    signs = np.array(list(product((-1.0, 1.0), repeat=len(mu))))     # (2^P, P), every +/-1 pattern
    return mu + signs * cfg.ground_truth.offset * sigma              # (P,) broadcasts over the 2^P rows


def corner_parameters(cfg: SimulationConfig) -> np.ndarray:
    """The corners in physical units, shape (2^P, P): exp() on the log-scale parameters.

    Args:
        cfg: run configuration.
    Returns:
        (2^P, P) array, columns ordered as cfg.prior.names (v_0, kappa, theta, xi, rho).
        Inverse of the phi-space map: exp for log-scale parameters, rho unchanged.
    """
    theta = corner_phi(cfg)                                           # fresh array, so in-place edit below is safe
    mask = log_mask(cfg.prior)                                        # (P,) boolean, True for log-scale columns
    theta[:, mask] = np.exp(theta[:, mask])
    return theta


def ground_truth_parameters(
    cfg: SimulationConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """n ground-truth rows, corners repeated as evenly as possible, in seeded random order.

    Args:
        cfg: run configuration (uses ground_truth.n_parameters, n_assets and the prior).
        rng: numpy Generator used only to shuffle the row order.
    Returns:
        parameters: (n, A, P) physical units; the same corner is used for every asset.
        corner_id: (n,) integer index of each row's corner into `corner_parameters`.
    """
    corners = corner_parameters(cfg)                                  # (2^P, P)
    n = cfg.ground_truth.n_parameters
    corner_id = np.arange(n) % len(corners)                           # 0, 1, ..., 31, 0, 1, ... -> counts differ by at most 1
    corner_id = corner_id[rng.permutation(n)]                         # seeded shuffle: not grouped
    # corners[corner_id] is (n, P); [:, None, :] adds the asset axis -> (n, 1, P); repeat along it -> (n, A, P)
    parameters = np.repeat(corners[corner_id][:, None, :], cfg.n_assets, axis=1)   # (n, A, P)
    return parameters, corner_id
