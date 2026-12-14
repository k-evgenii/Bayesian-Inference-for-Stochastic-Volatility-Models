"""Gaussian prior on the Heston parameters and the 32 corner true values.

The parameter vector is (v_0, kappa, theta, xi, rho). We work in phi-space:
phi = log(parameter) for v_0, kappa, theta, xi and phi = parameter for rho.
The physical box below is mapped to phi-space, and the prior is the Gaussian
N(mu_0, diag(sigma^2)) centred on that box. It is NOT truncated, so a Gaussian
likelihood gives an exactly Gaussian posterior.

Numerically identical to `dataset_v0.prior.prior_moments` and
`dataset_v0.ground_truth.corner_parameters` for the default configuration.

Pipeline position: the first stage of the v2 dataset. The generators import
`prior_moments` for (mu_0, Sigma_0) and `corners` for the true parameter x_true.
"""

from __future__ import annotations

from itertools import product

import numpy as np

# --- 1. init: the parameters and the prior box ----------------------------------------------

NAMES = ("v_0", "kappa", "theta", "xi", "rho")

# Physical prior box, one (lo, hi) row per parameter.
RANGES = np.array(
    [
        (0.05, 0.50),   # v_0
        (0.05, 5.00),   # kappa
        (0.01, 0.50),   # theta
        (0.05, 1.50),   # xi
        (-0.95, 0.10),  # rho
    ]
)  # (5, 2)

# True where phi = log(parameter); rho lives on its natural scale.
LOG_SCALE = np.array([True, True, True, True, False])  # (5,)


# --- 2. algorithms: the phi map, the prior moments, the corners -----------------------------


def to_phi(x: np.ndarray) -> np.ndarray:
    """Physical parameters (..., 5) to phi-space: log on the log-scale columns."""
    phi = np.array(x, dtype=float)  # copy, so the input is never modified
    phi[..., LOG_SCALE] = np.log(phi[..., LOG_SCALE])
    return phi


def from_phi(phi: np.ndarray) -> np.ndarray:
    """Phi-space parameters (..., 5) back to physical units: exp on the log-scale columns."""
    x = np.array(phi, dtype=float)
    x[..., LOG_SCALE] = np.exp(x[..., LOG_SCALE])
    return x


def prior_moments() -> tuple[np.ndarray, np.ndarray]:
    """Centre mu_0 and half-width sigma of the prior box in phi-space, each (5,).

    The box [lo, hi] (in phi-space) sits at mu_0 -/+ sigma, so
    mu_0 = (lo + hi) / 2 and sigma = (hi - lo) / 2. The prior covariance is diag(sigma^2).
    """
    # RANGES.T is (2, 5): row 0 = lo, row 1 = hi. Log is monotone, so lo < hi in phi-space too.
    lo, hi = to_phi(RANGES.T)
    return (lo + hi) / 2, (hi - lo) / 2


def corners(offset: float = 0.75) -> np.ndarray:
    """The 32 corner parameters in PHYSICAL units, shape (32, 5).

    In phi-space corner k is mu_0 + s * offset * sigma, where s is sign pattern k of
    itertools.product((-1, +1), repeat=5): row 0 is all minus, the last row all plus,
    and rho flips fastest. So every corner is at 75% of the way to the box border.
    """
    mu_0, sigma = prior_moments()  # each (5,)
    signs = np.array(list(product((-1.0, 1.0), repeat=5)))  # (32, 5)
    return from_phi(mu_0 + signs * offset * sigma)  # (5,) broadcasts over the 32 rows
