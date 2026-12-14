"""Heston characteristic function and cumulants of the log-return (NumPy version).

Paper: Fang & Oosterlee (2008), formula after eq. (34) and Table 11. Letters map as
lambda = kappa, u_bar = theta, eta = xi, u_0 = v, Delta t = tau.

Legacy source: none (new). The legacy pricer used a different (quadrature) formulation.

Pipeline position: used by `cos_method.py` (NumPy) and duplicated line for line in
`cos_method_cupy.py` (CuPy); keep the two in sync.

Functions:
    heston_cf             - characteristic function phi(w) of ln(S_T / S_t) given the variance v now.
    log_return_cumulants  - first two cumulants c1 (mean) and c2 (variance) of ln(S_T / S_t).
"""

from __future__ import annotations

import numpy as np


def heston_cf(w, v, tau, kappa, theta, xi, rho, mu):
    """Characteristic function E[exp(i w ln(S_T/S_t))] under Heston, principal sqrt and log.

    Args:
        w: frequency, real or complex array.
        v: variance now (v_t). tau: time to maturity in years.
        kappa, theta, xi, rho: Heston parameters (mean reversion, long-run variance, vol of variance, correlation).
        mu: log-price drift r - q per year.
        All arguments broadcast against each other.
    Returns:
        complex array, the broadcast shape of the arguments.
    """
    beta = kappa - 1j * rho * xi * w
    D = np.sqrt(beta**2 + (w**2 + 1j * w) * xi**2)
    G = (beta - D) / (beta + D)
    e = np.exp(-D * tau)
    return np.exp(1j * w * mu * tau + v / xi**2 * (1 - e) / (1 - G * e) * (beta - D)
                  + kappa * theta / xi**2 * (tau * (beta - D) - 2 * np.log((1 - G * e) / (1 - G))))


def log_return_cumulants(v, tau, kappa, theta, xi, rho, mu):
    """Mean c1 and variance c2 of ln(S_T/S_t) given the variance v now (Table 11).

    The paper prints theta (6 e1 - 7) in the c2 formula; that is a typo, the exact variance
    has theta (4 e1 - 5) (checked against the characteristic function), used here.

    Args: as in `heston_cf` (without w); all broadcast.
    Returns: (c1, c2), each of the broadcast shape.
    """
    e1 = np.exp(-kappa * tau)
    e2 = np.exp(-2 * kappa * tau)
    c1 = mu * tau + (1 - e1) * (theta - v) / (2 * kappa) - 0.5 * theta * tau
    c2 = (xi * tau * kappa * e1 * (v - theta) * (8 * kappa * rho - 4 * xi)
          + kappa * rho * xi * (1 - e1) * (16 * theta - 8 * v)
          + 2 * theta * kappa * tau * (-4 * kappa * rho * xi + xi**2 + 4 * kappa**2)
          + xi**2 * ((theta - 2 * v) * e2 + theta * (4 * e1 - 5) + 2 * v)
          + 8 * kappa**2 * (v - theta) * (1 - e1)) / (8 * kappa**3)
    return c1, c2
