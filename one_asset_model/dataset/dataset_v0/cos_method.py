"""COS (Fourier-cosine) pricing of European puts under Heston, NumPy version.

Paper: Fang & Oosterlee (2008), "A Novel Pricing Method for European Options Based on
Fourier-Cosine Series Expansions"; equation numbers in brackets below.

Legacy source: none (new).

Pipeline position: called by `option_surfaces.price_surfaces` (backend "numpy"). The CuPy
version `cos_method_cupy.py` is a line-for-line duplicate; keep the two in sync.

Functions:
    put_coefficients - frequencies w_k and put payoff coefficients U_k on [a, b] [22, 23, 29].
    cos_put_rows     - put prices per unit spot for all strikes of one row [34].
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.heston_cf import heston_cf, log_return_cumulants


def put_coefficients(a, b, n_terms):
    """Frequencies w_k = k pi/(b-a) and put payoff coefficients U_k, k = 0..N-1.

    chi_k and psi_k are the cosine integrals of e^y and of 1 over [a, 0] [22, 23];
    U_k = 2/(b-a) (-chi_k + psi_k) [29].

    Args:
        a, b: truncation interval ends, shape (..., 1) (a < 0 < b).
        n_terms: number of cosine terms N.
    Returns:
        (w, U), each (..., N).
    """
    k = np.arange(n_terms)
    w = k * np.pi / (b - a)
    chi = (np.cos(-w * a) - np.exp(a) + w * np.sin(-w * a)) / (1 + w**2)
    psi = np.where(k == 0, -a, np.sin(-w * a) / np.where(k == 0, 1.0, w))   # inner where avoids 0/0 at k = 0
    return w, 2 / (b - a) * (-chi + psi)


def cos_put_rows(v, tau, kappa, theta, xi, rho, ratios, mu, r, n_terms, L, c2_floor):
    """Put prices per unit spot for every strike ratio, from the COS sum [34].

    Args:
        v: variance now, (c, D, 1). tau: maturities, (1, 1, M).
        kappa, theta, xi, rho: parameters, (c, 1, 1).
        ratios: strike / spot, (1, 1, M, J).
        mu: log-price drift. r: interest rate. n_terms: N. L: range multiplier. c2_floor: lower bound on |c2|.
    Returns:
        puts, (c, D, M, J), NOT clipped to the no-arbitrage bounds.
    """
    x = -np.log(ratios)                                              # (1, 1, M, J)
    c1, c2 = log_return_cumulants(v, tau, kappa, theta, xi, rho, mu)  # (c, D, M)
    h = L * np.sqrt(np.maximum(np.abs(c2), c2_floor))
    a = (c1 + x.min(axis=-1) - h)[..., None]                         # (c, D, M, 1)
    b = (c1 + x.max(axis=-1) + h)[..., None]
    w, U = put_coefficients(a, b, n_terms)                           # (c, D, M, N)
    ex = lambda z: np.asarray(z)[..., None]                          # add the N axis
    F = heston_cf(w, ex(v), ex(tau), ex(kappa), ex(theta), ex(xi), ex(rho), mu) * U
    F[..., 0] *= 0.5                                                 # the prime on the sum
    out = np.empty(F.shape[:-1] + (x.shape[-1],))                    # (c, D, M, J)
    for j in range(x.shape[-1]):                                     # loop over 7 strikes: keeps memory at (c, D, M, N)
        out[..., j] = np.real((F * np.exp(1j * w * (x[..., j:j + 1] - a))).sum(axis=-1))
    return ratios * np.exp(-r * tau)[..., None] * out
