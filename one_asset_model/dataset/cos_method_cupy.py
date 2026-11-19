"""COS pricing of European puts under Heston, CuPy (GPU) version.

Line-for-line duplicate of `heston_cf.py` and `cos_method.py`: the only differences are
`import cupy as cp` instead of numpy and the wrapper `cos_put_rows` at the bottom, which moves
the inputs to the GPU and the result back to NumPy. Keep the three files in sync.

Legacy source: none (new).

Pipeline position: called by `option_surfaces.price_surfaces` (backend "cupy"); CuPy is imported
only when this module is imported.

Functions:
    heston_cf, log_return_cumulants, put_coefficients, _cos_put_rows - as in the NumPy files, on the GPU.
    cos_put_rows - same signature as `cos_method.cos_put_rows`; returns a NumPy array.
"""

from __future__ import annotations

import cupy as cp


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
    D = cp.sqrt(beta**2 + (w**2 + 1j * w) * xi**2)
    G = (beta - D) / (beta + D)
    e = cp.exp(-D * tau)
    return cp.exp(1j * w * mu * tau + v / xi**2 * (1 - e) / (1 - G * e) * (beta - D)
                  + kappa * theta / xi**2 * (tau * (beta - D) - 2 * cp.log((1 - G * e) / (1 - G))))


def log_return_cumulants(v, tau, kappa, theta, xi, rho, mu):
    """Mean c1 and variance c2 of ln(S_T/S_t) given the variance v now (Table 11).

    The paper prints theta (6 e1 - 7) in the c2 formula; that is a typo, the exact variance
    has theta (4 e1 - 5) (checked against the characteristic function), used here.

    Args: as in `heston_cf` (without w); all broadcast.
    Returns: (c1, c2), each of the broadcast shape.
    """
    e1 = cp.exp(-kappa * tau)
    e2 = cp.exp(-2 * kappa * tau)
    c1 = mu * tau + (1 - e1) * (theta - v) / (2 * kappa) - 0.5 * theta * tau
    c2 = (xi * tau * kappa * e1 * (v - theta) * (8 * kappa * rho - 4 * xi)
          + kappa * rho * xi * (1 - e1) * (16 * theta - 8 * v)
          + 2 * theta * kappa * tau * (-4 * kappa * rho * xi + xi**2 + 4 * kappa**2)
          + xi**2 * ((theta - 2 * v) * e2 + theta * (4 * e1 - 5) + 2 * v)
          + 8 * kappa**2 * (v - theta) * (1 - e1)) / (8 * kappa**3)
    return c1, c2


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
    k = cp.arange(n_terms)
    w = k * cp.pi / (b - a)
    chi = (cp.cos(-w * a) - cp.exp(a) + w * cp.sin(-w * a)) / (1 + w**2)
    psi = cp.where(k == 0, -a, cp.sin(-w * a) / cp.where(k == 0, 1.0, w))   # inner where avoids 0/0 at k = 0
    return w, 2 / (b - a) * (-chi + psi)


def _cos_put_rows(v, tau, kappa, theta, xi, rho, ratios, mu, r, n_terms, L, c2_floor):
    """Put prices per unit spot for every strike ratio, from the COS sum [34].

    Args:
        v: variance now, (c, D, 1). tau: maturities, (1, 1, M).
        kappa, theta, xi, rho: parameters, (c, 1, 1).
        ratios: strike / spot, (1, 1, M, J).
        mu: log-price drift. r: interest rate. n_terms: N. L: range multiplier. c2_floor: lower bound on |c2|.
    Returns:
        puts, (c, D, M, J), NOT clipped to the no-arbitrage bounds.
    """
    x = -cp.log(ratios)                                              # (1, 1, M, J)
    c1, c2 = log_return_cumulants(v, tau, kappa, theta, xi, rho, mu)  # (c, D, M)
    h = L * cp.sqrt(cp.maximum(cp.abs(c2), c2_floor))
    a = (c1 + x.min(axis=-1) - h)[..., None]                         # (c, D, M, 1)
    b = (c1 + x.max(axis=-1) + h)[..., None]
    w, U = put_coefficients(a, b, n_terms)                           # (c, D, M, N)
    ex = lambda z: cp.asarray(z)[..., None]                          # add the N axis
    F = heston_cf(w, ex(v), ex(tau), ex(kappa), ex(theta), ex(xi), ex(rho), mu) * U
    F[..., 0] *= 0.5                                                 # the prime on the sum
    out = cp.empty(F.shape[:-1] + (x.shape[-1],))                    # (c, D, M, J)
    for j in range(x.shape[-1]):                                     # loop over 7 strikes: keeps memory at (c, D, M, N)
        out[..., j] = cp.real((F * cp.exp(1j * w * (x[..., j:j + 1] - a))).sum(axis=-1))
    return ratios * cp.exp(-r * tau)[..., None] * out


def cos_put_rows(v, tau, kappa, theta, xi, rho, ratios, mu, r, n_terms, L, c2_floor):
    """GPU version of `cos_method.cos_put_rows`: arrays go to the GPU, a NumPy array comes back.

    Args and shapes: see `cos_method.cos_put_rows`; scalars (mu, r, n_terms, L, c2_floor) stay Python numbers.
    Returns:
        puts, (c, D, M, J), NumPy array, NOT clipped.
    """
    arrays = [cp.asarray(z) for z in (v, tau, kappa, theta, xi, rho, ratios)]
    result = _cos_put_rows(*arrays, mu, r, n_terms, L, c2_floor)
    out = cp.asnumpy(result)
    del result, arrays
    cp.get_default_memory_pool().free_all_blocks()      # return GPU memory between chunks
    return out
