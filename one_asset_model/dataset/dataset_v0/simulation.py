"""Heston path simulation: parameters -> (S_t, v_t) paths, full-truncation Euler scheme.

    dS = drift * S dt + sqrt(v) S dW_S
    dv = kappa (theta - v) dt + xi sqrt(v) dW_v,      corr(dW_S, dW_v) = rho

Simulated in log-price x = log S. All arrays carry an asset axis A (A = 1 for now);
the step formulas are element-wise, so only `correlated_increments` must change for
multi-asset (cross-asset correlation).

Legacy source: `make_euler_grid`, `correlated_increments`, `und_and_var_step`,
`euler_maruyama_sim` in `one_asset_model/legacy/data_generation_underlying.py`.

Pipeline position: stage 3, after `prior.sample_parameters`; its (prices, variances)
output is returned by `main.generate`.

Functions:
    time_grid               - uniform Euler grid 0..horizon and step dt.
    correlated_increments   - correlated Brownian increments for one step.
    full_truncation_step    - one Euler step of (log S, v).
    simulate_paths          - loops the step over the grid for all parameter rows.
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig, TimeGridConfig


def time_grid(grid: TimeGridConfig) -> tuple[np.ndarray, float]:
    """Uniform Euler time grid.

    Args:
        grid: time-grid configuration.
    Returns:
        (times, dt): times = 0, dt, ..., horizon, shape (n_steps + 1,), in years;
        dt = 1 / steps_per_year is the step in years.
    """
    dt = 1.0 / grid.steps_per_year
    return np.arange(grid.n_steps + 1) * dt, dt


def correlated_increments(
    n_paths: int, dt: float, rho: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Brownian increments for one step, each of shape (n_paths, A), variance dt.

    Cholesky mixing: dW_v = sqrt(dt) (rho z0 + sqrt(1 - rho^2) z1) has correlation rho with
    dW_S = sqrt(dt) z0. Assets are independent (no cross-asset correlation yet).

    Args:
        n_paths: number of paths n.
        dt: step size in years.
        rho: (n, A) correlation between price and variance shocks, per path and asset.
        rng: numpy Generator (consumed in place).
    Returns:
        (dW_S, dW_v), each (n, A): increments of the price and variance Brownian motions.
    """
    # last axis holds two independent N(0,1) draws per (path, asset): z0 -> dW_S, z1 -> orthogonal part of dW_v
    z = rng.standard_normal((n_paths, rho.shape[-1], 2))      # (n, A, 2)
    sqrt_dt = np.sqrt(dt)
    dW_S = sqrt_dt * z[..., 0]
    dW_v = sqrt_dt * (rho * z[..., 0] + np.sqrt(1.0 - rho**2) * z[..., 1])
    return dW_S, dW_v


def full_truncation_step(x, v, kappa, theta, xi, drift, dt, dW_S, dW_v):
    """Advance log-price x and raw variance v by one full-truncation Euler step.

    x' = x + (drift - v+/2) dt + sqrt(v+) dW_S          (Ito form of d log S)
    v' = v + kappa (theta - v+) dt + xi sqrt(v+) dW_v,   v+ = max(v, 0)

    v may go negative under the discretisation; max(v, 0) is used in both drift and
    diffusion, while the raw v is kept in the first term (that is "full truncation").
    The state v is therefore unfloored, so a negative v can recover through the
    mean-reversion term.

    Args:
        x: (n, A) current log-price log S.
        v: (n, A) current raw variance.
        kappa, theta, xi: (n, A) mean-reversion speed, long-run variance, vol of vol.
        drift: scalar risk-neutral drift r - q (per year).
        dt: step in years.
        dW_S, dW_v: (n, A) correlated Brownian increments for this step.
    Returns:
        (x_next, v_next), each (n, A).
    """
    v_positive = np.maximum(v, 0.0)       # floor so that sqrt and the drift terms stay real/valid
    sqrt_v = np.sqrt(v_positive)
    x_next = x + (drift - 0.5 * v_positive) * dt + sqrt_v * dW_S      # -v/2 is the Ito correction that keeps S a martingale (for drift = 0)
    v_next = v + kappa * (theta - v_positive) * dt + xi * sqrt_v * dW_v
    return x_next, v_next


def simulate_paths(
    cfg: SimulationConfig, parameters: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate full paths for every parameter row.

    Starts from S_0 and v_0 and applies `full_truncation_step` n_steps times with fresh
    correlated increments; parameters stay constant along each path.

    Args:
        cfg: run configuration (time grid and market S_0, drift are used).
        parameters: (n, A, 5) columns v_0, kappa, theta, xi, rho (fixed along each path).
        rng: numpy Generator for the Brownian increments (consumed in place).
    Returns:
        prices, variances: (n, A, n_steps + 1); variances are max(v, 0).
    Raises:
        ValueError: if parameters have the wrong shape, are non-finite, negative
            (v_0, kappa, theta, xi) or have |rho| > 1.
        FloatingPointError: if the simulated prices or variances are invalid.
    """
    if parameters.ndim != 3 or parameters.shape[2] != 5 or parameters.shape[0] == 0:
        raise ValueError("parameters must have shape (n_paths, n_assets, 5).")
    if not np.all(np.isfinite(parameters)):
        raise ValueError("parameters must be finite.")
    if np.any(parameters[..., :4] < 0):
        raise ValueError("v_0, kappa, theta, xi must be non-negative.")
    if np.any(np.abs(parameters[..., 4]) > 1):
        raise ValueError("rho must be in [-1, 1].")

    times, dt = time_grid(cfg.grid)
    S_0, drift = cfg.market.S_0, cfg.market.drift
    n_paths = parameters.shape[0]
    v_0, kappa, theta, xi, rho = np.moveaxis(parameters, -1, 0)   # parameter axis first, then unpacked: each (n, A)

    prices = np.empty(parameters.shape[:2] + (len(times),))       # (n, A, n_steps + 1)
    variances = np.empty_like(prices)
    prices[..., 0] = S_0
    variances[..., 0] = v_0

    x = np.full(v_0.shape, np.log(S_0))      # log-price state, (n, A)
    v = v_0.copy()                           # raw variance state; copy so the caller's array is not aliased
    for step in range(1, len(times)):
        dW_S, dW_v = correlated_increments(n_paths, dt, rho, rng)
        x, v = full_truncation_step(x, v, kappa, theta, xi, drift, dt, dW_S, dW_v)
        prices[..., step] = np.exp(x)                  # back from log-price to price
        variances[..., step] = np.maximum(v, 0.0)      # store the floored variance; state v stays raw

    # final sanity check (non-finite values would indicate overflow from extreme parameters)
    if not (np.all(np.isfinite(prices)) and np.all(prices > 0) and np.all(np.isfinite(variances))):
        raise FloatingPointError("Simulation produced invalid prices or variances; check parameters.")
    return prices, variances
