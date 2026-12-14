"""Option surfaces on every observation date: exact (clean) out-of-the-money quotes.

For each path and date the surface is a deterministic function of the variance on that date and
the four parameters (Markov property), priced with the COS method (`cos_method.py`). Strikes are
re-centred on the current spot (ratios K / S_t, the same on every date) and times to maturity are
constant, so every date has the same (M, J) shape. Quotes are per unit of spot: absolute price
= quote * S_t.

Legacy source: none (new).

Pipeline position: after `simulation.simulate_paths` (needs `variances` and `parameters`) and
`strike_grid.strike_grid`; feeds `option_noise.py` and `build_options.py`.

Functions:
    observation_days - trading days on which a surface is stored.
    strike_ratios    - (M, J) strike / spot ratios.
    otm_quotes       - clip puts to no-arbitrage bounds and turn them into out-of-the-money quotes.
    price_surfaces   - clean quotes for all paths, in chunks, with the NumPy or CuPy backend.
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.strike_grid import strike_grid


def observation_days(cfg: SimulationConfig) -> np.ndarray:
    """Trading days on which a surface is stored: every, 2*every, ..., up to the horizon.

    Args:
        cfg: run configuration (uses observation.every_days and grid.horizon_days).
    Returns:
        (D,) int array of trading days (1-based; day d is Euler step d * steps_per_day).
    """
    return np.arange(cfg.observation.every_days, cfg.grid.horizon_days + 1, cfg.observation.every_days)


def strike_ratios(cfg: SimulationConfig) -> np.ndarray:
    """Strike over spot K / S_t for every maturity and moneyness column.

    Args:
        cfg: run configuration.
    Returns:
        (M, J) array; the same on every date because strikes are re-centred on the current spot.
    """
    return strike_grid(cfg) / cfg.market.S_0


def otm_quotes(cfg: SimulationConfig, puts: np.ndarray) -> np.ndarray:
    """Clip puts to the no-arbitrage bounds and return the out-of-the-money quote per column.

    Put if z_j < 0, call if z_j >= 0; calls come from put-call parity. Clipping removes the tiny
    negative values the COS sum can produce far out of the money.

    Args:
        cfg: run configuration (maturities, z_grid, rate, drift).
        puts: (c, D, M, J) unclipped put prices per unit spot.
    Returns:
        (c, D, M, J) quotes per unit spot.
    """
    tau = np.array(cfg.options.maturities)[:, None]                 # (M, 1)
    ratios = strike_ratios(cfg)                                     # (M, J)
    r, q = cfg.market.rate, cfg.market.rate - cfg.market.drift
    disc_k, disc_s = ratios * np.exp(-r * tau), np.exp(-q * tau)    # (M, J), (M, 1)
    puts = np.clip(puts, 0.0, disc_k)
    calls = np.clip(puts + disc_s - disc_k, np.maximum(disc_s - disc_k, 0.0), disc_s)
    is_call = np.array(cfg.options.z_grid) >= 0                     # (J,)
    return np.where(is_call, calls, puts)


def price_surfaces(
    cfg: SimulationConfig,
    variances: np.ndarray,
    parameters: np.ndarray,
    backend: str = "numpy",
    chunk_paths: int | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Clean out-of-the-money quotes for every path, date, maturity and strike.

    Args:
        cfg: run configuration (cos, observation, options, market, grid).
        variances: (n, A, n_steps + 1) simulated variances.
        parameters: (n, A, 5) columns v_0, kappa, theta, xi, rho.
        backend: "numpy" or "cupy" (same maths; CuPy runs on the GPU).
        chunk_paths: paths priced at once; default keeps the work arrays near 1.5 GB.
        out: optional array (n, A, D, M, J) to fill (for example a memory map); allocated if None.
    Returns:
        (n, A, D, M, J) quotes per unit spot (the `out` array if given).
    Raises:
        NotImplementedError: if A != 1. ValueError: unknown backend or wrong parameter columns.
        FloatingPointError: if any quote is not finite.
    """
    if parameters.shape[1] != 1:
        raise NotImplementedError("only n_assets = 1 for now.")
    if cfg.prior.names != ("v_0", "kappa", "theta", "xi", "rho"):
        raise ValueError("parameter columns must be v_0, kappa, theta, xi, rho.")
    if backend == "numpy":
        from one_asset_model.dataset.dataset_v0.cos_method import cos_put_rows as rows
    elif backend == "cupy":
        from one_asset_model.dataset.dataset_v0.cos_method_cupy import cos_put_rows as rows
    else:
        raise ValueError("backend must be 'numpy' or 'cupy'.")

    n = parameters.shape[0]
    steps = observation_days(cfg) * cfg.grid.steps_per_day              # (D,) Euler step of each date
    maturities = np.array(cfg.options.maturities)
    ratios = strike_ratios(cfg)
    D, M, J = len(steps), ratios.shape[0], ratios.shape[1]
    if out is None:
        out = np.empty((n, 1, D, M, J))
    if chunk_paths is None:
        chunk_paths = max(1, int(1.5e9 // (D * M * cfg.cos.n_terms * 16 * 8)))   # ~1.5 GB of complex work arrays

    for i in range(0, n, chunk_paths):
        sl = slice(i, i + chunk_paths)
        v = variances[sl, 0][:, steps][:, :, None]                                # (c, D, 1)
        kappa, theta, xi, rho = (parameters[sl, 0, k][:, None, None] for k in (1, 2, 3, 4))   # (c, 1, 1)
        puts = rows(v, maturities[None, None, :], kappa, theta, xi, rho, ratios[None, None],
                    cfg.market.drift, cfg.market.rate,
                    cfg.cos.n_terms, cfg.cos.range_multiplier, cfg.cos.c2_floor)   # (c, D, M, J)
        out[sl, 0] = otm_quotes(cfg, puts)
    if not np.isfinite(out).all():
        raise FloatingPointError("option quotes contain non-finite values.")
    return out
