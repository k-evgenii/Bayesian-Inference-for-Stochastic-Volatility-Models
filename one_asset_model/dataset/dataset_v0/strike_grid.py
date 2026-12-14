"""Strike grid on (maturity x standardised moneyness), where options are quoted.

    K[m, j] = S_0 exp(drift tau_m) exp(z_j sigma_ref sqrt(tau_m)),   sigma_ref = sqrt(v_0 centre)

i.e. the forward times a lognormal-style moneyness factor; sigma_ref uses the geometric
centre of the v_0 prior range, so the grid is the same for every simulated economy.

Legacy source: `MATURITIES`, `Z_GRID`, `make_strike_grid` in
`one_asset_model/legacy/data_generation_underlying.py`.

Pipeline position: independent of the simulated paths; it depends only on the config
(prior centre for v_0, market spot/drift, option grid). `main.generate` returns it
alongside the paths so that option pricing can use the same strikes for every parameter draw.

Functions:
    strike_grid - (M, J) array of strikes for the configured maturities and z values.
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.prior import prior_moments


def strike_grid(cfg: SimulationConfig) -> np.ndarray:
    """Strikes K[m, j] = F(tau_m) * exp(z_j * sigma_ref * sqrt(tau_m)).

    F(tau) = S_0 exp(drift tau) is the forward; sigma_ref * sqrt(tau) is the reference
    standard deviation of the log-price over tau, so z is moneyness in std units.

    Args:
        cfg: simulation config (uses prior, market and options).
    Returns:
        (M, J) array: M = number of maturities (rows, years), J = number of z values
        (columns); strikes are in the same units as S_0.
    """
    mu, _ = prior_moments(cfg.prior)
    v0_index = cfg.prior.names.index("v_0")
    sigma_ref = np.sqrt(np.exp(mu[v0_index]))           # exp(mu) = geometric centre of v_0 range

    T = np.asarray(cfg.options.maturities)[:, None]     # (M, 1)
    z = np.asarray(cfg.options.z_grid)[None, :]         # (1, J)
    forward = cfg.market.S_0 * np.exp(cfg.market.drift * T)     # (M, 1) forward price per maturity
    # (M, 1) * (1, J) broadcasts to (M, J)
    return forward * np.exp(z * sigma_ref * np.sqrt(T))
