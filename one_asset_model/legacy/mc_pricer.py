"""Nested Monte Carlo pricing of the option surface, on the GPU (torch).

Independent second labeller next to the Fourier pricer. For every observation
date the variance v_t is the starting state; N risk-neutral Heston paths are
simulated from it out to the longest maturity with the SAME full-truncation
Euler step as the main simulator, and the spot is recorded at every maturity,
so all contracts of a date share the same paths (common random numbers).

Prices are normalised by the date's spot: simulate S_t = 1 and read C / S_t.
Antithetic shocks (z, -z) halve the variance of the estimator; the reported
standard error is computed over antithetic pairs, so it is honest.

Notes
-----
* The time grid is piecewise uniform with one segment per maturity, so every
  maturity lands exactly on a step whatever `steps_per_year` is.
* Float32 on the GPU. CUDA must not be used from forked worker processes, so
  `dataset.generate_dataset` runs this labeller in the main process.
* Euler bias grows as the Feller ratio falls, so coarse `steps_per_year`
  makes Monte Carlo and Fourier prices disagree there by construction.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from one_asset_model.legacy.data_generation_underlying import MATURITIES


def default_device() -> torch.device:
    """Return the CUDA device if one is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    """Create a seeded torch random generator living on `device`.

    Args:
        seed: integer seed (cast with int()).
        device: device on which the random numbers will be drawn; a generator
            can only be used with tensors on its own device.

    Returns:
        A torch.Generator; pass it to `mc_price_surface` for reproducibility.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


@torch.no_grad()
def mc_price_surface(
    v_daily: np.ndarray,
    params_row: np.ndarray,
    ratio: np.ndarray,
    r: float,
    generator: torch.Generator,
    n_paths: int = 2048,
    steps_per_year: int = 252,
    maturities: np.ndarray = MATURITIES,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalised call surface C / S_t by nested Monte Carlo, one sample.

    v_daily : (n_obs,) variance at each observation date.
    params_row : (5,) = v_0, kappa, theta, xi, rho (v_0 is not used: the
        start state of each nested run is v_daily[t]).
    ratio : (M, J) strikes K / S_t.
    Returns (price, se), both float32 (n_obs, M, J). se is the Monte Carlo
    standard error of each price.

    Other args: r is the risk-free rate (drift of the simulated log-price);
    generator is a torch.Generator on the compute device (see
    `make_generator`); n_paths is the number of nested paths per date (even,
    half are antithetic mirrors); steps_per_year is the Euler resolution;
    maturities are the (M,) option maturities in years.

    Maths: from S = 1 and v = v_daily[t], simulate risk-neutral paths to each
    maturity T and estimate C/S_t = exp(-r T) E[max(S_T - K/S_t, 0)] by the
    sample mean over antithetic pair averages. Standard error = exp(-rT) *
    std(pair averages) / sqrt(n_pairs).
    """
    if n_paths < 2 or n_paths % 2:
        raise ValueError("n_paths must be an even integer >= 2 (antithetic pairs).")
    device = generator.device
    f32 = torch.float32
    D, h = len(v_daily), n_paths // 2           # D dates, h antithetic pairs
    _, kappa, theta, xi, rho = (float(z) for z in params_row)
    rho_perp = math.sqrt(1.0 - rho * rho)       # weight of the independent shock in dW_v

    # One row per date, replicated across paths: (D,) -> (D, n_paths). clone() makes
    # the expanded view a real tensor so it can be updated out of place.
    v = torch.as_tensor(np.asarray(v_daily), dtype=f32, device=device)[:, None].expand(D, n_paths).clone()
    x = torch.zeros_like(v)                                    # ln(S / S_t)
    ratio_t = torch.as_tensor(np.asarray(ratio), dtype=f32, device=device)
    M, J = ratio_t.shape
    price = torch.empty((D, M, J), dtype=f32, device=device)
    se = torch.empty_like(price)

    t_prev = 0.0
    for m, T in enumerate(maturities):
        # Advance from the previous maturity to T; ceil (with a 1e-9 guard against
        # float noise) gives the step count, and dt divides the segment exactly.
        length = float(T) - t_prev
        n_steps = max(1, math.ceil(length * steps_per_year - 1e-9))
        dt = length / n_steps
        sqrt_dt = math.sqrt(dt)
        for _ in range(n_steps):
            z = torch.randn((D, h, 2), generator=generator, device=device, dtype=f32)
            z = torch.cat((z, -z), dim=1)                      # antithetic pairs: (D, n_paths, 2)
            v_pos = v.clamp_min(0.0)                           # full truncation of the variance
            sqrt_v = v_pos.sqrt()
            dW_S = sqrt_dt * z[..., 0]
            dW_v = sqrt_dt * (rho * z[..., 0] + rho_perp * z[..., 1])   # corr(dW_S, dW_v) = rho
            x = x + (r - 0.5 * v_pos) * dt + sqrt_v * dW_S     # Euler step of d ln S
            v = v + kappa * (theta - v_pos) * dt + xi * sqrt_v * dW_v   # Euler step of dv
        payoff = (x.exp()[:, :, None] - ratio_t[m][None, None, :]).clamp_min(0.0)   # (D, N, J)
        # The first h paths and the last h are mirror images (z, -z): average them.
        pair = 0.5 * (payoff[:, :h] + payoff[:, h:])           # (D, h, J)
        disc = math.exp(-r * float(T))                         # discount factor
        price[:, m] = disc * pair.mean(dim=1)
        se[:, m] = disc * pair.std(dim=1) / math.sqrt(h)
        t_prev = float(T)

    return price.cpu().numpy(), se.cpu().numpy()
