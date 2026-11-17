"""Entry point of the dataset package: the whole pipeline in one place, plus a smoke test.

    config -> prior draws -> simulated paths (+ strike grid)

Run the smoke test with:  uv run python -m one_asset_model.dataset.main

Pipeline position: top level of the dataset package; it consumes `config`, `prior`,
`simulation` and `strike_grid`, and its output dict is what downstream steps (option
pricing, flow matching, MCMC) are fed.

Functions:
    generate  - config -> dict with parameters, prices, variances, times, strikes, config.
    _same     - exact equality of two generate() outputs (parameters, prices, variances).
    main      - smoke test: shape/validity, reproducibility, stream separation,
                martingale property and equivalence with the legacy generator.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np

from one_asset_model.dataset.config import SimulationConfig, TimeGridConfig
from one_asset_model.dataset.prior import sample_parameters
from one_asset_model.dataset.simulation import simulate_paths, time_grid
from one_asset_model.dataset.strike_grid import strike_grid


def generate(cfg: SimulationConfig) -> dict:
    """Run the pipeline. One seed -> two independent streams (prior, paths), so changing
    the time grid or path settings never changes the parameter draws.

    Args:
        cfg: full run configuration (seed, n_paths, prior, grid, market, options).
    Returns:
        dict with keys (n = n_paths, A = n_assets, M = #maturities, J = #z values):
            parameters: (n, A, 5) columns v_0, kappa, theta, xi, rho.
            prices:     (n, A, n_steps + 1) simulated S_t.
            variances:  (n, A, n_steps + 1) simulated v_t (floored at 0).
            times:      (n_steps + 1,) time in years.
            strikes:    (M, J) option strikes.
            config:     cfg.to_dict(), so the run can be regenerated.
    """
    # SeedSequence.spawn gives statistically independent child seeds -> two separate generators
    prior_rng, path_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(2))
    parameters = sample_parameters(cfg.prior, cfg.n_paths, cfg.n_assets, prior_rng)
    prices, variances = simulate_paths(cfg, parameters, path_rng)
    return {
        "parameters": parameters,       # (n, A, 5)
        "prices": prices,               # (n, A, n_steps + 1)
        "variances": variances,         # (n, A, n_steps + 1)
        "times": time_grid(cfg.grid)[0],    # [0] = time array; dt is discarded
        "strikes": strike_grid(cfg),    # (M, J)
        "config": cfg.to_dict(),
    }


def _same(a: dict, b: dict) -> bool:
    """True if two `generate` outputs agree bit-for-bit on parameters, prices and variances."""
    return all(np.array_equal(a[k], b[k]) for k in ("parameters", "prices", "variances"))


def main() -> int:
    """Smoke test of the dataset pipeline; prints PASS/FAIL per check.

    Returns:
        0 if every check passes, 1 otherwise (used as the process exit code).
    """
    # imported lazily so the legacy module is only needed when the smoke test runs
    from one_asset_model.legacy import data_generation_underlying as legacy

    cfg = SimulationConfig(seed=42, n_paths=200)
    out = generate(cfg)
    P, S, V = out["parameters"], out["prices"], out["variances"]     # (200,1,5), (200,1,T), (200,1,T)
    n_times = cfg.grid.n_steps + 1
    checks: dict[str, bool] = {}

    # 1. shapes and valid values
    checks["shapes"] = P.shape == (200, 1, 5) and S.shape == V.shape == (200, 1, n_times)
    checks["finite, S > 0, v >= 0"] = bool(np.all(np.isfinite(S)) and np.all(S > 0) and np.all(V >= 0))

    # 2. prior draws within the configured ranges
    lo, hi = np.array(cfg.prior.ranges).T       # each (5,); broadcasts against P's last axis
    checks["draws inside prior ranges"] = bool(np.all((P >= lo) & (P <= hi)))

    # 3. reproducibility
    checks["same seed -> identical"] = _same(out, generate(cfg))
    checks["other seed -> different"] = not _same(out, generate(replace(cfg, seed=43)))
    cfg_back = SimulationConfig.from_dict(json.loads(json.dumps(out["config"])))
    checks["JSON round-trip reruns identically"] = cfg_back == cfg and _same(out, generate(cfg_back))

    # 4. separate streams: a coarser grid keeps the same parameter draws
    # (steps_per_day=1 only changes the path stream, not the prior stream)
    coarse = generate(replace(cfg, grid=TimeGridConfig(steps_per_day=1)))
    checks["grid change keeps parameter draws"] = np.array_equal(coarse["parameters"], P)

    # 5. martingale: E[S_T] = S_0 e^{drift T}
    # (checked against the Monte Carlo standard error: std / sqrt(n); tolerance 4 SE)
    S_T = S[:, 0, -1]       # terminal price of asset 0, shape (n,)
    target = cfg.market.S_0 * np.exp(cfg.market.drift * cfg.grid.horizon)
    checks["martingale |mean S_T - F| < 4 SE"] = abs(S_T.mean() - target) < 4 * S_T.std(ddof=1) / np.sqrt(len(S_T))

    # 6. legacy equivalence with one shared rng
    # Both generators start from the same seed and consume it in the same order
    # (parameters first, then paths), so outputs must match exactly. The legacy grid
    # is one step per day (steps_per_year = 252), hence steps_per_day=1 here.
    rng_new, rng_old = np.random.default_rng(7), np.random.default_rng(7)
    small =replace(cfg, grid=TimeGridConfig(horizon_days=567, steps_per_day=1), n_paths=50)
    p_new = sample_parameters(small.prior, 50, 1, rng_new)
    s_new, v_new = simulate_paths(small, p_new, rng_new)
    p_old = legacy.sample_parameters(50, rng_old)
    t_old, _ = legacy.make_euler_grid(small.grid.horizon, small.grid.steps_per_year)
    s_old, v_old = legacy.euler_maruyama_sim(p_old, t_old, rng_old)
    checks["legacy: identical draws and paths"] = (
        np.array_equal(p_new[:, 0], p_old) and np.array_equal(s_new[:, 0], s_old) and np.array_equal(v_new[:, 0], v_old)
    )
    checks["legacy: identical strikes"] = np.allclose(     # rtol=0, atol=1e-15: essentially exact
        out["strikes"], legacy.make_strike_grid(legacy.MATURITIES, legacy.Z_GRID), rtol=0, atol=1e-15
    )

    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nmean S_T = {S_T.mean():.4f} (target {target:.4f}),  mean v_T = {V[:, 0, -1].mean():.4f}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
