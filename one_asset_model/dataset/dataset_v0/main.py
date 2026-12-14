"""Entry point of the dataset package: the whole pipeline in one place, plus a smoke test.

    config -> prior draws -> simulated paths (+ strike grid)
           -> ground-truth parameters (32 corners)
           -> linear-Gaussian debugging problem

Run the smoke test with:  uv run python -m one_asset_model.dataset.dataset_v0.main

Pipeline position: top level of the dataset package; it consumes `config`, `prior`,
`simulation` and `strike_grid`, and its output dict is what downstream steps (option
pricing, flow matching, MCMC) are fed.

Functions:
    _streams  - one seed -> six independent generators (prior, paths, truth, linear, option mask, option noise).
    generate  - config -> dict with parameters, prices, variances, times, strikes,
                ground-truth parameters, config.
    generate_linear_debug - config -> dict with the linear-Gaussian debugging dataset.
    _same     - exact equality of two generate() outputs (parameters, prices, variances).
    main      - smoke test: shape/validity, reproducibility, stream separation,
                martingale property, equivalence with the legacy generator, ground-truth
                corners, the linear-Gaussian problem and a tiny option-dataset build
                (shapes, noise mask, reproducibility).

The option dataset itself is written by `build_options.build`, which calls `generate` and then
prices and perturbs the quotes; `generate` does not price options.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig, TimeGridConfig
from one_asset_model.dataset.dataset_v0.ground_truth import (
    corner_parameters,
    ground_truth_parameters,
)
from one_asset_model.dataset.dataset_v0.linear_debug import (
    design_matrix,
    gaussian_posterior,
    make_test_observations,
    make_training_pairs,
    phi_box,
)
from one_asset_model.dataset.dataset_v0.prior import prior_moments, sample_parameters
from one_asset_model.dataset.dataset_v0.simulation import simulate_paths, time_grid
from one_asset_model.dataset.dataset_v0.strike_grid import strike_grid


def _streams(cfg: SimulationConfig) -> list[np.random.Generator]:
    """One seed -> six independent generators: prior, paths, ground truth, linear debug, option mask, option noise.

    SeedSequence.spawn(k) children do not depend on k, so adding a stream never changes
    the earlier ones (streams 5 and 6 were appended for the option noise). Each stream is
    statistically independent of the others, so e.g. changing the time grid (which changes how
    many numbers the path stream consumes) cannot shift the prior draws.

    Args:
        cfg: run configuration (only cfg.seed is used).
    Returns:
        list of six numpy Generators, in the order
        [prior, paths, ground truth, linear debug, option noise mask, option noise values].
    """
    return [np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(6)]


def generate(cfg: SimulationConfig) -> dict:
    """Run the pipeline. One seed -> independent streams (prior, paths, truth), so changing
    the time grid or path settings never changes the parameter draws.

    Steps: draw Heston parameters (v_0, kappa, theta, xi, rho) from the prior, simulate
    Euler-Maruyama paths of (S_t, v_t) for each draw, build the strike grid, and draw the
    ground-truth parameter rows used as test cases for inference.

    Args:
        cfg: full run configuration (seed, n_paths, prior, grid, market, options).
    Returns:
        dict with keys (n = n_paths, A = n_assets, M = #maturities, J = #z values):
            parameters: (n, A, 5) columns v_0, kappa, theta, xi, rho.
            prices:     (n, A, n_steps + 1) simulated S_t.
            variances:  (n, A, n_steps + 1) simulated v_t (floored at 0).
            times:      (n_steps + 1,) time in years.
            strikes:    (M, J) option strikes.
            truth_parameters: (n_truth, A, 5) ground-truth rows (corners repeated, shuffled).
            truth_corner_id:  (n_truth,) corner index of each ground-truth row.
            config:     cfg.to_dict(), so the run can be regenerated.
    """
    prior_rng, path_rng, truth_rng, _, _, _ = _streams(cfg)     # linear-debug and option-noise streams unused here
    parameters = sample_parameters(cfg.prior, cfg.n_paths, cfg.n_assets, prior_rng)
    prices, variances = simulate_paths(cfg, parameters, path_rng)
    truth_parameters, truth_corner_id = ground_truth_parameters(cfg, truth_rng)
    return {
        "parameters": parameters,       # (n, A, 5)
        "prices": prices,               # (n, A, n_steps + 1)
        "variances": variances,         # (n, A, n_steps + 1)
        "times": time_grid(cfg.grid)[0],    # [0] = time array; dt is discarded
        "strikes": strike_grid(cfg),    # (M, J)
        "truth_parameters": truth_parameters,   # (n_truth, A, 5)
        "truth_corner_id": truth_corner_id,     # (n_truth,)
        "config": cfg.to_dict(),
    }


def generate_linear_debug(cfg: SimulationConfig) -> dict:
    """Linear-Gaussian debugging dataset S_hat = A phi + eps with its exact posterior.

    A toy inverse problem with a known answer: phi (5 transformed Heston parameters) is observed
    through a fixed random matrix A plus Gaussian noise eps. Since the posterior is Gaussian and
    known in closed form, it can be used to check that an inference method (e.g. flow matching) is
    correct before moving to the real Heston simulator.

    Uses only the fourth seed stream, so it is independent of `generate`.

    Args:
        cfg: run configuration (uses seed, prior and linear_debug).
    Returns:
        dict (p = 5, d = obs_dim, K = 32 corners):
            A: (d, p); phi_train: (n_train, p); s_hat_train: (n_train, d);
            phi_star: (K, p) ground truth in phi-space; s_hat_test: (K, d);
            post_mean: (K, p) and post_cov: (p, p) of the untruncated Gaussian posterior.
    """
    rng = _streams(cfg)[3]      # the linear-debug stream; shared by A, training noise and test noise (order matters for reproducibility)
    A = design_matrix(cfg, rng)
    phi_train, s_hat_train = make_training_pairs(cfg, A, rng)
    phi_star, s_hat_test = make_test_observations(cfg, A, rng)
    post_mean, post_cov = gaussian_posterior(cfg, A, s_hat_test)    # covariance is the same for every test observation
    return {
        "A": A,
        "phi_train": phi_train,
        "s_hat_train": s_hat_train,
        "phi_star": phi_star,
        "s_hat_test": s_hat_test,
        "post_mean": post_mean,
        "post_cov": post_cov,
    }


def _same(a: dict, b: dict) -> bool:
    """True if two `generate` outputs agree bit-for-bit on parameters, prices and variances.

    Used to compare runs: same seed must give True, a different seed False.

    Args:
        a, b: dicts returned by `generate`.
    Returns:
        bool.
    """
    return all(np.array_equal(a[k], b[k]) for k in ("parameters", "prices", "variances"))


def main() -> int:
    """Smoke test of the dataset pipeline; prints PASS/FAIL per check.

    Returns:
        0 if every check passes, 1 otherwise (used as the process exit code).
    """
    # imported lazily so the legacy module is only needed when the smoke test runs
    from one_asset_model.legacy import data_generation_underlying as legacy

    cfg = SimulationConfig(seed=42, n_paths=200)    # small n_paths keeps the smoke test fast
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

    # 7. ground-truth parameters: 32 corners at |z| = offset, inside the ranges, not at the centre
    mu, sigma = prior_moments(cfg.prior)
    corners = corner_parameters(cfg)                                  # (32, 5), physical units
    phi_c = corners.copy()
    phi_c[:, :4] = np.log(phi_c[:, :4])                               # first four are log-scale; rho is not
    z = (phi_c - mu) / sigma                                          # standardised position in the prior; expect |z| = offset
    checks["truth: 32 distinct corners"] = len({tuple(r) for r in np.round(corners, 12)}) == 32
    checks["truth: all at |z| = 3/4"] = bool(np.allclose(np.abs(z), cfg.ground_truth.offset))
    checks["truth: inside ranges, not on borders"] = bool(np.all((corners > lo) & (corners < hi)))
    T, cid = out["truth_parameters"], out["truth_corner_id"]
    counts = np.bincount(cid, minlength=32)                           # rows per corner
    n_truth = cfg.ground_truth.n_parameters
    # balanced: every corner appears floor(n/32) or ceil(n/32) times (-(-a // b) is ceil division)
    checks["truth: shape and balanced corners"] = (
        T.shape == (n_truth, 1, 5) and counts.min() == n_truth // 32 and counts.max() == -(-n_truth // 32)
    )
    checks["truth: rows match their corner"] = bool(np.array_equal(T[:, 0, :], corners[cid]))
    checks["truth: reproducible"] = np.array_equal(generate(cfg)["truth_parameters"], T)

    # 8. linear-Gaussian debugging problem
    lin = generate_linear_debug(cfg)
    p, d = len(cfg.prior.names), cfg.linear_debug.obs_dim
    checks["linear: shapes"] = (
        lin["A"].shape == (d, p) and lin["s_hat_train"].shape == (cfg.linear_debug.n_train, d)
        and lin["post_mean"].shape == (32, p) and lin["post_cov"].shape == (p, p)
    )
    resid = lin["s_hat_train"] - lin["phi_train"] @ lin["A"].T        # should be pure noise
    checks["linear: residual std = noise_sd (5%)"] = abs(resid.std() / cfg.linear_debug.noise_sd - 1) < 0.05
    checks["linear: phi_train inside the prior box"] = bool(
        np.all((lin["phi_train"] >= phi_box(cfg)[0]) & (lin["phi_train"] <= phi_box(cfg)[1]))
    )
    # mean Euclidean distance to phi*: the data should pull the posterior mean towards the truth
    err_post = np.linalg.norm(lin["post_mean"] - lin["phi_star"], axis=1).mean()
    err_prior = np.linalg.norm(mu - lin["phi_star"], axis=1).mean()   # mu (P,) broadcasts against (K, P)
    checks["linear: posterior mean closer to phi* than prior mean"] = err_post < err_prior
    C = lin["post_cov"]
    checks["linear: posterior covariance symmetric positive definite"] = bool(
        np.allclose(C, C.T) and np.all(np.linalg.eigvalsh(C) > 0)
    )
    checks["linear: reproducible"] = np.array_equal(generate_linear_debug(cfg)["A"], lin["A"])

    # 9. option dataset on a tiny config (4 paths, a surface every 63 days, cheap COS settings)
    # (imports are local so the heavier option modules load only for this check)
    from tempfile import TemporaryDirectory

    from one_asset_model.dataset.dataset_v0.build_options import build
    from one_asset_model.dataset.dataset_v0.config import (
        COSConfig,
        ObservationConfig,
        OptionNoiseConfig,
    )

    tiny = replace(SimulationConfig(), n_paths=4, observation=ObservationConfig(every_days=63),
                   cos=COSConfig(n_terms=256, range_multiplier=12.0),
                   option_noise=OptionNoiseConfig(noisy_fraction=0.5))   # half the quotes noisy: tests both branches
    with TemporaryDirectory() as t1, TemporaryDirectory() as t2:      # two separate builds to compare; folders are deleted on exit
        o1, o2 = build(tiny, t1, backend="numpy"), build(tiny, t2, backend="numpy")   # numpy backend: runs without a GPU
        qc, qn, mk = (np.asarray(o1[k]) for k in ("quotes_clean", "quotes", "noise_mask"))   # memmaps -> arrays, (4, 1, 9, 6, 7)
        # shape = (paths, assets, surfaces, maturities, z values); 9 surfaces from a surface every 63 days, 6 maturities, 7 z values
        checks["options: shapes"] = qc.shape == (4, 1, 9, 6, 7) == qn.shape == mk.shape and o1["obs_days"].shape == (9,)
        checks["options: quotes finite and in [0, 1]"] = bool(np.isfinite(qn).all() and (qn >= 0).all() and (qc <= 1).all())
        checks["options: noise only where the mask is True"] = bool(
            mk.any() and not mk.all() and np.array_equal(qn[~mk], qc[~mk]) and bool((qn[mk] != qc[mk]).any())   # zero quotes stay zero under relative noise
        )
        checks["options: reproducible"] = all(np.array_equal(np.asarray(o1[k]), np.asarray(o2[k])) for k in ("quotes_clean", "quotes"))
        del o1, o2, qc, qn, mk      # release the memmaps (and views of them) so Windows can delete the temp folders

    # report: one line per check, then two diagnostics for eyeballing
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nmean S_T = {S_T.mean():.4f} (target {target:.4f}),  mean v_T = {V[:, 0, -1].mean():.4f}")
    print(f"linear debug: mean |m - phi*| = {err_post:.3f}  vs  mean |mu - phi*| = {err_prior:.3f}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
