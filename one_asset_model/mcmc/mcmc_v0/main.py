"""Entry point of the mcmc package: DRAM on the linear debug problem, plus a smoke test.

    linear debug dataset -> log posterior of one observation -> DRAM chain
                         -> comparison with the exact truncated-Gaussian posterior

Run the smoke test with:  uv run python -m one_asset_model.mcmc.mcmc_v0.main

Pipeline position: top level of the mcmc package; consumes `config`, `dram`, `targets`
and the dataset's `generate_linear_debug`.

Functions:
    _streams         - one seed -> two independent generators (chain, reference).
    run_linear_debug - chain + exact reference samples for one ground-truth corner.
    main             - smoke test: shapes, validity, reproducibility, stream separation,
                       running-covariance check and the known-answer comparison.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.linear_debug import (
    phi_box,
    sample_reference_posterior,
)
from one_asset_model.dataset.dataset_v0.main import generate_linear_debug
from one_asset_model.dataset.dataset_v0.prior import prior_moments
from one_asset_model.mcmc.mcmc_v0.config import DRAMConfig
from one_asset_model.mcmc.mcmc_v0.dram import (
    acceptance_rates,
    effective_sample_size,
    initial_covariance,
    run_dram,
)
from one_asset_model.mcmc.mcmc_v0.targets import linear_debug_log_posterior


def _streams(cfg: DRAMConfig) -> list[np.random.Generator]:
    """One seed -> two independent generators: chain, reference (append-only order).

    Args:
        cfg: sampler configuration (only cfg.seed is used).
    Returns:
        [chain_rng, reference_rng].
    """
    # spawn(2): statistically independent child seeds, so the reference size cannot affect the chain
    return [np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(2)]


def run_linear_debug(
    cfg_sim: SimulationConfig, cfg_dram: DRAMConfig, corner: int = 0, n_ref: int = 100_000
) -> dict:
    """Run DRAM on the linear debug posterior of one ground-truth corner.

    The chain starts at the prior centre mu (inside the box, and deliberately neither the
    truth nor the posterior mean, so the chain has to travel).

    Args:
        cfg_sim: dataset configuration (prior, linear_debug, seed of the dataset).
        cfg_dram: sampler configuration.
        corner: which of the 32 ground-truth corners / observations to use.
        n_ref: number of exact reference samples drawn for comparison.
    Returns:
        dict: everything `run_dram` returns, plus
            reference: (n_ref, P) exact posterior samples; phi_star: (P,) truth;
            post_mean: (P,) and post_cov: (P, P) of the untruncated posterior;
            config: {"simulation": ..., "dram": ...} for regeneration.
    """
    lin = generate_linear_debug(cfg_sim)
    log_post = linear_debug_log_posterior(cfg_sim, lin["A"], lin["s_hat_test"][corner])
    mu, sigma = prior_moments(cfg_sim.prior)
    chain_rng, ref_rng = _streams(cfg_dram)
    out = run_dram(cfg_dram, log_post, mu, initial_covariance(cfg_dram, sigma), chain_rng)
    reference = sample_reference_posterior(cfg_sim, lin["post_mean"][corner], lin["post_cov"], n_ref, ref_rng)
    return out | {
        "reference": reference,
        "phi_star": lin["phi_star"][corner],
        "post_mean": lin["post_mean"][corner],
        "post_cov": lin["post_cov"],
        "phi_0": mu,
        "config": {"simulation": cfg_sim.to_dict(), "dram": cfg_dram.to_dict()},
    }


def main() -> int:
    """Smoke test of the sampler; prints PASS/FAIL per check.

    Returns:
        0 if every check passes, 1 otherwise (used as the process exit code).
    """
    cfg_sim = SimulationConfig(seed=42)
    cfg = DRAMConfig(seed=0)
    out = run_linear_debug(cfg_sim, cfg)
    chain, stage, ref = out["chain"], out["stage"], out["reference"]
    P = len(cfg_sim.prior.names)
    checks: dict[str, bool] = {}

    # 1. shapes, validity
    checks["shapes"] = (
        chain.shape == (cfg.n_steps, P) and out["log_post"].shape == stage.shape == (cfg.n_steps,)
        and out["final_cov"].shape == (P, P)
    )
    checks["finite"] = bool(np.all(np.isfinite(chain)) and np.all(np.isfinite(out["log_post"])))
    lo, hi = phi_box(cfg_sim)
    checks["inside prior box"] = bool(np.all((chain >= lo) & (chain <= hi)))
    checks["stage values in {0,1,2}, stage 2 used"] = bool(set(np.unique(stage)) <= {0, 1, 2} and np.any(stage == 2))
    checks["n_steps <= n_evals <= 2 n_steps"] = cfg.n_steps <= out["n_evals"] <= 2 * cfg.n_steps

    # 2. reproducibility and stream separation
    checks["same seed -> identical"] = np.array_equal(chain, run_linear_debug(cfg_sim, cfg)["chain"])
    checks["other seed -> different"] = not np.array_equal(
        chain, run_linear_debug(cfg_sim, replace(cfg, seed=1))["chain"]
    )
    cfg_back = DRAMConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    checks["JSON round-trip reruns identically"] = cfg_back == cfg and np.array_equal(
        chain, run_linear_debug(cfg_sim, cfg_back)["chain"]
    )
    checks["reference size does not change the chain"] = np.array_equal(
        chain, run_linear_debug(cfg_sim, cfg, n_ref=50)["chain"]
    )

    # 3. adaptation
    _, sigma = prior_moments(cfg_sim.prior)
    cov_0 = initial_covariance(cfg, sigma)
    checks["adaptation changes the covariance"] = not np.allclose(out["final_cov"], cov_0)
    fixed = run_linear_debug(cfg_sim, replace(cfg, use_adapt=False))
    checks["use_adapt=False keeps C_0"] = bool(np.allclose(fixed["final_cov"], cov_0))
    checks["running cov == np.cov of the history"] = bool(np.allclose(
        # history = start point phi_0 plus all draws; np.cov wants variables in rows, hence the transpose
        out["final_running_cov"], np.cov(np.vstack([out["phi_0"], chain]).T), rtol=1e-8, atol=1e-12
    ))

    # 4. known answer: truncated Gaussian posterior
    post = chain[cfg.n_burn:]                                        # drop burn-in draws
    ess = effective_sample_size(post)                                # (P,) autocorrelation-corrected sample size
    # Monte Carlo standard error of the difference of means: chain variance / ESS + reference variance / n_ref
    se =np.sqrt(post.var(axis=0, ddof=1) / ess + ref.var(axis=0, ddof=1) / len(ref))
    checks["mean matches reference (4 SE)"] = bool(np.all(np.abs(post.mean(axis=0) - ref.mean(axis=0)) < 4 * se))
    checks["std within 10% of reference"] = bool(np.all(np.abs(post.std(axis=0, ddof=1) / ref.std(axis=0, ddof=1) - 1) < 0.10))
    checks["correlations within 0.1 of reference"] = bool(
        np.all(np.abs(np.corrcoef(post.T) - np.corrcoef(ref.T)) < 0.1)
    )

    # 5. delayed rejection only adds acceptances (same adaptation, DR switched off)
    no_dr = run_linear_debug(cfg_sim, replace(cfg, use_dr=False))
    rates, rates_no_dr = acceptance_rates(stage, cfg.n_burn), acceptance_rates(no_dr["stage"], cfg.n_burn)
    checks["DR total acceptance >= no-DR acceptance"] = rates["total"] >= rates_no_dr["total"]

    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nDRAM  acceptance first/second/total = {rates['first']:.3f} / {rates['second']:.3f} / {rates['total']:.3f}")
    print(f"AM    acceptance total              = {rates_no_dr['total']:.3f}")
    print(f"fixed MH acceptance total           = {acceptance_rates(fixed['stage'], cfg.n_burn)['total']:.3f}")
    print(f"ESS DRAM  = {np.round(ess).astype(int)}")
    print(f"ESS AM    = {np.round(effective_sample_size(no_dr['chain'][cfg.n_burn:])).astype(int)}")
    print(f"ESS fixed = {np.round(effective_sample_size(fixed['chain'][cfg.n_burn:])).astype(int)}")
    print(f"chain mean = {np.round(post.mean(axis=0), 3)}\nref mean   = {np.round(ref.mean(axis=0), 3)}\nphi*       = {np.round(out['phi_star'], 3)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
