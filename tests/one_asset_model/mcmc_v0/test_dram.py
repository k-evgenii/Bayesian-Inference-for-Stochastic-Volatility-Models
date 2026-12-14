"""Unit tests of the DRAM sampler (finer / heavier checks than the smoke test in mcmc/main.py).

Pipeline role: guards the MCMC stage (Delayed Rejection Adaptive Metropolis) that
samples Heston parameters. Checks are done on cheap targets with known answers.

Tests:
- test_log_alpha_second_matches_dense_formula / _edges: second-stage delayed-rejection
  acceptance ratio vs. a brute-force Tierney-Mira formula, and its boundary cases.
- test_update_moments_matches_np_cov: recursive mean/scatter update vs. np.cov.
- test_plain_mh_on_1d_gaussian: plain Metropolis-Hastings recovers a 1-D Gaussian.
- test_dram_recovers_truncated_gaussian: full DRAM on the linear-Gaussian debug
  problem (truncated to the prior box) vs. reference samples.
- test_config_validation: DRAMConfig rejects invalid settings.
- test_reproducible_and_stream_separation: seeding and RNG-stream independence.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.mcmc.mcmc_v0.config import DRAMConfig
from one_asset_model.mcmc.mcmc_v0.dram import (
    effective_sample_size,
    initial_covariance,
    log_alpha_second,
    run_dram,
    update_moments,
)
from one_asset_model.mcmc.mcmc_v0.main import run_linear_debug


def _log_alpha1(lp_x: float, lp_y: float) -> float:
    """First-stage log acceptance: min(0, log pi(y) - log pi(x)) for a symmetric proposal.

    Args:
        lp_x: log target density at the current point x.
        lp_y: log target density at the proposal y.
    Returns:
        log alpha_1(x, y) (<= 0).
    """
    return min(0.0, lp_y - lp_x)


def test_log_alpha_second_matches_dense_formula():
    """Full Tierney-Mira ratio with ALL four proposal densities (no cancellation assumed)."""
    rng = np.random.default_rng(0)
    P, gamma = 3, 0.2
    for _ in range(50):
        M = rng.standard_normal((P, P))
        C = M @ M.T + np.eye(P)                       # first-stage covariance (SPD by construction)
        chol = np.linalg.cholesky(C)
        target = multivariate_normal(rng.standard_normal(P), np.eye(P) * 2.0)
        phi, y1, y2 = rng.standard_normal((3, P))
        lp_x, lp1, lp2 = target.logpdf(phi), target.logpdf(y1), target.logpdf(y2)
        if lp1 >= lp_x or lp1 >= lp2:                 # needs y1 rejected from phi and a possible reverse path
            continue
        S1, S2 = C, gamma * C                         # stage-2 proposal covariance is shrunk by gamma
        # log_num/log_den: target * q1 * q2 * (1 - alpha1 of the reverse first try), reverse vs. forward path
        log_num = (lp2 + multivariate_normal(y2, S1).logpdf(y1) + multivariate_normal(y2, S2).logpdf(phi)
                   + np.log(1 - np.exp(_log_alpha1(lp2, lp1))))
        log_den = (lp_x + multivariate_normal(phi, S1).logpdf(y1) + multivariate_normal(phi, S2).logpdf(y2)
                   + np.log(1 - np.exp(_log_alpha1(lp_x, lp1))))
        expected = min(0.0, log_num - log_den)
        assert log_alpha_second(phi, y1, y2, lp_x, lp1, lp2, chol) == pytest.approx(expected, abs=1e-10)


def test_log_alpha_second_edges():
    """Boundary cases: -inf target at y2, reverse path that would accept y1, and -inf target at y1."""
    chol, phi, y1, y2 = np.eye(2), np.zeros(2), np.ones(2), -np.ones(2)
    assert log_alpha_second(phi, y1, y2, -1.0, -3.0, -np.inf, chol) == -np.inf     # y2 outside support
    assert log_alpha_second(phi, y1, y2, -1.0, -2.0, -3.0, chol) == -np.inf        # reverse first try would accept y1
    assert np.isfinite(log_alpha_second(phi, y1, y2, -1.0, -np.inf, -1.5, chol))   # y1 outside support is fine


def test_update_moments_matches_np_cov():
    """Welford-style recursive mean/scatter must equal batch mean and np.cov (scatter/(n-1))."""
    x = np.random.default_rng(1).standard_normal((200, 4))
    mean, scatter = x[0].copy(), np.zeros((4, 4))
    for n in range(2, 201):
        mean, scatter = update_moments(mean, scatter, x[n - 1], n)
    assert np.allclose(mean, x.mean(axis=0), atol=1e-12)
    assert np.allclose(scatter / 199, np.cov(x.T), atol=1e-10)


def test_plain_mh_on_1d_gaussian():
    """Plain random-walk MH (no DR, no adaptation) on N(1, 2^2): mean within 4 MC std errors, std within 10%."""
    cfg = DRAMConfig(n_steps=50_000, n_burn=2_000, use_dr=False, use_adapt=False, init_scale=1.0)
    out = run_dram(cfg, lambda p: float(-0.5 * ((p[0] - 1.0) / 2.0) ** 2), np.array([1.0]),
                   initial_covariance(cfg, np.array([2.0])), np.random.default_rng(3))
    x = out["chain"][cfg.n_burn:]                     # drop burn-in
    # Monte Carlo std error of the mean uses the effective (not raw) sample size
    se = np.sqrt(x.var(ddof=1) / effective_sample_size(x)[0])
    assert abs(x.mean() - 1.0) < 4 * se
    assert abs(x.std(ddof=1) / 2.0 - 1) < 0.10


@pytest.mark.parametrize("corner", [0, 31])
def test_dram_recovers_truncated_gaussian(corner):
    """DRAM on the linear-Gaussian debug posterior (truncated to the prior box) matches reference samples.

    corner selects the box corner (0 or 31, i.e. two of the 2^5 corners) the debug problem is built around.
    Means must agree within 3 combined std errors; stds within 5%.
    """
    cfg = DRAMConfig(n_steps=100_000, n_burn=10_000, seed=5)
    out = run_linear_debug(SimulationConfig(seed=42), cfg, corner=corner)
    post, ref = out["chain"][cfg.n_burn:], out["reference"]
    ess = effective_sample_size(post)
    # std error of the difference of means: chain part (via ESS) + independent reference part
    se = np.sqrt(post.var(axis=0, ddof=1) / ess + ref.var(axis=0, ddof=1) / len(ref))
    assert np.all(np.abs(post.mean(axis=0) - ref.mean(axis=0)) < 3 * se)
    assert np.all(np.abs(post.std(axis=0, ddof=1) / ref.std(axis=0, ddof=1) - 1) < 0.05)


@pytest.mark.parametrize("bad", [
    {"n_steps": 0}, {"n_burn": 20_000}, {"init_scale": 0.0}, {"adapt_start": 1},
    {"cov_scale": -1.0}, {"epsilon": 0.0}, {"dr_shrink": 1.0}, {"dr_shrink": 0.0},
])
def test_config_validation(bad):
    """Each invalid override (non-positive steps/scales, burn-in > steps, shrink outside (0,1), ...) raises ValueError."""
    with pytest.raises(ValueError):
        DRAMConfig(**bad)


def test_reproducible_and_stream_separation():
    """Same seeds give identical chains; a different sampler seed changes it; the reference-sample size
    (n_ref) does not, i.e. the chain's RNG stream is independent of the reference draw."""
    cfg_sim, cfg = SimulationConfig(seed=42), DRAMConfig(n_steps=2_000, n_burn=100)
    a = run_linear_debug(cfg_sim, cfg)["chain"]
    assert np.array_equal(a, run_linear_debug(cfg_sim, cfg)["chain"])
    assert not np.array_equal(a, run_linear_debug(cfg_sim, replace(cfg, seed=1))["chain"])
    assert np.array_equal(a, run_linear_debug(cfg_sim, cfg, n_ref=20)["chain"])
