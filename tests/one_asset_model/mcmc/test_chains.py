"""Whole-chain tests for AM, DR and DRAM (mcmc/samplers.py): posterior recovery, adaptation from a bad
start covariance, reproducibility and the output layout.

Chains target the N = 5000 linear-Gaussian posterior, whose mean and covariance are known analytically.
One-step tests (acceptance probabilities, the DR step, the covariance recursion) are in test_samplers.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.mcmc.diagnostics import mcse
from one_asset_model.mcmc.loss import Loss, LossConfig
from one_asset_model.mcmc.samplers import SAMPLERS, SamplerConfig, am, dr

NAMES = ["am", "dr", "dram"]
N_ITER = 20_000


@pytest.fixture(scope="module")
def dataset():
    return LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=5000, backend="numpy", seed=42))


@pytest.fixture(scope="module")
def posterior(dataset):
    return dataset.posterior()  # (mu_N, Sigma_N)


@pytest.fixture(scope="module")
def loss(dataset):
    return Loss(dataset)


@pytest.fixture(scope="module")
def runs(loss):
    """One chain of N_ITER iterations per sampler, started at the least-squares estimate."""
    cfg = SamplerConfig(n_iter=N_ITER, t0=1000, cov_every=1000, seed=0)
    return {name: SAMPLERS[name](loss, loss.x_start(), loss.cov_start(), cfg) for name in NAMES}


# --- correctness against the analytic posterior -----------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_posterior_mean(runs, posterior, name):
    """After dropping the first half, each sample mean is within 4 batch-means MCSE of mu_N."""
    mu_N, _ = posterior
    sample = runs[name]["chain"][N_ITER // 2 :]
    assert np.all(np.abs(sample.mean(axis=0) - mu_N) < 4 * mcse(sample))


@pytest.mark.parametrize("name", NAMES)
def test_posterior_sd(runs, posterior, name):
    """After dropping the first half, each sample sd is within 10% of the analytic sd."""
    _, Sigma_N = posterior
    sample = runs[name]["chain"][N_ITER // 2 :]
    assert_allclose(sample.std(axis=0, ddof=1), np.sqrt(np.diag(Sigma_N)), rtol=0.1)


@pytest.mark.parametrize("name", NAMES)
def test_posterior_correlation(runs, posterior, name):
    """After dropping the first half, each sample correlation is within 0.1 of the analytic one."""
    _, Sigma_N = posterior
    sd = np.sqrt(np.diag(Sigma_N))
    sample = runs[name]["chain"][N_ITER // 2 :]
    assert_allclose(np.corrcoef(sample.T), Sigma_N / np.outer(sd, sd), atol=0.1)


@pytest.mark.parametrize("name", NAMES)
def test_standard_normal_target(name):
    """On a 1-d N(0, 1) target the second half of the chain has mean ~ 0 and variance ~ 1."""
    cfg = SamplerConfig(n_iter=N_ITER, t0=1000, seed=0)

    def standard_normal_loss(x):
        return 0.5 * float(x @ x)

    out = SAMPLERS[name](standard_normal_loss, np.array([0.0]), np.array([[1.0]]), cfg)
    sample = out["chain"][N_ITER // 2 :, 0]
    assert abs(sample.mean()) < 0.1  # MCSE of the mean is ~0.02
    assert_allclose(sample.var(ddof=1), 1.0, rtol=0.1)  # relative sd of the variance is ~0.03


def test_dr_accepts_more_than_plain_mh_with_a_too_wide_proposal(loss, posterior):
    """Peskun: with the same fixed C_0 = 4 Sigma_N, DR's acceptance rate beats plain MH (AM with t0 = n_iter)."""
    mu_N, Sigma_N = posterior
    cfg = SamplerConfig(n_iter=5000, t0=5000, seed=0)  # t0 = n_iter: AM never adapts, i.e. plain MH
    mh = am(loss, mu_N, 4 * Sigma_N, cfg)
    delayed = dr(loss, mu_N, 4 * Sigma_N, cfg)
    assert (delayed["stage"] > 0).mean() > (mh["stage"] > 0).mean()


@pytest.mark.parametrize("name", ["am", "dram"])
def test_adaptation_repairs_a_bad_start_covariance(loss, posterior, name):
    """From C_0 = diag(Sigma_N) / 25 (sd 5x too small, no correlation; relative error 0.97) the learned
    C_t / s_d ends within 20% of Sigma_N (0.03-0.09 over 8 seeds); without adaptation it would stay at 0.97."""
    _, Sigma_N = posterior
    C0 = np.diag(np.diag(Sigma_N)) / 25
    out = SAMPLERS[name](loss, loss.x_start(), C0, SamplerConfig(n_iter=N_ITER, seed=0))
    learned = out["cov_trace"][-1] / (2.4**2 / 5)
    assert np.linalg.norm(learned - Sigma_N) / np.linalg.norm(Sigma_N) < 0.2


# --- reproducibility ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_gives_identical_chain(loss, name):
    """The same seed reproduces the chain exactly."""
    cfg = SamplerConfig(n_iter=1000, t0=500, seed=7)
    a = SAMPLERS[name](loss, loss.x_start(), loss.cov_start(), cfg)
    b = SAMPLERS[name](loss, loss.x_start(), loss.cov_start(), cfg)
    assert np.array_equal(a["chain"], b["chain"])


@pytest.mark.parametrize("name", NAMES)
def test_different_seed_gives_different_chain(loss, name):
    """A different seed gives a different chain."""
    x0, C0 = loss.x_start(), loss.cov_start()
    a = SAMPLERS[name](loss, x0, C0, SamplerConfig(n_iter=1000, t0=500, seed=7))
    b = SAMPLERS[name](loss, x0, C0, SamplerConfig(n_iter=1000, t0=500, seed=8))
    assert not np.array_equal(a["chain"], b["chain"])


@pytest.mark.parametrize("name", NAMES)
def test_shorter_run_is_a_prefix_of_longer_run(loss, name):
    """The chain with n_iter = 1000 equals the first 1001 rows of the chain with n_iter = 2000."""
    x0, C0 = loss.x_start(), loss.cov_start()
    short = SAMPLERS[name](loss, x0, C0, SamplerConfig(n_iter=1000, t0=500, seed=5))
    long = SAMPLERS[name](loss, x0, C0, SamplerConfig(n_iter=2000, t0=500, seed=5))
    assert np.array_equal(short["chain"], long["chain"][:1001])


@pytest.mark.parametrize("name", NAMES)
def test_both_loss_forms_give_the_same_chain(dataset, loss, name):
    """The all-rows and sample-mean losses differ by a constant, so they give the identical chain."""
    cfg = SamplerConfig(n_iter=2000, t0=500, seed=5)
    all_rows = Loss(dataset, LossConfig("all_rows"))
    a = SAMPLERS[name](loss, loss.x_start(), loss.cov_start(), cfg)
    b = SAMPLERS[name](all_rows, all_rows.x_start(), all_rows.cov_start(), cfg)
    assert np.array_equal(a["chain"], b["chain"])


# --- output layout ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_output_shapes_and_dtypes(runs, name):
    """chain (n+1, d), loss (n+1,), stage (n,) int8, tries (n, d), cov_trace (n // cov_every + 1, d, d)."""
    out = runs[name]
    n, d = N_ITER, 5
    assert out["chain"].shape == (n + 1, d)
    assert out["loss"].shape == (n + 1,)
    assert out["stage"].shape == (n,)
    assert out["stage"].dtype == np.int8
    assert out["first_try"].shape == (n, d)
    assert out["second_try"].shape == (n, d)
    assert out["cov_trace"].shape == (n // 1000 + 1, d, d)


@pytest.mark.parametrize("name", NAMES)
def test_stage_values_are_0_1_or_2(runs, name):
    """stage is 0 (stayed), 1 (first try accepted) or 2 (second try accepted)."""
    assert set(np.unique(runs[name]["stage"])) <= {0, 1, 2}


@pytest.mark.parametrize("name", NAMES)
def test_stage_1_moves_to_the_first_try(runs, name):
    """Wherever stage == 1, chain[t] is first_try[t-1]."""
    out = runs[name]
    accepted = out["stage"] == 1
    assert accepted.any()
    assert np.array_equal(out["chain"][1:][accepted], out["first_try"][accepted])


@pytest.mark.parametrize("name", ["dr", "dram"])
def test_stage_2_moves_to_the_second_try(runs, name):
    """Wherever stage == 2, chain[t] is second_try[t-1]."""
    out = runs[name]
    accepted = out["stage"] == 2
    assert accepted.any()
    assert np.array_equal(out["chain"][1:][accepted], out["second_try"][accepted])
