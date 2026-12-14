"""Tests for one step of AM, DR and DRAM (mcmc/samplers.py): acceptance probabilities, the DR step, adaptation.

Whole-chain tests (posterior recovery, reproducibility, output layout) are in test_chains.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import multivariate_normal

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.mcmc import samplers
from one_asset_model.mcmc.loss import Loss
from one_asset_model.mcmc.samplers import (
    SAMPLERS,
    SamplerConfig,
    adapted_cov,
    dr,
    dr_prob,
    dr_step,
    metropolis_prob,
    update_mean_cov,
)


@pytest.fixture(scope="module")
def loss():
    dataset = LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=5000, backend="numpy", seed=42))
    return Loss(dataset)


def quadratic_problem(seed):
    """A 3-d quadratic loss 1/2 x^T P x, a proposal covariance C and a rejected-first-try configuration.

    Returns x, y1, y2, loss, C so that alpha_1(x, y1) < 1 and alpha_1(y2, y1) < 1 (y1 is worse than both).
    """
    rng = np.random.default_rng(seed)
    P = np.cov(rng.standard_normal((3, 10)), ddof=0) + np.eye(3)  # (3, 3) SPD
    C = np.cov(rng.standard_normal((3, 10)), ddof=0) + 0.5 * np.eye(3)
    x = 0.3 * rng.standard_normal(3)
    y2 = x + 0.2 * rng.standard_normal(3)
    y1 = x + 2.0 * rng.standard_normal(3)

    def loss(a):
        return 0.5 * a @ P @ a

    assert loss(y1) > max(loss(x), loss(y2))
    return x, y1, y2, loss, C


# --- acceptance probabilities ------------------------------------------------------------------


def test_metropolis_prob_is_one_when_loss_decreases():
    """A move to a lower loss is always accepted."""
    assert metropolis_prob(5.0, 3.0) == 1.0


def test_metropolis_prob_is_exp_of_minus_the_increase():
    """A move to a higher loss is accepted with probability exp(-delta)."""
    assert_allclose(metropolis_prob(3.0, 5.0), np.exp(-2.0), rtol=1e-15)


@pytest.mark.parametrize("seed", range(6))
def test_dr_prob_matches_brute_force_densities(seed):
    """dr_prob equals the Tierney-Mira ratio built from scipy densities, with all four proposal densities."""
    x, y1, y2, loss, C = quadratic_problem(seed)
    s = 5.0

    def pi(a):
        return np.exp(-loss(a))

    def q1(a, centre):  # first-try density N(a; centre, C)
        return multivariate_normal.pdf(a, mean=centre, cov=C)

    def q2(a, centre):  # second-try density N(a; centre, C / s^2)
        return multivariate_normal.pdf(a, mean=centre, cov=C / s**2)

    def alpha1(a, b):
        return min(1.0, pi(b) / pi(a))

    numerator = pi(y2) * q1(y1, y2) * q2(x, y2) * (1 - alpha1(y2, y1))
    denominator = pi(x) * q1(y1, x) * q2(y2, x) * (1 - alpha1(x, y1))
    expected = min(1.0, numerator / denominator)
    actual = dr_prob(x, y1, y2, loss(x), loss(y1), loss(y2), np.linalg.inv(C))
    assert_allclose(actual, expected, rtol=1e-9)  # both are closed-form; only rounding of exp/log differs


def test_dr_prob_is_zero_when_reversed_first_try_is_certain():
    """If loss(y1) <= loss(y2), y1 would be accepted from y2 for sure, so the second try is refused."""
    x, y1, y2, loss, C = quadratic_problem(0)
    lower_y1_loss = loss(y2) - 1.0  # y1 is now better than y2
    assert dr_prob(x, y1, y2, loss(x), lower_y1_loss, loss(y2), np.linalg.inv(C)) == 0.0


def test_second_stage_satisfies_detailed_balance_on_a_non_gaussian_target():
    """pi(x) q1(y1|x) (1 - a1(x, y1)) q2(y2|x) a2(x, y1, y2) is symmetric in x <-> y2 (Tierney & Mira 1999).

    This is the property that makes DR leave pi invariant, checked directly on a quartic target
    at random points, so it does not rely on the formula used inside dr_prob.
    """
    rng = np.random.default_rng(0)
    s = 5.0
    C = np.array([[1.0, 0.4], [0.4, 0.5]])
    C_inv = np.linalg.inv(C)

    def loss(a):  # minus log of a non-Gaussian density
        return 0.25 * np.sum(a**4) + 0.3 * a[0] * a[1]

    def flux(a, y1, b):  # density of moving a -> b through a rejected first try y1
        reject_first = 1.0 - metropolis_prob(loss(a), loss(y1))
        return (np.exp(-loss(a)) * multivariate_normal.pdf(y1, mean=a, cov=C) * reject_first
                * multivariate_normal.pdf(b, mean=a, cov=C / s**2)
                * dr_prob(a, y1, b, loss(a), loss(y1), loss(b), C_inv))

    checked = 0
    while checked < 200:
        x = 0.7 * rng.standard_normal(2)
        y1 = x + rng.standard_normal(2)
        y2 = x + 0.3 * rng.standard_normal(2)
        if loss(y1) <= max(loss(x), loss(y2)):  # one of the two paths is impossible; both fluxes are 0
            continue
        assert_allclose(flux(x, y1, y2), flux(y2, y1, x), rtol=1e-10)
        checked += 1


def test_dr_step_draws_the_second_try_with_c_over_scale_squared_and_passes_c_inverse(monkeypatch):
    """With a loss that rejects every move, dr_step always makes a second try:
    y1 - x ~ N(0, C), y2 - x ~ N(0, C / dr_scale^2), and dr_prob receives inv(C)."""
    x = np.zeros(2)
    C = np.array([[2.0, 0.6], [0.6, 1.0]])
    dr_scale = 5.0

    def loss(a):  # 0 at x, huge elsewhere: every try is rejected
        return 0.0 if np.array_equal(a, x) else 1e9

    received = []

    def spy(*args):  # record the C_inv argument, then call the real dr_prob
        received.append(args[-1])
        return dr_prob(*args)

    monkeypatch.setattr(samplers, "dr_prob", spy)
    rng = np.random.default_rng(0)
    steps = [dr_step(x, 0.0, C, dr_scale, loss, rng) for _ in range(20_000)]
    y1 = np.array([step[3] for step in steps])  # (20000, 2)
    y2 = np.array([step[4] for step in steps])
    assert all(step[2] == 0 for step in steps)  # never moved
    assert len(received) == 20_000
    assert_allclose(received[0], np.linalg.inv(C), rtol=1e-12)
    assert_allclose(np.cov(y1.T), C, rtol=0.05)  # sampling error of a covariance from 20 000 draws ~1-2 %
    assert_allclose(np.cov(y2.T), C / dr_scale**2, rtol=0.05)


# --- adaptation --------------------------------------------------------------------------------


def test_update_mean_cov_equals_numpy_mean_and_cov():
    """Welford updates one state at a time reproduce np.mean and np.cov of the whole history."""
    history = np.random.default_rng(0).standard_normal((500, 3))  # x_0 .. x_499
    mean, cov = history[0].copy(), np.zeros((3, 3))
    for count, x in enumerate(history[1:], start=1):
        mean, cov = update_mean_cov(mean, cov, count, x)
    assert_allclose(mean, history.mean(axis=0), rtol=0, atol=1e-12)  # data are O(1): atol is relative enough
    assert_allclose(cov, np.cov(history.T), rtol=0, atol=1e-12)


def test_adapted_cov_is_scaled_cov_plus_regularisation():
    """adapted_cov(cov, eps) = (2.4^2 / d) cov + (2.4^2 / d) eps I."""
    cov = np.array([[2.0, 0.5], [0.5, 1.0]])
    s_d = 2.4**2 / 2
    assert_allclose(adapted_cov(cov, 0.1), s_d * cov + s_d * 0.1 * np.eye(2), rtol=1e-15)


@pytest.mark.parametrize("name", ["am", "dram"])
def test_adaptive_covariance_follows_the_history(loss, name):
    """C_t = C_0 for t <= t0, then C_t = adapted_cov of the history x_0..x_{t-1}; checked at every t."""
    t0 = 1000
    cfg = SamplerConfig(n_iter=1500, t0=t0, cov_every=1, seed=0)  # cov_trace[t] is C_t
    C0 = loss.cov_start()
    out = SAMPLERS[name](loss, loss.x_start(), C0, cfg)
    for t in range(t0 + 1):
        assert_allclose(out["cov_trace"][t], C0, rtol=0, atol=0)
    for t in (t0 + 1, t0 + 2, 1500):  # the first adapted steps and the last one
        expected = adapted_cov(np.cov(out["chain"][:t].T), cfg.eps)  # history x_0 .. x_{t-1}
        # Entries are ~1e-7; Welford vs np.cov differ only by rounding of centred sums (~1e-13 relative).
        assert_allclose(out["cov_trace"][t], expected, rtol=1e-8, atol=1e-8 * np.abs(expected).max())


def test_dr_keeps_covariance_fixed(loss):
    """DR never adapts: every recorded covariance is C_0."""
    C0 = loss.cov_start()
    out = dr(loss, loss.x_start(), C0, SamplerConfig(n_iter=3000, seed=0))
    for C in out["cov_trace"]:
        assert_allclose(C, C0, rtol=0, atol=0)


def test_am_never_has_a_second_try(loss):
    """AM makes one try per step, so second_try is NaN everywhere."""
    out = SAMPLERS["am"](loss, loss.x_start(), loss.cov_start(), SamplerConfig(n_iter=2000, seed=0))
    assert np.isnan(out["second_try"]).all()
