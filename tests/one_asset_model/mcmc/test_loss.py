"""Tests for the MCMC loss (mcmc/loss.py): the two misfit forms, completing the square, start values.

One property per test, on the N = 5000 linear-Gaussian dataset (NumPy backend, fixed seed).
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.mcmc.loss import (
    Loss,
    LossConfig,
    least_squares,
    misfit_all_rows,
    misfit_covariance,
    misfit_sample_mean,
)


@pytest.fixture(scope="module")
def dataset():
    return LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=5000, backend="numpy", seed=42))


@pytest.fixture(scope="module")
def posterior(dataset):
    return dataset.posterior()  # (mu_N, Sigma_N)


@pytest.fixture(scope="module")
def loss(dataset):
    return Loss(dataset)


@pytest.fixture
def points_near_posterior(posterior):
    """Five random points a few posterior standard deviations around mu_N, shape (5, 5)."""
    mu_N, Sigma_N = posterior
    z = np.random.default_rng(0).standard_normal((5, 5))
    return mu_N + 2.0 * z @ np.linalg.cholesky(Sigma_N).T


def test_misfit_forms_differ_by_a_constant(dataset, points_near_posterior):
    """misfit_all_rows(x1) - misfit_all_rows(x2) equals the same difference of misfit_sample_mean."""
    A, y, n, sd = dataset.A, dataset.y, dataset.n, dataset.config.noise_sd
    y_bar = y.mean(axis=0)
    x1, x2 = points_near_posterior[:2]
    all_rows = misfit_all_rows(x1, A, y, sd) - misfit_all_rows(x2, A, y, sd)
    sample_mean = misfit_sample_mean(x1, A, y_bar, n, sd) - misfit_sample_mean(x2, A, y_bar, n, sd)
    # The difference is O(1) while each misfit is ~5e4: rounding of the large values costs ~1e-11 absolute.
    assert_allclose(all_rows, sample_mean, rtol=1e-9)


def test_loss_completes_the_square(loss, posterior, points_near_posterior):
    """loss(x) - loss(mu_N) = 1/2 (x - mu_N)^T Sigma_N^-1 (x - mu_N), so exp(-L) is the analytic posterior."""
    mu_N, Sigma_N = posterior
    precision = np.linalg.inv(Sigma_N)
    for x in points_near_posterior:
        expected = 0.5 * (x - mu_N) @ precision @ (x - mu_N)
        # Both sides are O(1..10); the loss values are O(10), so rounding is ~1e-14 relative.
        assert_allclose(loss(x) - loss(mu_N), expected, rtol=1e-8)


def test_least_squares_has_zero_gradient(dataset):
    """The gradient A^T (A x - y_bar) of the misfit vanishes at the least-squares estimate."""
    y_bar = dataset.y.mean(axis=0)
    x = least_squares(dataset.A, y_bar)
    gradient = dataset.A.T @ (dataset.A @ x - y_bar)
    assert_allclose(gradient, 0.0, atol=1e-12)  # entries of A^T y_bar are O(1): solver rounding only


def test_misfit_covariance_matches_posterior_covariance(loss, dataset, posterior):
    """sigma_n^2 / N (A^T A)^-1 equals Sigma_N up to the (negligible) prior at N = 5000."""
    _, Sigma_N = posterior
    C = misfit_covariance(dataset.A, dataset.n, dataset.config.noise_sd)
    relative_error = np.linalg.norm(C - Sigma_N) / np.linalg.norm(Sigma_N)
    assert relative_error < 1e-4  # prior precision / data precision is ~1e-6 here
    assert_allclose(loss.cov_start(), C)


def test_all_rows_loss_differs_from_default_by_a_constant(dataset, loss, points_near_posterior):
    """Loss(all_rows) and the default loss differ by the same constant at every point."""
    all_rows = Loss(dataset, LossConfig("all_rows"))
    gaps = [all_rows(x) - loss(x) for x in points_near_posterior]
    # Each gap is ~5e4 with rounding ~1e-11 absolute, so rtol 1e-9 is safe.
    assert_allclose(gaps, gaps[0], rtol=1e-9)


def test_unknown_likelihood_raises(dataset):
    """An unknown likelihood name raises ValueError."""
    with pytest.raises(ValueError, match="likelihood"):
        Loss(dataset, LossConfig("median"))

