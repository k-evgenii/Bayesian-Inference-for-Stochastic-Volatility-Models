"""Tests for the training pairs (flow_matching/pairs.py): split, proposals, simulator, box, build_pairs."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import truncnorm

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.flow_matching.pairs import (
    PairsConfig,
    build_pairs,
    proposal_box,
    sample_prior,
    sample_truncated_prior,
    simulate_summary,
    split_indices,
)
from one_asset_model.mcmc.loss import least_squares, misfit_covariance


@pytest.fixture(scope="module")
def dataset():
    """A 100-row linear-Gaussian dataset (NumPy backend, fixed seed): A, x_true, the prior and the noise level."""
    return LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=100, backend="numpy", seed=42))


def test_split_indices_are_disjoint_cover_everything_and_have_the_stated_sizes():
    """test, val, fit are disjoint, together are 0..n-1, with sizes round(0.2 n) and round(0.1 (n - n_test))."""
    n = 1003
    split = split_indices(n, 0.2, 0.1, seed=0)
    everything = np.concatenate([split["test"], split["val"], split["fit"]])
    assert np.array_equal(np.sort(everything), np.arange(n))  # a partition: no repeats, no gaps
    n_test = round(0.2 * n)
    assert len(split["test"]) == n_test
    assert len(split["val"]) == round(0.1 * (n - n_test))
    assert len(split["fit"]) == n - n_test - len(split["val"])


def test_split_indices_same_seed_same_split_different_seed_different_split():
    """The split is a function of the seed."""
    a, b, c = (split_indices(500, 0.2, 0.1, seed=s) for s in (1, 1, 2))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["test"], c["test"])


def test_sample_truncated_prior_stays_in_the_box_and_has_the_truncnorm_moments(dataset):
    """20000 draws lie in [lower, upper]; column means and variances match scipy's truncnorm mean and var."""
    mu_0, sd = dataset.mu_0, np.sqrt(np.diag(dataset.Sigma_0))
    lower, upper = mu_0 - 0.5 * sd, mu_0 + 1.5 * sd  # an off-centre box, so the truncation matters
    theta = sample_truncated_prior(mu_0, dataset.Sigma_0, lower, upper, 20000, np.random.default_rng(0))
    assert theta.shape == (20000, 5)
    assert np.all(theta >= lower) and np.all(theta <= upper)
    a, b = (lower - mu_0) / sd, (upper - mu_0) / sd
    assert np.all(np.abs(theta.mean(axis=0) - truncnorm.mean(a, b, loc=mu_0, scale=sd)) < 0.03 * sd)
    assert_allclose(theta.var(axis=0), truncnorm.var(a, b, loc=mu_0, scale=sd), rtol=0.05)


def test_sample_prior_has_the_prior_mean_and_sd(dataset):
    """20000 draws have mean mu_0 and sd sqrt(diag(Sigma_0))."""
    theta = sample_prior(dataset.mu_0, dataset.Sigma_0, 20000, np.random.default_rng(0))
    sd = np.sqrt(np.diag(dataset.Sigma_0))
    assert theta.shape == (20000, 5)
    assert np.all(np.abs(theta.mean(axis=0) - dataset.mu_0) < 0.03 * sd)
    assert_allclose(theta.std(axis=0), sd, rtol=0.03)


def test_simulate_summary_noise_has_sd_noise_sd_over_root_n(dataset):
    """s - theta A^T has mean 0 and sd noise_sd / sqrt(n) for every entry."""
    theta = np.random.default_rng(0).standard_normal((20000, 5))
    n, noise_sd = 25, 0.1
    s = simulate_summary(dataset.A, theta, noise_sd, n, np.random.default_rng(1))
    residual = s - theta @ dataset.A.T
    assert s.shape == (20000, 20)
    assert_allclose(residual.mean(axis=0), 0.0, atol=5 * noise_sd / np.sqrt(n) / np.sqrt(20000))
    assert_allclose(residual.std(axis=0), noise_sd / np.sqrt(n), rtol=0.03)


def test_proposal_box_is_least_squares_plus_minus_box_sd_misfit_sd(dataset):
    """The box is centred on least_squares with half-width box_sd * sqrt(diag(misfit_covariance))."""
    y_bar = dataset.y.mean(axis=0)
    lower, upper = proposal_box(dataset.A, y_bar, dataset.n, 0.1, box_sd=20.0)
    centre = least_squares(dataset.A, y_bar)
    half = 20.0 * np.sqrt(np.diag(misfit_covariance(dataset.A, dataset.n, 0.1)))
    assert_allclose((lower + upper) / 2, centre)
    assert_allclose((upper - lower) / 2, half)


def test_build_pairs_shapes_and_meta(dataset):
    """Arrays have shapes (J, 5), (J, 20), (20,), (5,); the three index sets match meta['sizes']."""
    arrays, meta = build_pairs(dataset, PairsConfig(n_pairs=500))
    assert arrays["theta"].shape == (500, 5) and arrays["s"].shape == (500, 20)
    assert arrays["s_obs"].shape == (20,)
    assert arrays["box_lower"].shape == arrays["box_upper"].shape == (5,)
    sizes = {"fit": len(arrays["fit_idx"]), "val": len(arrays["val_idx"]), "test": len(arrays["test_idx"])}
    assert sizes == meta["sizes"] and sum(sizes.values()) == 500
    assert meta["n"] == 100


def test_build_pairs_truncated_theta_lie_in_the_box(dataset):
    """With proposal='truncated' every theta is inside [box_lower, box_upper]."""
    arrays, _ = build_pairs(dataset, PairsConfig(n_pairs=500, proposal="truncated"))
    assert np.all(arrays["theta"] >= arrays["box_lower"]) and np.all(arrays["theta"] <= arrays["box_upper"])


def test_build_pairs_prior_proposal_works(dataset):
    """With proposal='prior' the draws are N(mu_0, Sigma_0): the mean over 20000 pairs is near mu_0."""
    arrays, _ = build_pairs(dataset, PairsConfig(n_pairs=20000, proposal="prior"))
    sd = np.sqrt(np.diag(dataset.Sigma_0))
    assert np.all(np.abs(arrays["theta"].mean(axis=0) - dataset.mu_0) < 0.05 * sd)


def test_build_pairs_rejects_an_unknown_proposal(dataset):
    """An unknown proposal name raises ValueError."""
    with pytest.raises(ValueError):
        build_pairs(dataset, PairsConfig(proposal="gaussian"))
