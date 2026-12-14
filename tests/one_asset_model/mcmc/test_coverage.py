"""Tests for the coverage experiment (mcmc/coverage.py): intervals, hits, replicates, and the saved folders.

The pieces are checked on known distributions and made-up numbers; the replicate machinery is checked for
calibration without MCMC (analytic intervals on new noise cover at q); build_coverage runs a tiny experiment.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pytest
from numpy.testing import assert_allclose

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.dataset.storage import load_folder
from one_asset_model.mcmc.coverage import (
    METHODS,
    CoverageConfig,
    analytic_interval,
    binomial_band,
    build_coverage,
    central_interval,
    covers,
    replicate_rows,
)

LEVELS = (0.5, 0.8, 0.9, 0.95)


@pytest.fixture(scope="module")
def dataset():
    """A 50-row linear-Gaussian dataset (NumPy backend, fixed seed): A, x_true, the prior and the noise level."""
    return LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=50, backend="numpy", seed=42))


def test_central_interval_of_standard_normal_draws_is_minus_plus_z():
    """The central q-interval of 10**6 N(0, 1) draws is -+ z_q with z_q = Phi^-1((1 + q) / 2), to 0.01."""
    samples = np.random.default_rng(0).standard_normal((10**6, 1))
    for q in LEVELS:
        z = NormalDist().inv_cdf((1 + q) / 2)
        lower, upper = central_interval(samples, q)
        assert_allclose([lower[0], upper[0]], [-z, z], atol=0.01)


def test_analytic_interval_is_mean_minus_plus_z_sd():
    """At q = 0.95 the interval is mu -+ 1.959964 sqrt(diag(Sigma))."""
    mu = np.array([1.0, -2.0, 0.5])
    Sigma = np.array([[4.0, 1.0, 0.0], [1.0, 9.0, 0.5], [0.0, 0.5, 0.25]])
    lower, upper = analytic_interval(mu, Sigma, 0.95)
    sd = np.array([2.0, 3.0, 0.5])
    assert_allclose(lower, mu - 1.959964 * sd, rtol=1e-6)
    assert_allclose(upper, mu + 1.959964 * sd, rtol=1e-6)


def test_covers_counts_the_end_points_as_inside():
    """lower == x_true and upper == x_true are both hits; just outside is a miss."""
    x_true = np.array([1.0])
    assert covers(np.array([1.0]), np.array([2.0]), x_true)[0]
    assert covers(np.array([0.0]), np.array([1.0]), x_true)[0]
    assert not covers(np.array([1.0 + 1e-9]), np.array([2.0]), x_true)[0]
    assert not covers(np.array([0.0]), np.array([1.0 - 1e-9]), x_true)[0]


def test_binomial_band_is_1_96_sqrt_q_one_minus_q_over_r():
    """binomial_band(0.95, 200) = 1.96 sqrt(0.95 * 0.05 / 200)."""
    assert_allclose(binomial_band(0.95, 200), 1.96 * np.sqrt(0.95 * 0.05 / 200))


def test_replicate_rows_shape_and_seeds(dataset):
    """Shape (n, m); the same seed gives the same rows, a different seed different rows."""
    args = (dataset.A, dataset.x_true, 0.1, 30)
    rows = replicate_rows(*args, seed=1)
    assert rows.shape == (30, 20)
    assert np.array_equal(rows, replicate_rows(*args, seed=1))
    assert not np.array_equal(rows, replicate_rows(*args, seed=2))


def test_replicate_rows_average_to_A_x_true(dataset):
    """The mean of n rows is A x_true up to noise_sd / sqrt(n) per entry (5 sd allowed over 20 entries)."""
    n, noise_sd = 2000, 0.1
    rows = replicate_rows(dataset.A, dataset.x_true, noise_sd, n, seed=3)
    assert_allclose(rows.mean(axis=0), dataset.A @ dataset.x_true, atol=5 * noise_sd / np.sqrt(n))


def test_analytic_intervals_on_new_noise_cover_at_q(dataset):
    """Over 2000 replicates the analytic intervals contain x_true at rate q, within 3 binomial sd, for every q and parameter.

    The prior shifts mu_N by Sigma_N Sigma_0^-1 (mu_0 - x_true), which is far below the binomial sd at N = 50.
    """
    n_rep = 2000
    hits = np.zeros((len(LEVELS), 5))  # (levels, 5)
    for r in range(n_rep):
        y = replicate_rows(dataset.A, dataset.x_true, dataset.config.noise_sd, dataset.n, seed=1000 + r)
        mu_N, Sigma_N = LinearGaussianDataset(
            dataset.config, dataset.A, dataset.mu_0, dataset.Sigma_0, dataset.x_true, y
        ).posterior()
        for i, q in enumerate(LEVELS):
            lower, upper = analytic_interval(mu_N, Sigma_N, q)
            hits[i] += covers(lower, upper, dataset.x_true)
    coverage = hits / n_rep
    for i, q in enumerate(LEVELS):
        sd = np.sqrt(q * (1 - q) / n_rep)
        assert np.all(np.abs(coverage[i] - q) < 3 * sd), (q, coverage[i])


def test_build_coverage_writes_both_sizes(tmp_path):
    """A tiny run (R = 3, 500 iterations, sizes 50 and 100) saves arrays of the documented shapes."""
    data, out = tmp_path / "data", tmp_path / "out"
    LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=100, backend="numpy")).save(data / "n_00100")
    folders = build_coverage(sizes=(50, 100), cfg=CoverageConfig(n_rep=3, n_iter=500), data=data, out=out)
    assert [f.name for f in folders] == ["n_00050", "n_00100"]
    for folder in folders:
        arrays, meta = load_folder(folder)
        assert meta["n"] == int(folder.name[2:])
        assert_allclose(arrays["levels"], LEVELS)
        assert arrays["x_true"].shape == (5,)
        assert arrays["post_mean"].shape == (3, 5)
        for method in METHODS:
            lower, upper = arrays[f"{method}_lower"], arrays[f"{method}_upper"]
            assert lower.shape == upper.shape == (3, 4, 5)
            assert np.all(lower <= upper)
