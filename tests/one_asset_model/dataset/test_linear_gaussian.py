"""Tests for the linear-Gaussian debug dataset (dataset v2, phase A).

One property per test: prior, pure functions, generation, exact posterior, storage,
build and CuPy. NumPy backend and fixed seeds unless a test says otherwise.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import chi2

from one_asset_model.dataset.backend import array_module, to_numpy
from one_asset_model.dataset.build import build_linear
from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
    draw_design_matrix,
    draw_observations,
    gaussian_posterior,
    gaussian_prior,
)
from one_asset_model.dataset.prior import (
    corners,
    from_phi,
    prior_moments,
    to_phi,
)

ARRAY_FILES = {"A.npy", "mu_0.npy", "Sigma_0.npy", "x_true.npy", "y.npy", "post_mean.npy", "post_cov.npy"}
SUMMARY_KEYS = {"n", "config", "x_true_phi", "x_true_physical", "posterior_mean_phi",
                "posterior_mean_physical", "posterior_sd_phi", "prior_mean_phi", "prior_sd_phi"}

SMALL = LinearGaussianConfig(n_samples=2000, backend="numpy")


@pytest.fixture(scope="module")
def ds() -> LinearGaussianDataset:
    """A small numpy dataset, generated once and treated as read-only."""
    return LinearGaussianDataset.generate(SMALL)


@pytest.fixture(scope="module")
def big() -> LinearGaussianDataset:
    """The 40000-row numpy dataset used for noise statistics, generated once."""
    return LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=40000, backend="numpy"))


@pytest.fixture(scope="module")
def cupy():
    """The cupy module, or a skip when CuPy or a CUDA device is missing."""
    cp = pytest.importorskip("cupy")
    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:  # no driver or runtime
        n_devices = 0
    if n_devices == 0:
        pytest.skip("no CUDA device available")
    return cp


def _rel(a, b) -> float:
    """Relative Frobenius-norm difference of a from b."""
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def _is_psd(M) -> bool:
    """True if the smallest eigenvalue of symmetric M is >= -1e-14 * the largest."""
    w = np.linalg.eigvalsh((M + M.T) / 2)
    return bool(w.min() >= -1e-14 * w.max())


def _sigma_N(ds, N: int):
    """Posterior covariance after N observations (it does not depend on y_bar)."""
    return gaussian_posterior(ds.A, ds.mu_0, ds.Sigma_0, ds.config.noise_sd, ds.y.mean(0), N)[1]


def _residuals(ds):
    """Noise matrix r = y - A x_true, shape (n, m)."""
    return ds.y - ds.x_true @ ds.A.T


# --------------------------------------------------------------------------- prior


def test_prior_corners():
    """The 32 corners are unique and sit at mu_0 +- 0.75 sigma in phi-space."""
    c = corners()
    mu_0, sigma = prior_moments()
    assert c.shape == (32, 5)
    assert len(np.unique(c, axis=0)) == 32
    assert_allclose(np.abs(to_phi(c) - mu_0), 0.75 * sigma * np.ones((32, 1)), rtol=1e-12, atol=0)


def test_corner_order():
    """Rows follow itertools.product order (last parameter flips fastest); pin rows 0, 1, 14, 16."""
    c = corners()
    assert_allclose(c[14], [0.0667, 2.812, 0.3066, 0.9805, -0.8188], rtol=1e-3)
    assert_allclose(c[1], [0.0667, 0.0889, 0.0163, 0.0765, -0.03125], rtol=1e-3)
    assert np.array_equal(c[1][:4], c[0][:4]) and c[1, 4] > c[0, 4]  # only rho differs
    assert np.array_equal(c[16][1:], c[0][1:]) and c[16, 0] > c[0, 0]  # only v_0 differs


def test_phi_round_trip():
    """from_phi inverts to_phi, and to_phi is exactly log on the first four columns."""
    c = corners()
    phi = to_phi(c)
    assert np.array_equal(phi[:, :4], np.log(c[:, :4]))
    assert np.array_equal(phi[:, 4], c[:, 4])
    assert_allclose(from_phi(phi), c, rtol=1e-14, atol=0)


def test_matches_dataset_v0():
    """Temporary migration check: prior moments and corners equal the stage-1 dataset_v0 ones."""
    from one_asset_model.dataset.dataset_v0.config import SimulationConfig
    from one_asset_model.dataset.dataset_v0.ground_truth import corner_parameters
    from one_asset_model.dataset.dataset_v0.prior import prior_moments as v0_moments

    cfg = SimulationConfig()
    for new, old in zip(prior_moments(), v0_moments(cfg.prior)):
        assert_allclose(new, np.asarray(old), rtol=1e-12, atol=0)
    assert_allclose(corners(), corner_parameters(cfg), rtol=1e-12, atol=0)


def test_array_module_rejects_unknown_backend():
    """An unknown backend name raises ValueError."""
    with pytest.raises(ValueError):
        array_module("torch")


def test_to_numpy_returns_numpy_array_unchanged():
    """to_numpy gives back the very same NumPy array object."""
    a = np.arange(3.0)
    assert to_numpy(a) is a


def test_to_numpy_converts_cupy_array(cupy):
    """to_numpy copies a CuPy array off the GPU into an equal NumPy array."""
    out = to_numpy(cupy.arange(3.0))
    assert type(out) is np.ndarray
    assert np.array_equal(out, np.arange(3.0))


# --------------------------------------------------------------------- pure functions


def test_gaussian_prior_matches_prior_moments():
    """gaussian_prior is (centre, diag(half-width^2)) of the prior box."""
    mu_0, Sigma_0 = gaussian_prior()
    centre, sigma = prior_moments()
    assert np.array_equal(mu_0, centre)
    assert np.array_equal(Sigma_0, np.diag(sigma**2))


def test_draw_design_matrix_is_scaled_standard_normal():
    """draw_design_matrix(rng, 20) is (20, 5) standard normals divided by sqrt(5)."""
    A = draw_design_matrix(np.random.default_rng(0), 20)
    assert A.shape == (20, 5)
    assert np.array_equal(A, np.random.default_rng(0).standard_normal((20, 5)) / np.sqrt(5))


def test_draw_observations_is_mean_plus_scaled_noise():
    """draw_observations(rng, A, x, sd, n) equals x @ A.T + sd * normals, shape (n, m)."""
    A = np.arange(6.0).reshape(3, 2)
    x, sd, n = np.array([1.0, -2.0]), 0.5, 4
    y = draw_observations(np.random.default_rng(7), A, x, sd, n)
    assert y.shape == (n, 3)
    assert np.array_equal(y, x @ A.T + sd * np.random.default_rng(7).standard_normal((n, 3)))


# ----------------------------------------------------------------------- generation


def test_generate_shapes(ds):
    """Shapes, rank, x_true, Sigma_0, finiteness and float64 NumPy types."""
    m = SMALL.obs_dim
    _, sigma = prior_moments()
    assert ds.A.shape == (m, 5)
    assert np.linalg.matrix_rank(ds.A) == 5
    assert ds.y.shape == (SMALL.n_samples, m)
    assert ds.n == SMALL.n_samples
    assert_allclose(ds.x_true, to_phi(corners()[SMALL.corner_id]), rtol=1e-14, atol=0)
    assert np.array_equal(ds.Sigma_0, np.diag(sigma**2))
    for name in ("A", "mu_0", "Sigma_0", "x_true", "y"):
        arr = getattr(ds, name)
        assert type(arr) is np.ndarray, name
        assert arr.dtype == np.float64, name
        assert np.isfinite(arr).all(), name


def test_generate_matches_independent_reference(ds):
    """A is drawn first with variance 1/5, then the noise block, from one seeded RNG."""
    m, n, sd = ds.A.shape[0], ds.n, ds.config.noise_sd
    rng = np.random.default_rng(ds.config.seed)
    A = rng.standard_normal((m, 5)) / np.sqrt(5)
    y = ds.x_true @ A.T + sd * rng.standard_normal((n, m))
    assert np.array_equal(ds.A, A)
    assert np.array_equal(ds.y, y)


def test_seeds_and_corner_id(ds):
    """Same config reproduces A and y, another seed changes y, corner 32 raises."""
    again = LinearGaussianDataset.generate(SMALL)
    assert np.array_equal(again.A, ds.A)
    assert np.array_equal(again.y, ds.y)
    other = LinearGaussianDataset.generate(dataclasses.replace(SMALL, seed=43))
    assert not np.array_equal(other.y, ds.y)
    with pytest.raises(ValueError):
        LinearGaussianDataset.generate(dataclasses.replace(SMALL, corner_id=32))


def test_residual_noise(big):
    """With 40000 samples the residual sd is within 2% of noise_sd, mean within 4 SE."""
    r = _residuals(big)
    sd = big.config.noise_sd
    assert abs(r.std() / sd - 1) < 0.02
    assert abs(r.mean()) < 4 * sd / np.sqrt(r.size)


# ------------------------------------------------------------------ exact posterior


def test_posterior_matches_woodbury_and_joseph(ds):
    """Precision-form posterior equals the Woodbury mean and the Joseph-form covariance."""
    A, mu_0, Sigma_0, sd, N = ds.A, ds.mu_0, ds.Sigma_0, ds.config.noise_sd, ds.n
    y_bar = ds.y.mean(0)
    mu_N, Sigma_N = gaussian_posterior(A, mu_0, Sigma_0, sd, y_bar, N)

    S = A @ Sigma_0 @ A.T + sd**2 / N * np.eye(A.shape[0])  # (m, m) data covariance
    K = np.linalg.solve(S, A @ Sigma_0).T  # (5, m) gain Sigma_0 A^T S^-1
    mu_woodbury = mu_0 + K @ (y_bar - A @ mu_0)
    I_KA = np.eye(5) - K @ A
    Sigma_joseph = I_KA @ Sigma_0 @ I_KA.T + sd**2 / N * K @ K.T

    assert _rel(mu_N, mu_woodbury) < 1e-8
    assert _rel(Sigma_N, Sigma_joseph) < 1e-10


def test_posterior_matches_brute_force(ds):
    """Precision-form posterior equals a direct solve with A stacked N = 30 times."""
    N, sd = 30, ds.config.noise_sd
    A_stack = np.tile(ds.A, (N, 1))  # (N * m, 5)
    y_stack = ds.y[:N].reshape(-1)  # (N * m,)
    Sigma_0_inv = np.linalg.inv(ds.Sigma_0)
    precision = Sigma_0_inv + A_stack.T @ A_stack / sd**2
    rhs = Sigma_0_inv @ ds.mu_0 + A_stack.T @ y_stack / sd**2

    mu_N, Sigma_N = gaussian_posterior(ds.A, ds.mu_0, ds.Sigma_0, sd, ds.y[:N].mean(0), N)
    assert _rel(mu_N, np.linalg.solve(precision, rhs)) < 1e-10
    assert _rel(Sigma_N, np.linalg.inv(precision)) < 1e-10


def test_posterior_with_no_data_is_prior(ds):
    """N = 0 returns exactly (mu_0, Sigma_0); a NaN y_bar proves the data are not touched."""
    y_bar = np.full(ds.A.shape[0], np.nan)
    mu_N, Sigma_N = gaussian_posterior(ds.A, ds.mu_0, ds.Sigma_0, ds.config.noise_sd, y_bar, 0)
    assert np.array_equal(mu_N, ds.mu_0)
    assert np.array_equal(Sigma_N, ds.Sigma_0)


def test_posterior_covariance_ordering(ds):
    """Sigma_N shrinks as N grows, and Sigma_0 - Sigma_100 is positive semi-definite."""
    covs = [_sigma_N(ds, N) for N in (100, 1000, 10000)]
    for prev, nxt in itertools.pairwise(covs):
        assert _is_psd(prev - nxt)
    assert _is_psd(ds.Sigma_0 - covs[0])


def test_posterior_calibration(ds):
    """Replicate posterior means fall in the 50/90/95% chi-square ellipsoids at the nominal rate."""
    N, sd, m, reps = 5000, ds.config.noise_sd, ds.A.shape[0], 2000
    rng = np.random.default_rng(0)
    y_bars = ds.A @ ds.x_true + sd / np.sqrt(N) * rng.standard_normal((reps, m))  # (reps, m)
    Sigma_N = _sigma_N(ds, N)
    means = np.array([gaussian_posterior(ds.A, ds.mu_0, ds.Sigma_0, sd, y_bar, N)[0] for y_bar in y_bars])
    err = means - ds.x_true  # (reps, 5)
    d2 = np.einsum("ri,ij,rj->r", err, np.linalg.inv(Sigma_N), err)  # (reps,)
    for q in (0.5, 0.9, 0.95):
        coverage = np.mean(d2 <= chi2(5).ppf(q))
        assert abs(coverage - q) < 3 * np.sqrt(q * (1 - q) / reps), q


# ------------------------------------------------------------ dataset class, storage


def test_subset(ds):
    """subset(500) keeps the first rows and the config, and regenerates identically."""
    sub = ds.subset(500)
    assert sub.n == 500
    assert np.array_equal(sub.y, ds.y[:500])
    assert sub.config == ds.config
    assert np.array_equal(sub.A, ds.A)
    regen = LinearGaussianDataset.generate(ds.config).subset(500)
    assert np.array_equal(regen.y, sub.y)
    assert np.array_equal(regen.A, sub.A)


@pytest.mark.parametrize("bad", ["above", "negative"])
def test_subset_rejects_out_of_range(ds, bad):
    """subset(n) raises ValueError for n above the stored rows or below zero."""
    with pytest.raises(ValueError):
        ds.subset(ds.n + 1 if bad == "above" else -1)


def test_save_writes_one_npy_per_array_and_meta(ds, tmp_path):
    """The folder holds exactly the 7 .npy files and meta.json."""
    folder = ds.save(tmp_path / "folder")
    assert {p.name for p in folder.iterdir()} == ARRAY_FILES | {"meta.json"}


def test_saved_npy_is_plain_numpy(ds, tmp_path):
    """np.load of y.npy gives ds.y; the posterior files hold posterior()."""
    folder = ds.save(tmp_path / "folder")
    post_mean, post_cov = ds.posterior()
    assert np.array_equal(np.load(folder / "y.npy"), ds.y)
    assert np.array_equal(np.load(folder / "post_mean.npy"), post_mean)
    assert np.array_equal(np.load(folder / "post_cov.npy"), post_cov)


def test_save_load_round_trip(ds, tmp_path):
    """Saved folders reload to identical arrays and config."""
    back = LinearGaussianDataset.load(ds.save(tmp_path / "folder"))
    for name in ("A", "mu_0", "Sigma_0", "x_true", "y"):
        assert np.array_equal(getattr(back, name), getattr(ds, name)), name
    assert back.config == ds.config


def test_load_leaves_no_file_open(ds, tmp_path):
    """After load the .npy file can be deleted (Windows fails if a handle is left open)."""
    folder = ds.save(tmp_path / "folder")
    LinearGaussianDataset.load(folder)
    os.remove(folder / "y.npy")


def test_meta_keys_equal_summary_keys(ds, tmp_path):
    """meta.json has exactly the summary() keys and equals the summary."""
    folder = ds.save(tmp_path / "folder")
    meta = json.loads((folder / "meta.json").read_text())
    assert set(meta) == set(ds.summary()) == SUMMARY_KEYS
    assert meta == ds.summary()


def test_meta_values(ds, tmp_path):
    """meta.json holds n, the kappa of corner 14 and plain-float parameter values."""
    meta = json.loads((ds.save(tmp_path / "folder") / "meta.json").read_text())
    assert meta["n"] == ds.n
    assert meta["x_true_physical"]["kappa"] == pytest.approx(2.812, abs=1e-3)
    for key in SUMMARY_KEYS - {"n", "config"}:
        assert all(type(v) is float for v in meta[key].values()), key


def test_repr_summary(ds):
    """repr shows n and the true parameters by name."""
    text = repr(ds)
    assert "n=" in text and "kappa=" in text


# ----------------------------------------------------------------------------- build


def test_build_linear(tmp_path):
    """build_linear writes n_00500 and n_01000 folders sharing A and x_true, nested in y."""
    datasets = build_linear(sizes=(500, 1000), seed=1, backend="numpy", out=tmp_path)
    folders = [tmp_path / "linear_gaussian" / f"n_{n:05d}" for n in (500, 1000)]
    assert [d.n for d in datasets] == [500, 1000]
    for folder in folders:
        assert {p.name for p in folder.iterdir()} == ARRAY_FILES | {"meta.json"}

    small, large = (LinearGaussianDataset.load(f) for f in folders)
    assert (small.n, large.n) == (500, 1000)
    assert np.array_equal(small.A, large.A)
    assert np.array_equal(small.x_true, large.x_true)
    assert np.array_equal(small.y, large.y[:500])


# ------------------------------------------------------------------------------ GPU


def test_cupy_backend(cupy):
    """The CuPy backend returns NumPy float64 arrays whose residual sd matches noise_sd."""
    cfg = LinearGaussianConfig(n_samples=20000, backend="cupy")
    gpu = LinearGaussianDataset.generate(cfg)
    assert type(gpu.A) is np.ndarray and type(gpu.y) is np.ndarray
    assert gpu.A.dtype == np.float64 and gpu.y.dtype == np.float64
    assert abs(_residuals(gpu).std() / cfg.noise_sd - 1) < 0.02
