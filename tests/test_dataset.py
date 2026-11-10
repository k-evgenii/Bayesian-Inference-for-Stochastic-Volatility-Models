"""Tests for methods/dataset.py: shapes, reproducibility, prior restriction."""

import numpy as np
import pytest

from methods.dataset import DatasetConfig, feller_ratio, generate_dataset, load_dataset

# 0.25 years at 1008 steps/year = 252 steps, divisible by 4 steps per observation.
SMALL = dict(n_samples=6, horizon=0.25, chunk_size=3, seed=11)


def test_shapes_ranges_and_metadata(tmp_path):
    cfg = DatasetConfig(**SMALL, min_feller_ratio=0.3)
    summary = generate_dataset(cfg, tmp_path / "d", n_workers=1, verbose=False)
    d = load_dataset(tmp_path / "d")

    n, n_obs = 6, 64
    assert summary["n_obs"] == n_obs
    assert d["parameters"].shape == (n, 5)
    assert d["S_daily"].shape == d["v_daily"].shape == d["valid"].shape == (n, n_obs)
    assert d["surface"].shape == (n, n_obs, 6, 7)
    assert d["time_obs"][0] == 0.0 and np.isclose(d["time_obs"][-1], 0.25)

    assert np.allclose(d["S_daily"][:, 0], 1.0)
    assert np.all(feller_ratio(np.asarray(d["parameters"])) >= 0.3)
    surface = np.asarray(d["surface"])
    assert np.isfinite(surface).all()
    assert surface.min() > -1e-5 and surface.max() < 1.0 + 1e-5
    assert d["valid"][:].mean() > 0.99
    assert d["meta"]["config"]["min_feller_ratio"] == 0.3


def test_workers_do_not_change_results(tmp_path):
    cfg = DatasetConfig(**SMALL)
    generate_dataset(cfg, tmp_path / "a", n_workers=1, verbose=False)
    generate_dataset(cfg, tmp_path / "b", n_workers=2, verbose=False)
    a, b = load_dataset(tmp_path / "a"), load_dataset(tmp_path / "b")
    for key in ("parameters", "S_daily", "v_daily", "surface", "valid"):
        np.testing.assert_array_equal(a[key], b[key])


def test_seed_changes_results(tmp_path):
    generate_dataset(DatasetConfig(**SMALL), tmp_path / "a", verbose=False)
    generate_dataset(DatasetConfig(**{**SMALL, "seed": 12}), tmp_path / "b", verbose=False)
    a, b = load_dataset(tmp_path / "a"), load_dataset(tmp_path / "b")
    assert not np.allclose(a["parameters"], b["parameters"])


def test_misaligned_horizon_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        generate_dataset(DatasetConfig(n_samples=2, horizon=0.2501), tmp_path / "x", verbose=False)


def test_mc_labeller_same_paths_and_agrees_with_fourier(tmp_path):
    cfg_f = DatasetConfig(**SMALL, min_feller_ratio=0.3)
    cfg_m = DatasetConfig(**SMALL, min_feller_ratio=0.3, labeller="mc", mc_paths=2048)
    generate_dataset(cfg_f, tmp_path / "f", verbose=False)
    generate_dataset(cfg_m, tmp_path / "m", verbose=False)
    f, m = load_dataset(tmp_path / "f"), load_dataset(tmp_path / "m")

    # Identical underlying paths: only the labeller differs.
    for key in ("parameters", "S_daily", "v_daily"):
        np.testing.assert_array_equal(f[key], m[key])

    se = np.asarray(m["surface_se"])
    assert np.isfinite(se).all() and m["valid"][:].all()
    gap = np.abs(np.asarray(m["surface"], dtype=float) - np.asarray(f["surface"], dtype=float))
    informative = se > 1e-7
    # Statistical agreement; Euler bias at 252 steps/year makes the bound loose.
    assert np.mean(gap[informative] < 4 * se[informative] + 2e-3) > 0.97


def test_mc_labeller_rejects_worker_pool(tmp_path):
    with pytest.raises(ValueError):
        generate_dataset(DatasetConfig(**SMALL, labeller="mc"), tmp_path / "x", n_workers=2, verbose=False)
