"""Tests for training (flow_matching/train.py): the learning-rate schedule, a tiny build, reload and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.dataset.storage import load_folder
from one_asset_model.flow_matching.flows import FlowConfig
from one_asset_model.flow_matching.pairs import PairsConfig, build_pairs
from one_asset_model.flow_matching.train import (
    FlowPosterior,
    TrainConfig,
    build,
    lr_scale,
    train,
)

TINY_TRAIN = TrainConfig(epochs=2, n_samples=200, n_test=10, n_test_samples=50, n_steps=5)
TINY_FLOW = FlowConfig(hidden=32, layers=2)


@pytest.fixture(scope="module")
def dataset():
    """A 100-row linear-Gaussian dataset (NumPy backend, fixed seed)."""
    return LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=100, backend="numpy", seed=42))


@pytest.fixture(scope="module")
def built(dataset, tmp_path_factory):
    """The folders written by a tiny build: one size (100), both methods, 400 pairs, 2 epochs."""
    root = tmp_path_factory.mktemp("fm_train")
    dataset.save(root / "data" / "n_00100")
    build(methods=("clfm", "otfm"), sizes=(100,), pairs_cfg=PairsConfig(n_pairs=400), flow_cfg=TINY_FLOW,
          cfg=TINY_TRAIN, data=root / "data", out=root / "out")
    return root / "out" / "truncated"


def test_lr_scale_warm_up_is_linear():
    """For step < warmup the multiplier is (step + 1) / warmup, reaching 1 at the end of warm-up."""
    assert [lr_scale(k, 4, 100) for k in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert lr_scale(4, 4, 100) == pytest.approx(1.0)  # cosine decay starts from 1


def test_lr_scale_decays_to_five_percent_at_the_last_step():
    """The last step of the cosine decay has multiplier 0.05 (to 1e-3), and the decay never goes below that."""
    total = 1200
    assert lr_scale(total - 1, 200, total) == pytest.approx(0.05, abs=1e-3)
    assert min(lr_scale(k, 200, total) for k in range(200, total)) >= 0.05


def test_build_writes_every_documented_file(built):
    """Each method folder has the nine documented files with the right shapes; the pairs folder exists."""
    assert (built / "pairs" / "n_00100" / "theta.npy").exists()
    for method in ("clfm", "otfm"):
        folder = built / method / "n_00100"
        assert (folder / "model.pt").exists()
        arrays, meta = load_folder(folder)
        assert sorted(arrays) == ["levels", "samples", "test_lower", "test_theta", "test_upper", "train_loss", "val_loss"]
        assert arrays["train_loss"].shape == arrays["val_loss"].shape == (2,)
        assert arrays["samples"].shape == (200, 5)
        assert arrays["test_theta"].shape == (10, 5)
        assert arrays["test_lower"].shape == arrays["test_upper"].shape == (10, 4, 5)
        assert_allclose(arrays["levels"], [0.5, 0.8, 0.9, 0.95])
        assert np.all(arrays["test_lower"] <= arrays["test_upper"])
        assert meta["method"] == method and meta["n"] == 100 and meta["best_epoch"] in (1, 2)


def test_reloaded_model_samples_reproducibly(built, dataset):
    """Loading model.pt twice and sampling with the same seed gives identical draws, shape (1, 30, 5)."""
    s = dataset.y.mean(axis=0)
    a = FlowPosterior.load(built / "clfm" / "n_00100" / "model.pt").sample(s, 30, 5, seed=3)
    b = FlowPosterior.load(built / "clfm" / "n_00100" / "model.pt").sample(s, 30, 5, seed=3)
    assert a.shape == (1, 30, 5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, FlowPosterior.load(built / "clfm" / "n_00100" / "model.pt").sample(s, 30, 5, seed=4))


@pytest.mark.parametrize("method", ["clfm", "otfm"])
def test_training_twice_with_the_same_seed_gives_the_same_losses(dataset, method):
    """Two runs of train() with the same seed have identical train and validation loss histories."""
    pairs, _ = build_pairs(dataset, PairsConfig(n_pairs=400))
    _, first = train(method, pairs, TINY_FLOW, TINY_TRAIN)
    _, second = train(method, pairs, TINY_FLOW, TINY_TRAIN)
    assert first["val_loss"] == second["val_loss"]
    assert first["train_loss"] == second["train_loss"]
