"""Tests for the flow-matching coverage experiment (flow_matching/coverage.py): a tiny build_coverage run."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.dataset.storage import load_folder
from one_asset_model.flow_matching.coverage import FMCoverageConfig, build_coverage
from one_asset_model.flow_matching.flows import FlowConfig
from one_asset_model.flow_matching.pairs import PairsConfig
from one_asset_model.flow_matching.train import LEVELS, TrainConfig, build


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """The coverage folders of a tiny experiment: sizes 50 and 100, both flows trained for 2 epochs, R = 3."""
    root = tmp_path_factory.mktemp("fm_coverage")
    data, out = root / "data", root / "out"
    base = LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=100, backend="numpy"))
    base.save(data / "n_00100")
    base.subset(50).save(data / "n_00050")
    build(sizes=(50, 100), pairs_cfg=PairsConfig(n_pairs=400), flow_cfg=FlowConfig(hidden=32, layers=2),
          cfg=TrainConfig(epochs=2, n_samples=50, n_test=5, n_test_samples=20, n_steps=5), data=data, out=out)
    return build_coverage("truncated", (50, 100), FMCoverageConfig(n_rep=3, n_samples=50, n_steps=5), data, out)


def test_build_coverage_writes_both_sizes(folders):
    """One folder per size, in order, each recording its own n."""
    assert [f.name for f in folders] == ["n_00050", "n_00100"]
    for folder in folders:
        assert load_folder(folder)[1]["n"] == int(folder.name[2:])


def test_coverage_arrays_have_the_documented_shapes_and_ordered_ends(folders):
    """analytic, clfm and otfm lower/upper are (3, 4, 5) with lower <= upper; x_true is (5,), post_mean (3, 5)."""
    for folder in folders:
        arrays, _ = load_folder(folder)
        assert_allclose(arrays["levels"], LEVELS)
        assert arrays["x_true"].shape == (5,)
        assert arrays["post_mean"].shape == (3, 5)
        for method in ("analytic", "clfm", "otfm"):
            lower, upper = arrays[f"{method}_lower"], arrays[f"{method}_upper"]
            assert lower.shape == upper.shape == (3, 4, 5)
            assert np.all(lower <= upper)
