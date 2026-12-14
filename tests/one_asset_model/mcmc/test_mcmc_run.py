"""Tests for the chain diagnostics (mcmc/diagnostics.py) and the chain runner (mcmc/run.py).

Diagnostics are checked on known processes and tiny hand-made arrays; the runner on a 500-row dataset.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import lfilter

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)
from one_asset_model.dataset.storage import load_folder
from one_asset_model.mcmc.diagnostics import (
    acceptance_rate,
    discard_first_half,
    effective_sample_size,
    loss_evaluations,
    mcse,
)
from one_asset_model.mcmc.run import build, run_chain
from one_asset_model.mcmc.samplers import SamplerConfig

NAMES = ("am", "dr", "dram")
CFG = SamplerConfig(n_iter=300, cov_every=100)
ARRAYS = {"chain", "loss", "stage", "first_try", "second_try", "cov_trace"}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """A data folder holding one 500-row dataset, n_00500."""
    data = tmp_path_factory.mktemp("data")
    LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=500, backend="numpy")).save(data / "n_00500")
    return data


@pytest.fixture(scope="module")
def built(data_dir, tmp_path_factory):
    """build() on the three samplers; returns {sampler name: output folder}."""
    out = tmp_path_factory.mktemp("out")
    folders = build(samplers=NAMES, sizes=(500,), sampler_cfg=CFG, data=data_dir, out=out)
    return dict(zip(NAMES, folders))


# --- diagnostics -------------------------------------------------------------------------------


def test_ess_of_iid_samples_is_about_n():
    """For iid N(0, 1) samples the ESS is ~n; batch means is noisy (~10% with 200 batches), so allow 0.6..1.4."""
    n = 40_000
    ess = effective_sample_size(np.random.default_rng(0).standard_normal((n, 3)))
    assert ess.shape == (3,)
    assert np.all((ess / n > 0.6) & (ess / n < 1.4))


def test_ess_of_ar1_chain_matches_theory():
    """For AR(1) with rho = 0.9 the ESS is n (1 - rho) / (1 + rho); batch means is within 25% at n = 200000."""
    n, rho = 200_000, 0.9
    e = np.random.default_rng(0).standard_normal(n)
    x = lfilter([np.sqrt(1 - rho**2)], [1.0, -rho], e)[:, None]  # x_t = rho x_{t-1} + sqrt(1 - rho^2) e_t
    expected = n * (1 - rho) / (1 + rho)
    assert_allclose(effective_sample_size(x)[0], expected, rtol=0.25)


def test_mcse_is_sd_over_sqrt_ess():
    """mcse(x) = sd(x) / sqrt(ESS(x)) per coordinate."""
    x = np.random.default_rng(1).standard_normal((5000, 2))
    assert_allclose(mcse(x), x.std(axis=0, ddof=1) / np.sqrt(effective_sample_size(x)), rtol=1e-12)


def test_discard_first_half_keeps_the_last_six_of_eleven():
    """discard_first_half of 11 rows keeps rows 5..10."""
    x = np.arange(11.0)[:, None]
    assert np.array_equal(discard_first_half(x), x[5:])
    assert len(discard_first_half(x)) == 6


def test_acceptance_rate_counts_moves():
    """acceptance_rate([0, 1, 2, 0]) == 0.5: stages 1 and 2 are moves."""
    assert acceptance_rate(np.array([0, 1, 2, 0])) == 0.5


def test_loss_evaluations_counts_x0_first_tries_and_second_tries():
    """loss_evaluations = 1 + n + the number of non-NaN second tries."""
    second_try = np.array([[np.nan, np.nan], [0.1, 0.2], [np.nan, np.nan], [0.3, 0.4]])
    assert loss_evaluations(second_try) == 1 + 4 + 2


# --- run ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_build_writes_the_expected_files(built, name):
    """Each sampler folder holds exactly the six array files and meta.json."""
    files = {p.name for p in built[name].iterdir()}
    assert files == {f"{a}.npy" for a in ARRAYS} | {"meta.json"}


@pytest.mark.parametrize("name", NAMES)
def test_saved_arrays_equal_a_direct_run(built, data_dir, name):
    """The saved arrays are identical to run_chain with the same configs."""
    arrays, _ = load_folder(built[name])
    direct, _ = run_chain(name, data_dir / "n_00500", CFG)
    assert set(arrays) == ARRAYS
    for key in ARRAYS:
        assert np.array_equal(arrays[key], direct[key], equal_nan=True), key


@pytest.mark.parametrize("name", NAMES)
def test_saved_meta_equals_a_direct_run_except_timing(built, data_dir, name):
    """meta.json holds the keys run_chain writes, with equal values apart from the wall-clock seconds."""
    _, meta = load_folder(built[name])
    _, direct = run_chain(name, data_dir / "n_00500", CFG)
    assert set(meta) == set(direct)
    for key in direct.keys() - {"seconds"}:
        assert meta[key] == direct[key], key


def test_chain_has_n_iter_plus_one_rows(built):
    """The saved chain has shape (301, 5)."""
    arrays, _ = load_folder(built["am"])
    assert arrays["chain"].shape == (301, 5)


def test_chain_file_can_be_removed_after_loading(built, tmp_path):
    """No file handle stays open after load_folder, so os.remove works (matters on Windows)."""
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in built["am"].iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    load_folder(copy)
    os.remove(copy / "chain.npy")
    assert not (copy / "chain.npy").exists()
