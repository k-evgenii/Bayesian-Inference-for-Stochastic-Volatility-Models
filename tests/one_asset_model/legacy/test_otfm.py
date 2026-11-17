"""Tests for one_asset_model/legacy/otfm_core.py and one_asset_model/legacy/otfm_train.py.

The key test is the toy problem with a known posterior: it checks the flow
matching algorithm itself, independent of anything Heston.
"""

import numpy as np
import pytest
import torch

from one_asset_model.legacy.dataset import DatasetConfig, generate_dataset
from one_asset_model.legacy.otfm_core import (
    DEFAULT_LOWER_BOUNDS,
    DEFAULT_UPPER_BOUNDS,
    PARAMETER_NAMES,
    BoundedParameterTransform,
    ConditionalVectorField,
    ObservationNoise,
    add_observation_noise,
    build_condition_tensor,
    fit_observation_statistics,
    otfm_loss,
    sample_posterior,
    sample_posterior_many,
)
from one_asset_model.legacy.data_generation_underlying import PARAM_NAMES, PARAM_RANGES
from one_asset_model.legacy.otfm_train import (
    TrainConfig,
    evaluate_checkpoint,
    fit,
    format_evaluation,
    load_checkpoint,
    make_splits,
)


def synthetic_observations(n=40, T=24, M=6, K=7, seed=0):
    """Random stand-in for dataset tensors, seeded for reproducibility.

    Returns:
        spot (n, T): positive exponential random walk (log-steps sd 0.1);
        surface (n, T, M, K): uniform in [0, 0.3];
        valid (n, T): bool, about 90% True;
        times (T,): linspace on [0, 1].
    """
    g = torch.Generator().manual_seed(seed)
    spot = torch.exp(0.1 * torch.randn(n, T, generator=g).cumsum(1))     # cumsum over time => random walk
    surface = torch.rand(n, T, M, K, generator=g) * 0.3
    valid = torch.rand(n, T, generator=g) > 0.1
    times = torch.linspace(0, 1, T)
    return spot, surface, valid, times


def test_core_bounds_come_from_the_data_generator():
    """The OTFM names and bounds are the same objects the data generator uses."""
    assert PARAMETER_NAMES == tuple(PARAM_NAMES)
    assert DEFAULT_LOWER_BOUNDS == tuple(PARAM_RANGES[k][0] for k in PARAM_NAMES)
    assert DEFAULT_UPPER_BOUNDS == tuple(PARAM_RANGES[k][1] for k in PARAM_NAMES)


def test_transform_round_trip_and_bounds():
    """After fitting: zero mean / unit sd, exact round trip, and inverse never leaves the box."""
    lo, hi = torch.tensor(DEFAULT_LOWER_BOUNDS), torch.tensor(DEFAULT_UPPER_BOUNDS)
    theta = lo + (hi - lo) * torch.rand(500, 5, generator=torch.Generator().manual_seed(1))
    tr = BoundedParameterTransform.fit(theta, lo, hi)
    x = tr(theta)
    assert torch.allclose(x.mean(0), torch.zeros(5), atol=1e-4)
    assert torch.allclose(x.std(0), torch.ones(5), atol=1e-4)
    torch.testing.assert_close(tr.inverse(x), theta, rtol=1e-4, atol=1e-5)
    wild = tr.inverse(50.0 * torch.randn(1000, 5))           # far outside training range
    assert torch.all(wild >= lo) and torch.all(wild <= hi)


def test_noise_statistics_and_reproducibility():
    """Noise has the requested scale, is reproducible per generator, and is off at sigma = 0."""
    spot = torch.ones(200, 300)
    surface = torch.zeros(200, 300, 2, 3)
    noise = ObservationNoise(spot_sigma=0.01, surface_sigma=0.002)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    s1, c1 = add_observation_noise(spot, surface, noise, g1)
    s2, c2 = add_observation_noise(spot, surface, noise, g2)
    assert torch.equal(s1, s2) and torch.equal(c1, c2)
    assert torch.all(s1 > 0)
    assert abs(float(torch.log(s1).std()) - 0.01) < 5e-4    # spot noise is lognormal: sd of log S = sigma
    assert abs(float(c1.std()) - 0.002) < 1e-4
    s0, c0 = add_observation_noise(spot, surface, ObservationNoise())
    assert torch.equal(s0, spot) and torch.equal(c0, surface)
    with pytest.raises(ValueError):
        ObservationNoise(spot_sigma=-1.0)


def test_streaming_statistics_match_direct_computation():
    """Chunked float64 accumulation (chunk_size=7) equals plain mean/std over the valid cells."""
    spot, surface, valid, _ = synthetic_observations()
    stats = fit_observation_statistics(spot, surface, valid, chunk_size=7)
    chosen = surface[valid]         # (n_valid, M, K): only valid dates
    torch.testing.assert_close(stats.surface_mean, chosen.mean(0), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(stats.surface_std, chosen.std(0), rtol=1e-3, atol=1e-6)
    log_spot = torch.log(spot / spot[:, :1])
    torch.testing.assert_close(stats.log_spot_mean, log_spot.mean(), rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(stats.log_spot_std, log_spot.std(), rtol=1e-3, atol=1e-5)


def test_condition_tensor_shape_masking_and_compression():
    """Condition tensor has 45 channels, hides invalid dates, and asinh bounds outliers."""
    spot, surface, valid, times = synthetic_observations()
    n, T = spot.shape
    stats = fit_observation_statistics(spot, surface, valid)
    assert stats.compress is False                   # off by default
    cond = build_condition_tensor(spot, surface, times, stats, valid)
    # Channels: log-spot (1) + 6x7 surface cells (42) + validity (1) + time (1).
    assert cond.shape == (n, 1 + 42 + 1 + 1, T)

    # Invalid dates are zeroed, flagged, and cannot leak their values.
    corrupted = surface.clone()
    corrupted[~valid] = 1e6
    cond2 = build_condition_tensor(spot, corrupted, times, stats, valid)
    assert torch.equal(cond, cond2)
    # Channels 1..42 are surface cells; permute to (B, T, 42) to index by the (B, T) mask.
    assert torch.all(cond[:, 1:43, :].permute(0, 2, 1)[~valid] == 0)
    assert torch.equal(cond[:, 43, :].bool(), valid)                # channel 43: validity flag
    assert float(cond[0, 44, 0]) == -1.0 and float(cond[0, 44, -1]) == 1.0     # channel 44: time in [-1, 1]

    # asinh keeps extreme inputs bounded.
    extreme = surface.clone()
    i, t = valid.nonzero()[0].tolist()               # a date that is NOT masked out
    extreme[i, t] = 100.0
    squash_stats = fit_observation_statistics(spot, surface, valid, compress=True)
    squashed = build_condition_tensor(spot, extreme, times, squash_stats, valid)
    raw = build_condition_tensor(spot, extreme, times, stats, valid)
    assert squashed[:, 1:43].abs().max() < raw[:, 1:43].abs().max() / 5


class _Identity:
    """Stand-in parameter transform whose inverse does nothing.

    Lets the toy test sample directly in flow coordinates, with no prior box.
    """

    def inverse(self, x):
        """Return x unchanged."""
        return x


def test_flow_matching_recovers_a_known_gaussian_posterior():
    """x ~ N(0, I), y = x + 0.5 e  =>  p(x | y) = N(0.8 y, 0.2 I).

    Gaussian conjugacy: posterior mean = y / (1 + 0.25) = 0.8 y, posterior
    variance = 0.25 / 1.25 = 0.2. Train on (x, y) pairs, then check that
    sampled means and spreads match these values.
    """
    torch.manual_seed(0)
    T = 16      # the observation y is repeated over T dummy time steps
    model = ConditionalVectorField(
        condition_channels=5, encoder_width=16, context_dimension=32, hidden_dimension=96, time_dimension=16
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(900):
        x1 = torch.randn(256, 5)
        y = x1 + 0.5 * torch.randn(256, 5)
        cond = y[:, :, None].expand(-1, -1, T).contiguous()     # (256, 5) -> (256, 5, T)
        optimizer.zero_grad()
        loss = otfm_loss(model, x1, cond)
        loss.backward()
        optimizer.step()

    y = torch.randn(40, 5)
    cond = y[:, :, None].expand(-1, -1, T).contiguous()
    samples = sample_posterior_many(model, cond, _Identity(), number_of_samples=400, number_of_steps=40)
    assert samples.shape == (40, 400, 5)
    assert float((samples.mean(1) - 0.8 * y).abs().mean()) < 0.12
    sd = float(samples.std(1).mean())
    assert 0.36 < sd < 0.55, sd                      # exact value sqrt(0.2) = 0.447


def test_sampling_is_reproducible_and_inside_the_prior_box():
    """Same seed => identical samples; samples stay in the bounds; two observations are rejected."""
    spot, surface, valid, times = synthetic_observations(n=6)
    stats = fit_observation_statistics(spot, surface, valid)
    cond = build_condition_tensor(spot, surface, times, stats, valid)
    lo, hi = torch.tensor(DEFAULT_LOWER_BOUNDS), torch.tensor(DEFAULT_UPPER_BOUNDS)
    tr = BoundedParameterTransform.fit(lo + (hi - lo) * torch.rand(100, 5), lo, hi)
    model = ConditionalVectorField(condition_channels=45, encoder_width=16, context_dimension=32, hidden_dimension=32)

    a = sample_posterior(model, cond[0], tr, 30, 5, torch.Generator().manual_seed(1))
    b = sample_posterior(model, cond[0], tr, 30, 5, torch.Generator().manual_seed(1))
    assert a.shape == (30, 5) and torch.equal(a, b)
    many = sample_posterior_many(model, cond, tr, 10, 5, torch.Generator().manual_seed(2))
    assert many.shape == (6, 10, 5)
    assert torch.all(many >= lo) and torch.all(many <= hi)
    with pytest.raises(ValueError):
        sample_posterior(model, cond[:2], tr, 5)    # batch of 2 conditions: only one is allowed


def test_splits_are_disjoint_and_cover_everything():
    """train/val/test partition the rows, have the requested sizes and are seed-reproducible."""
    s = make_splits(100, 0.1, 0.2, seed=3)
    ids = torch.cat([s["train"], s["val"], s["test"]])
    assert len(ids) == 100 and len(torch.unique(ids)) == 100
    assert len(s["val"]) == 10 and len(s["test"]) == 20
    assert torch.equal(s["test"], make_splits(100, 0.1, 0.2, seed=3)["test"])
    with pytest.raises(ValueError):
        make_splits(100, 0.6, 0.6, seed=0)


def test_end_to_end_tiny_run(tmp_path):
    """Generate a tiny dataset, train two epochs on CPU, reload, evaluate."""
    generate_dataset(DatasetConfig(n_samples=48, horizon=0.25, chunk_size=24, seed=3), tmp_path / "ds", verbose=False)
    cfg = TrainConfig(
        dataset=str(tmp_path / "ds"),
        out_dir=str(tmp_path / "run"),
        epochs=2,
        batch_size=16,
        encoder_width=16,
        context_dimension=32,
        hidden_dimension=64,
        device="cpu",
        eval_observations=8,
        eval_samples=20,
        eval_steps=4,
    )
    summary = fit(cfg, verbose=False)
    assert np.isfinite(summary["best_val_loss"]) and len(summary["history"]) == 2

    model, transform, stats, ckpt = load_checkpoint(summary["checkpoint"], "cpu")
    assert ckpt["param_names"] == list(PARAMETER_NAMES)
    report = evaluate_checkpoint(summary["checkpoint"], device="cpu")
    # 48 rows x 10% test split = 5 (rounded), fewer than the 8 requested.
    assert report["n_observations"] == 5
    for key in ("coverage50", "coverage90", "rank_ks", "rel_rmse", "contraction", "r2"):
        assert len(report[key]) == 5 and np.all(np.isfinite(report[key]))
    assert 0.0 <= report["feller_violation"] <= 1.0
    assert "RMSE / prior sd" in format_evaluation(report)
