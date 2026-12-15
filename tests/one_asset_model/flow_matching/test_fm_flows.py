"""Tests for CLFM and OTFM (flow_matching/flows.py): standardiser, path, pairings, RK4 sampler, known posterior.

The last test trains both methods on a toy problem with a known posterior, independent of the linear-Gaussian dataset.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

from one_asset_model.flow_matching import flows
from one_asset_model.flow_matching.flows import (
    FlowConfig,
    Standardiser,
    VectorField,
    ot_pairing,
    path,
    random_pairing,
    sample,
    target_velocity,
)


class FakeModel:
    """A velocity field given by a function f(x): no weights, only dim_x and model(x, t, s)."""

    def __init__(self, dim_x, f):
        self.dim_x, self.f = dim_x, f

    def __call__(self, x, t, s):
        return self.f(x)


def test_standardiser_gives_mean_zero_sd_one_and_inverts():
    """After fitting, the data have mean 0 and sd 1 per column; inverse(forward(a)) is a."""
    a = 3.0 + 2.0 * np.random.default_rng(0).standard_normal((500, 4)) * np.array([1.0, 5.0, 0.1, 2.0])
    scale = Standardiser.fit(a)
    assert_allclose(scale.forward(a).mean(axis=0), 0.0, atol=1e-12)
    assert_allclose(scale.forward(a).std(axis=0), 1.0)
    assert_allclose(scale.inverse(scale.forward(a)), a)


def test_path_starts_at_noise_and_ends_at_the_parameter():
    """sigma_min = 0: x_0 = z and x_1 = x1. sigma_min > 0: x_1 = sigma_min z + x1."""
    z, x1 = torch.randn(8, 5), torch.randn(8, 5)
    zeros, ones = torch.zeros(8, 1), torch.ones(8, 1)
    assert torch.allclose(path(z, x1, zeros, 0.0), z)
    assert torch.allclose(path(z, x1, ones, 0.0), x1)
    assert torch.allclose(path(z, x1, zeros, 0.3), z)
    assert torch.allclose(path(z, x1, ones, 0.3), 0.3 * z + x1)


def test_target_velocity_is_the_time_derivative_of_the_path():
    """u = x1 - (1 - sigma_min) z equals the central finite difference of path in t (float64)."""
    z, x1 = torch.randn(8, 5, dtype=torch.float64), torch.randn(8, 5, dtype=torch.float64)
    t, h, sigma_min = torch.rand(8, 1, dtype=torch.float64) * 0.8 + 0.1, 1e-4, 0.1
    difference = (path(z, x1, t + h, sigma_min) - path(z, x1, t - h, sigma_min)) / (2 * h)
    assert torch.allclose(difference, target_velocity(z, x1, sigma_min))


def test_random_pairing_returns_x1_unchanged():
    """CLFM keeps the rows as drawn."""
    z, x1, s = torch.randn(6, 3), torch.randn(6, 3), torch.randn(6, 2)
    assert torch.equal(random_pairing(z, x1, s, beta=20.0), x1)


def test_ot_pairing_returns_a_permutation_of_the_rows_of_x1():
    """Every row of x1 appears exactly once in the output."""
    z, x1, s = torch.randn(32, 5), torch.randn(32, 5), torch.randn(32, 4)
    out = ot_pairing(z, x1, s, beta=20.0)
    assert sorted(map(tuple, out.tolist())) == sorted(map(tuple, x1.tolist()))  # same rows, any order


def test_ot_pairing_with_beta_zero_is_the_cheapest_of_all_720_permutations():
    """For B = 6 and beta = 0 the total cost sum ||z_k - partner_k||^2 equals the brute-force minimum."""
    z, x1, s = torch.randn(6, 3), torch.randn(6, 3), torch.randn(6, 2)
    out = ot_pairing(z, x1, s, beta=0.0)
    cost = float(((z - out) ** 2).sum())
    best = min(float(((z - x1[list(p)]) ** 2).sum()) for p in permutations(range(6)))
    assert cost == pytest.approx(best, rel=1e-5)


def test_ot_pairing_with_beta_zero_is_no_worse_than_the_identity_pairing():
    """The OT cost is at most the cost of keeping the rows as drawn."""
    z, x1, s = torch.randn(64, 5), torch.randn(64, 5), torch.randn(64, 2)
    out = ot_pairing(z, x1, s, beta=0.0)
    assert float(((z - out) ** 2).sum()) <= float(((z - x1) ** 2).sum())


def test_ot_pairing_with_huge_beta_keeps_every_noise_with_its_own_observation():
    """With beta = 1e6 and distinct s rows, moving noise between observations is too costly: x1 is unchanged."""
    z, x1, s = torch.randn(16, 5), torch.randn(16, 5), torch.randn(16, 2)
    assert torch.equal(ot_pairing(z, x1, s, beta=1e6), x1)


def test_sample_with_a_constant_field_moves_every_draw_by_that_constant():
    """dx/dt = c gives x(1) = x(0) + c, exactly (RK4 is exact for a constant field)."""
    B, n_samples, d = 3, 7, 5
    c = torch.arange(d, dtype=torch.float32)
    x0 = torch.randn((B * n_samples, d), generator=torch.Generator().manual_seed(4)).reshape(B, n_samples, d)
    out = sample(FakeModel(d, lambda x: c.expand_as(x)), torch.zeros(B, 2), n_samples, 10, torch.Generator().manual_seed(4))
    assert out.shape == (B, n_samples, d)
    assert torch.allclose(out, x0 + c, atol=1e-6)


def test_sample_with_the_field_minus_x_gives_x0_times_exp_minus_one():
    """dx/dt = -x gives x(1) = x(0) exp(-1); RK4 with 20 steps is within 1e-6."""
    B, n_samples, d = 3, 7, 5
    x0 = torch.randn((B * n_samples, d), generator=torch.Generator().manual_seed(9)).reshape(B, n_samples, d)
    out = sample(FakeModel(d, lambda x: -x), torch.zeros(B, 2), n_samples, 20, torch.Generator().manual_seed(9))
    assert torch.allclose(out, x0 * np.exp(-1.0), atol=1e-6)


@pytest.mark.parametrize("method", ["clfm", "otfm"])
def test_flow_matching_recovers_a_known_gaussian_posterior(method):
    """x ~ N(0, I_5), y = x + 0.5 e  =>  p(x | y) = N(0.8 y, 0.2 I): the sampled mean and sd match.

    Conjugacy: posterior mean = y / (1 + 0.25) = 0.8 y, variance = 0.25 / 1.25 = 0.2 (sd 0.447).
    Port of the legacy test_flow_matching_recovers_a_known_gaussian_posterior, with the v2 network and both pairings.
    """
    torch.manual_seed(0)
    cfg = FlowConfig(hidden=128, layers=3)
    model = VectorField(5, 5, cfg.hidden, cfg.layers).to("cuda")  # all training on the GPU
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(900):
        x1 = torch.randn(256, 5, device="cuda")
        y = x1 + 0.5 * torch.randn(256, 5, device="cuda")
        optimizer.zero_grad()
        flows.batch_loss(model, x1, y, method, cfg).backward()
        optimizer.step()

    y = torch.randn(40, 5, device="cuda")
    samples = flows.sample(model, y, 400, 40)
    assert samples.shape == (40, 400, 5)
    assert float((samples.mean(1) - 0.8 * y).abs().mean()) < 0.12
    sd = float(samples.std(1).mean())
    assert 0.36 < sd < 0.55, sd  # exact value sqrt(0.2) = 0.447
