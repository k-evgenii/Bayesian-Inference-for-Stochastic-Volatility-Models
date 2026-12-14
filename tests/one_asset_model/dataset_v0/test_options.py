"""Unit tests of the option layer: characteristic function, COS pricer, surfaces, quote noise.

Pipeline role: guards `heston_cf`, `cos_method`, `cos_method_cupy`, `option_surfaces`,
`option_noise`. The pricer is checked against the paper's benchmark, against SciPy quadrature of
an independent (Lewis) formula, against its own high-accuracy settings, and CuPy against NumPy.

Tests:
- test_cf_basic: phi(0) = 1 and phi(-i) = exp(mu tau) (martingale).
- test_cumulants_match_cf: c1, c2 equal the derivatives of log phi at 0 (200 prior draws).
- test_payoff_coefficients: chi_k, psi_k, U_k equal SciPy integrals.
- test_paper_benchmark: Fang & Oosterlee eq. (53), T = 1 and T = 10, at the default N and L.
- test_against_scipy_quadrature: COS puts vs Lewis-formula quadrature.
- test_convergence_on_corners: default (N, L) vs (8192, 96) on the 32 ground-truth corners.
- test_surface_sanity: quotes finite, bounded, monotone in strike.
- test_noise / test_noise_chunk_independent: mask and relative log-noise identities.
- test_cupy_matches_numpy: skipped without CuPy.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from one_asset_model.dataset.dataset_v0.config import (
    ObservationConfig,
    OptionNoiseConfig,
    SimulationConfig,
)
from one_asset_model.dataset.dataset_v0.cos_method import cos_put_rows, put_coefficients
from one_asset_model.dataset.dataset_v0.ground_truth import corner_parameters
from one_asset_model.dataset.dataset_v0.heston_cf import heston_cf, log_return_cumulants
from one_asset_model.dataset.dataset_v0.main import generate
from one_asset_model.dataset.dataset_v0.option_noise import add_relative_noise, noise_mask
from one_asset_model.dataset.dataset_v0.option_surfaces import price_surfaces, strike_ratios
from one_asset_model.dataset.dataset_v0.prior import sample_parameters


def _k(z):
    """Wrap a scalar as a float array of shape (1, 1, 1), the (path, day, maturity) layout `cos_put_rows` expects."""
    return np.full((1, 1, 1), float(z))


def test_cf_basic():
    """Heston characteristic function phi(w) of the log return: phi(0) = 1 and phi(-i) = exp(mu tau).

    The second identity is E[S_T / S_0] = exp(mu tau), i.e. the discounted price is a martingale.
    Arguments are (w, v_0, tau, kappa, theta, xi, rho, mu) = (., .04, .5, 1.5, .04, .5, -.6, .03).
    """
    assert heston_cf(np.array(0.0), .04, .5, 1.5, .04, .5, -.6, 0.03) == pytest.approx(1.0, abs=1e-14)
    phi = heston_cf(np.array(-1j), .04, .5, 1.5, .04, .5, -.6, 0.03)
    assert abs(phi - np.exp(0.03 * 0.5)) < 1e-12


def test_cumulants_match_cf():
    """The closed-form cumulants c1 (mean) and c2 (variance) of the log return match finite differences of log phi.

    Near w = 0, log phi(w) = i c1 w - c2 w^2 / 2 + ..., so a central difference in w gives c1
    (from the imaginary part) and c2 (from the real part). Checked at every maturity for 200 prior
    draws; tolerance is relative 1e-4 plus a small absolute floor.
    """
    cfg = SimulationConfig()
    P = sample_parameters(cfg.prior, 200, 1, np.random.default_rng(0))[:, 0]      # (200, 5)
    v, kappa, theta, xi, rho = (P[:, i] for i in range(5))                        # each (200,)
    h = 1e-3                                                                      # finite-difference step in w
    for tau in cfg.options.maturities:
        c1, c2 = log_return_cumulants(v, tau, kappa, theta, xi, rho, 0.02)
        lp, lm = (np.log(heston_cf(np.array(s * h), v, tau, kappa, theta, xi, rho, 0.02)) for s in (1, -1))
        c1_fd = np.imag((lp - lm) / (2 * h))                     # log phi(w) = i c1 w - c2 w^2 / 2 + ...
        c2_fd = -np.real((lp + lm) / h**2)                       # log phi(0) = 0
        assert np.all(np.abs(c1 - c1_fd) <= 1e-4 * np.abs(c1) + 1e-8)
        assert np.all(np.abs(c2 - c2_fd) <= 1e-4 * np.abs(c2) + 1e-8)


def test_payoff_coefficients():
    """COS put payoff coefficients U_k equal 2/(b-a) * (-chi_k + psi_k) computed by SciPy quadrature.

    On the truncation interval [a, b] of the log-moneyness y, the put payoff (1 - e^y)^+ is
    non-zero on [a, 0]; chi_k = int e^y cos(w_k (y - a)) dy and psi_k = int cos(w_k (y - a)) dy
    with w_k = k pi / (b - a).
    """
    a, b = -0.8, 0.6
    _, U = put_coefficients(np.array([a]), np.array([b]), 64)     # 64 cosine terms; first output unused here
    for k in (0, 1, 7, 50):
        w = k * np.pi / (b - a)                                   # cosine frequency of term k
        chi_q = quad(lambda y, w=w: np.exp(y) * np.cos(w * (y - a)), a, 0, epsabs=1e-14)[0]
        psi_q = quad(lambda y, w=w: np.cos(w * (y - a)), a, 0, epsabs=1e-14)[0]
        assert abs(U[k] - 2 / (b - a) * (-chi_q + psi_q)) < 1e-10


@pytest.mark.parametrize("tau, reference", [(1.0, 5.785155450), (10.0, 22.318945791)])
def test_paper_benchmark(tau, reference):
    """COS put price reproduces the published Fang & Oosterlee (2008) Heston benchmark to 1e-6.

    Parameters from the paper: v_0 = .0175, kappa = 1.5768, theta = .0398, xi = .5751,
    rho = -.5711, r = q = 0; S = K = 100; reference prices are for T = 1 and T = 10.
    """
    cos = SimulationConfig().cos
    puts = cos_put_rows(_k(.0175), _k(tau), _k(1.5768), _k(.0398), _k(.5751), _k(-.5711), np.ones((1, 1, 1, 1)),
                        0.0, 0.0, cos.n_terms, cos.range_multiplier, cos.c2_floor)
    assert abs(100 * puts[0, 0, 0, 0] - reference) < 1e-6        # S = K = 100, r = q = 0: call = put


def _lewis_call(v, tau, kappa, theta, xi, rho, ratio):
    """Independent call price per unit spot (Lewis formula) by SciPy quadrature; mu = r = 0.

    Lewis (2001): C / S = 1 - sqrt(K/S) / pi * int_0^inf Re[e^{i u x} phi(u - i/2)] / (u^2 + 1/4) du,
    with x = log(S/K). It uses a different integral than the COS method, so agreement is a real check.

    Args:
        v, tau, kappa, theta, xi, rho: Heston initial variance, maturity in years, and parameters (scalars).
        ratio: strike / spot K/S.
    Returns:
        call price divided by spot (float).
    """
    log_moneyness = -np.log(ratio)                              # x = log(S/K)
    # u - 0.5j puts the characteristic function on the line Im(w) = -1/2 required by the Lewis formula
    f = lambda u: np.real(np.exp(1j * u * log_moneyness) * heston_cf(u - 0.5j, v, tau, kappa, theta, xi, rho, 0.0)) / (u * u + .25)
    # integrate [0, 5000] in four pieces with growing width (the integrand decays quickly, finer pieces near 0)
    integral = sum(quad(f, lo, hi, limit=400, epsabs=1e-13, epsrel=1e-12)[0] for lo, hi in ((0, 5), (5, 50), (50, 500), (500, 5000)))
    return 1 - np.sqrt(ratio) / np.pi * integral


def test_against_scipy_quadrature():
    """COS puts (default N, L) agree with Lewis-formula quadrature within 1e-4 absolute.

    20 prior draws x 3 maturities (first, third, last) x 3 z values (first, middle, last). The
    initial variance is set to theta (v_0 = theta) for simplicity. The reference put comes from
    put-call parity per unit spot with r = q = 0: put = call - 1 + K/S.
    """
    cfg = SimulationConfig()
    P = sample_parameters(cfg.prior, 20, 1, np.random.default_rng(1))[:, 0]     # (20, 5)
    ratios = strike_ratios(cfg)                                                  # (M, J)
    worst = 0.0
    for p in P:
        _, kappa, theta, xi, rho = p                                             # v_0 column unused (v_0 = theta below)
        for m in (0, 2, 5):
            tau = cfg.options.maturities[m]
            puts = cos_put_rows(_k(theta), _k(tau), _k(kappa), _k(theta), _k(xi), _k(rho), ratios[None, None, m:m + 1],
                                0.0, 0.0, cfg.cos.n_terms, cfg.cos.range_multiplier, cfg.cos.c2_floor)   # (1, 1, 1, J)
            for j in (0, 3, 6):
                ratio = ratios[m, j]
                ref_put = _lewis_call(theta, tau, kappa, theta, xi, rho, ratio) - 1 + ratio
                worst = max(worst, abs(puts[0, 0, 0, j] - ref_put))
    assert worst < 1e-4, worst


def test_convergence_on_corners():
    """Default COS settings (N, L) match a very accurate run (N = 8192, L = 96) within 1e-4.

    Tested on the 32 ground-truth corners (the extreme parameter combinations) and four initial
    variances v_0 = mult * theta, from zero to four times the long-run level.
    """
    cfg = SimulationConfig()
    C = corner_parameters(cfg).reshape(32, 5)                                  # (32, 1, 5) -> (32, 5)
    kappa, theta, xi, rho = (C[:, i][:, None, None] for i in (1, 2, 3, 4))     # each (32, 1, 1)
    tau = np.array(cfg.options.maturities)[None, None, :]                      # (1, 1, M)
    ratios = strike_ratios(cfg)[None, None]                                    # (1, 1, M, J); broadcasts to (32, 1, M, J)
    worst = 0.0
    for mult in (0.0, 0.25, 1.0, 4.0):
        v = theta * mult                                                       # (32, 1, 1)
        default = cos_put_rows(v, tau, kappa, theta, xi, rho, ratios, 0.0, 0.0,
                               cfg.cos.n_terms, cfg.cos.range_multiplier, cfg.cos.c2_floor)
        high = cos_put_rows(v, tau, kappa, theta, xi, rho, ratios, 0.0, 0.0, 8192, 96.0, cfg.cos.c2_floor)
        worst = max(worst, float(np.abs(default - high).max()))
    print(f"max |default - (8192, 96)| over the 32 corners: {worst:.2e}")
    assert worst < 1e-4, worst


def test_surface_sanity():
    """Priced surfaces are finite, in [0, 1] (price per unit spot) and have the right monotonicity in strike.

    Puts (z < 0) must not decrease and calls (z >= 0) must not increase as strike grows; 1e-12
    tolerates rounding. Two paths, a surface every 63 days -> 9 surfaces, 6 maturities, 7 z values.
    """
    cfg = replace(SimulationConfig(), n_paths=2, observation=ObservationConfig(every_days=63))
    d = generate(cfg)
    q = price_surfaces(cfg, d["variances"], d["parameters"])                     # (2, 1, 9, 6, 7)
    assert q.shape == (2, 1, 9, 6, 7) and np.isfinite(q).all()
    assert (q >= 0).all() and (q <= 1).all()
    is_call = np.array(cfg.options.z_grid) >= 0
    assert (np.diff(q[..., ~is_call], axis=-1) >= -1e-12).all()                  # puts rise with strike
    assert (np.diff(q[..., is_call], axis=-1) <= 1e-12).all()                    # calls fall with strike


def test_noise():
    """Relative log-normal quote noise: noisy = clean * exp(sd * N(0, 1)) where the mask is True.

    Checks, on 10^6 synthetic quotes: the default config perturbs every quote; log(noisy/clean)
    has mean ~ 0 (within 3 standard errors sd / sqrt(10^6)) and std ~ sd (within 1%); with
    noisy_fraction = 0.5 about half the quotes change and the rest are untouched; sd = 0 is the identity.
    """
    rng = np.random.default_rng(3)
    clean = rng.uniform(0.01, 0.3, (1000, 1000))                 # positive fake quotes
    cfg = OptionNoiseConfig()
    mask = noise_mask(cfg, clean.shape, np.random.default_rng(4))
    assert mask.all()                                            # default noisy_fraction = 1
    noisy = add_relative_noise(cfg, clean, mask, np.random.default_rng(5))
    log_ratio = np.log(noisy / clean)                            # should be N(0, sd^2)
    assert abs(log_ratio.mean()) < 3 * cfg.sd / 1000             # standard error of the mean = sd / sqrt(1e6) = sd / 1000
    assert abs(log_ratio.std() / cfg.sd - 1) < 0.01
    half = OptionNoiseConfig(noisy_fraction=0.5)
    m2 = noise_mask(half, clean.shape, np.random.default_rng(4))
    n2 = add_relative_noise(half, clean, m2, np.random.default_rng(5))
    assert np.array_equal(n2[~m2], clean[~m2]) and (n2[m2] != clean[m2]).all()
    assert abs(m2.mean() - 0.5) < 0.01
    assert np.array_equal(add_relative_noise(OptionNoiseConfig(sd=0.0), clean, mask, np.random.default_rng(5)), clean)


def test_noise_chunk_independent():
    """Noise depends only on the seeds and path order, not on how paths are split into chunks.

    This is what lets `build_options.build` add noise in chunks of NOISE_CHUNK paths without the
    result changing with the chunk size.
    """
    clean = np.random.default_rng(6).uniform(0.01, 0.3, (10, 1, 3, 6, 7))     # (paths, A, D, M, J)
    cfg = OptionNoiseConfig(noisy_fraction=0.7)

    def run(chunk):
        """Add noise to `clean` in chunks of `chunk` paths with fresh seeded streams; returns the full noisy array."""
        mask_rng, noise_rng = np.random.default_rng(7), np.random.default_rng(8)
        parts = []
        for i in range(0, 10, chunk):
            c = clean[i:i + chunk]
            parts.append(add_relative_noise(cfg, c, noise_mask(cfg, c.shape, mask_rng), noise_rng))
        return np.concatenate(parts)

    assert np.array_equal(run(2), run(5))


def test_cupy_matches_numpy():
    """The GPU (CuPy) and CPU (NumPy) pricing backends agree to 1e-12; skipped if CuPy is not installed."""
    pytest.importorskip("cupy")
    cfg = replace(SimulationConfig(), n_paths=3, observation=ObservationConfig(every_days=63))
    d = generate(cfg)
    qn = price_surfaces(cfg, d["variances"], d["parameters"], backend="numpy")
    qc = price_surfaces(cfg, d["variances"], d["parameters"], backend="cupy")
    assert np.abs(qn - qc).max() < 1e-12
