"""Tests for the Fourier Heston pricer in one_asset_model/legacy/data_generation_options.py.

Checks, in order of how much they would tell you if they failed:
1. Gao & Hyndman Table 4.1 reference prices (formula correctness).
2. Node doubling leaves prices unchanged (quadrature converged).
3. Put-call parity (P_1 / P_2 consistent).
4. Monotone in strike, bounded by no-arbitrage limits.
5. Monte Carlo cross-check against the project's own Euler simulator.
6. Short maturity tends to Black-Scholes with sigma^2 = v.
7. Small xi tends to Black-Scholes with sigma^2 = theta = v_0.
"""

import numpy as np
import pytest
from scipy.stats import norm

from one_asset_model.legacy.data_generation_options import (
    N_QUAD_NODES,
    heston_call,
    heston_put,
)
from one_asset_model.legacy.data_generation_underlying import euler_maruyama_sim, make_euler_grid


def black_scholes_call(S, K, tau, sigma, r):
    """Black-Scholes European call price (reference for the Heston limits).

    Args:
        S, K: spot and strike (arrays broadcast).
        tau: time to expiry in years.
        sigma: constant volatility (not variance).
        r: risk-free rate.
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


# Gao & Hyndman, Table 4.1 (Lambda = 1 folded into kappa_bar, theta_bar).
GH = dict(S=100.0, v=0.1, tau=1.0, r=0.03, xi=0.25, rho=-0.8)
GH["kappa"] = 3.0 + GH["xi"] * 1.0          # kappa_bar = kappa + xi * Lambda, Lambda = 1
GH["theta"] = 3.0 * 0.1 / GH["kappa"]       # theta_bar = kappa * theta / kappa_bar
GH_STRIKES = np.array([80.0, 100.0, 120.0])
GH_PRICES = np.array([25.77840, 13.45893, 5.97889])     # reference call prices from the paper


def gh_call(K, **over):
    """v1 `heston_call` with the Gao-Hyndman parameters; keyword overrides replace any GH entry (and n_nodes)."""
    kw = {**GH, **over}
    return heston_call(kw["S"], kw["v"], kw["tau"], K, kw["kappa"], kw["theta"], kw["xi"], kw["rho"], kw["r"],
                       n_nodes=kw.get("n_nodes", N_QUAD_NODES))


def test_table_4_1():
    """v1 prices reproduce the published reference values to 2e-4."""
    got = gh_call(GH_STRIKES)
    np.testing.assert_allclose(got, GH_PRICES, atol=2e-4)


def test_node_doubling_converged():
    """Doubling the quadrature nodes moves prices by less than 1e-8."""
    base = gh_call(GH_STRIKES)
    dbl = gh_call(GH_STRIKES, n_nodes=2 * N_QUAD_NODES)
    np.testing.assert_allclose(base, dbl, atol=1e-8)


def test_put_call_parity():
    """C - P = S - K exp(-r tau) at every strike."""
    calls = gh_call(GH_STRIKES)
    puts = heston_put(GH["S"], GH["v"], GH["tau"], GH_STRIKES, GH["kappa"], GH["theta"], GH["xi"], GH["rho"], GH["r"])
    np.testing.assert_allclose(calls - puts, GH["S"] - GH_STRIKES * np.exp(-GH["r"] * GH["tau"]), atol=1e-10)


def test_monotone_and_bounded_in_strike():
    """Call price strictly decreases in K and lies between max(S - K e^{-r tau}, 0) and S."""
    K = np.linspace(50.0, 200.0, 61)
    c = gh_call(K)
    assert np.all(np.diff(c) < 0)
    lower = np.maximum(GH["S"] - K * np.exp(-GH["r"] * GH["tau"]), 0.0)
    assert np.all(c >= lower - 1e-10)
    assert np.all(c <= GH["S"] + 1e-10)


def test_expired_is_intrinsic():
    """With tau = 0 the price is the payoff max(S - K, 0)."""
    K = np.array([80.0, 100.0, 120.0])
    c = gh_call(K, tau=0.0)
    np.testing.assert_allclose(c, np.maximum(GH["S"] - K, 0.0))


def test_monte_carlo_cross_check():
    """Price at t=0 vs the project's own Euler simulator, r = 0 so drift = 0."""
    v0, kappa, theta, xi, rho = 0.09, 2.0, 0.09, 0.4, -0.7
    S0, T, r = 1.0, 1.0, 0.0
    n_paths = 2 ** 16

    rng = np.random.default_rng(123)
    # Same parameter vector on every path: (n_paths, 5).
    params = np.tile([v0, kappa, theta, xi, rho], (n_paths, 1))
    time_grid, _ = make_euler_grid(T, steps_per_year=504)
    prices, _ = euler_maruyama_sim(params, time_grid, rng, S_0=S0, drift=r)
    S_T = prices[:, -1]

    for K in (0.9, 1.0, 1.1):
        payoff = np.maximum(S_T - K, 0.0)
        mc = payoff.mean()
        se = payoff.std(ddof=1) / np.sqrt(n_paths)
        fourier = float(heston_call(S0, v0, T, K, kappa, theta, xi, rho, r))
        # Allow 4 SE plus a small Euler-bias budget.
        assert abs(fourier - mc) < 4 * se + 1.5e-3, (K, fourier, mc, se)


def test_short_maturity_tends_to_black_scholes():
    """For one trading day to expiry Heston is close to Black-Scholes with sigma = sqrt(v)."""
    tau = 1.0 / 252.0
    K = np.array([99.0, 100.0, 101.0])
    heston = gh_call(K, tau=tau)
    bs = black_scholes_call(GH["S"], K, tau, np.sqrt(GH["v"]), GH["r"])
    np.testing.assert_allclose(heston, bs, rtol=2e-2, atol=2e-3)


def test_small_xi_tends_to_black_scholes():
    """With tiny vol-of-vol, v = theta and rho = 0, variance is constant: Black-Scholes."""
    xi, v0 = 0.05, 0.1
    K = np.array([90.0, 100.0, 110.0])
    heston = heston_call(100.0, v0, 1.0, K, 3.0, v0, xi, 0.0, 0.03)
    bs = black_scholes_call(100.0, K, 1.0, np.sqrt(v0), 0.03)
    np.testing.assert_allclose(heston, bs, rtol=1e-2)


def test_broadcasts_over_state_grid_and_parameter_rows():
    """Array inputs broadcast: a (tau x K) grid, and per-row kappa against a strike axis."""
    tau = np.array([0.1, 0.5, 1.0])[:, None]      # column: (3, 1)
    K = np.array([90.0, 100.0, 110.0])[None, :]   # row: (1, 3)
    out = gh_call(K, tau=tau)
    assert out.shape == (3, 3)

    # Per-sample parameter rows, broadcast against a strike axis.
    kappas = np.array([1.0, 2.0, 3.0])[:, None]
    out2 = heston_call(100.0, 0.1, 1.0, K, kappas, 0.1, 0.3, -0.5, 0.0)
    assert out2.shape == (3, 3)
    assert np.all(np.isfinite(out2))


# ======================================================================
# v2 pricer: Lewis single integral, panels, shared kernel across strikes
# ======================================================================
import one_asset_model.legacy.data_generation_options as opt
from one_asset_model.legacy.data_generation_options import heston_call_surface, lewis_call
from one_asset_model.legacy.data_generation_underlying import MATURITIES, Z_GRID, make_strike_grid, sample_parameters
from one_asset_model.legacy.dataset import arbitrage_violation, feller_ratio

K_LOG = np.log(make_strike_grid(MATURITIES, Z_GRID, S_0=1.0, drift=0.0))   # (6, 7), r = 0: log(K/F) = log(K/S)


def test_v2_table_4_1():
    """The Lewis pricer reproduces the same published reference prices."""
    got = lewis_call(GH["S"], GH_STRIKES, GH["v"], GH["tau"], GH["kappa"], GH["theta"], GH["xi"], GH["rho"], GH["r"])
    np.testing.assert_allclose(got, GH_PRICES, atol=2e-4)


def test_v2_matches_v1_on_converged_states():
    """Lewis (v2) and P_1/P_2 (v1) prices agree to 1e-7 on prior draws satisfying the Feller condition."""
    params = sample_parameters(60, np.random.default_rng(3))
    params = params[feller_ratio(params) >= 1.0][:15]       # strict Feller: v1 is reliable there
    assert len(params) >= 5
    for v0, kappa, theta, xi, rho in params[:, :5]:
        v = np.array([0.5 * v0, v0, 2.0 * v0])
        c2, _, unresolved = heston_call_surface(v, MATURITIES, K_LOG, kappa, theta, xi, rho)
        # Broadcast to (D, M, J) = (3, 6, 7): v along axis 0, tau along axis 1, strikes (M, J).
        c1 = heston_call(1.0, v[:, None, None], MATURITIES[None, :, None], np.exp(K_LOG)[None], kappa, theta, xi, rho, 0.0)
        assert not unresolved.any()
        np.testing.assert_allclose(c2, c1, atol=1e-7)


@pytest.mark.parametrize("setting, value", [("OSC_PER_PANEL", 5.0), ("LEWIS_TOL", 1e-16)])
def test_v2_resolution_and_truncation_converged(monkeypatch, setting, value):
    """Finer panels / later truncation must not move the prices.

    monkeypatch tightens one module constant (OSC_PER_PANEL: fewer radians per
    panel, so more panels; LEWIS_TOL: smaller tolerance, so a later cut-off)
    and the surface must match the baseline to 1e-8.
    """
    v = np.array([0.02, 0.08, 0.3])
    args = (v, MATURITIES, K_LOG, 1.5, 0.06, 0.6, -0.6)
    base, _, _ = heston_call_surface(*args)
    monkeypatch.setattr(opt, setting, value)
    fine, _, _ = heston_call_surface(*args)
    np.testing.assert_allclose(base, fine, atol=1e-8)


def test_v2_small_xi_tends_to_black_scholes():
    """Black-Scholes limit (tiny xi, constant variance) for the Lewis pricer."""
    v0, K = 0.1, np.array([90.0, 100.0, 110.0])
    heston = lewis_call(100.0, K, v0, 1.0, 3.0, v0, 0.05, 0.0, 0.03)
    bs = black_scholes_call(100.0, K, 1.0, np.sqrt(v0), 0.03)
    np.testing.assert_allclose(heston, bs, rtol=1e-2)


def test_v2_monte_carlo_cross_check():
    """Lewis price at t = 0 vs Euler Monte Carlo (r = 0), within 4 SE plus an Euler-bias budget."""
    v0, kappa, theta, xi, rho = 0.09, 2.0, 0.09, 0.4, -0.7
    n_paths = 2 ** 16
    rng = np.random.default_rng(321)
    params = np.tile([v0, kappa, theta, xi, rho], (n_paths, 1))
    time_grid, _ = make_euler_grid(1.0, steps_per_year=504)
    S_T = euler_maruyama_sim(params, time_grid, rng, S_0=1.0, drift=0.0)[0][:, -1]   # terminal spot per path
    for K in (0.9, 1.0, 1.1):
        payoff = np.maximum(S_T - K, 0.0)
        se = payoff.std(ddof=1) / np.sqrt(n_paths)
        assert abs(float(lewis_call(1.0, K, v0, 1.0, kappa, theta, xi, rho, 0.0)) - payoff.mean()) < 4 * se + 1.5e-3


def test_v2_no_static_arbitrage_on_prior_draws():
    """Bounds, monotone and convex in strike, for prior draws with Feller ratio >= 0.1."""
    params = sample_parameters(300, np.random.default_rng(8))
    params = params[feller_ratio(params) >= 0.1][:80]
    for v0, kappa, theta, xi, rho in params[:, :5]:
        v = np.array([0.0, 0.5 * v0, v0, 3.0 * v0])     # include v = 0, the hardest state
        c, _, unresolved = heston_call_surface(v, MATURITIES, K_LOG, kappa, theta, xi, rho)
        assert not unresolved.any()
        assert np.all(arbitrage_violation(c, 0.0) <= 1e-6)


def test_v2_rejects_invalid_inputs():
    """Negative variance, zero maturity and |rho| = 1 each raise ValueError."""
    with pytest.raises(ValueError):
        lewis_call(1.0, 1.0, -0.1, 1.0, 2.0, 0.1, 0.3, -0.5)
    with pytest.raises(ValueError):
        lewis_call(1.0, 1.0, 0.1, 0.0, 2.0, 0.1, 0.3, -0.5)
    with pytest.raises(ValueError):
        lewis_call(1.0, 1.0, 0.1, 1.0, 2.0, 0.1, 0.3, 1.0)
