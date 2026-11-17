"""Fourier-based Heston option pricing, evaluated along simulated paths.

An option has no SDE of its own. Its price is a deterministic function of
the current state (S_t, v_t), the remaining life tau = T - t, the strike,
and the Heston parameters. This module evaluates that function. It never
simulates anything: paths come from `data_generation_underlying`.

Method
------
Characteristic function: Gao & Hyndman, arXiv:2512.05326, Theorem 2.1,
the branch-cut-free form. Price: the classic two-probability formula

    C = S * P_1 - K * exp(-r * tau) * P_2
    P_i = 1/2 + (1/pi) * int_0^inf Re[ exp(i p x) psi_i(p) / (i p) ] dp
    x = ln(S / K)

evaluated with fixed Gauss-Legendre quadrature on [0, p_max]. The factor
exp(i p x) is essential: psi_i is the characteristic function of the
log-price INCREMENT, so without it the formula is only correct at the
money (x = 0). See the plan file, section 3.2.

Notation map (paper -> ours): sigma -> xi, a = kappa*theta,
b_1 = kappa - rho*xi (c_1 = +1/2), b_2 = kappa (c_2 = -1/2), q = 0,
Lambda = 0 because we simulate under the risk-neutral measure directly.

Shapes
------
Every input to `heston_call` may be an array; they are broadcast against
each other. Internally a trailing quadrature axis of length `n_nodes` is
appended, so memory is (broadcast shape) x n_nodes complex128.
"""

import numpy as np

# --- v1 pricer settings (P_1 / P_2 formula, one fixed-node rule per state) ---
N_QUAD_NODES = 256          # default Gauss-Legendre node count
P_MAX_FLOOR = 20.0          # never truncate the p-integral below this
P_MAX_CAP = 1.0e5           # never integrate past this
PSI_TOL = 1.0e-14           # truncate where |psi(p)| / p falls below this
PROBE_P = np.logspace(-1.0, 5.0, 48)   # log-spaced probe frequencies, 0.1 .. 1e5


def _gauss_legendre(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [-1, 1], cached per n_nodes.

    Args:
        n_nodes: number of quadrature nodes.

    Returns:
        (nodes, weights), each of shape (n_nodes,). The rule integrates
        polynomials up to degree 2*n_nodes - 1 exactly on [-1, 1].
    """
    # The cache dict lives on the function object, so no module global is needed.
    cache = _gauss_legendre.__dict__.setdefault("cache", {})
    if n_nodes not in cache:
        cache[n_nodes] = np.polynomial.legendre.leggauss(n_nodes)
    return cache[n_nodes]


def heston_psi(
    p: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
    kappa: np.ndarray,
    theta: np.ndarray,
    xi: np.ndarray,
    rho: np.ndarray,
    r: float,
    which: int,
) -> np.ndarray:
    """
    Kernel psi_i(p) of Gao & Hyndman eq. (2.14) with q = 0.

    This is E[exp(i p (x_T - x_t)) | v_t = v] under measure P_i, i.e. the
    characteristic function of the log-price increment over tau. Heston's
    affine structure gives it in closed form:

        psi = exp( i p r tau + (gamma + lam)/xi^2 * (1 - zeta) * v
                   - (gamma - lam)/xi^2 * a * tau + 2a/xi^2 * log(zeta) )

    with lam, gamma, zeta defined below (a Riccati-equation solution written
    without the branch-cut problem of the original Heston formula).

    Parameters
    ----------
    p : array, frequency; any shape broadcastable with the state arrays.
    v, tau : array, current variance (>= 0) and time to expiry (> 0).
    kappa, theta, xi, rho : array, Heston parameters, broadcastable.
    r : float, risk-free rate.
    which : 1 or 2, selects (b_1, c_1) or (b_2, c_2).

    Returns
    -------
    complex array, broadcast shape of all inputs.
    """
    # P_1 is the share measure (b_1 = kappa - rho*xi, c = +1/2); P_2 the
    # risk-neutral one (b_2 = kappa, c = -1/2).
    if which == 1:
        b = kappa - rho * xi
        c = 0.5
    elif which == 2:
        b = kappa
        c = -0.5
    else:
        raise ValueError("which must be 1 or 2.")

    a = kappa * theta               # drift constant of the variance: dv = (a - kappa v) dt + ...
    xi2 = xi ** 2

    # gamma = sqrt of the Riccati discriminant (principal branch, Re gamma > 0).
    gamma = np.sqrt(xi2 * (p ** 2 - 2j * c * p) + (b - 1j * xi * rho * p) ** 2)
    lam = b - 1j * xi * rho * p

    # zeta = 2 gamma / (gamma + lam + (gamma - lam) e^{-gamma tau}); this form
    # keeps every exponential decaying, so there is no overflow at large p.
    e = np.exp(-gamma * tau)
    zeta = 2.0 * gamma / (gamma + lam + (gamma - lam) * e)

    return np.exp(
        1j * p * r * tau
        + (gamma + lam) / xi2 * (1.0 - zeta) * v
        - (gamma - lam) / xi2 * a * tau
        + (2.0 * a / xi2) * np.log(zeta)
    )


def _p_max(v, tau, kappa, theta, xi, rho, r, which) -> np.ndarray:
    """
    Truncation point of the p-integral, chosen per state from the actual
    decay of the kernel.

    We evaluate |psi_i(p)| / p on log-spaced probe frequencies, find the
    last probe where it is still above PSI_TOL, and cut 1.5x beyond the
    next probe. A closed-form rate such as exp(-D p) is only the p -> inf
    asymptote: when the variance is near zero the log-price barely moves,
    the kernel decays far more slowly than that rate suggests at moderate
    p, and a rate-based cut-off truncates the integral too early or spreads
    a fixed node count too thinly. States that never decay within
    P_MAX_CAP are returned at the cap; the convergence tests flag them.

    All inputs share one broadcast shape; returns that shape.
    """
    # `add` indexes every state axis in full and appends a new trailing axis,
    # so state arrays (...,) become (..., 1) and broadcast against PROBE_P (48,).
    add = (slice(None),) * v.ndim + (None,)
    with np.errstate(all="ignore"):
        psi = heston_psi(
            PROBE_P, v[add], tau[add], kappa[add], theta[add], xi[add], rho[add], r, which
        )
        significant = np.abs(psi) / PROBE_P > PSI_TOL       # NaN compares False

    n_probe = len(PROBE_P)
    # Index of the LAST significant probe: argmax on the reversed axis finds the
    # first True from the right; convert back to a left-based index.
    last = n_probe - 1 - np.argmax(significant[..., ::-1], axis=-1)
    none = ~significant.any(axis=-1)            # states where no probe is significant
    p_max = 1.5 * PROBE_P[np.minimum(last + 1, n_probe - 1)]   # one probe past, with 1.5x margin
    p_max = np.where(none, P_MAX_FLOOR, p_max)

    return np.clip(p_max, P_MAX_FLOOR, P_MAX_CAP)


def heston_probability(
    x: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
    kappa: np.ndarray,
    theta: np.ndarray,
    xi: np.ndarray,
    rho: np.ndarray,
    r: float,
    which: int,
    n_nodes: int = N_QUAD_NODES,
) -> np.ndarray:
    """
    P_i of Gao & Hyndman eq. (2.15), including the exp(i p x) factor:

        P_i = 1/2 + (1/pi) int_0^inf Re[ exp(i p x) psi_i(p) / (i p) ] dp

    x = ln(S/K). All state/parameter inputs broadcast; the quadrature axis
    is appended internally and summed out. Returns the broadcast shape.

    The integral over [0, p_max] is mapped from [-1, 1] by p = half*(node+1),
    with half = p_max/2, and the weights are scaled by the same factor.
    """
    x, v, tau, kappa, theta, xi, rho = np.broadcast_arrays(
        *(np.asarray(z, dtype=np.float64) for z in (x, v, tau, kappa, theta, xi, rho))
    )

    nodes, weights = _gauss_legendre(n_nodes)
    half = _p_max(v, tau, kappa, theta, xi, rho, r, which)[..., None] / 2.0   # (..., 1)
    p = half * (nodes + 1.0)            # (..., n_nodes) on [0, p_max]
    w = half * weights                  # (..., n_nodes)

    # Append a trailing axis to the state arrays so they broadcast with p.
    add = (slice(None),) * x.ndim + (None,)
    psi = heston_psi(
        p, v[add], tau[add], kappa[add], theta[add], xi[add], rho[add], r, which
    )
    # Gauss-Legendre nodes never include p = 0, so the 1/(i p) pole is avoided.
    integrand = np.real(np.exp(1j * p * x[add]) * psi / (1j * p))

    return 0.5 + np.sum(w * integrand, axis=-1) / np.pi


def heston_call(
    S,
    v,
    tau,
    K,
    kappa,
    theta,
    xi,
    rho,
    r: float = 0.0,
    n_nodes: int = N_QUAD_NODES,
) -> np.ndarray:
    """
    European call price under Heston at state (S, v) with tau to expiry.

    Parameters
    ----------
    S, v, tau, K : array_like, broadcastable. Spot, variance (>= 0),
        time to expiry in years (>= 0), strike.
    kappa, theta, xi, rho : array_like, broadcastable. Heston parameters.
        Pass per-sample arrays to price many economies at once.
    r : float. Risk-free rate (must match the simulator's drift if q = 0).
    n_nodes : int. Gauss-Legendre node count; double it to check
        convergence.

    Returns
    -------
    np.ndarray of the broadcast shape. Entries with tau <= 0 are the
    intrinsic value max(S - K, 0).
    """
    S, v, tau, K, kappa, theta, xi, rho = np.broadcast_arrays(
        *(np.asarray(z, dtype=np.float64) for z in (S, v, tau, K, kappa, theta, xi, rho))
    )

    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("S and K must be positive.")
    if np.any(v < 0):
        raise ValueError("v must be non-negative.")
    if np.any(tau < 0):
        raise ValueError("tau must be non-negative.")
    if np.any(xi <= 0):
        raise ValueError("xi must be positive.")
    if np.any(np.abs(rho) >= 1):
        raise ValueError("rho must be strictly inside (-1, 1).")

    expired = tau <= 0.0
    tau_safe = np.where(expired, 1.0, tau)      # placeholder, overwritten below
    x = np.log(S / K)                           # log-moneyness

    P1 = heston_probability(x, v, tau_safe, kappa, theta, xi, rho, r, 1, n_nodes)
    P2 = heston_probability(x, v, tau_safe, kappa, theta, xi, rho, r, 2, n_nodes)

    # C = S P_1 - K e^{-r tau} P_2, then expired entries get the intrinsic value.
    price = S * P1 - K * np.exp(-r * tau_safe) * P2
    price = np.where(expired, np.maximum(S - K, 0.0), price)

    return price


def heston_put(S, v, tau, K, kappa, theta, xi, rho, r: float = 0.0, n_nodes: int = N_QUAD_NODES):
    """European put via put-call parity: P = C - S + K exp(-r tau).

    Arguments and broadcasting are the same as in `heston_call`; returns an
    array of the broadcast shape. Valid because the Heston price is
    arbitrage-free (no dividends, q = 0).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    call = heston_call(S, v, tau, K, kappa, theta, xi, rho, r, n_nodes)
    return call - S + K * np.exp(-r * tau)


# ======================================================================
# v2 pricer: Lewis single integral, kernel shared across strikes,
# composite Gauss-Legendre panels, resolution chosen per state.
#
# With Y = ln(S_T / F), F = S exp(r tau), and k = ln(K / F), the normalised
# call is (Lewis 2001, checked against Black-Scholes in the tests)
#
#     C / S = 1 - exp(k/2)/pi * int_0^inf Re[exp(-i u k) phi_Y(u - i/2)]
#                                          / (u^2 + 1/4) du
#
# phi_Y is Gao & Hyndman's kernel psi_2 at complex argument with the r term
# removed. At p = u - i/2 the square-root argument becomes
# xi^2 (u^2 + 1/4) + lam^2 with lam = kappa - xi rho/2 - i xi rho u, so the
# principal branch is the right one for every real u. The weight 1/(u^2+1/4)
# bounds the truncation error by 1/p_max, an absolute guarantee that the
# P_1 / P_2 form (weight 1/p) does not have.
# ======================================================================
PANEL_NODES = 32                    # Gauss-Legendre nodes inside each panel
TIER_PANELS = (8, 32, 128, 512)     # panels per state: 256 .. 16384 nodes
OSC_PER_PANEL = 20.0                # max |k| * panel half-width, radians
LEWIS_PROBE = np.logspace(-1.0, 5.0, 48)   # probe frequencies for the truncation search
LEWIS_TOL = 1.0e-13                 # truncate where |phi|/(u^2+1/4) < this
LEWIS_P_FLOOR = 30.0                # never truncate below this u
LEWIS_P_CAP = 1.0e5                 # never integrate past this u
_MAX_BLOCK_ELEMS = 4_000_000        # real elements per work block (memory)
_GL_PANEL = np.polynomial.legendre.leggauss(PANEL_NODES)   # (nodes, weights) on [-1, 1]


def lewis_phi(u, v, tau, kappa, theta, xi, rho):
    """Characteristic kernel phi_Y(u - i/2) for real u, with Y = ln(S_T / F).

    This is Gao & Hyndman's psi_2 at the complex argument p = u - i/2 with
    the interest-rate term removed (the log-increment is centred on the
    forward F). Same closed form as `heston_psi`, specialised so that every
    quantity is a function of the real variable u only.

    Args:
        u: real frequency array, broadcastable with the state arrays.
        v, tau, kappa, theta, xi, rho: variance, maturity (years) and Heston
            parameters, broadcastable with u.

    Returns:
        complex array of the broadcast shape.
    """
    a = kappa * theta
    xi2 = xi ** 2
    # lam = kappa - i*xi*rho*p at p = u - i/2 (b = kappa for measure 2).
    lam = kappa - 0.5 * xi * rho - 1j * xi * rho * u
    # Argument of the square root at p = u - i/2: xi^2 (u^2 + 1/4) + lam^2.
    gamma = np.sqrt(xi2 * (u ** 2 + 0.25) + lam ** 2)
    zeta = 2.0 * gamma / (gamma + lam + (gamma - lam) * np.exp(-gamma * tau))
    return np.exp(
        (gamma + lam) / xi2 * (1.0 - zeta) * v
        - (gamma - lam) / xi2 * a * tau
        + (2.0 * a / xi2) * np.log(zeta)
    )


def _lewis_pmax(v, tau, kappa, theta, xi, rho):
    """Per-state truncation point from the probed decay of |phi|/(u^2+1/4).

    Same idea as `_p_max`: find the last log-spaced probe u where the Lewis
    integrand envelope is still above LEWIS_TOL and cut 1.5x past the next
    probe. All inputs are (N,) arrays; returns (N,) in [LEWIS_P_FLOOR,
    LEWIS_P_CAP].
    """
    u = LEWIS_PROBE[None, :]                                # (1, 48)
    with np.errstate(all="ignore"):
        # State arrays (N,) -> (N, 1) so they broadcast with u into (N, 48).
        phi = lewis_phi(u, v[:, None], tau[:, None], kappa[:, None], theta[:, None], xi[:, None], rho[:, None])
        significant = np.abs(phi) / (u ** 2 + 0.25) > LEWIS_TOL      # NaN -> False
    n = len(LEWIS_PROBE)
    # Last significant probe index, found by scanning the reversed axis.
    last = n - 1 - np.argmax(significant[:, ::-1], axis=1)
    p_max = 1.5 * LEWIS_PROBE[np.minimum(last + 1, n - 1)]
    p_max = np.where(significant.any(axis=1), p_max, LEWIS_P_FLOOR)
    return np.clip(p_max, LEWIS_P_FLOOR, LEWIS_P_CAP)


def _panel_nodes(p_max, n_panels):
    """Quadratically graded panels on [0, p_max]; returns nodes, weights (N, n_panels*32).

    Panel edges are p_max * (i / n_panels)^2, so panels are narrow near u = 0
    (where the kernel varies fastest) and wide in the tail. A 32-node
    Gauss-Legendre rule is applied inside each panel.

    Args:
        p_max: (N,) upper integration limit per state.
        n_panels: number of panels (same for all states in the call).

    Returns:
        (nodes, weights), each (N, n_panels * PANEL_NODES); the weights already
        include the panel half-width, so sum(w * f(nodes)) approximates the integral.
    """
    # edges: (N, n_panels + 1), monotone from 0 to p_max.
    edges = p_max[:, None] * ((np.arange(n_panels + 1) / n_panels) ** 2)[None, :]
    lo, hi = edges[:, :-1], edges[:, 1:]
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)       # panel centre and half-width, (N, n_panels)
    x, w = _GL_PANEL
    n = len(p_max)
    # Affine map [-1, 1] -> [lo, hi] per panel; (N, n_panels, 32) flattened to (N, n_panels*32).
    return (mid[:, :, None] + half[:, :, None] * x).reshape(n, -1), (half[:, :, None] * w).reshape(n, -1)


def lewis_call_states(v, tau, k, kappa, theta, xi, rho):
    """
    Normalised forward-moneyness calls for N states sharing strikes per state.

    v, tau, kappa, theta, xi, rho : (N,) arrays. k : (N, J) log(K/F).
    Returns (c, tier, unresolved): c is (N, J) with C/S; tier is the
    resolution tier used per state; unresolved marks states whose
    oscillation requirement exceeded the largest tier (their prices are
    truncated, not converged, and should be treated as invalid).

    Maths: C/S = 1 - exp(k/2)/pi * int_0^inf Re[exp(-i u k) phi(u)] / (u^2+1/4) du.
    The kernel phi is computed once per state and reused for all J strikes.
    Re[exp(-iuk) phi] = cos(uk) Re(phi) + sin(uk) Im(phi), which is what the
    integrand below evaluates. States are grouped by the number of panels
    they need (tiers) so that easy states are not priced with the finest grid.
    """
    v, tau, kappa, theta, xi, rho = (np.asarray(z, dtype=np.float64) for z in (v, tau, kappa, theta, xi, rho))
    k = np.asarray(k, dtype=np.float64)
    if np.any(v < 0) or np.any(tau <= 0) or np.any(xi <= 0) or np.any(np.abs(rho) >= 1):
        raise ValueError("Need v >= 0, tau > 0, xi > 0 and |rho| < 1.")

    p_max = _lewis_pmax(v, tau, kappa, theta, xi, rho)
    k_max = np.maximum(np.abs(k).max(axis=1), 1e-3)         # largest |k| per state; 1e-3 avoids zero
    # Panels needed so that |k| * panel half-width stays below OSC_PER_PANEL radians
    # (resolves the cos/sin oscillation); then pick the smallest sufficient tier.
    need = np.ceil(k_max * p_max / OSC_PER_PANEL)
    tier = np.searchsorted(TIER_PANELS, need, side="left")
    unresolved = tier >= len(TIER_PANELS)                   # even the finest tier is not enough
    tier = np.minimum(tier, len(TIER_PANELS) - 1)

    out = np.empty(k.shape)
    for t, n_panels in enumerate(TIER_PANELS):
        idx = np.nonzero(tier == t)[0]
        if idx.size == 0:
            continue
        # Cap the (n, J, nodes) work array at about _MAX_BLOCK_ELEMS elements.
        chunk = max(1, _MAX_BLOCK_ELEMS // (k.shape[1] * n_panels * PANEL_NODES))
        for lo in range(0, idx.size, chunk):
            sel = idx[lo:lo + chunk]
            u, wt = _panel_nodes(p_max[sel], n_panels)       # (n, nodes) each
            with np.errstate(all="ignore"):
                phi = lewis_phi(u, v[sel, None], tau[sel, None], kappa[sel, None], theta[sel, None], xi[sel, None], rho[sel, None])
            uk = u[:, None, :] * k[sel][:, :, None]                      # (n, J, nodes)
            integrand = (np.cos(uk) * phi.real[:, None, :] + np.sin(uk) * phi.imag[:, None, :]) / (u ** 2 + 0.25)[:, None, :]
            out[sel] = 1.0 - np.exp(0.5 * k[sel]) / np.pi * np.sum(integrand * wt[:, None, :], axis=-1)
    return out, tier, unresolved


def heston_call_surface(v, tau, k, kappa, theta, xi, rho):
    """
    Normalised calls C/S on a (date x maturity x strike) grid for ONE parameter set.

    v : (D,) variance per date.  tau : (M,) maturities.  k : (M, J) log(K/F).
    Returns (c, tier, unresolved) with shapes (D, M, J), (D, M), (D, M).

    Every (date, maturity) pair is one state; the D*M states are flattened,
    priced together by `lewis_call_states` and reshaped back. The Heston
    parameters are scalars, repeated for every state.
    """
    v = np.asarray(v, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    D, M, J = len(v), len(tau), k.shape[1]
    n = D * M
    full = lambda x: np.full(n, float(x))       # scalar parameter -> (n,) array
    # Flat state order is date-major: v repeats each date M times, while tau and
    # the strike rows k cycle through the M maturities for every date.
    c, tier, unresolved = lewis_call_states(
        np.repeat(v, M), np.tile(tau, D), np.tile(k, (D, 1)), full(kappa), full(theta), full(xi), full(rho)
    )
    return c.reshape(D, M, J), tier.reshape(D, M), unresolved.reshape(D, M)


def lewis_call(S, K, v, tau, kappa, theta, xi, rho, r: float = 0.0):
    """Scalar-friendly convenience wrapper: one price per broadcast (S, K, v, tau).

    S, K, v, tau are broadcast together (any shape); kappa, theta, xi, rho, r
    are scalars. Returns un-normalised call prices of the broadcast shape.
    """
    S, K, v, tau = np.broadcast_arrays(*(np.asarray(z, dtype=np.float64) for z in (S, K, v, tau)))
    shape = S.shape
    # Log-moneyness relative to the forward: k = ln(K / F) with F = S exp(r tau).
    k = (np.log(K / S) - r * tau).reshape(-1, 1)            # one strike per state
    n = k.shape[0]
    full = lambda x: np.full(n, float(x))
    c, _, _ = lewis_call_states(v.reshape(-1), tau.reshape(-1), k, full(kappa), full(theta), full(xi), full(rho))
    return (S.reshape(-1) * c[:, 0]).reshape(shape)


# Smoke tests: run `python -m one_asset_model.legacy.data_generation_options`
# to compare the v1 pricer with published values.
if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Smoke test 1: Gao & Hyndman Table 4.1.
    #   S=100, r=0.03, v=0.1, rho=-0.8, kappa=3, theta=0.1, xi=0.25, T=1,
    #   Lambda=1  =>  kappa_bar = kappa + xi*Lambda = 3.25,
    #                 theta_bar = kappa*theta/kappa_bar.
    #   Expected calls for K = 80, 100, 120:
    #     25.77840   13.45893   5.97889
    # ------------------------------------------------------------------
    S0, v0, T, r0 = 100.0, 0.1, 1.0, 0.03
    kappa, theta, xi, rho, Lambda = 3.0, 0.1, 0.25, -0.8, 1.0
    kappa_bar = kappa + xi * Lambda
    theta_bar = kappa * theta / kappa_bar

    Ks = np.array([80.0, 100.0, 120.0])
    expected = np.array([25.77840, 13.45893, 5.97889])

    calls = heston_call(S0, v0, T, Ks, kappa_bar, theta_bar, xi, rho, r0)
    calls_2x = heston_call(S0, v0, T, Ks, kappa_bar, theta_bar, xi, rho, r0, n_nodes=2 * N_QUAD_NODES)

    print("Table 4.1 reproduction")
    print(f"{'K':>6} {'ours':>12} {'paper':>12} {'abs err':>10} {'node-doubling diff':>20}")
    for K, c, c2, e in zip(Ks, calls, calls_2x, expected):
        print(f"{K:>6.0f} {c:>12.5f} {e:>12.5f} {abs(c - e):>10.2e} {abs(c - c2):>20.2e}")

    # ------------------------------------------------------------------
    # Smoke test 2: put-call parity at every strike.
    # ------------------------------------------------------------------
    puts = heston_put(S0, v0, T, Ks, kappa_bar, theta_bar, xi, rho, r0)
    parity_gap = calls - puts - (S0 - Ks * np.exp(-r0 * T))
    print("\nput-call parity max |gap|:", np.max(np.abs(parity_gap)))

    # ------------------------------------------------------------------
    # Smoke test 3: batch over a 2-D state grid, as the surface panel will.
    # ------------------------------------------------------------------
    tau_grid = np.array([0.05, 0.25, 1.0, 2.0])[:, None]
    K_grid = np.array([80.0, 90.0, 100.0, 110.0, 120.0])[None, :]
    grid = heston_call(S0, v0, tau_grid, K_grid, kappa_bar, theta_bar, xi, rho, r0)
    print("\n(tau x K) call grid, shape", grid.shape)
    print(np.array2string(grid, precision=4, suppress_small=True))
