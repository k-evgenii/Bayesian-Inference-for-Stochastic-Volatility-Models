"""Synthetic data generation for the Heston model: prior, grids, path simulation.

Pipeline position: first step. This module draws Heston parameters from the
truncated prior and simulates the underlying (S_t, v_t) paths with a
full-truncation Euler-Maruyama scheme under the risk-neutral measure:

    dS = drift * S dt + sqrt(v) * S dW_S
    dv = kappa (theta - v) dt + xi sqrt(v) dW_v,    corr(dW_S, dW_v) = rho

It does not price options (see `data_generation_options`); `dataset` combines
the two.

Main contents:
    PARAM_NAMES, PARAM_RANGES, LOG_PARAMS: parameter order and prior bounds.
    MATURITIES, Z_GRID: option grid (6 maturities x 7 standardised strikes).
    make_prior_spec, sample_parameters: prior (truncated Gaussian in phi-space).
    make_strike_grid: strikes K / S_0 on the (maturity, z) grid.
    make_euler_grid, correlated_increments, und_and_var_step,
    euler_maruyama_sim: the simulator.
"""

from dataclasses import dataclass
import numpy as np

# ======================================================================
# Heston parameter definitions
# ======================================================================
# Parameter order and prior bounds
PARAM_NAMES = [
    "v_0",
    "kappa",
    "theta",
    "xi",
    "rho"
]


PARAM_RANGES = {
    "v_0":   (0.05, 0.50),
    "kappa": (0.05, 5.00),
    "theta": (0.01, 0.50),
    "xi":    (0.05, 1.50),
    "rho":   (-0.95, 0.10),
}


# Positive parameters that get a log transform in the prior (rho does not).
LOG_PARAMS = [
    "v_0",
    "kappa",
    "theta",
    "xi",
]

TRADING_DAYS = 252
STEPS_PER_DAY = 4                                   # Euler sub-steps per trading day
STEPS_PER_YEAR = TRADING_DAYS * STEPS_PER_DAY       # 1008 => dt = 1/1008 years
RESIDUAL_DECAY = 0.45                               # currently unused in this module


# ======================================================================
# defining the maturity grid
# ======================================================================
# Option maturities tau in years (about 2.5 weeks to 2 years).
MATURITIES = np.array([
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
    2.00,
], dtype=float)


# Standardised moneyness z: strike = forward * exp(z * sigma_ref * sqrt(tau)),
# i.e. z counts "reference standard deviations" of the log-price over tau.
Z_GRID = np.array([
    -2.0,
    -1.25,
    -0.5,
     0.0,
     0.5,
     1.25,
     2.0,
], dtype=float)



#Writing options as a dataclass for reusability <-> currently unused
# Prior container
#dataclass(frozen=True)
#lass MarketConfig:
#   n_assets: int
#   horizon: float          # years
#   steps_per_year: int = STEPS_PER_YEAR
#   S_0: float = 1.0
#   r: float = 0.0
#   residual_decay: float = RESIDUAL_DECAY
#

#Functions
# ======================================================================
# prior specification
# ======================================================================
def make_prior_spec(
    ranges: dict[str, tuple[float, float]] = PARAM_RANGES,
    log_params: list[str] = LOG_PARAMS,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct prior specifications from physical parameter bounds.

    Args:
        ranges: parameter name -> (lo, hi) in physical units; dict order
            fixes the row order of the outputs (v_0, kappa, theta, xi, rho).
        log_params: names whose bounds are log-transformed before use.

    Returns:
        transformed_bounds: (5, 2) array of (lo, hi) in phi-space (log for
            the positive parameters, unchanged for rho).
        norm_params: (5, 2) array of (mu, sigma) of the Gaussian in phi-space.

    Positive parameters
    -------------------

    For

        V in {v_0, kappa, theta, xi},

    define

        phi = log(V).

    We want the supplied parameter range

        [lo, hi]

    to correspond exactly to one standard deviation around the
    Gaussian mean in phi-space:

        log(lo) = mu - sigma
        log(hi) = mu + sigma

    Solving these two equations gives

        mu = [log(lo) + log(hi)] / 2

    and

        sigma = [log(hi) - log(lo)] / 2.


    rho
    ---

    rho is not transformed:

        phi_rho = rho.

    Therefore

        lo = mu - sigma
        hi = mu + sigma,

    giving

        mu = (lo + hi) / 2

        sigma = (hi - lo) / 2.


    Returns
    -------
    (transformed_bounds, norm_params) : tuple of two (5, 2) float arrays,
        as described under Args above. Row i belongs to the i-th key of
        `ranges`; column 0 is lo / mu and column 1 is hi / sigma. (An earlier
        version returned a dict with mu, sigma, transform, lower, upper per
        parameter; that is no longer the case.)
    """

    names = list(ranges)
    
    #replacing the loop with vectorisation since nothing changes
    #the view is (1,5) matrix [True, True, True, True, False]
    log_bool_mask = np.array([name in log_params for name in names])

    #making the bounds into array
    #(5,2) : one (lo, hi) row per parameter
    bounds = np.array(
        [ranges[name] for name in names],
        dtype=float,
    )
    #Applying bool mask to select which params should be log transformed
    transformed_bounds = bounds.copy()
    transformed_bounds[log_bool_mask, :] = np.log(transformed_bounds[log_bool_mask, :])

    lo = transformed_bounds[:, 0]
    hi  = transformed_bounds[:, 1]

    # lo/hi sit at mu -/+ sigma, so solve the two equations for mu and sigma.
    mu = (lo + hi) / 2
    sigma = (hi - lo) / 2

    norm_params = np.empty(
        (len(names), 2),
        dtype = np.float64
    ) 
    
    norm_params[:, 0] = mu
    norm_params[:, 1] = sigma


    return transformed_bounds, norm_params


def make_strike_grid(
    maturities: np.ndarray,
    z_grid: np.ndarray,
    norm_params: np.ndarray | None = None,
    S_0: np.float64 = np.float64(1.0),
    drift: np.float64 = np.float64(0.0),
)-> np.ndarray:
    """Strike grid K on the (maturity x z) grid, for a fixed spot.

    Formula: K[m, j] = S_0 * exp(drift * T_m) * exp(z_j * sigma_ref * sqrt(T_m)),
    i.e. the forward price times a lognormal-style moneyness factor, where
    sigma_ref = sqrt(v_0 prior centre) is a fixed reference volatility.

    Args:
        maturities: (M,) maturities in years.
        z_grid: (J,) standardised moneyness values.
        norm_params: (5, 2) prior (mu, sigma) from `make_prior_spec`; only
            the v_0 mean is used. Defaults to the project prior.
        S_0: spot the strikes are scaled by (1.0 gives the ratio K / S_0).
        drift: risk-free rate r (forward = S_0 * exp(r * T)).

    Returns:
        (M, J) array of strikes.
    """
    if norm_params is None:
        norm_params = make_prior_spec()[1]


    # mu of v_0 is in log space, so exp() gives the geometric centre of the v_0 range.
    v0_centre = np.exp(norm_params[0,0])
    sigma_ref = np.sqrt(v0_centre)              # reference vol = sqrt(variance)


    T = maturities[:, None]                             #shape (6,1)
    z = z_grid[None, :]                                 #shape (1,7)

    K_centre = S_0 * np.exp(drift * T)                  # (6, 1)
    exponent = np.sqrt(T) * z * sigma_ref               # (6, 7) 
    K = K_centre * np.exp(exponent)

    return K



# ======================================================================
# Euler-Maruyama time grid
# ======================================================================
def make_euler_grid(
    horizon: float,
    steps_per_year: int = STEPS_PER_YEAR,
) -> tuple[np.ndarray, float]:
    """
    Construct the Euler-Maruyama time grid.

    Args:
        horizon: total simulated time in years; horizon * steps_per_year must
            be a whole number (else ValueError).
        steps_per_year: Euler steps per year (default 1008).

    Returns
    -------
    time_grid:
        Times from 0 to the horizon, shape (n_steps + 1,).

    dt:
        Euler time-step size in years.
    """

    dt = 1.0 / steps_per_year

    n_steps_float = horizon * steps_per_year
    n_steps = int(round(n_steps_float))
    # Tolerance absorbs floating-point error such as 0.25 * 1008 = 252.00000000000003.
    if abs(n_steps_float - n_steps) > 1e-8:
        raise ValueError("horizon is not a whole number of steps")

    time_grid = (
        np.arange(n_steps + 1) * dt
    )

    return (
        time_grid,
        dt,
    )


# ======================================================================
# Generate correlated Brownian increments
# ======================================================================

def correlated_increments(
    n_paths: int,
    dt: float,
    rho: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate correlated Brownian increments for one time step.

    Each simulated path receives a price increment and a variance
    increment. Different paths use independent random draws.(and each row in the tuple represents differnt path)

    Parameters
    ----------
    n_paths : int
        Number of paths simulated simultaneously. Must be positive.

    dt : float
        Time-step length in years. Must be positive

    rho : float
        Correlation between the price and variance increments.
        Mathematically valid between [-1, 1].
        This project's prior restricts sampling to [-0.95, 0.10].

    rng : np.random.Generator
        NumPy random-number generator used to produce the draws.
        Create it outside this function and reuse it across time steps.

    Returns
    -------
    dW_S : np.ndarray
        Brownian increments driving log-price, shape (n_paths,).
        Each increment has mean zero and variance dt.

    dW_v : np.ndarray
        Brownian increments driving variance, shape (n_paths,).
        Each increment has mean zero and variance dt.
        Its correlation with the corresponding dW_S increment is rho.

    Notes
    -----
    The stated moments and correlation describe the distribution.
    A finite sample will only approximate them.
    """
    # Two independent standard normals per path: column 0 drives S, column 1 is
    # the independent part of the variance shock.
    z = rng.standard_normal((n_paths, 2))   #n x 2

    sqrt_dt = np.sqrt(dt)

    dW_S = sqrt_dt * z[:, 0]    #n x 1  (shape is really (n_paths,))

    #make sure that rho is between -1 and 1.
    if not np.all((rho >= -1.0) & (rho <= 1.0)):
        raise ValueError("Every rho value must be between -1 and 1.")

    # Cholesky mixing: dW_v = sqrt(dt) * (rho z0 + sqrt(1 - rho^2) z1) has variance dt
    # and covariance rho*dt with dW_S. rho may be a scalar or an (n_paths,) array.
    dW_v = sqrt_dt * (
        rho * z[:, 0]
        + np.sqrt(1.0 - rho ** 2) * z[:, 1]
    )                           # n x 1

    return dW_S, dW_v


# ======================================================================
# Underlying(S_t) and variance(v_t) step function
# ======================================================================
def und_and_var_step(
    x: np.ndarray,
    v: np.ndarray,
    kappa: np.ndarray,
    theta: np.ndarray,
    xi: np.ndarray,
    drift: float,
    dt: float,
    dW_S: np.ndarray,
    dW_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advance all Heston paths by one full-truncation Euler step.

    Parameters
    ----------
    x : np.ndarray
        Current log-prices, shape (n_paths,): x = log(S).
    v : np.ndarray
        Current raw numerical variance states, shape (n_paths,).
        These may become negative under the discretisation.
    kappa : np.ndarray
        Mean-reversion speeds, shape (n_paths,).
    theta : np.ndarray
        Long-run variance levels, shape (n_paths,).
    xi : np.ndarray
        Volatility-of-variance coefficients, shape (n_paths,).
    drift : float
        Shared underlying-price drift.
        For risk-neutral pricing, use interest rate minus dividend yield.
    dt : float
        Time-step length, using the same time units as the parameters.
    dW_S : np.ndarray
        Price Brownian increments, shape (n_paths,).
        Already include the sqrt(dt) scaling.
    dW_v : np.ndarray
        Variance Brownian increments, shape (n_paths,).
        Already include the sqrt(dt) scaling.

    Returns
    -------
    x_next : np.ndarray
        Updated log-prices, shape (n_paths,).
    v_next : np.ndarray
        Updated raw numerical variance states, shape (n_paths,).
    """
    # Use nonnegative variance in both drift and diffusion coefficients.
    v_positive = np.maximum(v, 0.0)

    # Convert effective variance into volatility.
    sqrt_v = np.sqrt(v_positive)

    # Update log-price using the current variance and price increment.
    x_next = (
        x
        + (drift - 0.5 * v_positive) * dt
        + sqrt_v * dW_S
    )

    # Update variance using that SAME current variance.
    # Retain raw v in the first term: this is full-truncation Euler.
    v_next = (
        v
        + kappa * (theta - v_positive) * dt
        + xi * sqrt_v * dW_v
    )

    return x_next, v_next


def sample_parameters(
    n_samples: int,
    rng: np.random.Generator,
    ranges: dict[str, tuple[float, float]] = PARAM_RANGES,
) -> np.ndarray:
    """
    Draw independent Heston parameter vectors from the truncated prior.

    Returns
    -------
    parameters : np.ndarray
        Shape (n_samples, 5), columns v_0, kappa, theta, xi, rho,
        in physical units. Each row stays fixed along its simulated path.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")

    _, norm_params = make_prior_spec(ranges)
    names = list(ranges)
    log_mask = np.array([name in LOG_PARAMS for name in names])

    # Truncated normal at +/- 1 sigma via rejection, not clipping:
    # clipping would pile artificial mass on the bounds.
    z = rng.standard_normal((n_samples, len(names)))        # (n_samples, 5) standard normals
    rejected = np.abs(z) > 1.0
    while np.any(rejected):
        # Redraw only the rejected entries until all lie in [-1, 1].
        z[rejected] = rng.standard_normal(np.count_nonzero(rejected))
        rejected = np.abs(z) > 1.0

    # phi = mu + sigma * z, with |z| <= 1, so phi lies inside the (transformed) bounds.
    phi = norm_params[:, 0] + norm_params[:, 1] * z
    parameters = phi.copy()
    parameters[:, log_mask] = np.exp(parameters[:, log_mask])   # back to physical units

    return parameters


def euler_maruyama_sim(
    parameters: np.ndarray,
    time_grid: np.ndarray, 
    rng: np.random.Generator, 
    S_0: float  = 1.0, 
    drift: float  = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate full Heston paths with full-truncation Euler-Maruyama.

    Every row of `parameters` is an independent economy with its own
    (v_0, kappa, theta, xi, rho); all rows advance together, vectorised
    over paths, one time step per loop iteration.

    Args:
        parameters: (n_paths, 5) physical parameters, columns v_0, kappa,
            theta, xi, rho. v_0, kappa, theta, xi must be >= 0, |rho| <= 1.
        time_grid: (n_times,) increasing times in years, starting at 0 with
            uniform steps (see `make_euler_grid`).
        rng: NumPy generator; the only source of randomness.
        S_0: initial spot, the same for all paths.
        drift: risk-neutral drift of the price (r - q).

    Returns:
        prices: (n_paths, n_times) spot S_t, prices[:, 0] = S_0.
        variances: (n_paths, n_times) variance v_t, floored at 0 when stored.

    Raises:
        ValueError: on malformed parameters or time grid.
        FloatingPointError: if any price or variance is non-finite or a
            price is non-positive.
    """
    # --------------------------------------------------------------
    # Validate assumptions prior to the run
    # --------------------------------------------------------------
    if parameters.ndim != 2 or parameters.shape[1] != 5 or parameters.shape[0] == 0:
        raise ValueError("parameters must have shape (n_paths, 5).")
    if not np.all(np.isfinite(parameters)):
        raise ValueError("parameters must be finite.")
    if np.any(parameters[:, :4] < 0):
        raise ValueError("v_0, kappa, theta, xi must be non-negative.")
    if np.any(np.abs(parameters[:, 4]) > 1):
        raise ValueError("rho must be in [-1, 1].")

    if time_grid.ndim != 1 or len(time_grid) < 2 or time_grid[0] != 0:
        raise ValueError("time_grid must start at 0 with at least 2 points.")
    steps = np.diff(time_grid)
    if np.any(steps <= 0) or not np.allclose(steps, steps[0]):
        raise ValueError("time_grid must have uniform positive steps.")

    # --------------------------------------------------------------
    # Initial state (the stored copy of v_0 must not be modified in place)
    # --------------------------------------------------------------
    n_paths = parameters.shape[0]
    v_0, kappa, theta, xi, rho = parameters.T       # each (n_paths,)

    x = np.full(n_paths, np.log(S_0))               # simulate in log-price x = ln S
    v = v_0.copy()

    # --------------------------------------------------------------
    # Storage: full paths
    # --------------------------------------------------------------
    n_times = len(time_grid)
    prices = np.empty((n_paths, n_times))
    variances = np.empty((n_paths, n_times))
    prices[:, 0] = S_0
    variances[:, 0] = v_0
    
    # --------------------------------------------------------------
    # Euler-Maruyama simulation
    # --------------------------------------------------------------
    dt = steps[0]
    for step in range(1, n_times):
        dW_S, dW_v = correlated_increments(n_paths, dt, rho, rng)
        x, v = und_and_var_step(x, v, kappa, theta, xi, drift, dt, dW_S, dW_v)
        prices[:, step] = np.exp(x)
        variances[:, step] = np.maximum(v, 0.0)   # store the floored variance; keep raw v as state




    # Final sanity check: catches overflow/NaN from extreme parameters.
    if (
        not np.all(np.isfinite(prices))
        or np.any(prices <= 0)
        or not np.all(np.isfinite(variances))
    ):
        raise FloatingPointError(
            "Simulation produced invalid prices or variances; check parameters."
        )

    return prices, variances





if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Smoke test and usage guide for this module.
    #
    # This is the call sequence another script should follow to go from
    # "nothing" to a batch of simulated single-asset Heston paths:
    #
    #   1. Own one np.random.Generator per run and thread it through
    #      every call below. Do not create a generator inside a loop,
    #      and do not rely on a module-level default: this module has
    #      none, by design, so results are reproducible from one seed.
    #   2. make_euler_grid(horizon, steps_per_year) builds the time axis.
    #      horizon must be a whole number of steps at that resolution;
    #      it raises ValueError otherwise rather than silently rounding.
    #   3. sample_parameters(n_samples, rng) draws one Heston parameter
    #      vector (v_0, kappa, theta, xi, rho) per sample from the
    #      truncated prior in PARAM_RANGES. One row = one independent
    #      economy; it stays fixed for that economy's whole path.
    #   4. euler_maruyama_sim(parameters, time_grid, rng, S_0, drift)
    #      advances every sample's (S_t, v_t) together, one path each,
    #      and returns the FULL history, not just maturity slices.
    #
    # Nothing here prices options. Pricing reads S_t, v_t off these
    # paths and is a separate module (Step 2 of the plan).
    # ------------------------------------------------------------------

    rng = np.random.default_rng(seed=42)

    n_samples = 4
    horizon = 0.25          # years; must align with steps_per_year below
    steps_per_year = 252    # => 63 steps over this horizon

    time_grid, dt = make_euler_grid(horizon, steps_per_year)
    parameters = sample_parameters(n_samples, rng)
    prices, variances = euler_maruyama_sim(parameters, time_grid, rng)

    print("PARAM_NAMES:", PARAM_NAMES)
    print("sampled parameters, shape", parameters.shape)
    print(parameters)

    print("\ntime_grid: 0 to", time_grid[-1], "years, dt =", dt)
    print("prices shape:", prices.shape, " variances shape:", variances.shape)

    # Sanity checks a reader can verify against Heston theory:
    #  - mean(S_T) should sit near S_0 for zero drift (martingale check).
    #  - for small horizon this won't be exact; it should not be wildly
    #    off, and should not be negative, NaN, or exploding.
    S_T = prices[:, -1]
    print("\nS_T across samples:", S_T)
    print("mean(S_T):", S_T.mean(), " (zero drift => should sit near S_0=1.0)")
    print("mean(v_T):", variances[:, -1].mean(), " (compare to each row's theta)")