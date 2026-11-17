"""Step B: simulate underlying paths, price option surfaces, write a dataset.

For every sampled Heston parameter row we simulate ONE underlying path, keep
the daily observations, and price a fixed grid of freshly issued European
calls on every observation date:

    surface[s, t, m, j] = C(t, S_t, v_t; K_{t,m,j}, tau_m) / S_t

with maturities tau_m in MATURITIES and strikes at forward moneyness
K / S_t = exp(r tau_m) * exp(z_j * sigma_ref * sqrt(tau_m)), z_j in Z_GRID.

Call prices are homogeneous of degree one in (S, K), so the normalised surface
depends only on (v_t, parameters, r) and not on S_t. S_t is stored separately.

A per-state boolean `valid` mask records whether all 42 prices of that state
satisfy the no-arbitrage bounds (bounds, monotone and convex in strike) and
were fully resolved by the quadrature. The Fourier pricer fails only for
strongly Feller-violated parameters with the variance near zero (Feller ratio
2*kappa*theta/xi^2 below about 0.1), so the prior is restricted by
`min_feller_ratio`. Invalid entries are kept and flagged, not repaired.

Two labellers price the same paths: "fourier" (exact Heston, noise-free) and
"mc" (nested Monte Carlo on the GPU, with its standard error stored). The
simulator and the labeller use separate random streams, so the same seed,
chunk size and Feller floor give identical (S_t, v_t) paths under both.
For "mc", `valid` only means the prices are finite.

Output directory layout (schema_version 1):

    parameters.npy   (n, 5)            f64   columns = PARAM_NAMES
    S_daily.npy      (n, n_obs)        f32   observed spot, S_0 at index 0
    v_daily.npy      (n, n_obs)        f32   latent variance (not observable)
    surface.npy      (n, n_obs, 6, 7)  f32   normalised call prices C / S_t
    surface_se.npy   (n, n_obs, 6, 7)  f32   Monte Carlo standard error (labeller "mc" only)
    valid.npy        (n, n_obs)        bool  no-arbitrage check per state
    time_obs.npy     (n_obs,)          f64   observation times in years
    strike_ratio.npy (6, 7)            f64   K / S_t on every date
    meta.json                                config, seeds, git commit, summary
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from one_asset_model.legacy.data_generation_options import heston_call_surface
from one_asset_model.legacy.data_generation_underlying import (
    MATURITIES,
    PARAM_NAMES,
    PARAM_RANGES,
    STEPS_PER_DAY,
    STEPS_PER_YEAR,
    Z_GRID,
    euler_maruyama_sim,
    make_euler_grid,
    make_strike_grid,
    sample_parameters,
)

SCHEMA_VERSION = 1
VALID_TOL = 1e-6          # no-arbitrage slack when flagging a state valid


@dataclass(frozen=True)
class DatasetConfig:
    """Everything that defines a dataset run; stored verbatim in meta.json.

    Fields (units in brackets):
        n_samples: number of simulated economies (one parameter row each).
        horizon: simulated history [years]; must be a whole number of
            observation intervals.
        steps_per_year: Euler steps per year of the simulator.
        steps_per_obs: Euler steps between two observation dates (4 => daily).
        S_0: initial spot.
        r: risk-free rate [1/year], used as simulator drift and in pricing.
        min_feller_ratio: prior draws with 2*kappa*theta/xi^2 below this are rejected.
        seed: root seed; each chunk gets an independent child stream.
        chunk_size: samples per worker task (also the unit of reproducibility).
        labeller: "fourier" (exact) or "mc" (nested Monte Carlo on GPU).
        mc_paths: nested paths per date (even; "mc" only).
        mc_steps_per_year: Euler resolution of the nested paths ("mc" only).
    """

    n_samples: int
    horizon: float = 3.0                  # years of simulated history
    steps_per_year: int = STEPS_PER_YEAR
    steps_per_obs: int = STEPS_PER_DAY    # Euler steps per observation date
    S_0: float = 1.0
    r: float = 0.0                        # risk-free rate = simulator drift
    min_feller_ratio: float = 0.1         # reject prior draws with 2*kappa*theta/xi^2 below this
    seed: int = 0
    chunk_size: int = 40                  # samples per worker task
    labeller: str = "fourier"             # "fourier" or "mc"
    mc_paths: int = 2048                  # nested paths per date (labeller "mc")
    mc_steps_per_year: int = 252          # nested Euler resolution (labeller "mc")


# ======================================================================
# Parameters
# ======================================================================
def feller_ratio(parameters: np.ndarray) -> np.ndarray:
    """Feller ratio 2 * kappa * theta / xi^2, per row. >= 1 keeps the variance above zero.

    Args:
        parameters: (n, 5) array, columns v_0, kappa, theta, xi, rho.

    Returns:
        (n,) array of ratios.
    """
    # Columns: 1 = kappa, 2 = theta, 3 = xi.
    return 2.0 * parameters[:, 1] * parameters[:, 2] / parameters[:, 3] ** 2


def sample_parameters_min_feller(n_samples: int, rng: np.random.Generator, min_ratio: float) -> np.ndarray:
    """
    Prior draws restricted to Feller ratio >= min_ratio, by rejection.

    min_ratio <= 0 is the unrestricted prior and min_ratio = 1 is strict
    Feller. The restriction is a hard indicator multiplied into the prior, so
    any likelihood-based baseline must apply the same constraint.

    Returns an (n_samples, 5) array in physical units.
    """
    if min_ratio <= 0.0:
        return sample_parameters(n_samples, rng, PARAM_RANGES)
    kept = np.empty((0, len(PARAM_NAMES)))
    while len(kept) < n_samples:
        # Oversample (2x the shortfall + 16) so one round usually suffices.
        cand = sample_parameters(2 * (n_samples - len(kept)) + 16, rng, PARAM_RANGES)
        kept = np.vstack([kept, cand[feller_ratio(cand) >= min_ratio]])
    return kept[:n_samples]


# ======================================================================
# Surface pricing
# ======================================================================
def strike_ratio(r: float) -> np.ndarray:
    """K / S_t for the fixed (maturity x moneyness) grid, shape (6, 7).

    Strikes are forward-moneyness quantiles: S_0 = 1 makes the output a ratio,
    and drift = r puts the grid centre at the forward exp(r * tau).
    """
    return make_strike_grid(MATURITIES, Z_GRID, S_0=1.0, drift=r)


def log_forward_moneyness(r: float) -> np.ndarray:
    """k = ln(K / F) with F = S exp(r tau), shape (6, 7). Equals z * sigma_ref * sqrt(tau)."""
    return np.log(strike_ratio(r)) - r * MATURITIES[:, None]


def price_surface(
    v_daily: np.ndarray,
    params_row: np.ndarray,
    r: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalised call surface C / S_t for one sample.

    v_daily : (n_obs,) variance on each observation date.
    params_row : (5,) = v_0, kappa, theta, xi, rho.
    Returns (surface, unresolved): surface is (n_obs, n_maturities, n_strikes)
    float64; unresolved is (n_obs, n_maturities) bool, True where the
    quadrature could not be resolved and the prices must not be trusted.
    The sample's v_0 is not needed: the variance on every date comes from
    v_daily. The tier array returned by the pricer is dropped.
    """
    _, kappa, theta, xi, rho = params_row
    surface, _, unresolved = heston_call_surface(
        v_daily, MATURITIES, log_forward_moneyness(r), kappa, theta, xi, rho
    )
    return surface, unresolved


def arbitrage_violation(surface: np.ndarray, r: float) -> np.ndarray:
    """
    Largest static-arbitrage breach per state, shape surface.shape[:-2].

    Checks the bounds max(1 - K e^{-r tau}/S, 0) <= C/S <= 1, that price falls
    as strike rises, and that price is convex in strike (butterflies >= 0).
    NaN or infinite prices count as an infinite breach.

    Args:
        surface: (..., 6, 7) normalised prices C / S (leading axes arbitrary).
        r: risk-free rate used to build the strike grid.

    Returns:
        Array of shape surface.shape[:-2]; 0 means no breach, otherwise the
        size of the worst violation in C/S units.
    """
    k = log_forward_moneyness(r)
    K = np.exp(k)                                  # K / F, shape (6, 7)
    # Normalised by S, with F = S e^{r tau}: C/S >= max(1 - K/F, 0) and C/S <= 1.
    lower = np.maximum(1.0 - K, 0.0)
    # Positive part of each breach, then the worst over the (maturity, strike) grid.
    bounds = np.maximum(np.maximum(lower - surface, surface - 1.0), 0.0).max(axis=(-1, -2))
    # Price must fall with strike: any positive step along the strike axis is a breach.
    mono = np.maximum(np.diff(surface, axis=-1), 0.0).max(axis=(-1, -2))
    # Convexity: each interior price must not exceed the chord through its neighbours
    # (non-uniform strike spacing dK, so the chord is a weighted average).
    dK = np.diff(K, axis=-1)                       # (6, 6) strike gaps
    chord = (surface[..., :-2] * dK[:, 1:] + surface[..., 2:] * dK[:, :-1]) / (dK[:, 1:] + dK[:, :-1])
    convex = np.maximum(surface[..., 1:-1] - chord, 0.0).max(axis=(-1, -2))
    worst = np.maximum.reduce([bounds, mono, convex])
    finite = np.isfinite(surface).all(axis=(-1, -2))
    return np.where(finite, worst, np.inf)


# ======================================================================
# Worker: one chunk of samples
# ======================================================================
def _simulate_and_price(task):
    """Worker: sample parameters, simulate paths and price surfaces for one chunk.

    Args:
        task: tuple (cfg, seed_seq, n): the DatasetConfig, a
            np.random.SeedSequence for this chunk, and the chunk size.

    Returns:
        (params, S_daily, v_daily, surface, valid, se) for the chunk:
        params (n, 5) float64; S_daily, v_daily (n, n_obs) float32;
        surface (n, n_obs, 6, 7) float32; valid (n, n_obs) bool;
        se like surface (float32) for the "mc" labeller, else None.
    """
    cfg, seed_seq, n = task
    rng = np.random.default_rng(seed_seq)

    params = sample_parameters_min_feller(n, rng, cfg.min_feller_ratio)

    time_grid, _ = make_euler_grid(cfg.horizon, cfg.steps_per_year)
    prices, variances = euler_maruyama_sim(params, time_grid, rng, S_0=cfg.S_0, drift=cfg.r)
    # Keep every steps_per_obs-th Euler point: the observation dates (daily).
    S_daily = prices[:, :: cfg.steps_per_obs]
    v_daily = variances[:, :: cfg.steps_per_obs]

    ratio = strike_ratio(cfg.r)
    # float64 working buffer (n, n_obs, 6, 7); cast to float32 only on return.
    surface = np.empty((n, v_daily.shape[1]) + ratio.shape)
    se = None
    if cfg.labeller == "mc":
        # Imported here so Fourier workers never load torch / CUDA.
        from one_asset_model.legacy.mc_pricer import default_device, make_generator, mc_price_surface

        # Separate torch stream seeded from the chunk's SeedSequence (reduced mod 2^62
        # to stay in a safe int range); it does not touch the numpy rng above.
        gen = make_generator(int(seed_seq.generate_state(1, dtype=np.uint64)[0] % (2 ** 62)), default_device())
        se = np.empty_like(surface)
        for i in range(n):
            surface[i], se[i] = mc_price_surface(
                v_daily[i], params[i], ratio, cfg.r, gen, cfg.mc_paths, cfg.mc_steps_per_year
            )
        valid = np.isfinite(surface).all(axis=(-1, -2))
        se = se.astype(np.float32)
    else:
        unresolved = np.zeros((n, v_daily.shape[1]), bool)
        for i in range(n):
            surface[i], un = price_surface(v_daily[i], params[i], cfg.r)
            unresolved[i] = un.any(axis=-1)
        # A state is valid if it is arbitrage-free (within VALID_TOL) AND fully
        # resolved by the quadrature for every maturity.
        valid = (arbitrage_violation(surface, cfg.r) <= VALID_TOL) & ~unresolved

    return params, S_daily.astype(np.float32), v_daily.astype(np.float32), surface.astype(np.float32), valid, se


# ======================================================================
# Dataset writer / reader
# ======================================================================
def _git_state() -> dict:
    """Current git commit hash and dirty flag, for provenance in meta.json.

    Returns {"commit": str, "dirty": bool}, or both None if git is unavailable.
    """
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def generate_dataset(cfg: DatasetConfig, out_dir: str | Path, n_workers: int = 1, verbose: bool = True) -> dict:
    """Simulate, price and write a dataset directory. Returns the summary dict.

    Samples are split into chunks of cfg.chunk_size; each chunk has its own
    child seed, so the result does not depend on n_workers. Arrays are
    written through memory-mapped .npy files to keep memory bounded.

    Args:
        cfg: run configuration.
        out_dir: output directory (created if missing).
        n_workers: processes for the Fourier labeller; must be 1 for "mc".
        verbose: print progress after each chunk.

    Returns:
        Summary statistics (valid fraction, Feller statistics, runtime), also
        stored in meta.json.

    Raises:
        ValueError: if the horizon is not a whole number of observation
            intervals, sizes are not positive, or the labeller/worker
            combination is not allowed.
    """
    n_steps_f = cfg.horizon * cfg.steps_per_year
    n_steps = int(round(n_steps_f))
    if abs(n_steps_f - n_steps) > 1e-8 or n_steps % cfg.steps_per_obs != 0:
        raise ValueError("horizon must be a whole number of observation intervals.")
    if cfg.n_samples < 1 or cfg.chunk_size < 1:
        raise ValueError("n_samples and chunk_size must be positive.")
    if cfg.labeller not in ("fourier", "mc"):
        raise ValueError('labeller must be "fourier" or "mc".')
    if cfg.labeller == "mc" and n_workers > 1:
        raise ValueError("The mc labeller drives the GPU from the main process; use n_workers=1.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_obs = n_steps // cfg.steps_per_obs + 1        # +1 for the initial date t = 0
    ratio = strike_ratio(cfg.r)
    grid_shape = ratio.shape                        # (6, 7)

    # Helper: create a writable memory-mapped .npy file inside `out`.
    mm = lambda name, dtype, shape: np.lib.format.open_memmap(out / name, mode="w+", dtype=dtype, shape=shape)
    parameters = mm("parameters.npy", np.float64, (cfg.n_samples, len(PARAM_NAMES)))
    S_daily = mm("S_daily.npy", np.float32, (cfg.n_samples, n_obs))
    v_daily = mm("v_daily.npy", np.float32, (cfg.n_samples, n_obs))
    surface = mm("surface.npy", np.float32, (cfg.n_samples, n_obs) + grid_shape)
    valid = mm("valid.npy", np.bool_, (cfg.n_samples, n_obs))
    surface_se = mm("surface_se.npy", np.float32, (cfg.n_samples, n_obs) + grid_shape) if cfg.labeller == "mc" else None

    # Chunk sizes: full chunks plus a smaller remainder; `starts` are the row offsets.
    sizes = [cfg.chunk_size] * (cfg.n_samples // cfg.chunk_size)
    if cfg.n_samples % cfg.chunk_size:
        sizes.append(cfg.n_samples % cfg.chunk_size)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    # One independent child seed per chunk => results independent of worker count.
    seeds = np.random.SeedSequence(cfg.seed).spawn(len(sizes))
    tasks = [(cfg, seeds[k], sizes[k]) for k in range(len(sizes))]

    def store(k, result):
        """Write the result of chunk k into rows starts[k]:starts[k+1] of the memmaps."""
        lo, hi = starts[k], starts[k + 1]
        parameters[lo:hi], S_daily[lo:hi], v_daily[lo:hi], surface[lo:hi], valid[lo:hi], se = result
        if surface_se is not None:
            surface_se[lo:hi] = se

    t0 = time.perf_counter()
    done = 0
    if n_workers <= 1:
        for k, task in enumerate(tasks):
            store(k, _simulate_and_price(task))
            done += sizes[k]
            if verbose:
                print(f"  {done}/{cfg.n_samples} samples  ({time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        # Chunks may finish in any order; store() uses the chunk index k to place them.
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_simulate_and_price, task): k for k, task in enumerate(tasks)}
            for fut in as_completed(futures):
                k = futures[fut]
                store(k, fut.result())
                done += sizes[k]
                if verbose:
                    print(f"  {done}/{cfg.n_samples} samples  ({time.perf_counter() - t0:.0f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    for arr in (parameters, S_daily, v_daily, surface, valid, surface_se):
        if arr is not None:
            arr.flush()                             # make sure memmaps are on disk

    # Observation times in years: index * (steps per obs) / (steps per year).
    np.save(out / "time_obs.npy", np.arange(n_obs) * cfg.steps_per_obs / cfg.steps_per_year)
    np.save(out / "strike_ratio.npy", ratio)

    ratio_f = feller_ratio(np.asarray(parameters))
    summary = {
        "n_samples": cfg.n_samples,
        "labeller": cfg.labeller,
        "n_obs": n_obs,
        "valid_state_fraction": float(np.mean(valid)),
        "samples_with_any_invalid_state": float(np.mean(~np.asarray(valid).all(axis=1))),
        "feller_violated_fraction": float(np.mean(ratio_f < 1.0)),
        "min_feller_ratio_observed": float(ratio_f.min()),
        "zero_variance_fraction": float(np.mean(np.asarray(v_daily) == 0.0)),
        "elapsed_seconds": elapsed,
    }
    meta = {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(cfg),
        "param_names": PARAM_NAMES,
        "param_ranges": {k: list(v) for k, v in PARAM_RANGES.items()},
        "maturities": MATURITIES.tolist(),
        "z_grid": Z_GRID.tolist(),
        "n_workers": n_workers,
        "numpy": np.__version__,
        "git": _git_state(),
        "summary": summary,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return summary


def load_dataset(path: str | Path, mmap: bool = True) -> dict:
    """Open a dataset directory; arrays are memory-mapped unless mmap=False.

    Args:
        path: directory written by `generate_dataset`.
        mmap: if True, arrays are read-only memory maps (no full load).

    Returns:
        dict with the .npy arrays by file stem (parameters, S_daily, v_daily,
        surface, valid, time_obs, strike_ratio, and surface_se if present)
        plus "meta" (parsed meta.json). Shapes are in the module docstring.

    Raises:
        ValueError: if the schema version does not match SCHEMA_VERSION.
    """
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported dataset schema version.")
    mode = "r" if mmap else None        # np.load mmap_mode: "r" = read-only memory map
    names = ["parameters", "S_daily", "v_daily", "surface", "valid", "time_obs", "strike_ratio"]
    if (path / "surface_se.npy").exists():
        names.append("surface_se")
    data = {k: np.load(path / f"{k}.npy", mmap_mode=mode) for k in names}
    data["meta"] = meta
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate a single-asset Heston surface dataset.")
    ap.add_argument("--n-samples", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-feller-ratio", type=float, default=0.1,
                    help="reject draws with 2*kappa*theta/xi^2 below this (0 = full prior, 1 = strict Feller)")
    ap.add_argument("--chunk-size", type=int, default=40)
    ap.add_argument("--labeller", choices=("fourier", "mc"), default="fourier")
    ap.add_argument("--mc-paths", type=int, default=2048)
    ap.add_argument("--mc-steps-per-year", type=int, default=252)
    args = ap.parse_args()

    cfg = DatasetConfig(n_samples=args.n_samples, seed=args.seed,
                        min_feller_ratio=args.min_feller_ratio, chunk_size=args.chunk_size,
                        labeller=args.labeller, mc_paths=args.mc_paths,
                        mc_steps_per_year=args.mc_steps_per_year)
    summary = generate_dataset(cfg, args.out, n_workers=args.workers)
    print(json.dumps(summary, indent=2))
