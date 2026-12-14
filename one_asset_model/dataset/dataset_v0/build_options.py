"""Build the option dataset on disk: underlying + clean quotes + noise mask + noisy quotes.

Writes into one folder (default `data/options`, ignored by git). Axes: n = paths, A = assets,
D = observation days (surfaces per path), M = maturities, J = moneyness (z) values per maturity.
Quotes are option prices per unit spot (dimensionless), puts for z < 0 and calls for z >= 0:
    quotes_clean.npy   (n, A, D, M, J) exact Heston prices (COS method), written through memory maps
    noise_mask.npy     (n, A, D, M, J) bool, True where the quote was perturbed
    quotes.npy         (n, A, D, M, J) observed quotes = clean with relative noise where the mask is True
    parameters, prices, variances, times, obs_days, obs_steps, obs_times, strike_ratios, is_call,
    truth_parameters, truth_corner_id              small arrays, one .npy each
    config.json                                    cfg.to_dict(); the run can be rebuilt from it

Run:  uv run python -m one_asset_model.dataset.dataset_v0.build_options --n-paths 10000 --out data/options --backend cupy

Legacy source: none (new).

Pipeline position: last stage; calls `main.generate`, `option_surfaces.price_surfaces` and
`option_noise`, using streams 5 and 6 of `main._streams` (mask, noise values).

Functions:
    build - build and save the dataset for a config; returns the arrays by key.
    cli   - command-line entry point.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from one_asset_model.dataset.dataset_v0.config import SimulationConfig
from one_asset_model.dataset.dataset_v0.main import _streams, generate
from one_asset_model.dataset.dataset_v0.option_noise import add_relative_noise, noise_mask
from one_asset_model.dataset.dataset_v0.option_surfaces import (
    observation_days,
    price_surfaces,
    strike_ratios,
)

NOISE_CHUNK = 100   # paths per noise chunk; noise is drawn in path order so the result does not depend on this


def build(cfg: SimulationConfig, out_dir: str | Path, backend: str = "cupy", verbose: bool = False) -> dict:
    """Simulate paths, price the clean quotes, add noise, and save everything under `out_dir`.

    Steps: (1) `generate` simulates Heston paths (S_t, v_t) and parameters; (2) `price_surfaces`
    prices an option surface on every observation day from the simulated variance and the path's
    parameters; (3) noise is added chunk by chunk (only the masked quotes are perturbed, with
    multiplicative noise); (4) all arrays are written to .npy files.

    Args:
        cfg: run configuration.
        out_dir: output folder (created if missing).
        backend: "cupy" (GPU) or "numpy" for the option pricing.
        verbose: print elapsed seconds for pricing and noise.
    Returns:
        dict of the keys in the module docstring; `quotes_clean`, `noise_mask`, `quotes` are
        memory maps of shape (n, A, D, M, J), `config` is cfg.to_dict().
    """
    out = generate(cfg)
    # `generate` builds its own streams and uses only the first three; rebuilding them here from the
    # same seed gives fresh generators for the mask and noise, so they are reproducible and never
    # interfere with the paths. Streams 5 and 6 (indices 4, 5), consumed in place across chunks.
    mask_rng, noise_rng = _streams(cfg)[4:6]
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)

    days = observation_days(cfg)                                      # (D,) trading-day indices of the surfaces
    ratios = strike_ratios(cfg)                                       # (M, J) strike / spot for each maturity and z
    n, A = out["parameters"].shape[:2]
    shape = (n, A, len(days), *ratios.shape)                          # (n, A, D, M, J)
    # open_memmap writes a proper .npy header, so np.load works later; the arrays can exceed RAM
    clean =np.lib.format.open_memmap(folder / "quotes_clean.npy", mode="w+", dtype=np.float64, shape=shape)
    mask = np.lib.format.open_memmap(folder / "noise_mask.npy", mode="w+", dtype=bool, shape=shape)
    noisy = np.lib.format.open_memmap(folder / "quotes.npy", mode="w+", dtype=np.float64, shape=shape)

    t0 = time.perf_counter()
    # fills `clean` in place (out=clean), so the full price array never sits in memory
    price_surfaces(cfg, out["variances"], out["parameters"], backend=backend, out=clean)
    t1 = time.perf_counter()
    for i in range(0, n, NOISE_CHUNK):                                # path order -> independent of the chunk size
        sl = slice(i, i + NOISE_CHUNK)
        chunk = np.asarray(clean[sl])                                 # (<= NOISE_CHUNK, A, D, M, J) read into RAM
        m =noise_mask(cfg.option_noise, chunk.shape, mask_rng)
        noisy[sl] = add_relative_noise(cfg.option_noise, chunk, m, noise_rng)
        mask[sl] = m
    t2 = time.perf_counter()
    for big in (clean, mask, noisy):
        big.flush()                                                   # push memory-map pages to disk
    if verbose:
        print(f"pricing {t1 - t0:.1f} s, noise {t2 - t1:.1f} s")

    # small arrays, saved one .npy each
    small = {
        "parameters": out["parameters"], "prices": out["prices"], "variances": out["variances"],
        "times": out["times"],
        "obs_days": days,                                             # (D,) observation days
        "obs_steps": days * cfg.grid.steps_per_day,                   # (D,) same days as indices on the Euler grid
        "obs_times": days / cfg.grid.trading_days_per_year,           # (D,) same days in years
        "strike_ratios": ratios,                                      # (M, J)
        "is_call": np.array(cfg.options.z_grid) >= 0,                 # (J,) True: call quote, False: put quote
        "truth_parameters": out["truth_parameters"], "truth_corner_id": out["truth_corner_id"],
    }
    for key, value in small.items():
        np.save(folder / f"{key}.npy", value)
    (folder / "config.json").write_text(json.dumps(cfg.to_dict()))
    return {**small, "quotes_clean": clean, "noise_mask": mask, "quotes": noisy, "config": cfg.to_dict()}


def cli() -> int:
    """Command line: --n-paths, --out, --backend, --seed. Returns 0.

    Everything else comes from the default SimulationConfig. Builds the dataset verbosely and
    prints the shape of every returned array (the config is skipped).
    """
    parser = argparse.ArgumentParser(description="Build the option dataset (defaults: daily surfaces, N=2048, L=48).")
    parser.add_argument("--n-paths", type=int, default=SimulationConfig().n_paths)
    parser.add_argument("--out", default="data/options")
    parser.add_argument("--backend", default="cupy", choices=("cupy", "numpy"))
    parser.add_argument("--seed", type=int, default=SimulationConfig().seed)
    args = parser.parse_args()
    cfg = replace(SimulationConfig(), n_paths=args.n_paths, seed=args.seed)   # copy of the default config with two fields overridden
    result = build(cfg, args.out, backend=args.backend, verbose=True)
    print({k: tuple(v.shape) for k, v in result.items() if k != "config"})
    return 0


if __name__ == "__main__":
    sys.exit(cli())
