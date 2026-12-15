"""Coverage of the CLFM and OTFM intervals over the repeated datasets of mcmc/coverage.py.

The same R replicates as for MCMC (same A, x_true, prior and noise level; replicate r draws
its noise with seed 1000 + r), the same levels and the same output layout, so the notebook
can put the rows side by side. The networks are trained once (train.py); a new dataset only
needs new samples:

    coverage(q, j) = (1/R) sum_r 1{ lower_rj <= x_true_j <= upper_rj }.

    uv run python -m one_asset_model.flow_matching.coverage [--proposal truncated|prior]

writes data/flow_matching/linear_gaussian/<proposal>/coverage/n_XXXXX/ with <method>_lower.npy
and <method>_upper.npy of shape (R, levels, 5) for method in analytic, clfm, otfm, plus
levels.npy, x_true.npy, post_mean.npy (R, 5) and meta.json.

Layout: 1. init (FMCoverageConfig), 2. algorithms (from mcmc/coverage.py), 3. wrappers.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from one_asset_model.dataset.linear_gaussian import LinearGaussianDataset
from one_asset_model.dataset.storage import save_folder
from one_asset_model.flow_matching.train import (
    DATA,
    LEVELS,
    METHODS,
    OUT,
    FlowPosterior,
)
from one_asset_model.mcmc.coverage import (
    analytic_interval,
    central_interval,
    replicate_rows,
)

# --- 1. init ------------------------------------------------------------------------------

SIZES = (5000, 40000)  # as in mcmc/coverage.py


@dataclass(frozen=True)
class FMCoverageConfig:
    """Settings of the repeated-data experiment for the flows."""

    n_rep: int = 200  # R, the same replicates as mcmc/coverage.py
    n_samples: int = 2_000  # independent draws per replicate
    n_steps: int = 50  # RK4 steps
    levels: tuple = LEVELS
    noise_seed: int = 1000  # replicate r uses seed noise_seed + r, as in mcmc/coverage.py
    device: str = "cuda"  # sampling on the GPU


DEFAULT = FMCoverageConfig()

# --- 2. algorithms: replicate_rows, central_interval, analytic_interval (mcmc/coverage.py) --

# --- 3. wrappers --------------------------------------------------------------------------


def replicate_summaries(base, sizes, cfg=DEFAULT) -> tuple[dict, dict]:
    """Sample mean and analytic posterior of every replicate: ({n: (R, m)}, {n: [(mu, Sigma)] * R})."""
    y_bars, posteriors = {n: [] for n in sizes}, {n: [] for n in sizes}
    for r in range(1, cfg.n_rep + 1):
        y = replicate_rows(base.A, base.x_true, base.config.noise_sd, max(sizes), cfg.noise_seed + r)
        replicate = LinearGaussianDataset(base.config, base.A, base.mu_0, base.Sigma_0, base.x_true, y)
        for n in sizes:
            dataset = replicate.subset(n)  # the first n rows, nested like the dataset
            y_bars[n].append(dataset.y.mean(axis=0))
            posteriors[n].append(dataset.posterior())
    return {n: np.array(v) for n, v in y_bars.items()}, posteriors


def build_coverage(proposal="truncated", sizes=SIZES, cfg=DEFAULT, data=DATA, out=OUT) -> list[Path]:
    """Sample every trained flow on every replicate and save one folder per size; return the folders."""
    base = LinearGaussianDataset.load(Path(data) / f"n_{max(sizes):05d}")  # A, x_true, prior, noise_sd
    y_bars, posteriors = replicate_summaries(base, sizes, cfg)
    folders = []
    for n in sizes:
        arrays = {"levels": np.array(cfg.levels), "x_true": base.x_true,
                  "post_mean": np.array([mu for mu, _ in posteriors[n]])}
        analytic = np.array([[analytic_interval(mu, Sigma, q) for q in cfg.levels] for mu, Sigma in posteriors[n]])
        arrays["analytic_lower"], arrays["analytic_upper"] = analytic[:, :, 0], analytic[:, :, 1]
        seconds = {}
        for method in METHODS:
            posterior = FlowPosterior.load(Path(out) / proposal / method / f"n_{n:05d}" / "model.pt", cfg.device)
            start = time.perf_counter()
            draws = posterior.sample(y_bars[n], cfg.n_samples, cfg.n_steps, seed=n)  # (R, n_samples, 5)
            seconds[method] = time.perf_counter() - start
            values = np.array([[central_interval(d, q) for q in cfg.levels] for d in draws])  # (R, L, 2, 5)
            arrays[f"{method}_lower"], arrays[f"{method}_upper"] = values[:, :, 0], values[:, :, 1]
        meta = {"n": n, "proposal": proposal, "config": asdict(cfg), "seconds_sampling": seconds,
                "noise_seeds": [cfg.noise_seed + 1, cfg.noise_seed + cfg.n_rep]}
        folders.append(save_folder(Path(out) / proposal / "coverage" / f"n_{n:05d}", arrays, meta))
        print(f"{folders[-1]}  sampling {seconds}", flush=True)
    return folders


def main(argv=None) -> int:
    """Parse the command line and run the coverage experiment."""
    parser = argparse.ArgumentParser(description="Coverage of CLFM and OTFM intervals over repeated datasets.")
    parser.add_argument("--proposal", choices=["truncated", "prior"], default="truncated")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--n-rep", type=int, default=DEFAULT.n_rep)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    build_coverage(args.proposal, args.sizes, FMCoverageConfig(n_rep=args.n_rep), args.data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
