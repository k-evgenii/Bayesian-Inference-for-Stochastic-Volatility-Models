"""Coverage of the credible intervals over repeated data.

The experiment is repeated R times: the same A, x_true, prior and noise level, new noise.
On every replicate AM, DR and DRAM are run, the central q-interval of every parameter is
read off the samples, and we count how often it contains x_true:

    coverage(q, j) = (1/R) sum_r 1{ lower_rj <= x_true_j <= upper_rj }.

A correct posterior covers at the rate q (here the prior moves the posterior mean by at
most 0.001 posterior sd, so the analytic intervals cover at q to 5 decimals; notes.tex).
The analytic intervals mu_N,r -+ z_q sd are computed on the same replicates as a reference.

    uv run python -m one_asset_model.mcmc.coverage

writes data/mcmc/linear_gaussian/coverage/n_XXXXX/ with <method>_lower.npy and
<method>_upper.npy of shape (R, levels, 5) for method in analytic, am, dr, dram, plus
levels.npy, x_true.npy, post_mean.npy (R, 5) and meta.json.

Layout: 1. init (CoverageConfig), 2. algorithms (intervals, hits, band), 3. wrappers.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianDataset,
    draw_observations,
)
from one_asset_model.dataset.storage import save_folder
from one_asset_model.mcmc.diagnostics import discard_first_half
from one_asset_model.mcmc.loss import Loss
from one_asset_model.mcmc.samplers import SAMPLERS, SamplerConfig

# --- 1. init ------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "linear_gaussian"  # A, x_true and the prior are read from here
OUT = ROOT / "data" / "mcmc" / "linear_gaussian" / "coverage"
SIZES = (5000, 40000)
METHODS = ("analytic", "am", "dr", "dram")


@dataclass(frozen=True)
class CoverageConfig:
    """Settings of the repeated-data experiment."""

    n_rep: int = 200  # R, the number of repeated datasets
    n_iter: int = 20_000  # chain length on every replicate; the first half is burn-in
    levels: tuple = (0.5, 0.8, 0.9, 0.95)  # q, the levels of the central intervals
    noise_seed: int = 1000  # replicate r draws its noise with seed noise_seed + r, its chains use seed r


DEFAULT = CoverageConfig()

# --- 2. algorithms ------------------------------------------------------------------------


def replicate_rows(A, x_true, noise_sd, n, seed):
    """n new rows y^(k) = A x_true + eta^(k) with fresh noise from `seed`: shape (n, m)."""
    return draw_observations(np.random.default_rng(seed), A, x_true, noise_sd, n)


def central_interval(samples, level):
    """Central `level` interval of every column of samples (n, d): (lower (d,), upper (d,))."""
    lower, upper = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return lower, upper


def analytic_interval(mu, Sigma, level):
    """Central `level` interval of every marginal of N(mu, Sigma): mu -+ z sd, z = Phi^-1((1 + level) / 2)."""
    z = NormalDist().inv_cdf((1 + level) / 2)
    sd = np.sqrt(np.diag(Sigma))
    return mu - z * sd, mu + z * sd


def covers(lower, upper, x_true):
    """True where the interval contains x_true; the end points count as inside."""
    return (lower <= x_true) & (x_true <= upper)


def binomial_band(level, n_rep):
    """Half-width of the 95% range of an observed coverage over R replicates: 1.96 sqrt(q (1 - q) / R)."""
    return 1.96 * np.sqrt(level * (1 - level) / n_rep)


# --- 3. wrappers --------------------------------------------------------------------------


def replicate_intervals(dataset, cfg=DEFAULT, chain_seed=0) -> dict:
    """Intervals of every method on one dataset: {method: array (levels, 2, d)}, [:, 0] lower, [:, 1] upper."""
    mu_N, Sigma_N = dataset.posterior()
    intervals = {"analytic": np.array([analytic_interval(mu_N, Sigma_N, q) for q in cfg.levels])}
    loss = Loss(dataset)  # sample-mean form: the same chain as the all-rows form, much faster
    sampler_cfg = SamplerConfig(n_iter=cfg.n_iter, seed=chain_seed)
    for name in ("am", "dr", "dram"):
        chain = SAMPLERS[name](loss, loss.x_start(), loss.cov_start(), sampler_cfg)["chain"]
        samples = discard_first_half(chain)  # (n_iter // 2 + 1, d)
        intervals[name] = np.array([central_interval(samples, q) for q in cfg.levels])
    return intervals


def build_coverage(sizes=SIZES, cfg=DEFAULT, data=DATA, out=OUT) -> list[Path]:
    """Run the experiment for every size and save one folder per size; return the folders."""
    base = LinearGaussianDataset.load(Path(data) / f"n_{max(sizes):05d}")  # A, x_true, prior, noise_sd
    noise_sd = base.config.noise_sd
    intervals = {n: {m: [] for m in METHODS} for n in sizes}  # n -> method -> R arrays (levels, 2, d)
    post_mean = {n: [] for n in sizes}
    start = time.perf_counter()
    for r in range(1, cfg.n_rep + 1):
        # replicate r: the whole experiment again; size n uses its first n rows (nested, like the dataset)
        y = replicate_rows(base.A, base.x_true, noise_sd, max(sizes), cfg.noise_seed + r)
        replicate = LinearGaussianDataset(base.config, base.A, base.mu_0, base.Sigma_0, base.x_true, y)
        for n in sizes:
            dataset = replicate.subset(n)
            for method, values in replicate_intervals(dataset, cfg, chain_seed=r).items():
                intervals[n][method].append(values)
            post_mean[n].append(dataset.posterior()[0])
        if r % 20 == 0 or r == cfg.n_rep:
            print(f"replicate {r}/{cfg.n_rep}  {time.perf_counter() - start:.0f} s")
    folders = []
    for n in sizes:
        arrays = {"levels": np.array(cfg.levels), "x_true": base.x_true, "post_mean": np.array(post_mean[n])}
        for method in METHODS:
            values = np.array(intervals[n][method])  # (R, levels, 2, d)
            arrays[f"{method}_lower"], arrays[f"{method}_upper"] = values[:, :, 0], values[:, :, 1]
        meta = {
            "n": n,
            "config": asdict(cfg),
            "noise_seeds": [cfg.noise_seed + 1, cfg.noise_seed + cfg.n_rep],  # first and last
            "chain_seeds": [1, cfg.n_rep],
            "seconds_all_sizes": time.perf_counter() - start,
        }
        folders.append(save_folder(Path(out) / f"n_{n:05d}", arrays, meta))
    return folders


def main(argv=None) -> int:
    """Parse the command line and run the coverage experiment."""
    parser = argparse.ArgumentParser(description="Coverage of AM, DR and DRAM intervals over repeated datasets.")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--n-rep", type=int, default=DEFAULT.n_rep)
    parser.add_argument("--n-iter", type=int, default=DEFAULT.n_iter)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    build_coverage(args.sizes, CoverageConfig(n_rep=args.n_rep, n_iter=args.n_iter), args.data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
