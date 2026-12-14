"""Build the datasets on disk (command-line entry point).

    uv run python -m one_asset_model.dataset.build linear

draws ONE run of max(sizes) observations and saves its first N rows, for every N, to
<repo>/data/linear_gaussian/n_05000, n_10000, ... (one .npy per array + meta.json).
Paths are anchored at the repo root, so the working directory does not matter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from one_asset_model.dataset.linear_gaussian import (
    LinearGaussianConfig,
    LinearGaussianDataset,
)

# --- 1. init ------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SIZES = (5000, 10000, 20000, 30000, 40000)
DEFAULTS = LinearGaussianConfig()

# --- 3. wrappers (the algorithms live in linear_gaussian.py) -----------------------------


def build_linear(sizes=SIZES, seed=DEFAULTS.seed, backend=DEFAULTS.backend, out=DATA):
    """Generate once with max(sizes) rows and save the first N rows for every N."""
    full = LinearGaussianDataset.generate(LinearGaussianConfig(n_samples=max(sizes), seed=seed, backend=backend))
    datasets = [full.subset(n) for n in sorted(sizes)]
    for ds in datasets:
        folder = ds.save(Path(out) / "linear_gaussian" / f"n_{ds.n:05d}")
        print(f"saved {folder}\n{ds}")
    return datasets


def main(argv=None) -> int:
    """Parse the command line and build the requested dataset."""
    parser = argparse.ArgumentParser(description="Build a dataset into data/.")
    parser.add_argument("dataset", choices=["linear"])  # phase B adds "heston"
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--seed", type=int, default=DEFAULTS.seed)
    parser.add_argument("--backend", default=DEFAULTS.backend)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args(argv)
    build_linear(args.sizes, args.seed, args.backend, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
