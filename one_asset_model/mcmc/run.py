"""Run AM, DR and DRAM on the linear-Gaussian datasets and save the chains.

    uv run python -m one_asset_model.mcmc.run

For every sampler and every dataset folder data/linear_gaussian/n_XXXXX (built by
dataset/build.py) it writes data/mcmc/linear_gaussian/<sampler>/n_XXXXX with one .npy per
array (chain, loss, stage, first_try, second_try, cov_trace) and meta.json.
Read one back with `load_folder(folder)` from one_asset_model.dataset.storage.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

from one_asset_model.dataset.storage import save_folder
from one_asset_model.mcmc.diagnostics import acceptance_rate, loss_evaluations
from one_asset_model.mcmc.loss import DEFAULT, Loss, LossConfig
from one_asset_model.mcmc.samplers import SAMPLERS, SamplerConfig

# --- 1. init ------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "linear_gaussian"  # input datasets, built by dataset/build.py
OUT = ROOT / "data" / "mcmc" / "linear_gaussian"
SIZES = (5000, 10000, 20000, 30000, 40000)
SAMPLER_DEFAULT = SamplerConfig()

# --- 3. wrappers (the algorithms live in loss.py and samplers.py) -------------------------


def run_chain(name, dataset_folder, sampler_cfg=SAMPLER_DEFAULT, loss_cfg=DEFAULT) -> tuple[dict, dict]:
    """Run sampler `name` on one dataset folder; return (arrays, meta)."""
    folder = Path(dataset_folder).resolve()
    loss = Loss.from_folder(folder, loss_cfg)
    x0, C0 = loss.x_start(), loss.cov_start()  # (5,), (5, 5)
    start = time.perf_counter()
    result = SAMPLERS[name](loss, x0, C0, sampler_cfg)
    seconds = time.perf_counter() - start
    meta = {
        "sampler": name,
        "dataset": str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
        "n": loss.n,
        "sampler_config": asdict(sampler_cfg),
        "loss_config": asdict(loss_cfg),
        "x_start": x0.tolist(),
        "cov_start": C0.tolist(),
        "seconds": seconds,
        "loss_evaluations": loss_evaluations(result["second_try"]),
        "acceptance_rate": acceptance_rate(result["stage"]),
    }
    return result, meta


def build(samplers=("am", "dr", "dram"), sizes=SIZES, sampler_cfg=SAMPLER_DEFAULT, loss_cfg=DEFAULT,
          data=DATA, out=OUT) -> list[Path]:
    """Run every sampler on every dataset size and save each chain; return the folders."""
    folders = []
    for name in samplers:
        for n in sizes:
            result, meta = run_chain(name, Path(data) / f"n_{n:05d}", sampler_cfg, loss_cfg)
            folder = save_folder(Path(out) / name / f"n_{n:05d}", result, meta)
            print(f"{folder}  {meta['seconds']:.1f} s  acceptance {meta['acceptance_rate']:.3f}")
            folders.append(folder)
    return folders


def main(argv=None) -> int:
    """Parse the command line and run the requested chains."""
    parser = argparse.ArgumentParser(description="Run AM, DR and DRAM on the linear-Gaussian datasets.")
    parser.add_argument("--samplers", nargs="+", choices=list(SAMPLERS), default=list(SAMPLERS))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--likelihood", choices=["sample_mean", "all_rows"], default=DEFAULT.likelihood)
    parser.add_argument("--n-iter", type=int, default=SAMPLER_DEFAULT.n_iter)
    parser.add_argument("--seed", type=int, default=SAMPLER_DEFAULT.seed)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    sampler_cfg = SamplerConfig(n_iter=args.n_iter, seed=args.seed)
    build(args.samplers, args.sizes, sampler_cfg, LossConfig(args.likelihood), args.data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
