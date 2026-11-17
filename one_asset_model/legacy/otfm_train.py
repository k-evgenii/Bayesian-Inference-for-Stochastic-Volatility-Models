"""Train and evaluate OTFM posteriors on the Heston surface datasets.

``otfm_core.py`` holds the algorithm. This module connects it to the project:

    dataset directory  ->  tensors on the GPU  ->  fixed train/val/test split
    -> fresh observation noise on every batch  ->  OTFM training with EMA
    weights  ->  checkpoint  ->  calibration diagnostics on the test split.

Run from the repository root:

    uv run python -m one_asset_model.legacy.otfm_train \\
        --dataset data/heston_fourier_n10000 --out data/runs/otfm_fourier

or, quickly, ``--epochs 3 --max-train-samples 1000``.

What the diagnostics mean (``evaluate``)
----------------------------------------
For each held-out economy the posterior is sampled and the TRUE parameters are
ranked among the samples. If the posterior is calibrated those ranks are
uniform on [0, 1] (simulation-based calibration, Talts et al. 2018).

* ``coverage50`` / ``coverage90``: share of test cases whose truth falls in the
  central 50% / 90% posterior interval. Nominal: 0.50 / 0.90. Values above
  nominal mean the posterior is too wide, below nominal too narrow.
* ``rank_ks``: largest gap between the empirical rank distribution and the
  uniform one. Small is good; roughly 1/sqrt(n_obs) is sampling noise.
* ``rel_rmse``: RMSE of the posterior mean divided by the prior standard
  deviation. 1.0 means the data told the model nothing about that parameter.
* ``contraction``: mean posterior standard deviation over the prior standard
  deviation. Together with ``rel_rmse`` it shows how much each parameter is
  identified by the observations.
* ``feller_violation``: share of posterior samples below the dataset's Feller
  floor. The flow learns the floor from data but does not enforce it.

Checkpoints hold the EMA weights, the parameter transform, the observation
statistics, the model arguments and the split indices, so a trained posterior
can be reloaded with ``load_checkpoint`` without re-reading the training data.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from one_asset_model.legacy.dataset import load_dataset
from one_asset_model.legacy.otfm_core import (
    DEFAULT_LOWER_BOUNDS,
    DEFAULT_UPPER_BOUNDS,
    PARAMETER_NAMES,
    BoundedParameterTransform,
    ConditionalVectorField,
    ObservationNoise,
    ObservationStatistics,
    add_observation_noise,
    build_condition_tensor,
    fit_observation_statistics,
    otfm_loss,
    sample_posterior_many,
    training_step,
)

CHECKPOINT_NAME = "otfm.pt"


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines a training run (saved into the checkpoint)."""

    dataset: str
    out_dir: str = "data/runs/otfm"
    # Observation noise added to every training batch (see ObservationNoise).
    spot_noise: float = 1e-3
    surface_noise: float = 1e-3
    # Rows of a dataset are independent draws, so a random split is valid.
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    split_seed: int = 0
    # Optimisation.
    epochs: int = 60
    batch_size: int = 256
    learning_rate: float = 5e-4
    warmup_steps: int = 200
    sigma_min: float = 0.0
    gradient_clip: float = 5.0
    ema_decay: float = 0.999
    seed: int = 0
    # Architecture.
    encoder_width: int = 64
    context_dimension: int = 128
    hidden_dimension: int = 256
    edge_features: bool = False
    compress: bool = False
    # Misc.
    device: str = "auto"
    max_train_samples: int | None = None  # use only the first n rows (quick runs)
    eval_observations: int = 500
    eval_samples: int = 500
    eval_steps: int = 50

    @property
    def noise(self) -> ObservationNoise:
        """The ObservationNoise built from ``spot_noise`` and ``surface_noise``."""
        return ObservationNoise(spot_sigma=self.spot_noise, surface_sigma=self.surface_noise)


def resolve_device(name: str) -> torch.device:
    """Turn a device name into a torch.device; "auto" picks CUDA if available, else CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# =============================================================================
# Data
# =============================================================================


@dataclass
class TensorData:
    """A dataset directory as tensors on one device."""

    parameters: torch.Tensor  # (N, 5) float32
    spot: torch.Tensor  # (N, T)
    surface: torch.Tensor  # (N, T, M, K)
    valid: torch.Tensor  # (N, T) bool
    time_obs: torch.Tensor  # (T,)
    min_feller_ratio: float  # prior floor recorded in the dataset's meta.json


def load_tensors(path: str | Path, device: torch.device, max_samples: int | None = None) -> TensorData:
    """Read a dataset written by ``one_asset_model.legacy.dataset`` onto ``device``.

    The latent variance path is deliberately not loaded: it is not observable.

    Args:
        path: dataset directory.
        device: where the tensors are placed (the whole dataset is moved).
        max_samples: keep only the first n rows (quick runs); None = all.

    Returns:
        A TensorData with float32 tensors and the dataset's Feller floor.
    """
    d = load_dataset(path, mmap=True)
    n = d["parameters"].shape[0] if max_samples is None else min(max_samples, d["parameters"].shape[0])
    if list(d["meta"]["param_names"]) != list(PARAMETER_NAMES):
        raise ValueError("dataset parameter order does not match otfm_core.PARAMETER_NAMES")

    def tensor(key: str, dtype: torch.dtype) -> torch.Tensor:
        """Copy the first n rows of a memory-mapped array into a tensor on ``device``."""
        # np.array(...) materialises the memmap slice before the tensor is built.
        return torch.as_tensor(np.array(d[key][:n]), dtype=dtype).to(device)

    return TensorData(
        parameters=tensor("parameters", torch.float32),
        spot=tensor("S_daily", torch.float32),
        surface=tensor("surface", torch.float32),
        valid=torch.as_tensor(np.array(d["valid"][:n])).to(device),
        time_obs=torch.as_tensor(np.array(d["time_obs"]), dtype=torch.float32).to(device),
        min_feller_ratio=float(d["meta"]["config"].get("min_feller_ratio", 0.0)),
    )


def make_splits(n: int, val_fraction: float, test_fraction: float, seed: int) -> dict[str, torch.Tensor]:
    """Disjoint random train / val / test row indices (fixed by ``seed``).

    Args:
        n: number of rows.
        val_fraction, test_fraction: shares in (0, 1), summing to less than 1.
        seed: seed of the permutation, so the split is reproducible.

    Returns:
        dict with "train", "val", "test": 1-D long tensors of row indices.
    """
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("val and test fractions must be positive and sum to less than 1")
    perm = np.random.default_rng(seed).permutation(n)
    n_test, n_val = int(round(n * test_fraction)), int(round(n * val_fraction))
    if n_test < 1 or n_val < 1 or n - n_test - n_val < 2:
        raise ValueError("dataset too small for the requested split")
    to_tensor = lambda a: torch.as_tensor(a, dtype=torch.long)
    return {
        "test": to_tensor(perm[:n_test]),
        "val": to_tensor(perm[n_test : n_test + n_val]),
        "train": to_tensor(perm[n_test + n_val :]),
    }


def make_condition(
    data: TensorData,
    index: torch.Tensor,
    noise: ObservationNoise,
    stats: ObservationStatistics,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Noisy condition tensor ``(len(index), channels, T)`` for the given rows.

    Args:
        data: dataset on the compute device.
        index: row indices (long tensor on the same device).
        noise: observation-noise scales to apply to spot and surfaces.
        stats: normalisation statistics fitted on the training split.
        generator: optional seeded generator for reproducible noise; None
            uses the global torch RNG (fresh noise every call).
    """
    spot, surface = add_observation_noise(data.spot[index], data.surface[index], noise, generator)
    return build_condition_tensor(spot, surface, data.time_obs, stats, data.valid[index])


# =============================================================================
# Exponential moving average of the weights
# =============================================================================


class ExponentialMovingAverage:
    """EMA of model weights; the averaged copy is what gets evaluated and saved.

    Flow-matching losses are noisy (fresh x_0 and t at every step), so raw
    weights fluctuate; the average is smoother and usually samples better. The
    decay warms up as min(decay, (1+n)/(10+n)) so early steps are not frozen.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        """Start the shadow weights as a copy of the model's current state.

        Args:
            model: model whose weights are tracked.
            decay: asymptotic EMA decay in (0, 1); closer to 1 averages longer.
        """
        self.decay = decay
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """One EMA step: shadow = decay * shadow + (1 - decay) * weights.

        Call after every optimiser step. Integer entries of the state dict
        (e.g. counters) are copied, not averaged.
        """
        self.updates += 1
        # Warm-up: the decay starts small (about 0.2) and rises towards self.decay.
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                # In place: shadow *= decay; shadow += (1 - decay) * value.
                self.shadow[key].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                self.shadow[key].copy_(value)

    @contextmanager
    def swapped_into(self, model: torch.nn.Module):
        """Temporarily load the averaged weights into ``model``.

        Use as ``with ema.swapped_into(model): ...``; the raw training
        weights are restored on exit, even if the block raises.
        """
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield model
        finally:
            model.load_state_dict(backup)


@contextmanager
def _seeded(device: torch.device, seed: int):
    """Run a block with a fixed random state, then restore the previous one.

    Seeds the CPU RNG and, for CUDA devices, that device's RNG (fork_rng
    saves and restores both).
    """
    # device.index is None for plain "cuda"; `or 0` then means GPU 0.
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


# =============================================================================
# Training
# =============================================================================


@torch.no_grad()
def validation_loss(
    model: ConditionalVectorField,
    transform: BoundedParameterTransform,
    stats: ObservationStatistics,
    data: TensorData,
    index: torch.Tensor,
    cfg: TrainConfig,
    batch_size: int = 512,
) -> float:
    """OTFM loss on a held-out split with FIXED noise, x_0 and t.

    Fixed randomness makes the number comparable from epoch to epoch; it is
    still a noisy Monte Carlo estimate, so look at the trend, not the digits.

    Args:
        model: velocity network (use EMA weights via ``swapped_into``).
        transform, stats: preprocessing fitted on the training split.
        data: dataset on the compute device.
        index: validation row indices.
        cfg: provides the noise scales and sigma_min.
        batch_size: rows per forward pass (memory only; no effect on the value
            apart from how the fixed random numbers are consumed).

    Returns:
        Mean loss per row over the split.
    """
    model.eval()
    device = data.parameters.device
    # Two fixed seeds: `generator` feeds the observation noise, `_seeded` fixes
    # the global RNG used inside otfm_loss for x_0 and t.
    generator = torch.Generator(device=device)
    generator.manual_seed(12345)
    total, count = 0.0, 0                          # weighted sum so the last, smaller batch counts correctly
    with _seeded(device, 54321):
        for lo in range(0, len(index), batch_size):
            idx = index[lo : lo + batch_size].to(device)
            condition = make_condition(data, idx, cfg.noise, stats, generator)
            x_1 = transform(data.parameters[idx])
            total += float(otfm_loss(model, x_1, condition, cfg.sigma_min)) * len(idx)
            count += len(idx)
    return total / count


def fit(cfg: TrainConfig, verbose: bool = True) -> dict:
    """Train a posterior model and write ``out_dir/otfm.pt``. Returns a summary.

    Steps: load data, split, fit preprocessing on the train split, then per
    epoch run minibatch OTFM updates (fresh noise each step), update the EMA
    weights, and score the EMA weights on the validation split. The
    checkpoint with the lowest validation loss is kept as ``otfm.pt``; the
    final state is also saved as ``otfm_last.pt``.

    Args:
        cfg: full run configuration.
        verbose: print a header and one line per epoch.

    Returns:
        dict with "best_val_loss", "history" (per-epoch dicts with epoch,
        train_loss, val_loss, seconds) and "checkpoint" (path of the best one).
    """
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    data = load_tensors(cfg.dataset, device, cfg.max_train_samples)
    n = data.parameters.shape[0]
    splits = make_splits(n, cfg.val_fraction, cfg.test_fraction, cfg.split_seed)
    train_idx = splits["train"].to(device)

    # Preprocessing is fitted on the TRAINING split only.
    lower = torch.tensor(DEFAULT_LOWER_BOUNDS, device=device, dtype=torch.float32)
    upper = torch.tensor(DEFAULT_UPPER_BOUNDS, device=device, dtype=torch.float32)
    transform = BoundedParameterTransform.fit(data.parameters[train_idx], lower, upper).to(device)
    stats = fit_observation_statistics(
        data.spot[train_idx], data.surface[train_idx], data.valid[train_idx], compress=cfg.compress
    )

    # Condition channels: log-spot (1) + M*K surface cells + validity flag (1) + time (1).
    n_channels = data.surface.shape[2] * data.surface.shape[3] + 3
    model = ConditionalVectorField(
        condition_channels=n_channels,
        context_dimension=cfg.context_dimension,
        hidden_dimension=cfg.hidden_dimension,
        encoder_width=cfg.encoder_width,
        edge_features=cfg.edge_features,
    ).to(device)
    n_weights = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train_idx) / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    def lr_scale(step: int) -> float:  # linear warm-up, then cosine decay to 5%
        """Multiplier on the base learning rate at optimiser step ``step``."""
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    ema = ExponentialMovingAverage(model, cfg.ema_decay)

    if verbose:
        print(
            f"device {device} | {n} rows (train {len(train_idx)}, val {len(splits['val'])}, "
            f"test {len(splits['test'])}) | {n_channels} channels x {data.spot.shape[1]} dates | "
            f"{n_weights / 1e6:.2f}M weights | {steps_per_epoch} steps/epoch | noise "
            f"spot {cfg.spot_noise:g} surface {cfg.surface_noise:g}",
            flush=True,
        )

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history, best, start = [], float("inf"), time.perf_counter()

    for epoch in range(cfg.epochs):
        order = train_idx[torch.randperm(len(train_idx), device=device)]   # reshuffle every epoch
        running, seen = 0.0, 0
        for lo in range(0, len(order), cfg.batch_size):
            idx = order[lo : lo + cfg.batch_size]
            if len(idx) < 2:        # skip a trailing batch of one row
                continue
            condition = make_condition(data, idx, cfg.noise, stats)  # fresh noise every step
            loss = training_step(
                model, optimizer, data.parameters[idx], condition, transform, cfg.sigma_min, cfg.gradient_clip
            )
            scheduler.step()        # per-step (not per-epoch) learning-rate schedule
            ema.update(model)
            running += loss * len(idx)
            seen += len(idx)

        with ema.swapped_into(model):
            val = validation_loss(model, transform, stats, data, splits["val"], cfg)
        record = {"epoch": epoch + 1, "train_loss": running / seen, "val_loss": val, "seconds": time.perf_counter() - start}
        history.append(record)
        if verbose:
            print(
                f"epoch {epoch + 1:>3}/{cfg.epochs}  train {record['train_loss']:.4f}  val(EMA) {val:.4f}  "
                f"lr {scheduler.get_last_lr()[0]:.1e}  {record['seconds']:.0f}s",
                flush=True,
            )
        if val < best:
            best = val
            save_checkpoint(out / CHECKPOINT_NAME, ema, model, transform, stats, cfg, splits, history)

    save_checkpoint(out / "otfm_last.pt", ema, model, transform, stats, cfg, splits, history)
    return {"best_val_loss": best, "history": history, "checkpoint": str(out / CHECKPOINT_NAME)}


# =============================================================================
# Checkpoints
# =============================================================================


def save_checkpoint(path, ema, model, transform, stats, cfg, splits, history) -> None:
    """Write everything needed to reuse the posterior to ``path``.

    Saves the EMA weights (not the raw ones), the model constructor
    arguments, the parameter transform, observation statistics, the training
    config, parameter names, the split indices and the loss history. All
    tensors are moved to the CPU so the file loads on any machine.
    """
    torch.save(
        {
            "model": {k: v.cpu() for k, v in ema.shadow.items()},
            "model_kwargs": model.init_kwargs,
            "transform": {k: v.cpu() for k, v in transform.state_dict().items()},
            "stats": stats.state(),
            "config": asdict(cfg),
            "param_names": list(PARAMETER_NAMES),
            "splits": splits,
            "history": history,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str | torch.device = "auto"):
    """Rebuild ``(model, transform, stats, checkpoint_dict)`` from a checkpoint.

    Args:
        path: file written by ``save_checkpoint``.
        device: device name ("auto", "cpu", "cuda") or torch.device.

    Returns:
        The model (eval mode, EMA weights), parameter transform and
        observation statistics on ``device``, plus the raw checkpoint dict.
    """
    device = resolve_device(device) if isinstance(device, str) else device
    ckpt = torch.load(path, map_location="cpu")
    model = ConditionalVectorField(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model"])
    t = ckpt["transform"]
    transform = BoundedParameterTransform(t["lower"], t["upper"], t["mean"], t["std"])
    stats = ObservationStatistics.from_state(ckpt["stats"])
    # Move every tensor field of the (frozen) statistics to the target device.
    stats =ObservationStatistics(**{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in stats.__dict__.items()})
    return model.to(device).eval(), transform.to(device), stats, ckpt


# =============================================================================
# Evaluation: calibration and accuracy of the learned posterior
# =============================================================================


@torch.no_grad()
def evaluate(
    model: ConditionalVectorField,
    transform: BoundedParameterTransform,
    stats: ObservationStatistics,
    data: TensorData,
    index: torch.Tensor,
    noise: ObservationNoise,
    prior_sd: torch.Tensor,
    n_observations: int = 500,
    n_samples: int = 500,
    n_steps: int = 50,
    seed: int = 7,
    chunk: int = 50,
) -> dict:
    """Calibration and accuracy of the posterior on held-out economies.

    ``index`` are rows not used for training (the test split); ``prior_sd`` is
    the per-parameter standard deviation of the TRAINING parameters.

    Args:
        model, transform, stats: from ``load_checkpoint``.
        data: dataset on the compute device.
        index: test row indices; only the first ``n_observations`` are used.
        noise: observation noise applied to the test observations.
        prior_sd: (5,) prior standard deviations used to scale the errors.
        n_observations: number of test economies to evaluate.
        n_samples: posterior samples drawn per economy.
        n_steps: RK4 steps of the sampler.
        seed: seed for noise and posterior sampling.
        chunk: economies sampled together (memory control).

    Returns:
        dict of per-parameter lists (coverage50, coverage90, rank_ks, rmse,
        rel_rmse, contraction, r2) plus "feller_violation" (a scalar share);
        see the module docstring for the meaning of each metric.
    """
    device = data.parameters.device
    index = index[:n_observations].to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    truth = data.parameters[index]
    ranks, means, sds, feller_bad, feller_n = [], [], [], 0, 0
    for lo in range(0, len(index), chunk):
        idx = index[lo : lo + chunk]
        condition = make_condition(data, idx, noise, stats, generator)
        samples = sample_posterior_many(model, condition, transform, n_samples, n_steps, generator)
        # samples (chunk, n_samples, 5); truth slice (chunk, 1, 5) broadcasts over samples.
        # Rank of the truth = fraction of posterior samples below it, per parameter -> (chunk, 5).
        ranks.append((samples < truth[lo : lo + chunk, None, :]).float().mean(dim=1))
        means.append(samples.mean(dim=1))
        sds.append(samples.std(dim=1))
        # Feller ratio 2 kappa theta / xi^2 from columns kappa=1, theta=2, xi=3.
        ratio = 2.0 * samples[..., 1] * samples[..., 2] / samples[..., 3].square()
        feller_bad += int((ratio < data.min_feller_ratio).sum())
        feller_n += ratio.numel()

    ranks, means, sds = torch.cat(ranks), torch.cat(means), torch.cat(sds)   # each (n_obs, 5)
    err = means - truth
    centred = ranks - 0.5       # central interval of mass q <=> |rank - 0.5| <= q / 2
    grid = torch.linspace(0, 1, 201, device=device)
    # Kolmogorov-Smirnov distance per parameter between the empirical CDF of the
    # ranks (evaluated on `grid`) and the uniform CDF, which equals `grid`.
    ks = torch.stack(
        [((ranks[:, j][:, None] <= grid[None, :]).float().mean(0) - grid).abs().max() for j in range(ranks.shape[1])]
    )
    to_list = lambda t: [float(x) for x in t.cpu()]     # tensor -> JSON-friendly list
    return {
        "parameters": list(PARAMETER_NAMES),
        "n_observations": int(len(index)),
        "n_samples": n_samples,
        "coverage50": to_list((centred.abs() <= 0.25).float().mean(0)),
        "coverage90": to_list((centred.abs() <= 0.45).float().mean(0)),
        "rank_ks": to_list(ks),
        "rmse": to_list(err.square().mean(0).sqrt()),
        "rel_rmse": to_list(err.square().mean(0).sqrt() / prior_sd),
        "contraction": to_list(sds.mean(0) / prior_sd),
        "r2": to_list(1.0 - err.square().mean(0) / truth.var(0)),
        "feller_violation": feller_bad / feller_n,
    }


def format_evaluation(report: dict) -> str:
    """Readable table of an ``evaluate`` report.

    Args:
        report: dict returned by ``evaluate``.

    Returns:
        Multi-line string: one column per parameter, one row per metric, and
        a footer with the sample counts and the Feller-violation share.
    """
    names = report["parameters"]
    rows = [
        ("coverage50 (0.50)", "coverage50"),
        ("coverage90 (0.90)", "coverage90"),
        ("rank KS (small)", "rank_ks"),
        ("RMSE / prior sd", "rel_rmse"),
        ("post sd / prior sd", "contraction"),
        ("R^2 of post. mean", "r2"),
    ]
    lines = [f"{'':<20}" + "".join(f"{n:>9}" for n in names)]
    for label, key in rows:
        lines.append(f"{label:<20}" + "".join(f"{v:>9.3f}" for v in report[key]))
    lines.append(
        f"{report['n_observations']} test economies x {report['n_samples']} samples; "
        f"posterior samples below the Feller floor: {report['feller_violation']:.2%}"
    )
    return "\n".join(lines)


def evaluate_checkpoint(path: str | Path, dataset: str | None = None, device: str = "auto", **kwargs) -> dict:
    """Load a checkpoint and evaluate it on its own test split.

    Args:
        path: checkpoint file.
        dataset: dataset directory override; defaults to the one in the
            checkpoint's config.
        device: device name or "auto".
        **kwargs: override ``evaluate`` options (n_observations, n_samples,
            n_steps, seed, chunk).

    Returns:
        The report dict of ``evaluate``.
    """
    model, transform, stats, ckpt = load_checkpoint(path, device)
    cfg = TrainConfig(**ckpt["config"])
    dev = next(model.parameters()).device
    data = load_tensors(dataset or cfg.dataset, dev, cfg.max_train_samples)
    # Prior spread is measured on the training rows, as the posterior's reference scale.
    prior_sd = data.parameters[ckpt["splits"]["train"].to(dev)].std(dim=0)
    options = dict(n_observations=cfg.eval_observations, n_samples=cfg.eval_samples, n_steps=cfg.eval_steps)
    options.update(kwargs)
    return evaluate(model, transform, stats, data, ckpt["splits"]["test"], cfg.noise, prior_sd, **options)


# =============================================================================
# Command line
# =============================================================================


def main() -> None:
    """Command-line entry: train (unless --eval-only), evaluate, write metrics.json."""
    ap =argparse.ArgumentParser(description="Train and evaluate an OTFM posterior on a Heston surface dataset.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="data/runs/otfm")
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    ap.add_argument("--spot-noise", type=float, default=TrainConfig.spot_noise)
    ap.add_argument("--surface-noise", type=float, default=TrainConfig.surface_noise)
    ap.add_argument("--sigma-min", type=float, default=TrainConfig.sigma_min)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--edge-features", action="store_true", help="append first/last encoder positions")
    ap.add_argument("--compress", action="store_true", help="asinh-compress standardised inputs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-only", action="store_true", help="skip training; evaluate the saved checkpoint")
    args = ap.parse_args()

    cfg = TrainConfig(
        dataset=args.dataset,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        spot_noise=args.spot_noise,
        surface_noise=args.surface_noise,
        sigma_min=args.sigma_min,
        max_train_samples=args.max_train_samples,
        edge_features=args.edge_features,
        compress=args.compress,
        seed=args.seed,
        device=args.device,
    )
    out = Path(cfg.out_dir)
    if not args.eval_only:
        summary = fit(cfg)
        print(f"\nbest validation loss {summary['best_val_loss']:.4f}  ->  {summary['checkpoint']}")
    report = evaluate_checkpoint(out / CHECKPOINT_NAME, device=cfg.device)
    print("\n" + format_evaluation(report))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
