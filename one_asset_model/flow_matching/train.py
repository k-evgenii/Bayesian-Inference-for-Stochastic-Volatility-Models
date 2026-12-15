"""Train CLFM and OTFM on the linear-Gaussian pairs and sample their posteriors.

    uv run python -m one_asset_model.flow_matching.train [--proposal truncated|prior] [--beta B --out DIR]

For every size N it builds the pairs (pairs.py) and saves them to
data/flow_matching/linear_gaussian/<proposal>/pairs/n_XXXXX/. For every method and size it
trains on the fit split, keeps the EMA weights of the epoch with the lowest validation loss,
and writes data/flow_matching/linear_gaussian/<proposal>/<method>/n_XXXXX/ with

    model.pt                        network weights and the two standardisers
    train_loss.npy, val_loss.npy    one value per epoch
    samples.npy                     (n_samples, 5) posterior draws for the observed dataset
    test_theta.npy                  (n_test, 5) true parameters of the first n_test test pairs
    test_lower.npy, test_upper.npy  (n_test, levels, 5) central intervals for those pairs
    levels.npy, meta.json

Training is legacy/otfm_train.py cut down (Adam, linear warm-up then cosine decay to 5%,
gradient clipping, EMA weights, best validation epoch) with the settings of the Pipeline B
notebook (3 hidden layers of 256, batch 256, learning rate 1e-3, weight decay 1e-6), except
300 epochs instead of 100: at 100 the last epoch was always the best and the posterior sd
was 5-10% too small (sd ratio 0.90-0.95); at 300 it is 0.98-1.01.

Layout: 1. init (TrainConfig), 2. algorithms (learning-rate schedule), 3. wrappers
(FlowPosterior, train, run, build, main).
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from one_asset_model.dataset.linear_gaussian import LinearGaussianDataset
from one_asset_model.dataset.storage import save_folder
from one_asset_model.flow_matching import flows
from one_asset_model.flow_matching.flows import DEFAULT as FLOW_DEFAULT
from one_asset_model.flow_matching.flows import (
    PAIRINGS,
    FlowConfig,
    Standardiser,
    VectorField,
)
from one_asset_model.flow_matching.pairs import DEFAULT as PAIRS_DEFAULT
from one_asset_model.flow_matching.pairs import PairsConfig, build_pairs
from one_asset_model.mcmc.coverage import central_interval

# --- 1. init ------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "linear_gaussian"  # the observed datasets, built by dataset/build.py
OUT = ROOT / "data" / "flow_matching" / "linear_gaussian"
SIZES = (5000, 10000, 20000, 30000, 40000)
METHODS = tuple(PAIRINGS)  # ("clfm", "otfm")
LEVELS = (0.5, 0.8, 0.9, 0.95)  # central interval levels, as in mcmc/coverage.py


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and sampling settings."""

    epochs: int = 300  # Pipeline B uses 100; see the docstring
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    warmup_steps: int = 200
    gradient_clip: float = 5.0  # maximum gradient norm
    ema_decay: float = 0.999
    n_steps: int = 50  # RK4 steps when sampling
    n_samples: int = 25_000  # draws for the observed dataset (= MCMC samples after burn-in)
    n_test: int = 500  # test pairs whose intervals are saved
    n_test_samples: int = 1_000  # draws per test pair
    seed: int = 0
    device: str = "cuda"  # all training and sampling on the GPU


DEFAULT = TrainConfig()


# --- 2. algorithms ------------------------------------------------------------------------


def lr_scale(step, warmup_steps, total_steps):
    """Multiplier on the learning rate: linear warm-up, then cosine decay to 5% (legacy otfm_train)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))


# --- 3. wrappers --------------------------------------------------------------------------


def tensor(a, device):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)


class FlowPosterior:
    """A trained network with its standardisers: observations in, phi-space draws out."""

    def __init__(self, model: VectorField, theta_scale: Standardiser, s_scale: Standardiser):
        self.model = model.eval()
        self.theta_scale, self.s_scale = theta_scale, s_scale
        self.device = next(model.parameters()).device

    def sample(self, s, n_samples, n_steps, seed=0, chunk=200_000):
        """(B, n_samples, 5) phi-space draws for the observations s (B, m) or (m,)."""
        generator = torch.Generator(self.device).manual_seed(seed)
        s_std = tensor(self.s_scale.forward(np.atleast_2d(s)), self.device)
        per_chunk = max(1, chunk // n_samples)  # observations sampled together (memory only)
        draws = [flows.sample(self.model, s_std[i : i + per_chunk], n_samples, n_steps, generator)
                 for i in range(0, len(s_std), per_chunk)]
        return self.theta_scale.inverse(torch.cat(draws).cpu().numpy().astype(np.float64))

    def save(self, path):
        m = self.model
        torch.save({"state": m.state_dict(), "shape": (m.dim_x, m.dim_s, m.hidden, m.layers),
                    "theta_scale": vars(self.theta_scale), "s_scale": vars(self.s_scale)}, path)

    @classmethod
    def load(cls, path, device="cuda") -> FlowPosterior:
        saved = torch.load(path, map_location=device, weights_only=False)
        model = VectorField(*saved["shape"]).to(device)
        model.load_state_dict(saved["state"])
        return cls(model, Standardiser(**saved["theta_scale"]), Standardiser(**saved["s_scale"]))


@torch.no_grad()
def validation_loss(model, x1, s, method, flow_cfg, batch_size, seed=12345):
    """Mean loss over the validation pairs with fixed noise and times, comparable across epochs."""
    generator = torch.Generator(x1.device).manual_seed(seed)
    total = 0.0
    for lo in range(0, len(x1), batch_size):
        batch = slice(lo, lo + batch_size)
        total += float(flows.batch_loss(model, x1[batch], s[batch], method, flow_cfg, generator)) * len(x1[batch])
    return total / len(x1)


def train(method, pairs, flow_cfg=FLOW_DEFAULT, cfg=DEFAULT) -> tuple[FlowPosterior, dict]:
    """Fit one network on pairs["fit_idx"], pick the epoch by pairs["val_idx"]; return (posterior, history)."""
    torch.manual_seed(cfg.seed)
    theta, s, fit, val = pairs["theta"], pairs["s"], pairs["fit_idx"], pairs["val_idx"]
    theta_scale, s_scale = Standardiser.fit(theta[fit]), Standardiser.fit(s[fit])
    x1, obs = tensor(theta_scale.forward(theta), cfg.device), tensor(s_scale.forward(s), cfg.device)  # (J, 5), (J, m)
    model = VectorField(theta.shape[1], s.shape[1], flow_cfg.hidden, flow_cfg.layers).to(cfg.device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * math.ceil(len(fit) / cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: lr_scale(k, cfg.warmup_steps, total_steps))
    history, best = {"train_loss": [], "val_loss": []}, (math.inf, None, 0)  # (loss, weights, epoch)
    for epoch in range(cfg.epochs):
        order = torch.as_tensor(fit, device=cfg.device)[torch.randperm(len(fit), device=cfg.device)]  # reshuffle
        running = 0.0
        for lo in range(0, len(order), cfg.batch_size):
            idx = order[lo : lo + cfg.batch_size]
            loss = flows.batch_loss(model, x1[idx], obs[idx], method, flow_cfg)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            optimizer.step()
            scheduler.step()
            ema.update_parameters(model)
            running += loss.item() * len(idx)
        val_idx = torch.as_tensor(val, device=cfg.device)
        val_loss = validation_loss(ema.module, x1[val_idx], obs[val_idx], method, flow_cfg, cfg.batch_size)
        history["train_loss"].append(running / len(fit))
        history["val_loss"].append(val_loss)
        if val_loss < best[0]:
            best = (val_loss, copy.deepcopy(ema.module.state_dict()), epoch + 1)
    model.load_state_dict(best[1])
    history["best_epoch"] = best[2]
    return FlowPosterior(model, theta_scale, s_scale), history


def run(method, pairs, dataset, folder, flow_cfg=FLOW_DEFAULT, cfg=DEFAULT) -> dict:
    """Train one method on one size, sample the observed dataset and the test pairs, save; return meta."""
    start = time.perf_counter()
    posterior, history = train(method, pairs, flow_cfg, cfg)
    seconds_train = time.perf_counter() - start

    start = time.perf_counter()
    samples = posterior.sample(dataset.y.mean(axis=0), cfg.n_samples, cfg.n_steps, seed=cfg.seed)[0]
    seconds_sample = time.perf_counter() - start

    test = pairs["test_idx"][: cfg.n_test]
    draws = posterior.sample(pairs["s"][test], cfg.n_test_samples, cfg.n_steps, seed=cfg.seed + 1)
    intervals = np.array([[central_interval(d, q) for q in LEVELS] for d in draws])  # (n_test, L, 2, 5)

    arrays = {"train_loss": np.array(history["train_loss"]), "val_loss": np.array(history["val_loss"]),
              "samples": samples, "test_theta": pairs["theta"][test], "levels": np.array(LEVELS),
              "test_lower": intervals[:, :, 0], "test_upper": intervals[:, :, 1]}
    meta = {"method": method, "n": dataset.n, "flow_config": asdict(flow_cfg), "train_config": asdict(cfg),
            "best_epoch": history["best_epoch"], "seconds_train": seconds_train, "seconds_sample": seconds_sample,
            "n_weights": sum(p.numel() for p in posterior.model.parameters())}
    save_folder(folder, arrays, meta)
    posterior.save(Path(folder) / "model.pt")
    return meta


def build(methods=METHODS, sizes=SIZES, pairs_cfg=PAIRS_DEFAULT, flow_cfg=FLOW_DEFAULT, cfg=DEFAULT,
          data=DATA, out=OUT) -> list[Path]:
    """Pairs, then every method, for every size; return the method folders."""
    folders = []
    for n in sizes:
        dataset = LinearGaussianDataset.load(Path(data) / f"n_{n:05d}")
        pairs, pairs_meta = build_pairs(dataset, pairs_cfg)
        save_folder(Path(out) / pairs_cfg.proposal / "pairs" / f"n_{n:05d}", pairs, pairs_meta)
        for method in methods:
            folder = Path(out) / pairs_cfg.proposal / method / f"n_{n:05d}"
            meta = run(method, pairs, dataset, folder, flow_cfg, cfg)
            print(f"{folder}  train {meta['seconds_train']:.0f} s  best epoch {meta['best_epoch']}  "
                  f"sample {meta['seconds_sample']:.1f} s", flush=True)
            folders.append(folder)
    return folders


def main(argv=None) -> int:
    """Parse the command line and train the requested models."""
    parser = argparse.ArgumentParser(description="Train CLFM and OTFM on the linear-Gaussian pairs.")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--proposal", choices=["truncated", "prior"], default=PairsConfig.proposal)
    parser.add_argument("--n-pairs", type=int, default=PairsConfig.n_pairs)
    parser.add_argument("--epochs", type=int, default=DEFAULT.epochs)
    parser.add_argument("--beta", type=float, default=FlowConfig.beta, help="OTFM only; 0 is plain Tong et al.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default=DEFAULT.device)
    args = parser.parse_args(argv)
    pairs_cfg = PairsConfig(n_pairs=args.n_pairs, proposal=args.proposal)
    flow_cfg = FlowConfig(beta=args.beta)
    build(args.methods, args.sizes, pairs_cfg, flow_cfg, TrainConfig(epochs=args.epochs, device=args.device), args.data,
          args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
