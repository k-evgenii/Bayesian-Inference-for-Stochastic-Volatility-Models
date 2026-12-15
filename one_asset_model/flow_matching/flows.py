"""CLFM and OTFM: the two flow-matching algorithms, converted from legacy/otfm_core.py.

A network v(x, t, s) is trained so that the flow dx/dt = v(x, t, s), started at noise
x(0) ~ N(0, I), ends at t = 1 on the posterior p(x | s) of the observation s.

Path and target (Lipman et al. 2023, Flow Matching for Generative Modeling, eqs. 22-23):

    x_t = (1 - (1 - sigma_min) t) z + t x1,        u_t = x1 - (1 - sigma_min) z,

with z the noise and x1 a training parameter. sigma_min = 0 gives the straight line from z
to x1, the same path as I-CFM and OT-CFM of Tong et al. 2024 with sigma = 0.
Loss: the mean of ||v(x_t, t, s) - u_t||^2 over the batch, with t ~ U[0, 1].

The two methods differ ONLY in which noise z is paired with which training pair (x1, s):

    CLFM  random pairing: z is drawn independently of (x1, s). This is legacy otfm_loss,
          i.e. Tong's I-CFM.
    OTFM  minibatch optimal-transport pairing (Tong et al. 2024, Improving and Generalizing
          Flow-Based Generative Models with Minibatch Optimal Transport, Alg. 3) with the
          conditional cost of Chemseddine et al. 2024 (Conditional Wasserstein Distances
          with Applications in Bayesian OT Flow Matching, sec. 7 and Remark 12):

              cost[k, j] = ||z_k - x1_j||^2 + ||beta s_k - beta s_j||^2.

          Noise z_k keeps its own observation s_k and is sent to x1_j. The beta term stops
          noise moving between different observations: without it the noise at t = 0 would
          depend on s, and sampling from N(0, I) would give a biased posterior. As in the
          authors' code (cOT_mixtures.py, default beta = 20) s is scaled by beta, which is
          the paper's beta^2. Exact OT between two equal batches with uniform weights is a
          permutation, so it is solved by the Hungarian algorithm (linear_sum_assignment).

Sampling: classical fourth-order Runge-Kutta on dx/dt = v (legacy _integrate_rk4).

Everything here works in standardised coordinates (mean and sd of the fit split); train.py
converts to and from phi-space. Tensors stay on the device of the inputs (train.py puts them
on the GPU); only the OT assignment goes through SciPy on the CPU.

Layout: 1. init (FlowConfig), 2. algorithms (standardiser, network, path, pairings, loss,
sampler). The wrappers are in train.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

# --- 1. init ------------------------------------------------------------------------------


@dataclass(frozen=True)
class FlowConfig:
    """The network and the path. beta is used by OTFM only."""

    hidden: int = 256  # width of every hidden layer (Pipeline B)
    layers: int = 3  # number of hidden layers (Pipeline B)
    sigma_min: float = 0.0  # 0: straight lines from noise to parameter (legacy default)
    beta: float = 20.0  # OTFM: scale of s in the OT cost (Chemseddine et al., code default)


DEFAULT = FlowConfig()


# --- 2. algorithms ------------------------------------------------------------------------


@dataclass
class Standardiser:
    """a -> (a - mean) / sd per column, with the mean and sd of the fit split."""

    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, a) -> Standardiser:
        return cls(a.mean(axis=0), a.std(axis=0))

    def forward(self, a):
        return (a - self.mean) / self.sd

    def inverse(self, a):
        return a * self.sd + self.mean


class VectorField(nn.Module):
    """v(x, t, s): an MLP on the concatenation [x, t, s] (Pipeline B input), output the velocity."""

    def __init__(self, dim_x: int, dim_s: int, hidden: int, layers: int):
        super().__init__()
        self.dim_x, self.dim_s, self.hidden, self.layers = dim_x, dim_s, hidden, layers
        widths = [dim_x + 1 + dim_s] + [hidden] * layers  # e.g. 26 -> 256 -> 256 -> 256
        blocks = []
        for a, b in pairwise(widths):
            blocks += [nn.Linear(a, b), nn.SiLU()]
        self.net = nn.Sequential(*blocks, nn.Linear(hidden, dim_x))

    def forward(self, x, t, s):
        """x (B, dim_x), t (B, 1), s (B, dim_s) -> velocity (B, dim_x)."""
        return self.net(torch.cat([x, t, s], dim=-1))


def path(z, x1, t, sigma_min):
    """Lipman eq. 22: x_t = (1 - (1 - sigma_min) t) z + t x1; t (B, 1) broadcasts over columns."""
    return (1 - (1 - sigma_min) * t) * z + t * x1


def target_velocity(z, x1, sigma_min):
    """Lipman eq. 23: u_t = d x_t / dt = x1 - (1 - sigma_min) z, the same at every t."""
    return x1 - (1 - sigma_min) * z


def random_pairing(z, x1, s, beta):
    """CLFM: keep the rows as drawn, so z is independent of (x1, s)."""
    return x1


def ot_pairing(z, x1, s, beta):
    """OTFM: x1 reordered so that row k is the OT partner of noise z_k (whose observation is s_k)."""
    cost = torch.cdist(z, x1) ** 2 + torch.cdist(beta * s, beta * s) ** 2  # (B, B)
    _, partner = linear_sum_assignment(cost.detach().cpu().numpy())  # row k -> column partner[k]
    return x1[torch.as_tensor(partner, device=x1.device)]


PAIRINGS = {"clfm": random_pairing, "otfm": ot_pairing}


def batch_loss(model, x1, s, method, cfg: FlowConfig, generator=None):
    """One Monte Carlo estimate of the flow-matching loss on a batch x1 (B, d), s (B, m)."""
    z = torch.randn(x1.shape, generator=generator, device=x1.device)  # noise, one row per pair
    t = torch.rand((len(x1), 1), generator=generator, device=x1.device)  # flow time ~ U[0, 1]
    x1 = PAIRINGS[method](z, x1, s, cfg.beta)
    x_t = path(z, x1, t, cfg.sigma_min)
    return (model(x_t, t, s) - target_velocity(z, x1, cfg.sigma_min)).square().mean()


@torch.no_grad()
def sample(model, s, n_samples, n_steps, generator=None):
    """n_samples draws of x(1) for every row of s (B, m): shape (B, n_samples, dim_x).

    x(0) ~ N(0, I), then n_steps equal RK4 steps of dx/dt = v(x, t, s) from t = 0 to 1.
    """
    s = s.repeat_interleave(n_samples, dim=0)  # (B * n_samples, m), observation by observation
    x = torch.randn((len(s), model.dim_x), generator=generator, device=s.device)
    h = 1.0 / n_steps

    def v(x, t):
        return model(x, torch.full((len(x), 1), t, device=x.device), s)

    for step in range(n_steps):
        t = step * h
        k1 = v(x, t)
        k2 = v(x + 0.5 * h * k1, t + 0.5 * h)
        k3 = v(x + 0.5 * h * k2, t + 0.5 * h)
        k4 = v(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x.reshape(-1, n_samples, model.dim_x)
