"""Three MCMC samplers for pi(x) proportional to exp(-L(x)): AM, DR and DRAM, as in their papers.

All three use Gaussian random-walk proposals y = x + chol(C) z, z ~ N(0, I).

    AM    Haario, Saksman & Tamminen (2001), An adaptive Metropolis algorithm, Bernoulli 7(2).
          One try per step; the proposal covariance C_t is learned from the chain's history.
    DR    Tierney & Mira (1999); Mira (2001). Up to two tries per step: if the first try is
          rejected, a smaller second try from the same point. The covariance C_0 stays fixed.
    DRAM  Haario, Laine, Mira & Saksman (2006), DRAM: efficient adaptive MCMC, Stat. Comput. 16.
          DR's two tries, with AM's learned covariance.

A sampler only calls the loss L(x) (see loss.py); pi(y)/pi(x) = exp(L(x) - L(y)).

Layout: 1. init (SamplerConfig, ChainRecord), 2. algorithms: one step (acceptance
probabilities, covariance update, one MH step, one DR step), 2. algorithms: the three samplers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- 1. init: settings and storage of one chain ------------------------------------------


@dataclass(frozen=True)
class SamplerConfig:
    """Settings shared by AM, DR and DRAM."""

    n_iter: int = 50_000  # iterations; the chain has n_iter + 1 states (x_0 included)
    t0: int = 1000  # AM: iterations 1..t0 use C_0, adaptation starts after
    eps: float = 1e-12  # AM: s_d * eps * I keeps C_t invertible (posterior variances are >= 4e-8)
    dr_scale: float = 5.0  # DR: second-try step = first-try step / dr_scale (mcmcstat's default drscale)
    seed: int = 0
    cov_every: int = 1000  # record the proposal covariance every cov_every iterations (for plots)


class ChainRecord:
    """Everything one chain produces, in pre-allocated arrays; row 0 of chain and loss is x_0."""

    def __init__(self, cfg: SamplerConfig, x0, loss_x0, C0):
        n, d = cfg.n_iter, x0.size
        self.cov_every = cfg.cov_every
        self.chain = np.empty((n + 1, d))
        self.loss = np.empty(n + 1)
        self.stage = np.zeros(n, dtype=np.int8)  # 0 stayed, 1 first try accepted, 2 second try accepted
        self.first_try = np.empty((n, d))  # every y1 proposed
        self.second_try = np.full((n, d), np.nan)  # every y2 proposed; NaN when there was no second try
        self.cov_trace = np.empty((n // cfg.cov_every + 1, d, d))  # proposal covariance at t = 0, 1000, ...
        self.chain[0], self.loss[0], self.cov_trace[0] = x0, loss_x0, C0

    def add(self, t, x, loss_x, stage, y1, y2, C):
        """Store iteration t (1..n): the new state, its loss, how it was reached, the tries, C_t."""
        self.chain[t], self.loss[t] = x, loss_x
        self.stage[t - 1], self.first_try[t - 1], self.second_try[t - 1] = stage, y1, y2
        if t % self.cov_every == 0:
            self.cov_trace[t // self.cov_every] = C

    def as_dict(self) -> dict:
        return {"chain": self.chain, "loss": self.loss, "stage": self.stage, "first_try": self.first_try,
                "second_try": self.second_try, "cov_trace": self.cov_trace}


# --- 2. algorithms: one step ----------------------------------------------------------------


def metropolis_prob(loss_x, loss_y):
    """alpha_1(x, y) = min(1, pi(y)/pi(x)) = min(1, exp(L(x) - L(y))), for a symmetric proposal."""
    return np.exp(min(0.0, loss_x - loss_y))


def dr_prob(x, y1, y2, loss_x, loss_y1, loss_y2, C_inv):
    """alpha_2(x, y1, y2), the acceptance probability of the second try (Tierney & Mira 1999).

        alpha_2 = min{1, pi(y2) q1(y1|y2) (1 - alpha_1(y2, y1)) / [pi(x) q1(y1|x) (1 - alpha_1(x, y1))]}

    The path x -> (y1 rejected) -> y2 is made exactly as likely as the reversed path
    y2 -> (y1 rejected) -> x, so the chain stays reversible. q1(y1|a) = N(y1; a, C) is the
    first-try density; the second-try densities N(y2; x, C/s^2) = N(x; y2, C/s^2) cancel.
    Called after y1 was rejected, so alpha_1(x, y1) < 1.
    """
    reverse_reject = 1.0 - metropolis_prob(loss_y2, loss_y1)  # 1 - alpha_1(y2, y1)
    if reverse_reject == 0.0:
        return 0.0  # from y2 the first try y1 would surely be accepted: the reversed path is impossible
    forward_reject = 1.0 - metropolis_prob(loss_x, loss_y1)  # 1 - alpha_1(x, y1)
    d_rev, d_fwd = y1 - y2, y1 - x
    log_q_ratio = -0.5 * (d_rev @ C_inv @ d_rev - d_fwd @ C_inv @ d_fwd)  # log q1(y1|y2) - log q1(y1|x)
    log_ratio = (loss_x - loss_y2) + log_q_ratio + np.log(reverse_reject) - np.log(forward_reject)
    return np.exp(min(0.0, log_ratio))


def update_mean_cov(mean, cov, count, x):
    """Mean and sample covariance of `count` states, updated with one more state x.

    Welford's recursion: the same numbers as np.mean / np.cov of the whole history (the AM
    paper's recursion for Cov(x_0..x_t), without its cancellation error).
    """
    new_mean = mean + (x - mean) / (count + 1)
    new_cov = ((count - 1) * cov + np.outer(x - mean, x - new_mean)) / count
    return new_mean, new_cov


def adapted_cov(cov_history, eps):
    """AM's proposal covariance C_t = s_d Cov(x_0..x_{t-1}) + s_d eps I, with s_d = 2.4^2 / d."""
    d = cov_history.shape[0]
    s_d = 2.4**2 / d  # Gelman, Roberts & Gilks (1996)
    return s_d * cov_history + s_d * eps * np.eye(d)


def mh_step(x, loss_x, C, loss, rng):
    """One Metropolis step: try y ~ N(x, C), accept with alpha_1. Returns (x, L(x), stage 0/1, y, L(y))."""
    y = x + np.linalg.cholesky(C) @ rng.standard_normal(x.size)
    loss_y = loss(y)
    if rng.random() < metropolis_prob(loss_x, loss_y):
        return y, loss_y, 1, y, loss_y
    return x, loss_x, 0, y, loss_y


def dr_step(x, loss_x, C, dr_scale, loss, rng):
    """One delayed-rejection step. Returns (x, L(x), stage 0/1/2, y1, y2); y2 is NaN if not tried."""
    x_new, loss_new, stage, y1, loss_y1 = mh_step(x, loss_x, C, loss, rng)  # first try: an ordinary MH step
    if stage == 1:
        return x_new, loss_new, 1, y1, np.full(x.size, np.nan)
    y2 = x + np.linalg.cholesky(C / dr_scale**2) @ rng.standard_normal(x.size)  # second try: smaller, from x
    loss_y2 = loss(y2)
    if rng.random() < dr_prob(x, y1, y2, loss_x, loss_y1, loss_y2, np.linalg.inv(C)):
        return y2, loss_y2, 2, y1, y2
    return x, loss_x, 0, y1, y2


# --- 2. algorithms: the three samplers ------------------------------------------------------


def am(loss, x0, C0, cfg: SamplerConfig) -> dict:
    """Adaptive Metropolis (Haario, Saksman & Tamminen 2001)."""
    rng = np.random.default_rng(cfg.seed)
    record = ChainRecord(cfg, x0, loss(x0), C0)
    x, loss_x = x0, record.loss[0]
    mean, cov = x0.copy(), np.zeros((x0.size, x0.size))  # mean and covariance of the history x_0..x_{t-1}
    for t in range(1, cfg.n_iter + 1):
        C = C0 if t <= cfg.t0 else adapted_cov(cov, cfg.eps)  # 1. C_t
        x, loss_x, stage, y, _ = mh_step(x, loss_x, C, loss, rng)  # 2-3. propose, accept or stay
        mean, cov = update_mean_cov(mean, cov, t, x)  # 4. the history is now x_0..x_t
        record.add(t, x, loss_x, stage, y, np.full(x0.size, np.nan), C)
    return record.as_dict()


def dr(loss, x0, C0, cfg: SamplerConfig) -> dict:
    """Delayed rejection with two tries (Tierney & Mira 1999; Mira 2001); C_0 stays fixed."""
    rng = np.random.default_rng(cfg.seed)
    record = ChainRecord(cfg, x0, loss(x0), C0)
    x, loss_x = x0, record.loss[0]
    for t in range(1, cfg.n_iter + 1):
        x, loss_x, stage, y1, y2 = dr_step(x, loss_x, C0, cfg.dr_scale, loss, rng)
        record.add(t, x, loss_x, stage, y1, y2, C0)
    return record.as_dict()


def dram(loss, x0, C0, cfg: SamplerConfig) -> dict:
    """Delayed rejection adaptive Metropolis (Haario, Laine, Mira & Saksman 2006): DR tries with AM's C_t."""
    rng = np.random.default_rng(cfg.seed)
    record = ChainRecord(cfg, x0, loss(x0), C0)
    x, loss_x = x0, record.loss[0]
    mean, cov = x0.copy(), np.zeros((x0.size, x0.size))
    for t in range(1, cfg.n_iter + 1):
        C = C0 if t <= cfg.t0 else adapted_cov(cov, cfg.eps)  # AM step 1
        # first try with C_t, second with C_t / s^2
        x, loss_x, stage, y1, y2 = dr_step(x, loss_x, C, cfg.dr_scale, loss, rng)
        mean, cov = update_mean_cov(mean, cov, t, x)  # AM step 4
        record.add(t, x, loss_x, stage, y1, y2, C)
    return record.as_dict()


SAMPLERS = {"am": am, "dr": dr, "dram": dram}
