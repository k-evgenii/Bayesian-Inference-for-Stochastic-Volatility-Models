"""Chain diagnostics: plain formulas on the arrays a sampler returns (no plotting, no reports).

Burn-in is the first half of the chain (Gelman et al., BDA3, ch. 11). The effective sample
size uses batch means (Flegal, Haran & Jones 2008, Markov chain Monte Carlo: can we trust
the third significant figure?, Statistical Science 23(2)).

Layout: 1. init (nothing), 2. algorithms (the formulas), 3. wrappers (none).
"""

from __future__ import annotations

import numpy as np

# --- 2. algorithms: the formulas ----------------------------------------------------------


def discard_first_half(x):
    """Burn-in: drop the first half of the chain x (n, d); the rest has n - n // 2 rows."""
    return x[len(x) // 2 :]


def acceptance_rate(stage) -> float:
    """Fraction of iterations that moved (stage > 0); stage is (n,) with values 0, 1, 2."""
    return float(np.mean(stage > 0))


def effective_sample_size(x):
    """Batch means ESS per coordinate: n var(x) / (m var(batch means)); x is (n, d), result (d,)."""
    n = len(x)
    b = int(np.sqrt(n))  # number of batches
    m = n // b  # batch length; the remainder at the end is dropped
    batch_means = x[: b * m].reshape(b, m, -1).mean(axis=1)  # (b, d)
    return n * x.var(axis=0, ddof=1) / (m * batch_means.var(axis=0, ddof=1))


def mcse(x):
    """Monte Carlo standard error of the chain mean, sd(x) / sqrt(ESS); x is (n, d), result (d,)."""
    return x.std(axis=0, ddof=1) / np.sqrt(effective_sample_size(x))


def loss_evaluations(second_try) -> int:
    """Calls of L: x_0, one per iteration (first try), one per second try; second_try is (n, d)."""
    n_second = int(np.sum(~np.isnan(second_try).any(axis=1)))
    return 1 + len(second_try) + n_second
