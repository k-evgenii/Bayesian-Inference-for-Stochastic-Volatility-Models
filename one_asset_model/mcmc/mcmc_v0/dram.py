"""Delayed Rejection Adaptive Metropolis (DRAM): the sampler, independent of any target.

The sampler draws from a density pi(phi) known only up to a constant, through its log
`log_post(phi)`. It combines two ideas on top of random-walk Metropolis:

* Adaptive Metropolis (Haario, Saksman, Tamminen 2001): the Gaussian proposal covariance
  is learned from the chain's own history, C_t = s_d Cov(phi_1..phi_t) + s_d eps I.
* Delayed rejection (Tierney & Mira 1999; Mira 2001): when the first proposal y1 is
  rejected, a second proposal y2 ~ N(phi, gamma C_t) with gamma < 1 is tried before the
  chain is allowed to stay put. Its acceptance probability is built so that the chain
  stays reversible with respect to pi:

      alpha_2 = min{1, pi(y2) N(y1; y2, C_t) (1 - alpha_1(y2, y1))
                       / [pi(phi) N(y1; phi, C_t) (1 - alpha_1(phi, y1))]}

  (numerator = the reversed path y2 -> y1 (rejected) -> phi, denominator = the path
  actually followed). The second-stage proposal densities cancel because the stage-2
  proposal is a symmetric Gaussian; the first-stage densities do not.

Combined: Haario, Laine, Mira, Saksman (2006), Stat. Comput. 16:339-354. The formulas
follow that paper and Tierney & Mira, not the printed general MH ratio of Wang et al.
(2020), which has the proposal densities inverted.

Pipeline position: stage 2 of the mcmc package (after `config`). `targets.py` supplies
`log_post`; `main.py` calls `run_dram`.

Functions:
    initial_covariance    - C_0 from the prior standard deviations.
    proposal_cholesky     - Cholesky factor of the covariance used at the current step.
    propose               - one Gaussian random-walk proposal.
    log_alpha_first       - log of the ordinary Metropolis acceptance probability.
    log_alpha_second      - log of the delayed-rejection (second-stage) acceptance probability.
    update_moments        - Welford recursion for the running mean and scatter matrix.
    run_dram              - the full chain.
    acceptance_rates      - post-burn acceptance fractions by stage.
    effective_sample_size - batch-means effective sample size per coordinate.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from one_asset_model.mcmc.mcmc_v0.config import DRAMConfig


def initial_covariance(cfg: DRAMConfig, sigma: np.ndarray) -> np.ndarray:
    """C_0 = diag((init_scale * sigma)^2), used until adaptation starts.

    Args:
        cfg: sampler configuration (uses init_scale).
        sigma: (P,) prior standard deviations in phi-space.
    Returns:
        (P, P) diagonal covariance.
    """
    return np.diag((cfg.init_scale * sigma) ** 2)


def proposal_cholesky(
    cfg: DRAMConfig,
    cov_0: np.ndarray,
    running_cov: np.ndarray,
    n_seen: int,
) -> np.ndarray:
    """Lower Cholesky factor of the first-stage covariance C_t for the next proposal.

    Uses C_0 until `adapt_start` states exist (or always when adaptation is off), then
    C_t = s_d * running_cov + s_d * epsilon * I (the epsilon term keeps it positive definite).

    Args:
        cfg: sampler configuration.
        cov_0: (P, P) initial covariance.
        running_cov: (P, P) sample covariance of all states so far (only read when adapting).
        n_seen: number of states in the history (phi_0 included).
    Returns:
        (P, P) lower-triangular L with L L^T = C_t.
    Raises:
        FloatingPointError: if C_t is not positive definite.
    """
    n_parameters = cov_0.shape[0]
    if cfg.use_adapt and n_seen >= cfg.adapt_start:
        s_d = cfg.scale_factor(n_parameters)
        cov = s_d * running_cov + s_d * cfg.epsilon * np.eye(n_parameters)
    else:
        cov = cov_0
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as err:
        raise FloatingPointError(f"proposal covariance not positive definite after {n_seen} states.") from err


def propose(phi: np.ndarray, chol: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaussian random-walk proposal phi + L z with z ~ N(0, I).

    Args:
        phi: (P,) current state.
        chol: (P, P) Cholesky factor of the proposal covariance.
        rng: numpy Generator (consumed in place).
    Returns:
        (P,) proposed state.
    """
    return phi + chol @ rng.standard_normal(phi.shape[0])


def log_alpha_first(logp_x: float, logp_y: float) -> float:
    """log alpha_1(x, y) = min(0, log pi(y) - log pi(x)) for a symmetric proposal.

    The proposal densities cancel for a Gaussian random walk. `logp_y = -inf` (outside the
    support) gives -inf; `logp_x` must be finite (the chain only stands on finite states).

    Args:
        logp_x: log target at the current point (finite).
        logp_y: log target at the candidate (may be -inf).
    Returns:
        log of the acceptance probability, <= 0.
    """
    if not np.isfinite(logp_y):
        return -np.inf
    return min(0.0, logp_y - logp_x)


def log_alpha_second(
    phi: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    logp_x: float,
    logp_y1: float,
    logp_y2: float,
    chol: np.ndarray,
) -> float:
    """log alpha_2(phi, y1, y2), the delayed-rejection acceptance probability.

    Ratio of the probability of the reversed path (start at y2, propose y1 and get it
    rejected, then propose phi) to that of the path followed (start at phi, propose y1 and
    get it rejected, then propose y2). With a symmetric Gaussian second stage the stage-2
    proposal densities cancel; the first-stage densities N(y1; y2, C) and N(y1; phi, C)
    remain (different distances), while their normalising constants cancel.

    Args:
        phi: (P,) current state.
        y1: (P,) rejected first candidate.
        y2: (P,) second candidate.
        logp_x, logp_y1, logp_y2: log target at phi (finite), y1 and y2 (either may be -inf).
        chol: (P, P) lower Cholesky factor of the first-stage covariance C_t.
    Returns:
        log acceptance probability, <= 0 (-inf when the move is impossible).
    """
    if not np.isfinite(logp_y2):
        return -np.inf
    la_forward = log_alpha_first(logp_x, logp_y1)      # log alpha_1(phi, y1) < 0: y1 was rejected
    la_reverse = log_alpha_first(logp_y2, logp_y1)     # log alpha_1(y2, y1): would the reversed first try fail?
    if la_reverse == 0.0 or la_forward == 0.0:
        return -np.inf                                 # reversed path has probability 0 (or forward is degenerate)
    r_reverse = np.linalg.solve(chol, y1 - y2)         # whitened: |r|^2 = (y1-y2)^T C^-1 (y1-y2)
    r_forward = np.linalg.solve(chol, y1 - phi)
    log_ratio = (
        (logp_y2 - logp_x)
        - 0.5 * (r_reverse @ r_reverse - r_forward @ r_forward)
        + np.log(-np.expm1(la_reverse))                # log(1 - alpha_1(y2, y1)); expm1 is exact near 0
        - np.log(-np.expm1(la_forward))                # log(1 - alpha_1(phi, y1))
    )
    return float(min(0.0, log_ratio))


def update_moments(
    mean: np.ndarray, scatter: np.ndarray, phi: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Welford update of the running mean and scatter matrix after appending a state.

    Repeated states (rejections) are counted, exactly as np.cov of the whole history
    would. The sample covariance is scatter / (n - 1).

    Args:
        mean: (P,) mean of the first n - 1 states.
        scatter: (P, P) sum of outer products of deviations from the running mean.
        phi: (P,) the new state.
        n: number of states including `phi` (>= 1).
    Returns:
        (new_mean, new_scatter).
    """
    delta = phi - mean
    new_mean = mean + delta / n
    new_scatter = scatter + np.outer(delta, phi - new_mean)
    return new_mean, new_scatter


def run_dram(
    cfg: DRAMConfig,
    log_post: Callable[[np.ndarray], float],
    phi_0: np.ndarray,
    cov_0: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    """Run one DRAM chain.

    Random numbers are consumed in a fixed order per iteration: z1 (first proposal), u1
    (first accept test), then, only if the first try is rejected and delayed rejection is
    on, z2 and u2. u1 is always drawn so the stream does not depend on the acceptance value.

    Args:
        cfg: sampler configuration.
        log_post: callable (P,) -> float, unnormalised log target; -inf outside the support;
            must be deterministic (a noisy estimate would break the delayed-rejection ratio).
        phi_0: (P,) starting state; must have finite log target.
        cov_0: (P, P) initial proposal covariance.
        rng: numpy Generator (consumed in place).
    Returns:
        dict with
            chain:   (n_steps, P) state after each iteration (phi_0 itself is not stored).
            log_post: (n_steps,) log target of each stored state.
            stage:   (n_steps,) int8; 0 = stayed, 1 = first-stage accept, 2 = second-stage accept.
            n_evals: number of log_post calls after phi_0.
            final_cov: (P, P) last first-stage covariance used.
            final_running_cov: (P, P) sample covariance of phi_0 plus the whole chain.
    Raises:
        ValueError: on shape mismatch or a non-finite log target at phi_0.
        FloatingPointError: if an adapted covariance is not positive definite.
    """
    phi = np.asarray(phi_0, dtype=float).copy()
    n_parameters = phi.shape[0]
    if phi.ndim != 1 or cov_0.shape != (n_parameters, n_parameters):
        raise ValueError("phi_0 must be (P,) and cov_0 (P, P).")
    lp = float(log_post(phi))
    if not np.isfinite(lp):
        raise ValueError("phi_0 has non-finite log posterior.")

    chain = np.empty((cfg.n_steps, n_parameters))
    log_post_values = np.empty(cfg.n_steps)
    stage = np.zeros(cfg.n_steps, dtype=np.int8)
    n_evals = 0

    mean, scatter, n_seen = phi.copy(), np.zeros((n_parameters, n_parameters)), 1    # phi_0 is state 1
    running_cov = np.zeros((n_parameters, n_parameters))                             # undefined until n_seen >= 2
    shrink = np.sqrt(cfg.dr_shrink)                                                  # scales the Cholesky factor

    for t in range(cfg.n_steps):
        chol = proposal_cholesky(cfg, cov_0, running_cov, n_seen)

        y1 = propose(phi, chol, rng)
        lp1 = float(log_post(y1))
        n_evals += 1
        if np.log(rng.random()) < log_alpha_first(lp, lp1):         # log(0) = -inf never accepts; harmless
            phi, lp, stage[t] = y1, lp1, 1
        elif cfg.use_dr:
            y2 = propose(phi, shrink * chol, rng)                   # centred at phi, covariance gamma * C_t
            lp2 = float(log_post(y2))
            n_evals += 1
            if np.log(rng.random()) < log_alpha_second(phi, y1, y2, lp, lp1, lp2, chol):
                phi, lp, stage[t] = y2, lp2, 2

        chain[t], log_post_values[t] = phi, lp
        n_seen += 1
        mean, scatter = update_moments(mean, scatter, phi, n_seen)
        running_cov = scatter / (n_seen - 1)

    return {
        "chain": chain,
        "log_post": log_post_values,
        "stage": stage,
        "n_evals": n_evals,
        "final_cov": chol @ chol.T,
        "final_running_cov": running_cov,
    }


def acceptance_rates(stage: np.ndarray, n_burn: int) -> dict[str, float]:
    """Post-burn fraction of iterations accepted at each stage.

    Args:
        stage: (n_steps,) stage array from `run_dram`.
        n_burn: iterations to discard.
    Returns:
        dict with `first`, `second` (fractions of ALL post-burn steps, not conditional)
        and `total` = first + second.
    """
    s = stage[n_burn:]
    first, second = float(np.mean(s == 1)), float(np.mean(s == 2))
    return {"first": first, "second": second, "total": first + second}


def effective_sample_size(x: np.ndarray) -> np.ndarray:
    """Batch-means effective sample size per coordinate (Flegal, Haran & Jones 2008).

    Splits the chain into b = floor(sqrt(n)) equal batches; ESS = n * var(x) / (m * var(batch means))
    with m the batch length. The result is clipped to [1, n].

    Args:
        x: (n, P) post-burn samples.
    Returns:
        (P,) effective sample sizes.
    """
    n = x.shape[0]
    n_batches = int(np.sqrt(n))
    m = n // n_batches                                              # batch length; the remainder is dropped
    batch_means = x[: n_batches * m].reshape(n_batches, m, -1).mean(axis=1)    # (b, P)
    ess = n * x.var(axis=0, ddof=1) / (m * batch_means.var(axis=0, ddof=1))
    return np.clip(ess, 1.0, n)
