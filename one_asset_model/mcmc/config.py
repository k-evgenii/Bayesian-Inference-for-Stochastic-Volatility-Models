"""Configuration of the DRAM sampler: every tuning constant of an MCMC run in one place.

A run is fully described by a `DRAMConfig` plus the target (log posterior) it samples.
Configs are frozen (immutable) and can be saved to and loaded from JSON with
`to_dict` / `from_dict`, so any chain can be regenerated from its saved config.

Pipeline position: first stage of the mcmc package. `dram.py` reads all its settings
from this object; `main.py` ties config, target and sampler together.

Classes:
    DRAMConfig - chain length, burn-in, seed, initial proposal size, adaptation and
                 delayed-rejection settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DRAMConfig:
    """Settings of the Delayed Rejection Adaptive Metropolis sampler.

    Setting `use_dr = False` gives adaptive Metropolis (Haario et al. 2001);
    `use_adapt = False` gives delayed-rejection Metropolis with a fixed proposal;
    both False give the textbook random-walk Metropolis-Hastings.

    Attributes:
        n_steps: chain length (number of iterations, burn-in included).
        n_burn: initial iterations discarded in summaries; the stored chain is complete.
        seed: master seed; `main._streams` spawns independent chain / reference generators.
        init_scale: initial proposal sd as a fraction of the prior sd per coordinate,
            C_0 = diag((init_scale * sigma_prior)^2). Small: adaptation fixes it later.
        adapt_start: the covariance is adapted once this many states exist (N_t in
            Wang et al.); before that C_0 is used. >= 2 because a covariance needs 2 points.
        cov_scale: s_d, the scale of the adapted covariance C_t = s_d Cov + s_d eps I;
            None means the Gelman et al. (1996) optimum 2.4^2 / dimension.
        epsilon: tiny constant keeping C_t positive definite (added as s_d * eps * I).
        dr_shrink: gamma in (0, 1); the second-stage proposal covariance is gamma * C_t,
            i.e. a smaller, more cautious step tried after the first one is rejected.
        use_dr: whether a rejected first proposal gets a second, shrunken try.
        use_adapt: whether the proposal covariance is learned from the chain.
    """

    n_steps: int = 20_000
    n_burn: int = 5_000
    seed: int = 0
    init_scale: float = 0.1
    adapt_start: int = 500
    cov_scale: float | None = None
    epsilon: float = 1e-6
    dr_shrink: float = 0.2
    use_dr: bool = True
    use_adapt: bool = True

    def __post_init__(self) -> None:
        """Validate every field; fail at construction rather than inside the chain."""
        if self.n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")
        if not 0 <= self.n_burn < self.n_steps:
            raise ValueError("n_burn must satisfy 0 <= n_burn < n_steps.")
        if self.init_scale <= 0:
            raise ValueError("init_scale must be positive.")
        if self.adapt_start < 2:
            raise ValueError("adapt_start must be at least 2 (covariance of < 2 points is undefined).")
        if self.cov_scale is not None and self.cov_scale <= 0:
            raise ValueError("cov_scale must be positive (or None for 2.4^2 / dimension).")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if not 0 < self.dr_shrink < 1:
            raise ValueError("dr_shrink must lie strictly between 0 and 1.")

    def scale_factor(self, n_parameters: int) -> float:
        """s_d: `cov_scale` if given, else the Gelman et al. (1996) value 2.4^2 / dimension.

        Args:
            n_parameters: dimension P of the sampled vector.
        Returns:
            The multiplier applied to the empirical covariance.
        """
        return self.cov_scale if self.cov_scale is not None else 2.4**2 / n_parameters

    def to_dict(self) -> dict:
        """Plain flat dict (dataclasses.asdict), safe to dump as JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> DRAMConfig:
        """Inverse of `to_dict`; all fields are scalars, so `**d` rebuilds an equal config.

        Args:
            d: dict as produced by `to_dict` (possibly after a json dump/load).
        Returns:
            A DRAMConfig equal to the original.
        """
        return cls(**d)
