"""Configuration objects: every modelling assumption of a simulation run in one place.

A run is fully described by a `SimulationConfig` plus its seed. Configs are frozen
(immutable) and can be saved to and loaded from JSON with `to_dict` / `from_dict`,
so any dataset can be regenerated from its saved config.

Defaults reproduce `one_asset_model/legacy/data_generation_underlying.py` exactly.

Pipeline position: first stage. `prior.py`, `simulation.py` and `strike_grid.py` all
read their settings from these objects; `main.py` ties them together.

Classes:
    PriorConfig       - ranges / log-scale flags / truncation of the parameter prior.
    TimeGridConfig    - Euler time grid (horizon, steps per day, trading-day calendar).
    MarketConfig      - spot price S_0 and risk-neutral drift.
    OptionGridConfig  - option maturities and standardised-moneyness grid.
    SimulationConfig  - the top-level bundle (seed, n_paths, n_assets + the four above),
                        with JSON round-trip via `to_dict` / `from_dict`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class PriorConfig:
    """Truncated Gaussian prior on the Heston parameters.

    Each parameter is mapped to phi-space (log for positive parameters, identity for
    rho). Its range [lo, hi] is placed at mu -/+ sigma in phi-space, and draws are
    truncated to |z| <= `truncation` standard deviations.

    Attributes:
        names: parameter names, in the column order used by every parameter array.
        ranges: (lo, hi) per parameter in physical units; same order as `names`.
        log_params: names of the parameters that live on a log scale in phi-space.
        truncation: cut-off in standard deviations (z-score) for the truncated Gaussian.
    """

    names: tuple[str, ...] = ("v_0", "kappa", "theta", "xi", "rho")
    ranges: tuple[tuple[float, float], ...] = (
        (0.05, 0.50),   # v_0
        (0.05, 5.00),   # kappa
        (0.01, 0.50),   # theta
        (0.05, 1.50),   # xi
        (-0.95, 0.10),  # rho
    )
    log_params: tuple[str, ...] = ("v_0", "kappa", "theta", "xi")
    truncation: float = 1.0

    def __post_init__(self) -> None:
        """Validate consistency of names, ranges, log_params and truncation."""
        if len(self.names) != len(self.ranges):
            raise ValueError("names and ranges must have the same length.")
        if any(lo >= hi for lo, hi in self.ranges):
            raise ValueError("every range must satisfy lo < hi.")
        if not set(self.log_params) <= set(self.names):
            raise ValueError("log_params must be a subset of names.")
        if self.truncation <= 0:
            raise ValueError("truncation must be positive.")


@dataclass(frozen=True)
class TimeGridConfig:
    """Euler time grid measured in whole trading days.

    The horizon is `horizon_days` full trading days, each split into `steps_per_day`
    Euler steps, so the grid always has a whole number of steps (no rounding).
    Default: 567 days = 2.25 years exactly (567 = 9 * 63; d / 252 has a finite
    decimal only when d is a multiple of 63), just beyond the longest option
    maturity (2 years).

    Attributes:
        horizon_days: simulation length in trading days.
        trading_days_per_year: calendar convention (252) converting days to years.
        steps_per_day: Euler sub-steps per trading day.
    """

    horizon_days: int = 567
    trading_days_per_year: int = 252
    steps_per_day: int = 4          # 4 Euler sub-steps per trading day -> dt = 1/1008

    def __post_init__(self) -> None:
        """Check that all three integers are positive."""
        if min(self.horizon_days, self.trading_days_per_year, self.steps_per_day) <= 0:
            raise ValueError("horizon_days, trading_days_per_year and steps_per_day must be positive.")

    @property
    def steps_per_year(self) -> int:
        """Euler steps per year = trading_days_per_year * steps_per_day (so dt = 1 / this)."""
        return self.trading_days_per_year * self.steps_per_day

    @property
    def n_steps(self) -> int:
        """Total number of Euler steps = horizon_days * steps_per_day (grid has n_steps + 1 points)."""
        return self.horizon_days * self.steps_per_day

    @property
    def horizon(self) -> float:
        """Horizon in years."""
        return self.horizon_days / self.trading_days_per_year


@dataclass(frozen=True)
class MarketConfig:
    """Market inputs shared by all paths: spot S_0 and drift (r - q under Q).

    Attributes:
        S_0: initial asset price (> 0); 1.0 means prices are relative to spot.
        drift: continuously compounded risk-neutral drift r - q per year (0 = martingale S).
    """

    S_0: float = 1.0
    drift: float = 0.0

    def __post_init__(self) -> None:
        """Check S_0 > 0."""
        if self.S_0 <= 0:
            raise ValueError("S_0 must be positive.")


@dataclass(frozen=True)
class OptionGridConfig:
    """Where options are quoted: maturities tau (years) x standardised moneyness z.

    Strike K = S_0 e^{r tau} exp(z sigma_ref sqrt(tau)): z counts reference standard
    deviations of the log-price over tau (see strike_grid.py).

    Attributes:
        maturities: option maturities tau in years (roughly 2.5 weeks to 2 years).
        z_grid: standardised moneyness values; z = 0 is at-the-money-forward.
    """

    maturities: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 1.00, 2.00)
    z_grid: tuple[float, ...] = (-2.0, -1.25, -0.5, 0.0, 0.5, 1.25, 2.0)

    def __post_init__(self) -> None:
        """Check all maturities are positive."""
        if min(self.maturities) <= 0:
            raise ValueError("maturities must be positive.")


@dataclass(frozen=True)
class SimulationConfig:
    """Everything needed to reproduce one simulation run.

    Attributes:
        seed: master seed; `main.generate` spawns independent prior / path streams from it.
        n_paths: number of simulated parameter draws / paths.
        n_assets: size of the asset axis A in every array (only 1 is supported).
        prior, grid, market, options: the sub-configs defined above.
    """

    seed: int = 42
    n_paths: int = 1000
    n_assets: int = 1   # every array carries an asset axis; > 1 needs cross-asset correlation (not built yet)
    prior: PriorConfig = field(default_factory=PriorConfig)
    grid: TimeGridConfig = field(default_factory=TimeGridConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    options: OptionGridConfig = field(default_factory=OptionGridConfig)

    def __post_init__(self) -> None:
        """Cross-check: grid covers the longest maturity; n_paths >= 1; n_assets == 1."""
        if self.grid.horizon < max(self.options.maturities):
            raise ValueError("the time grid must reach the longest option maturity.")
        if self.n_paths < 1:
            raise ValueError("n_paths must be a positive integer.")
        if self.n_assets != 1:
            raise NotImplementedError("only n_assets = 1 for now (cross-asset correlation not built yet).")

    def to_dict(self) -> dict:
        """Plain nested dict (dataclasses.asdict), safe to dump as JSON.

        Nested configs become nested dicts; tuples stay tuples here and become lists
        only after a JSON round-trip (which `from_dict` undoes).
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SimulationConfig:
        """Inverse of `to_dict` (JSON turns tuples into lists, so convert them back).

        Args:
            d: nested dict as produced by `to_dict` (possibly after json dump/load).
        Returns:
            A SimulationConfig equal to the original (tuples restored, so == holds).
        """
        p = d["prior"]
        prior = PriorConfig(
            names=tuple(p["names"]),
            ranges=tuple(tuple(r) for r in p["ranges"]),
            log_params=tuple(p["log_params"]),
            truncation=p["truncation"],
        )
        return cls(
            seed=d["seed"],
            n_paths=d["n_paths"],
            n_assets=d["n_assets"],
            prior=prior,
            grid=TimeGridConfig(**d["grid"]),
            market=MarketConfig(**d["market"]),
            options=OptionGridConfig(
                maturities=tuple(d["options"]["maturities"]),
                z_grid=tuple(d["options"]["z_grid"]),
            ),
        )
