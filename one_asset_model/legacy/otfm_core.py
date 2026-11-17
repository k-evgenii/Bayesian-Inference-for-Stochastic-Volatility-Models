"""Optimal-transport conditional flow matching (OTFM) for Heston posteriors.

This file is the algorithm only: transforms, network, loss, sampler. Loading
datasets, splitting, training loops and evaluation live in ``otfm_train.py``.

=============================================================================
1. The inference problem
=============================================================================

For every simulated economy ``j`` the dataset (``one_asset_model/legacy/dataset.py``) holds

    theta_j  = (v_0, kappa, theta, xi, rho)      Heston parameters   (5,)
    S_j      = (S_0, ..., S_T)                   daily spot path     (T,)
    C_j      = C(t, K, tau) / S_t                option surfaces     (T, 6, 7)

with T = 757 daily observation dates (3 years) and a 6 maturity x 7 strike grid
of freshly issued calls on every date. The goal is the conditional posterior

    p(theta | S_hat, C_hat),

where the hats mean "observed with noise". The latent variance path v_t is
deliberately NOT given to the network: it is not observable in a real
calibration.

=============================================================================
2. The method (Lipman et al., arXiv:2210.02747, equations 22 and 23)
=============================================================================

Work in transformed parameter coordinates x in R^5. Draw a Gaussian base
sample x_0 ~ N(0, I). The straight conditional optimal-transport path from
x_0 to a target x_1 (a transformed training parameter vector) is

    x_t = (1 - (1 - sigma_min) t) x_0 + t x_1,            t in [0, 1]   (22)

whose constant velocity is u_t = x_1 - (1 - sigma_min) x_0. A network
v_phi(t, x, observation) is regressed onto that velocity:

    L(phi) = E_{t, (theta, obs), x_0} || v_phi(t, x_t, obs) - u_t ||^2   (23)

The expectation runs over t ~ U[0, 1], x_0 ~ N(0, I) and training pairs
(theta, obs) from the joint simulator, so v_phi learns the velocity field of a
flow that carries N(0, I) onto the posterior given ``obs``. After training,
posterior samples come from integrating

    dx/dt = v_phi(t, x, obs),   x(0) ~ N(0, I),   t from 0 to 1,

and mapping x(1) back to physical parameters. ``sigma_min`` is the small
standard deviation kept at t = 1 (0 means the target is a point mass).

Not included: the minibatch optimal-transport *coupling* of Tong et al.
(arXiv:2302.00482). Here "OT" refers to the optimal-transport displacement
map between a Gaussian and a point, which is what equation (23) uses.

=============================================================================
3. How this maps onto the supervisor's notes (docs/asset_model_cfm_notes.tex)
=============================================================================

    notes                                   code
    --------------------------------------  ----------------------------------
    theta_j ~ pi'(theta)                    sample_parameters / dataset.py,
                                            Feller floor 2*kappa*theta/xi^2 >= 0.1
    simulate the SDE                        euler_maruyama_sim (dt = 1/1008)
    S_hat = S + eps, eps ~ N(0, sigma^2)    add_observation_noise, applied
                                            freshly to every training batch
    D_train = {(theta_j, S_hat_j)}          (physical_parameters, condition)
    x_1^i = theta^i                         BoundedParameterTransform.forward
    v_NN(x_t, S_hat, t)                     ConditionalVectorField.forward
    "conditionally on S_hat"                the condition tensor
    equation (23) of the CFM paper          otfm_loss

Open points in the notes, and what the code does about them:

* "x_0^i := sigma_noise" is marked TODO(confirm) in the notes. Equation (23)
  uses x_0 ~ N(0, I) and lets a small ``sigma_min`` play the role of the
  terminal noise, so that is what is implemented. If the intent was a
  different base scale, ``otfm_loss`` is the only place to change.
* The notes write the noise as additive on S. Spot levels in this dataset span
  8e-6 to 20, so an absolute additive error would swamp the low paths; the
  spot noise is therefore relative (S * exp(sigma * eps)). Surface prices C/S
  get additive noise as in the notes.
* The noise scale is a free experimental knob here. On real data the notes
  suggest estimating it from within-day variation averaged over one year.
* The notes' likelihood sums over assets m = 0..d. This code is single-asset
  (d = 1). Multi-asset would add per-asset spot and surface channels to the
  condition tensor (d * (1 + M*K) + 2 channels); nothing else changes.
* The Gaussian log-likelihood in the notes is what the MCMC baseline will use;
  OTFM never evaluates it.

=============================================================================
4. Design decisions and what the measurements on the 10k Fourier dataset showed
=============================================================================

* Parameter transform: logit of the physical interval. After the logit the
  five coordinates have standard deviation 1.7 to 1.9, near-zero skew and
  excess kurtosis 0.7 to 1.8 (a log-then-logit variant was no better).
* Surface inputs are standardised per (maturity, strike) cell. The raw
  z-scores are heavy tailed (max |z| = 23, 0.3% beyond 5); ``asinh`` after
  standardisation would bring the maximum to 3.8. It is an option
  (``compress``), OFF by default: a 150-epoch ablation on the 10k dataset
  found no measurable difference (validation loss 0.266 without vs 0.277
  with, per-parameter metrics within one-seed noise).
* Invalid pricing states (``valid == False``) are zeroed and flagged, never
  fed to the network, and excluded from the normalisation statistics.
* A 757-step history is too long to feed an MLP, so a strided residual
  convolutional encoder summarises it by mean and max pooling over time.
  Mean/max pooling is order blind, so the first and last encoder positions can
  be appended (``edge_features``). Also OFF by default: the same ablation
  showed no gain (v_0 is recovered with R^2 = 0.998 either way; validation
  loss 0.274 without vs 0.277 with). Both are single-seed comparisons.

=============================================================================
5. Shapes
=============================================================================

    physical_parameters   (B, 5)
    spot_paths            (B, T)
    option_surfaces       (B, T, M, K)    M = 6, K = 7
    valid                 (B, T)          bool
    condition             (B, 1 + M*K + 2, T) = (B, 45, T)
    flow coordinates      (B, 5)
    posterior samples     (n_samples, 5)  physical units, inside the prior box

The posterior is only defined inside the prior box and the sampler cannot
leave it. The Feller floor of the dataset prior is a further constraint that
the flow learns from data but does not enforce; ``otfm_train.evaluate``
reports how often posterior samples break it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from one_asset_model.legacy.data_generation_underlying import PARAM_NAMES, PARAM_RANGES

# One source of truth: the same names, order and bounds that generate the data.
PARAMETER_NAMES = tuple(PARAM_NAMES)
DEFAULT_LOWER_BOUNDS = tuple(PARAM_RANGES[name][0] for name in PARAM_NAMES)
DEFAULT_UPPER_BOUNDS = tuple(PARAM_RANGES[name][1] for name in PARAM_NAMES)


# =============================================================================
# 1. Transform bounded Heston parameters to an unconstrained Euclidean space
# =============================================================================


class BoundedParameterTransform(nn.Module):
    """Map bounded physical parameters to/from an unconstrained space.

    Flow matching is easiest in R^d, but every Heston parameter has a finite
    prior interval. For each component we first map

        physical interval (lower, upper) -> unit interval (0, 1)

    and then apply the logit transform

        logit(z) = log(z) - log(1 - z),

    followed by standardisation with ``mean`` and ``std``. The inverse uses a
    sigmoid, so every generated parameter is automatically inside its original
    prior bounds.

    ``mean`` and ``std`` must be computed from the transformed TRAINING
    parameters only (use ``fit``). They make the five coordinates comparable in
    scale, which matters because the loss averages over coordinates.

    Values closer than ``epsilon`` to a bound are clamped before the logit, so
    the transform never returns infinities.
    """

    def __init__(
        self,
        lower: Tensor,
        upper: Tensor,
        mean: Tensor,
        std: Tensor,
        epsilon: float = 1e-6,
    ) -> None:
        """Store bounds and standardisation constants.

        Args:
            lower, upper: (d,) physical prior bounds (upper > lower).
            mean, std: (d,) mean and standard deviation of the logit-transformed
                training parameters (std > 0); see ``fit``.
            epsilon: clamp distance from the unit-interval ends, which keeps
                the logit finite (logit(1e-6) is about -13.8).
        """
        super().__init__()
        if lower.shape != upper.shape or lower.shape != mean.shape or lower.shape != std.shape:
            raise ValueError("lower, upper, mean and std must have identical shapes")
        if torch.any(upper <= lower):
            raise ValueError("every upper bound must be greater than its lower bound")
        if torch.any(std <= 0):
            raise ValueError("all standard deviations must be positive")

        # Buffers move with the model between CPU/GPU and are saved in
        # state_dict, but are not trainable.
        self.register_buffer("lower", lower)
        self.register_buffer("upper", upper)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.epsilon = epsilon

    @staticmethod
    def fit(
        training_parameters: Tensor,
        lower: Tensor,
        upper: Tensor,
        epsilon: float = 1e-6,
    ) -> BoundedParameterTransform:
        """Fit the standardisation constants using training parameters only.

        Args:
            training_parameters: (N, d) physical parameters of the training split.
            lower, upper: (d,) prior bounds.
            epsilon: clamp distance from the bounds before the logit.

        Returns:
            A BoundedParameterTransform whose ``forward`` maps the training
            parameters to zero mean and unit standard deviation per column.
        """
        unit = (training_parameters - lower) / (upper - lower)      # -> (0, 1)
        unit = unit.clamp(epsilon, 1.0 - epsilon)
        # log1p(-u) = log(1 - u), accurate for small u.
        unconstrained = torch.log(unit) - torch.log1p(-unit)        # logit
        mean = unconstrained.mean(dim=0)
        std = unconstrained.std(dim=0).clamp_min(1e-6)              # guard against a constant column
        return BoundedParameterTransform(lower, upper, mean, std, epsilon)

    def forward(self, physical_parameters: Tensor) -> Tensor:
        """Physical Heston parameters -> standardised flow coordinates.

        Computes ((logit((theta - lower) / (upper - lower))) - mean) / std.
        Input and output have shape (..., d).
        """
        unit = (physical_parameters - self.lower) / (self.upper - self.lower)
        unit = unit.clamp(self.epsilon, 1.0 - self.epsilon)
        unconstrained = torch.log(unit) - torch.log1p(-unit)
        return (unconstrained - self.mean) / self.std

    def inverse(self, flow_coordinates: Tensor) -> Tensor:
        """Standardised flow coordinates -> bounded physical parameters.

        Undoes ``forward``: un-standardise, apply the sigmoid (the inverse of
        the logit) and rescale to (lower, upper). Any real input lands strictly
        inside the prior box. Shape (..., d) in and out.
        """
        unconstrained = flow_coordinates * self.std + self.mean
        unit = torch.sigmoid(unconstrained)
        return self.lower + unit * (self.upper - self.lower)


# =============================================================================
# 2. Observation noise, normalisation, and arrangement of the observed series
# =============================================================================


@dataclass(frozen=True)
class ObservationNoise:
    """Observation-noise model applied to the clean simulated data.

    spot_sigma:
        Relative noise on the spot: S_hat = S * exp(spot_sigma * eps). This
        keeps spots positive and is scale free, unlike an absolute additive
        error (spot levels in the dataset range from 8e-6 to 20).
    surface_sigma:
        Absolute additive noise on the normalised prices:
        (C/S)_hat = C/S + surface_sigma * eps. For orientation, the Monte
        Carlo labeller's own standard error has median 9e-4, and the standard
        deviation of a price cell ranges from 4e-3 (far out of the money,
        short dated) to 8e-2 (long dated), so 1e-3 hides much of the far
        out-of-the-money information while leaving at-the-money prices almost
        untouched. Prices are NOT clamped at zero, in keeping with the
        Gaussian likelihood in the supervisor's notes.

    eps ~ N(0, 1), independent across dates, cells and samples.
    """

    spot_sigma: float = 0.0
    surface_sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.spot_sigma < 0 or self.surface_sigma < 0:
            raise ValueError("noise scales must be non-negative")


def add_observation_noise(
    spot_paths: Tensor,
    option_surfaces: Tensor,
    noise: ObservationNoise,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Return noisy copies of (spot_paths, option_surfaces).

    Call this on every training batch with fresh randomness: the network then
    never sees the same noisy realisation twice, which is the on-the-fly
    equivalent of the notes' D_train = {(theta_j, S_hat_theta_j)}. For a
    reproducible validation set pass a seeded ``generator`` on the same device.
    The first spot S_0 is noisy too, as it would be in a real observation.
    """
    if noise.spot_sigma > 0:
        eps = torch.randn(
            spot_paths.shape, generator=generator, device=spot_paths.device, dtype=spot_paths.dtype
        )
        spot_paths = spot_paths * torch.exp(noise.spot_sigma * eps)
    if noise.surface_sigma > 0:
        eps = torch.randn(
            option_surfaces.shape,
            generator=generator,
            device=option_surfaces.device,
            dtype=option_surfaces.dtype,
        )
        option_surfaces = option_surfaces + noise.surface_sigma * eps
    return spot_paths, option_surfaces


@dataclass(frozen=True)
class ObservationStatistics:
    """Training-set statistics used to normalise financial observations.

    ``compress`` applies asinh after standardisation to tame heavy tails
    (off by default; see the module docstring for the ablation).
    """

    log_spot_mean: Tensor
    log_spot_std: Tensor
    surface_mean: Tensor
    surface_std: Tensor
    compress: bool = False

    def state(self) -> dict:
        """Plain tensors and flags, for checkpointing."""
        return {
            "log_spot_mean": self.log_spot_mean.cpu(),
            "log_spot_std": self.log_spot_std.cpu(),
            "surface_mean": self.surface_mean.cpu(),
            "surface_std": self.surface_std.cpu(),
            "compress": self.compress,
        }

    @staticmethod
    def from_state(state: dict) -> ObservationStatistics:
        """Rebuild the statistics from the dict produced by ``state``."""
        return ObservationStatistics(**state)


def fit_observation_statistics(
    spot_paths: Tensor,
    option_surfaces: Tensor,
    valid: Tensor | None = None,
    compress: bool = False,
    chunk_size: int = 512,
) -> ObservationStatistics:
    """Compute observation statistics from a training split.

    Parameters
    ----------
    spot_paths:
        Shape ``(N, T)``. Spots must be positive.
    option_surfaces:
        Shape ``(N, T, M, K)``. In this project M=6 maturities and K=7
        moneyness points. Prices are already normalised as C/S_t.
    valid:
        Optional boolean tensor with shape ``(N, T)``. Invalid pricing states
        are excluded from the surface statistics.
    compress:
        Whether the condition tensor will apply asinh after standardisation.
    chunk_size:
        Samples per block. Statistics are accumulated in float64 block by
        block, so the full ``(N, T, M, K)`` array is never copied (10k samples
        is 1.3 GB in float32).

    Statistics are fitted on CLEAN training data. Observation noise is small
    against the spread of the inputs, so this is a harmless simplification.
    """
    if spot_paths.ndim != 2 or option_surfaces.ndim != 4:
        raise ValueError("expected spot (N,T) and surface (N,T,M,K)")
    if spot_paths.shape[:2] != option_surfaces.shape[:2]:
        raise ValueError("spot and surface must have the same N and T")
    if torch.any(spot_paths <= 0):
        raise ValueError("spot values must be positive")

    # Log prices relative to the first observation remove the arbitrary price
    # level while retaining path information.
    log_spot = torch.log(spot_paths / spot_paths[:, :1]).double()   # (N, T), float64 for accuracy
    log_spot_mean = log_spot.mean()                                  # one scalar over all paths and dates
    log_spot_std = log_spot.std().clamp_min(1e-6)

    if valid is None:
        valid = torch.ones(spot_paths.shape, dtype=torch.bool, device=spot_paths.device)
    if valid.shape != spot_paths.shape:
        raise ValueError("valid must have shape (N,T)")

    # One validity flag covers the whole M x K surface at a given date.
    n_valid = 0
    total = torch.zeros(option_surfaces.shape[2:], dtype=torch.float64, device=option_surfaces.device)
    total_sq = torch.zeros_like(total)
    # Streaming sums of x and x^2 per (maturity, strike) cell; boolean indexing keeps
    # only valid (sample, date) surfaces and flattens them to (k, M, K).
    for lo in range(0, option_surfaces.shape[0], chunk_size):
        block = option_surfaces[lo : lo + chunk_size].double()
        chosen = block[valid[lo : lo + chunk_size]]  # (k, M, K)
        n_valid += chosen.shape[0]
        total += chosen.sum(dim=0)
        total_sq += chosen.square().sum(dim=0)
    if n_valid < 2:
        raise ValueError("fewer than two valid option surfaces were supplied")

    surface_mean = total / n_valid
    # E[x^2] - E[x]^2, clamped at 0 against rounding, times n/(n-1) = unbiased variance.
    variance = (total_sq / n_valid - surface_mean.square()).clamp_min(0.0) * n_valid / (n_valid - 1)
    surface_std = variance.sqrt().clamp_min(1e-6)

    dtype = spot_paths.dtype
    return ObservationStatistics(
        log_spot_mean=log_spot_mean.to(dtype),
        log_spot_std=log_spot_std.to(dtype),
        surface_mean=surface_mean.to(dtype),
        surface_std=surface_std.to(dtype),
        compress=compress,
    )


def build_condition_tensor(
    spot_paths: Tensor,
    option_surfaces: Tensor,
    observation_times: Tensor,
    statistics: ObservationStatistics,
    valid: Tensor | None = None,
) -> Tensor:
    """Build the tensor consumed by the financial condition encoder.

    The output has shape ``(batch, channels, time)``. At each date the
    channels are

        1 log-spot feature          log(S_t / S_0), standardised
        M*K option-price features   standardised per cell
        1 validity indicator
        1 observation-time feature  dates mapped onto [-1, 1].

    With ``statistics.compress`` the standardised features pass through asinh.
    The latent variance path is not included. Invalid surfaces are replaced by
    zeros after normalisation and flagged in the validity channel, so that
    unreliable Fourier or Monte Carlo values never reach the network.

    Args:
        spot_paths: (B, T) positive spots (possibly noisy).
        option_surfaces: (B, T, M, K) normalised prices C / S_t.
        observation_times: (T,) dates in years, increasing.
        statistics: normalisation constants from ``fit_observation_statistics``.
        valid: optional (B, T) bool mask of trustworthy pricing states.

    Returns:
        (B, 1 + M*K + 2, T) tensor, e.g. (B, 45, T) for a 6 x 7 grid.
    """
    batch, n_times = spot_paths.shape
    if option_surfaces.shape[:2] != (batch, n_times):
        raise ValueError("spot and option surfaces have incompatible shapes")
    if observation_times.shape != (n_times,):
        raise ValueError("observation_times must have shape (T,)")
    if valid is None:
        valid = torch.ones((batch, n_times), dtype=torch.bool, device=spot_paths.device)

    dtype = spot_paths.dtype
    squash = torch.asinh if statistics.compress else (lambda z: z)   # identity unless compress

    # log(S_t / S_0), standardised with the scalar training mean/std; (B, T).
    log_spot = torch.log(spot_paths / spot_paths[:, :1])
    log_spot = squash((log_spot - statistics.log_spot_mean.to(spot_paths)) / statistics.log_spot_std.to(spot_paths))

    # Per-cell z-score: statistics have shape (M, K) and broadcast over (B, T, M, K).
    surface = (option_surfaces - statistics.surface_mean.to(option_surfaces)) / statistics.surface_std.to(
        option_surfaces
    )
    surface = squash(surface)
    # valid (B, T) -> (B, T, 1, 1) so the whole surface of an invalid date is zeroed.
    surface = torch.where(valid[..., None, None], surface, torch.zeros_like(surface))
    surface = surface.flatten(start_dim=2)  # (B, T, M*K)

    # Express observation dates on a dimensionless interval [-1, 1].
    observation_times = observation_times.to(device=spot_paths.device, dtype=dtype)
    duration = observation_times[-1] - observation_times[0]
    if duration <= 0:
        raise ValueError("observation times must be increasing")
    time = 2.0 * (observation_times - observation_times[0]) / duration - 1.0
    time = time[None, :, None].expand(batch, -1, -1)    # (T,) -> (B, T, 1), same for every sample

    # Channels last: (B, T, 1 + M*K + 1 + 1); then swap to (B, channels, T) for Conv1d.
    features = torch.cat(
        [log_spot[..., None], surface, valid.to(dtype)[..., None], time],
        dim=-1,
    )
    return features.transpose(1, 2).contiguous()


# =============================================================================
# 3. Neural vector field conditioned on the observed financial history
# =============================================================================


class ResidualTemporalBlock(nn.Module):
    """A small residual convolutional block along observation time.

    Computes y = conv3(SiLU(conv5(x))) + skip(x). The padding keeps the length
    unchanged for stride 1; a stride s shortens the time axis by a factor s.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        """Build the two-convolution main path and the skip path.

        Args:
            in_channels, out_channels: channel counts.
            stride: temporal stride of the first convolution (and the skip).
        """
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        # Identity skip when shapes already match, else a 1x1 conv to match them.
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride)
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, in_channels, L) -> (B, out_channels, ceil(L / stride))."""
        return self.main(x) + self.skip(x)


class FinancialConditionEncoder(nn.Module):
    """Compress a long spot/surface history into a fixed context vector.

    Four stride-2 stages shorten the history 16-fold (757 -> 48 positions at
    the full dataset length), then the positions are summarised by

        mean over time, max over time, first position, last position.

    Mean and max are order blind. With ``edge_features=True`` the first
    position (earliest surfaces, where v_0 is visible) and the last position
    (latest regime) are appended. Off by default, since it gave no measurable
    gain in the ablation described in the module docstring.
    """

    def __init__(
        self,
        input_channels: int,
        width: int = 64,
        context_dim: int = 128,
        edge_features: bool = False,
    ) -> None:
        """Build the convolutional trunk and the pooled-feature MLP.

        Args:
            input_channels: condition channels (45 for a 6 x 7 grid).
            width: channel count of the first stage; later stages use 2x and 4x.
            context_dim: size of the output context vector.
            edge_features: also append the first and last time positions.
        """
        super().__init__()
        self.edge_features = edge_features
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, width, kernel_size=7, padding=3),
            nn.SiLU(),
            ResidualTemporalBlock(width, width),
            ResidualTemporalBlock(width, 2 * width, stride=2),
            ResidualTemporalBlock(2 * width, 2 * width, stride=2),
            ResidualTemporalBlock(2 * width, 4 * width, stride=2),
            ResidualTemporalBlock(4 * width, 4 * width, stride=2),
        )
        # The last stage has 4*width channels; each pooling (mean, max, and
        # optionally first, last) contributes that many features.
        pooled_features = (4 if edge_features else 2) * 4 * width
        self.output = nn.Sequential(
            nn.Linear(pooled_features, 2 * context_dim),
            nn.SiLU(),
            nn.Linear(2 * context_dim, context_dim),
        )

    def forward(self, condition: Tensor) -> Tensor:
        """condition: (B, input_channels, T) -> context (B, context_dim)."""
        hidden = self.network(condition)                    # (B, 4*width, ~T/16)
        parts = [hidden.mean(dim=-1), hidden.amax(dim=-1)]  # pool over time -> (B, 4*width) each
        if self.edge_features:
            parts += [hidden[..., 0], hidden[..., -1]]
        return self.output(torch.cat(parts, dim=-1))


class TimeEmbedding(nn.Module):
    """Represent the scalar flow time using sinusoidal Fourier features.

    Frequencies are log-spaced from 1 to ``max_frequency`` cycles over t in
    [0, 1]; this is the FLOW time, unrelated to the observation dates.
    """

    def __init__(self, dimension: int = 32, max_frequency: float = 1000.0) -> None:
        """dimension: output size (even; half sines, half cosines);
        max_frequency: highest frequency in cycles per unit flow time."""
        super().__init__()
        if dimension % 2:
            raise ValueError("time embedding dimension must be even")
        # exp(linspace(log 1, log f_max)) = log-spaced frequencies from 1 to f_max.
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(max_frequency), dimension // 2))
        self.register_buffer("frequencies", frequencies)

    def forward(self, time: Tensor) -> Tensor:
        """time: (B,) or (B, 1) in [0, 1] -> features (B, dimension)."""
        if time.ndim == 1:
            time = time[:, None]
        # (B, 1) * (1, dimension/2) -> phases (B, dimension/2).
        phase = 2.0 * math.pi * time * self.frequencies[None, :]
        return torch.cat([phase.sin(), phase.cos()], dim=-1)


class ConditionalVectorField(nn.Module):
    """Learn v_phi(t, x, observation) in five-dimensional parameter space.

    The observation is encoded once into a context vector; the velocity MLP
    then sees [x, time features, context]. During ODE integration the context
    is reused at every step (``encode_condition`` / ``velocity_from_context``),
    so sampling cost is dominated by the small MLP, not the encoder.
    """

    def __init__(
        self,
        condition_channels: int,
        parameter_dimension: int = 5,
        context_dimension: int = 128,
        hidden_dimension: int = 256,
        time_dimension: int = 32,
        encoder_width: int = 64,
        edge_features: bool = False,
    ) -> None:
        """Build encoder, time embedding and velocity MLP.

        Args:
            condition_channels: channels of the condition tensor (45 here).
            parameter_dimension: dimension d of the flow coordinates (5).
            context_dimension: size of the encoded observation vector.
            hidden_dimension: width of the velocity MLP.
            time_dimension: size of the flow-time embedding (even).
            encoder_width: base channel width of the condition encoder.
            edge_features: see ``FinancialConditionEncoder``.
        """
        super().__init__()
        self.parameter_dimension = parameter_dimension
        # Everything needed to rebuild this module from a checkpoint.
        self.init_kwargs = dict(
            condition_channels=condition_channels,
            parameter_dimension=parameter_dimension,
            context_dimension=context_dimension,
            hidden_dimension=hidden_dimension,
            time_dimension=time_dimension,
            encoder_width=encoder_width,
            edge_features=edge_features,
        )
        self.condition_encoder = FinancialConditionEncoder(
            condition_channels, width=encoder_width, context_dim=context_dimension, edge_features=edge_features
        )
        self.time_encoder = TimeEmbedding(time_dimension)
        self.vector_field = nn.Sequential(
            nn.Linear(parameter_dimension + context_dimension + time_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, parameter_dimension),
        )

    def encode_condition(self, condition: Tensor) -> Tensor:
        """Encode once and reuse during every numerical ODE step."""
        return self.condition_encoder(condition)

    def velocity_from_context(self, x: Tensor, time: Tensor, context: Tensor) -> Tensor:
        """Velocity v_phi(t, x) given an already-encoded observation.

        Args:
            x: (B, d) current flow coordinates.
            time: (B, 1) flow times in [0, 1].
            context: (B, context_dimension) from ``encode_condition``.

        Returns:
            (B, d) predicted velocity dx/dt.
        """
        time_features = self.time_encoder(time)
        inputs = torch.cat([x, time_features, context], dim=-1)    # (B, d + time_dim + context_dim)
        return self.vector_field(inputs)

    def forward(self, x: Tensor, time: Tensor, condition: Tensor) -> Tensor:
        """Velocity v_phi(t, x, observation); condition is (B, channels, T), see
        ``velocity_from_context`` for the other shapes. Returns (B, d)."""
        context = self.encode_condition(condition)
        return self.velocity_from_context(x, time, context)


# =============================================================================
# 4. Equation-(23) OTFM training objective
# =============================================================================


def otfm_loss(
    model: ConditionalVectorField,
    target_parameters: Tensor,
    condition: Tensor,
    sigma_min: float = 0.0,
) -> Tensor:
    """Return one Monte Carlo estimate of the conditional OTFM objective (23).

    ``target_parameters`` must already be transformed into standardised flow
    coordinates using ``BoundedParameterTransform``.

    The operations below correspond directly to equation (23):

    1. Draw x_0 from the simple Gaussian base distribution.
    2. Draw t uniformly from [0, 1].
    3. Construct a point x_t on the straight conditional OT path (22).
    4. Compute the analytical velocity of that path.
    5. Regress the neural vector field onto the analytical velocity.

    The mean runs over the batch AND the five coordinates, which is why the
    coordinates are standardised: otherwise a parameter with a large range
    would dominate the loss.
    """
    if not 0.0 <= sigma_min < 1.0:
        raise ValueError("sigma_min must be in [0,1)")

    x_1 = target_parameters                                # (B, d)
    x_0 = torch.randn_like(x_1)                            # base noise, (B, d)
    time = torch.rand((x_1.shape[0], 1), device=x_1.device, dtype=x_1.dtype)   # (B, 1) broadcasts over d

    # Eq. (22): x_t = (1 - (1 - sigma_min) t) x_0 + t x_1.
    residual_noise_scale = 1.0 - (1.0 - sigma_min) * time
    x_t = residual_noise_scale * x_0 + time * x_1

    # d x_t / d t, constant along the path.
    target_velocity = x_1 - (1.0 - sigma_min) * x_0
    predicted_velocity = model(x_t, time, condition)

    return (predicted_velocity - target_velocity).square().mean()


def training_step(
    model: ConditionalVectorField,
    optimizer: torch.optim.Optimizer,
    physical_parameters: Tensor,
    condition: Tensor,
    parameter_transform: BoundedParameterTransform,
    sigma_min: float = 0.0,
    gradient_clip: float = 5.0,
) -> float:
    """Perform one ordinary gradient update and return the scalar loss.

    Args:
        model: velocity network (put into train mode here).
        optimizer: optimiser over ``model`` parameters.
        physical_parameters: (B, 5) targets in physical units.
        condition: (B, channels, T) condition tensor for the same rows.
        parameter_transform: maps physical parameters to flow coordinates.
        sigma_min: terminal noise scale of the OT path, in [0, 1).
        gradient_clip: max global gradient norm; <= 0 disables clipping.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    x_1 = parameter_transform(physical_parameters)
    loss = otfm_loss(model, x_1, condition, sigma_min)
    loss.backward()

    # Clipping is not part of the mathematical algorithm, but protects a
    # practical training run from occasional large gradients.
    if gradient_clip > 0:
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    optimizer.step()
    return float(loss.detach())


# =============================================================================
# 5. Posterior sampling by integrating the learned ordinary differential eq.
# =============================================================================


def _integrate_rk4(
    model: ConditionalVectorField,
    context: Tensor,
    x: Tensor,
    number_of_steps: int,
) -> Tensor:
    """Classical fourth-order Runge-Kutta for dx/dt = v_phi(t, x, context).

    Integrates from t = 0 to t = 1 in ``number_of_steps`` equal steps.

    Args:
        model: provides ``velocity_from_context``.
        context: (B, context_dimension), one row per particle.
        x: (B, d) starting points (base noise at t = 0).
        number_of_steps: number of RK4 steps (each costs 4 velocity calls).

    Returns:
        (B, d) points at t = 1.
    """
    dt = 1.0 / number_of_steps

    def velocity(state: Tensor, scalar_time: float) -> Tensor:
        """Evaluate the network at one scalar time shared by all particles."""
        time = torch.full((state.shape[0], 1), scalar_time, device=state.device, dtype=state.dtype)
        return model.velocity_from_context(state, time, context)

    for step in range(number_of_steps):
        time = step * dt
        # RK4 slopes at the start, twice at the midpoint, and the end of the step.
        k1 = velocity(x, time)
        k2 = velocity(x + 0.5 * dt * k1, time + 0.5 * dt)
        k3 = velocity(x + 0.5 * dt * k2, time + 0.5 * dt)
        k4 = velocity(x + dt * k3, time + dt)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


@torch.no_grad()
def sample_posterior(
    model: ConditionalVectorField,
    condition_for_one_observation: Tensor,
    parameter_transform: BoundedParameterTransform,
    number_of_samples: int,
    number_of_steps: int = 100,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Generate physical Heston parameter samples for ONE observed history.

    The condition encoder is evaluated only once. The resulting context is
    repeated across posterior particles and reused throughout integration.
    Pass a seeded ``generator`` (on the model's device) for reproducibility.
    Returns ``(number_of_samples, 5)`` in physical units.
    """
    if number_of_samples < 1 or number_of_steps < 1:
        raise ValueError("number_of_samples and number_of_steps must be positive")

    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    condition = condition_for_one_observation.to(device=device, dtype=dtype)
    if condition.ndim == 2:
        condition = condition[None, ...]
    if condition.shape[0] != 1:
        raise ValueError("posterior sampling expects exactly one market observation")

    # (1, context_dim) -> (n_samples, context_dim) as a view: no memory copy.
    context = model.encode_condition(condition).expand(number_of_samples, -1)
    x = torch.randn(
        (number_of_samples, model.parameter_dimension), device=device, dtype=dtype, generator=generator
    )
    x = _integrate_rk4(model, context, x, number_of_steps)
    return parameter_transform.inverse(x)


@torch.no_grad()
def sample_posterior_many(
    model: ConditionalVectorField,
    conditions: Tensor,
    parameter_transform: BoundedParameterTransform,
    number_of_samples: int,
    number_of_steps: int = 50,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Posterior samples for a batch of observations at once.

    ``conditions`` has shape ``(B, channels, T)``. Returns
    ``(B, number_of_samples, 5)`` in physical units. Used for calibration
    diagnostics, where many test observations are sampled together.
    """
    if number_of_samples < 1 or number_of_steps < 1:
        raise ValueError("number_of_samples and number_of_steps must be positive")
    if conditions.ndim != 3:
        raise ValueError("conditions must have shape (B, channels, T)")

    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    conditions = conditions.to(device=device, dtype=dtype)

    batch = conditions.shape[0]
    # Each observation's context is repeated number_of_samples times in a row:
    # (B, ctx) -> (B * n_samples, ctx), ordered observation-major.
    context = model.encode_condition(conditions).repeat_interleave(number_of_samples, dim=0)
    x = torch.randn(
        (batch * number_of_samples, model.parameter_dimension), device=device, dtype=dtype, generator=generator
    )
    x = _integrate_rk4(model, context, x, number_of_steps)
    # Un-flatten the observation-major particle axis back to (B, n_samples, 5).
    return parameter_transform.inverse(x).reshape(batch, number_of_samples, -1)


# =============================================================================
# Minimal usage outline (the full pipeline is one_asset_model/legacy/otfm_train.py)
# =============================================================================

# Assume the training tensors have the following shapes:
#
#   theta_train   : (N, 5)
#   spot_train    : (N, T)
#   surface_train : (N, T, 6, 7)
#   valid_train   : (N, T)
#   time_obs      : (T,)
#
# Fit preprocessing on the TRAINING split only:
#
#   lower = torch.tensor(DEFAULT_LOWER_BOUNDS, device=device)
#   upper = torch.tensor(DEFAULT_UPPER_BOUNDS, device=device)
#   parameter_transform = BoundedParameterTransform.fit(theta_train, lower, upper).to(device)
#   observation_stats = fit_observation_statistics(spot_train, surface_train, valid_train)
#
# Per batch: add noise, then build the condition:
#
#   spot_noisy, surface_noisy = add_observation_noise(spot_batch, surface_batch, noise)
#   condition = build_condition_tensor(spot_noisy, surface_noisy, time_obs, observation_stats, valid_batch)
#
# For a 6x7 option grid there are 1 + 42 + 1 + 1 = 45 condition channels:
#
#   model = ConditionalVectorField(condition_channels=45).to(device)
#   optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
#   loss = training_step(model, optimizer, theta_batch, condition, parameter_transform)
#
# Sample p(theta | one observed spot and surface path):
#
#   posterior_theta = sample_posterior(model, condition[0], parameter_transform,
#                                      number_of_samples=2000, number_of_steps=100)
