"""Observation noise on option quotes: a boolean mask of noisy quotes and relative log-noise.

    noisy = clean * exp(sd * eps),   eps ~ N(0, 1)   where the mask is True, clean elsewhere.

Relative noise gives every quote the same percentage error (sd = 0.005 -> 0.5%), whatever its
size, and keeps prices positive. The underlying will later get noise of the same form and size.

Legacy source: none (new). Related: `add_observation_noise` in `legacy/otfm_core.py` (different design).

Pipeline position: after `option_surfaces.price_surfaces` (clean quotes); `build_options.py`
calls both functions chunk by chunk with the two dedicated random streams.

Functions:
    noise_mask         - boolean array, True where a quote receives noise.
    add_relative_noise - apply the relative log-noise where the mask is True.
"""

from __future__ import annotations

import numpy as np

from one_asset_model.dataset.dataset_v0.config import OptionNoiseConfig


def noise_mask(noise: OptionNoiseConfig, shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Boolean mask: True where a quote receives noise (probability noise.noisy_fraction each).

    Args:
        noise: noise configuration.
        shape: shape of the quote array.
        rng: numpy Generator (consumed in place).
    Returns:
        bool array of `shape`; all True when noisy_fraction = 1.
    """
    return rng.random(shape) < noise.noisy_fraction


def add_relative_noise(
    noise: OptionNoiseConfig, clean: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """noisy = clean * exp(sd * eps) where mask is True, clean elsewhere.

    eps is drawn for EVERY quote and used only where the mask is True, so changing the mask
    never changes the noise values of the other quotes.

    Args:
        noise: noise configuration (sd).
        clean: exact quotes, any shape.
        mask: bool array, same shape as `clean`.
        rng: numpy Generator (consumed in place).
    Returns:
        array of the shape of `clean`.
    """
    eps = rng.standard_normal(clean.shape)
    return np.where(mask, clean * np.exp(noise.sd * eps), clean)
