"""Array backend: NumPy on the CPU or CuPy on the GPU.

Generation code is written once against an array module `xp` (CuPy mirrors the NumPy API),
so there is never a second copy of a file for the GPU. Everything saved or returned to the
user is converted back to NumPy with `to_numpy`.
"""

from __future__ import annotations

import numpy as np


def array_module(name: str):
    """numpy for "numpy", cupy for "cupy"."""
    if name == "numpy":
        return np
    if name == "cupy":
        import cupy  # imported only when asked for, so CPU-only machines never need it

        return cupy
    raise ValueError(f"Unknown backend {name!r}; use 'numpy' or 'cupy'.")


def to_numpy(a) -> np.ndarray:
    """A NumPy or CuPy array as a NumPy array (CuPy arrays are copied off the GPU)."""
    return a if isinstance(a, np.ndarray) else a.get()
