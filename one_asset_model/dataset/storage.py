"""Save and load one dataset folder: one .npy file per array, plus meta.json.

Every array is a plain NumPy file, so it can be opened on its own:

    y = np.load("data/linear_gaussian/n_05000/y.npy")

and `meta.json` is a human-readable description (open it in any text editor).

Pipeline position: last step of a generator (`save`) and first step of the notebook (`load`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_folder(folder, arrays: dict[str, np.ndarray], meta: dict) -> Path:
    """Write `<name>.npy` for every array and `meta.json` into `folder`; return its Path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(folder / f"{name}.npy", array)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return folder


def load_folder(folder) -> tuple[dict[str, np.ndarray], dict]:
    """Read every `<name>.npy` and `meta.json` in `folder`; return (arrays, meta)."""
    folder = Path(folder)
    arrays = {path.stem: np.load(path) for path in sorted(folder.glob("*.npy"))}
    meta = json.loads((folder / "meta.json").read_text())
    return arrays, meta
