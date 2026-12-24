"""Read the settings that Nexus Console saves next to a scan, in meta.json.

The scan file itself does not hold the shim gradients, the field scan's delays
or the frequency the scanner was tuned to.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GAMMA_HZ_PER_T = 42.577e6


@dataclass(frozen=True)
class Settings:
    """Shim is in Hz/mm along (readout, phase 1, phase 2). Delays are None unless it is a field scan."""

    shim_hz_per_mm: np.ndarray
    tuned_hz: float
    delays_s: tuple[float, ...] | None


def read_settings(scan_path: str | Path) -> Settings | None:
    """Settings for a scan file, or None if there is no meta.json beside it."""
    path = Path(scan_path).parent / "meta.json"
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        definitions = meta["sequence"]["definitions"]
        order = str(definitions["channel_order"]).replace(" ", "")
        used = meta["acquisition_parameter"]
        tx = meta["device_configuration"]["tx"]
        channel = [used["channel_assignment"][axis] - 1 for axis in "xyz"]
        if min(channel) < 0:
            raise ValueError("channels count from 1")
        offset_v = np.array([used["gradient_offset"][axis] for axis in "xyz"], float) * 1e-3
        amps = offset_v * np.array(tx["gpa_gain"], float)[channel]
        shim = amps * np.array(tx["gradient_efficiency"], float)[channel] * GAMMA_HZ_PER_T * 1e-3
        tuned = float(used["larmor_frequency"])
        delays = definitions.get("ro_shifts")
        delays = None if delays is None else tuple(float(v) for v in delays)
        if not (np.isfinite(shim).all() and np.isfinite(tuned)):
            raise ValueError("a gradient offset, gain or frequency is missing")
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise ValueError(f"{path} is not laid out as expected ({error!r})") from error
    if order != "xyz":
        raise ValueError(f"{path} gives the gradient order '{order}'; only 'xyz' has been tested")
    return Settings(shim, tuned, delays)


def shim_field(shim_hz_per_mm, axes_mm, reach_mm) -> np.ndarray:
    """Field of a constant gradient, held at its edge value beyond ``reach_mm`` on each axis."""
    x, y, z = (g * np.clip(a, -r, r) for g, a, r in zip(shim_hz_per_mm, axes_mm, reach_mm))
    return x[:, None, None] + y[None, :, None] + z[None, None, :]
