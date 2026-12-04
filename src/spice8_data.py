#!/usr/bin/env python3
# Purpose: m18 spice8 inputs and targets: Stage 2 synthetic shards (memory-mapped) -> network input (3, 5120),
#          heat maps (16, 5120) and currents (9, 5120); the same input builder serves real shots
# Created: 2026-12-04
# Inputs:  data/m18_spice8/{train,validation}/shard_NNN/ (spice/reverse src/stage2_dataset.py)
# Outputs: none (imported by src/spice8_train.py and the m18 diagnostics)
# Pseudocode: workflow/pseudocode/2026-12-04_m18_spice8.md
from pathlib import Path
import json

import numpy as np
import torch

BINS = 5120                                 # the real shots' length (src/real_data.py:29)
HEAT_SIGMA_BINS = 6.0                       # 0.06 ms at 10 us: the production target width (nets.py:4)
V_SCALE = 12.0                              # Vin / 12, as the production card net (nets.py:38)
DV_SCALE_PER_BIN = 0.0375                   # production 0.15 V per 40 us bin = the same slope per 10 us bin
DV_CLIP = (-5.0, 5.0)                       # production clip (nets.py:40)
# zoom channel: the current in units of 0.5 A clipped to [-1, 4], the P0 net's scaling (nets.py:6) without its
# window median, so 50-150 mA C/D humps span about 0.1-0.3 units instead of 1-3 % of the max-normalised channel
ZOOM_AMPERES, ZOOM_CLIP = 0.5, (-1.0, 4.0)


def pad(array, bins=BINS):
    """(..., n) -> (..., bins): repeat the last value, as src/real_data.py to_bins does."""
    # Total: time O(size), space O(size)
    missing = bins - array.shape[-1]
    if missing <= 0:
        return array[..., :bins]
    return np.concatenate([array, np.repeat(array[..., -1:], missing, axis=-1)], axis=-1)


def network_input(current, vin, zoom=False):
    """(N, n) A and V -> (N, 3 or 4, n) input and (N,) current scale in A: the production card channels at 10 us,
    plus the zoom channel when zoom is set."""
    # Total: time O(N n), space O(N n)
    centred = current - np.median(current, axis=-1, keepdims=True)              # (N, n) A | 30 pedestal off
    scale = np.max(np.abs(centred), axis=-1) + 1e-6                             # (N,) A
    slope = np.diff(vin, axis=-1, prepend=vin[:, :1]) / DV_SCALE_PER_BIN       # (N, n) per 10 us bin
    channels = [centred / scale[:, None], vin / V_SCALE, np.clip(slope, *DV_CLIP)]
    if zoom:
        channels.append(np.clip(current / ZOOM_AMPERES, *ZOOM_CLIP))           # (N, n) | 30 small humps
    return np.stack(channels, axis=1).astype(np.float32), scale.astype(np.float32)


def gaussian_maps(times_ms, time_ms):
    """(N, K) ms, NaN = no peak -> (N, K, n) Gaussian heat maps of width HEAT_SIGMA_BINS (all zero for NaN)."""
    # Total: time O(N K n), space O(N K n)
    step = time_ms[1] - time_ms[0]
    centre = (np.nan_to_num(times_ms, nan=-1e6) - time_ms[0]) / step           # (N, K) bins, NaN far away
    bins = np.arange(len(time_ms), dtype=np.float32)
    return np.exp(-0.5 * ((bins - centre[..., None]) / HEAT_SIGMA_BINS) ** 2).astype(np.float32)


class ShardSet(torch.utils.data.Dataset):
    """All complete shards of one split; arrays opened lazily per worker process, memory-mapped."""

    def __init__(self, split_folder, zoom=False):
        self.zoom = zoom
        self.shards = sorted(path for path in Path(split_folder).glob("shard_*") if (path / "done.json").exists())
        counts = [json.loads((path / "done.json").read_text())["shots"] for path in self.shards]
        self.offsets = np.cumsum([0] + counts)                                  # (S+1,) | 10 LOAD shard lists
        grid = np.load(self.shards[0] / "labels.npz")["time_ms"]
        self.time_ms = grid[0] + (grid[1] - grid[0]) * np.arange(BINS)         # (5120,) ms
        self._open = {}

    def __len__(self):
        return int(self.offsets[-1])

    def arrays(self, shard):
        if shard not in self._open:
            folder = self.shards[shard]
            labels = np.load(folder / "labels.npz")
            self._open[shard] = {key: np.load(folder / f"{key}.npy", mmap_mode="r")
                                 for key in ("current", "vin", "current_clean", "branch")}
            self._open[shard].update(visible_ms=labels["visible_ms"], apex_ms=labels["apex_ms"],
                                     state=labels["state"], mode=labels["mode"])
        return self._open[shard]

    def __getitem__(self, index):
        """One shot: input (3, n), heat maps (16, n), currents (9, n) in units of the scale, labels."""
        # Total: time O(K n), space O(K n)
        shard = int(np.searchsorted(self.offsets, index, side="right") - 1)
        row = index - int(self.offsets[shard])
        arrays = self.arrays(shard)
        current = pad(np.asarray(arrays["current"][row], dtype=np.float32)[None])   # (1, n) A | 20 CALC pad
        vin = pad(np.asarray(arrays["vin"][row], dtype=np.float32)[None])
        x, scale = network_input(current, vin, self.zoom)                         # (1, 3|4, n) | 30 CALC input
        times = np.concatenate([arrays["visible_ms"][row], arrays["apex_ms"][row]])[None]   # (1, 16) ms
        heat = gaussian_maps(times, self.time_ms)                                 # (1, 16, n) | 40 CALC targets
        branch = pad(np.asarray(arrays["branch"][row], dtype=np.float32))          # (8, n) A
        clean = pad(np.asarray(arrays["current_clean"][row], dtype=np.float32)[None])[0]
        currents = np.concatenate([branch, (clean - branch.sum(axis=0))[None]]) / scale[0]   # (9, n)
        return {"x": x[0], "heat": heat[0], "currents": currents.astype(np.float32), "scale": scale[0],
                "current_amperes": current[0],
                "visible_ms": arrays["visible_ms"][row].astype(np.float32),
                "apex_ms": arrays["apex_ms"][row].astype(np.float32), "mode": int(arrays["mode"][row])}
