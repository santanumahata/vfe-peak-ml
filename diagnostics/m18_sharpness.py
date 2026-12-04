#!/usr/bin/env python3
# Purpose: sim-to-real check of hump shapes: median peak sharpness (peak height above the mean of the trace 0.3 ms
#          either side, A) of A1, B1, A2, B2 on the real T1 shots (at the card labels) against synthetic shards (at
#          the visible-peak labels, both cards present), per setting. Medians only.
# Inputs:  outputs/real/m8_v2_0/shots.npz, outputs/real/m10_v2_3/validation_v23_arrays.npz; a synthetic split folder
# Outputs: printed table
# Total: time O(N), space O(N x 5000)
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
SETTINGS = ("9V", "10V", "11V", "12V")
HALF_WIDTH_BINS = 30                     # 0.3 ms either side of the peak


def sharpness(current, t0_ms, peak_ms):
    """Peak height above the mean of the trace HALF_WIDTH_BINS either side, for every shot with a finite peak."""
    centre = np.round((np.nan_to_num(peak_ms, nan=-1e9) - t0_ms) / 0.01).astype(np.int64)
    valid = (centre > HALF_WIDTH_BINS) & (centre < current.shape[1] - HALF_WIDTH_BINS)
    rows, c = np.flatnonzero(valid), centre[valid]
    return current[rows, c] - 0.5 * (current[rows, c - HALF_WIDTH_BINS] + current[rows, c + HALF_WIDTH_BINS])


# Step 1: real T1 shots and their card labels (A1, B1, A2, B2)
with np.load(REPO / "outputs/real/m8_v2_0/shots.npz") as shots:
    rows = np.load(REPO / "outputs/real/m10_v2_3/validation_v23_arrays.npz")["validation_rows"]
    real_current, card_ms = shots["X"][rows], shots["card_ms"][rows]
    voltage, real_t0 = shots["vin"][rows], shots["t0_ms"][rows]

# Step 2: synthetic shots with both cards present, at their visible-peak labels
split = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/m18_spice8/validation"
shards = sorted(path for path in split.glob("shard_*") if (path / "done.json").exists())
synthetic_current = np.concatenate([np.load(path / "current.npy", mmap_mode="r")[:] for path in shards])
labels = [np.load(path / "labels.npz") for path in shards]
visible = np.concatenate([part["visible_ms"] for part in labels])
mode = np.concatenate([part["mode"] for part in labels])
setting_index = np.concatenate([part["voltage_index"] for part in labels])
synthetic_t0 = float(labels[0]["time_ms"][0])

# Step 3: per converter and setting, the median sharpness of each
print(f"median peak sharpness (A), real T1 | synthetic ({split}, {len(synthetic_current)} shots)")
for name, real_column, synthetic_column in (("A1", 0, 2), ("B1", 1, 3), ("A2", 2, 6), ("B2", 3, 7)):
    cells = []
    for s, setting in enumerate(SETTINGS):
        real = voltage == setting
        pick = (mode == 0) & (setting_index == s)
        real_value = np.median(sharpness(real_current[real], real_t0[real], card_ms[real, real_column]))
        synthetic_value = np.median(sharpness(synthetic_current[pick], synthetic_t0, visible[pick, synthetic_column]))
        cells.append(f"{setting} {real_value:.3f} | {synthetic_value:.3f}")
    print(f"  {name}: " + ";  ".join(cells))
