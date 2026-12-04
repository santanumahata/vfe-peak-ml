#!/usr/bin/env python3
# Purpose: sim-to-real check before training: where the C/D humps sit relative to A1, real T1 labels (P01, P02 minus
#          the A1 label) against the synthetic validation shards (C1, D1 visible peaks minus A1's), per setting,
#          and how often each shows two separate humps. Medians and shares only.
# Inputs:  outputs/real/m8_v2_0/{shots.npz, p0_labels.npz}, outputs/real/m10_v2_3/validation_v23_arrays.npz (T1 rows);
#          data/m18_spice8/validation/shard_*/labels.npz
# Outputs: printed table
# Total: time O(N), space O(N)
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
SETTINGS = ("9V", "10V", "11V", "12V")

# Step 1: real T1 shots -- P01/P02 label times and the A1 card label, per setting
with np.load(REPO / "outputs/real/m8_v2_0/shots.npz") as shots:
    rows = np.load(REPO / "outputs/real/m10_v2_3/validation_v23_arrays.npz")["validation_rows"]
    a1_ms, voltage = shots["card_ms"][rows, 0], shots["vin"][rows]
with np.load(REPO / "outputs/real/m8_v2_0/p0_labels.npz") as labels:
    p01_ms, p02_ms = labels["p01_ms"][rows], labels["p02_ms"][rows]

# Step 2: synthetic validation shots with both cards present -- C1, D1, A1 visible peaks and states
split_folder = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/m18_spice8/validation"
synthetic = [np.load(path) for path in sorted(split_folder.glob("shard_*/labels.npz"))]
visible = np.concatenate([part["visible_ms"] for part in synthetic])
state = np.concatenate([part["state"] for part in synthetic])
mode = np.concatenate([part["mode"] for part in synthetic])
setting_index = np.concatenate([part["voltage_index"] for part in synthetic])

# Step 3: per setting, the two-hump share and the median hump positions relative to A1
print("setting | real: n, two-hump share, P01-A1, P02-A1 p5/p50/p95 (ms) | synthetic: n, C1&D1 both visible,"
      " C1-A1, D1-A1 p5/p50/p95 (ms)")
spread = lambda values: "/".join(f"{v:+.2f}" for v in np.nanpercentile(values, [5, 50, 95])) if len(values) else "-"
for s, setting in enumerate(SETTINGS):
    real = voltage == setting
    two = real & np.isfinite(p01_ms) & np.isfinite(p02_ms)
    present = (mode == 0) & (setting_index == s)
    both = present & (state[:, 0] == 1) & (state[:, 1] == 1)
    print(f"{setting:>4s} | {real.sum():4d}, {two.sum() / max(real.sum(), 1):.2f}, "
          f"{spread(p01_ms[two] - a1_ms[two])}, {spread(p02_ms[two] - a1_ms[two])} | "
          f"{present.sum():4d}, {both.sum() / max(present.sum(), 1):.2f}, "
          f"{spread(visible[both, 0] - visible[both, 2])}, {spread(visible[both, 1] - visible[both, 2])}")
