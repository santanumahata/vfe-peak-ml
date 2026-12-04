#!/usr/bin/env python3
# Purpose: m18 spice8 network (the production U-Net with 25 outputs) and its read-out: visible peaks, branch apexes
#          and unmixed currents for the eight converters
# Created: 2026-12-04
# Inputs:  none (imported by src/spice8_train.py and the m18 diagnostics)
# Outputs: none
# Pseudocode: workflow/pseudocode/2026-12-04_m18_spice8.md
# Copied:  conv_block and PeakUNetN verbatim from lvr-tester-mlpm lvr_tester/ml/train/nets.py:67-97 (branch
#          lxplus/ml-peak-model, commit e3913c7 plus 23 uncommitted changes on 2026-12-04); equality checked by
#          diagnostics/m18_unet_copy_check.py
import numpy as np
import torch
import torch.nn as nn

CONVERTERS = ("C1", "D1", "A1", "B1", "C2", "D2", "A2", "B2")
VISIBLE = slice(0, 8)                       # output channels: visible-peak heat maps
APEX = slice(8, 16)                         # branch-apex heat maps
CURRENTS = slice(16, 25)                    # eight branch currents and the rest, in units of the input scale
OUTPUTS = 25
CONF_MIN = 0.5                              # presence threshold, as the production card net (nets.py:37)
# card peaks A1, B1, A2, B2 follow the finder ("highest raw sample inside the peak"): snapped to the highest 10 us bin
# within +-10 bins as the production card net (nets.py:4); C1, D1, C2, D2 follow the P0 net (parabola, no snap)
SNAP_BINS = {"A1": 10, "B1": 10, "A2": 10, "B2": 10}


def conv_block(c_in, c_out):                                     # - | two convs with norm and activation
    """Double convolution, kernel 9; state_dict indices 0, 1, 3, 4 (export.fold relies on them)."""
    return nn.Sequential(nn.Conv1d(c_in, c_out, 9, padding=4), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True),
                         nn.Conv1d(c_out, c_out, 9, padding=4), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True))
    # Total: time O(n c_in c_out), space O(n c_out)


class PeakUNetN(nn.Module):
    """U-Net with `levels` levels; channels min(base x 2^i, cap); input (B, in_channels, n), output (B, n_peaks, n).
    peak_model.unet is the numpy copy of forward()."""

    def __init__(self, base=16, levels=4, n_peaks=2, cap=512, in_channels=1):
        super().__init__()
        ch = [min(base * 2 ** i, cap) for i in range(levels + 1)]  # - | width per level, last = bottleneck
        self.enc = nn.ModuleList([conv_block(in_channels if i == 0 else ch[i - 1], ch[i]) for i in range(levels)])
        self.bottom = conv_block(ch[levels - 1], ch[levels])
        self.up = nn.ModuleList([nn.ConvTranspose1d(ch[i + 1], ch[i], 2, 2) for i in range(levels)])
        self.dec = nn.ModuleList([conv_block(2 * ch[i], ch[i]) for i in range(levels)])
        self.pool = nn.MaxPool1d(2)
        self.head = nn.Conv1d(ch[0], n_peaks, 1)

    def forward(self, x):                                        # - | n divisible by 2^levels
        skips = []                                               # list | encoder outputs
        for i, e in enumerate(self.enc):                         # O(levels) | down path
            x = e(x if i == 0 else self.pool(x))
            skips.append(x)
        x = self.bottom(self.pool(x))                            # - | widest context
        for i in reversed(range(len(self.enc))):                 # O(levels) | up path, skip concat
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)
        # Total: time O(n base^2 levels), space O(n base)


def build_net(base=32, levels=5, cap=256, in_channels=3):
    """The spice8 network: 3 input channels (current, Vin, dVin) or 4 (plus the zoom channel), 25 output channels."""
    return PeakUNetN(base=base, levels=levels, n_peaks=OUTPUTS, cap=cap, in_channels=in_channels)  # | 50 CALL net


def heat_map_times(probabilities, time_ms):
    """(N, K, n) probabilities -> (N, K) times at the arg-max refined by a three-bin parabola, and the maxima."""
    # Total: time O(N K n), space O(N K)
    peak = probabilities.argmax(axis=-1)                                        # (N, K) bins | 140 RETURN
    confidence = np.take_along_axis(probabilities, peak[..., None], axis=-1)[..., 0]
    left = np.take_along_axis(probabilities, np.clip(peak - 1, 0, None)[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(probabilities, np.clip(peak + 1, None, probabilities.shape[-1] - 1)[..., None],
                               axis=-1)[..., 0]
    # vertex of the parabola through the three bins around the maximum (at most half a bin from it)
    curvature = left - 2 * confidence + right
    shift = np.where(curvature < 0, 0.5 * (left - right) / np.where(curvature < 0, curvature, -1.0), 0.0)
    step = time_ms[1] - time_ms[0]
    return time_ms[peak] + np.clip(shift, -0.5, 0.5) * step, confidence


def snap_card_peaks(times_ms, current, time_ms):
    """Card peaks: move each A1-B2 time to the highest input bin within +-10 bins, as the production card net."""
    # Total: time O(N K SNAP), space O(N K)
    step = time_ms[1] - time_ms[0]
    snapped = times_ms.copy()
    for name, radius in SNAP_BINS.items():
        column = CONVERTERS.index(name)
        for row in np.flatnonzero(np.isfinite(times_ms[:, column])):           # O(N) | each answer
            centre = int(round((times_ms[row, column] - time_ms[0]) / step))
            low, high = max(centre - radius, 0), min(centre + radius, current.shape[-1] - 1)
            snapped[row, column] = time_ms[low + int(np.argmax(current[row, low:high + 1]))]
    return snapped


def read_out(outputs, current, time_ms, scale):
    """Network outputs (N, 25, n) -> visible and apex times and confidences (N, 8), currents in A (N, 9, n)."""
    # Total: time O(N n), space O(N n)
    probabilities = 1.0 / (1.0 + np.exp(-outputs[:, :CURRENTS.start]))         # (N, 16, n) sigmoid
    visible_ms, visible_confidence = heat_map_times(probabilities[:, VISIBLE], time_ms)
    apex_ms, apex_confidence = heat_map_times(probabilities[:, APEX], time_ms)
    visible_ms = np.where(visible_confidence >= CONF_MIN, visible_ms, np.nan)  # absent below 0.5
    apex_ms = np.where(apex_confidence >= CONF_MIN, apex_ms, np.nan)
    visible_ms = snap_card_peaks(visible_ms, current, time_ms)
    currents_amperes = outputs[:, CURRENTS] * scale[:, None, None]             # (N, 9, n) A
    return {"visible_ms": visible_ms, "visible_confidence": visible_confidence, "apex_ms": apex_ms,
            "apex_confidence": apex_confidence, "currents_amperes": currents_amperes}
