#!/usr/bin/env python3
# Purpose: the U-Net copied into src/spice8_model.py gives the production PeakUNetN's output (same weights, same input)
# Inputs:  lvr-tester-mlpm lvr_tester/ml/train/nets.py (read only), src/spice8_model.py
# Outputs: printed max |difference| per configuration
# Total: time O(configurations x n base^2 levels), space O(n base)
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO.parent / "lvr-tester-mlpm"))                         # <root>/vfe_peak_ml/lvr-tester-mlpm
import spice8_model  # noqa: E402
from lvr_tester.ml.train import nets  # noqa: E402

# Step 1: for the production card-net shape and the spice8 shape, copy the production weights into the copied class
for base, levels, outputs, cap in ((8, 3, 4, 512), (32, 5, 25, 256)):
    torch.manual_seed(1)
    production = nets.PeakUNetN(base, levels, n_peaks=outputs, cap=cap, in_channels=3).eval()
    copied = spice8_model.PeakUNetN(base, levels, n_peaks=outputs, cap=cap, in_channels=3).eval()
    copied.load_state_dict(production.state_dict(), strict=True)
    # Step 2: the same random input through both, in evaluation mode
    x = torch.randn(4, 3, 5120)
    with torch.no_grad():
        difference = (production(x) - copied(x)).abs().max().item()
    print(f"base {base}, levels {levels}, outputs {outputs}: max |production - copied| = {difference:.3e}")
