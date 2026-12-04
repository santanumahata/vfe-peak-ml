#!/usr/bin/env python3
# Purpose: m18 win rule, part 2 -- the C2/D2 audit on real shots (no ground truth). On the replay runs whose supplies
#          never entered training: (1) repeatable: 5-shot spread of the C2 and D2 apex times no larger than A2's and
#          B2's; (2) physically consistent: C2/D2 shifts between settings within 0.05 ms of the v5 SPICE prediction;
#          (3) closure: the nine current outputs add up to the measured current within 2x the synthetic closure error.
# Inputs:  spice/reverse data/run_means_10us.npz (current_shots, vin_shots: runs x 4 settings x 5 shots x 5000 bins),
#          spice/reverse diagnostics/2026-12-04_v5_apex_times.json, outputs/real/m18_spice8/benchmark_run_numbers.json,
#          outputs/real/m18_spice8/<tag>/{model.pt, metrics.json}
# Outputs: outputs/real/m18_spice8/<tag>/c2d2_audit.json
#
#   micromamba run -n $ENV python -u diagnostics/m18_c2d2_audit.py --tag <tag>
#
# Total: time O(R x 4 x 5 x network), space O(R x 4 x 5 x 25 x 5120 / batches)
from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
REVERSE = REPO.parents[1] / "spice" / "reverse"                                  # <root>/spice/reverse
sys.path.insert(0, str(REPO / "src"))
import spice8_data  # noqa: E402
import spice8_model  # noqa: E402

SETTINGS = ("9V", "10V", "11V", "12V")
SHIFT_TOLERANCE_MS = 0.05
CLOSURE_FACTOR = 2.0
CLOSURE_WINDOW_MS = (10.0, 33.0)


def run_number(name):
    found = re.findall(r"(?<![0-9])([0-9]{5})(?![0-9])", str(name))
    return found[0] if found else None


def run_network(net, device, current, vin, time_ms, zoom):
    """(M, n) shots -> apex ms (M, 8) and closure RMSE (M,) in A over the score window."""
    # Total: time O(M x network), space O(64 x 25 x n)
    apex, closure = [], []
    window = (time_ms >= CLOSURE_WINDOW_MS[0]) & (time_ms <= CLOSURE_WINDOW_MS[1])
    for start in range(0, len(current), 64):                                    # O(M / 64) batches
        x, scale = spice8_data.network_input(current[start:start + 64], vin[start:start + 64], zoom)
        with torch.no_grad():
            outputs = net(torch.from_numpy(x).to(device)).float().cpu().numpy()
        result = spice8_model.read_out(outputs, x[:, 0], time_ms, scale)
        apex.append(result["apex_ms"])
        residual = result["currents_amperes"].sum(axis=1)[:, window] - current[start:start + 64][:, window]
        closure.append(np.sqrt(np.mean(residual ** 2, axis=1)))
    return np.concatenate(apex), np.concatenate(closure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    arguments = parser.parse_args()
    folder = REPO / "outputs/real/m18_spice8" / arguments.tag
    names = list(spice8_model.CONVERTERS)
    # Step 1: the replay shots of runs whose supplies stayed out of training (benchmark runs)
    cache = np.load(REVERSE / "data" / "run_means_10us.npz")
    benchmark = set(json.loads((REPO / "outputs/real/m18_spice8/benchmark_run_numbers.json").read_text())["union"])
    held_out = [index for index, folder_name in enumerate(cache["run_folder"]) if run_number(folder_name) in benchmark]
    current = cache["current_shots"][held_out].astype(np.float32)                 # (R, 4, 5, 5000) A
    vin = cache["vin_shots"][held_out].astype(np.float32)
    runs, settings, shots, bins = current.shape
    time_ms = cache["time_ms"][0] + 0.01 * np.arange(spice8_data.BINS)
    flat_current = spice8_data.pad(current.reshape(-1, bins))                     # (R*4*5, 5120)
    flat_vin = spice8_data.pad(vin.reshape(-1, bins))
    # Step 2: the network's branch-apex times on every shot
    metrics = json.loads((folder / "metrics.json").read_text())
    in_channels = int(metrics.get("in_channels", 3))                             # 4 = with the zoom channel
    net = spice8_model.build_net(metrics["base"], metrics["levels"], metrics["cap"], in_channels)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    apex, closure = run_network(net, device, flat_current, flat_vin, time_ms, in_channels == 4)
    apex = apex.reshape(runs, settings, shots, len(names))                        # (R, 4, 5, 8) ms
    # Step 3: repeatability -- median over runs of the 5-shot standard deviation, per setting and converter
    spread = np.nanmedian(np.std(apex, axis=2), axis=0)                           # (4, 8) ms (runs with NaN drop)
    index = {name: k for k, name in enumerate(names)}
    repeatable = {}
    for s, setting in enumerate(SETTINGS):
        reference = min(spread[s, index["A2"]], spread[s, index["B2"]])
        repeatable[setting] = {name: {"spread_ms": round(float(spread[s, index[name]]), 4),
                                      "pass": bool(spread[s, index[name]] <= reference)} for name in ("C2", "D2")}
        repeatable[setting]["A2_B2_spread_ms"] = [round(float(spread[s, index["A2"]]), 4),
                                                  round(float(spread[s, index["B2"]]), 4)]
    # Step 4: shifts between settings, per run (mean of the shots) against 12 V, median over runs; vs SPICE v5
    run_means = np.nanmean(apex, axis=2)                                          # (R, 4, 8) ms
    shift = np.nanmedian(run_means - run_means[:, SETTINGS.index("12V")][:, None], axis=0)   # (4, 8) ms
    spice = json.loads((REVERSE / "diagnostics/2026-12-04_v5_apex_times.json").read_text())["shift_vs_12V_ms"]
    consistent = {}
    for s, setting in enumerate(SETTINGS[:-1]):
        consistent[setting] = {}
        for name in ("C2", "D2", "A2", "B2"):
            difference = shift[s, index[name]] - spice[setting][name]
            consistent[setting][name] = {"network_shift_ms": round(float(shift[s, index[name]]), 4),
                                         "spice_shift_ms": spice[setting][name],
                                         "difference_ms": round(float(difference), 4),
                                         "pass": bool(abs(difference) <= SHIFT_TOLERANCE_MS)}
    # Step 5: closure on real shots against twice the synthetic validation closure
    synthetic = metrics["best"]["summary"]["closure_rmse_A_median"]
    closure_entry = {"real_median_A": round(float(np.median(closure)), 5), "synthetic_median_A": synthetic,
                     "limit_A": round(CLOSURE_FACTOR * synthetic, 5),
                     "pass": bool(np.median(closure) <= CLOSURE_FACTOR * synthetic)}
    verdict = (all(entry[name]["pass"] for entry in repeatable.values() for name in ("C2", "D2"))
               and all(entry[name]["pass"] for entry in consistent.values() for name in ("C2", "D2"))
               and closure_entry["pass"])
    audit = {"tag": arguments.tag, "runs": runs, "shots": int(runs * settings * shots),
             "found_share": {name: round(float(np.isfinite(apex[..., index[name]]).mean()), 4) for name in names},
             "repeatable": repeatable, "consistent": consistent, "closure": closure_entry, "pass": verdict}
    (folder / "c2d2_audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit, indent=1))
    print("C2/D2 audit (win rule part 2):", "PASS" if verdict else "FAIL")


if __name__ == "__main__":
    main()
