#!/usr/bin/env python3
# Purpose: list the run numbers of every real benchmark set (T1, P0-study eye picks, T4 eye shots, named T2/T3 gate
#          runs), so the Stage 2 synthetic training set never uses a benchmark run's de-embedded supply.
# Inputs:  outputs/real/m8_v2_0/shots.npz + outputs/real/m10_v2_3/validation_v23_arrays.npz (T1 rows);
#          data/real_shots.npz (eye-pick rows); outputs/real/m10_v2_3/run_2026-12-01/eye/eye_shots.csv (T4);
#          data/eos_2026-12-01/results/ (T4 traces); gate runs named in the runbook (steps 80-85).
# Outputs: outputs/real/m18_spice8/benchmark_run_numbers.json (run numbers per set and their union).
# Total: time O(N_shots), space O(N_runs)
from pathlib import Path
import csv
import json
import re

import numpy as np

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
OUTPUT = REPO / "outputs/real/m18_spice8/benchmark_run_numbers.json"
GATE_RUNS = ["00933", "00934", "00935", "00936", "01092", "01093", "01094", "01095",   # T2 (runbook steps 80-85)
             "00876", "00882", "00905", "00920"]                                       # T3 edge runs


def run_number(name):
    """The 5-digit tester run number inside a run folder or file name, or None."""
    found = re.findall(r"(?<![0-9])([0-9]{5})(?![0-9])", str(name))
    return found[0] if found else None


def numbers_of(names):
    return sorted({run_number(name) for name in names} - {None})


# Step 1: T1 = the validation rows of the v2.0 shot table
shots = np.load(REPO / "outputs/real/m8_v2_0/shots.npz")
t1_rows = np.load(REPO / "outputs/real/m10_v2_3/validation_v23_arrays.npz")["validation_rows"]
sets = {"T1": numbers_of(shots["run"][t1_rows])}

# Step 2: the P0-study eye picks are rows of data/real_shots.npz; take all of its runs (a superset, on purpose)
sets["eye_picks_real_shots"] = numbers_of(np.load(REPO / "data/real_shots.npz")["run"])

# Step 3: T4 eye shots and their trace folders, then the gate runs named in the runbook
with open(REPO / "outputs/real/m10_v2_3/run_2026-12-01/eye/eye_shots.csv") as handle:
    sets["T4_eye_shots"] = numbers_of(row["run"] for row in csv.DictReader(handle))
sets["T4_trace_folders"] = numbers_of(path.name for path in (REPO / "data/eos_2026-12-01/results").iterdir())
sets["gates_T2_T3"] = sorted(GATE_RUNS)

# Step 4: union and write
union = sorted(set().union(*map(set, sets.values())))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps({"sets": sets, "union": union}, indent=1) + "\n")
for name, numbers in sets.items():
    print(f"{name}: {len(numbers)} runs")
print(f"union: {len(union)} runs; wrote {OUTPUT}")
