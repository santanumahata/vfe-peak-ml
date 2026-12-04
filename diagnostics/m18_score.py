#!/usr/bin/env python3
# Purpose: m18 win rule, part 1. Score the spice8 network's visible peaks on the step-102 benchmark shots with the
#          m17 measures (A clear eye picks exact, B two-hump called two within 0.02 ms, C one-hump called two,
#          T4 sure exact) and on the card peaks A1-B2 of the T1 shots against the eye-corrected labels; compare
#          with R3 and with the production card net (both minus one binomial standard error).
# Inputs:  the benchmark shots exactly as diagnostics/m17_phase1_cache.py builds them (its functions);
#          outputs/real/m17_burnin_rc/phase1/{cache_shots.csv, ensemble_cache.npz, benchmark_summary.json};
#          outputs/real/m18_spice8/<tag>/{model.pt, metrics.json}
# Outputs: outputs/real/m18_spice8/baseline_card_net.json (--baseline-only), else <tag>/score_summary.json
#
#   micromamba run -n $ENV python -u diagnostics/m18_score.py --baseline-only
#   micromamba run -n $ENV python -u diagnostics/m18_score.py --tag <tag>
#
# Total: time O(N x 5120 x network), space O(N x 5120)
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
sys.path.insert(0, str(REPO / "diagnostics"))
sys.path.insert(0, str(REPO / "src"))
import m17_phase1_benchmark as bench  # noqa: E402  measures(answers, items), load_cache()
import m17_phase1_cache as cache_module  # noqa: E402  the benchmark shots as the m17 cache built them

ens = cache_module.ens
PHASE1 = REPO / "outputs/real/m17_burnin_rc/phase1"
OUT = REPO / "outputs/real/m18_spice8"
CARD_LANDMARKS = ("A1", "B1", "A2", "B2")
MATCH_MS = 0.02
RULE_ROWS = {"A_eye_exact": ("eye", "higher"), "B_twohump_two_at_labels_ALL": ("two", "higher"),
             "C_onehump_called_two_ALL": ("one", "lower"), "t4_sure_exact": ("t4", "higher")}


def standard_error(share, count):
    return float(np.sqrt(share * (1 - share) / count))


def benchmark_shots():
    """The step-102 shots (T1, clear eye picks, sure T4) with their binned current and Vin, in cache order."""
    # Total: time O(N x 5120), space O(N x 5120)
    models = ens.load_models()                                                   # for the production binning
    shots, rows, kinds, label_p01, label_p02, eye_rows = cache_module.t1_and_eye_shots()
    t4_shots = cache_module.t4_sure_shots(models[ens.ALL_TAGS[0]].bins)
    table, binned = cache_module.benchmark_table_and_binned(shots, rows, kinds, label_p01, label_p02, eye_rows,
                                                            t4_shots)
    with open(PHASE1 / "cache_shots.csv", newline="") as handle:                 # same shots, same order
        cached = list(csv.DictReader(handle))
    for entry, saved in zip(table, cached, strict=True):
        assert (entry["set"], str(entry["dataset_row"])) == (saved["set"], saved["dataset_row"]), (entry, saved)
    return shots, table, binned


def card_scores(times_ms, table, shots):
    """Per card landmark: share of T1 shots with card_ok whose answer is within 0.02 ms of the label."""
    # Total: time O(N_T1), space O(N_T1)
    t1 = [index for index, entry in enumerate(table) if entry["set"] == "t1"]
    rows = np.array([table[index]["dataset_row"] for index in t1])
    # the loader keeps the rows of m8_v2_0/shots.npz but not its card labels: read those from the file itself
    with np.load(REPO / "outputs/real/m8_v2_0/shots.npz") as shot_file:
        card_ok, card_ms = shot_file["card_ok"][rows], shot_file["card_ms"][rows]
    assert len(shots["X"]) == 11704                                              # same rows as the file (11,704)
    usable = card_ok
    labels = card_ms[usable]                                                     # (n, 4) ms
    answers = times_ms[np.array(t1)][usable]                                     # (n, 4) ms
    hits = np.abs(answers - labels) <= MATCH_MS + 1e-9                           # NaN answers give False
    return {name: {"share": round(float(hits[:, k].mean()), 5), "n": int(len(hits)),
                   "se": round(standard_error(hits[:, k].mean(), len(hits)), 5)}
            for k, name in enumerate(CARD_LANDMARKS)}


def production_card_times():
    """A1-B2 of the production card net on every benchmark shot (all 18 networks share it): first network."""
    with np.load(PHASE1 / "ensemble_cache.npz") as cache:
        packed = cache["packed"][0, 0]                                           # (N, 24) one mode, one network
    return np.stack([packed[:, ens.F[f"{name}_ms"]] for name in CARD_LANDMARKS], axis=1)


def network_answers(tag, binned):
    """Run the spice8 network on the benchmark shots; answers in the m17 answer format plus A1-B2 in ms."""
    # Total: time O(N x network), space O(N x 25 x 5120 / batches)
    import torch
    import spice8_data
    import spice8_model
    metrics = json.loads((OUT / tag / "metrics.json").read_text())
    in_channels = int(metrics.get("in_channels", 3))                             # 4 = with the zoom channel
    net = spice8_model.build_net(metrics["base"], metrics["levels"], metrics["cap"], in_channels)
    net.load_state_dict(torch.load(OUT / tag / "model.pt", map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    time_ms = binned["t0_ms"][0] + binned["dt_ms"][0] * np.arange(binned["X"].shape[1])
    assert np.allclose(binned["t0_ms"], binned["t0_ms"][0]) and np.allclose(binned["dt_ms"], binned["dt_ms"][0])
    visible_ms, visible_confidence = [], []
    for start in range(0, len(binned["X"]), 64):                                 # O(N / 64) batches
        x, scale = spice8_data.network_input(binned["X"][start:start + 64], binned["V"][start:start + 64],
                                             zoom=in_channels == 4)
        with torch.no_grad():
            outputs = net(torch.from_numpy(x).to(device)).float().cpu().numpy()
        result = spice8_model.read_out(outputs, x[:, 0], time_ms, scale)
        visible_ms.append(result["visible_ms"]), visible_confidence.append(result["visible_confidence"])
    visible_ms, visible_confidence = np.concatenate(visible_ms), np.concatenate(visible_confidence)
    answers = [p0_answer(times, confidence) for times, confidence in zip(visible_ms, visible_confidence)]
    order = [spice8_model.CONVERTERS.index(name) for name in CARD_LANDMARKS]
    return answers, visible_ms[:, order]


def p0_answer(visible_ms, confidence):
    """C1/D1 visible peaks -> the v2.4 hump state and named humps (P01 earlier, P02 later: time order)."""
    found = [(visible_ms[k], confidence[k]) for k in (0, 1) if np.isfinite(visible_ms[k])]
    answer = {"hump_state": "none", "hump_review": False, "P01": None, "P02": None, "P01_P02_merged": None}
    if len(found) == 2 and abs(found[0][0] - found[1][0]) > MATCH_MS:
        first, second = sorted(found)
        answer.update(hump_state="two", P01=(first[0] * 1e-3, first[1]), P02=(second[0] * 1e-3, second[1]))
    elif found:
        time_ms, confidence_value = max(found, key=lambda pair: pair[1])        # one hump: the surer answer
        answer.update(hump_state="merged", P01_P02_merged=(time_ms * 1e-3, confidence_value))
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=None)
    parser.add_argument("--baseline-only", action="store_true")
    arguments = parser.parse_args()
    shots, table, binned = benchmark_shots()
    # Step 1: the production card net on the T1 card peaks, fixed before any spice8 training
    baseline = card_scores(production_card_times(), table, shots)
    if arguments.baseline_only:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "baseline_card_net.json").write_text(json.dumps(baseline, indent=1) + "\n")
        print("production card net, T1 card peaks within 0.02 ms:", json.dumps(baseline))
        return
    # Step 2: the spice8 network's answers, scored with the m17 measures and on the card peaks
    _, _, _, items = bench.load_cache()
    answers, card_ms = network_answers(arguments.tag, binned)
    scores, _ = bench.measures({index: answer for index, answer in enumerate(answers)}, items)
    card = card_scores(card_ms, table, shots)
    # Step 3: the win rule fixed on 2026-12-04, R3 and the production card net minus one standard error
    r3 = json.loads((PHASE1 / "benchmark_summary.json").read_text())["rules"]["R3|blind"]["scores"]
    counts = {"eye": len(items["eye"]), "t4": len(items["t4"]), "two": int((items["t1_kind"] == "two").sum()),
              "one": int((items["t1_kind"] == "one").sum())}
    rows = {}
    for key, (count_name, direction) in RULE_ROWS.items():
        margin = standard_error(r3[key], counts[count_name])
        limit = r3[key] - margin if direction == "higher" else r3[key] + margin
        passed = scores[key] >= limit if direction == "higher" else scores[key] <= limit
        rows[key] = {"spice8": round(scores[key], 5), "R3": round(r3[key], 5), "limit": round(limit, 5),
                     "n": counts[count_name], "pass": bool(passed)}
    for name in CARD_LANDMARKS:
        # one standard error, floored at one shot: the binomial standard error is 0 when production scores 100 %
        limit = baseline[name]["share"] - max(baseline[name]["se"], 1.0 / baseline[name]["n"])
        rows[f"card_{name}"] = {"spice8": card[name]["share"], "production": baseline[name]["share"],
                                "limit": round(limit, 5), "n": card[name]["n"], "pass": card[name]["share"] >= limit}
    summary = {"tag": arguments.tag, "rows": rows, "all_pass": all(row["pass"] for row in rows.values()),
               "all_scores": scores}
    (OUT / arguments.tag / "score_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for key, row in rows.items():
        print(key, json.dumps(row))
    print("win rule part 1:", "PASS" if summary["all_pass"] else "FAIL")


if __name__ == "__main__":
    main()
