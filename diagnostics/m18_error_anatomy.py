#!/usr/bin/env python3
# Purpose: m18 error anatomy -- why the spice8 network misses on real shots: no confident answer, a fixed time offset
#          (label convention) or a broad scatter (shape mismatch). On the step-102 T1 shots: the card peaks A1-B2
#          against the eye-corrected card labels (raw, and as read out after the +-10 bin snap), and the C1/D1 humps
#          against the rule labels P01/P02 on one-hump and two-hump shots. On the held-out replay shots (no labels):
#          the share of confident answers per converter, head and setting.
# Created: 2026-12-04
# Inputs:  the benchmark shots and labels exactly as diagnostics/m18_score.py builds them; the replay shots as
#          diagnostics/m18_c2d2_audit.py reads them; outputs/real/m18_spice8/<tag>/{model.pt, metrics.json}
# Outputs: outputs/real/m18_spice8/<tag>/error_anatomy.json
#
#   micromamba run -n $ENV python -u diagnostics/m18_error_anatomy.py --tag <tag>
#
# Total: time O(N x network), space O(N x 25 x 5120 / batches)
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]                                       # <root>/vfe_peak_ml/vfe-peak-ml
REVERSE = REPO.parents[1] / "spice" / "reverse"                                  # <root>/spice/reverse
sys.path.insert(0, str(REPO / "diagnostics"))
sys.path.insert(0, str(REPO / "src"))
import m18_c2d2_audit as audit  # noqa: E402  run_number(), SETTINGS
import m18_score as score  # noqa: E402  benchmark_shots(), CARD_LANDMARKS, MATCH_MS, OUT
import spice8_data  # noqa: E402
import spice8_model  # noqa: E402

CONVERTERS = spice8_model.CONVERTERS
CONF_MIN = spice8_model.CONF_MIN
PERCENTILE_LEVELS = (5, 25, 50, 75, 95)


def share(flags):
    """Share of True values, rounded; None for an empty selection."""
    # Total: time O(n), space O(1)
    flags = np.asarray(flags, bool)
    return round(float(flags.mean()), 5) if flags.size else None


def percentiles(values):
    """Finite values -> their count and the 5/25/50/75/95 % points, rounded (ms for errors)."""
    # Total: time O(n log n), space O(n)
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    points = np.percentile(values, PERCENTILE_LEVELS)
    return {"n": int(values.size), **{f"p{level}": round(float(point), 4)
                                      for level, point in zip(PERCENTILE_LEVELS, points)}}


def load_network(tag):
    """The trained network of <tag>, on the GPU when there is one; True when it reads the zoom channel."""
    # Total: time O(parameters), space O(parameters)
    folder = score.OUT / tag
    metrics = json.loads((folder / "metrics.json").read_text())
    in_channels = int(metrics.get("in_channels", 3))                             # 4 = with the zoom channel
    net = spice8_model.build_net(metrics["base"], metrics["levels"], metrics["cap"], in_channels)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return net.to(device).eval(), device, in_channels == 4


def network_heads(net, device, zoom, current, vin, time_ms):
    """(N, n) shots -> raw times and confidences (N, 8) of both heads, and the visible times as read out."""
    # Total: time O(N x network), space O(N x 8)
    collected = {"visible_ms": [], "visible_confidence": [], "apex_ms": [], "apex_confidence": [],
                 "visible_read_out_ms": []}
    for batch_start in range(0, len(current), 64):                              # O(N / 64) batches
        batch = slice(batch_start, batch_start + 64)
        x, _ = spice8_data.network_input(current[batch], vin[batch], zoom)
        with torch.no_grad():
            outputs = net(torch.from_numpy(x).to(device)).float().cpu().numpy()
        probabilities = 1.0 / (1.0 + np.exp(-outputs[:, :spice8_model.CURRENTS.start]))   # (B, 16, n) sigmoid
        visible_ms, visible_confidence = spice8_model.heat_map_times(probabilities[:, spice8_model.VISIBLE], time_ms)
        apex_ms, apex_confidence = spice8_model.heat_map_times(probabilities[:, spice8_model.APEX], time_ms)
        # the read-out of spice8_model.read_out: absent below CONF_MIN, card peaks snapped to the highest input bin
        found_visible_ms = np.where(visible_confidence >= CONF_MIN, visible_ms, np.nan)
        collected["visible_read_out_ms"].append(spice8_model.snap_card_peaks(found_visible_ms, x[:, 0], time_ms))
        collected["visible_ms"].append(visible_ms)
        collected["visible_confidence"].append(visible_confidence)
        collected["apex_ms"].append(apex_ms)
        collected["apex_confidence"].append(apex_confidence)
    return {key: np.concatenate(arrays) for key, arrays in collected.items()}


def card_anatomy(heads, table):
    """Card peaks A1-B2 on the labelled T1 shots: confident share, confidence, signed errors raw and read out."""
    # Total: time O(N_T1), space O(N_T1)
    t1_shot_index = np.array([entry["shot_index"] for entry in table if entry["set"] == "t1"])
    dataset_rows = np.array([table[shot_index]["dataset_row"] for shot_index in t1_shot_index])
    with np.load(REPO / "outputs/real/m8_v2_0/shots.npz") as shot_file:      # the labels m18_score.card_scores uses
        card_ok, card_ms = shot_file["card_ok"][dataset_rows], shot_file["card_ms"][dataset_rows]
    assert card_ok.dtype == bool and card_ms.shape == (len(dataset_rows), len(score.CARD_LANDMARKS))
    labelled_shots = t1_shot_index[card_ok]
    cards = {}
    for label_column, name in enumerate(score.CARD_LANDMARKS):
        converter_index = CONVERTERS.index(name)
        label_ms = card_ms[card_ok, label_column]                              # (n,) ms
        confidence = heads["visible_confidence"][labelled_shots, converter_index]
        found = confidence >= CONF_MIN
        raw_error_ms = heads["visible_ms"][labelled_shots, converter_index] - label_ms
        read_out_error_ms = heads["visible_read_out_ms"][labelled_shots, converter_index] - label_ms
        hit = np.abs(read_out_error_ms) <= score.MATCH_MS + 1e-9               # as card_scores; NaN gives False
        cards[name] = {"shots": int(found.size), "within_0p02_share": share(hit), "found_share": share(found),
                       "found_but_off_share": share(found & ~hit), "confidence": percentiles(confidence),
                       "raw_error_ms_found": percentiles(raw_error_ms[found]),
                       "read_out_error_ms_found": percentiles(read_out_error_ms[found]),
                       "raw_error_ms_not_found": percentiles(raw_error_ms[~found])}
    return cards


def state_shares(called_one, called_two, selection):
    """Shares of the answers none / one hump / two humps over the selected shots."""
    # Total: time O(n), space O(n)
    return {"none": share(~(called_one | called_two)[selection]), "one": share(called_one[selection]),
            "two": share(called_two[selection])}


def hump_anatomy(heads, table):
    """C1/D1 visible peaks -> the hump answer of m18_score.p0_answer; states and signed errors against P01/P02."""
    # Total: time O(N_T1), space O(N_T1)
    t1_entries = [entry for entry in table if entry["set"] == "t1"]
    t1_shot_index = np.array([entry["shot_index"] for entry in t1_entries])
    label_kind = np.array([entry["label_kind"] for entry in t1_entries], dtype=object)
    label_ms = np.array([[entry["label_p01_ms"], entry["label_p02_ms"]] for entry in t1_entries])  # (n, 2) ms
    columns = [CONVERTERS.index("C1"), CONVERTERS.index("D1")]
    times_ms = heads["visible_ms"][t1_shot_index][:, columns]                  # (n, 2) ms, C1 then D1
    confidence = heads["visible_confidence"][t1_shot_index][:, columns]
    found = confidence >= CONF_MIN
    # p0_answer: two humps when both are found more than 0.02 ms apart, else one hump at the surer answer
    called_two = found.all(axis=1) & (np.abs(times_ms[:, 0] - times_ms[:, 1]) > score.MATCH_MS)
    called_one = found.any(axis=1) & ~called_two
    rows = np.arange(len(t1_entries))
    one_answer_ms = np.where(called_one, times_ms[rows, np.argmax(confidence, axis=1)], np.nan)
    p01_answer_ms = np.where(called_two, times_ms.min(axis=1), np.nan)          # time order names the humps
    p02_answer_ms = np.where(called_two, times_ms.max(axis=1), np.nan)
    # two-hump labels: both named humps within 0.02 ms is measure B; the gap error shows a geometry mismatch
    two = label_kind == "two"
    p01_error_ms, p02_error_ms = p01_answer_ms - label_ms[:, 0], p02_answer_ms - label_ms[:, 1]
    both_near = (np.abs(p01_error_ms) <= score.MATCH_MS) & (np.abs(p02_error_ms) <= score.MATCH_MS)
    gap_error_ms = (p02_answer_ms - p01_answer_ms) - (label_ms[:, 1] - label_ms[:, 0])
    distance_ms = np.abs(one_answer_ms[:, None] - label_ms)                     # (n, 2), NaN without label/answer
    nearest_label = np.argmin(np.where(np.isfinite(distance_ms), distance_ms, np.inf), axis=1)
    one_answer_error_ms = one_answer_ms - label_ms[rows, nearest_label]
    humps = {"two_hump": {"shots": int(two.sum()), "states": state_shares(called_one, called_two, two),
                          "both_within_0p02_share": share(both_near[two]),
                          "found_share": {"C1": share(found[two, 0]), "D1": share(found[two, 1])},
                          "p01_error_ms_called_two": percentiles(p01_error_ms[two & called_two]),
                          "p02_error_ms_called_two": percentiles(p02_error_ms[two & called_two]),
                          "gap_error_ms_called_two": percentiles(gap_error_ms[two & called_two]),
                          "label_gap_ms": percentiles((label_ms[:, 1] - label_ms[:, 0])[two]),
                          "one_answer_error_to_nearest_label_ms": percentiles(one_answer_error_ms[two & called_one])}}
    # one-hump labels: called two is measure C; the second answer's offset from the label shows what it marks
    one = label_kind == "one"
    nearer_column = np.argmin(np.abs(times_ms - label_ms[:, :1]), axis=1)      # (n,) answer nearer to the label
    nearer_error_ms = times_ms[rows, nearer_column] - label_ms[:, 0]
    other_offset_ms = times_ms[rows, 1 - nearer_column] - label_ms[:, 0]
    humps["one_hump"] = {"shots": int(one.sum()), "states": state_shares(called_one, called_two, one),
                         "found_share": {"C1": share(found[one, 0]), "D1": share(found[one, 1])},
                         "one_answer_error_ms": percentiles((one_answer_ms - label_ms[:, 0])[one & called_one]),
                         "called_two_nearer_error_ms": percentiles(nearer_error_ms[one & called_two]),
                         "called_two_other_offset_ms": percentiles(other_offset_ms[one & called_two])}
    return humps


def found_shares(heads, shot_index):
    """Share of confident answers and the median confidence per converter and head over the given shots."""
    # Total: time O(N x 8), space O(N x 8)
    shares = {}
    for head in ("visible", "apex"):
        confidence = heads[f"{head}_confidence"][shot_index]                  # (n, 8)
        shares[head] = {name: {"found_share": share(confidence[:, converter_index] >= CONF_MIN),
                               "confidence_p50": round(float(np.median(confidence[:, converter_index])), 4)}
                        for converter_index, name in enumerate(CONVERTERS)}
    return shares


def replay_anatomy(net, device, zoom):
    """Held-out replay shots (no labels): share of confident answers per converter, head and setting."""
    # Total: time O(R x 4 x 5 x network), space O(R x 4 x 5 x 8)
    cache = np.load(REVERSE / "data" / "run_means_10us.npz")
    benchmark = set(json.loads((score.OUT / "benchmark_run_numbers.json").read_text())["union"])
    held_out = [index for index, folder_name in enumerate(cache["run_folder"])
                if audit.run_number(folder_name) in benchmark]
    current = cache["current_shots"][held_out].astype(np.float32)               # (R, 4, 5, 5000) A
    vin = cache["vin_shots"][held_out].astype(np.float32)
    run_count, setting_count, shot_count, bin_count = current.shape
    time_ms = cache["time_ms"][0] + 0.01 * np.arange(spice8_data.BINS)          # the grid of m18_c2d2_audit
    heads = network_heads(net, device, zoom, spice8_data.pad(current.reshape(-1, bin_count)),
                          spice8_data.pad(vin.reshape(-1, bin_count)), time_ms)
    replay = {"runs": run_count, "shots": int(run_count * setting_count * shot_count)}
    for head in ("visible", "apex"):
        confidence = heads[f"{head}_confidence"].reshape(run_count, setting_count, shot_count, len(CONVERTERS))
        replay[head] = {}
        for converter_index, name in enumerate(CONVERTERS):
            per_setting = {setting: share(confidence[:, setting_index, :, converter_index] >= CONF_MIN)
                           for setting_index, setting in enumerate(audit.SETTINGS)}
            replay[head][name] = {"found_share": per_setting,
                                  "confidence_p50": round(float(np.median(confidence[..., converter_index])), 4)}
    return replay


def spread_text(entry):
    """'p5/p25/p50/p75/p95 (n)' of a percentiles() entry, or '-' when it is empty."""
    # Total: time O(1), space O(1)
    if entry["n"] == 0:
        return "-"
    return "/".join(f"{entry[f'p{level}']:+.3f}" for level in PERCENTILE_LEVELS) + f" (n {entry['n']})"


def print_summary(anatomy):
    """The findings, one line each; error_anatomy.json keeps everything."""
    # Total: time O(1), space O(1)
    print("T1 card peaks: within 0.02 ms | found | found but off | confidence p5/p50; errors ms p5/p25/p50/p75/p95")
    for name, entry in anatomy["t1_card_peaks"].items():
        confidence = entry["confidence"]
        print(f"  {name}: {entry['within_0p02_share']} | {entry['found_share']} | {entry['found_but_off_share']} | "
              f"{confidence['p5']:.3f}/{confidence['p50']:.3f}")
        print(f"      raw, found:       {spread_text(entry['raw_error_ms_found'])}")
        print(f"      read out, found:  {spread_text(entry['read_out_error_ms_found'])}")
        print(f"      raw, not found:   {spread_text(entry['raw_error_ms_not_found'])}")
    two, one = anatomy["t1_humps"]["two_hump"], anatomy["t1_humps"]["one_hump"]
    print(f"T1 two-hump shots ({two['shots']}): none/one/two {two['states']['none']}/{two['states']['one']}/"
          f"{two['states']['two']}; both within 0.02 ms {two['both_within_0p02_share']} (measure B); "
          f"found C1 {two['found_share']['C1']}, D1 {two['found_share']['D1']}")
    for key in ("p01_error_ms_called_two", "p02_error_ms_called_two", "gap_error_ms_called_two", "label_gap_ms",
                "one_answer_error_to_nearest_label_ms"):
        print(f"      {key}: {spread_text(two[key])}")
    print(f"T1 one-hump shots ({one['shots']}): none/one/two {one['states']['none']}/{one['states']['one']}/"
          f"{one['states']['two']} (two = measure C); "
          f"found C1 {one['found_share']['C1']}, D1 {one['found_share']['D1']}")
    for key in ("one_answer_error_ms", "called_two_nearer_error_ms", "called_two_other_offset_ms"):
        print(f"      {key}: {spread_text(one[key])}")
    for head in ("visible", "apex"):
        print(f"Found share, {head} head: T1 (median confidence) | replay {' '.join(audit.SETTINGS)}")
        for name in CONVERTERS:
            t1_entry, replay_entry = anatomy["t1_found"][head][name], anatomy["replay"][head][name]
            replay_text = " ".join(f"{replay_entry['found_share'][setting]:.3f}" for setting in audit.SETTINGS)
            print(f"  {name}: {t1_entry['found_share']:.3f} ({t1_entry['confidence_p50']:.3f}) | {replay_text}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    arguments = parser.parse_args()
    net, device, zoom = load_network(arguments.tag)
    # Step 1: the benchmark shots (T1, eye, T4 on one time grid) and both heads of the network on every shot
    _, table, binned = score.benchmark_shots()
    assert np.allclose(binned["t0_ms"], binned["t0_ms"][0]) and np.allclose(binned["dt_ms"], binned["dt_ms"][0])
    time_ms = binned["t0_ms"][0] + binned["dt_ms"][0] * np.arange(binned["X"].shape[1])
    heads = network_heads(net, device, zoom, binned["X"], binned["V"], time_ms)
    t1_shot_index = np.array([entry["shot_index"] for entry in table if entry["set"] == "t1"])
    # Step 2: on T1, the card peaks against their labels, the C1/D1 humps against P01/P02, the confident shares
    anatomy = {"tag": arguments.tag, "t1_card_peaks": card_anatomy(heads, table),
               "t1_humps": hump_anatomy(heads, table), "t1_found": found_shares(heads, t1_shot_index)}
    # Step 3: the held-out replay shots of the C2/D2 audit, confident shares only (they carry no labels)
    anatomy["replay"] = replay_anatomy(net, device, zoom)
    (score.OUT / arguments.tag / "error_anatomy.json").write_text(json.dumps(anatomy, indent=1) + "\n")
    print_summary(anatomy)


if __name__ == "__main__":
    main()
