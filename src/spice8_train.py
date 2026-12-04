#!/usr/bin/env python3
# Purpose: train the m18 spice8 network (8 visible peaks, 8 branch apexes, 9 unmixed currents) on the Stage 2
#          synthetic shards; validate every epoch with the same read-out the real-data evaluation uses
# Created: 2026-12-04
# Inputs:  data/m18_spice8/{train,validation}/ (spice/reverse src/stage2_dataset.py)
# Outputs: outputs/real/m18_spice8/<tag>/{model.pt, metrics.json, history.json}
# Pseudocode: workflow/pseudocode/2026-12-04_m18_spice8.md
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as functional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import spice8_data  # noqa: E402
import spice8_model  # noqa: E402

MATCH_MS = 0.02                             # benchmark match window (diagnostics/validate_v24_hump_state.py:43)
CLOSURE_WINDOW_MS = (10.0, 33.0)            # the Stage 1 score window


def loader(dataset, batch, shuffle, workers, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                                       generator=generator, persistent_workers=workers > 0, pin_memory=True)


def loss_terms(outputs, batch, current_weight):
    """Per-bin BCE on the 16 heat maps and MSE on the 9 currents (in units of the input scale)."""
    # Total: time O(B 25 n), space O(B 25 n)
    heat = functional.binary_cross_entropy_with_logits(outputs[:, :16].float(), batch["heat"])   # | 80 CALC loss
    currents = functional.mse_loss(outputs[:, 16:].float(), batch["currents"])
    return heat + current_weight * currents, heat, currents


class TimingTally:
    """Per head and converter: labels present, answers within MATCH_MS, |error| list, false peaks on absent labels."""

    def __init__(self):
        self.counts = {head: {key: np.zeros(8) for key in ("present", "hit", "absent", "false")}
                       for head in ("visible", "apex")}
        self.errors = {head: [[] for _ in range(8)] for head in ("visible", "apex")}
        self.closure_rmse = []

    def add(self, result, batch, time_ms):
        # Total: time O(B K + B n), space O(B K)
        for head in ("visible", "apex"):
            truth, answer = batch[f"{head}_ms"].numpy(), result[f"{head}_ms"]
            present, found = np.isfinite(truth), np.isfinite(answer)
            error = np.abs(np.where(present & found, answer - truth, np.inf))
            tally = self.counts[head]
            tally["present"] += present.sum(0)
            tally["hit"] += (error <= MATCH_MS + 1e-9).sum(0)
            tally["absent"] += (~present).sum(0)
            tally["false"] += (~present & found).sum(0)
            for k in range(8):
                self.errors[head][k] += list(error[present[:, k] & found[:, k], k])
        # closure: the nine current outputs must add up to the measured current (A), over the score window
        window = (time_ms >= CLOSURE_WINDOW_MS[0]) & (time_ms <= CLOSURE_WINDOW_MS[1])
        summed = result["currents_amperes"].sum(axis=1)[:, window]
        measured = batch["current_amperes"].numpy()[:, window]
        self.closure_rmse += list(np.sqrt(np.mean((summed - measured) ** 2, axis=1)))

    def summary(self):
        out = {}
        for head in ("visible", "apex"):
            tally = self.counts[head]
            out[head] = {name: {"within_0p02_ms": round(float(tally["hit"][k] / max(tally["present"][k], 1)), 4),
                                "median_abs_error_ms": round(float(np.median(self.errors[head][k])), 4)
                                if self.errors[head][k] else None,
                                "false_peak_share": round(float(tally["false"][k] / max(tally["absent"][k], 1)), 4),
                                "labels": int(tally["present"][k])}
                         for k, name in enumerate(spice8_model.CONVERTERS)}
        out["closure_rmse_A_median"] = round(float(np.median(self.closure_rmse)), 5)
        return out


def validate(net, data, device, current_weight, time_ms):
    """Validation loss and the timing tally with the real-data read-out."""
    # Total: time O(N 25 n), space O(B 25 n)
    net.eval()
    tally, losses = TimingTally(), []
    with torch.no_grad():
        for batch in data:                                                     # O(N / B) | 110 CALC validation
            x = batch["x"].to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16_ready(device)):
                outputs = net(x)
            on_device = {key: batch[key].to(device) for key in ("heat", "currents")}
            losses.append(loss_terms(outputs, on_device, current_weight)[0].item())
            result = spice8_model.read_out(outputs.float().cpu().numpy(), batch["x"][:, 0].numpy(), time_ms,
                                           batch["scale"].numpy())
            tally.add(result, batch, time_ms)
    net.train()
    return float(np.mean(losses)), tally.summary()


def bf16_ready(device):
    """bf16 mixed precision on GPUs that support it (RTX 4070, A100, H100); full fp32 otherwise."""
    return device == "cuda" and torch.cuda.is_bf16_supported()


def git_commit():
    try:                                                                       # no git on a batch node: empty
        completed = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                                   text=True)
    except FileNotFoundError:
        return ""
    return completed.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(REPO / "data" / "m18_spice8"))
    parser.add_argument("--out", default=str(REPO / "outputs" / "real" / "m18_spice8"),
                        help="parent folder of the <tag> output folder (a batch job writes to its scratch)")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--current-weight", type=float, default=10.0)
    parser.add_argument("--no-zoom", action="store_true", help="3 input channels, without the 0.5 A zoom channel")
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--cap", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-train", type=int, default=0, help="use only the first N training shots (smoke)")
    parser.add_argument("--max-validation", type=int, default=0)
    arguments = parser.parse_args()
    torch.manual_seed(arguments.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "no CUDA"
    print(f"device {device} ({device_name}), torch {torch.__version__}")
    # data: all complete shards of each split (a smoke run takes the first shots only)
    zoom = not arguments.no_zoom
    in_channels = 4 if zoom else 3
    train_set = spice8_data.ShardSet(Path(arguments.data) / "train", zoom)                # | 10 LOAD shards
    validation_set = spice8_data.ShardSet(Path(arguments.data) / "validation", zoom)
    time_ms = train_set.time_ms
    if arguments.max_train:
        train_set = torch.utils.data.Subset(train_set, range(min(arguments.max_train, len(train_set))))
    if arguments.max_validation:
        validation_set = torch.utils.data.Subset(validation_set, range(min(arguments.max_validation,
                                                                           len(validation_set))))
    train_data = loader(train_set, arguments.batch, True, arguments.workers, arguments.seed)
    validation_data = loader(validation_set, arguments.batch, False, arguments.workers, arguments.seed)
    print(f"shots: train {len(train_set)}, validation {len(validation_set)}")
    # network, optimiser and the one-cycle schedule of the production training (nets.py:9-10)
    net = spice8_model.build_net(arguments.base, arguments.levels, arguments.cap, in_channels).to(device)  # | 50
    parameters = sum(p.numel() for p in net.parameters())
    optimiser = torch.optim.AdamW(net.parameters(), lr=arguments.lr, weight_decay=arguments.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=arguments.lr,
                                                   total_steps=arguments.epochs * len(train_data))
    out = Path(arguments.out) / arguments.tag
    out.mkdir(parents=True, exist_ok=True)
    history, best_loss, started = [], np.inf, time.perf_counter()
    for epoch in range(1, arguments.epochs + 1):                                           # | 60 LOOP epoch
        epoch_started, train_losses = time.perf_counter(), []
        for batch in train_data:                                                           # | 70 LOOP batch
            x = batch["x"].to(device, non_blocking=True)
            on_device = {key: batch[key].to(device, non_blocking=True) for key in ("heat", "currents")}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16_ready(device)):
                outputs = net(x)
            loss, _, _ = loss_terms(outputs, on_device, arguments.current_weight)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()                                                              # | 90 CALL step
            schedule.step()
            train_losses.append(loss.item())
        validation_loss, summary = validate(net, validation_data, device, arguments.current_weight, time_ms)
        entry = {"epoch": epoch, "train_loss": round(float(np.mean(train_losses)), 6),
                 "validation_loss": round(validation_loss, 6), "seconds": round(time.perf_counter() - epoch_started, 1),
                 "visible_within_0p02": {k: v["within_0p02_ms"] for k, v in summary["visible"].items()},
                 "apex_within_0p02": {k: v["within_0p02_ms"] for k, v in summary["apex"].items()},
                 "closure_rmse_A_median": summary["closure_rmse_A_median"]}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if validation_loss < best_loss:                                                    # | 120 STORE best
            best_loss = validation_loss
            torch.save(net.state_dict(), out / "model.pt")
            best = {"epoch": epoch, "validation_loss": round(validation_loss, 6), "summary": summary}
        (out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    metrics = {"base": arguments.base, "levels": arguments.levels, "cap": arguments.cap, "in_channels": in_channels,
               "outputs": spice8_model.OUTPUTS, "params": parameters, "arguments": vars(arguments),
               "train_shots": len(train_set), "validation_shots": len(validation_set), "best": best,
               "device": device, "torch": torch.__version__, "repository_commit": git_commit(),
               "minutes": round((time.perf_counter() - started) / 60, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(f"best epoch {best['epoch']}, validation loss {best['validation_loss']}; wrote {out}")


if __name__ == "__main__":
    main()
