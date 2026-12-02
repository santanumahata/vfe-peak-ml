# VFE-board QC peak finding (ML) — Runbook (detail), step 79: one-hump windows in the P0 fine-tune (v2.2-onehump candidate)

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-25, CPU only (the RTX 4070 was off its driver again). Diagnoses the residual P0 errors of `v2.1` on the
held-out runs, finds that the P0 fine-tune drops every one-hump window, retrains with them included, and exports a
candidate `v2.2-onehump`. The shipped `lvr_tester/ml/peak_model.json` is **not** touched.

### 79. Diagnose v2.1, fine-tune with one-hump windows, export & check closure

**Known-good command:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python -u diagnostics/train_p0_onehump.py   # ~13 min on 16 CPU threads
# then export (as step 75) with:
#   --p0 outputs/real/m9_v2_1/p0_onehump --version v2.2-onehump
#   --out outputs/real/m9_v2_1/peak_model_v2_2_onehump.json
#   --fixture outputs/real/m9_v2_1/reference_shots_v2_2_onehump.npz
```

**Diagnosis (v2.1, 2,392 held-out val shots, 4,210 labelled humps):**
- Deployed P0 vs the finder's `p0_ms`: **91.93 %** ≤ 0.02 ms, **95.11 %** ≤ 0.1 ms, median **3.0 µs**; no timing bias
  (median signed error **0.2 µs**), so no calibration constant helps.
- 193 failures: **87 are `p0_kind == shoulder`** (the documented "nearest vs tallest" split, blocked on Onur), **57 are
  one-hump shots**, 5 zero-hump. Only **20** of the 193 had a network candidate within 0.02 ms of the P0 label at all, so
  the read-out is not the limit.
- Read-out alternatives tried on the same weights, all ≤ baseline: sorted channels (91.6 %), combined hump heat-map with
  top-2 peak picking (90.93 %), valley-gated merge (92.10 % at best, at the cost of the hump metric), shift-TTA ±1/±2 bins
  (91.85 %). None shipped.
- Root cause of the hump errors: `nets.train_p0` fine-tunes on
  `(split == "train") & np.all(np.isfinite(real["L"]), 1)`, i.e. **two-hump windows only**. 2,565 of the 11,704 windows
  are one-hump, so the net never learned to leave the second channel silent: P01 on one-hump shots was **67.03 %** and
  channel 2 fired falsely on **56.63 %** of them.

**Fix:** fine-tune `v2.1` (init `p0_s1_e16/model.pt`) for 4 epochs at lr 3e-4 on all real training-run windows with a P01
label (one- and two-hump: 9,293 windows, of which 2,007 one-hump) plus 20,000 pseudo windows; same jitter 25 and ±15 %
`ch2:4` gain jitter.

**Expect (observed 2026-11-25):**
- 4 epochs, **715.9 s** on 16 CPU threads (`29,293` windows, batch 64); pseudo val 66.03 % (v2.1 66.12 %).
- Held-out hump scores: **P01 90.02 → 95.55 %** (one-hump **67.03 → 91.76 %**, two-hump 97.04 → 96.71 %);
  **P02 96.50 → 96.77 %**; pooled label score **91.24 → 94.56 %** (`n = 4,210`); false second hump on one-hump shots
  **56.63 → 10.39 %**.
- Deployed P0: **91.97 %** ≤ 0.02 ms, **94.82 %** ≤ 0.1 ms, median **3.0 µs** — flat against v2.1 (91.93 / 95.11), i.e. the
  fabricated humps were not costing P0 accuracy. Per voltage: 9 V 91.81, 10 V 93.14, 11 V 91.97, 12 V 90.97 %.
- Export `peak_model_v2_2_onehump.json`: **10.5 MB**, 82 tensors, 1,969,702 parameters, tensors sha256 `7acb72b9ae0074ad..`;
  NumPy = PyTorch closure on all 2,392 val shots: **`pass: true`**, **0** differ (`answers_max_bins = 3.6e-05`).
- Not done here: blind gates and EOS re-scoring (need lxplus), and the swap of the shipped JSON.
