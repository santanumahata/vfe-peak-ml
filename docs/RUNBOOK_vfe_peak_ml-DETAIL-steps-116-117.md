# VFE-board QC peak finding (ML) — Runbook (detail), steps 116–117: six-channel P0 network, trained and scored

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02, after steps 114–115. Step 116 trains the six-channel P0 network (`background_input` `all_inputs`,
step 114) on the m8 T1 training runs with step 101's recipe, seeds 1–3, each exported with m8's card network and the
v2.4 read-out (`--hump-state`). Step 117 scores the three seeds with step 102's measures and win rule, fixed before
training, against step 101's cr_median seeds: it does not win, and v2.4 stays the candidate. No model is shipped and
no code is committed. Design: `workflow/pseudocode/2026-12-02_six_channel_network.md` (drafted, not hand-written).

### 116. Six-channel P0 network: seeds 1–3 trained and exported with step 101's recipe

**Known-good command:** in vfe-peak-ml (the loop runs in `../lvr-tester-mlpm`; side effects in
`outputs/real/m15_six_channel`):
```bash
(cd ../lvr-tester-mlpm && W8=../vfe-peak-ml/outputs/real/m8_v2_0 && W10=../vfe-peak-ml/outputs/real/m10_v2_3 && W13=../vfe-peak-ml/outputs/real/m13_ripple_shape && W15=../vfe-peak-ml/outputs/real/m15_six_channel && mkdir -p "$W15/logs" && for seed in 1 2 3; do
  echo "seed $seed start $(date +%H:%M:%S)"
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "$W8/shots.npz" --pseudo "$W10/p0_pseudo.npz" --jitter 25 --seed $seed --epochs 16 --background-input all_inputs --ripple-reference "$W13/ripple_reference.json" --out "$W15/all_inputs_s$seed/p0_pre" > "$W15/logs/all_inputs_s${seed}_pre.log" 2>&1 &&
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "$W8/shots.npz" --pseudo "$W10/p0_pseudo.npz" --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init "$W15/all_inputs_s$seed/p0_pre/model.pt" --finetune --p0-labels "$W8/p0_labels.npz" --anchor "$W8/anchor.npz" --background-input all_inputs --ripple-reference "$W13/ripple_reference.json" --out "$W15/all_inputs_s$seed/p0_ft" > "$W15/logs/all_inputs_s${seed}_ft.log" 2>&1 &&
  micromamba run -n $ENV python -u scripts/ml_retrain.py export "$W8/shots.npz" --card "$W8/card" --p0 "$W15/all_inputs_s$seed/p0_ft" --anchor "$W8/anchor.npz" --pseudo "$W10/p0_pseudo.npz" --p0-labels "$W8/p0_labels.npz" --version six-channel-all_inputs-s$seed --out "$W15/all_inputs_s$seed/peak_model.json" --hump-state > "$W15/logs/all_inputs_s${seed}_export.log" 2>&1 || { echo "seed $seed FAILED $(date +%H:%M:%S)"; break; }
  echo "seed $seed done $(date +%H:%M:%S)"
done) > scratch/2026-12-02_train_six_channel.log 2>&1
```

**What it does:** for each seed, step 101's recipe with `--background-input all_inputs` and the m13 ripple reference
(`outputs/real/m13_ripple_shape/ripple_reference.json`): pre-training on the m10 pseudo windows (16 epochs, jitter
25), fine-tuning from the pre-trained model on the m8 P0 labels and anchor (6 epochs, lr 3e-4), and the export with
m8's card network and `--hump-state` (version `six-channel-all_inputs-s<seed>`), which runs the closure check. A
failed command stops the loop; the log in `scratch/` prints when each seed starts and ends.

**Expect (observed 2026-12-02):** the loop log ends with `seed 3 done 12:59:18` (seed 1 started at 11:13:35; seeds 1
and 2 were done at 11:49:26 and 12:24:57): about 35 min per seed. All six training logs open with
`P0 inputs with the ripple-shape score: 24000 pseudo windows, one split-Gaussian fit per bump`, then
`P0 net (in_ch=6): train 20000 (real 0)` in pre-training and `train 29293 (real 9293)` in fine-tuning. Share within
0.02 ms (6,603 pseudo labels; 4,210 labels of the validation runs):

| seed | pre-training, pseudo val | fine-tuning, pseudo val | fine-tuning, val runs vs P0 labels | export closure |
|---|---|---|---|---|
| 1 | 0.681 | 0.696 | 0.940 | pass, 0 of 2,392 shots differ |
| 2 | 0.683 | 0.695 | 0.942 | pass, 0 of 2,392 shots differ |
| 3 | 0.685 | 0.696 | 0.940 | pass, 0 of 2,392 shots differ |

Step 101's cr_median seeds gave 94.75 / 95.08 / 94.42 % on the validation runs
(`RUNBOOK_vfe_peak_ml-DETAIL-steps-99-102.md`). Each of the six training logs carries one GPU memory warning, after
which training goes on (Gotchas).

### 117. Scoring: the six-channel seeds against step 101's cr_median seeds, win rule fixed before training (does not win)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/score_six_channel_network.py > scratch/2026-12-02_score_six_channel_network.log 2>&1
```

**What it does:** `diagnostics/score_six_channel_network.py` (new) runs 7 models through the tester: `v2.3_laptop_s1`
(v2.4's networks), step 101's `cr_median_s1`–`s3` and step 116's `all_inputs_s1`–`s3`. It uses step 102's measures,
self-check, win rule and tables (`import score_background_input_retest as retest`, `score_six_channel_network.py:32`):
B and C on the 2,392 T1 validation shots, one tester call per shot, timed; A on my 128 clear eye picks; the sure T4
eye-check shots, reported only. Two gates come before the verdict (`score_six_channel_network.py:113-118`): v2.3 seed
1 gives back v2.4's published numbers, and the cr_median seeds give back step 102's numbers. Then seed means, spreads
and the win rule (`:119-121`). Outputs: `outputs/real/m15_six_channel/score_summary.json`, `score_per_model.csv`.

**Expect (observed 2026-12-02):** `T1 rule labels: 558 one-hump, 1826 two-hump`;
`128 clear eye picks, 42 sure T4 eye shots`; self-check `ok` for A 0.929688, B 0.924425, C 0.050179 and T4 0.690476;
`step-102 closure, cr_median seeds 1-3, every measure: largest difference 0.0e+00 ok`. T1 time per shot: cr_median
15.0–15.2 ms, all_inputs 48.9–49.1 ms. Seed means (spread):

| | A, eye picks | B, two-hump called two | C, one-hump called two | T4 sure (reported only) |
|---|---|---|---|---|
| cr_median | 91.15 % (1.56) | 91.71 % (0.99) | 4.30 % (0.54) | 68.25 % (7.14) |
| all_inputs | 90.62 % (1.56) | 90.45 % (0.44) | 7.23 % (2.87) | 73.81 % (0.00) |

Last line of the log:
```text
[retest] all_inputs vs cr_median: A_eye_exact -0.52, B_twohump_two_at_labels_ALL -1.26, C_onehump_called_two_ALL +2.93 points; rules {'A': False, 'B': False, 'C': False}; does not win
```

The losses sit at 10–12 V: B −3.60 points at 10 V and −1.84 at 12 V; C +5.10 at 10 V, +1.83 at 11 V and +2.28 at
12 V; 9 V is about even (B +0.22, C −0.23).
