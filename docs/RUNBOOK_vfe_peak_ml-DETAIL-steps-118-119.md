# VFE-board QC peak finding (ML) — Runbook (detail), steps 118–119: ripple-shape score as a fifth P0 input

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02 (executed early on 2026-12-02 before steps 110–117; recorded here without renumbering existing
steps). Step 118 measures split-Gaussian shapes of switching-ripple bumps vs. P0 humps on the m8 T1 training set, ports
the ripple-shape score (`background_input` `ripple_shape_score`, 5 channels) into `lvr-tester-mlpm`, builds the eight
`voltage|burn-in` references in `outputs/real/m13_ripple_shape/ripple_reference.json`, and verifies bit-for-bit port
closure. Step 119 trains and exports seeds 1–3 on the laptop with step 101's recipe and scores them against step 101's
`cr_median` seeds with the win rule fixed before training: the ripple-shape score does not win, and `cr_median` stays.
No model is shipped and no code is committed. Design: `workflow/pseudocode/2026-12-01_ripple_shape_score.md`.

### 118. Ripple-shape first-look study, tester port (`ripple_shape_score`), reference build, and port closure

**Known-good command:** in vfe-peak-ml (tester tests and `ripple-reference` run in `../lvr-tester-mlpm`; side effects
in `outputs/real/m13_ripple_shape/`):
```bash
micromamba run -n $ENV python -u diagnostics/ripple_shape_first_look.py \
  --output-folder outputs/real/m13_ripple_shape/first_look \
  > outputs/real/m13_ripple_shape/first_look/first_look.log 2>&1

(cd ../lvr-tester-mlpm && micromamba run -n $ENV python -m pytest -q -p no:cacheprovider \
  tests/test_ripple_shape.py tests/test_peak_model.py tests/test_ml_retrain.py) \
  > scratch/ripple_shape_batch1_tests.log 2>&1

(cd ../lvr-tester-mlpm && micromamba run -n $ENV python -u scripts/ml_retrain.py ripple-reference \
  ../vfe-peak-ml/outputs/real/m8_v2_0/shots.npz \
  --results ../vfe-peak-ml/data/archive_yaml/results \
            ../vfe-peak-ml/data/eos_2026-11-20/archive_yaml/results \
            ../vfe-peak-ml/data/eos_2026-11-24/archive_yaml/results \
  --out ../vfe-peak-ml/outputs/real/m13_ripple_shape/ripple_reference.json) \
  > outputs/real/m13_ripple_shape/ripple_reference.log 2>&1

micromamba run -n $ENV python -u diagnostics/ripple_shape_port_closure.py \
  > outputs/real/m13_ripple_shape/port_closure.log 2>&1
```

**What it does:** `diagnostics/ripple_shape_first_look.py` fits split-Gaussian bumps (`rise width`, `fall width`,
`height`) between local troughs across all 9,312 m8 T1 training windows (466 runs), verifies the fitter on 300 known
synthetic bumps, and writes `bumps.csv`, `summary.json`, and four diagnostic plots under
`outputs/real/m13_ripple_shape/first_look/`. The tester port adds `lvr_tester/ml/train/ripple_shape.py` (trough
finder, split-Gaussian fit, Mahalanobis distance capped at 10.0 against 5-round trimmed references, and
`reference_keys`) plus `tests/test_ripple_shape.py`, wires `ripple_shape_score` into `lvr_tester/ml/peak_model.py`
(`P0_BACKGROUND_INPUTS` `:222`, `P0_INPUTS_WITH_RIPPLE_SHAPE_SCORE` `:228`, `check_background_input` `:231`,
`p0_features` `:261`), `nets.py`, `export.py`, and `scripts/ml_retrain.py` (`ripple-reference` `:253`,
`--ripple-reference` `:280`), and adds `ripple_reference_key` to `diagnostics/validate_v24_hump_state.py:85`.
`ml_retrain.py ripple-reference` builds the eight `{9V,10V,11V,12V}|{before,after}` references from the training
windows and archive result YAMLs; `diagnostics/ripple_shape_port_closure.py` checks the tester implementation against
the first-look study.

**Expect (observed 2026-12-02):**
- First-look (`outputs/real/m13_ripple_shape/first_look/first_look.log`): 300-bump fitter check PASS (median rel err
  rise `1.1%`, fall `1.22%`, height `0.51%`); `9,312` training windows in `466` runs (`410` `incoming_A`, `35`
  `burnin_A`, `8` `incoming_B`, `7` `bench_check`, `6` `unknown`), `0` labels in bins `0–459`; `79,657` bumps fitted,
  `79,625` converged, `77,546` usable; `11` labels in no bump (`9` P02, `2` lone); 10–12 V median ripple length `70.0`
  bins vs. `69.5–71.0` bins per period.
- Tests (`scratch/ripple_shape_batch1_tests.log`): `100 passed, 25 subtests passed in 5.82s`.
- Reference build (`outputs/real/m13_ripple_shape/ripple_reference.log`): `8,900` windows, `43,969` usable ripple
  bumps, `639` runs with a test type (`410` `before`, `35` `after` in the training references):

| reference | bumps | core | runs | centre (rise bins, fall bins, height A) |
|---|---|---|---|---|
| `9V|before` | 6,807 | 6,324 | 410 | 10.923, 26.483, 0.206 |
| `9V|after` | 702 | 655 | 35 | 10.833, 26.138, 0.207 |
| `10V|before` | 11,150 | 10,655 | 410 | 10.841, 26.315, 0.205 |
| `10V|after` | 1,016 | 984 | 35 | 10.836, 26.079, 0.206 |
| `11V|before` | 11,181 | 10,650 | 410 | 10.831, 26.273, 0.204 |
| `11V|after` | 1,012 | 953 | 35 | 10.743, 25.959, 0.204 |
| `12V|before` | 11,088 | 10,548 | 410 | 10.748, 26.168, 0.203 |
| `12V|after` | 1,013 | 984 | 35 | 10.740, 25.917, 0.206 |

- Port closure (`outputs/real/m13_ripple_shape/port_closure.log`): Check 1 on `200` windows / `1,693` bumps —
  `{'agrees': 200}`, largest relative difference `0.0e+00` on rise, fall, and height (tol `1e-09`); Check 2 — all 8
  reference bump counts and 4-decimal medians identical to `first_look/summary.json`; `port closure: PASS`.

### 119. Ripple-shape P0 network (`ripple_shape_score`): seeds 1–3 trained, exported, and scored (does not win)

**Known-good command:** in vfe-peak-ml (training loop runs in `../lvr-tester-mlpm`; side effects in
`outputs/real/m13_ripple_shape/`):
```bash
(cd ../lvr-tester-mlpm && W8=../vfe-peak-ml/outputs/real/m8_v2_0 && W10=../vfe-peak-ml/outputs/real/m10_v2_3 && W13=../vfe-peak-ml/outputs/real/m13_ripple_shape && mkdir -p "$W13/logs" && for seed in 1 2 3; do
  echo "$(date +%H:%M:%S) seed $seed: pre-training"
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "$W8/shots.npz" --pseudo "$W10/p0_pseudo.npz" --jitter 25 --seed $seed --epochs 16 --background-input ripple_shape_score --ripple-reference "$W13/ripple_reference.json" --out "$W13/ripple_shape_score_s$seed/p0_pre" > "$W13/logs/ripple_shape_score_s${seed}_pre.log" 2>&1 &&
  echo "$(date +%H:%M:%S) seed $seed: fine-tuning" &&
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "$W8/shots.npz" --pseudo "$W10/p0_pseudo.npz" --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init "$W13/ripple_shape_score_s$seed/p0_pre/model.pt" --finetune --p0-labels "$W8/p0_labels.npz" --anchor "$W8/anchor.npz" --background-input ripple_shape_score --ripple-reference "$W13/ripple_reference.json" --out "$W13/ripple_shape_score_s$seed/p0_ft" > "$W13/logs/ripple_shape_score_s${seed}_ft.log" 2>&1 &&
  echo "$(date +%H:%M:%S) seed $seed: export" &&
  micromamba run -n $ENV python -u scripts/ml_retrain.py export "$W8/shots.npz" --card "$W8/card" --p0 "$W13/ripple_shape_score_s$seed/p0_ft" --anchor "$W8/anchor.npz" --pseudo "$W10/p0_pseudo.npz" --p0-labels "$W8/p0_labels.npz" --version retest-ripple_shape_score-s$seed --out "$W13/ripple_shape_score_s$seed/peak_model.json" --hump-state > "$W13/logs/ripple_shape_score_s${seed}_export.log" 2>&1 || break
done) > scratch/2026-12-02_laptop_train_ripple_shape.log 2>&1

micromamba run -n $ENV python -u diagnostics/score_ripple_shape_retest.py \
  > scratch/2026-12-02_score_ripple_shape_retest.log 2>&1
```

**What it does:** trains and exports seeds 1–3 of the 5-channel `ripple_shape_score` P0 network on the laptop with step
101's recipe (16 epochs pre-training on m10 pseudo windows, 6 epochs fine-tuning at `lr=3e-4` on m8 P0 labels and
anchor, export with m8's card network and `--hump-state`). `diagnostics/score_ripple_shape_retest.py` imports step
102's measures, self-check, win rule, and tables (`score_ripple_shape_retest.py:32`) to score `v2.3_laptop_s1`,
step 101's `cr_median` seeds 1–3, and `ripple_shape_score` seeds 1–3 on T1 (2,392 shots, 528 `before` + 70 `after` per
voltage), my 128 clear eye picks, and the 42 sure T4 eye-check shots (all 60 T4 eye shots scored as `before`), writing
`outputs/real/m13_ripple_shape/score_summary.json` and `score_per_model.csv`.

**Expect (observed 2026-12-02):**
- Training (`scratch/2026-12-02_laptop_train_ripple_shape.log`): `00:58:32`–`02:37:10` (~`33 min/seed`; GPU training
  took `76.4–77.2 s` in pre-training and `41.4–41.9 s` in fine-tuning, while per-window bump fitting dominated wall
  time). Each training log carries one benign cuDNN workspace warning (Gotchas). Share within 0.02 ms (6,603 pseudo
  labels; 4,210 validation-run labels) and export closure (`1,969,846` params, `10.6 MB`):

| seed | pre-training, pseudo val | fine-tuning, pseudo val | fine-tuning, val runs vs P0 labels | export closure (`sha256` prefix) |
|---|---|---|---|---|
| 1 | 0.6894 | 0.6939 | 0.9508 | pass, 0 of 2,392 differ (`a1ba8071`) |
| 2 | 0.6853 | 0.6948 | 0.9480 | pass, 0 of 2,392 differ (`f66fd012`) |
| 3 | 0.6626 | 0.6783 | 0.9401 | pass, 0 of 2,392 differ (`c7960b14`) |

- Scoring (`scratch/2026-12-02_score_ripple_shape_retest.log`): self-check on `v2.3_laptop_s1` passes all 4 metrics
  (`A 0.929688`, `B 0.924425`, `C 0.050179`, `T4 0.690476`); step-102 closure on `cr_median` seeds 1–3 has largest
  difference `0.0e+00 ok`. T1 runtime (2,392 shots): `cr_median` `28 s` (`11.7 ms/shot`), `ripple_shape_score`
  `99–101 s` (`41.4–42.2 ms/shot`, ~`3.6×` slower). Seed means (spread):

| | A, eye picks | B, two-hump called two | C, one-hump called two | T4 sure (reported only) |
|---|---|---|---|---|
| `cr_median` | 91.15 % (1.56) | 91.71 % (0.99) | 4.30 % (0.54) | 68.25 % (7.14) |
| `ripple_shape_score` | 89.84 % (0.00) | 91.40 % (1.31) | 4.06 % (1.79) | 70.63 % (4.76) |

Verdict line:
```text
[retest] ripple_shape_score vs cr_median: A_eye_exact -1.30, B_twohump_two_at_labels_ALL -0.31, C_onehump_called_two_ALL -0.24 points; rules {'A': False, 'B': False, 'C': True}; does not win
```
Per-voltage means (spread): B (`9/10/11/12 V`) `91.92 (1.98) / 82.20 (3.09) / 94.14 (0.57) / 93.90 (1.33)` vs.
`cr_median` `91.92 (1.32) / 81.58 (4.01) / 94.71 (0.76) / 94.79 (0.19)`; C `2.08 (3.47) / 5.10 (3.73) / 5.02 (4.11) /
3.20 (4.11)` vs. `2.31 (2.78) / 5.35 (2.24) / 2.74 (2.74) / 5.94 (4.11)`.
