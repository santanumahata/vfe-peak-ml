# VFE-board QC peak finding (ML) — Runbook (detail), steps 94–98: v2.4 hump-state read-out (P01/P02 or merged)

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-01. My physics input of the day: P01 comes from converter C and P02 from converter D of card A, so a
lone or very small hump should not be named C or D. Step 94 adds a read-out to the tester's peak model: with a
`hump_state` block in the JSON, P01 and P02 are named only when the real P01/P02 labels would count both humps (label
rule `lvr_tester/ml/train/p0_labels.py`: at least 0.06 A above the background, the smaller at least 0.25 x the taller
and at most 0.9 ms away, under the cap); otherwise the answer is `P01_P02_merged`, with `hump_review` set when the
network half-sees a second hump (confidence >= 0.2) and both network humps kept in `hump_candidates`. Card peaks, P0
and the weights stay those of v2.3. Step 95 exports `v2.4-merged` (v2.3's weights plus the block); step 96 scores it
against v2.3; step 97 traces its unflagged losses; step 98 makes the plot panel and `ml/ml_peaks.csv` show the
merged hump and the review humps. Nothing is shipped: the tester's `peak_model.json` stays v2.2. Paths:
`m8=outputs/real/m8_v2_0`, `m10=outputs/real/m10_v2_3`, `m11=outputs/real/m11_v2_4`; tester commands run in
`../lvr-tester-mlpm`. Design: `workflow/pseudocode/2026-12-01_hump_state_readout.md` and, for step 98,
`workflow/pseudocode/2026-12-01_merged_hump_display.md` (both drafted, not hand-written).

### 94. Hump-state read-out in the tester (`peak_model.hump_state`), `export --hump-state`, hump columns, tests

**Known-good command:** in `../lvr-tester-mlpm`:
```bash
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_peak_model.py tests/test_ml_validate.py \
  tests/test_ml_retrain.py > ../vfe-peak-ml/scratch/2026-12-01_pytest_hump_state.log 2>&1
```

**What changed:** `lvr_tester/ml/peak_model.py` (`hump_state`; `check_hump_state`, nine hand-made cases run on load
when the block exists; `PeakModel.named_humps`); `lvr_tester/ml/train/export.py` (`HUMP_STATE` from the label
constants, `build_doc(..., hump_state=)`); `scripts/ml_retrain.py` (`export --hump-state`); `scripts/ml_validate.py`
(`hump_columns` in `--shots-csv` when the block exists); `lvr_tester/ml/train/__init__.py` (docstring: the bench now
imports `p0_window`); tests: 4 in `tests/test_peak_model.py`, 1 in `tests/test_ml_validate.py`. Backups of the seven
files: `<backup dir>/…20261201T021321.orig`.

**Expect (observed 2026-12-01):** `47 passed` (42 before, `scratch/2026-12-01_pytest_eos_copy.log`).

### 95. Export `v2.4-merged`: v2.3's networks with the `hump_state` block

**Known-good command:** in `../lvr-tester-mlpm` (paths absolute in the run):
```bash
mkdir -p $m11/logs
micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $m10/p0_s1_e16 \
  --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz \
  --version v2.4-merged --hump-state --out $m11/peak_model_v2_4_merged.json > $m11/logs/a1_export_v24.log 2>&1
```

**Expect (observed 2026-12-01):** `wrote …/peak_model_v2_4_merged.json: 82 tensors, 1969702 parameters, 10.5 MB, sha256
f46d6cd1b00e84f6..` (the same `tensors_sha256` as v2.3); `closure: {"n_shots": 2392, … "pass": true} 0 shots differ`.

### 96. Evaluation of v2.4 against v2.3: T1, the 144 eye picks of the P0 study, the 60 T4 eye-check picks

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/validate_v24_hump_state.py > outputs/real/m11_v2_4/logs/a2_validate_v24.log 2>&1
```

**Expect (observed 2026-12-01):**
- T1 closure against v2.3: `0 of 2392 shots differ` (card peaks, P0 and both network humps identical); v2.3's
  published T1 numbers come back (558 one-hump and 1,826 two-hump labels, 9.50 % false P02, 95.35 % P02 found).
- T1 by rule label: one-hump (558) two 5.02 % / merged 92.83 % / none 2.15 %, review 10.39 %; two-hump (1,826) two
  94.80 % / merged 4.76 % / none 0.44 %, review 3.83 %.
- One-hump labels called two: v2.4 5.02 % (28 shots); v2.3 names two channels on 8.78 %. Merged hump within 0.02 ms of
  the label: 90.68 % (v2.3, one confident channel there: 87.81 %).
- Two-hump labels called two with both humps within 0.02 ms: v2.4 92.44 %, v2.3 93.48 %. 87 become merged (64 with the
  review flag), 8 none (6 flagged).
- Review share by voltage: 9 V 5.69 %, 10 V 11.87 %, 11 V 1.84 %, 12 V 2.68 % (all voltages 5.52 %).
- Eye picks of the P0 study, 128 clear (16 marked unclear, left out): exact agreement (as many humps named as seen,
  every picked position within 0.02 ms) v2.3 93.75 %, v2.4 92.97 %; the one shot v2.4 loses is merged with the review
  flag set. Unseen validation runs (29 shots): both 96.55 %.
- T4 eye-check picks: local v2.3 = lxplus tables (worst 4.9e-6 ms, 5.0e-5 in confidence). Sure shots (42): exact v2.3
  76.19 %, v2.4 69.05 %; the 3 shots v2.4 loses are all merged with the review flag set (4 flags on the 42); no shot
  where v2.4 is right and v2.3 wrong.
- Done criteria: PASS closure, PASS same sha256, PASS T4 closure; FAIL one-hump labels called two below 4.75 % (5.02 %),
  FAIL two-hump labels with both humps within 0.02 ms at least 93 % (92.44 %), FAIL eye-pick agreement v2.4 >= v2.3
  (92.97 % vs 93.75 %).
- Outputs: `outputs/real/m11_v2_4/validation_v24_summary.json`, `validation_v24_t1_shots.csv`,
  `validation_v24_eye_picks.csv`, `validation_v24_t4_eye_shots.csv`. The CSVs end lines with `\r\n` (Python csv):
  strip `\r` before comparing the last column in awk.

### 97. Why 25 two-hump T1 labels lose a hump under v2.4 without a review flag

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/diagnose_v24_silent_losses.py > outputs/real/m11_v2_4/logs/a3_diagnose_v24_silent_losses.log 2>&1
```
For every two-hump label that v2.4 calls merged or none, the script rebuilds the read-out's window, network humps and
cap as `find_peaks_binned` does, checks that `hump_state` gives back the shot's state and review flag, and lists the
tests each unnamed hump fails and why no review flag is set.

**Expect (observed 2026-12-01):**
- `95 two-hump labels called merged or none: 25 without review, 70 with`; `rebuilt read-out gives back state and
  review on 95 of 95 shots`.
- The cap is not the cause: no unnamed hump is over the cap in either group; read-out cap / label cap on these shots
  median 0.997 (0.995–0.998).
- Without review (25): both network channels on one hump in 20 (the second one below 0.5 confidence in 19 of them);
  in 18 of these 20 both channels sit on the labelled P02, so the network misses the earlier hump P01, in 2 both sit
  on P01. The second channel is below 0.2 confidence in the other 5. 14 of the 25 at 10 V. v2.3 names two channels on
  1 of these shots (both on the labelled P02), one on 22, none on 2: it misses all 25 too.
- With review (70): the second hump is unnamed for confidence 0.2–0.5 in 40, too small (below 0.06 A) in 18, farther
  than 0.9 ms in 3, mixed reasons in the rest; v2.3 names two channels on 23 of them.
- Reading: on these shots, wherever v2.3 names two separate humps and v2.4 does not, v2.4 sets the review flag. The
  silent losses are misses of the P0 network that v2.3 shares; with no second network hump there is nothing for the
  read-out to flag.
- Output: `outputs/real/m11_v2_4/diagnose_v24_silent_losses.csv` (one row per shot, `\n` line endings).

### 98. The merged hump on the plot panel and in `ml/ml_peaks.csv`; smoke run on real T4 shots

**Known-good commands:** in `../lvr-tester-mlpm`:
```bash
micromamba run -n $ENV python -m pytest -q -rs -p no:cacheprovider tests/test_live.py tests/test_point_ml.py \
  tests/test_plot_panel.py tests/test_ml_validate.py tests/test_peak_model.py tests/test_ml_retrain.py \
  > ../vfe-peak-ml/scratch/2026-12-01_pytest_merged_hump_display.log 2>&1
```
in vfe-peak-ml (the script stops at the start if `outputs/real/m11_v2_4/smoke_v24_ml_peaks.csv` exists, since
`point_ml.append_csv` would add to it):
```bash
micromamba run -n $ENV python -u diagnostics/smoke_v24_merged_hump_display.py \
  > outputs/real/m11_v2_4/logs/a4_smoke_v24_merged_hump_display.log 2>&1
```

**What changed** (only with a model that has the `hump_state` block; with v2.2 or v2.3 nothing changes). My choices of
2026-12-01, settled before coding:
- Plot panel (`lvr_tester/ui/plot_panel.py`, where the panel runs the model itself; folders with a stored
  `ml_peaks.csv` draw no humps, as before): a merged shot gets one filled triangle in `#bf3989`, legend
  "P01+P02 merged", hint ` · humps merged <t> ms`; on a review shot both network humps are added as hollow triangles
  in the P01/P02 colours, one size larger (legend "P01 (check by eye)", "P02 (check by eye)"), and the hint ends
  ` · review: second hump half-seen`; the zoom covers these times. Two-hump shots are drawn as before.
- `lvr_tester/ml/live.py`: the panel dict also carries `hump_state`, `hump_review`, `P01_P02_merged` and
  `hump_candidates_ms`, in ms.
- `ml/ml_peaks.csv` (`lvr_tester/ml/point_ml.py`, the row now built by `ml_peaks_row`): after the old columns,
  `hump_state`, `hump_review` (0/1), `P01_P02_merged_ms/_conf`, `P01/P02_candidate_ms/_conf/_height_A` (10 columns).
- One column builder, `peak_model.hump_state_columns`, for that file and for `ml_validate.py --shots-csv` (prefix
  `model_`; names and values as before); `ml_validate.hump_columns` removed.
- Left as they are: `campaign_shot_metrics.csv` (blank `p01_*`/`p02_*` on a merged shot) and the point summary
  (P01/P02 rows from two-hump shots only).
- Tests: 3 in `tests/test_live.py` (new file), 3 in `tests/test_point_ml.py`, 4 in `tests/test_plot_panel.py`.
  Backups of the seven edited files: `<backup dir>/…20261201T080445.orig`.

**Expect (observed 2026-12-01):**
- pytest: `120 passed in 6.19s` (3 + 15 + 55 + 9 + 19 + 19 test methods; nothing skipped, PySide6 present).
- Smoke run: v2.4 through the panel's own `_live_answers`, `_mark_humps`, `_hump_hint` and `_hump_times` and through
  `point_ml.ml_peaks_row`, on the 60 T4 eye-check shots, first shot of each case. Cases found `two`, `merged`,
  `merged + review` (no "none + review" among the 60). Hints: two (run 01368, 10 V)
  ` · humps P01 14.954, P02 15.515 ms`; merged (run 01218, 9 V) ` · humps merged 16.348 ms`, both network humps
  0.0005 ms apart; merged + review (run 01222, 10 V) ` · humps merged 15.799 ms · review: second hump half-seen`,
  network humps at 14.944 and 15.799 ms. The panel's merged time equals the CSV text on all three; CSV 3 rows,
  30 columns, the 10 hump columns last.
- Outputs: `outputs/real/m11_v2_4/smoke_v24_merged_hump_display.png`, `smoke_v24_ml_peaks.csv`. The log's first line
  reads `model None`: the print used the key `version`, the file keeps `model_version` (`v2.4-merged`); fixed in the
  script after the run.
- Not done: nothing committed, so the bench's tester is unchanged; the shipped model stays v2.2.
