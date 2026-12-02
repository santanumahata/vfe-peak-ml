# VFE-board QC peak finding (ML) — Runbook (detail), steps 86–93: v2.3 candidate (lone hump in P01), gates, eye check, report

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-30 and 2026-12-01. The pseudo P0 training windows labelled a lone hump in whichever channel it came
from; the real labels put a lone hump in P01 (time order). Step 86 fixes that in the tester's pseudo-window code and
rebuilds the windows; steps 87–89 train the `v2.3-lonehump` candidate, a control with the old windows, and seeds 2–3
of both, all on the laptop (`$ENV`, RTX 4070) from the `m8_v2_0` inputs of 24 November; steps 90–91 run the release
gates T2–T4 from a copy of the 28 November lxplus checkout; step 92 is my own eye check on 60 T4 shots; step 93 is the
report comparing v2.3 with the stock finder on T4. Nothing is shipped: the tester's `peak_model.json` stays v2.2
(md5 `7582d5e2fae1552c85a251bb7cc4ba3c`). Paths below: `m8=outputs/real/m8_v2_0`, `m10=outputs/real/m10_v2_3`,
`old_pseudo=outputs/real/m9_v2_1/p0_pseudo.npz`; tester commands run in `../lvr-tester-mlpm`.

### 86. Lone pseudo label to P01 (`pseudo.py`), tests, rebuild the pseudo P0 windows

**Known-good command:**
```bash
# in ../lvr-tester-mlpm; before and after the edit of lvr_tester/ml/train/pseudo.py and tests/test_ml_retrain.py:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ml_retrain.py
micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo ../vfe-peak-ml/$m8/shots.npz --n-train 20000 --n-val 4000 --seed 0 \
  --out ../vfe-peak-ml/$m10/p0_pseudo.npz > ../vfe-peak-ml/$m10/logs/pseudo.log 2>&1
```

**Change:** `visible_labels()` in `lvr_tester/ml/train/pseudo.py` moves a lone label from P02 to P01 (`lab[::-1]`),
as `p0_labels.find_p0_v2` does for real shots; docstring updated. One new test in `tests/test_ml_retrain.py`.
Backups `<backups-dir>/lvr_tester/ml/train/pseudo.py.20261130T234049.orig`,
`<backups-dir>/tests/test_ml_retrain.py.20261130T234049.orig`.

**Expect (observed 2026-11-30):**
- tests: `18 passed` before, `19 passed` after (`scratch/2026-11-30_pytest_ml_retrain_{before,after}.log`).
- `pseudo.log`: label states train `resolved 20970, merged 5036, shoulder 6258, hidden 3195, absent 4541`, val
  `4225, 1008, 1217, 657, 893`; donor pool `{'train': 8587, 'val': 2177}`; `p0_pseudo.npz` + `.meta` (command, seed,
  ranges, shots file) in `$m10/`.

### 87. Train and export `v2.3-lonehump` (seed 1) and the control on the old windows

**Known-good command:** one chain, in `../lvr-tester-mlpm` (paths absolute in the run, shortened here):
```bash
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed 1 --epochs 16 \
  --out $m10/p0_pre_s1_e16 > $m10/logs/b1_train_p0_pre.log 2>&1 &&
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed 1 --epochs 6 \
  --lr 3e-4 --init $m10/p0_pre_s1_e16/model.pt --finetune --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz \
  --out $m10/p0_s1_e16 > $m10/logs/b2_train_p0_finetune.log 2>&1 &&
micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $m10/p0_s1_e16 --anchor $m8/anchor.npz \
  --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz --version v2.3-lonehump \
  --out $m10/peak_model_v2_3_lonehump.json --fixture $m10/reference_shots_v2_3_lonehump.npz > $m10/logs/b3_export.log 2>&1
# control: the same three commands with --pseudo $old_pseudo, out folder $m10/control_oldpseudo/, version
# v2.3-control-oldpseudo, logs b4_control_train_p0_pre.log, b5_control_train_p0_finetune.log, b6_control_export.log
```

**Expect (observed 2026-11-30):**
- `b2`: `val runs vs p0 labels {'n_labels': 4210, 'within_0.02ms': 0.952...}`.
- `b3` and `b6`: `closure: {"n_shots": 2392, ... "pass": true} 0 shots differ`.
- `peak_model_v2_3_lonehump.json`: md5 `860677a9a6674da8b8f9f1182ee343fc`, `tensors_sha256` `f46d6cd1b00e84f6...`;
  card network unchanged from v2.2.

### 88. Per-shot table in `ml_validate.py` (`--shots-csv`); T1 validation of v2.3 and the control

**Known-good command:**
```bash
# in ../lvr-tester-mlpm, after the edit of scripts/ml_validate.py and tests/test_ml_validate.py:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ml_validate.py
# in vfe-peak-ml:
micromamba run -n $ENV python -u diagnostics/validate_v23_candidate.py > $m10/logs/c1_validate_v23_candidate.log 2>&1
```

**Change:** `--shots-csv` writes one row per shot: finder card peaks (any count), finder landmarks (four-peak shots
only), model ms and confidence for P0, P01, P02, A1–B2, P0 rule and guard flags (`shot_row()`); design
`workflow/pseudocode/2026-11-30_ml_validate_shots_csv.md`. Backups
`<backups-dir>/scripts/ml_validate.py.20261130T235533.orig`, `<backups-dir>/tests/test_ml_validate.py.20261130T235533.orig`.

**Expect (observed 2026-11-30):** `8 passed`; the T1 table (`$m10/validation_v23_summary.json`):

| model | P0 ≤0.02 | P0 ≤0.1 | humps | 10 V | 1-hump false P02 | 2-hump P02 | eye val | eye all |
|---|---|---|---|---|---|---|---|---|
| v2.2 | 91.97 | 94.82 | 94.56 | 91.16 | 10.39 | 94.03 | 96.08 | 94.14 |
| v2.3 | 92.64 | 95.48 | 95.20 | 91.59 | 9.50 | 95.35 | 98.04 | 94.53 |
| control | 92.35 | 95.11 | 94.94 | 90.94 | 6.45 | 93.92 | 98.04 | 94.53 |

### 89. Seeds 2 and 3 of v2.3 and the control, export, T1 validation with seeds

**Known-good command:**
```bash
# in ../lvr-tester-mlpm
for seed in 2 3; do for variant in lonehump control; do
  pseudo_file=$m10/p0_pseudo.npz; [ $variant = control ] && pseudo_file=$old_pseudo
  out_dir=$m10/seeds/${variant}_s$seed
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $pseudo_file --jitter 25 --seed $seed --epochs 16 \
    --out $out_dir/p0_pre > $m10/logs/d_seed_${variant}_s${seed}_pre.log 2>&1 &&
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $pseudo_file --jitter 25 --seed $seed --epochs 6 \
    --lr 3e-4 --init $out_dir/p0_pre/model.pt --finetune --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz \
    --out $out_dir/p0_ft > $m10/logs/d_seed_${variant}_s${seed}_ft.log 2>&1
done; done
# export per seed: as step 87 with --p0 $m10/seeds/<variant>_s$seed/p0_ft, --version v2.3-lonehump-s$seed or
# v2.3-control-oldpseudo-s$seed, out/fixture in the seed folder, logs d_seed_<variant>_s<seed>_export.log
# in vfe-peak-ml:
micromamba run -n $ENV python -u diagnostics/validate_v23_candidate.py --with-seeds > $m10/logs/c2_validate_v23_seeds.log 2>&1
```

**Expect (observed 2026-12-01):** every export `closure ... "pass": true} 0 shots differ`; the seed rows of
`c2_validate_v23_seeds.log`:

| model | P0 ≤0.02 | P0 ≤0.1 | humps | 10 V | 1-hump false P02 | 2-hump P02 | eye val | eye all |
|---|---|---|---|---|---|---|---|---|
| v2.3_s2 | 92.27 | 95.36 | 94.70 | 90.83 | 9.32 | 94.36 | 98.04 | 93.75 |
| control_s2 | 92.31 | 95.19 | 95.20 | 92.58 | 8.60 | 94.80 | 98.04 | 94.53 |
| v2.3_s3 | 92.47 | 95.19 | 94.51 | 91.48 | 10.93 | 94.69 | 96.08 | 93.75 |
| control_s3 | 92.02 | 95.07 | 94.63 | 91.27 | 8.60 | 94.96 | 94.12 | 92.97 |

The seed-1 gains of v2.3 over the control are within this seed spread; every control seed has a lower 1-hump false
P02. The candidate stays `v2.3-lonehump` seed 1.

### 90. lxplus: copy of the 28 Nov checkout (`lvr-tester_20261130`), my 33 files and the v2.3 JSON, md5, tests

**Known-good command:**
```bash
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch '
cd /eos/user/s/<cern-user>/vfe_peak_ml/code || exit 1
test -e lvr-tester_20261130 && { echo "lvr-tester_20261130 exists, stop"; exit 1; }
cp -a lvr-tester_20261128 lvr-tester_20261130
git -C lvr-tester_20261130 log --oneline -1
mkdir -p vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/logs'
# in ../lvr-tester-mlpm:
xargs -a ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt md5sum > ../vfe-peak-ml/scratch/2026-12-01_md5_local.txt
rsync -av --files-from=../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt -e "ssh -o BatchMode=yes" ./ \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261130/
rsync -av -e "ssh -o BatchMode=yes" ../vfe-peak-ml/outputs/real/m10_v2_3/peak_model_v2_3_lonehump.json \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m10_v2_3/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261130 && md5sum $(cat)' \
  < ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt > ../vfe-peak-ml/scratch/2026-12-01_md5_remote.txt
diff ../vfe-peak-ml/scratch/2026-12-01_md5_local.txt ../vfe-peak-ml/scratch/2026-12-01_md5_remote.txt && echo "all 33 match"
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'bash -c "
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONDONTWRITEBYTECODE=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261130
python -m pytest -q -p no:cacheprovider tests/test_ml_validate.py tests/test_ml_retrain.py tests/test_peak_model.py"' \
  > ../vfe-peak-ml/scratch/2026-12-01_pytest_eos_copy.log 2>&1
```

**Expect (observed 2026-12-01):** `3bbad75 Re-derive the peak 0 windows from a full re-analysis of the batch`;
`all 33 match`; the v2.3 JSON md5 `860677a9a6674da8b8f9f1182ee343fc` on both sides; `42 passed`. The model is
passed with `--model`; the checkout's own `lvr_tester/ml/peak_model.json` stays v2.2.

### 91. Release gates T2–T4 with v2.3 and the per-shot tables, pull, compare with v2.2

**Known-good command:** 15 ssh sessions side by side, as step 82, with `--model` and `--shots-csv` added and the
outputs in `run_2026-12-01`; T4 shown, T2/T3 have the run globs of step 82:
```bash
# on lxplus909, under LCG_110_cuda, OMP/OPENBLAS/MKL_NUM_THREADS=1, in lvr-tester_20261130; one ssh session per chunk
# with -o ServerAliveInterval=60 -o ServerAliveCountMax=30; <day> = 2026-11-25..27, <part> = 00..03:
xargs -a ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/2026-11-28_T4_runs_<day>_part<part>.txt -x -n 1000 \
  python -u scripts/ml_validate.py --model ../vfe-peak-ml/outputs/real/m10_v2_3/peak_model_v2_3_lonehump.json \
  --report ../vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate/ml_validate_T4_<day>_part<part>.json \
  --shots-csv ../vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate/shots_T4_<day>_part<part>.csv \
  > ../vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/logs/ml_validate_T4_<day>_part<part>.log 2>&1 < /dev/null
# on the laptop:
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate/ outputs/real/m10_v2_3/run_2026-12-01/validate/
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/logs/ outputs/real/m10_v2_3/run_2026-12-01/logs/
micromamba run -n $ENV python scratch/2026-12-01_compare_gate_reports.py
```

**Expect (observed 2026-12-01):** every one of the 15 logs ends `GATES: pass`; 30 files in `validate/` (15 JSON + 15
CSV); report `model_version` `v2.3-lonehump`; card statistics identical to v2.2's reports of the same sets, P0 moved.
Nine T4 ssh sessions returned 255 although the runs had finished (main detail, Gotchas).

### 92. My eye check on 60 T4 shots; lone P02 count on T4

**Known-good command:**
```bash
micromamba run -n $ENV python diagnostics/select_t4_eye_shots.py
mkdir -p data/eos_2026-12-01/results
rsync -a --files-from=outputs/real/m10_v2_3/run_2026-12-01/eye/eye_trc_files.txt -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-01/results/
micromamba run -n $ENV python diagnostics/plot_t4_eye_sheets.py
# picks by eye on blind_sheet_01..10.png -> outputs/real/m10_v2_3/run_2026-12-01/eye/my_picks.csv
micromamba run -n $ENV python diagnostics/count_lone_p02_t4.py 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/e1_count_lone_p02_t4.log
micromamba run -n $ENV python diagnostics/plot_t4_eye_sheets.py --overlay
micromamba run -n $ENV python diagnostics/score_t4_eye_check.py 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/e2_score_t4_eye_check.log
```

**Expect (observed 2026-12-01):**
- `eye_shots.csv` 60 shots (5 each of run 01138, P02 without P01, both humps at one time, hump confidence 0.2–0.8,
  then 10 per voltage; seed 20261201), `eye_trc_files.txt` 120 paths, `candidates.csv` 176 candidates,
  `blind_sheet_01..10.png`, `overlay_sheet_01..10.png`.
- `my_picks.csv`: 42 sure, 13 unsure, 5 unclear (all run 01138).
- Sure shots, within 0.02 ms: v2.2 28 correct / 9 missed / 5 false hump / 0 lone hump in P02; v2.3 32 / 9 / 1 / 0;
  the same at 0.05 ms (`eye/eye_verdicts_summary.json`).
- Lone P02 on T4 (`t4_lone_p02_count.json`, the 182 of all 16,400 shots reproduced first): v2.2 101, v2.3 63
  (9 V 3 → 7, 10 V 72 → 32, 11 V 12 → 10, 12 V 14 → 14). The control was not run on T4.

### 93. Report: v2.3 vs. the stock finder on T4, real shots from most different to closest

**Known-good command:**
```bash
micromamba run -n $ENV python writeup/make_t4_vs_finder_report.py --model v2.3 --stage rank 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/f1_report_rank.log
rsync -a --files-from=outputs/real/m10_v2_3/run_2026-12-01/report/examples_trc_files.txt -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-01/results/
micromamba run -n $ENV python writeup/make_t4_vs_finder_report.py --model v2.3 --stage figures 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/f2_report_figures.log
cd writeup/src
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_t4_vs_finder_report.tex > ../outputs/t4_vs_finder_pass1.log
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_t4_vs_finder_report.tex > ../outputs/t4_vs_finder_pass2.log
grep -n "Output written\|^!\|undefined\|Overfull\|Float too large" ../outputs/t4_vs_finder_pass2.log
```

**Expect (observed 2026-12-01):**
- `f1`: `per-shot tables reproduce the 12 gate reports`; `50 chosen shots -> examples.csv, 100 trace files`;
  `card peaks more than 0.1 ms apart: 8 shots, ranks [149, 150, 165, 167, 168, 172, 173, 174]`; one-sided
  `model_card_peak_missing 20, finder_fewer_than_four_card_peaks 33`; `ranked shots: 5,287`.
- traces: 0 missing locally after the copy; 218 `.trc` files in `data/eos_2026-12-01/results/`.
- `f2`: `examples_01..06.png, one_sided.png and card_peaks_apart_01..02.png`.
- both passes exit 0; only `Output written on ../outputs/lvr_peak_ml_t4_vs_finder_report.pdf (17 pages, ...)`;
  no path, script name or AI name in `pdftotext` of the PDF.
- Generated table rows are read with `\tablerows` (TeX primitive input): LaTeX's `\input` inside a `tabular` stops with
  `Misplaced \noalign`.
