# VFE-board QC peak finding (ML) — Runbook (detail), steps 68–74: Nov 23–24 EOS pull, Voltage-Aware Peak Model v2.0 (`I + Vin`) & `LVR5A-00267` fix, relative-shift plots, and 46-page deck

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-24 to 2026-11-25. Pulls all new EOS runs through `01095` (Nov 23–24), upgrades `lvr-tester-mlpm` to
voltage-aware Peak Model `v2.0` (`I + Vin`, 3-channel Card & P0 U-Nets, Ohm's-law-coupled pseudo windows, physics
absent-Tower-1 & all-absent training synthesis, and explicit `conf_min = 0.50` card absence detection fixing blind
`00876 LVR5A-00267` 20/20), trains and validates on LXPLUS Tesla T4 GPU (`LCG_110_cuda`), scores all 553 confirmed EOS
runs (`00449..01095`), generates `Vin`-independent pairwise relative-shift plots for Part 1 (Stock Finder, ML-free) and
Part 2 (ML v2.0), and compiles/verifies the updated 46-page presentation `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`.

Code changes in `/home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/` (zero edits to `vendor/lvr_scope/`):
- `lvr_tester/ml/peak_model.py`: added `card_features()` (`[I_norm, Vin/12V, clip(diff(Vin_coarse)/0.15V, -5, 5)]`),
  `p0_features()` (`[I_win, Vin/12V, clip((Vin - med_bg)/0.25V, -4, 4)]`), optional `vin=None` on `PeakModel.__call__`
  and `find_peaks_binned` (required when `format_version >= 2`, backwards-compatible with v1.x), `card_net["conf_min"] = 0.50`
  returning `None` + `<peak>_missing` in `guard_flags` (skipping P0 with `p0_rule = "no_a1"` when `A1 is None`), and
  `card_guard_flags` skipping `None`/`NaN` entries.
- `lvr_tester/ml/point_ml.py`, `lvr_tester/ml/live.py`, `lvr_tester/ui/plot_panel.py`, `scripts/ml_validate.py`: forward
  `Vin` (`C1` / `Vin__y`) into `model(...)`.
- `lvr_tester/ml/train/shots.py`: bins and stores `"V"` (`(N, 5120) float32`) alongside `"X"`.
- `lvr_tester/ml/train/pseudo.py`: synthesizes Ohm's-law-coupled `"V"` windows (`dv[460:] = donor_v - r_eff * (x_pseudo - x_donor)`,
  `r_eff ~ U[0.35, 0.55]`).
- `lvr_tester/ml/train/nets.py`: generalized `PeakUNetN(in_channels=...)` and `shift_windows` for multi-channel tensors;
  added `augment_vin` with 15% absent-Tower-1 synthesis (500 V/s `Vin` ramp, quiescent Tower-1 current `I_q1` removal,
  `+R_eff * I_q1` `Vin` lift on Tower 2; `A1/B1 = NaN`) + 4% all-absent synthesis (`A1..B2 = NaN`) + coherent `I`/`Vin`
  localized B1 & Tower-1 scaling.
- `lvr_tester/ml/train/export.py`: exports `format_version: 2`, runs 3-channel NumPy=PyTorch closure, stores `"V"` in
  `reference_shots.npz`.
- `tests/test_peak_model.py`, `tests/test_ml_retrain.py`: unit tests for v2.0 3-channel training, closure, `Vin`
  requirement, and `conf_min` absence detection (`49/49` pass).

### 68. Pull new EOS YAMLs (`00937..01095`, 2026-11-24 pull)
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
ssh -o BatchMode=yes <cern-user>@lxplus.cern.ch '
  cd <eos-results> || exit 1
  printf "run\ttest_type\tunder_test\tboard_under_test\texpected_peaks\tn_C1\tn_C4\n"
  for d in [0-9][0-9][0-9][0-9][0-9]_*; do
    n=${d%%_*}
    (( 10#$n > 936 )) || continue
    y="$d/$d.yaml"
    tt=$(sed -n "s/^  test_type: *//p" "$y" | head -1)
    ut=$(sed -n "s/^  under_test: *//p" "$y" | head -1)
    bd=$(sed -n "s/^  board_under_test: *//p" "$y" | head -1)
    ep=$(sed -n "s/^  expected_peaks: *//p" "$y" | head -1)
    c1=$(ls "$d/trc" 2>/dev/null | grep -c "^C1--")
    c4=$(ls "$d/trc" 2>/dev/null | grep -c "^C4--")
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$d" "${tt:--}" "${ut:--}" "${bd:--}" "${ep:--}" "$c1" "$c4"
  done
' | tr -d '\r' > scratch/2026-11-24_eos_new_runs.tsv

awk -F'\t' 'NR>1 && ($2=="incoming_A" || $2=="burnin_A") {print $1}' scratch/2026-11-24_eos_new_runs.tsv > scratch/2026-11-24_inc_runs.txt
awk -F'\t' 'NR>1 && $2=="bench_check" {print $1}' scratch/2026-11-24_eos_new_runs.tsv > scratch/2026-11-24_bench_runs.txt
mkdir -p data/eos_2026-11-24/archive_yaml/results data/eos_2026-11-24/bench_check_yaml/results
rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-24_inc_runs.txt \
  --exclude='trc/' --include='*/' --include='*.yaml' --exclude='*' \
  <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-24/archive_yaml/results/
rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-24_bench_runs.txt \
  --exclude='trc/' --include='*/' --include='*.yaml' --exclude='*' \
  <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-24/bench_check_yaml/results/
```
**What it does:** Lists all runs after `00936` on EOS and syncs the confirmed `incoming_A` and `bench_check` YAMLs into
the separate pull tree `data/eos_2026-11-24/` (leaving raw `.trc` waveforms on EOS for lxplus GPU training and scoring).
**Expect (observed 2026-11-24):** `155` new confirmed runs (`00937..01095`): **`153` `incoming_A`** (Nov 23–24, 0 missed
shots) + **`2` `bench_check`**, bringing total production `incoming_A` YAMLs to **`494`** across 9 test days.

### 69. Sync Peak Model v2.0 code and remote helper scripts to lxplus EOS and verify MD5
**Known-good commands:**
```bash
LOCAL=/home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm
REMOTE=/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
FILES="lvr_tester/ml/peak_model.py lvr_tester/ml/point_ml.py lvr_tester/ml/live.py lvr_tester/ml/train/shots.py lvr_tester/ml/train/pseudo.py lvr_tester/ml/train/nets.py lvr_tester/ml/train/export.py lvr_tester/ui/plot_panel.py scripts/ml_validate.py tests/test_peak_model.py tests/test_ml_retrain.py"

ssh -o BatchMode=yes <cern-user>@lxplus-gpu.cern.ch "mkdir -p $REMOTE"
rsync -a --exclude='.git' --exclude='__pycache__' --exclude='<backups-dir>' \
  -e "ssh -o BatchMode=yes" "$LOCAL/" "<cern-user>@lxplus-gpu.cern.ch:$REMOTE/"
rsync -av -e "ssh -o BatchMode=yes" \
  /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/diagnostics/{build_v20_dataset_lxplus.py,audit_v20_blind_lxplus.py,score_v20_on_eos.py} \
  "<cern-user>@lxplus-gpu.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/"
(cd "$LOCAL" && md5sum $FILES) && \
ssh -o BatchMode=yes <cern-user>@lxplus-gpu.cern.ch "cd $REMOTE && md5sum $FILES"
```
**What it does:** Copies the full v2.0 `lvr-tester-mlpm` tree to a fresh EOS checkout (`lvr-tester_20261124`), uploads
the three remote dataset/audit/scoring helper scripts, and verifies identical MD5 hashes on all 11 modified files.
**Expect:** All 11 MD5 hashes match identically; remote `pytest -q` under `LCG_110_cuda` passes `49/49`.

### 70. Build v2.0 dataset and train/export Peak Model v2.0 on idle `lxplus-gpu` (`lxplus909`, Tesla T4)
**Known-good commands (run on an idle GPU node, e.g. `<cern-user>@lxplus909.cern.ch`, with `set -eo pipefail` — never `-u` — and SSH keepalives `-o ServerAliveInterval=30 -o ServerAliveCountMax=60`):**
```bash
set -eo pipefail
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader

cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
D=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics
W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0
L=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv
mkdir -p "$W"

# 70a. Fast incremental dataset: reuse 8,684 labels from m7_v1_2/shots.npz + attach C1 Vin + run finder on 00937..01091 only
python -u "$D/build_v20_dataset_lxplus.py"

# 70b. P0 labels + 20k/4k Ohm's-law-coupled (I + Vin) pseudo windows
python -u scripts/ml_retrain.py p0-labels "$W/shots.npz" --labels "$L" --out "$W/p0_labels.npz"
python -u scripts/ml_retrain.py pseudo "$W/shots.npz" --n-train 20000 --n-val 4000 --out "$W/p0_pseudo.npz"

# 70c. 3-ch Card U-Net (with absent-T1 & all-absent synthesis), own-A1 anchor, 3-ch P0 U-Net pretrain + finetune, export + closure
python -u scripts/ml_retrain.py train-card "$W/shots.npz" --base 8 --levels 3 --down 4 --out "$W/card"
python -u scripts/ml_retrain.py anchor "$W/shots.npz" --card "$W/card" --out "$W/anchor.npz"
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --out "$W/p0_pre"
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 \
  --init "$W/p0_pre/model.pt" --finetune --p0-labels "$W/p0_labels.npz" --anchor "$W/anchor.npz" \
  --epochs 4 --lr 3e-4 --out "$W/p0"
python -u scripts/ml_retrain.py export "$W/shots.npz" --card "$W/card" --p0 "$W/p0" --anchor "$W/anchor.npz" \
  --pseudo "$W/p0_pseudo.npz" --p0-labels "$W/p0_labels.npz" --version v2.0 \
  --out "$W/peak_model_v2_0.json" --fixture "$W/reference_shots.npz"
```
**What it does:** Builds `m8_v2_0/shots.npz` across 583 runs (`00449..01091`, strictly holding out `{00876, 00882, 00905, 00920}`,
`00933..00936`, and `01092..01095`), trains both 3-channel (`I + Vin`) networks on Tesla T4 with TF32 disabled, and
exports `peak_model_v2_0.json` + `reference_shots.npz` after full NumPy=PyTorch closure on all 2,392 val shots.
**Expect (observed 2026-11-24 on `lxplus905`/`lxplus909` Tesla T4, logged in `outputs/real/m8_v2_0/pipeline.log`):**
- `dataset`: **583 runs / 11,704 shots** (`8,684` old `00449..00932` + `3,020` new across `151` runs `00937..01091`, `0` skipped,
  `0` dropped; **`9,312` train (`466` runs) / `2,392` val (`117` runs)**).
- `train-card` (`413.6 s`, 35 epochs): `val (n=2,392)` = **`100.0%` B1**, **`100.0%` A2**, **`100.0%` B2**, **`92.9%` A1**
  (`92.9%` all-four ≤0.02 ms).
- `anchor`: `offset_ms = 1.1478 ms` (`92.8%` own A1 ≤0.02 ms vs finder).
- `train-p0` (`1,514 s` pretrain + `688 s` finetune on idle `lxplus909`): `pseudo val = 64.5%` (`n=6,667`),
  **real unseen `val runs vs p0 labels = 90.0%` (`n=4,210`, up from `84.6%` in v1.2)**.
- `export`: `peak_model_v2_0.json` (**`10.5 MB`**, `82` tensors, `1,969,558` params, tensors `sha256 807c2b70d1d9fd0a..`,
  file `sha256 5a2fda272c164f14..`, `md5 31ddb6c32711ffa02ce50c2f1c928323`); closure **`pass: true` across 2,392 unseen
  val shots (`0` shots differ, `card_heatmap_max_abs = 1.65e-6`, `answers_max_bins = 6.72e-5`, `answers_max_conf = 7.13e-6`)**.

### 71. Blind validation, full EOS scoring (`553` runs), pull, ship v2.0, test, and CPU benchmark
**Known-good commands:**
```bash
# 71a. On lxplus (under LCG_110_cuda): release gates, blind short/broken audit, and full 553-run EOS scoring
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
D=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics
W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0
B=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/eos_2026-11-20/burnin
R=<eos-results>

python -u scripts/ml_validate.py "$R"/00933_* "$R"/00934_* "$R"/00935_* "$R"/00936_* \
  --model "$W/peak_model_v2_0.json" --report "$W/ml_validate_v2_0_00933-00936.json"
python -u scripts/ml_validate.py "$R"/01092_* "$R"/01093_* "$R"/01094_* "$R"/01095_* \
  --model "$W/peak_model_v2_0.json" --report "$W/ml_validate_v2_0_01092-01095.json"
python -u "$D/audit_v20_blind_lxplus.py"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -u "$D/score_v20_on_eos.py" \
    --repo /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124 \
    --model "$W/peak_model_v2_0.json" \
    --pairs "$B/pairs.csv" --shifts "$B/shifts.csv" \
    --out "$W/eval" --workers 8

# 71b. Pull to laptop, ship into lvr-tester-mlpm, run pytest, and run 1-core CPU benchmark
OUT=/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/outputs/real/m8_v2_0
mkdir -p "$OUT/eval"
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:"$W"/{peak_model_v2_0.json,reference_shots.npz,shots.npz.meta,pipeline.log,blind_short_audit.json,ml_validate_v2_0_00933-00936.json,ml_validate_v2_0_01092-01095.json} "$OUT/"
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:"$W/eval/" "$OUT/eval/"
cp -p "$OUT/peak_model_v2_0.json" /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/lvr_tester/ml/peak_model.json
cp -p "$OUT/reference_shots.npz" /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/tests/fixtures/peak_model/reference_shots.npz
micromamba run -n $ENV pytest -q \
  /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/tests/{test_peak_model,test_point_ml,test_ml_validate,test_ml_retrain}.py
```
**What it does:** Runs official release gates on both blind holdout batches (`00933..00936` and Nov 24 `01092..01095`),
audits the 4 blind short/broken burn-in runs, scores all 553 confirmed production EOS runs (`00449..01095`, 128 burn-in
+ control runs across 9–12 V plus all 552 complete 4-peak runs at 10 V + 7 showcase `(I, Vin)` waveforms), pulls all
artifacts to `outputs/real/m8_v2_0/`, ships v2.0 into `lvr-tester-mlpm`, and verifies the unit test suite.
**Expect (observed 2026-11-24/25):**
- Blind gate `00933..00936` (`80` shots): **`GATES: pass`** — P0 `97.5%` ≤0.1 ms (`91.2%` ≤0.02 ms, med `2.5 µs`), A1
  `100.0%` ≤0.1 ms (`3.3 µs`), B1/A2/B2 **`100.0%`** ≤0.02 ms (`1.4`/`3.1`/`2.0 µs`).
- Blind gate `01092..01095` (Nov 24, `80` shots): **`GATES: pass`** — P0 `93.8%` ≤0.1 ms (`3.5 µs`), A1 `100.0%` ≤0.1 ms
  (`95.0%` ≤0.02 ms, `3.3 µs`), B1/A2/B2 **`100.0%`** ≤0.02 ms (`1.2`/`3.5`/`1.8 µs`).
- Blind short/broken audit (`blind_short_audit.json`):
  - **`00876 LVR5A-00267` (missing Tower 1): `20/20` shots `A1=None, B1=None, A2=ok, B2=ok`, `flags={'A1_missing;B1_missing': 20}`**.
  - **`00882`, `00905`, `00920`: `60/60` shots all 4 card peaks + P0 recovered, `0` guard flags**.
- Full EOS scoring (`43.5 s`, 8 workers): `eval/v20_burnin_shot_peaks.csv` (`2,560` rows), `eval/v20_all_cards_10V.csv`
  (`552` complete 4-peak runs = `496` `incoming_A` + `56` `burnin_A`; `00876` is the sole incomplete run),
  `eval/v20_showcase_waveforms.npz` (`7` waveforms).
- Shipped local `pytest`: **`49 passed in 2.65s`** (`peak_model.json` MD5 `31ddb6c32711ffa02ce50c2f1c928323`,
  `reference_shots.npz` MD5 `d07f10170883f6a13950cf922de7d2aa`).
- 1-core CPU benchmark (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, pure NumPy+SciPy on 20 real
  250k-sample shots × 3 passes): load **`28.1 ms`**, **`mean = 7.93 ms/shot`** (`p95 = 8.30 ms`, `0.159 s` / 20-shot board,
  **95× faster** than 756 ms/shot stock finder).

### 72. Part 1 (Stock Finder only, 100% ML-free) updated date trend & pairwise relative-shift plots
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python diagnostics/plot_date_trend_slide.py
micromamba run -n $ENV python diagnostics/plot_finder_relative_shifts.py
```
**What it does:**
- `diagnostics/plot_date_trend_slide.py` scans all three YAML trees (`data/archive_yaml`, `data/eos_2026-11-20/archive_yaml`,
  `data/eos_2026-11-24/archive_yaml` plus `bench_check_yaml`) and updates `talk/plots/burnin_date_trend_slide.png`.
- `diagnostics/plot_finder_relative_shifts.py` computes `Vin`-free pairwise apex intervals `t_j - t_i` strictly from the
  stock finder (`n=53` 4-peak burn-in pairs, `n=8` repeat controls, and all `494` fresh `incoming_A` runs through Nov 24)
  and writes `outputs/real/eos_2026-11-20/burnin/finder_relative_shifts_10V.csv`,
  `talk/plots/burnin_finder_rel_before_after_10V.png`, `talk/plots/burnin_finder_rel_delta_10V.png`, and
  `talk/plots/burnin_finder_rel_matrix_allcards_10V.png`.
**Expect (observed 2026-11-24):**
- Date trend: `n_inc = 494`, `n_bi = 53`, `n_bench = 15`; Nov 23–24 fresh cards (`n=153`) return to `B1_onset = 13.06 ms`,
  `A1→B1 = 0.52 ms`, bracketing Nov 20 `burnin_A` (`12.48 ms`, `0.32 ms`).
- Stock-finder 10 V relative medians (`n=53` pairs, `0.0% > 3s` in all 8 repeat controls): `A1→B1 -0.295 ms` (`49.2s`),
  `A1→A2 +0.234 ms`, `A2→B2 -0.027 ms`, `B1→B2 +0.521 ms` (`16.9s`), `B1→A2 +0.541 ms`, `P0→A1 -0.021 ms` (smeared
  IQR `0.229 ms`), `P0→B1 -0.276 ms`, `P0→A2 +0.261 ms`, `P0→B2 +0.230 ms`.

### 73. Part 2 (ML v2.0 `I + Vin`) relative-shift, all-cards, multi-voltage, `LVR5A-00267`, and `Vin` feature plots
**Known-good command:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python diagnostics/plot_v20_relative_and_burnin.py
```
**What it does:** Reads `outputs/real/m8_v2_0/eval/{v20_burnin_shot_peaks.csv, v20_all_cards_10V.csv, v20_showcase_waveforms.npz}`
and writes `outputs/real/m8_v2_0/burnin/{v20_pair_shifts.csv, v20_summary.csv, v20_relative_shifts_10V.csv, v20_summary.json, multivolt_table.tex}`
plus all Part 2 figures under `talk/plots/`:
- `burnin_v20_rel_card_p01_10V.png`, `burnin_v20_rel_p02_10V.png`, `burnin_v20_rel_matrix_allcards_10V.png`,
  `burnin_v20_rel_delta_10V.png`, `burnin_v20_rel_multivolt.png`
- `burnin_v20_hist_before_after_10V.png`, `burnin_v20_hist_delta_10V.png`, `burnin_v20_multivolt.png`,
  `burnin_v20_corr_guards.png`, `burnin_10V_finder_vs_ml_phys.png`
- `wf_v20_short_and_00267.png` (4 blind short/broken runs with `I` + `Vin`), `v20_input_features_vin.png` (`00498` vs `00876`).
**Expect (observed 2026-11-24/25):**
- Across all `2,240` paired burn-in shots (9–12 V): **`46/46`** stock-finder `<4`-peak misses recovered (`15`/`15`/`11`/`5`),
  **`0`** v2.0 guard flags.
- 10 V relative shift medians (`n=56/56` pairs, `0.0% > 3s` in all 8 controls) show 3-block structure:
  - Rigid `{P01, A2, B2}`: `A2→B2 -0.026 ms`, `P01→A2 -0.069 ms`, `P01→B2 -0.094 ms`.
  - Co-moving `{P02, A1}`: `P02→A1 -0.035 ms` (invariant), `P01→P02 -0.262 ms`, `P01→A1 -0.300 ms`, `A1→A2 +0.233 ms`,
    `P02→A2 +0.213 ms`, `P02→B2 +0.195 ms`.
  - Fastest `B1`: `A1→B1 -0.294 ms` (`42.8s`), `P01→B1 -0.609 ms` (`36.7s`), `P02→B1 -0.337 ms` (`25.3s`), `B1→A2 +0.538 ms`,
    `B1→B2 +0.510 ms` (`16.8s`).

### 74. Compile, audit, and visually inspect the 46-page two-part talk (`burnin_and_ml_peak_finding_santanu.pdf`)
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/src
pdflatex -interaction=nonstopmode -halt-on-error \
  -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs \
  burnin_and_improvements_werner_onur.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs \
  burnin_and_improvements_werner_onur.tex

# Part 1 ML-free audit & Overfull hbox check
sed -n '/\\partdivider{Part 1}/,/\\partdivider{Part 2}/p' burnin_and_improvements_werner_onur.tex \
  | grep -v '\\partdivider{Part 2}' | grep -iE '\bML\b|P01|P02|v12|v1_2|v2_0|m7_v1_2|m8_v2_0|U-Net' || echo PART1_ML_FREE_OK
grep -n "Overfull \\\\hbox" ../outputs/burnin_and_ml_peak_finding_santanu.log || echo ZERO_OVERFULL_HBOX

# Render modified slides to PNG for visual inspection
mkdir -p ../../scratch/slide_preview_v2
pdftoppm -png -r 140 ../outputs/burnin_and_ml_peak_finding_santanu.pdf ../../scratch/slide_preview_v2/slide
```
**What it does:** Compiles `talk/src/burnin_and_improvements_werner_onur.tex` (with `\DeclareSymbolFont{ugreek}{OT1}{lmss}{m}{n}`
for crisp `\Delta`/`\Omega`, `\plotfit` for caption clearance, and `\resizebox{\linewidth}{!}{...}` on wide summary
tables) into `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`, verifies Part 1 is 100% ML-free and zero overfull
hboxes, and renders slide PNGs for visual inspection.
**Expect (observed 2026-11-25):** Both `pdflatex` passes exit `0`; `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`
is **46 pages** (`1/42`–`42/42`, `11.6 MB`), `PART1_ML_FREE_OK`, `ZERO_OVERFULL_HBOX`, and visually verified clean on
all 11 modified slides (`slide-{02,06,07,10,12,18,19,20,23,25,27}.png`).
