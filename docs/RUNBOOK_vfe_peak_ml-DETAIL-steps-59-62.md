# VFE-board QC peak finding (ML) — Runbook (detail), steps 59–62: Peak Model v1.2 (decoupled guard flags, lxplus GPU retrain, blind short-run validation, v1.2 slides)

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-22 to 2026-11-23. Inspecting `wf_v11_short.png` showed that burn-in run `00905_LVR5A-01195` (10 V,
shot #5125) actually has all four converter pulses present, with a short post-burn-in B1 (~2.45 A vs ~3.8 A on
normal cards) that caused v1.1's un-retrained Card U-Net to merge/reverse A1 and B1 and trip `card_found()`, erasing
both to `None`. To fix both the architecture and generalization:

1. Decoupled peak detection from safety-guard thresholds in `/home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/`:
   - `lvr_tester/ml/peak_model.py`: replaced peak-erasing `card_found()` with `card_guard_flags()`, always returning
     all four detected card peaks (`A1..B2`) alongside an explicit `guard_flags` list (`<pair>_reversed`,
     `<pair>_gap<0.05ms`, `p0_window_out_of_bounds`).
   - `lvr_tester/ml/point_ml.py`: passes all four detected peaks straight to `measure.measure_at(...)` and writes
     separate `ml_guard_flags` and `finder_guard_flags` (`finder_n_peaks=<k>`) columns into `ml/ml_peaks.csv`.
   - `lvr_tester/ml/live.py`: forwards `guard_flags` to the operator GUI.
   - `lvr_tester/ml/train/nets.py`: added smooth cosine-tapered localized B1 (`alpha ~ U(0.35, 1.15)`, `p = 0.5`) and
     Tower-1 (`alpha ~ U(0.60, 1.15)`, `p = 0.25`) amplitude scaling above the local valley floor inside `augment()`.
   - `lvr_tester/ml/train/export.py`: checks identical `guard_flags` during NumPy-vs-PyTorch export closure.
   - `tests/test_peak_model.py`, `tests/test_ml_retrain.py`: updated for `card_guard_flags`, non-erasing detections,
     and B1 amplitude scaling (`47/47` pass).
2. Retrained Peak Model `v1.2` on `lxplus-gpu.cern.ch` (`LCG_110_cuda`, Tesla T4) over 432 clean 4-peak EOS runs
   (`00449..00932`, strictly holding out `00876`, `00882`, `00905`, `00920`, and `00933..00936`), validated blind,
   shipped into `lvr-tester-mlpm`, and built the 30-page Metropolis deck `talk/outputs/lvr_peak_ml_v1_2_slides.pdf`.

Design: `workflow/pseudocode/2026-11-22_v12_decoupled_guards_retrain.md`.

### 59. Sync updated ML code to lxplus EOS, verify MD5, and run remote tests
**Known-good command:**
```bash
LOCAL=/home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm
REMOTE=/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261122
FILES="lvr_tester/ml/peak_model.py lvr_tester/ml/point_ml.py lvr_tester/ml/live.py lvr_tester/ml/train/nets.py lvr_tester/ml/train/export.py tests/test_peak_model.py tests/test_ml_retrain.py"

rsync -avR -e "ssh -o BatchMode=yes" \
  $LOCAL/./lvr_tester/ml/peak_model.py \
  $LOCAL/./lvr_tester/ml/point_ml.py \
  $LOCAL/./lvr_tester/ml/live.py \
  $LOCAL/./lvr_tester/ml/train/nets.py \
  $LOCAL/./lvr_tester/ml/train/export.py \
  $LOCAL/./tests/test_peak_model.py \
  $LOCAL/./tests/test_ml_retrain.py \
  <cern-user>@lxplus-gpu.cern.ch:$REMOTE/ && \
(cd $LOCAL && md5sum $FILES) && \
ssh -o BatchMode=yes <cern-user>@lxplus-gpu.cern.ch "cd $REMOTE && md5sum $FILES"
```
**What it does:** Copies the 7 modified ML/test files to the EOS checkout on lxplus and verifies local vs remote MD5
hashes before any remote training step runs (any mismatch stops the run).
**Expect:** All 7 MD5 hashes identical between laptop and EOS. On 2026-11-22, remote `pytest -q` under
`LCG_110_cuda` passed `47/47` in 24.9 s.

### 60. Retrain Peak Model v1.2 on `lxplus-gpu.cern.ch` (`scripts/ml_retrain.py`)
**Known-good commands (run on `lxplus-gpu.cern.ch` under `LCG_110_cuda`, one explicit step per command):**
```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261122
W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m7_v1_2
L=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv
mkdir -p "$W"

# 60a. Collect EOS runs 00449..00932 strictly excluding held-out short runs {00876, 00882, 00905, 00920}
RUNS=()
for d in <eos-results>/00*; do
  n=$(basename "$d" | cut -d_ -f1)
  (( 10#$n >= 449 && 10#$n <= 932 )) || continue
  case "$n" in 00876|00882|00905|00920) continue ;; esac
  RUNS+=("$d")
done
python -u scripts/ml_retrain.py dataset "${RUNS[@]}" --labels "$L" --workers 8 --out "$W/shots.npz" > "$W/01_dataset.log" 2>&1

# 60b. P0 rule labels and 20k/4k synthetic pseudo windows
python -u scripts/ml_retrain.py p0-labels "$W/shots.npz" --labels "$L" --out "$W/p0_labels.npz" > "$W/02_p0_labels.log" 2>&1
python -u scripts/ml_retrain.py pseudo "$W/shots.npz" --n-train 20000 --n-val 4000 --out "$W/p0_pseudo.npz" > "$W/03_pseudo.log" 2>&1

# 60c. Card U-Net (with localized B1/Tower-1 scaling), own-A1 anchor, P0 U-Net pre-train & fine-tune, export + closure
python -u scripts/ml_retrain.py train-card "$W/shots.npz" --base 8 --levels 3 --down 4 --out "$W/card" > "$W/04_train_card.log" 2>&1
python -u scripts/ml_retrain.py anchor "$W/shots.npz" --card "$W/card" --out "$W/anchor.npz" > "$W/05_anchor.log" 2>&1
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --out "$W/p0_pre" > "$W/06_train_p0_pre.log" 2>&1
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 \
  --init "$W/p0_pre/model.pt" --finetune --p0-labels "$W/p0_labels.npz" --anchor "$W/anchor.npz" \
  --epochs 4 --lr 3e-4 --out "$W/p0" > "$W/07_train_p0_ft.log" 2>&1
python -u scripts/ml_retrain.py export "$W/shots.npz" --card "$W/card" --p0 "$W/p0" --anchor "$W/anchor.npz" \
  --pseudo "$W/p0_pseudo.npz" --p0-labels "$W/p0_labels.npz" --version v1.2 \
  --out "$W/peak_model_v1_2.json" --fixture "$W/reference_shots.npz" > "$W/08_export.log" 2>&1
```
**What it does:** Rebuilds the entire two-stage model on the expanded archive (including 4-peak post-burn-in runs) with
localized B1/Tower-1 amplitude scaling, TF32 disabled, and exact NumPy=PyTorch export closure.
**Expect (observed 2026-11-22/23 on Tesla T4, 15,360 MiB):**
- `dataset` (~70 min on EOS I/O at ~122 shots/min with 8 workers): 436 runs selected, 4 non-4-peak runs skipped
  (`00454/00455/00459/00460`), **8,684 / 8,684 shots kept (0 dropped)** across 432 runs (`346` train = 6,912 shots,
  `86` val = 1,772 shots), 205 card corrections + 8 `card_ok_false`.
- `p0-labels` (~1 min): 8,684 windows (`6,565` two, `1,993` one, `104` two+shoulder, `7` one+shoulder, `15` none).
- `pseudo`: 20,000 train / 4,000 val windows (`6,473` train / `1,603` val donors).
- `train-card` (187 s): `val (n=1,772)` = **100.0% B1**, **100.0% A2**, **100.0% B2**, **93.0% A1** (93.0% all-four ≤0.02 ms).
- `anchor`: `offset_ms = 1.1460 ms` (`92.7%` own A1 ≤0.02 ms vs finder).
- `train-p0` (291 s pretrain + 123 s finetune): `pseudo val = 67.6%`, `val runs vs p0 labels = 84.6%` (`n=2,962`).
- `export`: `peak_model_v1_2.json` (**10.5 MB**, `1,969,126` stored params, `sha256 83ee8b2c3b722e59...`), closure
  **`pass: true` across 1,772 val shots (`0` shots differ, `card_heatmap_max_abs = 3.01e-6`, `answers_max_bins = 6.54e-5`,
  identical `guard_flags`)**.

### 61. Blind validation (`00933..00936` + held-out short runs), pull, and ship v1.2
**Known-good commands:**
```bash
# 61a. On lxplus-gpu.cern.ch (under LCG_110_cuda): official release gates on held-out 00933..00936
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261122
W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m7_v1_2
R=<eos-results>
python -u scripts/ml_validate.py "$R"/00933_* "$R"/00934_* "$R"/00935_* "$R"/00936_* \
  --model "$W/peak_model_v1_2.json" --report "$W/ml_validate_v1_2_00933-00936.json"

# 61b. Pull to laptop, verify MD5, ship into lvr-tester-mlpm, and verify tests
OUT=/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/outputs/real/m7_v1_2
mkdir -p "$OUT"
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus-gpu.cern.ch:"$W"/{peak_model_v1_2.json,reference_shots.npz,ml_validate_v1_2_00933-00936.json} "$OUT/"
md5sum "$OUT/peak_model_v1_2.json" "$OUT/reference_shots.npz"
cp -p "$OUT/peak_model_v1_2.json" /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/lvr_tester/ml/peak_model.json
cp -p "$OUT/reference_shots.npz" /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/tests/fixtures/peak_model/reference_shots.npz
micromamba run -n $ENV pytest -q \
  /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/tests/{test_peak_model,test_point_ml,test_ml_validate,test_ml_retrain}.py
```
**What it does:** Verifies release gates on held-out `00933..00936`, evaluates blind recovery on strictly held-out short
burn-in runs (`00905`, `00882`, `00920`, `00876`; full log saved to `scratch/v1_2_blind_val.log`), copies exported weights
to the laptop with MD5 verification, checks non-unclear manual eye picks, ships into `lvr-tester-mlpm`, and runs the
ML test suite.
**Expect (observed 2026-11-23):**
- Release gates (`00933..00936`, 80 shots): **`GATES: pass`** — B1 `100.0%` (med `1.4 µs`), A2 `100.0%` (`3.1 µs`),
  B2 `100.0%` (`2.0 µs`), A1 `100.0%` ≤0.1 ms (`3.5 µs`), P0 `96.3%` ≤0.1 ms / `90.0%` ≤0.02 ms (`3.5 µs`).
- Blind held-out short burn-in runs (20 shots each): **`00905 LVR5A-01195` = `20/20` clean (`flags=[]`, up from `7/20`
  in v1.1)**, **`00882` = `20/20` clean (up from `18/20`)**, **`00920` = `20/20` clean**, **`00876` (Tower 1 absent) =
  `0/20` unflagged / `20/20` flagged `A1_B1_reversed` while preserving raw peaks**.
- Manual eye picks (229 non-unclear humps, noting ~80% of pre-00629 runs entered v1.2's random train split under rule
  labels): v1.2 `97.4%` (`223/229`), `96.0%` (`97/101`) 2-hump both, vs v1.1 `95.6%` (`219/229`), `92.1%` (`93/101`).
- Shipped local `pytest`: **`47 passed in 4.66s`** (`peak_model.json` MD5 `d00acdb7ddbe3622bcaf0cdc19ac1fac`).

### 62. Build `wf_v12_short.png` and compile the standalone v1.2 slide deck
**Known-good command:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/src && \
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v1_2_slides.tex && \
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v1_2_slides.tex
```
**What it does:** Compiles the standalone Metropolis Beamer deck `talk/src/lvr_peak_ml_v1_2_slides.tex` (with restored
Metropolis footline + fraction slide numbers in `talk/src/preamble.tex`, real `lvr-tester` API/runner/GUI code
snippets, ML training strategy, CR-vs-VR background subtraction + visual plots `ac_hist.png`, `templates.png`,
`bump.png`, `dips.png`, `pseudo.png`, blind v1.2 short-run gallery `writeup/plots/real/peak_model/wf_v12_short.png`, and
burn-in observability).
**Expect:** Two `pdflatex` passes exit `0`; `talk/outputs/lvr_peak_ml_v1_2_slides.pdf` is **30 pages** (`1/29`–`29/29`),
clean on tool-name grep across `.tex`, `pdftotext`, and `pdfinfo` metadata, and visually inspected via `pdftoppm`.
