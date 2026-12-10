# VFE-board QC peak finding (ML) — Quick Reference

**Read order:** `map/index.md` → this card → one section of the detail file a step names, only if still needed.
**Detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, changelog and the file of every step; conventions in `RUNBOOK_vfe_peak_ml-DETAIL-conventions.md`, gotchas in `RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md` (m18 spice8: `RUNBOOK_vfe_peak_ml-DETAIL-gotchas-m18.md`; tester and merge requests: `RUNBOOK_vfe_peak_ml-DETAIL-gotchas-tester.md`).
**This card:** the chain that rebuilds and checks `v2.4-merged` (steps 1, 70, 86, 87, 95, 96), and the checks of today's tester candidate, the pair `cr_median_s1` + `all_runs_s1`, and its merge request (steps 153, 160, 161). Every other step keeps its command in its stage file.
**Expected output per step:** step 1 `RUNBOOK_vfe_peak_ml-DETAIL-steps-01-09.md`, step 70 `RUNBOOK_vfe_peak_ml-DETAIL-steps-68-74.md`, steps 86–87 `RUNBOOK_vfe_peak_ml-DETAIL-steps-86-93.md`, steps 95–96 `RUNBOOK_vfe_peak_ml-DETAIL-steps-94-98.md`.
**Where it runs:** this machine, `$ENV` micromamba env, RTX 4070 GPU; every command from the repo root unless its block's first comment says otherwise.
**Working copy:** `~/Documents/vfe_peak_ml/vfe-peak-ml` (clone + local data and outputs).

### 1. Environment
```bash
micromamba run -n $ENV pip install --force-reinstall --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
micromamba install -n $ENV -c conda-forge pyyaml -y
```

### 70. Build v2.0 dataset and train/export Peak Model v2.0 on idle `lxplus-gpu` (`lxplus909`, Tesla T4)
```bash
# On an idle GPU node (<cern-user>@lxplus909.cern.ch; set -eo pipefail, never -u; holds out 00876, 00882, 00905, 00920, 00933..00936, 01092..01095):
set -eo pipefail; source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
D=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics; W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0; L=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv; mkdir -p "$W"
python -u "$D/build_v20_dataset_lxplus.py"
python -u scripts/ml_retrain.py p0-labels "$W/shots.npz" --labels "$L" --out "$W/p0_labels.npz"
python -u scripts/ml_retrain.py pseudo "$W/shots.npz" --n-train 20000 --n-val 4000 --out "$W/p0_pseudo.npz"
python -u scripts/ml_retrain.py train-card "$W/shots.npz" --base 8 --levels 3 --down 4 --out "$W/card"
python -u scripts/ml_retrain.py anchor "$W/shots.npz" --card "$W/card" --out "$W/anchor.npz"
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --out "$W/p0_pre"
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --init "$W/p0_pre/model.pt" --finetune --p0-labels "$W/p0_labels.npz" --anchor "$W/anchor.npz" --epochs 4 --lr 3e-4 --out "$W/p0"
python -u scripts/ml_retrain.py export "$W/shots.npz" --card "$W/card" --p0 "$W/p0" --anchor "$W/anchor.npz" --pseudo "$W/p0_pseudo.npz" --p0-labels "$W/p0_labels.npz" --version v2.0 --out "$W/peak_model_v2_0.json" --fixture "$W/reference_shots.npz"
```

### 86. Lone pseudo label to P01 (`lvr_tester/ml/train/pseudo.py`), tests, rebuild the pseudo P0 windows (`m10_v2_3`)
```bash
# in ../lvr-tester-mlpm, before and after the edit:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ml_retrain.py
micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo ../vfe-peak-ml/outputs/real/m8_v2_0/shots.npz --n-train 20000 --n-val 4000 --seed 0 --out ../vfe-peak-ml/outputs/real/m10_v2_3/p0_pseudo.npz > ../vfe-peak-ml/outputs/real/m10_v2_3/logs/pseudo.log 2>&1
```

### 87. Train and export `v2.3-lonehump` (seed 1) and the control on the old windows
```bash
# in ../lvr-tester-mlpm; m8=../vfe-peak-ml/outputs/real/m8_v2_0 m10=../vfe-peak-ml/outputs/real/m10_v2_3
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed 1 --epochs 16 --out $m10/p0_pre_s1_e16 > $m10/logs/b1_train_p0_pre.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed 1 --epochs 6 --lr 3e-4 --init $m10/p0_pre_s1_e16/model.pt --finetune --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz --out $m10/p0_s1_e16 > $m10/logs/b2_train_p0_finetune.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $m10/p0_s1_e16 --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz --version v2.3-lonehump --out $m10/peak_model_v2_3_lonehump.json --fixture $m10/reference_shots_v2_3_lonehump.npz > $m10/logs/b3_export.log 2>&1
# control: the same three with --pseudo ../vfe-peak-ml/outputs/real/m9_v2_1/p0_pseudo.npz, out $m10/control_oldpseudo/, --version v2.3-control-oldpseudo (logs b4-b6)
```

### 95. Export `v2.4-merged` (v2.3's networks plus the `hump_state` block)
```bash
# in ../lvr-tester-mlpm; m8, m10 as step 87; m11=../vfe-peak-ml/outputs/real/m11_v2_4
mkdir -p $m11/logs
micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $m10/p0_s1_e16 --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz --version v2.4-merged --hump-state --out $m11/peak_model_v2_4_merged.json > $m11/logs/a1_export_v24.log 2>&1
```

### 96. Evaluation of v2.4 against v2.3: T1, the 144 eye picks of the P0 study, the 60 T4 eye-check picks
```bash
micromamba run -n $ENV python -u diagnostics/validate_v24_hump_state.py > outputs/real/m11_v2_4/logs/a2_validate_v24.log 2>&1
```


### 153. Test and score the tester pair on the 2,562-shot benchmark
```bash
# in ../lvr-tester-mlpm (branch ml-peak-ensemble), then from the repo root:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ensemble.py tests/test_plot_panel.py tests/test_gui_ml_views.py tests/test_live.py tests/test_point_ml.py tests/test_peak_model.py > ../vfe-peak-ml/scratch/2026-12-08_tester_ensemble_r3/pytest_surer.log 2>&1
micromamba run -n $ENV python scratch/2026-12-08_tester_ensemble_r3/score_tester_pair_on_benchmark.py ../lvr-tester-mlpm > scratch/2026-12-08_tester_ensemble_r3/score_tester_pair_surer.log 2>&1
```
Detail: `RUNBOOK_vfe_peak_ml-DETAIL-steps-151-155.md`, "### 153." — find it with grep -n, read that range only.

### 160. Merge request !1: full suite against main's failures, then push through lxplus to my fork
```bash
# in ../lvr-tester-mr1-dev:
QT_QPA_PLATFORM=offscreen micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests > ../vfe-peak-ml/scratch/2026-12-09_mr_slides/mr1_redesign_full_suite_final.log 2>&1
grep -E "^(SUB)?FAILED" ../vfe-peak-ml/scratch/2026-12-09_mr_slides/mr1_redesign_full_suite_final.log | sed 's/ - .*//' | sort | diff ../vfe-peak-ml/scratch/2026-12-09_burnin_limits/mr_baseline_all_failed.txt - && echo "same failures as main"
# push route (step 157): bundle origin/main..mr1-ml-review-off, md5 on both sides, then on lxplus:
# git fetch -f ~/<bundle> mr1-ml-review-off:mr1-ml-review-off && git push --force-with-lease=mr1-ml-review-off:<old sha> fork mr1-ml-review-off
```
Detail: `RUNBOOK_vfe_peak_ml-DETAIL-steps-156-160.md`, "### 160." and "### 157." — find them with grep -n, read those ranges only.

### 161. Two-MR deck: the 20 new burn-in windows as histograms (stops unless they equal !2's yaml), then the build
```bash
micromamba run -n $ENV python scratch/2026-12-10_mr_deck/burnin_limit_histograms_for_deck.py > scratch/2026-12-10_mr_deck/burnin_limit_histograms.log 2>&1
cd talk/src && for pass in 1 2; do pdflatex -interaction=nonstopmode -output-directory=../outputs two_merge_requests_lvr_tester.tex > ../outputs/two_merge_requests_lvr_tester_pass$pass.log 2>&1; done
```
Detail: `RUNBOOK_vfe_peak_ml-DETAIL-steps-161.md`, "### 161." — find it with grep -n, read that range only.
