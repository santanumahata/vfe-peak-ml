# VFE-board QC peak finding (ML) — Runbook (detail), steps 75–78: RL-Coupled Peak Model v2.1 (4-ch P0 `I + Vin`), 553-run EOS re-scoring, 47-page deck, and standalone v2.1 report

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-25. Diagnoses why `v2.0`'s P0 voltage channel (`ch2 = clip((Vin - med_CR)/0.25, -4, 4)`) clipped flat at
`+4.0` on **100%** of 11–12 V shots (66–69% at 10 V) due to the $+0.51\,\text{V/ms}$ supply ramp; measures the exact
resistive-inductive bench supply transfer function ($R_{\mathrm{eff}} = 0.433\,\Omega$, $L_{\mathrm{eff}} = 27.4\,\mu\text{H}$,
$\tau = 63.3\,\mu\text{s}$, $R^2 = 0.993$) and quadrature 1.46 kHz ripple suppression (2–4× higher hump/ripple SNR in `Vin`
than `I`); upgrades Stage-2 P0 U-Net to **Peak Model `v2.1`** (4-channel RL-coupled `I + Vin` + R+L pseudo-window physics);
retrains locally on RTX 4070 GPU; verifies exact NumPy=PyTorch closure and blind EOS gates; re-scores all 553 confirmed EOS
runs; updates the Beamer presentation (`talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`, 47 pages); and builds the
standalone technical report (`writeup/outputs/lvr_peak_ml_v2_1_report.pdf`, alongside `lvr_peak_ml_v1_1_report.pdf`).

Code changes in `/home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm/` (zero edits to `vendor/lvr_scope/`):
- `lvr_tester/ml/peak_model.py`: extended `p0_features()` to support `in_channels in (1, 3, 4)` (backwards-compatible with
  `v1.x` and `v2.0`). For `in_channels == 4`:
  - `ch0 = clip((I - med_CR(I)) / 0.5 A, -1, 4)`
  - `ch1 = clip(Vin / 12.0 V, -0.2, 1.5)`
  - `ch2 = clip(LPF_{tau=6.5 bins}(-(Vin - uniform_filter1d(Vin, 81, mode="nearest"))) / 0.15 V, -4, 4)` (causal 1st-order
    RL inversion via `scipy.signal.lfilter`, steady-state initialized at `v_hp[:, :1]`)
  - `ch3 = clip((-diff2(uniform_filter1d(Vin, 5)) - med_CR) / 0.05 V, -4, 4)` (local negative voltage slope)
- `lvr_tester/ml/train/pseudo.py`: added inductive term `-l_eff * np.gradient(uniform_filter1d(di, 5), DT_MS * 1e-3)` with
  `l_eff ~ U[18e-6, 32e-6] H` alongside `-r_eff * di` (`r_eff ~ U[0.35, 0.55] Ohm`).
- `lvr_tester/ml/train/nets.py` & `export.py`: set `in_ch = 4` for `train_p0` when `V` is present, added `±15%` box-impedance
  gain jitter on `ch2:4` during training augmentation, and exported `v2.1` metadata keys (`v_hp_bins`, `v_rl_tau_bins`,
  `v_hp_scale`, `v_hp_clip`, `v_dv_smooth`, `v_dv_step`, `v_dv_scale`, `v_dv_clip`).
- `tests/test_peak_model.py` & `tests/test_ml_retrain.py`: added 4-channel non-saturation, batch-vs-single, and end-to-end
  4-channel retrain tests (`50/50` passing in `2.53 s`).

### 75. Pull `m8_v2_0` training inputs and train/export 4-channel RL Peak Model `v2.1` locally (RTX 4070)
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
W8=outputs/real/m8_v2_0; W9=outputs/real/m9_v2_1; mkdir -p "$W8/card" "$W9"
REMOTE_W8=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:"$REMOTE_W8"/{shots.npz,p0_labels.npz,anchor.npz} "$W8/"
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:"$REMOTE_W8/card/" "$W8/card/"

# Generate 20k/4k R+L-coupled pseudo P0 windows, pre-train 16 epochs (seed=1), fine-tune 6 epochs, export + closure
cd /home/santanu/Documents/vfe_peak_ml/lvr-tester-mlpm
micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo "../vfe-peak-ml/$W8/shots.npz" \
  --n-train 20000 --n-val 4000 --out "../vfe-peak-ml/$W9/p0_pseudo.npz"
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "../vfe-peak-ml/$W8/shots.npz" \
  --pseudo "../vfe-peak-ml/$W9/p0_pseudo.npz" --jitter 25 --seed 1 --epochs 16 \
  --out "../vfe-peak-ml/$W9/p0_pre_s1_e16"
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "../vfe-peak-ml/$W8/shots.npz" \
  --pseudo "../vfe-peak-ml/$W9/p0_pseudo.npz" --jitter 25 --seed 1 --epochs 6 --lr 3e-4 \
  --init "../vfe-peak-ml/$W9/p0_pre_s1_e16/model.pt" --finetune \
  --p0-labels "../vfe-peak-ml/$W8/p0_labels.npz" --anchor "../vfe-peak-ml/$W8/anchor.npz" \
  --out "../vfe-peak-ml/$W9/p0_s1_e16"
micromamba run -n $ENV python -u scripts/ml_retrain.py export "../vfe-peak-ml/$W8/shots.npz" \
  --card "../vfe-peak-ml/$W8/card" --p0 "../vfe-peak-ml/$W9/p0_s1_e16" \
  --anchor "../vfe-peak-ml/$W8/anchor.npz" --pseudo "../vfe-peak-ml/$W9/p0_pseudo.npz" \
  --p0-labels "../vfe-peak-ml/$W8/p0_labels.npz" --version v2.1 \
  --out "../vfe-peak-ml/$W9/peak_model_v2_1_s1e16.json" \
  --fixture "../vfe-peak-ml/$W9/reference_shots_s1e16.npz"
```
**What it does:** Reuses the exact `m8_v2_0` 583-run (`11,704`-shot) dataset and 3-channel Stage-1 Card U-Net, builds
R+L-coupled pseudo P0 windows, trains the 4-channel Stage-2 P0 U-Net (`seed=1`, `16+6` epochs) on the local RTX 4070 Laptop
GPU, and exports `peak_model_v2_1_s1e16.json` + `reference_shots_s1e16.npz` after verifying NumPy=PyTorch closure on all
`2,392` unseen validation shots.
**Expect (observed 2026-11-25):**
- Pretrain (`77.9 s`, 16 epochs, `seed=1`): R+L pseudo val `64.94%` (`n=6,603`); both `P01` and `P02` converge cleanly
  (note: `seed=0, 12 epochs` stalled in `P02` during pretraining until fine-tuning; `seed=1` was chosen purely on validation).
- Finetune (`38.0 s`, 6 epochs): R+L pseudo val **`66.12%`** (`P01 68.02%`, **`P02 64.22%`**, `+4.55 pp` vs `v2.0`'s `59.67%`);
  real unseen val (`n=4,210` labels across `2,392` unseen shots): **`91.24%`** ≤ 0.02 ms (**`92.35%`** ≤ 0.05 ms; vs `v2.0`
  `90.05%` / `91.09%`), with **10 V jumping `+5.45 pp`** (`78.17% → 83.62%`, `P01 68.75% → 76.52%`) and 12 V rising to `94.75%`.
- `enc0.c1.w` L2 channel norms `[8.46, 6.01, 6.76, 6.65]`; zeroing `ch2+ch3` drops real unseen val `91.24% → 90.31%`.
- Export: `peak_model_v2_1_s1e16.json` (**`10.5 MB`**, `82` tensors, `1,969,702` folded JSON params, tensors sha256
  `d3a1e39bafe4232c..`, file MD5 `1ec7424856c72cff2be8eadcef11d54c`; fixture MD5 `bc2c8d4c9d98ebaccce42ff5c4139c50`).
- Exact NumPy=PyTorch closure on all `2,392` unseen val shots: **`pass: true`**, `0` differ (`card_heatmap_max_abs = 1.61e-6`,
  `answers_max_bins = 9.53e-5`, `answers_max_conf = 3.53e-6`).

### 76. Ship `v2.1`, run tests & CPU benchmark, sync to lxplus, and run blind gates + 553-run EOS scoring
**Known-good commands:**
```bash
# 76a. Ship locally, test (50/50), and run 1-core CPU benchmark
cp -p outputs/real/m9_v2_1/peak_model_v2_1_s1e16.json ../lvr-tester-mlpm/lvr_tester/ml/peak_model.json
cp -p outputs/real/m9_v2_1/reference_shots_s1e16.npz ../lvr-tester-mlpm/tests/fixtures/peak_model/reference_shots.npz
micromamba run -n $ENV pytest -q ../lvr-tester-mlpm/tests/{test_peak_model,test_point_ml,test_ml_validate,test_ml_retrain}.py

# 76b. Sync v2.1 code, model, fixtures, and remote diagnostic scripts to lxplus909
REMOTE=/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
REMOTE_DIAG=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics
REMOTE_W9=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_1
rsync -a --exclude='.git' --exclude='__pycache__' --exclude='<backups-dir>' \
  -e "ssh -o BatchMode=yes" ../lvr-tester-mlpm/ "<cern-user>@lxplus909.cern.ch:$REMOTE/"
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch "mkdir -p $REMOTE_DIAG $REMOTE_W9/eval"
rsync -av -e "ssh -o BatchMode=yes" diagnostics/{score_v20_on_eos.py,audit_v20_blind_lxplus.py} \
  "<cern-user>@lxplus909.cern.ch:$REMOTE_DIAG/"
rsync -av -e "ssh -o BatchMode=yes" outputs/real/m9_v2_1/peak_model_v2_1_s1e16.json \
  "<cern-user>@lxplus909.cern.ch:$REMOTE_W9/peak_model_v2_1.json"

# On lxplus909 (under LCG_110_cuda, set -eo pipefail):
python -u scripts/ml_validate.py <eos-results>/00933_* <eos-results>/00934_* <eos-results>/00935_* <eos-results>/00936_* \
  --model "$REMOTE_W9/peak_model_v2_1.json" --report "$REMOTE_W9/ml_validate_v2_1_00933-00936.json"
python -u scripts/ml_validate.py <eos-results>/01092_* <eos-results>/01093_* <eos-results>/01094_* <eos-results>/01095_* \
  --model "$REMOTE_W9/peak_model_v2_1.json" --report "$REMOTE_W9/ml_validate_v2_1_01092-01095.json"
# Blind audit on 00876, 00882, 00905, 00920 -> $REMOTE_W9/blind_short_audit.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -u "$REMOTE_DIAG/score_v20_on_eos.py" \
    --repo "$REMOTE" --model "$REMOTE_W9/peak_model_v2_1.json" \
    --pairs /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/eos_2026-11-20/burnin/pairs.csv \
    --shifts /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/eos_2026-11-20/burnin/shifts.csv \
    --out "$REMOTE_W9/eval" --workers 8

# 76c. Pull blind reports & full EOS evaluation CSVs locally
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:"$REMOTE_W9"/{ml_validate_v2_1_00933-00936.json,ml_validate_v2_1_01092-01095.json,blind_short_audit.json} \
  outputs/real/m9_v2_1/
rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:"$REMOTE_W9/eval/" outputs/real/m9_v2_1/eval/
```
**Expect (observed 2026-11-25):**
- Local `pytest`: **`50 passed in 2.53s`**.
- 1-core CPU speed (`OMP/OPENBLAS/MKL_NUM_THREADS=1`, 20 real 250k-sample shots × 3 passes): load `22.9 ms`, **mean `7.04 ms/shot`**,
  `p95 = 7.16 ms/shot` (`0.141 s`/board, **107× faster** than 756 ms/shot stock finder).
- Blind gate `00933..00936` (`80` shots): **`GATES: pass`** — P0 `93.8%` ≤ 0.02 ms / `96.3%` ≤ 0.05 ms / **`100.0%` ≤ 0.1 ms**
  (`med = 2.6 µs`, **`p99 = 0.0624 ms`** vs `v2.0`'s `0.2370 ms`, 3.8× tighter), A1 `100.0%` ≤ 0.1 ms, B1/A2/B2 `100.0%` ≤ 0.02 ms.
- Blind gate `01092..01095` (Nov 24 `P1_B9`, `80` shots): **`GATES: pass`** — P0 `81.2%` / `82.5%` / `93.8%` (`med = 3.2 µs` vs
  `v2.0` `3.5 µs`), A1 `95.0%` ≤ 0.02 ms (`100.0%` ≤ 0.1 ms), B1/A2/B2 `100.0%` ≤ 0.02 ms.
- Blind short/broken audit (`blind_short_audit.json`): `00876 LVR5A-00267` = **`20/20` `A1=None, B1=None, A2=ok, B2=ok`
  (`A1_missing;B1_missing`)**; `00882/00905/00920` = **`60/60`** all 4 + P0 recovered, **`0`** guard flags.
- Full 553-run EOS scoring (`95.2 s`, 8 workers): `eval/v20_burnin_shot_peaks.csv` (`2,560` rows), `eval/v20_all_cards_10V.csv`
  (`552` complete runs = `496` fresh + `56` burn-in), `eval/v20_showcase_waveforms.npz` (`7` waveforms).

### 77. Generate all `v2.1` Part 2 burn-in, relative-shift, and RL-`Vin` physics figures
**Known-good command:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python diagnostics/plot_v21_relative_and_burnin.py
```
**What it does:** Generates `outputs/real/m9_v2_1/burnin/{v21_pair_shifts.csv, v21_summary.csv, v21_relative_shifts_10V.csv, v21_summary.json, multivolt_table.tex}`
and all `v2.1` plots under `talk/plots/`: `burnin_v21_rel_card_p01_10V.png`, `burnin_v21_rel_p02_10V.png`,
`burnin_v21_rel_matrix_allcards_10V.png`, `burnin_v21_rel_delta_10V.png`, `burnin_v21_hist_before_after_10V.png`,
`burnin_v21_hist_delta_{9V,10V,12V}.png`, `burnin_v21_multivolt.png`, `burnin_v21_corr_guards.png`,
`burnin_10V_finder_vs_ml_v21_phys.png`, `wf_v21_short_and_00267.png`, and `v21_p0_vin_rl_features.png`.
**Expect (observed 2026-11-25):** `46/46` post-burn-in stock-finder `<4`-peak misses recovered with `0` guard flags across
2,240 paired shots; 10 V medians (`n=56` pairs, `0.0% > 3s` in 8 controls): `P01_t +0.021 ms`, `P01_amp +0.078 A`,
`P02_t -0.247 ms`, `A1_t -0.271 ms`, `B1_t -0.577 ms`, `A1→B1 -0.294 ms` (`42.8s`), `P01→P02 -0.261 ms`, `P02→A1 -0.049 ms`,
`A2→B2 -0.026 ms` (`1.8% > 3s`).

### 78. Compile, audit, and visually verify both `v2.1` decks (47p two-part + 37p standalone ML) and standalone `v2.1` report
**Known-good commands:**
```bash
# 78a. 47-page two-part Beamer presentation (Part 1 100% ML-free, Part 2 + Backup on v2.1)
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/src
pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex
sed -n '/\\partdivider{Part 1}/,/\\partdivider{Part 2}/p' burnin_and_improvements_werner_onur.tex \
  | grep -v '\\partdivider{Part 2}' | grep -iE '\bML\b|P01|P02|v1\.|v2\.|v12|v20|v21|m7_|m8_|m9_|U-Net' || echo PART1_ML_FREE_OK

# 78b. 37-page standalone technical ML slide deck (companion to lvr_peak_ml_v2_1_report.pdf)
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_slides.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_slides.tex

# 78c. Standalone v2.1 technical report (alongside preserved v1.1 report)
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/writeup/src
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_report.tex
```
**Expect (observed 2026-11-25):**
- `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`: **47 pages** (`1/43`–`43/43`, `12.0 MB`), `PART1_ML_FREE_OK`,
  Part 2 titled `A new ML-based Peak-Finding Algorithm`, zero `Overfull \hbox`, visually verified on all modified slides.
- `talk/outputs/lvr_peak_ml_v2_1_slides.pdf`: **37 pages** (`1/36`–`36/36`, `5.2 MB`), zero `Overfull \hbox`,
  clean tool/assistant metadata audit (`TEX_CLEAN`/`PDF_TEXT_CLEAN`/`PDF_META_CLEAN`), visually verified; preserves
  `lvr_peak_ml_v1_1_slides.pdf` and `lvr_peak_ml_v1_2_slides.pdf` untouched.
- `writeup/outputs/lvr_peak_ml_v2_1_report.pdf`: **17 pages** (`4.6 MB`), visually verified across title, physics,
  pipeline, validation, burn-in tables/plots, GUI, and appendix pages; `writeup/outputs/lvr_peak_ml_v1_1_report.pdf`
  preserved untouched.
