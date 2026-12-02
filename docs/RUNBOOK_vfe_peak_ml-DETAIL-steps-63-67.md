# VFE-board QC peak finding (ML) — Runbook (detail), steps 63–67: Burn-in & ML presentation figures, headless v1.2 GUI capture, CPU benchmark, and final talk PDF

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-23 to 2026-11-24. Builds the two-part talk (`Part 1` 100% ML-free burn-in study from raw waveforms and
the stock finder; `Part 2` ML peak-finding algorithm, discrepancy verification, headless v1.2 Operator GUI screenshots,
and measured CPU inference speed), plus a 99-waveform Backup discrepancy gallery.

### 63. Stock-finder-only 10 V burn-in histograms and discrete-day date trend (Part 1, ML-free)
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python diagnostics/plot_finder_histograms_10v.py
micromamba run -n $ENV python diagnostics/plot_date_trend_slide.py
```
**What it does:**
- `diagnostics/plot_finder_histograms_10v.py` reads `source == "finder"` at `10V` from
  `outputs/real/eos_2026-11-20/burnin/shifts.csv` (`56` burn-in pairs + `8` `incoming_repeat` controls) and writes
  12-panel overlaid before/after (`talk/plots/burnin_finder_hist_before_after_10V.png`) and paired-shift
  (`talk/plots/burnin_finder_hist_delta_10V.png`) histograms.
- `diagnostics/plot_date_trend_slide.py` pulls all archived `incoming_A`, `burnin_A`, and `bench_check` 10 V runs via
  `diagnostics.burnin_shift.{scan_runs, bench_check_rows}`, collapses the empty Oct 16–Nov 4 gap into a single
  reference column, and writes `talk/plots/burnin_date_trend_slide.png` with daily medians + IQR bars and a Nov 20 callout.
**Expect (observed 2026-11-23):**
- `A1_onset` `n=53` (3/56 boards dropped by `<4`-peak misses): median `-0.234 ms` (`100.0% > 3s`), `B1_onset`
  `-0.578 ms` (`100.0% > 3s`), `A1_B1` `-0.275 ms` (`94.3% > 3s`), `P0_onset` (`n=55`) `-0.293 ms`, `A2_onset`
  `-0.035 ms` (`0.0% > 3s`), `B2_onset` `-0.060 ms` (`0.0% > 3s`); `0.0% > 3s` in all `8` repeat controls.
- Date trend: `incoming_A` (`n=341`, median `B1_onset = 13.148 ms`, `A1_B1 = 0.547 ms`), `burnin_A` (`n=53`,
  `12.480 ms`, `0.317 ms`), `bench_check` (`n=13`, `12.777 ms`, `0.334 ms`).

### 64. Discrepancy waveform highlight (`conf >= 0.5`) and 99-panel Backup discrepancy gallery
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python diagnostics/burnin_v12_study.py --replot-only
micromamba run -n $ENV python diagnostics/plot_discrepancy_backup.py
```
**What it does:**
- `diagnostics/burnin_v12_study.py` filters `P01`/`P02` markers in `plot_discrepancy_waveforms()` by `conf >= 0.5`
  (removing rejected low-confidence markers such as `P02 conf = 0.355` on `00926 LVR5A-01314`) and removes the
  `Tower 1 shifts earlier` / `Tower 2 stable` boxes from `plot_mean_traces_slide()` (`talk/plots/burnin_mean_traces_slide.png`).
- `diagnostics/plot_discrepancy_backup.py` collects all `46` post-burn-in `<4`-peak stock-finder miss shots across
  9–12 V (asserting `len == 46`) plus the top `53` largest `|ML - Finder|` `P0`/`A1`/`B1` shift discrepancies across
  9–12 V (excluding Slide 9's `LVR5A-01282` and `LVR5A-01314` at 10 V) and renders 11 `3×3` grids
  (`talk/plots/burnin_discrepancy_backup_p01.png`–`p11.png`, 99 panels total, `P01`/`P02` filtered by `conf >= 0.5`).
**Expect (observed 2026-11-23):**
- `[backup-gallery] wrote 11 PNGs (99 panels: 46 <4-peak misses + 53 shift discrepancies, min |Δ|=0.139 ms, max |Δ|=0.965 ms)`.

### 65. Headless Peak Model v1.2 Operator GUI screenshot capture (run `00729`)
**Known-good command:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml
micromamba run -n $ENV python diagnostics/capture_gui_v12.py
```
**What it does:** Copies `replay/v1_live/00729_LVR5A-01051_P1_B4_20261116T123649` to
`replay/v1_2_live/00729_LVR5A-01051_P1_B4_20261116T123649`, deletes stale top-level `campaign_replay/ml_peaks.csv`,
recomputes `campaign_replay/ml/` across all 20 shots (9–12 V) with shipped v1.2 `lvr_tester/ml/peak_model.json` and
`configuration/base/measurement_base.yaml`, builds `scratch/qualification.db` from `data/archive_yaml/results` via
`lvr_tester.core.results_db.build()`, launches `MainWindow` offscreen (`QT_QPA_PLATFORM=offscreen`), and saves:
- `/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/plots/gui_main_replay_v1.png`
- `/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/plots/gui_finder_vs_ml.png`
- `/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/plots/gui_dist_p0_onset_10V.png`
**Expect (observed 2026-11-23):** `20` shots scored across `4` voltages; main window shows `P01`/`P02` triangles on
`peak model (run here)` and all-green `Passed`/`Passed` table; comparison table shows `0` differing statuses plus
explicit `P01`/`P02` rows; distributions plot shows `this board (ML)` matching `this board (finder)` at `10.24 ms`.

### 66. Head-to-head CPU inference benchmark (Stock Finder vs. Peak Model v1.2)
**Known-good commands:**
```bash
micromamba run -n $ENV python /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/scratch/bench_inference_v12.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  micromamba run -n $ENV python /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/scratch/bench_inference_v12.py
```
**What it does:** Preloads all 20 real 250,001-sample shots of run `00729` (5 shots × 4 voltages) into RAM, times
one-time `peak_model.load()`, and runs 3 passes × 20 shots (60 calls each) comparing `WaveformAnalyzer(analysis, wfs).analyze()`,
pure `model(t, y)`, and full `model(t, y)` + `measure.measure_at(...)`.
**Expect (observed 2026-11-23 on Intel Core i9-14900HX, pure NumPy + SciPy CPU):**
- One-time load: **`25.7 ms`** (1 core) / **`27.1 ms`** (default threads).
- Stock finder (`analyze`): **`756.15 ms/shot`** (1 core, `15.12 s` / 20-shot board) / **`759.38 ms/shot`** (default).
- Pure ML `model(t, y)`: **`7.18 ms/shot`** (1 core, `p95 7.42 ms`, **`0.144 s`** / 20-shot board = `0.16%` of 92 s) /
  **`17.11 ms/shot`** (default, `0.342 s` = `0.37%`) — **45–105× faster than the stock finder**.
- Full `ML + measure_at`: **`772.83 ms/shot`** (1 core, `+0.33 s` / board) / **`787.15 ms/shot`** (default, `+0.56 s` / board).

### 67. Compile and audit the two-part burn-in & ML slide deck (`burnin_and_ml_peak_finding_santanu.pdf`)
**Known-good commands:**
```bash
cd /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/talk/src
pdflatex -interaction=nonstopmode -halt-on-error \
  -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs \
  burnin_and_improvements_werner_onur.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs \
  burnin_and_improvements_werner_onur.tex
# Audits: Part 1 ML-free, zero Tower 1/2 wording, zero tool names in PDF text & metadata
sed -n '/\\partdivider{Part 1}/,/\\partdivider{Part 2}/p' burnin_and_improvements_werner_onur.tex \
  | grep -v '\\partdivider{Part 2}' | grep -iE '\bML\b|P01|P02|v12|v1_2|m7_v1_2|U-Net' || echo PART1_ML_FREE_OK
grep -in "tower" burnin_and_improvements_werner_onur.tex || echo ZERO_TOWER_REFS_OK
pdfinfo ../outputs/burnin_and_ml_peak_finding_santanu.pdf | grep -iE "Title|Author|Creator|Producer"
```
**What it does:** Compiles `talk/src/burnin_and_improvements_werner_onur.tex` into
`talk/outputs/burnin_and_ml_peak_finding_santanu.pdf` with author-only title slide (`Santanu Mahata`,
`LVR Quality Control`), ML-free Part 1 (raw waveforms, stock-finder 10 V histograms & shift summary, discrete-day caveat,
Part 1 summary), Part 2 (`bump.png` input-features/background-model opener, failure modes, discrepancy check with red
takeaway + Backup note, Finder vs. ML, ML burn-in views, Improvements 1–2 with v1.2 GUI captures & CPU benchmark, Part 2
summary), and Backup (ML parity, architecture/training/CR ripple details, `pseudo.png`, paired-shift deltas, and
11-page 99-panel discrepancy gallery).
**Expect:** Two `pdflatex` passes exit `0`; `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf` is **39 pages**
(`1/35`–`35/35`, `8.6 MB`), `PART1_ML_FREE_OK`, `ZERO_TOWER_REFS_OK`, and clean on `pdftotext` + `pdfinfo` audit.
