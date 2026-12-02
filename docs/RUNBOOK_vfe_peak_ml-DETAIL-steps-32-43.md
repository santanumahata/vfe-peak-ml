# VFE-board QC peak finding (ML) — Runbook (detail), steps 32–43: the C+D bump (P0) study, small A1–B2 model, note and detailed report

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

All steps read the P0 windows of `src/p0_window.py`: 768 bins of 10 us, 7.0 ms before the stock A1 left
edge (`P1_start_ms` of `outputs/real/finder_all/shots.csv`, step 15) to 0.68 ms after, edge at bin 700.
All runs of 2026-11-19 were on the CPU (24 threads): the GPU had dropped off its driver after a suspend.

### 32. Background of the P0 window
**Known-good command:**
```bash
micromamba run -n $ENV python -m diagnostics.p0_background_check --out diagnostics/2026-11-19_real_p0_background.png
```
**Expect:** a few seconds. One line per voltage: 9 V all 746 `smooth`, 10–12 V all 746 `ripple`, period
p50 about 68.4 bins, ripple peak-to-peak p50 about 0.158 A, RMS of trace minus model 2.4–1.9 ms before the edge
p50 0.006 A at 9 V and about 0.022 A at 10–12 V; the PNG shows 4 shots per voltage (trace, model, residual).

### 33. Pseudo P0 windows
**Known-good command:**
```bash
micromamba run -n $ENV python -m src.p0_generator --n-train 20000 --n-val 4000 --seed 0 --out data/p0_pseudo.npz
```
**Expect:** about 15 s; `train: 20000 windows from 2180 donors of 2181`, `val: 4000 windows from 584 donors of
585`, then the label census per hump (train: resolved 21385, merged 4988, shoulder 6014, hidden 3237, absent
4376). Refuses to overwrite an existing `--out`. Writes `data/p0_pseudo.npz` + `.meta` (ranges, seed, census).

### 34. P0 finder v2 on real and pseudo windows
**Known-good command:**
```bash
micromamba run -n $ENV python -m src.p0_finder_v2 real ~/Documents/vfe_peak_ml/lvr-tester --out outputs/real/p0/v2_real.csv
micromamba run -n $ENV python -m src.p0_finder_v2 pseudo ~/Documents/vfe_peak_ml/lvr-tester --split val --out outputs/real/p0/v2_pseudo_val.csv
```
**Expect:** about 6 and 8 s; real: `{'one': 754, 'two': 2202, 'none': 5, 'two+shoulder': 22, 'one+shoulder': 1}`;
pseudo val: `{'one': 1863, 'none': 412, 'two': 1647, 'two+shoulder': 22, 'one+shoulder': 56}`. Each CSV has a
`.meta` with the settings (`PROM_MIN 0.005`, `H_MIN 0.06`, `PARTNER_FRAC 0.25`, `MAX_SEP 90`). v2 refuses every
candidate, maximum or pause, taller than `max_amplitude_fraction_of_first_peak` (0.50, read from today's
`measurement_base.yaml`) x A1's amplitude, as the stock finder does; the first version without that cap is kept
as `outputs/real/p0/v2nocap_*`.

### 35. Stock P0 on the windows: closure on real, answers on pseudo
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.p0_stock_on_windows real ~/Documents/vfe_peak_ml/lvr-tester --out outputs/real/p0/stock_real_binned.csv
micromamba run -n $ENV python -W ignore -m diagnostics.p0_stock_on_windows pseudo ~/Documents/vfe_peak_ml/lvr-tester --split val --out outputs/real/p0/stock_pseudo_val.csv
```
**Expect:** a few seconds each. Real prints the closure: `|binned - raw| p50 0.0051 ms, within 0.01 ms 0.945,
within 0.02 ms 0.997, over 0.1 ms 2; answer on one side only 0`, kinds 2901 turnover / 83 shoulder. Pseudo:
`{'shoulder': 168, 'turnover': 3750, 'none': 82}`. The stock checkout must be clean (`git status -s vendor
configuration` empty) and at 3bbad75.

### 36. Eye-pick sheets
**Known-good command:**
```bash
micromamba run -n $ENV python -m diagnostics.p0_eye_sheets --per-volt 36 --out-dir outputs/real/p0/eye
```
**Expect:** `144 shots on 12 sheets, 410 candidates`; `sheet_01.png`–`sheet_12.png` and `candidates.csv`.
The picks themselves are typed into `outputs/real/p0/eye/picks.csv` (sheet, panel, idx, vin, p01, p02, single,
state, unclear, note); candidate numbers refer to `candidates.csv`. Re-running the sheets keeps the same shots
(seed 7) and numbering as long as the window, smoothing and foot rule are unchanged.

### 37. P0 network on pseudo windows only
**Known-good command:**
```bash
nohup micromamba run -n $ENV python -W ignore -m src.train_p0 --out outputs/real/p0/net_pseudo > outputs/real/p0/net_pseudo.log 2>&1 &
```
**Expect:** about 18 min on the CPU (85 s per epoch, 12 epochs); the per-epoch check reads `nan` for the first
two epochs (no heat map above 0.5 yet) and about 0.88 from epoch 8 on; 1856738 parameters. Writes `model.pt`,
`metrics.json`, `pred_pseudo_val.npz`, `pred_real.npz`.

### 38. P0 network fine-tuned with v2 labels on real training runs
**Known-good command:**
```bash
nohup micromamba run -n $ENV python -W ignore -m src.train_p0 --out outputs/real/p0/net_ft --init outputs/real/p0/net_pseudo/model.pt --finetune --epochs 4 --lr 3e-4 > outputs/real/p0/net_ft.log 2>&1 &
```
**Expect:** about 2.7 min (165 s); `train 8575 (real 1715)`, i.e. the training-run windows where v2 found two
humps plus four times as many pseudo windows. Needs step 34's `v2_real.csv`; rerun it whenever v2 changes (the run
on the first v2 is kept as `outputs/real/p0/net_ft_v2nocap/`).

### 39. P0 scores
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.p0_scores --nets net_pseudo net_ft --out outputs/real/p0/scores.json > outputs/real/p0/scores.log 2>&1
```
**Expect:** under a minute; `scores.json` with `pseudo_val` (per method, by label state), `eye` (tune half
sheets 1–6, test half sheets 7–12, test without unclear shots, where the stock P0 lands, paired bootstrap),
`describe` (P01/P02 per voltage, stored to 4 decimals) and `stock_on_v2_humps`. Stops if an eye-picked shot sits
in a training run.

### 40. Small A1–B2 network
**Known-good command:**
```bash
nohup micromamba run -n $ENV python -W ignore -m src.train_p14 --out outputs/real/p14/u8_coarse > outputs/real/p14/u8_coarse.log 2>&1 &
```
**Expect:** about 3.5 min on the CPU; 465412 parameters; `metrics.json` with val (627 shots) and hard (34 shots)
scores, coarse and snapped; snapped val all four within 0.02 ms 0.923, A1 0.925.

### 41. Figures, numbers and the P0 study note
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m writeup.make_p0_figures
micromamba run -n $ENV python -W ignore -m writeup.make_p0_report
cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_note.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_note.tex
```
**Expect:** `make_p0_figures`: six PNGs, `numbers.tex` and `timing_table.tex` in `writeup/plots/real/p0/`;
`make_p0_report` (about 25 s): 12 PNGs, 15 table files and `numbers_report.tex` in
`writeup/plots/real/p0/report/` (both folders git-ignored). `make_p0_report` needs step 42's `v2_tuning.json`
and the `*v2nocap*` outputs of step 34/38's first version. The note reads both numbers files; the PDF
`writeup/outputs/p0_study_note.pdf`, 8 pages, no `Overfull`, `Undefined` or `!` lines in the log; every page's
footer names the unsigned algorithm steps.

### 42. v2 settings study
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.p0_v2_tuning --out outputs/real/p0/v2_tuning.json
```
**Expect:** six rows, one per setting, scored on eye sheets 1–6 (72 shots) and the first 1500 pseudo validation
windows; the kept row (`0.005, 0.06, 0.25`) reads `eye_found 0.936`, `eye_both 0.849`, `eye_extra 0.028`,
`pseudo_within_0.05ms 0.638`, `pseudo_extra 0.196`. v2's constants are put back afterwards. Run it before step
41's `make_p0_report`.

### 43. Detailed P0 report
**Known-good command:**
```bash
cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_report.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_report.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_report.tex
```
**Expect:** three passes (contents, references, the long eye-pick table); `writeup/outputs/p0_study_report.pdf`,
26 pages, no `Overfull`, `Undefined` or `!` lines in the log. Needs step 41's two scripts. The code listings read
`src/` and `diagnostics/` directly, at the line ranges `make_p0_report` wrote into `numbers_report.tex`, so rerun
step 41 after any edit to a listed function.
