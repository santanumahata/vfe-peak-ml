# VFE-board QC peak finding (ML) — Runbook (detail), steps 56–58: model b inside the tester GUI, its check, one report with everything

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-21. The tester GUI (branch `ml-peak-review` of `~/Documents/vfe_peak_ml/lvr-tester`) runs model b
itself through `lvr_tester/ml/model_b.py`, which imports this project's `src/` and reads the two model folders
(`outputs/real/p14/u8_coarse`, `outputs/real/p0/net_ft`) from the checkout named by `$VFE_PEAK_ML_DIR`, default
`~/Documents/vfe_peak_ml/vfe-peak-ml`. Nothing is copied into the tester, so a retrained model b needs no tester
change, but step 57 must be rerun. Design: `workflow/pseudocode/2026-11-21_tester_model_b.md`.

### 56. Model b inside the tester GUI, on a replay folder without stored answers
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run data/eos_2026-11-20/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --run <run> --table outputs/real/eos_2026-11-20/b_vs_finder/shots.csv --data data/eos_2026-11-20/real_shots_p0finder.npz --out ~/Documents/vfe_peak_ml/replay/model_b_live/<run> --no-ml
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest --replay ~/Documents/vfe_peak_ml/replay/model_b_live/<run>; tail -2 ~/Documents/vfe_peak_ml/lvr_tester_gui.log; ~/Documents/vfe_peak_ml/run_lvr_tester.sh --replay ~/Documents/vfe_peak_ml/replay/model_b_live/<run>
```
**What it does:** `--no-ml` builds the folder as step 13 does (traces, the finder run live with today's settings,
`replay.yaml`) but stores no network answers: no `ml_peaks.csv`, no `ml/`; the table only picks the shots. The GUI
then runs model b on every shot itself: the current trace into 10 µs bins, both networks with the read-out of
`src/predict_runs.py`, the P0 window cut at the A1 pulse start of the folder's `campaign_peaks.csv`. The trace view
shows finder | "model b (run here)" side by side, P01 and P02 as two triangles, and the hint names both humps. A
replay folder without stored answers is reviewed against model b (its `review.csv` records model b's times as
`ml`). Folders with `ml_peaks.csv` show their stored answers and keep their review records, as before. A live run
(no `replay.yaml`) shows model b on the newest shot of each voltage, without review mode.
**Expect:** the build prints one line per shot and the folder path. The self-test prints `replay OK — 4 traces,
hint: ... · humps P01 <t>, P02 <t> ms`. On 2026-11-21, run `00876_LVR5A-00267_P1_B1_20261120T101453` (a burn-in run
with short shots): shot 16 at 12 V, `2 peaks marked · ML differs: P0 -2.760 ms, P1 -23.293 ms, P2 -26.138 ms ·
humps P01 15.088, P02 15.686 ms`; the stored-answers folder of the same run (step 52) gives the same differences
without the humps. Loading model b takes about 1 s, one shot about 0.05 s; a folder is reviewed only after model b
has answered every shot in it.
**If model b cannot run** (no checkout, no torch, a missing model file): the log holds one line `model b
unavailable: <reason>` and every view is as before.

### 57. Check the tester's model b against src/predict_runs.py
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.tester_model_b_check ~/Documents/vfe_peak_ml/lvr-tester > outputs/real/eos_2026-11-20/tester_model_b_check.log 2>&1
```
**What it does:** part 1, every shot of the new runs: the C4 trace read with the tester's own reader (as
`make_replay_run.py` writes the GUI's shot files), the finder's A1 pulse start from `finder_all/shots.csv`, through
`ModelB.answers`, against `pred_b.npz` (bins to ms as `crossfit_vs_finder.py` converts them). Part 2, the GUI's own
inputs: every shot of the 128 model-b folders of step 52 (shot file and `campaign_peaks.csv`) against their
`ml_peaks.csv`. Check C1 (binning of a flat trace) runs first; the module runs the five P0-slot cases when it loads.
It refuses to overwrite `tester_model_b_check.json`.
**Expect:** about 3.5 min with 24 threads. Part 1: 5740 shots, A1–B2 identical, P0, P01 and P02 within
6.1e-7 ms, no shot answered on one side only, confidences within 4.9e-6. Part 2: 2560 shots, every landmark within
5e-5 ms (the 4 decimals of `ml_peaks.csv`), none answered on one side only. The run before the edge fix (Gotchas) is
kept as `tester_model_b_check_unrounded.{json,log}`: 5 folder shots over 1e-4 ms in P0, up to 0.56 ms.

### 58. One report with everything
**Known-good command:**
```bash
cd writeup/src && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_report.tex; done
```
**What it does:** `writeup/src/lvr_peak_ml_report.tex` takes my four reports in as Parts I–IV, unchanged and in the
order written: `vfe_peak_ml_writeup.tex` (11 November), `review_labels_note.tex` (16 November),
`p0_study_report.tex` (19 November), `new_runs_report.tex` (20 November, updated 21 November). `docmute` skips each
report's own preamble; each part re-creates it inside a group (numbers files, figure paths), sets its own footer of
unsigned steps, restarts its section numbering and keeps `\appendix` to itself. Label names are unique across the
four reports (Gotchas), so references need no prefix. Build it after the four reports are current (step 55 for
the last one).
**Expect:** three passes exit 0; `writeup/outputs/lvr_peak_ml_report.pdf`, 98 pages; no undefined or multiply
defined reference, no duplicate link target. One `Overfull \hbox (2.55641pt too wide)` remains: the "Read-out and
confidence" paragraph of Part I, an unbreakable inline formula, as in the 11 November report itself.
