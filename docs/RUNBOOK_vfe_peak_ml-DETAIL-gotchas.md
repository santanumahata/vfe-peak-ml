# VFE-board QC peak finding (ML) — Runbook (detail): gotchas

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

## Gotchas

- **Symptom:** metrics quoted after a rerun are identical to the previous run, wall-clock
  time included.
  **Cause:** the rerun crashed partway and left the earlier metrics file in place.
  **Fix:** confirm the run's log reached its final print before reading any metrics file;
  identical wall-clock times across runs are the tell.
- **Symptom:** `UserWarning: CUDA initialization: ... Error 101: invalid device ordinal`, and
  the run continues on CPU.
  **Cause:** GPU state left by a previous process in the same session.
  **Fix:** harmless for inference, but check the `device` field in the written metrics before
  quoting a timing as a GPU timing.
- **Symptom:** a P0 rule with fixed windows (dip = lowest bin in A1 − 1.5 ms, P0 = highest
  bin in dip − 0.4 ms) puts P0 on the down-slope on hundreds of shots, mostly at 9 V.
  **Cause:** the P0 → A1 gap varies with input voltage (median 1.5–1.9 ms).
  **Fix:** the walking rule in `p0_before_a1`; no fixed windows.
- **Symptom:** a training run is cut off (machine switched off) and leaves an empty `--out`
  folder.
  **Cause:** files are written only after the last epoch.
  **Fix:** rerun that config; finished folders are complete and need no rerun.
- **Symptom:** after a reboot, `<members.txt>` and `<yaml_dir>` from step 2 are gone, so
  step 4 cannot be rerun.
  **Cause:** they were put under `/tmp`, which is cleared at shutdown.
  **Fix:** use `data/archive_yaml` from step 10 as `<yaml_dir>`, and keep `<members.txt>`
  under `data/` too.
- **Symptom:** `Command 'python' not found`, or `No module named diagnostics` / `src`.
  **Cause:** the shell has no bare `python`, or the command ran outside the repository root.
  **Fix:** `cd` to the repo root and use `micromamba run -n $ENV python -m ...`.
- **Symptom:** "Check instruments" in the tester crashes with `FileNotFoundError` on a
  `C:\Users\...\python.exe` path.
  **Cause:** `runner_python` in the tester config is the bench's Windows interpreter.
  **Fix:** the `_runner_python` fallback (Conventions); on Linux it uses the running python.
- **Symptom:** `pkill -f "python main.py --replay"` kills the shell that runs it (exit 144).
  **Cause:** the pattern matches the shell's own command line.
  **Fix:** `pkill -f "[m]ain.py --replay"`.
- **Symptom:** the replay window shows one plot instead of two, with no network markers.
  **Cause:** the replay folder was rebuilt (step 13) while the window was open, and it
  redrew while `ml_peaks.csv` was missing.
  **Fix:** click another Trace entry, or restart the window.
- **Symptom:** the tester's `pytest` reports 14 failures, and a file literally named
  `Z:\nonexistent\dir\r.sqlite` appears in its root.
  **Cause:** failures already present upstream; the same 14 fail on `main`.
  **Fix:** none needed. Compare against that baseline (14 failed / 809 passed / 19 skipped)
  and delete the stray file.
- **Symptom:** `knowledge/`, `docs/IDEAS.md` or `diagnostics/make_replay_run.py` are missing
  from the working copy, and a `.meta` sidecar names a commit `git cat-file -t` cannot find.
  **Cause:** the working copy was behind `origin/main`, and untracked scripts and local data
  existed only in another folder.
  **Fix:** `git pull --ff-only`, then `rsync -a -n -i --exclude .git --exclude __pycache__
  <other folder>/ ./` to list the differences, and the same without `-n` to copy them.

- **Symptom:** `collect() gave <N> shots, npz has <M>: record order cannot be trusted`
  from `diagnostics.finder_vs_ml`.
  **Cause:** `--data` pointed at the merged dataset; the script checks the archive's shot
  count against the dataset's rows.
  **Fix:** pass `--data data/real_shots_p0finder.npz`. The real rows and their indices are the
  same in both files, so the merge model's saved predictions still line up.
- **Symptom:** `AssertionError: no shot_*_V<n>V.npz under replay/...` from the launcher's
  `--selftest --replay`.
  **Cause:** a relative replay path; the launcher changes into the tester folder first.
  **Fix:** give the replay folder as an absolute path.
- **Symptom:** an `awk -F,` lookup of the last column of one of the CSVs by its header name
  prints the whole line instead of the value; or every field pulled out of a tester result YAML
  with `sed`/`grep` ends in `\r`, so string tests on it fail (every count of the step 44 listing
  came out 0).
  **Cause:** `\r\n` line ends: Python's `csv` writer writes them, and the tester's result YAMLs
  have them (`file` reports CRLF), so the last header or field carries a `\r`.
  **Fix:** pipe through `tr -d '\r'` first, or `sed -i 's/\r//g'` on a listing; `yaml.safe_load`
  is not affected.
- **Symptom:** a loop over shots runs minutes or hangs (e.g. `plot_v21_relative_and_burnin.py` over 320 MB `shots.npz`), one core at 100 %.
  **Cause:** `d["X"][i]` on a lazy `np.load` of a compressed npz re-decompresses the entire archive on every iteration.
  **Fix:** load the arrays into RAM once inside `with np.load(...) as z: X, V = z["X"], z["V"]` before looping (~10 s total).
- **Symptom:** humps right in front of A1 never appear as candidates (eye sheets, v2, labels).
  **Cause:** the foot of A1's rise taken as the lowest point of a fixed stretch before the edge;
  a hump inside that stretch sits above an earlier, lower point and is cut off.
  **Fix:** walk back from the edge to the first local minimum (`src/p0_window.py:foot_of_rise`).
- **Symptom:** `pkill -f <pattern>` ends the calling shell with exit 143.
  **Cause:** the pattern also matches the shell's own command line.
  **Fix:** look the PID up with `ps aux | grep ... | grep -v grep` and kill that PID.
- **Symptom:** `nvidia-smi` says "No devices found" and PyTorch reports CUDA error 101 after the
  laptop woke from suspend, or (2026-11-20) in the middle of a session, about four hours after boot.
  **Cause:** after a resume, the NVIDIA driver let go of the card (`journalctl -k -b`: "Removing
  device", "Attempting to remove device 0000:01:00.0 with non-zero usage count"); the mid-session
  case was not traced.
  **Fix:** `echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/nvidia/bind`, else reboot; until then
  everything runs on the CPU. A GPU number needed later is kept from its earlier run
  (`outputs/real/eos_2026-11-20/device_check.json`).
- **Symptom:** v2 humps standing about 1 A above background (12 V P02 height p90 1.11 A), and the
  stock P0 apparently on P01 on 16–21 % of 11–12 V shots.
  **Cause:** v2 took pauses high on A1's own rise (from the stock shoulder test) for humps: it
  lacked the stock height cap; 288 of its 5193 humps were such pauses.
  **Fix:** refuse every candidate taller than `max_amplitude_fraction_of_first_peak` x A1's
  amplitude (`src/p0_finder_v2.py`), then rerun steps 34, 38, 39, 41–43.
- **Symptom:** `! Misplaced \noalign` at a `\bottomrule` in a table whose rows are read with
  `\input{...}` (tabular or longtable).
  **Cause:** the `\bottomrule` was written in the `.tex` after the `\input` line.
  **Fix:** write the `\bottomrule` into the generated rows file itself.
- **Symptom:** `! Undefined control sequence. \Url Error ->\url used in a moving argument` at a
  `\caption`.
  **Cause:** `\path{...}` inside a caption or a section heading.
  **Fix:** use `\texttt{\detokenize{...}}` there (`\fn` in `writeup/src/p0_study_report.tex`).
- **Symptom:** a table shows 0.48 where the text, from the same median, shows 0.49.
  **Cause:** the value was rounded twice: to 3 decimals in `scores.json`, then to 2 in the table.
  **Fix:** `diagnostics/p0_scores.py` stores 4 decimals.
- **Symptom:** `AssertionError: closure below 0.999: {'p14_val': 1.0, 'p14_hard': 1.0,
  'p0_windows': 0.5934986595174263}` from `src.predict_runs --model b --closure`.
  **Cause:** the P0 network was trained, and its saved answers predicted, on the CPU; on the GPU,
  PyTorch's default TF32 convolutions moved its sub-bin positions by up to 1.40 bins (0.00006 bins
  with TF32 off, 0 on the CPU).
  **Fix:** every network runs on the device in its `metrics.json` (`load_net` in `src/predict_runs.py`).
- **Symptom:** model a's closure gives `val` 1.0 on one run and 0.9997 on the next; a second run on
  the new shots moved 26 of 28 700 positions by one bin.
  **Cause:** model a's GPU answers are not bit-repeatable from run to run (not traced further).
  **Fix:** none needed: no agreement count moves by more than 1
  (`outputs/real/eos_2026-11-20/rerun_a_effect.txt`); the delivered `pred_a.npz` is kept.
- **Symptom:** `AssertionError: ('b_vs_finder', 'A1', 91.45)` from `writeup.make_new_runs_report`,
  whose recount of the agreement shares differs from `agreement.csv`.
  **Cause:** the step 50 tables round both times to 4 decimals (0.1 us), so sub-bin answers next to
  0.02 ms change class.
  **Fix:** recount with the same rounding; 5 answers change class without it.
- **Symptom:** model b's P0 slot 1.2–1.8 ms after the finder's P0 on 9 V shots, on the knee of A1's
  rise (raw-trace examples).
  **Cause:** the first P0-slot rule took the taller confident hump without the stock height cap; on
  195 new shots the slot sat above 0.50 x A1 — the same trap as v2's (above).
  **Fix:** refuse humps above `max_amplitude_fraction_of_first_peak` (0.50) x the current at b's own
  A1 apex (`p0_slot` in `src/predict_runs.py`), then rerun steps 49–55 for model b (173 new slots
  moved).
- **Symptom:** the mean before/after trace difference reaches about 0.46 A in a window taken as the
  baseline before the trigger (−4.5 to −0.5 ms).
  **Cause:** the current rises from about −2.5 ms, before the trigger; only the start of the record
  is flat.
  **Fix:** the zero check uses −4.9 to −2.7 ms (2.2–2.3 mA difference there).
- **Symptom:** `! Missing $ inserted.` at `\texttt{max_amplitude_fraction_of_first_peak}`.
  **Cause:** a raw `_` in `\texttt`.
  **Fix:** `\fn{...}` (`\texttt{\detokenize{...}}`).
- **Symptom:** `Overfull \hbox` up to 130 pt on generated tables, and on paths with braces in
  `\texttt`.
  **Cause:** wide generated tables; a `\texttt` path does not break.
  **Fix:** every tabular inside `\begin{adjustbox}{max width=\textwidth}` (shrinks only),
  `\usepackage{xurl}`, and `\path|...|` for paths with braces (`writeup/src/new_runs_report.tex`).
- **Symptom:** `GIT_TERMINAL_PROMPT=0 timeout 60 git fetch origin` in the tester clone prints
  nothing, and the tester commit recorded by most new runs is still missing (`git cat-file -e
  <commit>^{commit}` fails).
  **Cause:** not established.
  **Fix:** none; step 48's check compares today's finder with the archived card-peak times instead
  (largest difference 1.2e-6 ms on 2026-11-20).
- **Symptom:** model b inside the tester GUI gives the stored P0 on almost every shot, but on a few it
  is 0.001–0.56 ms off, while A1–B2 and the A1 pulse start agree to the printed digits. The tell: an
  edge typed in from a 5-decimal printout reproduces the stored P0, the full value from
  `campaign_peaks.csv` does not.
  **Cause:** the finder table stores times rounded to 5 decimals in ms
  (`diagnostics/finder_all_shots.py:48`); the P0 network was trained and run on windows cut at those edges,
  and `campaign_peaks.csv` holds the full value. The window start is `round((edge - 7.0 - t0) / dt)`
  (`src/p0_window.py:46`), so the last digits can move the window by one bin, and where P02's heat map has
  two near-equal maxima that flips the hump.
  **Fix:** `lvr_tester/ml/model_b.py` rounds the edge to 5 decimals before cutting (2026-11-21); step 57
  part 2 then agrees on all 2560 folder shots. Any new consumer of the P0 network rounds the same way.
- **Symptom:** a report that takes in several reports (step 58) has undefined references and
  `multiply defined` labels for figures, though sections resolve.
  **Cause:** the reports shared 11 label names; prefixing `\label` per part reaches sections but not
  figure and table labels (the caption package handles those).
  **Fix:** label names made unique at the source (`fig:nr-…`, `tab:nr-…` in `new_runs_report.tex`,
  `fig:p0-curves` in `p0_study_report.tex`; output text unchanged, checked with `pdftotext` and
  `diff`); a new report keeps its label names distinct from the others.
- **Symptom:** in a report PDF, `\code{floor_window_ms: 4.0}` prints as `floor_window_ms:4.0` and
  `\code{diagnostics/make_replay_run.py --no-ml}` as `make_replay_run.py--no-ml`.
  **Cause:** `\code` is `\path` from the url package, which drops spaces.
  **Fix:** keep values and options outside it: `\code{floor_window_ms} = 4.0`,
  `\code{diagnostics/make_replay_run.py} with \code{--no-ml}`; check with `pdftotext <pdf> - | grep`.
- **Symptom:** in Metropolis slides using `talk/src/preamble.tex`, `\Delta` or `\Omega` compiles without error but
  renders as a black square (`■`).
  **Cause:** `preamble.tex` loads `\usepackage[scaled=0.95]{helvet}` with `\usepackage[T1]{fontenc}`, and
  Beamer's sans-serif math operator font has no uppercase Greek glyphs at slots `0x01` (`\Delta`) or `0x0A` (`\Omega`).
  **Fix:** remap uppercase Greek in the deck preamble via `\DeclareSymbolFont{ugreek}{OT1}{lmss}{m}{n}` +
  `\DeclareMathSymbol{\Delta}{\mathalpha}{ugreek}{"01}` and `\DeclareMathSymbol{\Omega}{\mathalpha}{ugreek}{"0A}`
  (or `\varDelta` for italic delta), and inspect rendered slide PNGs via `pdftoppm`.
- **Symptom:** Metropolis slides show no footer and no slide numbers despite `[numbering=fraction]` and
  `\setbeamertemplate{frame footer}{...}`.
  **Cause:** `\setbeamertemplate{footline}{}` in `talk/src/preamble.tex` emptied Metropolis's footline template,
  suppressing both the footer text and the slide number.
  **Fix:** remove `\setbeamertemplate{footline}{}` and reduce `\plotslide` max height from `0.74\textheight` to
  `0.70\textheight` so plot captions stay clear of the restored footline.
- **Symptom:** `nvidia-smi: command not found` on `lxplus.cern.ch` (`lxplus931`); `/eos/home-s/<cern-user>/micromamba`
  exits 126 (`Is a directory`).
  **Cause:** plain `lxplus` login nodes have no GPU, and the micromamba path on EOS is a directory rather than
  the binary.
  **Fix:** connect to `lxplus-gpu.cern.ch` (Tesla T4, 15,360 MiB) and source
  `/cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh`.
- **Symptom:** on post-burn-in run `00905_LVR5A-01195` (10–11 V), v1.1 returned `A1=None, B1=None` on 13/20 shots
  even though all four converter pulses were visibly present (with a short B1 ≈ 2.45 A vs ~3.8 A), making it look
  like Tower-1-absent `00876`.
  **Cause:** v1.1 had no post-burn-in runs or localized B1 amplitude augmentation in training, so the Card U-Net
  collided/reversed A1 and B1 and `card_found()` silently erased both to `None`.
  **Fix:** replace peak-erasing `card_found()` with non-erasing `card_guard_flags()`, add localized B1/Tower-1
  scaling in `nets.py:augment()`, and retrain v1.2 on 432 runs (`00449..00932`, holding out `00905`/`00882`/`00920`/`00876`)
  → blind `00905` jumped `7/20 → 20/20`, `00882` `18/20 → 20/20`, while `00876` flagged `20/20` `A1_B1_reversed`.
- **Symptom:** `scripts/ml_retrain.py dataset` on 436 EOS runs (`8,684` shots) takes ~70 min (`--workers 8`) and
  excludes runs like `00905`/`00882`/`00920` even if passed on the command line.
  **Cause:** reading 17,368 `.trc` files over EOS FUSE runs at ~122 shots/min, and `shots.py:94` drops any shot
  where the stock finder finds `≠ 4` card peaks.
  **Fix:** hold short runs out explicitly as blind test sets, rely on 4-peak post-burn-in runs + localized B1
  augmentation for training, and monitor `01_dataset.log` (prints every 500 shots); GPU training + export steps
  after `dataset` take ~10 min total on a Tesla T4.
- **Symptom:** Slide 9 (`LVR5A-01314`, run `00926`) drew a red `▼` `P02` marker on `A1`'s rising edge (`10.86 ms`)
  even though the model's `P0` rule rejected it.
  **Cause:** `plot_discrepancy_waveforms()` plotted `P01_t`/`P02_t` without checking `P01_conf`/`P02_conf >= 0.5`
  (`P02_conf = 0.355` on shot 6).
  **Fix:** skip any `P01`/`P02` marker with non-finite or `< 0.5` confidence in `burnin_v12_study.py` and
  `plot_discrepancy_backup.py`.
- **Symptom:** headless GUI capture of `00729` showed updated v1.2 `Passed` rows in the table, yet the bottom plot
  panel still displayed the stale v1.0 `ML 16.407 ms Δ +0.924 ms` knee pick.
  **Cause:** `plot_panel.py` reads top-level `campaign_replay/ml_peaks.csv` if present before falling back to live
  inference / `campaign_replay/ml/`.
  **Fix:** delete stale top-level `campaign_replay/ml_peaks.csv` (and `.meta`) when rebuilding a replay folder
  (`diagnostics/capture_gui_v12.py`).
- **Symptom:** `DistributionsWindow` opened empty (`no quantity or no population to show` or `no such table: v_measurements`).
  **Cause:** `lvr-tester-mlpm/internal/results.sqlite` holds only `_preflight`, while `DistributionsWindow` queries
  view `v_measurements` in `qualification.db`.
  **Fix:** build `scratch/qualification.db` from `data/archive_yaml/results` via `lvr_tester.core.results_db.build()`
  and pass that path to `DistributionsWindow`.
- **Symptom:** standalone `lvr_scope` scripts fail with `ImportError: load_config`, `Waveform` unexpected `name`,
  `AttributeError: 'NoneType' object has no attribute 'extra'`, or `WaveformAnalyzer` missing `waveforms`.
  **Cause:** `lvr_scope` uses `Waveform(t, y, signal=..., channel_id=..., unit=...)`,
  `lvr_scope.config_loader.load_measurement_config(MLPM / "configuration/base/measurement_base.yaml").analysis`
  (bare `AnalysisConfig()` leaves `current_peaks=None`), and `WaveformAnalyzer(analysis, waveforms).analyze()`.
  **Fix:** use those exact constructors/loaders (see `diagnostics/capture_gui_v12.py` and `scratch/bench_inference_v12.py`).
- **Symptom:** `\src{...}` collided with the Metropolis slide footer after adding a red takeaway line inside
  `\begin{center}` on the discrepancy slide (`Overfull \vbox 16 pt`).
  **Cause:** `\tiny` text in `{...}` without a trailing `\par` inside the group inherits `\normalsize` baselineskip.
  **Fix:** close each `\tiny` / `\scriptsize` paragraph with `\par` inside its group (`{\tiny ... \par}`).
- **Symptom:** `ssh lxplus-gpu.cern.ch` fails with `Permission denied`.
  **Cause:** `~/.ssh/config` only sets `User <cern-user>` for `lxplus.cern.ch`, not `lxplus-gpu.cern.ch` or specific
  GPU nodes (`lxplus909.cern.ch`).
  **Fix:** always specify `<cern-user>@lxplus-gpu.cern.ch` (or `<cern-user>@lxplus909.cern.ch`).
- **Symptom:** sourcing `/cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh` exits immediately
  with `COMPILER: unbound variable`.
  **Cause:** running the remote shell under `set -u` (`set -euo pipefail`).
  **Fix:** use `set -eo pipefail` (omit `-u`) whenever sourcing LCG views.
- **Symptom:** `scripts/ml_retrain.py dataset` over 580+ EOS runs stalls toward ~2 h with heavy CPU contention; long
  GPU epochs on `lxplus-gpu.cern.ch` stall or drop SSH (e.g. `lxplus905` at 95% GPU utilization).
  **Cause:** re-running `WaveformAnalyzer` on all 8,684 already-labeled `00449..00932` shots with multi-threaded BLAS
  oversubscription across multiprocessing workers, and landing on a contended T4 node without SSH keepalives.
  **Fix:** use `diagnostics/build_v20_dataset_lxplus.py` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
  (20 workers; attaches `C1` `Vin` to `m7_v1_2/shots.npz` in ~15 s and runs finder only on new runs), check `nvidia-smi`
  and pick an idle GPU node (e.g. `lxplus909.cern.ch` at 0% util), and pass `-o ServerAliveInterval=30 -o ServerAliveCountMax=60`
  to SSH (resuming from saved EOS checkpoints if disconnected).
- **Symptom:** local `micromamba run -n <other-env> python` fails (`python` not found), or `grep -rn` across the repo hangs.
  **Cause:** `<other-env>` has no `python` binary on this laptop (PyTorch + `pytest` live in `$ENV`), and recursive
  `grep` descends into 10.5 MB single-line base64 `peak_model*.json` files.
  **Fix:** run local commands with `micromamba run -n $ENV python`, and restrict recursive
  `grep` with `--include="*.py"` / `--include="*.tex"` or `--exclude="*.json"`.
- **Symptom:** on blind broken run `00876 LVR5A-00267` (Tower 1 absent; `00498` incoming and `00878` burn-in #2 are
  normal 4-peak runs), Peak Model v1.2 placed a bogus `A1*` (`conf = 0.16`) on `A2`'s left shoulder and a bogus `B1`
  (`conf = 0.66`) on the `-1.8 ms` initial inrush spike.
  **Cause:** v1.2 saw only `I` (not `Vin`), had no absent-peak negative training examples, and had no `conf_min`
  absence threshold.
  **Fix:** Peak Model v2.0 adds `C1` (`Vin` + `dVin`), 15% absent-Tower-1 + 4% all-absent physics synthesis in
  `augment_vin`, and `card_net["conf_min"] = 0.50` → `00876` predicts `A1=None, B1=None, A2=ok, B2=ok` with
  `A1_missing;B1_missing` on `20/20` blind shots.
- **Symptom:** in Beamer/report `.tex` sources, `\code{A1$\to$B1}`, `\code{foo\_bar}`, or `\fn{conf $\ge 0.50$}` renders
  literal `$\to$` / `\_` / `$\ge 0.50$` in the PDF, long `\fn{...}` paths/commands overflow margins (`Overfull \hbox` up
  to 146 pt), and wide summary tables or tall plots clip/touch the Metropolis footer.
  **Cause:** `\code`/`\fn` wrap `\texttt{\detokenize{...}}`, which neither evaluates LaTeX math nor allows line wrapping;
  unscaled multi-column tables and tall `\plotslide` figures overflow frame bounds.
  **Fix:** keep math and escaped underscores outside `\code`/`\fn`, use `\path{...}` (with `xurl`, spaceless strings only
  since `url.sty` strips spaces) for long breakable paths, wrap wide tables in `\resizebox{\linewidth}{!}{...}` /
  `adjustbox`, use `\plotfit[width]{height}{img}{cap}` for height-constrained slides, and inspect rendered PNGs via `pdftoppm`.
- **Symptom:** in Peak Model `v2.0`, Stage-2 P0 `ch2 = clip((Vin - med_CR)/0.25, -4, 4)` clips flat at `+4.0` across
  **100%** of 11–12 V shots and **66–69%** of 10 V shots at P01/P02, hiding `Vin`'s clean hump dips.
  **Cause:** the bench supply is still ramping at `+0.51 V/ms` across the P0 window at 10–12 V, lifting `Vin` by `> 1.0 V`
  above the Control Region median.
  **Fix:** Peak Model `v2.1` replaces CR-subtracted `Vin` with an 81-bin moving-average high-pass followed by a causal
  1st-order RL low-pass (`τ = 6.5 bins = 65 µs`, `scipy.signal.lfilter`, steady-state initialized) plus local smoothed
  `-dVin/dt` (`ch2`, `ch3`), eliminating clipping (`0%`) and lifting 10 V unseen P0 accuracy `+5.45 pp` (`78.2% → 83.6%`).
- **Symptom:** local 4-channel `train-p0` pretraining under `seed=0, 12 epochs` (`m9_v2_1/p0_pre`) stalls in the `P02`
  channel (`med_conf = 0.327`, `0.0%` on R+L pseudo val throughout pretraining) and only wakes up during fine-tuning.
  **Cause:** single-seed initialization/schedule sensitivity with the added RL channels over only 12 pretrain epochs.
  **Fix:** train with `--seed 1 --epochs 16` pretrain + `--epochs 6` finetune (`m9_v2_1/p0_s1_e16`), where both `P01`
  (`68.02%`) and `P02` (`64.22%`, `+4.55 pp` vs `v2.0`) converge cleanly during pretraining and fine-tuning.
- **Symptom:** PyTorch prints `[W CUDACachingAllocator] memory allocation failed ... trying to allocate 6.49 GB` on batch 1
  of 4-channel `train-p0` on the local 8 GB RTX 4070 Laptop GPU; with the 5-channel `ripple_shape_score` (step 119)
  and 6-channel `all_inputs` (step 116) inputs, one such line appears in each log: 6.49 GB in pre-training, 7.37 GB in
  fine-tuning.
  **Cause:** cuDNN algorithm benchmark briefly probes a large workspace before falling back.
  **Fix:** harmless; PyTorch falls back automatically with exit code 0 and completes 16 epochs in ~78 s (no action needed
  unless an actual `OutOfMemoryError` aborts the run).
- **Symptom:** remote EOS scoring on `lxplus909` fails immediately with `python: can't open file '.../diagnostics/score_v20_on_eos.py': [Errno 2] No such file or directory`.
  **Cause:** local `vfe-peak-ml/diagnostics/` helper scripts are not automatically synced when syncing `lvr-tester-mlpm/`.
  **Fix:** explicitly `rsync` `diagnostics/{score_v20_on_eos.py,audit_v20_blind_lxplus.py}` to
  `/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/` before launching remote scoring/audit commands.
- **Symptom:** long `ml_validate.py` runs on `lxplus909`, started with `nohup` inside `ssh ... 'bash -c "..."'`, all stop
  at the same moment: the ssh sessions end with `server lxplus909.cern.ch not responding`, no `ml_validate` process is
  left, the logs stop mid-run and no report JSON is written; the node did not reboot (`uptime`: up 15 days).
  **Cause:** `lxplus909` has `KillUserProcesses = yes` (`/etc/systemd/logind.conf`); per `logind.conf(5)` the scope of
  a session and all processes in it are terminated when the session ends, so `nohup` does not protect them.
  **Fix:** chunks short enough for one session (step 82: T4 as 12 chunks of 19–26 runs, side by side) with
  `ssh -o ServerAliveInterval=60 -o ServerAliveCountMax=30`; HTCondor for jobs longer than that (not tried for
  `ml_validate.py`).
- **Symptom:** in step 91, 9 of the 15 side-by-side `ml_validate.py` ssh sessions return exit 255 (the ssh code for a
  dropped connection) instead of 0 or 1.
  **Cause:** not found; on EOS the runs had finished.
  **Fix:** do not take 255 as a failure. Check on EOS that each chunk's `ml_validate_<set>.json` and
  `shots_<set>.csv` exist and its log ends with `GATES: pass`, and that no `ml_validate.py` process is left
  (`pgrep -u <cern-user> -f scripts/ml_validate.py`); then pull.
- **Symptom:** P0 training on the interactive `lxplus-gpu` T4 (2026-12-01, step 100) takes 161–273 s per epoch, against
  4.8 s on the laptop's RTX 4070 for the same pre-training (step 87); two of the three sessions landed on the same node
  (lxplus902).
  **Cause:** not found. Each training gives torch 16 CPU threads on a shared node (`nets.set_threads`,
  `lvr_tester/ml/train/nets.py:510-511`); the node load could not be read, because the node names lxplus901/902 are not
  in my known_hosts, only the aliases.
  **Fix:** train on the laptop (step 101: 2.5–3.9 min per seed) or through HTCondor; no long trainings on the
  interactive GPU nodes.
- **Symptom:** slicing `shots_archive["X"][shot_idx]` and `shots_archive["V"][shot_idx]` inside a 240-shot loop on
  `outputs/real/m8_v2_0/shots.npz` (step 109) stalls for >180 s with zero output and gets SIGKILL (exit 137).
  **Cause:** each `NpzFile["X"]` lookup re-decompresses the entire `11,704 × 5,120` array from the `.npz` zip archive
  (480 full decompressions across 240 iterations).
  **Fix:** pick all target row indices first, slice each archive array once (`shots_archive["X"][idx_arr]`), then
  delete the full slices before spawning worker processes (~5 s for 240 × 3 model inferences across 8 workers).
- **Symptom:** the dip study's log (step 115) prints five rows for `run 00491, shot 0` (rule label two at 0.397 and
  0.303; v2.4 "two" calls at 0.397, 0.303 and 0.036), so the shot of my example is not one row.
  **Cause:** `diagnostics/dip_fraction_study.py` picks the example by the run's number and the shot number only
  (`dip_fraction_study.py:321`); the five rows differ in `vin`.
  **Fix:** match on run, shot and `vin` (a column of each study CSV): at 9 V the shot is the v2.4 "two" call at 0.036,
  rule label not two.
- **Symptom:** AST diffs of untouched Google Doc tabs or Google Slides between pre-edit and post-edit JSON snapshots
  report dozens of changed paths even when nothing on those tabs/slides was modified (steps 120–123).
  **Cause:** Google Docs/Slides signed image URLs (`contentUri` in Docs, `contentUrl` in Slides) rotate their query
  tokens on every API read.
  **Fix:** partition `.contentUri`/`.contentUrl` leaf differences separately from structural AST diffs and assert `0`
  structural diffs on every untouched tab/slide.
- **Symptom:** sequential `gdocs mutate insert-image-from-file` or `replace-image-safe` loops over 40–80 PNGs fail
  mid-run with Drive `403 RATE_LIMIT_EXCEEDED` / `429` or `Error 400: Invalid requests[0].insertInlineImage: There was
  a problem retrieving the image` (steps 120, 122, 123).
  **Cause:** Google Drive rate-limits burst uploads and occasionally lags briefly before a newly created temporary link
  is fetchable by the Docs backend.
  **Fix:** space uploads by `1.5–1.6 s`, retry with exponential backoff (`8..75 s`) on `RATE_LIMIT_EXCEEDED`, `429`,
  `500`/`502`/`503`/`504`, `Timeout`, and `"problem retrieving the image"`, and persist a per-figure JSON checkpoint
  (`scratch/tab*_upload_progress.json`) so resumed runs skip already-inserted figures cleanly.
- **Symptom:** partial-row (`n_rows < 6`) multi-shot waveform PNGs clip or collide the suptitle and 3-column legend
  against row 1 if the 6-row fractional coordinates (`y=0.993`, `legend_y=0.976`, `rect_top=0.882`) are reused
  unchanged (step 123).
  **Cause:** the suptitle + 3-column legend header occupies a fixed physical height (~`1.95 in`), which becomes a much
  larger fraction of a 1- or 2-row figure than of a 6-row (`16.4 in`) figure; also `subplots(1, 2)` collapses to 1D
  unless `squeeze=False` is passed.
  **Fix:** compute figure height as `header_in + n_rows * 2.41 + (0.25 if n_rows < 6 else 0.0)` with constant
  `header_in = 1.95`, derive `suptitle_y`, `legend_y`, and `rect_top` from `header_in / fig_height_in`, and pass
  `squeeze=False` (`scratch/make_gdoc_hollow_marker_6models.py:91-99`).
- **Symptom:** `gdocs mutate insert-image-from-file ... --tab <TAB_ID> --alt-title "..."` exits non-zero with
  `setting image alt-text: updating alt text: suggestion mode is not available; changes can only be applied directly`,
  yet the image was already inserted into the tab (step 130).
  **Cause:** the CLI inserts the inline image first and then issues a separate alt-text update request that rejects
  multi-tab documents.
  **Fix:** omit `--alt-title` on multi-tab Docs; if it already errored, inspect `gdocs readonly list-images --tab
  <TAB_ID> --json` and mark the already-inserted figure in the progress checkpoint before resuming so it is not
  duplicated.
- **Symptom:** in the m17 enable-RC inversion and forward model (steps 128–129), the grid-edge threshold fraction
  `r = 0.1` gives much lower cross-voltage `χ²/dof` (`A 3.64`, `B 2.05`) than `r = 0.5` (`9.72`, `17.57`), yet
  worsens `A1–B1` leave-one-card-out RMSE at 9, 11, and 12 V and inflates `|roundtrip|` 4–5× (`0.12–0.23 ms` vs
  `0.03–0.04 ms`). Also, capping `p0_window` at `min(A1 − 0.3, before A1_start − 0.05) ms` still leaves `shift_rescale`
  far ahead of `shift_only` in `p0_window` (`63–73%` vs `20–32%`).
  **Cause:** at `r = 0.1`, `τ_0` is ~7× larger (`~107 ms` vs `15.3 ms` on `LVR5A-00011 10 V A1`), inflating per-card
  bootstrap `σ_dcc` 2–4× and control scatter 3–5× (shrinking `χ²` via a larger `σ²` denominator while making the
  forward crossing very sensitive to before-vs-after `Vin(t)` differences). In `p0_window`, `after_wave`'s `+1.2 A`
  `A1` rising cliff shifts `~0.25–0.38 ms` earlier than `before["A1_start"]` and enters the tail of the window, where
  `shift_rescale`'s `A1_start` anchor tracks it.
  **Fix:** report both `(r = 0.5, δ = 1.0 ms)` and `(r = 0.1, δ = 1.0 ms)` together with their `σ_dcc`, control
  scatter, and `|roundtrip|` diagnostics, and state explicitly that `p0_window` gain reflects `A1`'s rising edge
  rather than P0-hump shape fidelity.
- **Symptom:** `gdocs mutate create-tab` fails either with `accepts 1 arg(s), received 2` when the tab title is passed
  positionally, or with `Error 400: Invalid requests[0].addDocumentTab: The tab title cannot be longer than 50
  characters` (steps 133, 139).
  **Cause:** the CLI takes the title via `--title` (not as a second positional argument), and the Google Docs Tabs API
  enforces a hard 50-character cap on `tabProperties.title`.
  **Fix:** pass `gdocs mutate create-tab DOC_ID --title "<TITLE>" --index <N>` with every tab title `≤ 50` characters
  (e.g., `"Refined Forward Model & Superposition"`, 37 chars; `"Literature Review & Extrapolation Tests"`, 39 chars).
- **Symptom:** in Kirchhoff additive pulse decomposition (`scratch/m17_phase3_refined.py`, step 132), placing the
  post-B1 partition cut `t_c3` at `0.5 × (B1 + A2)` introduces an artificial `~2.3 A` flat shelf when `B1` is shifted
  left on cards with narrow `B1–A2` spacing (e.g. `LVR5A-01303`), degrading LOO `A1–B1` gain from `81–85%` to `70–75%`.
  **Cause:** `0.5 × (B1 + A2)` can land on Tower-2 `A2`'s rising foot (`~2.3 A`) rather than on the flat post-B1
  steady plateau (`~1.5 A`), assigning `A2`'s rising current to Converter B's steady-state step `L_3`.
  **Fix:** locate `t_c3` via `argmin` of `before_wave` inside `[B1 + 0.45, min(A2 − 0.90, B1 + 1.35)] ms` (strictly on
  the flat post-B1 plateau before `A2` starts rising).
- **Symptom:** stacking 4 wide single-column waveform cards vertically (`4 × 1`, `~5:1` per card) or 4 paired rows
  (`4 × 2`, `W/H ≈ 0.80`) on a Letter Google Doc page renders vertically squished panels where `P0, A1, B1` details
  are hard to read (step 131).
  **Cause:** Google Docs caps embedded figure width at `468 pt` (`6.5 in`) and height to one page, shrinking tall
  4-row composites and turning `4 × 1` cards into thin ribbons.
  **Fix:** use balanced `2 × 2` grids (`11.4 × 9.8 in`) for 4-card continuous `P0, A1, B1` figures and split 2-column
  waveform composites to 2 cards per figure (`11.4 × 9.4 in`, `~1.6:1` per panel), with `~2.0:1` (`10.8 × 5.4 in`) for
  two-panel summary charts.
- **Symptom:** Unicode subscript/superscript letters in Google Docs (`ₖ` `U+2096`, `ᵐ` `U+1D50`) render as empty tofu
  boxes (`▯`) in exported PDFs (steps 135–136).
  **Cause:** Roboto in Google Docs lacks the Phonetic Extensions / extended Subscripts Unicode blocks
  (`U+2095–U+209C`, `U+1D2C–U+1D6A`).
  **Fix:** replace extended sub/superscripts with parenthesized ASCII labels (`(conv)`, `(ΔT to the −m power)`) in
  `scratch/gdoc_math_clean.py` and fail-fast on `TOFU_GLYPH_RE = re.compile(r"[\u2095-\u209C\u1D2C-\u1D6A]")` before
  upload and in `scratch/verify_tabs678.py`.
- **Symptom:** running `gdocs mutate batch DOC --tab <ID> -f append.json` without `--index` inserts the new section at
  the **top** of the tab instead of appending at the end (step 136).
  **Cause:** `gdocs mutate batch` defaults to `--index 1`.
  **Fix:** inspect live `body.content[-1].endIndex` via `gdocs readonly read ... --json` and pass
  `--index $((endIndex - 1))` (e.g., `--index 19490` for Tab 8 Section 6).
- **Symptom:** feeding raw scope-time `after_vin` alongside midpoint-referenced `after_lm` into the higher-order ODE
  sweep (step 134) introduces an artificial `~0.045 ms` Batch-2 frame offset that biases the RLC `ρ_{L/C}` optimum.
  **Cause:** Tower-2 `LVR5B-0001` jumps `−0.15 ms` in Batch 2, shifting midpoint-referenced `after_lm` relative to
  unshifted raw scope-time `after_vin`.
  **Fix:** benchmark higher-order ODE orders in matched-frame `before_vin` (exact round-trip `< 10⁻⁸ ms`), cleanly
  isolating the unimodal critically damped `ρ_{L/C} = 0.25` optimum.
- **Symptom:** long single-line `pdflatex` `standalone` `gather*` equation cards clip on the right border, and double-quoted
  inline shell commands expand `$V_` / `$C(` inside matplotlib/LaTeX strings (steps 134–135).
  **Cause:** `standalone` tight-crops to the page box without auto-wrapping long math lines, and bash expands `$VAR`
  inside `"..."` strings.
  **Fix:** wrap long lines across aligned rows inside `{\small ...}` and visually inspect every `300 dpi` PNG before
  upload; always wrap inline Python snippets containing `$` in single-quoted heredocs (`<<'PY'`).
- **Symptom:** `gdocs mutate sed` truncates replacement text containing escaped slashes (`Before \/ After \/ Predicted`
  writes literal `Before \`), and switching delimiter to `|` fails with `unknown sed command` (step 139).
  **Cause:** `gdocs mutate sed` splits strictly on `/` without honoring `\/` escapes and does not support alternate sed
  delimiters.
  **Fix:** whenever find or replacement text contains `/`, use `gdocs mutate batch DOC_ID --tab <ID> -f fix.json` with
  `[{"op": "replace", "find": "...", "text": "..."}]` (exact keys `"find"` and `"text"`, not `"old"`/`"new"`).
- **Symptom:** pre-upload clean-text audit (`FORBIDDEN_PRONOUN_RE` matching `\bus\b` case-insensitively in
  `scratch/build_tab9_m17_lit_tests.py`, step 139) rejects the historical citation `"US Army ECOM"`.
  **Cause:** the case-insensitive first-person-plural guard `\bus\b` matches the unpunctuated country acronym `"US"`.
  **Fix:** write `"U.S. Army ECOM"` in prose and tables so the pronoun guard stays strict without false hits.
- **Symptom:** Phase-4 scripts hit `KeyError: 'B1|A1'` on `shift_summary.json`, a dict-unpack error on
  `m17_phase3_forward.read_phase2`'s `rc_rows`, or a `2.8e-6 A` cross-check mismatch against `refined_per_card.csv`
  (steps 137–138).
  **Cause:** `"B1|A1"` is nested under `shift_summary["floors_all_voltages"]["B1|A1"]`, `read_phase2` returns `rc_rows`
  keyed as `(card, vin, landmark) -> row_dict` (not a list of dicts), and `refined_per_card.csv` rounds RMSE values to
  5 decimal places (`1.20037` vs `1.200367`).
  **Fix:** read `sh_sum["floors_all_voltages"]["B1|A1"]`, iterate `rc_rows.items()`, and cross-check `1×` LOO RMSE
  against `refined_per_card.csv` with a `1e-5 A` tolerance.
