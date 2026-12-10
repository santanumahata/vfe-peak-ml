# VFE-board QC peak finding (ML) — Runbook (detail): conventions

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

## Conventions

- **Exactly five landmarks.** The model always returns five positions; a doubtful peak is
  signalled by low heat-map confidence, never by a shorter output. For the merge model a
  landmark with confidence below 0.5 counts as not there (`--min-conf 0.5` in step 20).
- **Output:** five per-sample heat-map channels, position = argmax, confidence = max sigmoid.
  Chosen over regressing five numbers so QC gets a per-peak confidence.
- **Input scaling:** per-trace median subtraction, then division by max |value|. Every
  inference path reuses `src.model.normalise`.
- **Real labels = the finder's output.** The finder's `time_ms` is the highest raw sample
  inside the peak and `amplitude_A` the current there (checked against the traces);
  `start_ms` is its onset.
- **P0 = the peak just before A1** (not reported by the finder), by rule in
  `src.real_data.p0_before_a1`: from the last bin before A1 below 0.4 × A1's height, walk back
  while the current falls (to the dip), then while it rises; the first local maximum is P0.
  Steps of up to 5 mA against the direction are tolerated. No peak, or a walk more than 3 ms
  before A1 → P0 is NaN and the shot is neither trained on nor scored. The rule needs A1, so
  finder-failure shots have no P0 label. Checked with `diagnostics/real_p0_rule.py`.
  Where network and rule disagree on P0, the rule is right: on the two held-out 12 V shots
  more than 1 ms apart, the rule's P0 is a small bump at the start of the rise into A1 and
  the network's P0 is a miss, flagged by its low confidence (decided 2026-11-11).
- **Real landmark map:** P0 = peak before A1, P1 = A1, P2 = B1, P3 = A2, P4 = B2 (4-peak test).
- **No simulated data, with one exception.** Toy generator, toy models, deck and toy figures
  were removed (commit 6ef0dc9); only real traces are used. Exception (decided 2026-11-13):
  the model that handles merged peaks is trained on synthetic merges, because the archive
  holds no merged shots (today's finder finds four separate peaks on every shot).
- **Merged-peak rule (decided 2026-11-13).** Valley depth = lower apex minus the minimum
  between the two apexes. Under 0.3 A the two pulses are one peak, labelled at the taller
  apex; the lower landmark is NaN and trains an all-zero heat-map. 0.3 A or more: both keep
  their labels. 0.3 A sits between the two figures in the finder's settings note (notch under
  0.1 A, real valley about 0.8 A); it is my choice, not checked on a real merged shot.
- **Synthetic merges are cut, not added (decided 2026-11-13).** `src/make_merges.py` deletes
  the stretch between two neighbouring card pulses at a chosen current level, so every sample
  is real; the join is smoothed over a few bins. The depth is measured again on the finished
  trace and the label follows that measurement. P0 keeps the finder's label on every shot.
  Because the taller pulse survives, almost only "A1 absent" and "A2 absent" are trained.
- **Datasets sit side by side.** `data/real_shots.npz` (P0 by my rule), `…_p0finder.npz`
  (P0 from the finder), `…_merge.npz` (the latter plus synthetic shots). Models go to
  `outputs/real/p0finder/<tag>/` and `outputs/real/merge/<tag>/`; nothing is overwritten.
- **One replay folder holds one test type.** The GUI takes one test type and one set of peak
  names per folder, so pooled folders are built per test type (step 21). Their verdict table
  pools many boards and describes no single board; the per-shot view and the review do.
  Exception: the review-queue folder (step 23) pools every test type and takes the first
  row's; only its positions are reviewed, its table is ignored.
- **My picks are the reference (decided 2026-11-15).** The labels are the finder's output, so
  a network trained on them cannot be shown to be better than the finder, and the current
  trace holds no physical truth for a peak position (the Enable signals are not recorded in
  production). On the peaks where finder and network differ, the label becomes my choice.
  The review covers every shot, with the network side from the cross-fit answers (step 22):
  picks on training-run shots become training labels; picks on validation and failure runs
  only correct the reference the models are scored against. Shots where the two agree get
  their own review later.
- **Review queue.** Disputed = more than 0.02 ms apart, or a landmark the finder did not give;
  shots ordered one-sided first, then by their largest disputed difference, descending. No
  confidence cut on the network in step 22, unlike step 20.
- **Candidate peaks (decided 2026-11-15).** A candidate is a raw sample that is the highest
  within ±0.05 ms of itself; nothing is smoothed. Every stored answer is a candidate's time:
  Finder / ML move to the nearest one within 0.1 ms, Neither is a click that takes the nearest
  one in view, and the click's own x is never stored. Plain raw local maxima do not work as
  candidates: they sit under a microsecond apart on slopes and in valleys alike, so the
  nearest one is where the click was. 0.05 ms was chosen by eye from step 24's figure. The
  rule lives in `candidate_peaks` and `nearest_candidate` in the tester's
  `lvr_tester/ui/review_strip.py`.
- **A disputed peak left unanswered drops its shot (decided 2026-11-15).** Neither followed by
  Esc writes no row, so an unanswered peak cannot be told from one not reached. Once I declare
  the review done, an unanswered disputed peak means no marked peak was right, and the whole
  shot leaves training. `src/relabel_review.py` applies this (first run 2026-11-15, step 27).
- **A dispute on one candidate is answered automatically (decided 2026-11-15).** Where the
  finder time and the network time snap to the same candidate peak, Finder and ML would store
  the same time, so the answer is written without me (step 26, operator
  `auto_same_candidate`). Rows written by a script always carry their own operator tag, so they
  are never counted as my picks; `src/relabel_review.py` counts them by that tag.
- **P0 rule for the remaining disputes (decided 2026-11-15).** A peak left of A1 that is very
  small is not taken; a sizable one is P0. Written as: of the two marked candidates, one less
  than 0.10 A above the baseline (median current 6–4 ms before the finder's A1) is dropped; of
  those left, the taller raw sample wins (equal: the earlier); none left → the shot has no
  sizable P0 and leaves training. My own answers that sit on a candidate are kept; raw clicks
  are replaced by the rule (`src/answer_by_rule.py`, operator `auto_rule_tallest`). 0.10 A is my
  choice, set between the dropped bumps and the next candidate up; it is an unsigned step.
- **Decisions get their own folder.** The shots with at least one peak not classed `same`
  (step 25) are rebuilt into `replay/crossfit_decisions` (step 30) with the existing answers
  copied in by `idx`. Answers changed there stay in that folder's `review.csv` until merged back
  into `crossfit_disputed`, which is the folder `src/relabel_review.py` reads.
- **Scores against the review use the argmax read-out.** Network positions are whole 10 µs
  bins; the saved sub-bin position (`val_pos_subbin`) is not used in step 29.
- **Diagrams for notes are drawn locally in TikZ.** Mermaid rendering goes through the public
  mermaid.ink service, and the notes carry unpublished analysis details.
- **Real binning:** traces stored at 200 ns are averaged in blocks of 50 into 10 µs bins and
  padded to 5120.
- **Split by run, never by shot** — shots inside a run are near-copies. Runs containing a
  finder failure are held out entirely. Training applies random shifts of up to 3 ms so the
  network learns shape, not position.
- **Compare models across seeds.** The same seed on the GPU does not reproduce bit for bit
  — identical configs give measurably different scores, so a single-run difference may be noise.
- **Sweep folder naming:** seed-0 runs go to `outputs/real/sweep/<tag>/`, extra seeds to
  `outputs/real/sweep_seed/<tag>_s<seed>/`. `src/report_real.py` groups runs by the tag
  before `_s`, so the tag itself must not contain `_s`.
- **Report model = U-Net base 32, 4 levels, seed 0** (`outputs/real/sweep/u32l4`), chosen
  on three seeds: it varied least across seeds of the two configs re-trained. Seed 0 is used
  because it was trained before the seed comparison, not picked from it.
- **`.trc` format facts** (LeCroy WAVEDESC): block lengths are seven int32 at offsets 36–60,
  `WAVE_ARRAY_1` is the one at 60; `SPARSING_FACTOR` (int32 at 136) multiplies
  `HORIZ_INTERVAL`, because the header keeps the full-rate interval for sparse records.
  Not every shot's trace is in the archive — always filter by the `tar -tf` listing.
- **Archive handling:** the downloaded tar is untrusted — extract into a new empty folder
  with `--no-same-owner --no-same-permissions`, read YAML with `safe_load` only, run nothing
  from it.
- **Real data stays local.** `data/`, `outputs/real/` and `diagnostics/*_real_*` are
  git-ignored; the public repo gets code only, and docs carry no real results or run IDs.
  `diagnostics/make_replay_run.py` is tracked and has no default run: the run or the test
  type is always given on the command line.
- **Write-up numbers are macros.** Every real-data number in
  `writeup/src/vfe_peak_ml_writeup.tex` is a `\newcommand` generated into
  `writeup/plots/real/numbers.tex`, and the real tables are generated `.tex` rows read with
  `\csname @@input\endcsname` (plain `\input` inside a tabular breaks `\bottomrule`). The
  `.tex` source therefore holds no real results; `writeup/plots/real/` and `writeup/outputs/`
  are git-ignored.
- **Tester changes live on a local branch.** `ml-peak-review` in
  `~/Documents/vfe_peak_ml/lvr-tester`, uncommitted, not pushed anywhere. Onur's repository
  stays private; it goes to my private GitHub first and to Onur's only with his agreement.
  The launcher `run_lvr_tester.sh` sits outside his repo. Git holds no copy of the
  uncommitted files, so an edit to them is preceded by a dated `.orig` copy in the tester's
  backup folder.
- **`runner_python` falls back off Windows.** `MainWindow._runner_python` uses the configured
  interpreter on Windows or when it exists, else `sys.executable`; the DB-upload and sync
  calls go through it too.
- **Disagree = more than 0.02 ms** between the network and the finder for a landmark
  (`ML_TOL_MS` in `plot_panel.py`, the same flag as `finder_vs_ml`).
- **Review rules.** The operator chooses only where the two disagree, one choice per
  landmark (finder / ml / neither, stored as a candidate peak's time); agreed landmarks are saved as `agree` with
  the finder's value. `review.csv` columns: shot_index, vin_setting, landmark, finder_ms,
  ml_ms, choice, chosen_ms, operator, timestamp; written atomically on the first choice;
  resuming needs the saved finder and network times to match within 1e-3 ms. A reviewed
  `review.csv` is never overwritten by a rebuild.
- **Retraining is manual on the laptop GPU; the bench gets an ONNX export.** Network values
  go into the DB only after the unsigned steps are signed off and Onur agrees.
- **Two P0 definitions exist.** My labels: the peak just before A1 (`p0_before_a1`). The
  finder: `peak0.selection` in `configuration/base/measurement_base.yaml`, "nearest" or
  "tallest" in the window before A1; the P0 limits in `incoming_A.yaml` were derived from the
  finder's P0. Above 10 V the C+D bump splits in two and the more prominent hump changes from
  shot to shot, so the two definitions can differ there. Decided 2026-11-13: the model takes
  its P0 label from the finder's rule (step 15's output, step 17); the earlier dataset and
  models are kept beside it.
- **Tester safeguards are read-only.** Voltage and amplitude values and every safeguard in
  the tester stay untouched: the `hard:` limits and `voltages:` of
  `configuration/test_types/*.yaml`, the supply settings under `configuration/base/`, the
  forced fields in `lvr_tester/core/yaml_build.py`, `lvr_tester/runner/psu_panic.py`, and the
  finder thresholds in `measurement_base.yaml`.
- **Limits stay as they are.** Step 16 only describes the distribution and feeds suggestions;
  the windows in the tester's test types are not changed from here. Its population: the
  production A cards, one record per board (the latest confirmed `incoming_A` run), the
  per-voltage board mean stored in the record, voltage points without all four peaks in
  every shot left out.
- **Algorithm steps are unsigned.** No `docs/algorithm_*.md` exists yet; any deliverable
  names the unsigned steps (dataset build and P0 rule, run split, training, peak readout,
  synthetic merge generation, the review rule with its 0.10 A floor; since 2026-11-19 also the
  P0 window and background model, the pseudo-data generator, P0 finder v2 and its settings,
  the eye picks used as reference, the small A1–B2 model with snapped read-out).
- **Second exception to "no simulated data" (2026-11-19).** The P0 study trains on pseudo P0
  windows (step 33): the donor's real samples up to 2.4 ms before A1's edge and its real A1 rise,
  synthetic C/D humps and a randomised ripple in between. Pseudo scores rank methods on a known
  truth; real-shot scores are against the eye picks.
- **P0 windows are aligned on the stock A1 left edge (2026-11-19).** Bin 700 = `P1_start_ms`; the
  background is measured 4.4–2.4 ms before it; humps are searched from 2.6 ms before the edge up
  to the foot of A1's rise (first local minimum walking back from the edge). The stock edge sits
  about 1 A up the rise, not at its start. The edge is the finder table's value, rounded to 5 decimals
  in ms (`diagnostics/finder_all_shots.py:48`); a consumer that reads it elsewhere, such as the tester's
  `campaign_peaks.csv`, rounds it the same way before cutting (2026-11-21; Gotchas).
- **P01 is the earlier hump, P02 the later (2026-11-19).** Taken as the C and the D converter
  from the time order only; not measured.
- **Pseudo labels are visible apexes (2026-11-19).** The local maximum of the noise-free window
  nearest each hump centre; two humps on one maximum = merged, labelled once in the taller
  hump's channel; no maximum (a pause on a slope) = the hump centre; under 0.05 A = no label.
- **Eye picks are split (2026-11-19).** Sheets 1–6 tuned v2 (two settings changed once); sheets
  7–12 are the test. The picks are a first pass, not yet re-checked shot by shot.
- **v2 keeps the stock height cap (2026-11-19).** No v2 candidate, maximum or pause, may stand
  taller than `max_amplitude_fraction_of_first_peak` (0.50) x A1's amplitude. The first version
  without it is kept as `outputs/real/p0/v2nocap_*`, `net_ft_v2nocap/` and `scores_v2nocap.json`.
- **Two P0 documents (2026-11-19).** `writeup/outputs/p0_study_note.pdf` is the summary,
  `writeup/outputs/p0_study_report.pdf` the detailed report; both read generated macros
  (`writeup/plots/real/p0/numbers.tex`, `writeup/plots/real/p0/report/numbers_report.tex`).
- **One pull, one tree (2026-11-20).** A pull of new runs from EOS gets a tag (the first:
  `2026-11-20`). Its YAMLs go to `data/eos_<tag>/archive_yaml/results/`, never to `data/archive_yaml`:
  there, the six scripts that check the YAML shots against the old dataset (`shot_members`) would
  stop. Its traces join the old ones in `data/raw/results/`. Its dataset is built in
  `data/eos_<tag>/`, whose `raw` is a link to `../raw`, because `src/real_data.py` reads
  `<data_dir>/raw` and writes `<data_dir>/real_shots.npz`. Outputs go to `outputs/real/eos_<tag>/`,
  replay folders to `~/Documents/vfe_peak_ml/replay/burnin_<tag>/{a,b}/`. The tag `2026-11-20` is
  written into `diagnostics/new_runs_agreement.py`, `diagnostics/burnin_shift.py`,
  `diagnostics/new_runs_report.py` and `writeup/make_new_runs_report.py`; a new pull changes it there
  and in steps 44–55.
- **What a pull copies (2026-11-20).** incoming_A and burnin_A runs: YAML, log, plot, manifest and
  `trc/`. bench_check runs: the YAML only, in `data/eos_<tag>/bench_check_yaml/` (the reference
  pair's daily values, the burn-in control). Every trace is checked against the size and sha256 its
  run YAML records (`files.trc.files`).
- **Today's finder on a pull (2026-11-20).** The local tester checkout, as in steps 11 and 15. Runs
  recorded with a tester commit missing from the clone are accepted when step 48's card-peak check
  passes.
- **Networks on any dataset (2026-11-20).** `src/predict_runs.py` runs model a
  (`outputs/real/review/u32l4`, arg-max) or model b (`outputs/real/p14/u8_coarse`, snapped, with the P0
  network `outputs/real/p0/net_ft`) on every shot and writes step 22's prediction layout. Each network
  runs on the device in its `metrics.json`; `source` marks a model's training runs `in_sample`,
  held-out and new runs `val_model` or `hard_model` (the `split_runs` failure rule); `--closure` must
  reproduce the training-time answers on the old dataset (at least 0.999).
- **Model b's P0 (2026-11-20).** The P0 network gives two humps, P01 and P02. The P0 slot follows the
  stock `tallest` rule: heights on the 0.08 ms boxcar, a hump above 0.50 x the current at b's own A1
  apex is refused, then the taller hump with confidence >= 0.5 wins (fallbacks `highest_conf`,
  `over_cap`). A second reading, "P0 nearest hump", is the confident hump nearest to the other side's
  P0 (`diagnostics/p0_scores.py`). Model b's B1 heat map peaks below 0.5 on every shot, its own
  validation shots included; no confidence cut is applied.
- **Agreement on a pull (2026-11-20).** Within 0.02 and 0.1 ms, as a share of the shots where both
  sides answered; one-sided = the finder gave no answer (the networks always answer); no confidence
  cut. On a shot with fewer than four finder peaks the finder's peaks fill P1, P2, ... in time order,
  so its later columns hold other peaks.
- **Burn-in pairs (2026-11-20).** Production LVR5A cards (five-digit serial): latest confirmed
  incoming_A run against latest confirmed burnin_A run. Control: cards with two confirmed incoming_A
  runs, and cards with two burnin_A runs. Per voltage point, four sources: today's finder and both
  networks through the tester's own chain on the replay folders (`load_comparison` →
  `per_vin_from_points` → `verdict_from_per_vin`), and the archived `results.per_vin`. Spread = the
  larger of the two runs' sigma; a shift is flagged when |after − before| > spread.
- **Two reports per pull (2026-11-20).** `outputs/real/eos_<tag>/<tag>_new_runs_report.pdf` (page by
  page, `diagnostics/new_runs_report.py`) and `writeup/outputs/new_runs_report.pdf` (detailed, LaTeX).
  The detailed report's source holds no real result: numbers are macros in
  `writeup/plots/real/new_runs/numbers.tex` (letters only, digits spelled out; `\Box` is taken by
  amssymb, hence `\BoxName`), tables are generated rows, negative numbers are written `$-x$`.
- **A rule change keeps the old outputs (2026-11-20).** When the P0 slot got the height cap, the
  uncapped outputs were renamed `*_nocap` (model b's predictions, the step 50 and 51 tables, `burnin/`,
  model b's replay folders, the summary PDF) and kept as the baseline; `writeup/make_new_runs_report.py`
  reads them for the before/after of the cap. The tester check of 2026-11-21 run before the edge rounding
  is kept the same way, as `outputs/real/eos_2026-11-20/tester_model_b_check_unrounded.{json,log}`.
- **Model b inside the tester GUI (2026-11-21).** `lvr_tester/ml/model_b.py` on `ml-peak-review` imports
  this project's `src/` and reads both model folders from the checkout named by `$VFE_PEAK_ML_DIR`
  (default `~/Documents/vfe_peak_ml/vfe-peak-ml`); nothing is copied into the tester. Laptop only: the
  bench has no checkout and its GUI is unchanged. After model b is retrained, step 57 is rerun before
  the GUI's answers are trusted.
- **Stored answers win (2026-11-21).** A folder with `ml_peaks.csv` shows and reviews its stored answers,
  as before; model b runs in the GUI only where a folder stores none (a live run, or a replay folder built
  with `make_replay_run.py --no-ml`). A `review.csv` answered against stored answers is never rewritten
  against model b's.
- **Label names unique across reports (2026-11-21).** Step 58 takes the reports in unchanged, so two
  reports must not share a `\label` name; the labels of a new report carry its own prefix (`fig:nr-…`,
  `tab:nr-…` in the new-runs report).
- **Detect first, flag separately (2026-11-23).** `lvr_tester/ml/peak_model.py` always returns all four
  detected card peaks (`A1..B2`) without erasing them to `None`; proximity/ordering checks (`MIN_GAP_MS = 0.05 ms`)
  emit explicit `guard_flags` (`<pair>_reversed`, `<pair>_gap<0.05ms`, `p0_window_out_of_bounds`). `point_ml.py`
  passes all four detected peaks straight to `measure.measure_at(...)` (so `lvr_scope`'s own hard limit flags
  overlapping peaks) and logs `ml_guard_flags` and `finder_guard_flags` in separate columns of `ml/ml_peaks.csv`,
  preserving closely spaced post-burn-in shots for burn-in studies instead of censoring them.
- **Localized B1 / Tower-1 amplitude scaling augmentation (2026-11-23).** `lvr_tester/ml/train/nets.py`
  scales excess above the local valley floor with cosine tapers (B1 `U(0.35, 1.15)` at `p = 0.5`; Tower 1
  `U(0.60, 1.15)` at `p = 0.25`) inside `augment()`, preserving peak bin labels while generalizing to short
  post-burn-in B1 pulses (like `00905 LVR5A-01195`).
- **v1.2 blind holdout & lxplus GPU stack (2026-11-23).** Retraining uses `lxplus-gpu.cern.ch` (Tesla T4)
  with `/cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh`, EOS checkout
  `/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261122`, and fresh workdir
  `/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m7_v1_2`. Short burn-in runs
  `{00876, 00882, 00905, 00920}` and validation gate runs `00933..00936` stay strictly held out of training.
- **Slide versioning & numbering (2026-11-23).** Standalone Metropolis decks carry the shipped model version
  in filename, title, and footer (`talk/src/lvr_peak_ml_v1_2_slides.tex` → `talk/outputs/lvr_peak_ml_v1_2_slides.pdf`),
  keep Metropolis's stock fraction footline (`1/29`–`29/29`), and retain explicit `(v1.1)` / `(v1)` provenance
  labels on any figure or table evaluated under earlier weights.
- **Two-part talk conventions (2026-11-24).** In `talk/src/burnin_and_improvements_werner_onur.tex`
  (compiled as `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`, author-only title slide, no recipient names
  in filename or title): Part 1 stays 100% ML-free (raw waveforms + stock finder only); peaks are always named
  `A1`, `B1`, `A2`, `B2`, `P0` rather than `Tower 1` / `Tower 2`; every plotted `P01`/`P02` marker is filtered by
  `conf >= 0.5`; Part 2 opens with a single slide showing `bump.png` (raw waveform + overlaid background model +
  residual) while full architecture/training/CR ripple details go in Backup; single-threaded BLAS
  (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) is faster than multi-threaded for small 1-D U-Net
  CPU inference (`7.2 ms/shot` vs `17.1 ms/shot`).
- **Next P0 retrain item (2026-11-24).** Include real merged/single-hump P0 shots in real P0 fine-tuning
  (`lvr_tester/ml/train/nets.py:322`, currently filtered to real two-hump shots only) to suppress residual
  low-confidence `P02` responses (`0.33–0.58`) on `A1`'s rising edge.
- **Voltage-aware Peak Model v2.0 (`I + Vin`, `format_version: 2`, 2026-11-25).** Scope channel `C1` (`Vin`,
  synchronized sample-for-sample with `C4` `Input_current`; plateau `Vin(t) ≈ V_set - R_eff * I(t)`,
  `R_eff ≈ 0.45–0.50 Ω`, `corr = -0.97..-0.98`) feeds both networks as 3-channel inputs: Card U-Net takes
  `[I_norm, Vin/12V, clip(diff(Vin_coarse)/0.15V, -5, 5)]` (`card_features()`), P0 U-Net takes
  `[I_win, Vin/12V, clip((Vin - med_bg)/0.25V, -4, 4)]` (`p0_features()`). `PeakModel.__call__(t, y, vin=...)`
  requires `vin` for `format_version >= 2` while keeping v1.x single-channel models backwards-compatible.
  Zero edits to `vendor/lvr_scope/`.
- **Explicit card absence threshold & physics negative synthesis (`conf_min = 0.50`, 2026-11-25).** In
  `lvr_tester/ml/peak_model.py`, `card_net["conf_min"] = 0.50` returns `None` + `<peak>_missing` in `guard_flags`
  when a card channel's max sigmoid confidence falls below `0.50` (skipping P0 with `p0_rule = "no_a1"` when
  `A1 is None`), while `card_guard_flags` skips `None`/`NaN` entries and still preserves all four peaks on tight
  post-burn-in shots. `nets.py:augment_vin` synthesizes 15% absent-Tower-1 shots (500 V/s `Vin` ramp, removing
  quiescent Tower-1 current `I_q1` and lifting `Vin` on Tower 2 by `+R_eff * I_q1`, `A1/B1 = NaN`) + 4%
  all-absent shots (`A1..B2 = NaN`) + coherent `I`/`Vin` localized B1 & Tower-1 scaling; `pseudo.py` generates
  Ohm's-law-coupled `Vin` windows (`dv[460:] = donor_v - r_eff * (x_pseudo - x_donor)`, `r_eff ~ U[0.35, 0.55]`).
- **Fast incremental v2.0 dataset & blind holdouts (2026-11-25).** `diagnostics/build_v20_dataset_lxplus.py`
  reuses the 8,684 labels from `m7_v1_2/shots.npz` (attaching binned `C1` `Vin` in parallel) and runs
  `shots.build` only on new runs `00937..01091` (workdir `outputs/real/m8_v2_0`, EOS code checkout
  `lvr-tester_20261124`). Strictly held out blind: `{00876, 00882, 00905, 00920}`, `00933..00936`, and
  Nov 24 `01092..01095`.
- **Relative inter-peak shift analysis (`Vin`-independent, 2026-11-25).** Pairwise apex intervals `t_j - t_i`
  (`A1→B1`, `A1→A2`, `A2→B2`, `B1→B2`, `P0(1/2)→{A1,B1,A2,B2}`, `P01→P02`, `B1→A2`) cancel `vin_cross` and
  trigger offset identically: Part 1 evaluates them strictly from Stock Finder (`diagnostics/plot_finder_relative_shifts.py`,
  `n=53` pairs + `494` fresh cards through Nov 24) and Part 2 from ML v2.0/v2.1 (`diagnostics/plot_v20_relative_and_burnin.py`,
  `diagnostics/plot_v21_relative_and_burnin.py`, `56/56` pairs + `496` fresh / `552` complete EOS cards).
- **RL-coupled 4-channel P0 Peak Model `v2.1` (`I + Vin`, 2026-11-25).** Across 140 synchronized `C1`/`C4` `.trc` pairs
  (`max|Δt0| = 0.004 µs`), the bench supply follows $V_{\mathrm{in}}(t) = V_{\mathrm{src}}(t) - R_{\mathrm{eff}} I(t) -
  L_{\mathrm{eff}}\,\mathrm{d}I/\mathrm{d}t$ ($R_{\mathrm{eff}} = 0.433\,\Omega$, $L_{\mathrm{eff}} = 27.4\,\mu\text{H}$,
  $\tau = 63.3\,\mu\text{s}$, $R^2 = 0.993$ at B1; $L_{\mathrm{eff}} = 25.0\,\mu\text{H}$ in P0) and the 1.46 kHz
  switching ripple sits in quadrature ($\sim 90^\circ$, $|Z| \approx 0.28\,\Omega$), giving `Vin` 2–4× higher hump-to-ripple
  SNR than `I`. `peak_model.py:p0_features()` supports `in_channels in (1, 3, 4)` (backwards-compatible with `v1.x`/`v2.0`):
  for 4 channels it outputs `[I_win, Vin/12V, LPF_{tau=6.5}(-HPF_{81}(Vin))/0.15V, (-diff2(smooth5(Vin)) - med_CR)/0.05V]`
  (causal steady-state `scipy.signal.lfilter`); `pseudo.py` adds `-l_eff * d(smooth5(di))/dt` (`l_eff ~ U[18, 32] µH`)
  alongside `-r_eff * di`; `nets.py` applies `±15%` box-impedance gain jitter on `ch2:4`; workdir `outputs/real/m9_v2_1/`.
- **`v2.1` deliverable continuity & Part 2 heading (2026-11-25).** Standalone `writeup/outputs/lvr_peak_ml_v2_1_report.pdf`
  and `talk/outputs/lvr_peak_ml_v2_1_slides.pdf` are built alongside untouched `v1.1`/`v1.2` deliverables (never overwriting
  them), and `outputs/real/m9_v2_1/` sits alongside untouched `m8_v2_0/`. In `talk/src/burnin_and_improvements_werner_onur.tex`
  (`talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`), Part 1 remains 100% ML-free and Part 2 carries the title
  `A new ML-based Peak-Finding Algorithm`.
- **Run folders and the hump confidence cut (2026-11-28).** A re-run of the `v2.2` chain writes into its own folder
  `outputs/real/m9_v2_2/run_<date>[_<variant>]/`: scoring with `--out <folder>/eval`, `ml_validate.py` reports into
  `<folder>/validate`, the plot scripts with `--run-dir <folder>` (`burnin/`, `plots/`, tables), logs into
  `<folder>/logs`. The 25 Nov files in `outputs/real/m9_v2_2/` and `talk/plots/`, which the decks use, stay untouched.
  `--min-hump-confidence` (`score_v20_on_eos.py`, `plot_v22_relative_and_burnin.py`, `plot_v22_test_sets.py`) counts a
  P01/P02 hump only at model confidence ≥ the value: default 0 = no cut, as on 25 Nov; 0.5 = the model's own P0 rule
  (`conf_min`), folder suffix `_min_hump_confidence_0p5`.
- **No dip rule (2026-12-02).** A P0 hump needs no minimum rise above the lowest point between it and the other hump,
  in the labels or in the v2.4 read-out; both stay as they are. Step 115: four of my 100 clear eye picks that saw two
  humps lie below a dip fraction of 0.05 (lowest 0.022), as low as the 9 V shelf that started the question (run 00491,
  shot 0: 0.036), and the histogram of the dip fractions has no valley, so no cut drops the shelves without dropping
  humps I see.
- **The card holds the candidate's chain (2026-12-02).** `RUNBOOK_vfe_peak_ml.md` carries only the steps that
  rebuild and check today's candidate, each as the whole block it had on the card. For `v2.4-merged`: steps 1
  (environment), 70 (m8 dataset, P0 labels, card network and anchor; on lxplus), 86 (pseudo P0 windows), 87 (P0
  pre-training and fine-tuning, seed 1), 95 (export with `--hump-state`) and 96 (check on T1 and the eye picks).
  Every other step keeps its command in its stage file. The card changes when the candidate does; release gates join
  it once they have run with the candidate (step 91 ran with v2.3).
- **Ripple-shape score references and `ripple_reference_key` (2026-12-02).** Both `ripple_shape_score` (5-ch, steps
  118–119) and `all_inputs` (6-ch, steps 114, 116–117) — listed in `peak_model.P0_INPUTS_WITH_RIPPLE_SHAPE_SCORE`
  (`lvr_tester/ml/peak_model.py:228`) — require a per-shot `ripple_reference_key` (`"{9V,10V,11V,12V}|{before,after}"`,
  built from `ripple_reference.json` via `ripple_shape.reference_keys(...)`, helper in
  `diagnostics/validate_v24_hump_state.py:85`). The 8 references are fitted on m8 training windows only (410 `before` +
  35 `after` runs; 5 trimming rounds at `chi2.ppf(0.975, 3)`, Mahalanobis distance capped at `10.0`).
- **Private Google Doc & Slides structure and verification protocol (2026-12-02, updated 2026-12-03).** The private
  Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`, 9 tabs: `t.0` Tab 1 report, `t.s2z0078fs0km` Tab 2 20%
  6-model audit, `t.n8mufxadfja8` Tab 3 ripple-shape, `t.k72t4l728sy5` Tab 4 retests & dip rule, `t.wjw1v2x1f5mp` Tab 5
  all hollow-marker waveforms, `t.wf7g3n7e5u7` Tab 6 burn-in shifts, RC capacitance & forward model [`8T / 3 eqs / 28F`],
  `t.oem4ehmb79v5` Tab 7 `20×` burn-in extrapolation [`2T / 2 eqs / 6F`], `t.s0lql8mpjbdt` Tab 8 refined forward model,
  superposition & references [`5T / 3 eqs / 10F`], `t.fgttkdqso1dd` Tab 9 literature review & extrapolation tests
  [`6T / 2 eqs / 6F`, strict 3-part `Literature Review → Extrapolation & Equations → Plots` order + plain-English term
  definitions in Section 1]) and private Google Slides deck (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`, 22 slides,
  Appendix `slide_1796126057200485540_264` kept last as `21/21`) stay private with no sharing changes. Every Doc write
  passes `--tab <TAB_ID>` (plus `--index $((endIndex - 1))` for surgical end-of-tab appends), saves full pre/post JSON
  snapshots, AST-diffs untouched tabs/slides (separating signed `contentUri`/`contentUrl` rotations), verifies every
  live table row/caption/equation card/image width (`468 pt`), runs clean-text + zero-raw-LaTeX + zero-tofu
  (`TOFU_GLYPH_RE` in `scratch/gdoc_math_clean.py`) audits (first-person singular, zero internal paths/scripts/forbidden
  tokens), and visually inspects exported PNG/PDF previews.
- **Burn-in shift references and `ASSUMED` enable-RC / thermal-profile parameters (2026-12-02).** Because 15-day
  bench checks (`bench_15d`, steps 125–128) show that the fixed Tower-2 card `LVR5B-0001` drifts earlier in raw scope
  time (`A2 −0.089 ms`, `B2 −0.128 ms`, `B2 − A2 −0.033 ms`) while bench Tower-1 stays near zero (`+0.020 /
  +0.009 ms`), every burn-in summary reports both `mid = (A2 + B2)/2` and raw scope time `none` side-by-side alongside
  the reference-free intra-card gap `B1 − A1`. Without an enable-circuit schematic or burn-in oven log, every circuit
  constant (`r`, `δ`, `R_k`, charging start `t_0`) and thermal/aging constant (`T(t) ≤ 80 °C`, `E_a`, `t_0`, `m`) is
  explicitly labeled `ASSUMED`.
- **Extrapolation model roles & descriptive math notation across Tabs 6–9 (2026-12-03).** Based on the Class-II MLCC
  literature (aging: Plessner 1956; Schulze & Ogino 1988; DC-bias drift: Tsurumi et al. 2005/2008, Vishay X7R white
  paper; other power laws, shown only to rule them out: Prokopowicz & Vaskas 1969; JEDEC JEP122; Vishay Doc. 28809),
  smooth-`T(t)` Arrhenius
  logarithmic aging `ln(1 + t_eq/t_{0,eq})` (with room-temperature shelf age `t_pre` mapped onto the `80 °C` Arrhenius
  clock via `AF(80 °C / 25 °C)`) is the nominal 1-point extrapolation model, `1×`-anchored KWW stretched-exponential
  relaxation `S_∞[1 − (1 − 1/S_∞)^(M^β)]` maps the powered DC-bias / finite-saturation envelope (`S_∞ → ∞, β = 0.5`
  recovers `N^0.5`), and `N^0.5` is kept as an uncalibrated `ASSUMED` worst-case reference — the upper limit of the
  `β = 0.5` KWW family only, not a general bound (a log law exceeds it at `20×` for shelf age `≥ 105.2 d` at
  `E_a = 0.7 eV`; code key stays `power_ceiling`) — pending a `2×`/`3×`
  paired test (`n = 2–6` cards at `2×` reach `5σ` across major models; `1` sacrificial card at `150 °C` de-aging gives
  `15.0σ–18.8σ`). All 10 locally compiled `300 dpi` `pdflatex` equation cards (8 on Tabs 6–8 + 2 on Tab 9), the 5-page
  standalone spec PDF (`outputs/real/m17_burnin_rc/equations/waveform_morphing_math_spec.pdf`), and Tabs 6–9 prose and
  tables use aligned self-describing variable names (`V_en`, `τ_conv`, `M_burn`, `t_cut,0..3`, `ρ_{L/C}`, `κ_bias`,
  `t_pre`, `S_∞`, etc.) with inline `Symbols:` keys and explicit `ASSUMED` tags.
- **Citation policy for burn-in equations (2026-12-03, steps 140–142).** A reference is attached only to a term the
  source states directly (log-t aging: Plessner 1956, Schulze & Ogino 1988; leave-one-out: Stone 1974; current
  superposition: Kirchhoff 1845; time warping: Ramsay & Li 1998, Kneip & Gasser 1992). Everything else is written
  `ASSUMED` or `form borrowed by analogy from X`: the single-`E_a` Arrhenius clock (`E_a = 0.7 eV` is a
  semiconductor-IC default from JEDEC practice, not an MLCC value), clock origin at burn-in start, `t_0 = 1 h`, the
  `N(cycles)^0.5` path (Coffin 1954 / Manson 1953 are metal and solder fatigue-life laws, used by analogy only),
  proportional drift scaling, and the optional width rescaling. The Teverovsky / NASA NEPP paper is a crack-screening
  study (cracks change capacitance and DF only slightly) and is not cited as aging literature. Equation cards, the
  `References (Eq. N)` lines under them, and the Tab 4 bibliography `[18]`–`[27]` follow the same rule. For aging
  `E_a` the only direct BaTiO₃ value is Mason 1955 (`≈ 0.82 eV`, two temperatures); the `0.4–1.1 eV` spread is a
  review range (Vorotiahin et al. 2020); no `E_a` is published for X7R DC-bias drift as far as I found. A verbatim
  quote must match the opened source text character for character; trims are marked (`[H]igh`, `...`, `[sic]`),
  tables are reported outside the quote marks, and the attribution names the document the text was read in. The
  DC-bias two-stage picture is cited to Tsurumi et al. (2005, 2008) only; Genenko et al. (2015) is cited only for
  ferroelectric (PZT/BNT/KNN) aging and fatigue mechanisms.
- **m18 trainings on the CERN GPU pool (2026-12-04, steps 146, 149).** Stage 2 models train on the laptop's RTX 4070
  by default; when the laptop must be free, as an HTCondor job from lxplus: `request_gpus = 1` with
  `GPUs_Capability >= 8.0` (A100 / H100 / H200), 8 CPUs, 24 GB, `workday`, torch from the CVMFS LCG_110_cuda view.
  The code goes to `~/private/m18_spice8_gen/train/src` with md5 compared on both sides (a mismatch stops the run);
  the shards come from EOS by `xrdcp` into the job scratch area, the model folder goes back to EOS. One job file pair
  per training; earlier pairs stay as the record.
- **Scoring an m18 model (2026-12-04, steps 147–148).** A model copied from EOS is checked by md5 on both sides, then
  scored with `diagnostics/m18_score.py`, `m18_c2d2_audit.py` and `m18_error_anatomy.py` under the same tag; the
  anatomy must reproduce the scored shares before its numbers are read. The win rule stays as fixed in step 145.
- **The finder stays default in the tester (2026-12-08 to 12-10, steps 151–160).** The new finder never changes the
  finder's results, P0 rows or verdicts, and CONFIRM is never locked; it is switched by `bench.yaml`
  `peak_model.mode` (`"off"` loads nothing; `"shadow"` asks the model only once the review opens at FINISHED), and a
  missing or altered network file (sha256 checked) gives finder only with one log line. Network files stay outside
  git (`internal/peak_ensemble_pair/`); the specification with their sha256 is in the repository. The code stays
  Windows-safe (the bench PC runs Windows).
- **The review rule (2026-12-10, step 160).** Predictions are every hump either network names; the finder's peak 0
  within 0.2 ms of one of them is answered automatically; otherwise the operator picks blind between the closest
  prediction and the finder's peak 0, or "None of these". The answer is recorded in `review.csv` only.
- **Rules are measured before they are chosen (steps 152–153).** A change to the hump rules is first scored on the
  2,562-shot benchmark (T1 labels, my eye picks, sure T4 shots) and the shots it changes are drawn; it goes into the
  tester only after that, and the tester is then re-scored end to end with its own `PeakEnsemble`.
- **Merge requests (2026-12-09, steps 156–157).** One commit per merge request, authored smahata
  <santanu.mahata@cern.ch>, no trailers, cut from GitLab main; judged by "no new test failure against main". Branches
  go by git bundle (md5 on both sides) to the lxplus clone and are pushed to my fork `smahata/lvr-tester` with a lease,
  after my go; never to `origin`. A change to an open MR is an amend of its one commit, not a new MR. Work branches
  before an MR go only to my private GitHub repository `santanumahata/lvr-tester`.
- **Limits (2026-12-09, steps 155–156).** Proposed windows come from Onur's stock rule on all runs in his EOS results
  folder, with p0.5 / p99.5 edges; burn-in effects are judged within one tester version; plots use a linear y axis;
  the limits MR changes only `burnin_A` values (card A after burn-in), not the derivation code.
