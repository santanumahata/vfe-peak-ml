# VFE-board QC peak finding (ML) — Runbook (detail)

**Last updated:** 2026-12-01
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.
**Where it runs:** this machine, `$ENV` micromamba env, NVIDIA RTX 4070 Laptop GPU (8 GB).
Every command runs from the repository root (`python -m src...` imports the repo's packages).
Working copy: `~/Documents/vfe_peak_ml/vfe-peak-ml` — a clone of the repo with the local,
git-ignored `data/`, `outputs/`, `writeup/plots/real/`, `writeup/outputs/` and real
diagnostics PNGs copied in.

## Overview

Replaces the hard-coded peak finder of the LVR board tester. Each 4-peak test shot is an
input-current trace (scope channel C4) with five landmarks: P0 the peak just before A1,
then P1–P4 = A1, B1, A2, B2. Steps 2–9 work on the tester's archive of `.trc` traces and
result YAMLs: the finder's own output on each shot is the training label for P1–P4, P0
comes from a rule; a 1D heat-map network is trained and scored split by run, compared with
the finder in a PDF, and written up in a LaTeX note. Steps 10–14 put the network next to the
tester's own finder: re-run today's finder on the held-out shots, run the tester GUI on this
laptop, and replay an archived run in the GUI with the finder's and the network's peaks side
by side and a per-peak review that records which one is right. Step 15 runs today's finder
on every shot of the dataset (the label source for the next model); step 16 compares the
tester's current limits with the distribution over the production cards.

Real data and everything derived from it stays local and git-ignored; the public repo
carries code only.

Steps 17–21 retrain on the finder's own P0 and on synthetic merged peaks, compare that
model with today's finder and show every held-out shot of one test type in the tester GUI.

Steps 22–24 prepare my own review as the label source: today's finder against an
out-of-sample network answer on every shot, the disputed shots in the GUI ordered by the size
of the difference, and the figure behind the candidate-peak rule the review uses.

Steps 25–31 finish the review and use it: the disputes that hold no decision are found and
answered automatically, the rest by a written rule; the answers become labels, the network is
retrained on them and scored with the finder against the corrected reference, the shots that
held a decision get their own GUI folder, and a note for my guide is built.

Steps 32–43 study the C+D bump (P0) in front of A1: the background of a window aligned on A1's
left edge (the switching ripple), pseudo windows with two synthetic converter humps on real
donors, a second rule-based P0 finder (v2), the stock P0 re-run on the windows, blind eye picks
on held-out shots, a P0 network trained on pseudo windows and fine-tuned with v2's labels,
scores against pseudo truth and against the eye picks, a small A1–B2 network, a short note and a
detailed report.

Steps 44–55 take a pull of new runs from EOS through the existing chain: list the runs after the
last local one and copy the incoming_A and burnin_A runs, build their dataset, run today's finder,
the finder's P0 relabel and both networks (model a, the review-label U-Net; model b, the P0-study
pair) on every shot, compare them landmark by landmark, pair each card's incoming_A run with its
burnin_A run and measure the change with the tester's own point summary, and write a summary PDF
and a detailed report.

Steps 56–58 run model b inside the tester GUI on this laptop, check its answers against
`src/predict_runs.py` on every new shot and on the GUI's own inputs, and take my four reports into one.

Steps 59–62 decouple peak detection from post-detection guard flags in `lvr-tester-mlpm`, add localized
B1/Tower-1 amplitude scaling to Card U-Net augmentation, retrain Peak Model v1.2 on `lxplus-gpu.cern.ch`
across 432 EOS runs (`00449..00932`, holding out short and gate runs), validate blind on `00933..00936`
and `00905`/`00882`/`00920`/`00876`, ship v1.2 into `lvr-tester-mlpm`, and build the 30-page v1.2 slide deck.

Steps 63–67 build the two-part burn-in and ML peak-finding presentation (`talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`,
39 pages): ML-free Part 1 figures (stock-finder 10 V histograms and discrete-day date trend), `conf >= 0.5` filtered
discrepancy waveforms plus a 99-panel Backup gallery, headless v1.2 Operator GUI captures on run `00729`, and a live
CPU inference benchmark comparing Peak Model v1.2 against the stock finder.

Steps 68–74 pull the Nov 23–24 EOS runs (`00937..01095`, 153 `incoming_A` + 2 `bench_check`), upgrade `lvr-tester-mlpm`
to voltage-aware Peak Model v2.0 (`I + Vin`, 3-channel Card & P0 U-Nets, Ohm's-law-coupled pseudo windows, physics
absent-Tower-1 & all-absent synthesis, and `conf_min = 0.50` card absence detection fixing blind `00876 LVR5A-00267`
20/20), train and validate across 583 runs / 11,704 shots on LXPLUS Tesla T4 GPU (`LCG_110_cuda`), score all 553
confirmed EOS runs (`00449..01095`), generate `Vin`-free pairwise relative-shift plots for Part 1 (Stock Finder, ML-free)
and Part 2 (ML v2.0), and compile/verify the 46-page presentation `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`.

Steps 75–78 diagnose the 10–12 V ramp-clipping saturation in `v2.0`'s P0 voltage channel, measure the exact RL bench
impedance ($R_{\mathrm{eff}} = 0.433\,\Omega$, $L_{\mathrm{eff}} = 27.4\,\mu\text{H}$, $\tau = 63.3\,\mu\text{s}$,
$R^2 = 0.993$) and quadrature ripple suppression (2–4× cleaner hump/ripple SNR in `Vin`), upgrade Stage-2 P0 U-Net to
4-channel RL-coupled Peak Model `v2.1` (`I`, `Vin/12`, causal RL-aligned high-pass `Vin` sag, `-dVin/dt`) with R+L
pseudo windows, retrain/export locally on RTX 4070 (`seed=1`, 16+6 epochs, exact closure 0/2,392 differ), verify dual
blind EOS gates (`00933..00936` P0 `100% <= 0.1 ms`, `p99 0.062 ms`; `01092..01095` pass; `00876` 20/20 clean), re-score
all 553 EOS runs, update the presentation to 47 pages (`burnin_and_ml_peak_finding_santanu.pdf`), and build the
standalone technical report `writeup/outputs/lvr_peak_ml_v2_1_report.pdf`.

Step 79 finds that the P0 fine-tune of `v2.1` drops every one-hump window, fine-tunes with them included and exports
the candidate `v2.2-onehump`.

Steps 80–85 run `v2.2-onehump` from a fresh lxplus clone of Onur's tester (my 33 changed files on top) on every shot of
all 820 confirmed A runs on EOS and on the release-gate test sets T2–T4, T4 being the 267 new A runs of 25–27 November;
count P01/P02 only at hump confidence ≥ 0.5 and set every burn-in number that uses them side by side without and with
that cut; and build the 8-page report `writeup/outputs/lvr_peak_ml_v2_2_report.pdf` for Onur and Werner.

Steps 86–93 move a lone pseudo label to P01, train and gate the `v2.3-lonehump` candidate, check it by eye on 60 T4
shots and report it against the stock finder on T4. Steps 94–97 add the hump-state read-out `v2.4-merged` (P01 =
converter C, P02 = converter D of card A, named only when both humps pass the labels' size tests, else "P01 and P02
merged" with a review flag), export it with v2.3's weights, score it against v2.3 and trace its unflagged losses to the
P0 network. Decided 2026-12-01: `v2.4-merged` is the candidate; v2.2 stays shipped. Step 98 makes the plot panel and
`ml/ml_peaks.csv` show the merged hump and, on review shots, both network humps.

Steps 99–102 retest a background-subtracted current as the P0 network's input: the current above the labels' fitted
background in place of today's current above one median of the quiet stretch, or beside it as a fifth channel. Three
inputs × seeds 1–3 are trained on the laptop (the interactive lxplus-gpu T4 ran 30–50× slower and was stopped),
exported with the v2.4 read-out and scored against a win rule fixed before training: no input beats today's, which
stays.

Steps 103–105 diagnose the 15.0 ms P01 bump at 10–12 V (fitted background on 9 shots, RC/slip test on 14 shots, and
clock test against A1's edge across all 2,392 T1 shots): P01 stays at a fixed scope time at every voltage including
9 V (no ripple), so the bump is converter C and the rule labels stand. Steps 106–109 package the self-contained
2026-12-01 study into a 12-page LaTeX report, a 16-slide Beamer talk, a private Google Doc (Tab 1 with 14 sections
including the 15.0 ms clock-lock section and a 1% = 24-shot `Vin`-overlaid random audit, plus Tab 2 with a 10% =
240-shot, 40-figure multi-model `Vin`-overlaid audit), and a 17-slide Google Slides deck.

Steps 110–113 (2026-12-02) retrain the P0 network of today's input on all runs so far: the 466 T1 training runs plus
the T4 runs of 25–27 Nov (runs of the T4 eye-check shots and runs with a dropped shot left out), 13,592 training
shots in 680 runs in place of 9,312 in 466; the 117 T1 validation runs stay as they were. Today's code first gives
back the T1 dataset, its labels and its anchors bit for bit. Three seeds trained on the laptop are scored against
the win rule fixed before training: better on the T1 two-hump and one-hump labels, two clear eye picks worse on
average, so the all-runs network does not win and today's network stays. The ripple-shape retest of the same day
is not yet written up in this runbook.

Steps 114–115 (2026-12-02) follow two requests of the day. Step 114 adds `background_input` `all_inputs` to the
tester: one P0 input with every input tested so far (today's four channels, the current above the labels' fitted
background, the ripple-shape score), with its tests; steps 116–117 train and score it. Step 115
asks whether a hump needs a minimum rise above the lowest point between it and the other hump, relative to its
height above the floor, after v2.4 named P02 on a nearly flat shelf (run 00491, shot 0, 9 V: dip fraction 0.036).
Four of my 100 clear eye picks that saw two humps lie below 0.05 (lowest 0.022) and the histogram has no valley, so
no cut drops the shelves without dropping humps I see: no dip rule, and the labels and the read-out stay.

Steps 116–117 (2026-12-02) train the six-channel P0 network on the m8 T1 training runs with step 101's recipe
(seeds 1–3, the m13 ripple reference) and score it with step 102's measures and win rule, fixed before training,
against step 101's cr_median seeds: A −0.52, B −1.26, C +2.93 points, so it does not win and v2.4 stays the
candidate. The same day the card was cut to the chain that rebuilds and checks v2.4 (Conventions).

## Steps

The commands and the expected output of each step are in twenty-one files:

- Steps 1–9, archive, dataset, training, report: `RUNBOOK_vfe_peak_ml-DETAIL-steps-01-09.md`
- Steps 10–16, tester, finder comparison, replay, limits: `RUNBOOK_vfe_peak_ml-DETAIL-steps-10-16.md`
- Steps 17–24, relabelling, merged peaks, review: `RUNBOOK_vfe_peak_ml-DETAIL-steps-17-24.md`
- Steps 25–31, review answers, retraining, review note: `RUNBOOK_vfe_peak_ml-DETAIL-steps-25-31.md`
- Steps 32–43, P0 study (ripple, two humps, pseudo data, v2, eye picks), small A1–B2 model, note and
  detailed report: `RUNBOOK_vfe_peak_ml-DETAIL-steps-32-43.md`
- Steps 44–55, a pull of new runs from EOS (listing, copy, dataset, finder, both networks on every
  shot, agreement, before vs after burn-in, two reports): `RUNBOOK_vfe_peak_ml-DETAIL-steps-44-55.md`
- Steps 56–58, model b inside the tester GUI, its check against `src/predict_runs.py`, one report with
  everything: `RUNBOOK_vfe_peak_ml-DETAIL-steps-56-58.md`
- Steps 59–62, decoupled guard flags, B1-augmented v1.2 lxplus GPU retrain, blind short-run validation,
  shipping v1.2, and v1.2 Metropolis slides: `RUNBOOK_vfe_peak_ml-DETAIL-steps-59-62.md`
- Steps 63–67, ML-free Part 1 burn-in plots, 99-panel discrepancy gallery, headless v1.2 GUI capture,
  CPU inference benchmark, and `burnin_and_ml_peak_finding_santanu.pdf`: `RUNBOOK_vfe_peak_ml-DETAIL-steps-63-67.md`
- Steps 68–74, Nov 23–24 EOS pull, voltage-aware Peak Model v2.0 (`I + Vin`) & `LVR5A-00267` fix on
  LXPLUS GPU, full 553-run EOS scoring, Part 1 & Part 2 relative-shift plots, and 46-page talk PDF:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-68-74.md`
- Steps 75–78, RL-coupled 4-channel P0 Peak Model v2.1 (`I + Vin` + R+L pseudo physics), RTX 4070 retrain
  & closure, blind EOS gates & 553-run re-scoring, 47-page talk deck, and standalone v2.1 technical report:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-75-78.md`
- Step 79, one-hump windows in the P0 fine-tune (`v2.2-onehump` candidate): `RUNBOOK_vfe_peak_ml-DETAIL-steps-79.md`
- Steps 80–85, `v2.2-onehump` on the newest runs from a fresh lxplus clone (tests, all-shot scoring, release gates
  T2–T4 with T4 in 12 chunks), figures and tables per run folder, the P01/P02 hump confidence cut, and the 8-page
  report: `RUNBOOK_vfe_peak_ml-DETAIL-steps-80-85.md`
- Steps 86–93, the `v2.3-lonehump` candidate (lone pseudo label in P01), its control and seeds, T1 validation, release
  gates T2–T4 with per-shot tables, my eye check on 60 T4 shots, and the 17-page report against the stock finder:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-86-93.md`
- Steps 94–98, the `v2.4-merged` hump-state read-out (P01/P02 named only when both humps pass the labels' size tests,
  else merged with a review flag), its export with v2.3's weights, its evaluation against v2.3, why 25 two-hump
  labels lose a hump without a flag, and the merged hump on the plot panel and in `ml/ml_peaks.csv`:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-94-98.md`
- Steps 99–102, the background-input retest of the P0 network (`background_input`: `cr_median`, `fitted_subtracted`,
  `fitted_extra_channel`), the lxplus copy `lvr-tester_20261201` and the stopped T4 trainings, three inputs × seeds 1–3
  on the laptop with their exports, and the scoring against a win rule fixed before training:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-99-102.md`
- Steps 103–105, the P01 hump at 15.0 ms at 10–12 V, background or converter C: the label rule's fitted
  background on 9 shots, an RC and slip test of the background pulses, and a clock test of every T1 label
  against A1's edge: `RUNBOOK_vfe_peak_ml-DETAIL-steps-103-105.md`
- Steps 106–109, the self-contained 2026-12-01 P0-model study deliverables: 7 core figures and TikZ diagrams, 12-page
  LaTeX report and 16-slide Beamer talk, private Google Doc (Tab 1 + Section 14 clock-lock + Section 13 1% audit with
  `Vin`) and 17-slide Google Slides deck, and Tab 2 10% (`n = 240`, 40-figure) multi-model unseen-shot audit with
  `Vin`: `RUNBOOK_vfe_peak_ml-DETAIL-steps-106-109.md`
- Steps 110–113, one P0 network trained on all runs so far (the T1 training runs and the T4 runs of 25–27 Nov): the
  copy from EOS and the check that today's code gives back m8, the T4 runs through dataset, labels and anchor and the
  merge with m8 without a new run split, three seeds trained and exported on the laptop, and the scoring against a
  win rule fixed before training: `RUNBOOK_vfe_peak_ml-DETAIL-steps-110-113.md`
- Steps 114–115, the six-channel P0 input `all_inputs` in the tester with its tests, and the dip-fraction study of the
  flat P0 humps (no dip rule): `RUNBOOK_vfe_peak_ml-DETAIL-steps-114-115.md`
- Steps 116–117, the six-channel P0 network (`all_inputs`): seeds 1–3 trained and exported on the laptop with step
  101's recipe, and the scoring against step 101's cr_median seeds with a win rule fixed before training (does not
  win): `RUNBOOK_vfe_peak_ml-DETAIL-steps-116-117.md`

The card, `RUNBOOK_vfe_peak_ml.md`, holds only steps 1, 70, 86, 87, 95 and 96: the chain that rebuilds and checks
today's candidate, `v2.4-merged` (Conventions).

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
  of 4-channel `train-p0` on the local 8 GB RTX 4070 Laptop GPU; with the six-channel input (step 116), one such line
  in each log: 6.49 GB in pre-training, 7.37 GB in fine-tuning.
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

## Changelog

- 2026-11-16 — Steps 25–31 added in `-DETAIL-steps-25-31.md`: same-candidate check, automatic
  answers (same candidate, then the P0 rule with the 0.10 A floor), review answers into labels,
  retraining on them, scoring against the review reference, decision-only GUI folder, review
  note with TikZ diagrams. Conventions: automatic answers and their operator tags, P0 rule,
  decision folder, argmax read-out in scoring, TikZ for diagrams; the unanswered-peak
  convention now records its first run; review rule added to the unsigned steps. No new
  gotchas: no step failed this session.
- 2026-11-19 — Steps 32–41 added (new detail file): P0 window background, pseudo P0 windows,
  P0 finder v2, stock P0 on windows, eye-pick sheets, P0 networks (pseudo only, fine-tuned),
  P0 scores, small A1–B2 network, P0 study note. Conventions: second exception to "no simulated
  data", window alignment, P01/P02 naming, visible-apex labels, eye-pick split, unsigned steps
  extended. Four gotchas (npz re-reads, foot of the rise, pkill, GPU after suspend).
- 2026-11-19 — Steps 42–43 added (v2 settings study as a script, detailed P0 report); step 41 also
  runs `writeup.make_p0_report`; steps 34, 38 and 39 expectations updated after v2 got the stock
  height cap; detail file renamed `…-steps-32-43.md`. Two conventions (v2 height cap, two P0
  documents), four gotchas (v2 without the cap, `\noalign` after `\input`, `\path` in captions,
  double rounding).
- 2026-11-21 — Steps 44–55 added (new detail file `…-steps-44-55.md`, work of 2026-11-20): a pull of new
  runs from EOS listed, copied and sha256-checked; their dataset; today's finder and the finder's P0 on it;
  models a and b on every shot (`src/predict_runs.py`); step 22 on new and old shots; agreement
  (`diagnostics/new_runs_agreement.py`); replay folders for the burn-in pairs; before vs after burn-in
  (`diagnostics/burnin_shift.py`); summary PDF (`diagnostics/new_runs_report.py`) and detailed report
  (`writeup/make_new_runs_report.py`, `writeup/src/new_runs_report.tex`). Path options in
  `finder_all_shots.py`, `make_replay_run.py` and `p0_window.real_windows`; `crossfit_vs_finder.py`
  takes `in_sample`; `relabel_p0_finder.py` keeps P0 unlabelled on a four-peak shot without a finder
  P0. Nine conventions, eight gotchas; the `\r` and GPU gotchas tightened.
- 2026-11-21 — Steps 56–58 added (new detail file `…-steps-56-58.md`): model b inside the tester GUI
  (`lvr_tester/ml/model_b.py` and `plot_panel.py` on branch `ml-peak-review`; `--no-ml` in
  `make_replay_run.py`), its check (`diagnostics/tester_model_b_check.py`), one report with all four reports
  (`writeup/src/lvr_peak_ml_report.tex`). New-runs report: §4 subsections on background and signal in each
  method and on model b in the tester; date line "updated 21 November"; shared label names renamed. Two gotchas.
- 2026-11-21 — Record of steps 56–58 completed: overview sentence; three conventions (model b inside the
  tester GUI, stored answers win, label names unique across reports), two tightened (P0-window edge rounded
  as the finder table stores it; `tester_model_b_check_unrounded.*` kept as baseline); the edge-rounding
  gotcha gets its tell; new gotcha on `\code{}` dropping spaces.
- 2026-11-23 — Steps 59–62 added (new detail file `…-steps-59-62.md`): decoupled guard flags (`card_guard_flags`,
  separate `ml_guard_flags` and `finder_guard_flags` columns) and localized B1/Tower-1 scaling augmentation in
  `lvr-tester-mlpm`; Peak Model v1.2 retrained on `lxplus-gpu.cern.ch` (`LCG_110_cuda`, Tesla T4) over 432 EOS
  runs (`00449..00932`, 8,684 shots, strictly holding out `{00876, 00882, 00905, 00920}` and `00933..00936`);
  NumPy=PyTorch closure (`0` differ / 1,772 val shots), `ml_validate.py` gates pass, blind 20/20 recovery on
  `00905`/`00882`/`00920` and 20/20 `A1_B1_reversed` on `00876`; v1.2 weights (`sha256 83ee8b2c3b722e59...`) and
  fixture shipped into `lvr-tester-mlpm` (47/47 pytest pass); `wf_v12_short.png` and 30-page Metropolis deck
  `talk/outputs/lvr_peak_ml_v1_2_slides.pdf` built with slide numbers, ML strategy, and CR/VR background visuals.
  Four conventions, five gotchas.
- 2026-11-24 — Steps 63–67 added (new detail file `…-steps-63-67.md`): stock-finder-only 10 V histograms
  (`diagnostics/plot_finder_histograms_10v.py`), discrete-day date trend (`diagnostics/plot_date_trend_slide.py`),
  `conf >= 0.5` P01/P02 filter + 99-panel Backup discrepancy gallery (`diagnostics/plot_discrepancy_backup.py`),
  headless v1.2 Operator GUI screenshot capture (`diagnostics/capture_gui_v12.py` on run `00729`), live CPU inference
  benchmark (`scratch/bench_inference_v12.py`: `7.2 ms/shot` 1-core vs `756 ms/shot` stock finder), and final 39-page
  deck `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf` (ML-free Part 1, `A1/B1/A2/B2` wording, `bump.png`
  Part 2 opener). Two conventions, five gotchas.
- 2026-11-25 — Steps 68–74 added (new detail file `…-steps-68-74.md`): Nov 23–24 EOS pull (`00937..01095`, 153
  `incoming_A` + 2 `bench_check`, bringing fresh cards to `n=494/496`); voltage-aware Peak Model v2.0 (`I + Vin`,
  `format_version: 2`, 3-channel `card_features`/`p0_features`, Ohm's-law pseudo `Vin`, absent-Tower-1 & all-absent
  physics synthesis, `conf_min = 0.50` absence detection) implemented in `lvr-tester-mlpm` (zero `vendor/lvr_scope/`
  edits) and trained on LXPLUS Tesla T4 (`lxplus905`/`lxplus909`, `LCG_110_cuda`, 583 runs / 11,704 shots via
  `diagnostics/build_v20_dataset_lxplus.py`); unseen real P0 accuracy `84.6% → 90.0%`, closure `0/2,392` differ,
  both blind release gates (`00933..00936` & `01092..01095`) pass, blind `00876 LVR5A-00267` fixed `20/20`
  (`A1=None, B1=None, A1_missing;B1_missing`), blind `00882`/`00905`/`00920` `60/60` clean, all 553 confirmed EOS
  runs scored (`diagnostics/score_v20_on_eos.py`, `46/46` post-burn-in misses recovered, `0` false flags), shipped
  to `lvr-tester-mlpm` (`49/49` pytest pass, `7.93 ms/shot` 1-core CPU); Part 1 (`diagnostics/plot_finder_relative_shifts.py`,
  updated `plot_date_trend_slide.py`) and Part 2 (`diagnostics/plot_v20_relative_and_burnin.py`) `Vin`-free pairwise
  relative-shift plots built; 46-page `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf` compiled, audited
  (`PART1_ML_FREE_OK`, zero overfull hboxes), and visually verified. Four conventions, six gotchas added (one tightened).
- 2026-11-25 — Steps 75–78 added (new detail file `…-steps-75-78.md`): measured bench RL impedance
  ($R_{\mathrm{eff}} = 0.433\,\Omega$, $L_{\mathrm{eff}} = 27.4\,\mu\text{H}$, $\tau = 63.3\,\mu\text{s}$, $R^2 = 0.993$)
  and diagnosed 100% ramp-clipping saturation of `v2.0`'s P0 `ch2` at 11–12 V (66–69% at 10 V); upgraded Stage-2 P0 U-Net
  to **Peak Model `v2.1`** (4-ch RL `I + Vin` in `peak_model.py`, R+L pseudo windows in `pseudo.py`, `±15%` box-impedance
  jitter on `ch2:4` in `nets.py`); retrained locally on RTX 4070 (`seed=1`, 16+6 epochs, `m9_v2_1/p0_s1_e16`); unseen real
  P0 accuracy rose `90.05% → 91.24%` (`10 V: 78.17% → 83.62%`, `+5.45 pp`, R+L pseudo P02 `+4.55 pp`); exact NumPy=PyTorch
  closure (`0/2,392` differ, max card diff `1.61e-6`), shipped (`sha256 d3a1e39bafe4232c`, `50/50` pytest pass,
  `7.04 ms/shot` 1-core CPU = `107×` faster than stock finder); dual blind EOS gates pass (`00933..00936` P0 `100.0% <= 0.1 ms`,
  `p99 = 0.062 ms` vs `0.237 ms` in `v2.0`; `01092..01095` pass; `00876` 20/20 `A1=None, B1=None`; `00882/00905/00920` 60/60
  clean); all 553 confirmed EOS runs re-scored (`46/46` misses recovered, `0` guard flags), `v2.1` plots generated
  (`diagnostics/plot_v21_relative_and_burnin.py`), 47-page `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf` updated
  (`PART1_ML_FREE_OK`, Part 2 titled `A new ML-based Peak-Finding Algorithm`), 37-page standalone
  `talk/outputs/lvr_peak_ml_v2_1_slides.pdf` built alongside `v1.1`/`v1.2`, and standalone 17-page
  `writeup/outputs/lvr_peak_ml_v2_1_report.pdf` built alongside `v1.1`. Two conventions and four new gotchas added (two tightened).
- 2026-11-28 — Steps 80–85 added (new detail file `…-steps-80-85.md`): fresh lxplus clone `lvr-tester_20261128` with my
  33 changed tester files (tests: the same 14 failures as `main` 3bbad75); `v2.2-onehump` scored on every shot of all
  820 confirmed A runs (`score_v20_on_eos.py --all-shots`, 16,400 shots); release gates T2, T3 and T4 (the 267 new A
  runs of 25–27 Nov, 12 chunks) pass; `--run-dir` in `plot_v22_relative_and_burnin.py`, `validate_v22_suite.py` (with
  `--replot`) and `plot_discrepancy_v22.py`; new `diagnostics/plot_v22_test_sets.py`; P01/P02 hump confidence cut
  (`--min-hump-confidence`, default 0) in the scoring, burn-in and test-set scripts, and the no-cut vs cut table of the
  52 P01/P02 burn-in rows (new `diagnostics/compare_min_hump_confidence.py`); 8-page report
  `writeup/outputs/lvr_peak_ml_v2_2_report.pdf`. Step 79 now listed in the card header, the Overview and the Steps
  section. One convention, one gotcha.
- 2026-12-01 — Steps 86–93 added (new detail file `…-steps-86-93.md`): lone pseudo label moved to P01 in the tester's
  `pseudo.py` (one test added), pseudo P0 windows rebuilt; `v2.3-lonehump` (seed 1), a control on the old windows and
  seeds 2–3 of both trained and exported locally; `--shots-csv` in `ml_validate.py`; T1 validation
  (`diagnostics/validate_v23_candidate.py`); lxplus copy `lvr-tester_20261130`; release gates T2–T4 with v2.3 pass on all
  15 sets; eye check on 60 T4 shots (`diagnostics/select_t4_eye_shots.py`, `plot_t4_eye_sheets.py`,
  `score_t4_eye_check.py`) and lone P02 count (`count_lone_p02_t4.py`); 17-page report
  `writeup/outputs/lvr_peak_ml_t4_vs_finder_report.pdf` (`writeup/make_t4_vs_finder_report.py`). Nothing shipped. One
  gotcha (ssh exit 255).
- 2026-12-01 — Steps 94–97 added (new detail file `…-steps-94-97.md`): hump-state read-out in the tester's
  `peak_model.py` (`hump_state`, nine hand-made cases), `ml_retrain.py export --hump-state`, hump columns in
  `ml_validate.py --shots-csv`, five tests; `v2.4-merged` exported with v2.3's weights; evaluation
  `diagnostics/validate_v24_hump_state.py`: 3 of 6 done criteria fail narrowly; `diagnostics/diagnose_v24_silent_losses.py`:
  the 25 unflagged losses are P0-network misses that v2.3 shares, not the read-out's tests. Nothing shipped.
- 2026-12-01 — Step 98 added; detail file renamed `…-steps-94-97.md` → `…-steps-94-98.md`: the merged hump on the
  plot panel (one magenta triangle; both network humps hollow on review shots) and in `ml/ml_peaks.csv` (10 hump
  columns), one column builder `peak_model.hump_state_columns` shared with `ml_validate.py --shots-csv`, 10 new tests
  (120 pass), smoke run `diagnostics/smoke_v24_merged_hump_display.py` on the 60 T4 eye-check shots. Nothing shipped
  or committed.
- 2026-12-01 — Steps 99–102 added (new detail file `…-steps-99-102.md`): `background_input` for the P0 input in the
  tester (`peak_model.py`, `nets.py`, `export.py`, `ml_retrain.py train-p0 --background-input`), 8 new tests (128
  pass); lxplus copy `lvr-tester_20261201` (35 files and the training data, md5, 55 tests pass on the T4); T4
  trainings stopped (30–50× slower than the laptop); nine trainings and exports on the laptop; scoring
  `diagnostics/score_background_input_retest.py`: no input beats `cr_median`. Steps index count corrected (sixteen
  files). One gotcha (slow interactive T4). Nothing shipped or committed.
- 2026-12-01 — Steps 103–105 added (new detail file `…-steps-103-105.md`): three one-off diagnostics on the
  P01 hump at 15.0 ms (`diagnostics/plot_label_background_on_bump_shots.py`, `test_background_pulses_rc.py`,
  `test_hump_clock_lock.py`). The background is a sawtooth ripple at fixed scope times; on the T1 shots P01
  stays at a fixed scope time at every voltage, 9 V included (not checked across burn-in; no rule uses it). I
  read the hump as converter C: the rule labels stand and the background-subtracted next version is dropped.
  Steps index: seventeen files. Nothing shipped or committed.
- 2026-12-01 — Steps 106–109 added (new detail file `…-steps-106-109.md`): self-contained P0-model study figures
  (`writeup/make_p0_model_figures.py`, two local TikZ diagrams, 7/7 PNGs mirrored to `writeup/plots/` and
  `talk/plots/`), 12-page LaTeX report (`writeup/outputs/p0_model_report.pdf`), 16-slide Beamer talk
  (`talk/outputs/p0_model_slides.pdf`), automated numeric/checksum verifier (`scratch/verify_p0_study_numbers.py`,
  883 checks pass), private Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`, Tab 1 14 sections incl.
  step-105 Section 14 clock-lock + Section 13 1% `n = 24` audit with `Vin` overlay, plus Tab 2 `t.s2z0078fs0km` 10%
  `n = 240` 40-figure multi-model audit with `Vin` overlay via `scratch/make_gdoc_random_10pct_waveforms.py` and
  `scratch/upload_tab2_random_10pct.py`), and private 17-slide Google Slides deck
  (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`, incl. Slide `15/16` clock-lock). Steps index: eighteen files. One
  gotcha (repeated `.npz` archive decompression in loops). Nothing shipped or committed.
- 2026-12-02 — Steps 110–113 added (new detail file `…-steps-110-113.md`): the T4 runs of 25–27 Nov copied from EOS
  (267 runs, YAML and C1/C4 traces, 5.1 GB); `diagnostics/check_m8_reproduced.py` (today's code gives back m8's
  labels and anchors and two runs' shots bit for bit); the T4 runs through `dataset`, `p0-labels` and `anchor`;
  `diagnostics/merge_all_runs_dataset.py` (m8 rows unchanged, the T4 eye-check runs left out, no new run split);
  pseudo windows rebuilt; three trainings and exports on the laptop; `diagnostics/score_all_runs_network.py`:
  A −1.56, B +1.08, C −1.08 points against the cr_median seeds, does not win. Design
  `workflow/pseudocode/2026-12-02_all_runs_network.md`. Steps index: nineteen files. Nothing shipped or committed.
- 2026-12-02 — Steps 114–115 added (new detail file `…-steps-114-115.md`): `background_input` `all_inputs` (six P0
  channels: cr_median's four, the fitted current, the ripple-shape score) in the tester's `peak_model.py`, `nets.py`,
  `export.py` and `ml_retrain.py` and in `diagnostics/validate_v24_hump_state.py`, four new tests and three new cases
  (58 pass); `diagnostics/dip_fraction_study.py`: no dip rule. Design
  `workflow/pseudocode/2026-12-02_six_channel_network.md`. Card header lists steps 110–113 and 114–115. Changelog
  capped at the 20 newest lines; the 15 oldest moved verbatim to `## Changelog (archive)`. Steps index: twenty files.
  One convention (no dip rule), one gotcha (the dip study's example shot needs `vin`). Env and backup-folder names
  replaced by placeholders (`$ENV`, `<backups-dir>`, `<other-env>`) in 30 lines of the card, this file and the detail
  files of steps 68–74, 75–78, 79 and 86–93. Nothing shipped; no code committed.
- 2026-12-02 — Steps 116–117 added (new detail file `…-steps-116-117.md`): the six-channel network (`all_inputs`)
  trained and exported, seeds 1–3, step 101's recipe (closures pass, 0 of 2,392 shots differ);
  `diagnostics/score_six_channel_network.py`: A −0.52, B −1.26, C +2.93 points against the cr_median seeds, does not
  win; v2.4 stays the candidate. Card cut to v2.4's chain (steps 1, 70, 86, 87, 95, 96; 70.8 KB to 5.3 KB), its
  header listing only those steps' files; one convention (the card holds the candidate's chain). Gotcha on the GPU
  memory warning tightened (six channels). Steps index: twenty-one files. Oldest changelog line (2026-11-15) moved
  to the archive. Design status updated. Nothing shipped; no code committed.

## Changelog (archive)

- 2026-11-09 — Runbook created: toy generator, CNN heat-map model, hybrid and ablation, six
  run commands, conventions (five peaks, heat-map output, normalisation, independent
  rise/decay, truth = pulse centre), seven gotchas.
- 2026-11-10 — P0 placed 10–60 samples ahead of P1; retrained. Added `src/refine.py` (apex
  reporting + guarded snap), the two tuning sweeps, and the lab deck in `talk/`.
- 2026-11-10 — Toy labels moved from the pulse centre to the visible apex; invisible-landmark
  draws redrawn. P0 gross miss 2.3 % → 0.8 %; all-five-within-2 0.876 → 0.768. P0 loss
  weighting tried first and did nothing; weights left neutral.
- 2026-11-10 — ±2-sample study on apex labels: target width and training-length sweep
  (`diagnostics/2026-11-10_sigma_sweep/`) and sub-sample decoding gave nothing better than
  0.768; oracle readers score 0.569–0.639. On toys the apex is defined to about 3 samples.
- 2026-11-11 — Real track added: `src/trc.py`, `src/real_data.py`, `src/train_real.py`
  (U-Net, configurable-depth `PeakUNetN`, transformer, sub-bin readout, seeds),
  `src/report_real.py`, `diagnostics/real_first_look.py`, `real_hard_cases.py`,
  `real_sweep_summary.py`; PyYAML added to the env. Settled: finder = raw sample maximum,
  landmark map P0 = inrush and P1–P4 = A1..B2, run-level split, real data local only.
- 2026-11-11 — Split into card + detail; consolidated the duplicated Gotchas and Changelog
  sections; refreshed toy numbers in steps 3–5 to the apex-label run. Pruned gotchas the
  current code can no longer produce: install log masked by `|| true`, pre-spike window
  `high - low < 0`, matplotlib `boxplot(labels=)`, `exp` overflow in `spiky_pulse`, hybrid
  scan-recall ceiling under centre labels, labels on the rising edge. Moved `.trc` header
  facts (WAVE_ARRAY_1 offset, SPARSING_FACTOR) into Conventions.
- 2026-11-11 — Step 16 now carries the sweep training loop and the extra-seed re-runs;
  sweep folder naming added to Conventions.
- 2026-11-11 — Step 18: PDF gains a model-size page (7 pages) and takes the U-Net folder as
  a second argument; report model switched from base 16 to base 32 / 4 levels.
- 2026-11-11 — Step 19 added: full LaTeX write-up (`writeup/make_figures.py`,
  `writeup/src/vfe_peak_ml_writeup.tex`), real numbers as generated macros. Step 9's
  hybrid panel y-range fixed (60–85 %; the old 80–92 % left the bars off-axis).
- 2026-11-11 — Simulated data removed: toy steps 2–11, toy conventions and three toy gotchas
  dropped, steps renumbered 1–9. P0 redefined from the inrush spike to the peak just before
  A1 (walking rule); `normalise` moved to `src/model.py`; all models retrained on the new
  labels.
- 2026-11-12 — Working copy `~/Documents/vfe_peak_ml/vfe-peak-ml` recorded; step 9 expect
  updated to the 11-page real-only write-up; P0 decision (rule over network on disagreement)
  added to Conventions; gotcha for step-2 files lost from `/tmp` at shutdown.
- 2026-11-12 — Steps 10–14 added: result YAMLs into `data/archive_yaml`, today's finder vs the
  network (`diagnostics/finder_vs_ml.py`), tester GUI on the laptop, replay folder
  (`diagnostics/make_replay_run.py`), replay GUI with side-by-side plots and the per-peak
  review strip. Step 8 takes the YAML root and gains three pages. Conventions: tester branch,
  `runner_python` fallback, 0.02 ms disagree, review rules, retraining and ONNX, two P0
  definitions. Four gotchas added; the `/tmp` gotcha now points at step 10.
- 2026-11-13 — Steps 15–16 added: today's finder on every shot
  (`diagnostics/finder_all_shots.py`) and the limits-versus-distribution study on the
  production cards. Conventions: synthetic merges allowed for the merged-peak model, P0 label
  from the finder's rule for the next model, tester safeguards read-only, limits unchanged.
  One gotcha added (working copy behind, files only in another folder).
- 2026-11-13 — Steps 17–21 added: P0 label from the finder, synthetic merged peaks, training
  on both datasets, finder vs a chosen model, all held-out shots of one test type in the GUI.
  Conventions for the merged-peak rule, the cut-valley generator, dataset and model folders,
  pooled replay folders; two gotchas (dataset row count in the comparison, relative replay path).
- 2026-11-13 — `diagnostics/make_replay_run.py` committed without a default run (`--run` or
  `--test-type` must be given); the convention that kept it untracked is replaced.
- 2026-11-15 — Steps 22–24 added: finder vs the cross-fit network on every shot with the review
  queue (`diagnostics/crossfit_vs_finder.py`), the disputed shots in the GUI in queue order
  (`make_replay_run.py --all-runs --keep-order`, `idx` in `replay_index.csv`), the
  candidate-peak figure. Steps 14 and 21 updated for the candidate rule and `idx`.
  Conventions: my picks as the reference, review queue, candidate peaks, unanswered peak drops
  the shot, pooled queue folder, `.orig` before editing the tester's uncommitted files. One
  gotcha added (`\r` in the last CSV column). The detail passed 40 KB, so the Steps section
  moved verbatim into three per-stage files (`-DETAIL-steps-01-09`, `-10-16`, `-17-24`).
