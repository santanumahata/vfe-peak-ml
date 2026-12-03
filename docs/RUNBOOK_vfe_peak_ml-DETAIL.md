# VFE-board QC peak finding (ML) — Runbook (detail)

**Last updated:** 2026-12-03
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

What each range of steps did, one paragraph per range, oldest first: `RUNBOOK_vfe_peak_ml-DETAIL-history.md`; new
paragraphs go there.

## Steps

The commands and the expected output of each step are in twenty-eight files:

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
- Steps 118–119, the ripple-shape score P0 input (`ripple_shape_score`): first-look bump-shape study, tester port and
  tests, eight `voltage|burn-in` references with exact port closure, seeds 1–3 trained and exported on the laptop, and
  scoring against step 101's cr_median seeds (does not win): `RUNBOOK_vfe_peak_ml-DETAIL-steps-118-119.md`
- Steps 120–123, 2026-12-02 Google Doc & Slides updates and six-model audits: Tab 3 + Slides `16/18`–`17/18` and
  4-model Tab 2 in-place update (ripple-shape), Tab 4 + Slides `18/21`–`20/21` (Dec 2 retests & dip rule, 22 slides),
  Tab 2 expansion to 20% 6-model audit (`n = 480`, 80 figures), and Tab 5 all hollow-marker waveforms (`n = 321 /
  2,392`, 55 figures): `RUNBOOK_vfe_peak_ml-DETAIL-steps-120-123.md`
- Step 124, m17 Phase 1 of the burn-in RC study: the 18 exported P0 networks combined with one card-net call per shot
  (card identity checked), five combination rules scored with step 102's measures, and R3 (15 networks without
  fitted_subtracted, plurality, median) picked by a rule fixed before any burn-in number:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-124.md`
- Steps 125–130, m17 Phases 2–3 of the burn-in RC study and Google Doc Tab 6: EOS pull and 253-run manifest (`105`
  burn-in pairs + controls), 5,060-shot R3 answers, burn-in timing shifts in both `mid` and `none` with Tower-2
  15-day drift caveat, enable-RC `ΔC/C (%)` inversion & cross-voltage/width checks (`ASSUMED` constants), LOO forward
  waveform model at `r = 0.5` and `r = 0.1` (`ASSUMED` `T(t) ≤ 80 °C`), local `summary.md`, and verified private
  Google Doc Tab 6 (`t.wf7g3n7e5u7`, 6 tables, 16 plots): `RUNBOOK_vfe_peak_ml-DETAIL-steps-125-130.md`
- Steps 131–133, m17 extensions and Google Doc Tabs 6–8: local CircuiTikZ RC + forward schematic, balanced `After /
  Pred` ratio overlays and `2×2` `P0, A1, B1` views, `10×` (`900 h`) and `20×` (`1,800 h`) `ASSUMED` extrapolations,
  two-batch step discovery (`Nov 5 → 20` vs `Nov 11 → 26`, explaining Tower-2 jump and Card-A split), voltage-dependent
  `ΔC/C(V)` and exact Kirchhoff additive pulse superposition (LOO `A1–B1` gain `81.0–85.1%`, `0/420` `20×` failures),
  and verified private Google Doc Tab 6 v4 (`28` figs), Tab 7 (`t.oem4ehmb79v5`, `20×`), and Tab 8 (`t.s0lql8mpjbdt`,
  refined model): `RUNBOOK_vfe_peak_ml-DETAIL-steps-131-133.md`
- Steps 134–136, smooth `ASSUMED` thermal profile, matched-frame higher-order ODE benchmark (critically damped
  2nd-order RLC `ρ_{L/C} = 0.25` optimum vs nonlinear MLCC `C(V)`), granular `0× → 20×` KCL morphing (`0/420`
  failures), 8 `300 dpi` descriptive-variable `pdflatex` equation cards + 5-page standalone spec & literature audit PDF
  (`waveform_morphing_math_spec.pdf`), and live Google Doc Tabs 6–8 sync + Tab 8 Section 6 (`References, Verbatim
  Citations & Motivation Audit` + Table 5): `RUNBOOK_vfe_peak_ml-DETAIL-steps-134-136.md`
- Steps 137–139, Phase-4 literature-driven extrapolation tests (shelf-age/`E_a` + `%/dec`, 105-card KWW `0× → 20×` KCL
  morphing, `bench_15d` & 420-row LOO RK4 opposite-sign `Δκ_bias` falsification, paired `2×/3×` & `150 °C` de-aging
  power), per-model `3 × 2` Before/After/Predicted overlays + 2 Tab 9 equation cards, and verified private Google Doc
  Tab 9 (`t.fgttkdqso1dd`, strict 3-part layout, plain-English Section 1, `76/76` checks, Tabs 1–8 `0` diffs):
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-137-139.md`

The card, `RUNBOOK_vfe_peak_ml.md`, holds only steps 1, 70, 86, 87, 95 and 96: the chain that rebuilds and checks
today's candidate, `v2.4-merged` (Conventions).

## Conventions

In `RUNBOOK_vfe_peak_ml-DETAIL-conventions.md`; new conventions go there.

## Gotchas

In `RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md`; new gotchas go there.

## Changelog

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
- 2026-12-02 — Conventions (72 entries) and Gotchas (58 entries) moved word for word into the new files
  `RUNBOOK_vfe_peak_ml-DETAIL-conventions.md` and `RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md`; this file keeps a pointer
  under each heading and drops from 93.6 KB to about 37 KB. The card's Detail line names the two files; Last updated
  set to 2026-12-02. Oldest changelog line (2026-11-16) moved to the archive. Nothing shipped; no code committed.
- 2026-12-02 — Overview: the 18 paragraphs by step range (steps 17–21 to 116–117) moved word for word into the new
  file `RUNBOOK_vfe_peak_ml-DETAIL-history.md`; the Overview keeps its two general paragraphs and a pointer (this file
  37.3 KB to about 29 KB). Oldest changelog line (2026-11-19, steps 32–41) moved to the archive. Nothing shipped; no
  code committed.
- 2026-12-02 — Steps 118–123 added (new detail files `…-steps-118-119.md` and `…-steps-120-123.md`): `m13_ripple_shape`
  first-look study, tester port (`ripple_shape.py`, 100 tests pass), 8-reference `ripple_reference.json` with exact
  port closure (200/200), seeds 1–3 laptop trainings/exports (closures 0/2,392), and scoring (`A −1.30, B −0.31,
  C −0.24`, does not win); private Google Doc updated to 5 tabs (Tab 3 ripple-shape `t.n8mufxadfja8`, Tab 4 Dec 2
  retests & dip rule `t.k72t4l728sy5`, Tab 2 expanded to 20% 6-model audit `n = 480` / 80 PNGs `t.s2z0078fs0km`,
  Tab 5 all hollow-marker T1 val waveforms `n = 321 / 2,392` / 55 PNGs `t.wjw1v2x1f5mp`) and Google Slides updated to
  22 slides (Slides `16–17` ripple-shape, `18–20` Dec 2 retests & dip rule, Appendix `21/21`). History updated; two
  conventions (`ripple_reference_key`, Google Workspace verification), three gotchas (signed-URL rotations, Drive/Docs
  rate limits and image fetch race, partial-row figure header scaling), GPU warning gotcha tightened for 5 channels.
  Steps index: twenty-three files; card unchanged (`v2.4-merged` chain); oldest changelog line (2026-11-19, steps 42–43)
  moved to archive. Nothing shipped; no code committed.
- 2026-12-02 — Step 124 added (new detail file `…-steps-124.md`): m17 Phase 1 of the burn-in RC study,
  `diagnostics/m17_ensemble.py`, `m17_phase1_cache.py`, `m17_phase1_benchmark.py` (new) and
  `workflow/pseudocode/2026-12-02_m17_phase1_ensemble.md`; the 18 networks share one card net (1 fingerprint;
  162 × 18 stock calls equal the shared-card calls), closure 0 against steps 102–119, all five rules pass, R3 picked
  (A 90.62, B 93.04, C 3.41 %). Steps index: twenty-four files; card unchanged; oldest changelog line
  (2026-11-21, steps 44–55) moved to archive. Nothing shipped; no code committed.
- 2026-12-02 — Steps 125–130 added (new detail file `…-steps-125-130.md`): m17 Phases 2–3 (`m17_phase2_{manifest,
  answers,shifts,rc}.py`, `m17_phase3_forward.py`), `workflow/pseudocode/{2026-12-02_m17_phase3_forward,chain}.md`,
  local `outputs/real/m17_burnin_rc/summary.md`, and private Google Doc Tab 6 (`t.wf7g3n7e5u7`, 6 tables, 16 visually
  inspected plots, `105/105` live checks, `0` AST diffs on Tabs 1–5, 17-page PDF preview clean). Phase 2: 253 EOS
  runs (`105` burn-in pairs + controls), strong negative `A1`/`B1` shifts in both `mid` and `none` plus Tower-2
  15-day drift caveat, P0 collapse (10 V `68.8% → 8.8%`), enable-RC `ΔC/C` (`A −3.6` to `−2.4%`, `B −6.7` to `−5.3%`
  at nominal `r = 0.5, δ = 1.0 ms` ASSUMED; `r = 0.1` lowers `χ²/dof` partly via `2–4×` larger `σ_dcc`); `m17_phase2_rc.py:555`
  shared x-label fixed. Phase 3: non-monotone `shift_rescale → shift_only` fallback and capped `p0_window`; LOO
  `A1–B1` RMSE gain `76–79%` at `r = 0.5` (`68–76%` at `r = 0.1`, where `|roundtrip|` jumps `4–5×`). History,
  conventions (+1, Google Doc updated to 6 tabs), and gotchas (+2; fixed `rc_sensitivity_r_delta` x-label entry pruned)
  updated. Steps index: twenty-five files (count fixed); card unchanged; oldest changelog line (2026-11-21, steps
  56–58) moved to archive. Docs-only push to GitHub.
- 2026-12-02 — Steps 131–133 added (new detail file `…-steps-131-133.md`): local CircuiTikZ RC + forward schematic
  (`m17_rc_circuit_diagram.tex`), balanced `After / Pred` ratio panels and `2×2` `P0, A1, B1` views
  (`m17_phase3_forward.py`), `10×` (`900 h`) & `20×` (`1,800 h`) `ASSUMED` extrapolations (`m17_phase3_{10x,20x}_burnin.py`),
  and refined Phase-3 analysis (`m17_phase3_refined.py`): discrete two-batch step discovery (`Nov 5 → 20` `n = 56` vs
  `Nov 11 → 26` `n = 49`, resolving the Tower-2 jump `p = 1.3e-18` and genuine Card-A split `p = 7.0e-6`), within-batch
  covariate null (`LOO R² < 0`), voltage-dependent `ΔC/C(V)` (`B1 |err|` cut `2–3×` at `9–10 V`), and exact Kirchhoff
  additive pulse superposition raising LOO `A1–B1` RMSE gain to `81.0–85.1%` (held-out `85.5%` at `10 V`, `0/420` `20×`
  failures) while proving the `12 V` `+5.7%` B1 surge is intrinsic. Private Google Doc synced and verified (`0` AST
  diffs Tabs 1–5): Tab 6 v4 (`t.wf7g3n7e5u7`, `8T/28F`, `144/144`), Tab 7 (`t.oem4ehmb79v5`, `20×`, `2T/6F`, `29/29`),
  Tab 8 (`t.s0lql8mpjbdt`, refined model, `3T/5F`, `40/40`), all PDF previews inspected. Conventions updated (8 tabs),
  +3 gotchas. Steps index: twenty-six files; card unchanged; oldest active changelog line (2026-11-21, steps 56–58
  completion) moved to archive. Docs-only push to GitHub.
- 2026-12-03 — Steps 134–136 added (new detail file `…-steps-134-136.md`): smooth `ASSUMED` `T(t)` cycle (`t_eq`
  `54.59` vs `65.24 h`, re-calibrated `20×` log shift `+1.77%`), matched-frame 420-row higher-order ODE benchmark
  (`m17_phase3_higher_order_and_morph.py`: critically damped 2nd-order RLC `ρ_{L/C} = 0.25` cuts single-`ΔC/C` B1
  spread `1.24% → 0.53%` and lifts KCL gain `81.45% → 85.64%`; nonlinear `C(V)` modest; all orders converge to
  `86.82–86.96%` under `V-dep.+Batch`), granular `0× → 20×` KCL morphing (`0/420` failures), 8 `300 dpi`
  descriptive-variable `pdflatex` equation cards + 5-page standalone math & verbatim-citation PDF
  (`waveform_morphing_math_spec.pdf`, literature review confirming Arrhenius log as nominal 1-point MLCC model and
  `N^0.5` as worst-case stress ceiling), and live Google Doc sync (`sync_descriptive_vars_tabs678.py`, `gdoc_math_clean.py`
  zero-tofu guard, Tab 8 Section 6 + Table 5 appended at `--index 19490`; Tabs 1–5 `0` AST diffs, Tab 6 `151/151`,
  Tab 7 `34/34`, Tab 8 `84/84`, PDF visual QA clean, zero restricted-name hits). History (+2), conventions (+1, +1
  tightened), gotchas (+4). Steps index: twenty-seven files; card unchanged; oldest active changelog line (2026-11-23,
  steps 59–62) moved to archive. Docs-only push to GitHub.
- 2026-12-03 — Steps 137–139 added (new detail file `…-steps-137-139.md`): Phase-4 literature extrapolation tests
  (`m17_phase4_lit_extrapolation_tests.py`: shelf-age/`E_a` `%/dec` check, 105-card 10 V KWW `0× → 20×` KCL morphing
  with `0/105` failures and `3.75 A` flat ceiling vs `4.17 A` under `N^0.5`, `bench_15d` age inversion & 420-row LOO
  RK4 opposite-sign `Δκ_bias` falsification, paired `2×/3×` `n_5σ = 2–6` & `150 °C` de-aging `15.0σ–18.8σ`), per-model
  `3 × 2` overlays (`m17_phase4_per_model_overlays.py`: `LVR5A-00228` `90.42%` & `LVR5A-01303` `81.28%` 1× LOO gain) +
  2 Tab 9 equation cards (`m17_compile_tab9_equations.py`), and private Google Doc Tab 9 (`t.fgttkdqso1dd`, strict
  3-part layout, plain-English Section 1, `76/76` live checks, Tabs 1–8 `0` AST diffs, 11-page PDF QA clean). History
  (+1), conventions (+2 tightened), gotchas (+3, +1 tightened). Steps index: twenty-eight files; card unchanged; oldest
  active changelog line (2026-11-24, steps 63–67) moved to archive. Docs-only push to GitHub.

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
