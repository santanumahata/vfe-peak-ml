# VFE-board QC peak finding (ML) — Runbook (detail)

**Last updated:** 2026-12-10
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

The commands and the expected output of each step are in thirty-two files:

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
- Steps 140–142, Google Doc 2 citation pass: 11 per-equation `References` lines + bibliography `[18]`–`[25]`, 9 equation
  cards recompiled with `ASSUMED` tags and swapped in place, `N^0.5` reworded as an `ASSUMED` worst-case reference,
  Vishay link, NEPP/`[9]` wording and Test 3A open tension: `RUNBOOK_vfe_peak_ml-DETAIL-steps-140-142.md`
- Steps 143–145, m18 spice8 (Stage 2: 8-peak finder trained on SPICE shots): benchmark run list, Stage 2 shards
  from spice/reverse (v6 deck), copied U-Net check and the win-rule baseline: `RUNBOOK_vfe_peak_ml-DETAIL-steps-143-145.md`
- Steps 146–149, m18 spice8 continued: the full 100k-shot model trained on a CERN GPU (lxplus HTCondor), its copy and
  scores (fails both parts of the win rule), the error anatomy (C/D gap of the synthetic data, card B unconfident at
  11–12 V), and the no-zoom ablation with its scores (B2 back, A2 lost; fails as well):
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-146-149.md`
- Step 150, m17 ensemble `R3` (15 networks) on a random 20 % of the T1 labelled shots: label against ensemble state,
  peak-time residuals and a gallery of 12 shots: `RUNBOOK_vfe_peak_ml-DETAIL-steps-150.md`
- Steps 151–155, the new finder inside the tester: live review with v2.4, the ensemble `R3` and the flat-and-low
  test, the pair `cr_median_s1` + `all_runs_s1` (naming 0.40, lone hump 0.5, surer-network time), finder-vs-pair
  galleries, all-runs PDF and DAQ deck, burn-in timing limits for card A from all EOS records:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-151-155.md`
- Steps 156–160, merge requests to the LVR tester: branches from GitLab main and the baseline failures, push through
  lxplus to my fork, !1 and !2, the 0.2 ms review tolerance, slides and mail, the blind-pick review redesign, !1
  amended and closed: `RUNBOOK_vfe_peak_ml-DETAIL-steps-156-160.md`
- Step 161, the local two-MR deck after the blind pick: the !1 frames, four histogram frames of the 20 new
  burn-in windows, a gallery of 54 candidate shots for the "Problem 2" frame:
  `RUNBOOK_vfe_peak_ml-DETAIL-steps-161.md`

The card, `RUNBOOK_vfe_peak_ml.md`, holds only steps 1, 70, 86, 87, 95 and 96, the chain that rebuilds and checks
`v2.4-merged` (Conventions), and steps 153 and 160, the checks of today's tester candidate (the pair) and its merge
request, and step 161, the deck's histograms and build.

## Conventions

In `RUNBOOK_vfe_peak_ml-DETAIL-conventions.md`; new conventions go there.

## Gotchas

In `RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md`; new gotchas go there, except Google Docs / `gdocs` / Docs API ones,
which go to `RUNBOOK_vfe_peak_ml-DETAIL-gotchas-gdocs.md`, m18 spice8 ones (steps 143 on), which go to
`RUNBOOK_vfe_peak_ml-DETAIL-gotchas-m18.md`, and those of the finder in the tester and the merge requests (steps
151 on), which go to `RUNBOOK_vfe_peak_ml-DETAIL-gotchas-tester.md`.

## Changelog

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
- 2026-12-03 — Steps 140–142 added (new detail file `…-steps-140-142.md`): Doc 2 citation pass under the
  cite-only-direct-support policy (11 References lines, `[18]`–`[25]`, 9 recompiled cards swapped at `468 pt`, `N^0.5`
  → `ASSUMED` worst-case reference, Vishay/NEPP/`[9]`/Test 3A fixes; verifier: links `18 / 9 / 36 / 134`, `62` images,
  `25` tables, Tab 5 byte-identical). Step-137 Expect rewritten from Tab 4 Tables 6–7. Conventions (+1, 1 rewritten),
  gotchas (+5, 1 tightened). Family A aging-rate/`E_a` sentence, `[10]` links and `[26]`–`[27]` fixed (Tab 4 links
  `140`); then a 13-edit stale-source pass on Tabs 3–4 (KEMET and TDK verbatim quotes re-attributed to their real
  sources, Johanson quote corrected, Genenko 2015 removed from DC-bias claims, dead links replaced; Tab 4 links
  `139`). Size-gate split: changelog archive →
  `…-changelog-archive.md`, 12 Google Docs gotchas → `…-gotchas-gdocs.md` (verbatim). Oldest active changelog line
  (2026-11-25, steps 68–74) moved to archive.
- 2026-12-04 — Steps 143–145 added (new detail file `…-steps-143-145.md`): m18 spice8, the Stage 2 8-peak finder
  trained on SPICE shots — benchmark run list (329 runs; 43 of the 128 replay runs left for training supplies),
  Stage 2 shards built in spice/reverse on the v6 deck (early trigger for C1 after v5's C/D geometry missed the real
  one), copied `PeakUNetN` checked equal (0.000e+00), production card-net baseline on T1 (A1 0.92893, B1 1.0,
  A2 0.99958, B2 1.0) and the win rule fixed before training. Gotchas +6. Oldest active changelog line (2026-11-25,
  steps 75–78) moved to archive.
- 2026-12-04 — Steps 146–149 added (new detail file `…-steps-146-149.md`): the full m18 model `full_100k` (card A from
  seven per-card templates, 0.5 A zoom channel, current weight 10) trained on a CERN GPU through lxplus HTCondor
  (`run_train.sh`, `train.sub`; 1,059 s, best epoch 18); copied from EOS with md5 checks and scored: win rule part 1
  passes only card B1, part 2 fails (closure 0.395 A against a 0.110 A limit); new
  `diagnostics/m18_error_anatomy.py`: synthetic C1 → D1 gap twice the real one, card B unconfident at 11–12 V; the
  no-zoom ablation submitted (result pending). The six m18 gotchas moved word for word from `…-gotchas.md` into the new
  `…-gotchas-m18.md` (that file 37.1 → 34.0 KB), plus 6 new ones; history paragraph for steps 143–149; conventions +2.
  Steps index: thirty-one files (the count, stale at twenty-eight since steps 140–142, corrected). Oldest active
  changelog line (2026-11-28, steps 80–85) moved to archive.
- 2026-12-04 — Step 149 completed: `nozoom_100k` (best epoch 19, validation loss 0.004743) copied from EOS with md5
  checks and scored with the scripts of steps 147 and 148 (`--tag nozoom_100k`); both parts of the win rule fail. On
  real shots B2 holds through 11 V but A2 is lost at every voltage, so the zoom channel is not the single cause of
  card B's loss: card-B gotcha in `…-gotchas-m18.md` tightened (fix still open), history paragraph and steps index
  updated, status-check and scoring commands added to step 149. Oldest active changelog line (2026-12-01, steps
  86–93) moved to archive.
- 2026-12-05 — No new step: the next m18 training set from the schematic deck (spice/reverse runbook steps 27–31)
  failed its pre-training checks (`m18_p0_geometry.py`, `m18_sharpness.py` on smoke shards), so no shards were
  generated at scale and nothing was trained; history paragraph added; the C/D-gap gotcha's fix updated; new gotcha:
  win-rule part 2's v5 reference moves C2 and D2 alike at 9 V, unlike the real D hump, so from the next training part
  2 is reported against both v5 and the real T1 shifts. The GPU job for that training is written on lxplus
  (`run_train_v7.sh`, `train_v7.sub`), not submitted. Oldest active changelog line (2026-12-01, steps 94–97) moved to
  archive.
- 2026-12-07 — Step 150 added (new detail file `…-steps-150.md`): the step-124 ensemble `R3` (15 networks) on a random
  20 % of the T1 shots (478 of 2,392, seed 0), new `diagnostics/m17_ensemble_random20.py`. Two-hump labels called two
  341 of 364 (93.7 %), one-hump labels called two 2 of 112 (1.8 %), peak-time medians within +0.0005 ms of the label
  (MAD 0.0014–0.0020 ms); figures `summary.png` and `gallery.png` in `outputs/real/m17_burnin_rc/phase1/random20/`.
  Steps index: thirty-two files. The oldest active changelog line is not moved to the archive in this entry.
- 2026-12-10 — Steps 151–160 added (new detail files `…-steps-151-155.md`, `…-steps-156-160.md`; new gotchas file
  `…-gotchas-tester.md`, 32 entries, plus 3 Google Slides entries in `…-gotchas-gdocs.md`): the new finder in the
  tester (v2.4 review, ensemble `R3` with flat-and-low, the pair `cr_median_s1` + `all_runs_s1` at 95.35 % against the
  finder's 82.97 % on T1 two-hump P02), DAQ deck commits `0513709` and `4470045`, card-A burn-in windows from all EOS
  records, MRs !2 (`f0ebb52`, open) and !1 (blind-pick review, `0a9cfcc`, closed until final), 0.2 ms review
  tolerance. Conventions +5, history paragraph; card gains steps 153 and 160. Oldest two active changelog lines
  (2026-12-01, steps 98 and 99–102) moved to archive.
- 2026-12-10 — Step 161 added (new detail file `…-steps-161.md`): the local two-MR deck brought to the blind
  pick (18 pages, was 14): !1 frames rewritten; four histogram frames of the 20 new burn-in windows (new
  `scratch/2026-12-10_mr_deck/burnin_limit_histograms_for_deck.py`, stops unless every window equals `burnin_A.yaml`
  of !2); gallery of 54 candidate shots for "Problem 2" (`peak0_example_shots_for_deck.py`, my four picks pending).
  Steps index: thirty-five files. Gotchas +2 (PNG trim in bp, "one log line says why"); steps 156, 159 and 160
  corrected (mode "off" is silent; the local deck is current); history sentence; card gains step 161. Oldest
  active changelog line moved to archive.

## Changelog (archive)

In `RUNBOOK_vfe_peak_ml-DETAIL-changelog-archive.md`; lines pushed out of the 20 above go there.
