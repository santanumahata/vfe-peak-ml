# VFE-board QC peak finding (ML) — TODO

**Last updated:** 2026-12-10

## Now
- Merge requests on GitLab `opotok/lvr-tester` (runbook steps 156–161, 2026-12-10): !2 "Post burn-in parameter limit
  update for card A" (`f0ebb52`) open for Onur's review; !1 "Draft: ML model integration for the first peak"
  (`0a9cfcc`, the blind-pick review, switched off) closed by me until the ML part is final. The pair in the tester
  finds P02 on 95.35 % of the T1 two-hump labels against the finder's 82.97 % (step 153). The local deck shows the
  blind pick and the 20 new windows as histograms (18 pages); its page 7 waits for my four shots (step 161).
- Open (2026-12-07): why P01 (converter C) does not move after burn-in while P02 (converter D) does. Paired
  scope-time shifts at 9 / 10 / 11 / 12 V: P01 `+0.008 / +0.021 / +0.019 / +0.024 ms` (control floor `0.024`), P02
  `−0.270 / −0.215 / −0.030 / −0.029 ms` (floor `0.027`), A1 `−0.540` to `−0.250`, B1 `−0.819` to `−0.609 ms`; the
  same in all 18 networks, v2.4 and `R3` (`outputs/real/m17_burnin_rc/phase2/model_shift_table/model_shift_table.txt`,
  `diagnostics/m17_model_shift_table.py`). C and D have identical enable networks (`knowledge/physics.md`, LVR v5A
  entry), so one uniform enable-capacitor decrease does not explain it, and step 128's ΔC/C for A and B uses the
  wrong driving source. Card by card, P01 and P02 shifts do not track A1 or B1 (Spearman ρ −0.12 to +0.15 at 9 and
  11 V; A1–B1 0.87 / 0.65; `shift_summary.json`). Not yet tested: (1) enable-network timing with the real wiring and
  the measured Vin; (2) a hump time set after enable (output ramp, 1.26 V vs 2.57 V); (3) P01 locked to the
  fixed-time ripple; (4) different parts behind the two 4.7 µF positions.
- Burn-in RC study (`m17`, runbook steps 124–133, 2026-12-02): 15-network P0 ensemble `R3` selected before looking at
  burn-in data (`A 90.62%`, `B 93.04%`, `C 3.41%`); across `105` burn-in pairs (`253` EOS runs, `5,060` shots), `A1`
  and `B1` shift strongly earlier (`A1 −0.380` to `−0.157 ms` mid / `−0.540` to `−0.250 ms` scope; `B1 −0.706` to
  `−0.541 ms` mid / `−0.819` to `−0.609 ms` scope; `B1 − A1 −0.312` to `−0.372 ms`), P0 two-hump share collapses at
  10 V (`68.8% → 8.8%`). Residual forensics (step 132) revealed a discrete two-batch step (`2026-11-05 → 20` `n = 56`
  vs `2026-11-11 → 26` `n = 49`): Tower-2 `LVR5B-0001` stays near zero in Batch 1 (`+0.003 / −0.022 ms`) and jumps in
  Batch 2 (`−0.128 / −0.190 ms`, `p = 1.3e-18`), while genuine Card-A shift also deepens in Batch 2 (`ref B1 ΔC/C
  −4.80% → −5.69%`, `p = 1.2e-14`; ref-free `Δ(B1 − A1) −0.290 → −0.320 ms`, `p = 7.0e-6`; within-batch `t_after`
  null `p = 0.26 / 0.91`, within-batch scope covariates `LOO R² < 0`). Voltage-dependent `ΔC/C(V)` + Batch + exact
  Kirchhoff additive pulse superposition boosts LOO `A1–B1` RMSE gain from `68–79%` up to `81.0–85.1%` (held-out
  `85.5%` at `10 V`), cuts `B1 |err|` `2–3×` at `9–10 V`, proves the `12 V` `+5.7%` B1 peak rise is intrinsic, and
  eliminates `20×` non-monotone failures (`0/420` vs `364/420`). Published and verified across private Google Doc
  Tabs 6–8 (`t.wf7g3n7e5u7` 8T/28F, `t.oem4ehmb79v5` 20× 2T/6F, `t.s0lql8mpjbdt` refined 3T/5F; Tabs 1–5 untouched).
  Still needed from hardware: enable-circuit schematic (`R`, `C_0`, `V_th`, `δ(Vin)`), real burn-in oven logs + batch
  lot records, and a second soak duration/temperature to separate Arrhenius log vs power-law aging.
- Decided 2026-12-01 (evening): the hump at about 15.0 ms that P01 marks at 10–12 V is converter C, not
  background (runbook steps 103–105). On the T1 shots P01 stays at a fixed scope time at every voltage, 9 V
  included where there is no ripple, and lies at 14.9–15.1 ms in 1,220 of 1,372 two-hump labels at 10–12 V;
  not checked before vs after burn-in, and no rule uses this time (all P0 times are measured from A1's edge).
  The rule labels stand; the background-subtracted next version is dropped (steps 99–102 found no gain from a
  subtracted input).
- `v2.4-merged` (runbook steps 94–98, 2026-12-01): P01 (converter C) and P02 (converter D) named only when both humps
  pass the real labels' size tests, else "P01 and P02 merged" with a review flag and both network humps kept. Same
  weights, card peaks and P0 as v2.3. 3 of 6 done criteria fail narrowly: one-hump labels called two 5.02 % (limit
  4.75 %; v2.3 names two on 8.78 %), two-hump labels with both humps within 0.02 ms 92.44 % (limit 93 %; v2.3
  93.48 %), eye picks of the P0 study 92.97 % vs v2.3 93.75 % (one shot). Every eye-pick shot v2.4 loses against v2.3
  (1 of the P0 study, 3 sure T4 shots) is merged with the review flag set; on T1, 25 two-hump labels lose a hump
  without a flag, all misses of the P0 network that v2.3 shares (both channels on one hump in 20, mostly the
  labelled P02; second channel below 0.2 confidence in 5), not the read-out's tests (step 97). The plot panel and
  `ml/ml_peaks.csv` show the merged hump and, on review shots, both network humps (step 98). Not shipped.
- Decided 2026-12-01 (later the same day): `v2.4-merged` (runbook steps 94–97) is the candidate in place of
  `v2.3-lonehump`; v2.2 stays shipped (md5 `7582d5e2…`). v2.4 has v2.3's weights, card peaks and P0 (T1 closure 0 of
  2,392 shots differ), so v2.3's release gates 15/15 carry over (not rerun). Before shipping v2.4: T4 has no v2.4
  hump states yet. Done for it: the plot panel and `ml/ml_peaks.csv` show the merged hump (step 98); lxplus is ready
  for the T4 run (`lvr-tester_20261201` and the v2.4 JSON on EOS, step 100). Shipping needs my override (Blocked,
  first item). Superseded 2026-12-08: the tester candidate is the pair `cr_median_s1` + `all_runs_s1` (steps 152–153).
- Self-contained P0-model study deliverables (`writeup/outputs/p0_model_report.pdf`, `talk/outputs/p0_model_slides.pdf`,
  private Google Doc `1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8` Tabs 1–8, private Google Slides
  `1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo` 22 slides, runbook steps 106–109, 120–123, 130–133): built and audited,
  kept private.
- Decided 2026-12-01 (earlier): keep v2.2 shipped; `v2.3-lonehump` (runbook steps 86–93) stays a candidate. For it:
  gates 15/15, eye check (sure shots) 32 correct / 1 false hump vs v2.2 28 / 5, lone P02 on T4 101 → 63. Against it:
  on T1 its gains over the control are within the seed-2/3 spread, and every control seed has a lower 1-hump false P02.
- T4 report (`writeup/outputs/lvr_peak_ml_t4_vs_finder_report.pdf`, 17 pages, runbook step 93): not sent yet.
- Code of 2026-11-30/12-01 uncommitted: tester `lvr_tester/ml/train/pseudo.py`, `scripts/ml_validate.py` and their
  tests; `diagnostics/validate_v23_candidate.py`, `select_t4_eye_shots.py`, `plot_t4_eye_sheets.py`,
  `count_lone_p02_t4.py`, `score_t4_eye_check.py`; `writeup/make_t4_vs_finder_report.py`,
  `writeup/src/lvr_peak_ml_t4_vs_finder_report.tex`; runbook steps 86–93. Of 2026-12-01 (v2.4): tester
  `lvr_tester/ml/peak_model.py`, `lvr_tester/ml/train/export.py`, `lvr_tester/ml/train/__init__.py`,
  `scripts/ml_retrain.py`, `tests/test_peak_model.py`, `tests/test_ml_validate.py`, and for step 98
  `lvr_tester/ml/live.py`, `lvr_tester/ml/point_ml.py`, `lvr_tester/ui/plot_panel.py`, `tests/test_live.py`,
  `tests/test_point_ml.py`, `tests/test_plot_panel.py`; `diagnostics/validate_v24_hump_state.py`,
  `diagnostics/diagnose_v24_silent_losses.py`, `diagnostics/smoke_v24_merged_hump_display.py`; runbook steps 94–98.
  For the background-input retest (steps 99–102): tester `lvr_tester/ml/train/nets.py`, `tests/test_ml_retrain.py`
  and again `peak_model.py`, `export.py`, `ml_retrain.py`, `tests/test_peak_model.py`;
  `diagnostics/score_background_input_retest.py`; runbook steps 99–102.
  For the 15.0 ms hump (steps 103–105): `diagnostics/plot_label_background_on_bump_shots.py`,
  `diagnostics/test_background_pulses_rc.py`, `diagnostics/test_hump_clock_lock.py`; runbook steps 103–105.
  For the self-contained study deliverables and waveform audits (steps 106–109): `writeup/make_p0_model_figures.py`,
  `writeup/src/diagrams/p0_model_{window_channels,readout_decision}.tex`, `writeup/src/p0_model_report.tex`,
  `talk/src/p0_model_slides.tex`, `workflow/pseudocode/2026-12-01_p0_model_figures.md`, `workflow/pseudocode/chain.md`;
  runbook steps 106–109.
- v2.2 report for Onur and Werner (`writeup/outputs/lvr_peak_ml_v2_2_report.pdf`, runbook steps 80–85): not sent yet. Its
  Section 5 lists what I check by eye: run 01138 (the model reports B1 missing on all 20 shots, the finder four peaks on
  every one), the 33 shots of 26 Nov with fewer than four finder peaks, runs 01214 and 01370 (both humps confident but
  at the same time at 10 V), the 182 shots with a confident P02 but no confident P01, the 29 burn-in boards that lose
  their confident P02 at 10 V, the two bands of per-run P01 means at 10 V.
- Both decks (`talk/src/ml_peak_finding_santanu.tex`, `talk/src/burnin_and_improvements_werner_onur.tex`) still quote the
  P02 numbers without the hump confidence cut; the deck lines behind each number are listed in
  `outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/p01_p02_no_cut_vs_cut.csv`.
  `ml_peak_finding_santanu.tex:231-232` gives ρ = +0.05 for P01 amplitude growth vs B1 timing shift; the figure on that
  slide shows ρ = −0.01.
- Code of 2026-11-28 uncommitted: `diagnostics/score_v20_on_eos.py`, `plot_v22_relative_and_burnin.py`,
  `validate_v22_suite.py`, `plot_discrepancy_v22.py`, `plot_v22_test_sets.py`, `compare_min_hump_confidence.py`,
  `writeup/src/lvr_peak_ml_v2_2_report.tex`, runbook steps 80–85.
- P0 study (runbook steps 32–43, note `writeup/outputs/p0_study_note.pdf`, detailed report `writeup/outputs/p0_study_report.pdf`): re-check the 144 eye picks shot by shot (`outputs/real/p0/eye/picks.csv`, sheets in the same folder; all listed in the report's Appendix C); all new code uncommitted (`src/p0_*.py`, `src/train_p0.py`, `src/train_p14.py`, `diagnostics/p0_*.py`, `writeup/make_p0_figures.py`, `writeup/make_p0_report.py`, `writeup/src/p0_study_note.tex`, `writeup/src/p0_study_report.tex`, `writeup/src/diagrams/p0_chain.tex`, runbook steps 32–43).
- Review-step code still uncommitted: `src/answer_same_candidate.py`, `src/answer_by_rule.py`, `src/relabel_review.py`, `diagnostics/same_candidate.py`, `diagnostics/score_vs_review.py`, `writeup/make_review_figures.py`, `writeup/make_training_figures.py`, `writeup/src/review_labels_note.tex` and `writeup/src/diagrams/`; the cross-fit code (`src/assemble_crossfit.py`, `--fold` in `src/train_real.py`), which has no runbook step yet; the tester's review code (branch `ml-peak-review`).
- Merge model (P0 from the finder + synthetic merged peaks, `outputs/real/merge/u32l4`) is open in the replay GUI on all held-out `incoming_A` shots: offscreen self-test passes, shots not yet looked through. Open points: P0 is lost on more real validation shots than with the old model (cause not known); merged-peak handling is checked on synthetic merges only, no real merged shot exists; almost only "A1 absent" and "A2 absent" were trained.
- ML measurements from the network's peaks: closure test is exact on 220 shots (`outputs/real/finder_vs_ml/ml_measure_closure.json`); `lvr_tester/ml/` read through, open points not fixed (peak count never tested, P0 cap and gap guard not applied to a network P0); still uncommitted.

## Next
1. Review the shots where finder and network agree; both can be wrong.
2. Go through the pooled replay folder in the GUI (`~/Documents/vfe_peak_ml/replay/all_heldout_incoming_A_merge`, runbook step 21) and review the flagged landmarks.
3. Find why the relabelled and merge models lose P0 on more real validation shots than the old model.
4. Decide which findings of the 2026-11-13 code review to fix (failed `review.csv` save hidden, hand-set positions dropped on a model re-run, unsigned review rows, `--replay` taking the bench lock, among others).
5. Run `python -m diagnostics.judge_disagreements data/archive_yaml` and go through the disagreements.
6. Settle P0 with Onur: one P0 ("nearest" vs "tallest"; `docs/IDEAS.md` item 1), or P01 and P02 (C and D) with P0's limit restated; today's "tallest" P0 reports whichever hump is taller, P01 on 6–26 % of two-hump shots per voltage (`writeup/outputs/p0_study_report.pdf` Sec. 7.3).
7. Commit `ml-peak-review` and push it to the private GitHub mirror.
8. Live use: ONNX export. The review in the tester exists in shadow form instead (after FINISHED, Confirm never
   locked; runbook steps 151–160, !1 closed until final).
9. Draft `docs/algorithm_vfe_peak_ml.md` (chain flowchart, step list, blocks for the four real-chain steps) and go through sign-off one step at a time. The P0 study adds five unsigned steps (runbook Conventions, "Algorithm steps are unsigned").
10. Re-attach the GPU (`echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/nvidia/bind`, else reboot); it dropped off its driver after the 2026-11-19 suspend.
11. Board simulation of the VFE/LVR converters, when available: replace the generator's Gaussian humps with simulated C/D input currents.
12. Shots with three humps in front of A1 (marked unclear in the eye picks): what the third one is.
13. P01/P02 rows in the GUI review strip (today P0 and P1–P4 only); T4 replay folders in the order 01138, the 33 finder
    misses, shots with P01/P02 confidence 0.2–0.8, the rest; my picks become the first P01/P02 reference on shots the
    model has never seen.
14. ~~Burn-in per board: pair the 51 new `burnin_A` runs with their `incoming_A` runs, noise floor from repeat-test boards~~
    — done in `m17` Phase 2 (105 burn-in pairs + 44 control/bench pairs, runbook steps 125–127); follow-up: separate
    bench-clock vs Tower-2 `LVR5B-0001` 15-day drift.
15. Capacitance & thermal calibration: obtain the real enable-circuit schematic (`R`, `C_0`, `V_th`, `δ(Vin)`), bench
    capacitance check (ms per nF), and actual burn-in oven `T(t)` logs (plus ≥ 2 thermal profiles or intermediate soak
    readouts) to replace the `ASSUMED` circuit and thermal parameters of `m17` Phases 2–3.
16. Smaller card network: base 4–6 (116,180 parameters now, 1,857,170 in the P0 network); keep it if B1/A2/B2 stay at
    100 % and A1 at ≥ 99.9 % within 0.1 ms. Retrain on the laptop: the interactive lxplus-gpu T4 trained 30–50×
    slower on 2026-12-01 (runbook step 100).
17. P01/P02 network: settle "nearest vs tallest" with Onur first (87 of v2.1's 193 P0 failures), then retrain with my
    T4 picks.
18. Merged humps: my picks of real one-hump and merged shots as their first real test set (only synthetic merges so far).
19. Drift monitor for shadow mode: per day the share of P01/P02 below confidence 0.5 and the guard-flag rate (new runs:
    P01 1.1 → 2.5 %, P02 20.2 → 25.0 %, guard flags 0.18 → 0.37 %).
20. Tester: P01/P02 = None below `conf_min`, as for the card peaks, so no later step can average them; needs Onur's OK.
21. Worker processes for `ml_validate.py` (one process, 3.6 s per shot); long lxplus jobs on HTCondor
    (`KillUserProcesses = yes`).
22. Commit the study repo's remaining work (diagnostics, `talk/` and runbook files left untracked); the tester's v2.x
    code is committed on `ml-peak-shadow` (`eedd6a5`) and pushed to my private GitHub repository (2026-12-08).
23. After I confirm with Onur that the ML integration goes ahead: update !1's description, the Google Slides deck and
    the mail to the blind-pick review (runbook step 160; the local deck is done, step 161), then reopen !1.
24. Ask Onur why tester version `8ce0f7e`, on which every `burnin_A` run since 2026-11-16 ran, is not on GitLab
    (runbook step 155).
25. Pick four candidates from `scratch/2026-12-10_mr_deck/peak0_candidates.pdf` (C01–C54) for deck page 7, run
    `peak0_example_shots_for_deck.py C.. C.. C.. C..`, fix its doubled "ML finder" legend entry (C04, both networks
    give the same time), put `mr_problem2_shots.png` on page 7, rebuild and check (runbook step 161).
26. In the !1 worktree reword the stale text (`configuration/bench.yaml:175`, `lvr_tester/ui/plot_panel.py:571` and
    `:1189`, the `_init_live_review` docstring `main_window.py:897-899`, and the commit message: "one log line says
    why" is wrong for mode "off"), amend and push through lxplus to the fork; each push only on my go (steps 157,
    160, 161).
27. Sub-chat for the ML merge request: the new model decides P01/P02 instead of only flagging; pick the 2–3 most
    promising networks without a large run-time cost; rule: keep the finder's peak when an ML peak is close, else
    take the nearest ML peak (my note of 2026-12-10).
28. Sub-chat for the burn-in limits: how the `burnin_A` windows are decided, that only burn-in runs get them and
    `incoming_A` keeps its own, and whether the windows can be optimised further (my note of 2026-12-10).
29. Report for the collaborator on both pieces of work, after the two sub-chats.

## Blocked
- Any further deliverable from the real-data chain — **waiting on:** sign-off of its four steps (dataset build and P0 rule, run split, training, peak readout), or a per-deliverable override as given for the 2026-11-11 PDF and the full write-up.
- Network values in the tester's DB — **waiting on:** the sign-off above and Onur's agreement.
- Reopening !1 (ML model integration) — **waiting on:** my confirmation with Onur that it goes ahead.
- Merging !2 (burn-in limits for card A) — **waiting on:** Onur's review.
- Peak 0 limits against the board distribution — **waiting on:** `scripts/peak0_reanalysis.csv` from the bench.
- Settling the P01/P02 burn-in question (Now, 2026-12-07) — **waiting on:** part numbers and dielectric of
  `C13_C`, `C13_D`, `C13_A`, `C13_F` (LVR v5A), and the `bPOL12V` EN threshold and soft-start time.

## Done
- 2026-12-10 — Local two-MR deck brought to the blind pick and given histograms of the 20 new burn-in windows —
  18 pages, `talk/outputs/two_merge_requests_lvr_tester.pdf`; `scratch/2026-12-10_mr_deck/burnin_limit_histograms.log`
  first line "all 20 recomputed windows equal MR !2's burnin_A.yaml" (runbook step 161).
- 2026-12-10 — !1 redesigned (blind pick between the closest prediction and the finder's peak 0), amended and pushed
  through lxplus with a lease, then closed — commit `0a9cfcc` on `smahata/lvr-tester:mr1-ml-review-off`; full suite
  14 failed / 926 passed, same as main (`scratch/2026-12-09_mr_slides/mr1_redesign_full_suite_final.log`); GitLab API
  `state closed` (runbook step 160).
- 2026-12-09 — Review tolerance 0.2 ms: 270 of 11,704 shots in 82 of 583 runs asked
  (`scratch/2026-12-09_tolerance/finder_vs_pair_gap.log`, runbook step 158).
- 2026-12-09 — !1 and !2 opened from my fork through lxplus; !2 `f0ebb52`, `burnin_A` windows of five timing rows,
  no new test failure against main (runbook steps 155–157).
- 2026-12-09 — Push of lvr-tester to my private GitHub repository works (the token blocker is cleared): branches
  `ml-peak-shadow`, `ml-peak-shadow-on`, `ml-peak-ensemble` (last `bd06679`), remote heads equal to local (runbook
  steps 151–153).
- 2026-12-09 — DAQ proposal deck, default finder against the pair — commits `0513709`, `4470045`
  (`talk/outputs/daq_proposal_pair.pdf`, 28 pages; runbook step 154).
- 2026-12-02 — Burn-in RC study (`m17`, runbook steps 124–130): 18-network P0 ensemble (`R3` winner, 15 nets, A 90.62%,
  B 93.04%, C 3.41%), 253-run EOS pull & manifest (`105` burn-in pairs + controls), shifts in both `mid` and `none`
  with Tower-2 15-day drift caveat, enable-RC `ΔC/C` inversion & cross-voltage/width checks (`ASSUMED` constants), LOO
  forward waveform model at `r = 0.5` and `r = 0.1` (`ASSUMED` `T(t) ≤ 80 °C`), local
  `outputs/real/m17_burnin_rc/summary.md`, and verified private Google Doc Tab 6 (`t.wf7g3n7e5u7`, 6 tables, 16 plots,
  `105/105` checks, `0` AST diffs on Tabs 1–5).
- 2026-12-02 — P0 retests (`m13_ripple_shape`, `m14_all_runs`, `m15_six_channel`, dip-fraction study; none beats
  `cr_median`/`v2.4-merged`) and private Google Workspace sync (Tabs 2–5: 20% 6-model audit `n = 480`/80 PNGs,
  ripple-shape, Dec 2 retests & dip rule, all `321` hollow-marker waveforms/55 PNGs; Slides expanded to 22 slides) —
  runbook steps 110–123.
- 2026-12-01 — Self-contained P0-model study deliverables and unseen-shot audits: 7 core figures (`writeup/make_p0_model_figures.py`
  + 2 local TikZ diagrams, mirrored in `writeup/plots/` and `talk/plots/`), 12-page LaTeX report
  (`writeup/outputs/p0_model_report.pdf`), 16-slide Metropolis Beamer talk (`talk/outputs/p0_model_slides.pdf`),
  private Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`, Tab 1 14 sections incl. step-105 Section 14
  clock-lock + Section 13 1% `n = 24` `Vin`-overlaid audit, and Tab 2 `t.s2z0078fs0km` 10% `n = 240` 40-figure
  multi-model `Vin`-overlaid audit), and private 17-slide Google Slides deck
  (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`, incl. Slide `15/16` clock-lock); 883 numeric/checksum checks and
  visual/clean-text audits pass — runbook steps 106–109.
- 2026-12-01 — Background-input retest of the P0 network: `background_input` in the tester (`cr_median` default,
  `fitted_subtracted`, `fitted_extra_channel`; 128 tests pass), three inputs × seeds 1–3 trained on the laptop and
  exported with the v2.4 read-out (all closures pass), scored against a win rule fixed before training. Against
  `cr_median`, on eye picks / two-hump called two / one-hump called two: subtraction −5.73 / −3.32 / +2.81 points,
  the extra channel −0.78 / +0.16 / +2.15. No winner; today's input stays — runbook steps 99–102,
  `outputs/real/m12_background_input/` (local).
- 2026-12-01 — The merged hump on the plot panel and in `ml/ml_peaks.csv` (v2.4 block only): one magenta triangle
  for a merged shot, both network humps hollow on review shots, 10 hump columns in `ml_peaks.csv` (one builder,
  `peak_model.hump_state_columns`, shared with `ml_validate.py --shots-csv`); 120 tests pass; smoke run on the 60 T4
  eye-check shots through the panel's own code — runbook step 98,
  `outputs/real/m11_v2_4/smoke_v24_merged_hump_display.png` (local).
- 2026-12-01 — `v2.4-merged`: hump-state read-out in the tester (P01/P02 or merged, review flag, both network humps
  kept; 47 tests pass), export with v2.3's weights (closure 0 of 2,392 shots differ), evaluation on T1, the 144 eye
  picks of the P0 study and the 60 T4 eye-check picks; the 25 unflagged two-hump losses traced to the P0 network —
  runbook steps 94–97, `outputs/real/m11_v2_4/` (local).
- 2026-12-01 — Report: v2.3 vs. the stock finder on the 5,340 T4 shots, agreement per landmark, voltage and day,
  36 real shots from the most different to the closest, the 8 shots with A1 more than 0.1 ms apart, the 53 one-sided
  shots, P01/P02 — `writeup/outputs/lvr_peak_ml_t4_vs_finder_report.pdf` (local), runbook step 93.
- 2026-12-01 — Eye check on 60 T4 shots (42 sure, 13 unsure, 5 unclear): sure shots within 0.02 ms v2.2 28 correct /
  9 missed / 5 false hump, v2.3 32 / 9 / 1; lone P02 on T4 v2.2 101 → v2.3 63 — runbook step 92,
  `outputs/real/m10_v2_3/run_2026-12-01/eye/` (local).
- 2026-12-01 — Release gates T2, T3 and the 12 T4 chunks pass with v2.3 from `lvr-tester_20261130` (my 33 files, md5
  match, 42 tests pass), per-shot tables via `--shots-csv` — runbook steps 90–91,
  `outputs/real/m10_v2_3/run_2026-12-01/` (local).
- 2026-11-30 — `v2.3-lonehump`: lone pseudo label moved to P01, windows rebuilt, trained with a control on the old
  windows and seeds 2–3 of both; T1 P0 within 0.02 ms 92.64 % (v2.2 91.97), humps 95.20 % (94.56) — runbook steps
  86–89, `outputs/real/m10_v2_3/` (local).
- 2026-11-28 — v2.2-onehump on the newest runs: fresh lxplus clone `lvr-tester_20261128` + my 33 files (the same 14 test
  failures as `main`), every shot of all 820 confirmed A runs scored (16,400 shots), release gates T2, T3 and the 12 T4
  chunks (267 new A runs of 25–27 Nov, 5,340 shots) pass, burn-in tables identical to 25 Nov — runbook steps 80–83,
  `outputs/real/m9_v2_2/run_2026-11-28/` (local).
- 2026-11-28 — P01/P02 counted only at hump confidence ≥ 0.5 (`--min-hump-confidence`, default 0): per-shot tables
  identical with and without; P01 burn-in numbers unchanged; burn-in pairs with a P02 at 10 V 56 → 10, P01→P02 shift
  −0.363 → −0.237 ms; 52-row no-cut vs cut table with the deck lines — runbook step 84,
  `outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/` (local).
- 2026-11-28 — Report for Onur and Werner, 8 pages — `writeup/outputs/lvr_peak_ml_v2_2_report.pdf` (local), runbook
  step 85.
- 2026-11-19 — Detailed P0 report, 26 pages: per-voltage tables, pseudo vs real, resolution curves, why the stock P0 switches humps (it takes the taller one), run-to-run vs shot-to-shot timing, iteration log, settings, code listings, all eye picks — `writeup/outputs/p0_study_report.pdf` (local), runbook steps 41–43.
- 2026-11-19 — v2 fixed: the stock height cap (0.50 x A1) was missing, so 288 of 5193 v2 humps were pauses on A1's rise; v2, the settings study, the fine-tuned network, the scores and the note rerun; eye test half v2 88.5 → 96.9 %, fine-tuned network 89.3 → 96.9 % — first version kept as `outputs/real/p0/*v2nocap*`.
- 2026-11-19 — P0 study: P0 window and background model (ripple 10–12 V, falling floor 9 V), pseudo P0 windows (20000 + 4000), P0 finder v2, stock P0 re-run on windows (closure 99.7 % within 0.02 ms), 144 eye picks on blind sheets, P0 network on pseudo only and fine-tuned with v2 labels, scores, small A1–B2 network (465k parameters, snapped read-out), 8-page note — runbook steps 32–41, `writeup/outputs/p0_study_note.pdf` (local), all on CPU, uncommitted.
- 2026-11-15/16 — Disputed peaks answered by the automatic same-candidate check and the written rule (runbook steps 25–26), turned into labels (326 answers, 8 open, 8 shots dropped; `data/real_shots_review.npz.meta`), U-Net 32/4 retrained (`outputs/real/review/u32l4`), scored against the review reference (`outputs/real/review/score_vs_review.json`), review note built (`writeup/outputs/review_labels_note.pdf`) — runbook steps 25–31, commit 4d5faec (2026-11-16).
- 2026-11-15 — Runbook steps 22–24 (finder vs the cross-fit network, disputed shots in the GUI, candidate-peak figure), review conventions, one gotcha; detail split by stage into three step files (main detail 23 KB, card 7.3 KB) — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL-steps-*.md`, commit b65f6e6.
- 2026-11-15 — Decided: on disputed peaks my own pick is the reference. Picks on training-run shots become labels, picks on validation and failure runs correct the scoring reference only; a disputed peak left unanswered drops its shot — runbook Conventions, commit b65f6e6.
- 2026-11-15 — Candidate-peak rule in the review GUI: candidates drawn as orange circles, F and M store the nearest one within 0.1 ms, N stores the nearest one in view. Offscreen self-test `replay OK`; on shot 1 the finder, network and click positions land on the expected candidates; one M pick saved on a candidate — `lvr_tester/ui/review_strip.py`, `lvr_tester/ui/plot_panel.py` (branch `ml-peak-review`, uncommitted, dated `.orig` copies kept).
- 2026-11-15 — Candidate width chosen: 0.05 ms, by eye from a figure of three widths on two disputed shots; plain raw local maxima sit about 0.6 µs apart and cannot serve — `diagnostics/candidate_maxima.py` (commit c6bbdc5), `diagnostics/2026-11-15_real_candidate_maxima.png` (local).
- 2026-11-15 — Replay folder of the 329 disputed shots in queue order (329 shot files, index starts at the queue's first shot), GUI self-test `replay OK` — `diagnostics/make_replay_run.py` options `--all-runs`, `--keep-order`, `idx` in `replay_index.csv` (commit c6bbdc5), `~/Documents/vfe_peak_ml/replay/crossfit_disputed`.
- 2026-11-15 — Today's finder against the cross-fit network on all 2984 shots: 329 disputed shots (training runs 241, validation 85, failure 3), none one-sided, 100 of them above 0.04 ms — `diagnostics/crossfit_vs_finder.py` (commit c6bbdc5), `outputs/real/crossfit_vs_finder/shots.csv`, `review_queue.csv`, `summary.json` (local).
- 2026-11-13 — Replay-folder builder committed without a default run; `--run` or `--test-type` must be given, refusals tried (exit 1) — `diagnostics/make_replay_run.py`, commit 7a709e1.

## Done (archive)
- 2026-11-13 — Runbook steps 17–21 (P0 from the finder, synthetic merges, training, finder vs a chosen model, pooled replay), conventions for the merged-peak rule and the cut-valley generator, two gotchas — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`, commit 4d3b144.
- 2026-11-13 — Merge model against today's finder on the held-out shots, and one replay folder with all held-out `incoming_A` shots (`replay_index.csv` maps shot number to run); GUI self-test `replay OK`, window opened — `outputs/real/finder_vs_ml_merge/` (local), `diagnostics/finder_vs_ml.py` options (commit 86b15d4), `diagnostics/make_replay_run.py` options (commit 7a709e1).
- 2026-11-13 — Two models trained, U-Net 32/4 seed 0: P0 relabel only and with synthetic merges; real validation stays real-only, synthetic validation scored separately — `outputs/real/p0finder/u32l4`, `outputs/real/merge/u32l4` (local), `src/train_real.py`, commit 86b15d4.
- 2026-11-13 — Datasets built beside the old one: P0 from the finder's peak 0, then synthetic merged shots by cutting the valley between two card pulses (one peak under 0.3 A valley depth) — `src/relabel_p0_finder.py`, `src/make_merges.py`, commit 86b15d4; `data/real_shots_p0finder.npz`, `data/real_shots_merge.npz` (local).
- 2026-11-13 — Today's finder run on all 2984 shots: 4 peaks on every shot, P0 kind turnover 2902 / shoulder 82, 341 s with 12 workers — `diagnostics/finder_all_shots.py` (commit 86b15d4), `outputs/real/finder_all/shots.csv`, `full_run.log` (local).
- 2026-11-13 — Runbook steps 15–16, four conventions (P0 label from the finder's rule, synthetic merges allowed, tester safeguards read-only, limits unchanged) and one gotcha — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`.
- 2026-11-13 — Limits study on the production A cards, one record per board: table and plots of board means against the current windows; limits unchanged — `~/Documents/vfe_peak_ml/limits_study/diagnostics/2026-11-13_limits_distribution.{py,csv,pdf}`.
- 2026-11-13 — Working copy brought to f05695f and completed from the other folder; a second rsync dry run lists 0 differences.
- 2026-11-12 — Runbook steps 10–14 (YAMLs into `data/archive_yaml`, today's finder vs the network, tester GUI on the laptop, replay folder, replay GUI with review), new conventions and four gotchas; `knowledge/` created (`lvr_tester.md` git-ignored); `docs/IDEAS.md` — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`.
- 2026-11-12 — Per-peak review strip in replay: Finder / ML / Neither per flagged landmark, Prev / Next, F / M / N keys, choices written to `review.csv` (first real choices saved) — `lvr_tester/ui/review_strip.py`, `plot_panel.py`, branch `ml-peak-review` (uncommitted).
- 2026-11-12 — Replay mode `--replay DIR`: finder (left) and network (right) side by side, zoomed to the landmarks, Zoom out button, disagreements over 0.02 ms in red; `selftest --replay` prints `replay OK` — `main.py`, `lvr_tester/ui/plot_panel.py`; replay folder built by `diagnostics/make_replay_run.py` (commit 7a709e1) into `~/Documents/vfe_peak_ml/replay/`.
- 2026-11-12 — Tester GUI runs on this laptop: launcher `~/Documents/vfe_peak_ml/run_lvr_tester.sh`, desktop icons, `_runner_python` falls back off Windows so Check instruments no longer crashes; tester pytest matches `main` (14 failed / 809 passed / 19 skipped).
- 2026-11-12 — lvr-tester cloned to `~/Documents/vfe_peak_ml/lvr-tester` at `main` 3bbad75, remotes `origin` (GitLab) and `github` (private mirror, not yet pushed).
- 2026-11-12 — Today's finder vs the network on held-out shots, judging tool, three new PDF pages — `diagnostics/finder_vs_ml.py`, `diagnostics/judge_disagreements.py`, `src/report_real.py`, commit 156ce20.
- 2026-11-12 — Runbook updated: working copy recorded, step 9 expect = 11-page real-only write-up, P0 decision in Conventions, gotcha for step-2 files lost from `/tmp` — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`, commit 7541afb.
- 2026-11-12 — Working folder `~/Documents/vfe_peak_ml/` made: git clone of the repo at 0a9b4ff plus copies of the local `data/`, `outputs/`, `writeup/plots/real/`, `writeup/outputs/` and real diagnostics PNGs (2.0 GB, `git status` clean). Step-2 listing and YAML folder were lost from `/tmp` at shutdown and are not in it.
- 2026-11-11 — Decided: on the two held-out 12 V shots where network and rule disagree on P0, the rule is right (small bump at the start of the rise into A1); the network's P0 there is a miss, flagged by its low confidence — `diagnostics/2026-11-11_real_p0_misses.png` (local).
- 2026-11-11 — Both PDFs rebuilt on the new P0: ML-vs-finder (7 pages) and write-up (11 pages, real data only); report model stays U-Net 32/4 seed 0 — `outputs/real/2026-11-11_ml_vs_finder.pdf`, `writeup/outputs/vfe_peak_ml_writeup.pdf` (local).
- 2026-11-11 — All 11 models retrained on the new P0 labels (report model, transformer, 7-config sweep, seeds 1–2 for 16/3 and 32/4); old models kept in `outputs/real/old_p0inrush/`, old dataset in `data/real_shots_p0inrush.npz` (local).
- 2026-11-11 — P0 redefined as the peak just before A1 (walking rule, `src/real_data.py`), checked on 16 plotted shots across all voltages and the failing cases — `diagnostics/real_p0_rule.py`, commit 6ef0dc9.
- 2026-11-11 — Simulated data removed from the repo (toy code, outputs, deck, toy figures, toy runbook steps); `outputs/toy_gallery.png` deleted with it — commit 6ef0dc9.
- 2026-11-11 — Runbook step 19 (full write-up build), write-up conventions — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`.
- 2026-11-11 — Full write-up, 16-page LaTeX note from toy study to real traces, unsigned steps in every footer (override given); real numbers are generated macros, PDF and real figures local; deck hybrid panel y-range fixed — `writeup/outputs/vfe_peak_ml_writeup.pdf` (local), `writeup/make_figures.py`, `writeup/src/vfe_peak_ml_writeup.tex`, commit d2179a8.
- 2026-11-11 — ML-vs-finder PDF rebuilt, 7 pages: pages 1–6 from U-Net 32/4 seed 0 (all four within 0.02 ms 91.1 → 92.4 %, within 0.1 ms 100.0 %, A1 placed on all 26 failure shots), page 7 = model-size table over all configs with seed spread — `outputs/real/2026-11-11_ml_vs_finder.pdf` (local), `src/report_real.py`, commits 8314d07, d837354.
- 2026-11-11 — Seeds 1 and 2 for U-Net 16/3 and 32/4: 16/3 spreads 87.0–93.2 % (all five within 0.02 ms, sub-bin), 32/4 spreads 92.4–93.0 % — `outputs/real/sweep_seed/` (local).
- 2026-11-11 — Runbook step 16 carries the sweep loop and seed re-runs; sweep folder naming in Conventions — commit 509116e.
- 2026-11-11 — Model-size sweep, 7 configs at seed 0: no larger model beats the base-16 U-Net (0.46M; 93.2 % of shots with all five within 0.02 ms on sub-bin readout); U-Nets within 1 % of each other, transformers 2–3 % lower — `diagnostics.real_sweep_summary`, `outputs/real/sweep/` (local).
- 2026-11-11 — Pushed the five code files behind runbook steps 15, 16 and 18 (`src/model.py`, `src/real_data.py`, `src/train_real.py`, `src/report_real.py`, `diagnostics/real_sweep_summary.py`), no data; `<backups-dir>/` added to `.gitignore` — commit 7bafced.
- 2026-11-11 — Runbook split into card + detail, real-trace steps 12–18 added, superseded gotchas pruned — `docs/RUNBOOK_vfe_peak_ml.md`, `docs/RUNBOOK_vfe_peak_ml-DETAIL.md`, commit 85eabef.
- 2026-11-11 — ML-vs-existing-finder comparison PDF, 6 pages, unsigned steps named on every page — `outputs/real/2026-11-11_ml_vs_finder.pdf` (local, git-ignored), `src/report_real.py`.
- 2026-11-11 — Failure-shot check: both models place all five landmarks on every shot where the existing finder found three — `diagnostics/real_hard_cases.py`, plot local and git-ignored.
- 2026-11-11 — Real-trace U-Net and transformer trained and scored on held-out runs; both met the done criteria (median ≤ 0.02 ms, ≥ 99 % within 0.1 ms), U-Net ahead — `outputs/real/{unet,transformer}/metrics.json` (local).
- 2026-11-11 — Real dataset built from the tester archive, finder output kept for every shot — `micromamba run -n $ENV python -m src.real_data ...`, `data/real_shots.npz` (local).
- 2026-11-11 — LeCroy `.trc` reader validated: current at the finder's reported time equals its reported amplitude; established that the finder reports the raw sample maximum — `src/trc.py`, commit 4ac652c.
- 2026-11-11 — Real-trace pipeline code pushed, no data — commit 4ac652c.
- 2026-11-10 — ±2-sample study on apex labels (target width / epochs sweep, sub-sample decoding, oracle readers); none beat the current model; new deck slide — commit 76d7df1.
- 2026-11-10 — Apex-ambiguity and decoding checks, training sweep overrides — commit e7782bd.
- 2026-11-10 — Public repo created and first push — https://github.com/santanumahata/vfe-peak-ml, commit 73bb33d.
- 2026-11-10 — Toy labels moved to the visible apex; P0 placed 10–60 samples ahead of P1; retrained, toy P0 gross miss 2.3 % → 0.8 % — `src/toy_waveforms.py`, commit 73bb33d.
- 2026-11-10 — Apex reporting with guarded snap — `src/refine.py`, commit 73bb33d.
- 2026-11-10 — Lab deck, dark-beamer style, with backup section — `talk/outputs/vfe_peak_ml.pdf`, commit 73bb33d.
- 2026-11-09 — Runbook created — `docs/RUNBOOK_vfe_peak_ml.md`.
- 2026-11-09 — Toy generator, heat-map U-Net, hybrid stage and ablation, toy results PDF — `outputs/vfe_peak_ml_report.pdf`.
