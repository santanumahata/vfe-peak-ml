# VFE-board QC peak finding (ML) — Runbook (detail), steps 114–115: six-channel P0 input; dip-fraction study

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02. Two requests of the day. First, a minimum height for the P0 humps that is relative, not absolute,
so that a nearly flat stretch is not named a hump (my example: run 00491, shot 0, 9 V, where v2.4 names P02 on a flat
shelf); settled as the "dip between" measure: the smaller hump's rise above the lowest point between the two humps, as
a fraction of its height above the floor. Second, one P0 network on all the inputs tested so far; settled: six
channels (`background_input` `all_inputs`), today's labels, the m8 T1 training runs with step 101's recipe, seeds 1–3,
and step 102's win rule against the cr_median seeds, fixed before training. Step 114 adds the input to the tester
with its tests; step 115 measures the dip fraction, after which I dropped the dip rule. The six-channel trainings and
their scoring (`diagnostics/score_six_channel_network.py`, written, not yet run) are not yet in this runbook. No model
is shipped and no code is committed. Tester files are in `../lvr-tester-mlpm`. Design:
`workflow/pseudocode/2026-12-02_six_channel_network.md` (drafted, not hand-written). Backups of the seven edited files:
`scratch/2026-12-02_six_channel_backup/`.

### 114. `all_inputs`: the six-channel P0 input in the tester, with its tests

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -m pytest -q ../lvr-tester-mlpm/tests/test_peak_model.py ../lvr-tester-mlpm/tests/test_ml_retrain.py > scratch/2026-12-02_six_channel_tests.log 2>&1
```

**What it does:** `background_input` gets a fifth choice, `all_inputs`, with six P0 channels: cr_median's four
(current above the quiet-stretch median, Vin, RL-aligned Vin sag, local −dVin/dt), then the current above the labels'
fitted background (channel 5 of `fitted_extra_channel`), then the ripple-shape score (channel 5 of
`ripple_shape_score`, with the m13 ripple reference and one run key per window).
- `lvr_tester/ml/peak_model.py`: two input groups name the inputs that build the fitted current and those that build
  the score (`P0_INPUTS_WITH_FITTED_CURRENT`, `P0_INPUTS_WITH_RIPPLE_SHAPE_SCORE`, `peak_model.py:227-228`);
  `check_background_input` asks 6 channels for `all_inputs` and refuses 6 channels with any other input
  (`peak_model.py:245`); `p0_features` stacks the six channels (`peak_model.py:336`).
- `lvr_tester/ml/train/nets.py` (`train_p0`): six channels for `all_inputs`; a ripple reference with an input outside
  the score group is refused (`nets.py:447`); the gain jitter stays on the Vin channels 3–4, not channels 5–6
  (`nets.py:503`).
- `lvr_tester/ml/train/export.py` stores the references and run keys for both score inputs; in `scripts/ml_retrain.py`,
  `--background-input all_inputs` needs `--ripple-reference`, as `ripple_shape_score` does (`ml_retrain.py:159`).
- In vfe-peak-ml, `diagnostics/validate_v24_hump_state.py` (`ripple_reference_key`) gives a key for both score inputs.

Tests: two refusal cases in `test_a_setting_that_does_not_fit_the_channel_count_is_refused`
(`test_peak_model.py:374-375`), `test_all_inputs_keeps_todays_channels_and_adds_the_fitted_current_and_the_score` and
`test_the_bench_read_out_builds_six_channels_with_its_ripple_reference_key` (`tests/test_peak_model.py`);
`test_all_inputs_trains_exports_and_passes_closure`, `test_the_command_line_trains_all_inputs_with_the_ripple_reference`
and an `all_inputs` case in `test_ripple_shape_score_and_the_ripple_reference_go_together` (`tests/test_ml_retrain.py`).

**Expect (observed 2026-12-02):** `58 passed, 15 subtests passed in 6.71s`.

### 115. Dip-fraction study of the flat P0 humps (no dip rule)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/dip_fraction_study.py > scratch/2026-12-02_dip_fraction_study.log 2>&1
```

**What it does:** `diagnostics/dip_fraction_study.py` (new) measures the dip fraction: the smaller hump's rise above
the lowest point of the 5-bin smoothed current between the two humps, divided by its height above the label rule's
fitted floor. It cuts the label windows of every m8 shot at the finder's A1 edge, runs the label rule `find_p0_v2`
again, checks that it gives back the stored labels and measures every two-hump label. It measures my 128 clear eye
picks: those that saw two humps at the eye's own positions, each moved to the highest smoothed bin within ±3 bins;
those that saw one hump where the rule says two at the rule's pair. It runs v2.4 on the 2,392 T1 validation shots and
measures every "two" call. Outputs in `outputs/real/m16_dip_rule/dip_study/`: `rule_label_dips.csv`,
`eye_pick_dips.csv`, `v24_two_call_dips.csv`, `dip_fraction_histogram.png`, `dip_fraction_gallery.png`.

**Expect (observed 2026-12-02):** `11704 shots, 11704 label windows`; `label rule run again: 9112 two-hump labels; 0
windows differ from the stored labels`. Dip fraction per group:

| group | n | below 0.05 | quantiles 1 / 5 / 10 / 25 / 50 % |
|---|---|---|---|
| two-hump rule labels, all | 9,112 | 281 (3.1 %) | 0.024 / 0.079 / 0.166 / 0.343 / 0.542 |
| two-hump rule labels, 9 V | 2,171 | 125 (5.8 %) | 0.001 / 0.042 / 0.110 / 0.281 / 0.471 |
| two-hump rule labels, 10 V | 1,679 | 15 (0.9 %) | 0.053 / 0.141 / 0.336 / 0.557 / 0.806 |
| two-hump rule labels, 11 V | 2,637 | 70 (2.7 %) | 0.029 / 0.083 / 0.175 / 0.324 / 0.514 |
| two-hump rule labels, 12 V | 2,625 | 71 (2.7 %) | 0.031 / 0.091 / 0.174 / 0.328 / 0.519 |
| my clear eye picks that saw two humps | 100 | 4 (4.0 %) | 0.027 / 0.105 / 0.200 / 0.377 / 0.533 |
| v2.4 "two" calls on the T1 validation shots | 1,760 | 23 (1.3 %) | 0.037 / 0.091 / 0.145 / 0.277 / 0.481 |

The four smallest of my eye picks that saw two humps: 0.022 (run 00591, shot 2, 9 V), 0.027 (00525, shot 4, 10 V),
0.042 (00591, shot 1, 9 V), 0.043 (00484, shot 2, 9 V), each with rule label two. One clear eye pick saw one hump
where the rule says two (0.001). My example, run 00491, shot 0 at 9 V: v2.4 "two" call at 0.036, rule label not two
(the log prints five rows for this run and shot: Gotchas). The histogram has no valley. Decision (mine): no dip rule;
the labels and the v2.4 read-out stay (Conventions).
