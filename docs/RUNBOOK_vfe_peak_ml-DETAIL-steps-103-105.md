# VFE-board QC peak finding (ML) — Runbook (detail), steps 103–105: the P01 hump at 15.0 ms, background or converter C

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-01 (evening). In P0 plots at 10–12 V I saw P01 marks on a bump at about 15.0 ms that looked
like part of the background, and asked for a next version that subtracts the background before training.
These three one-off checks ask what the bump is. Step 103 draws the label rule's fitted background on 9 such
shots: the rule gives back the T1 labels, with P01 on the bump in 8. Step 104 tests the background pulses: a
sawtooth at fixed scope times, not RC pulses, no slip; the pulse after the trough at about 14.55 ms rises
slowly into the labelled hump. Step 105 asks, for every T1 label, whether the humps stay at fixed scope times
or move with A1's edge: P01 stays at a fixed scope time at every voltage, 9 V included, where there is no
ripple. Decision: the 15.0 ms hump is converter C (P01 = C), the rule labels stand, and the
background-subtracted next version is dropped (steps 99–102 found no gain from a subtracted input). Nothing is
shipped or committed; the tester is unchanged. Shots: `outputs/real/m8_v2_0/shots.npz`; T1 labels:
`outputs/real/m11_v2_4/validation_v24_t1_shots.csv`.

### 103. The label rule's fitted background on the 9 shots with P01 on the 15.0 ms bump

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/plot_label_background_on_bump_shots.py
```

**What it does:** for 00780 12V s2, 00800 12V s0, 00805 12V s2, 00622 11V s1, 00660 11V s3, 00670 11V s3,
01030 11V s2, 00749 10V s1 and 00780 10V s2 it repeats the rule's steps with the tester's own functions
(`p0_window.cut_window`, `fit_background`, `boxcar`, `p0_labels.find_p0_v2`), prints one row per shot and
draws the current, the fitted background and the height above it against the rule's floors (0.06 A for any
hump, 0.25 × the main hump for the second).

**Expect (observed 2026-12-01):** the rule gives back the T1 table's P01 and P02 on all 9; background mode
ripple on all 9 (period 0.676–0.685 ms, autocorrelation 0.53–0.63, ripple peak to peak 0.152–0.173 A); P01 at
14.940–15.051 ms on 8 shots (00670: 15.513 ms); heights above the background 0.137–0.268 A for P01 and
0.143–0.373 A for P02. Figure `scratch/2026-12-01_label_background_9_shots.png`; script
`diagnostics/plot_label_background_on_bump_shots.py` (new).

### 104. The background pulses: RC fall? Slip before P0? (9 bump shots, 5 one-hump controls)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/test_background_pulses_rc.py
```

**What it does:** on the 9 shots of step 103 and 5 controls with a one-hump rule label (00476 10V s0, 00517
10V s3, 00973 10V s1, 00880 12V s4, 00923 12V s0) it finds each pulse from bin 240 to 0.05 ms before A1's
edge (trough → top → next trough, turns standing out by 0.04 A), fits each fall with an exponential and with
a line, and compares clean pulses (ending at least 1.8 ms before A1's edge) with late ones (starting 2.0–0.8
ms before it). Reading set before the run: RC fall if the exponential's rms is at most 0.5 × the line's;
stretched spacing if a late pulse lasts at least 0.75 ms; a late rise at most 1.5 × the clean rise = the
pulse only slips, more = it is reshaped.

**Expect (observed 2026-12-01):** clean pulses last 0.695–0.710 ms and rise in 0.21–0.23 ms; exponential over
line rms 0.93–1.08 (straight falls; fitted τ 2.6–3.4 ms against a fall of about 0.5 ms): not RC. The troughs
sit at the same scope times in all 14 shots, 11.675–11.825, 12.345–12.495, 13.045–13.195, 13.765–13.905 and
14.495–14.615 ms (one shot has one more at 11.105 ms), while A1's edge lies at 15.545–16.135 ms; the six late
pulses of 0.75 ms or more each top a labelled hump (P02 in 00622, 00660, 00805; the single hump in 00476,
00517, 00973): no stretch. The pulse from the trough at 14.495–14.615 ms rises in 0.38–0.45 ms in 8 bump
shots (00805: 0.90 ms) and 0.48–0.82 ms in the controls, 1.73–4.29 × the clean rise: reshaped, not slipped.
Its top lies within 0.005 ms of a labelled hump in 13 of 14 shots (P01 in 7 bump shots, P02 in 00805, the
single hump in all 5 controls; 00670's top at 15.015 ms carries no label), so the slow rise is the labelled
hump's own flank and this test cannot tell background from converter. Outputs
`scratch/2026-12-01_background_pulses.png`, `scratch/2026-12-01_background_pulses.log` (one row per pulse);
script `diagnostics/test_background_pulses_rc.py` (new).

### 105. Clock test on every T1 label: fixed scope time (background) or moving with A1's edge (converter)?

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/test_hump_clock_lock.py \
  > scratch/2026-12-01_hump_clock_lock.log 2>&1
```

**What it does:** joins the 2,392 T1 shots (run, vin, shot, label_kind, label_p01_ms, label_p02_ms) to A1's
edge time in `shots.npz` (run, vin, shot and a1_edge_ms only; full run name, exactly one row each). Per
voltage and hump group (P01 and P02 of two-hump labels; the hump of one-hump labels, kept in the P01 column,
`diagnostics/validate_v24_hump_state.py:133`) it fits hump time against A1's edge time with a straight line
(least squares by hand: slope and its standard error) and counts the humps at 14.9–15.1 ms. Slope 0 = fixed
scope time, slope 1 = moves with A1. Reading fixed before the run: P01 slope at most 0.3 with both reference
slopes (P02, one-hump hump) at least 0.7 = background; P01's slope within two standard errors of P02's =
converter C; a reference below 0.7 = no verdict.

**Expect (observed 2026-12-01):** 1,826 two-hump, 558 one-hump and 8 no-hump T1 labels, all matched, all with
an A1 edge. Slope ± standard error, then the humps at 14.9–15.1 ms:

| vin | P01 of two-hump labels | P02 of two-hump labels | hump of one-hump labels |
|---|---|---|---|
| 9 V | 0.213 ± 0.025, 0 of 454 | 0.225 ± 0.025, 0 of 454 | 0.747 ± 0.046, 0 of 144 |
| 10 V | 0.074 ± 0.023, 303 of 324 | 0.484 ± 0.030, 0 of 324 | 0.239 ± 0.052, 105 of 268 |
| 11 V | 0.094 ± 0.026, 461 of 523 | 0.252 ± 0.024, 0 of 523 | 0.783 ± 0.069, 30 of 73 |
| 12 V | 0.094 ± 0.025, 456 of 525 | 0.272 ± 0.024, 0 of 525 | 0.714 ± 0.067, 29 of 73 |

By the pre-set reading: no verdict at any voltage (P02's slope is below 0.7 everywhere). Outside it: P01 lies
at 14.9–15.1 ms in 1,220 of 1,372 two-hump labels at 10–12 V (89 %); at 9 V, where the rule fits no ripple
(`lvr_tester/ml/train/p0_window.py:7`), P01 also stays at a fixed scope time, at about 15.35–15.5 ms while
A1's edge spans about 16.2–17.7 ms (read off the figure). My decision: the 15.0 ms hump is converter C; the
rule labels stand. These times are measured on the T1 shots only, not checked before vs after burn-in, and are
not a rule: no label rule, window or read-out uses a fixed time; the P0 window sits at A1's edge
(`lvr_tester/ml/train/p0_window.py:20-23`). Outputs `scratch/2026-12-01_hump_clock_lock.png`,
`scratch/2026-12-01_hump_clock_lock.log`; script `diagnostics/test_hump_clock_lock.py` (new).
