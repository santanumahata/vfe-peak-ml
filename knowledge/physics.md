# Physics — the input-current trace

- Five landmarks per shot: P0, then P1–P4 = A1, B1, A2, B2. The finder reports A1–B2; P0 is
  not one of its four peaks. Source: `src/real_data.py` docstring; `docs/RUNBOOK_vfe_peak_ml-DETAIL.md` Conventions.
- P0 in my labels = the peak just before A1: from the last bin before A1 below 0.4 × A1's
  height, walk back to the local maximum. Source: `src/real_data.py:30` (`RISE_FRAC = 0.4`), `src/real_data.py:36` (`p0_before_a1`).
- The P0 → A1 gap depends on the input voltage, so fixed-window P0 rules fail. Source:
  `docs/RUNBOOK_vfe_peak_ml-DETAIL.md` Gotchas (fixed-window P0 rule).
- Traces are averaged into 50-sample bins (10 µs at 200 ns spacing) and padded to 5120 bins.
  Source: `src/real_data.py:28-29`.
- The finder's peak time is the highest raw sample inside the peak; its start is the onset.
  Source: `docs/RUNBOOK_vfe_peak_ml-DETAIL.md` Conventions ("Real labels = the finder's output").
- P01 and P02 are the humps of converters C and D of card A. Cards A and B each carry converters C, D, A, B,
  which I describe as delayed RC circuits. Source: my statement of 2026-12-01;
  `workflow/pseudocode/2026-12-01_hump_state_readout.md:9`.
- At 10–12 V the current before A1 carries a sawtooth ripple at fixed scope times: period 0.695–0.710 ms,
  rise 0.21–0.23 ms, straight fall (not an RC exponential), 14 shots. At 9 V the label rule fits no ripple.
  Source: `docs/RUNBOOK_vfe_peak_ml-DETAIL-steps-103-105.md` step 104; `lvr_tester/ml/train/p0_window.py:6-7`.
- On the T1 shots, P01 (converter C) stays at a fixed scope time while A1's edge moves: slope of P01 time
  against A1's edge 0.074–0.094 at 10–12 V and 0.213 at 9 V (P02: 0.225–0.484), 2,392 shots. At 10–12 V P01
  lies at 14.9–15.1 ms in 89 % of two-hump labels, just after the ripple trough at 14.50–14.62 ms, where it
  can look like a ripple pulse. A measurement, not a rule: no label rule, window or read-out uses a fixed time (all
  measure from A1's edge). Source: `docs/RUNBOOK_vfe_peak_ml-DETAIL-steps-103-105.md` steps 104–105;
  `lvr_tester/ml/train/p0_window.py:20-23`.
- Across 105 burn-in pairs (median gap 15.03 d), Card-A converters shift earlier after burn-in at 9–12 V: A1
  −0.380 / −0.243 / −0.237 / −0.157 ms (mid = (A2+B2)/2; scope time −0.540 to −0.250 ms), B1 −0.706 / −0.564 /
  −0.551 / −0.541 ms (scope −0.819 to −0.609 ms), and reference-free gap B1 − A1 −0.312 / −0.309 / −0.300 / −0.372 ms
  (floor 0.012 ms). P0 two-hump share collapses after burn-in (10 V: 68.8% → 8.8%, merged 31.1% → 89.5%), while
  15-day bench checks show the fixed Tower-2 card LVR5B-0001 drifts earlier in scope time (A2 −0.089 ms, B2 −0.128 ms,
  B2 − A2 −0.033 ms), biasing mid-referenced Tower-1 shifts by ~+0.12–0.13 ms. Source:
  `docs/RUNBOOK_vfe_peak_ml-DETAIL-steps-125-130.md` (step 127);
  `outputs/real/m17_burnin_rc/phase2/{shift_population.csv,floors.csv,shift_summary.json}`.
- LVR v5A enable networks (one `bPOL12V` per converter; its EN pin carries an internal 15 kΩ pull-down). C
  (`IC1_C`) and D (`IC1_D`) take EN from VIN through 10 kΩ, with 1.4 kΩ and 4.7 µF to ground: the same parts in
  both. A (`IC1_A`) takes EN from C's 1.26 V output `V1P2_FE` through 1 kΩ with 0.47 µF; B (`IC1_F`) takes it from
  `V1P2_FE` through 1 kΩ with 2.2 µF. Outputs: C 1.26 V, D 2.57 V, A 1.26 V, B 2.57 V. So C is first in the chain
  and A, B start only after C's output is up. Source: `knowledge/LVR_v5A.pdf` pages 2–5 (C's output to `V1P2_FE`:
  page 3).
- Enable capacitors: LVR5A A = Murata GRT155R60J474KE01 (0.47 µF, X5R, 1.18 V at 12 V), B = Murata
  GRT155R60J225KE01 (2.2 µF, X5R, 1.18 V), C and D = KYOCERA AVX KAM05CT70J475K (4.7 µF, X7T, 1.36 V); LVR5B uses
  KAM05CT70J475K in all four positions. No aging rate is published for X7T or for these three parts. Source: my
  burn-in Google Doc 1n8SPHeCQIriWIuF81mu-hzGs7qO-A3s7CkZIcdj8Oq0, part table.
- Schematic letters: the sheets are `LVR_chA`, `LVR_chC`, `LVR_chD` and `LVR_chB/F` (file `LVR_chF.kicad_sch`), so
  the schematic's F is channel B. The connector signal names are swapped in pairs: `IC1_C` drives `PGOOD_D`,
  `IC1_D` `PGOOD_C`, `IC1_A` `PGOOD_F`, `IC1_F` `PGOOD_A`. That the analysis letters A, B, C, D follow the sheet
  names is my assumption, not checked. Source: `knowledge/LVR_v5A.pdf` pages 1–5.
- Step 128's RC inversion charges every converter's node toward VIN ("tau_k dV_k/dt + V_k = Vin(t)"): that matches
  C and D, not A and B, whose EN is driven from `V1P2_FE`. Source: `outputs/real/m17_burnin_rc/phase2/rc_parameters.json`
  (`model`); `knowledge/LVR_v5A.pdf` pages 2 and 5.
- Finder peak 0 against the nearest hump the tester pair (`cr_median_s1` + `all_runs_s1`) names, on all 11,704 shots
  of `outputs/real/m8_v2_0/shots.npz`: |gap| p50 0.0026, p90 0.0078, p95 0.0155, p99 0.6731 ms; 270 shots (2.3 %) in
  82 of 583 runs beyond 0.2 ms. My reading of the gap galleries: gaps up to about 0.1 ms are the same hump (finder on
  its flank, pair on its top), beyond 0.2 ms different features. Source:
  `scratch/2026-12-09_tolerance/finder_vs_pair_gap.log:4-11`; `scratch/2026-12-09_tolerance/gap_band_gallery*.pdf`
  (viewed 2026-12-09); runbook step 158.
