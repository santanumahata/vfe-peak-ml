# VFE-board QC peak finding (ML) — Runbook (detail), steps 125–130: m17 Phase 2 (burn-in shifts & RC inversion), Phase 3 (forward waveform model), local summary & Google Doc Tab 6

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02, continuing my burn-in RC study (m17) from step 124 (design:
`workflow/pseudocode/2026-12-02_m17_phase2_shifts_rc.md`, `workflow/pseudocode/2026-12-02_m17_phase3_forward.md`,
`workflow/pseudocode/chain.md`). Nothing in the tester is edited or shipped; all real data and outputs under
`outputs/real/m17_burnin_rc/` stay local and git-ignored; only runbook documentation is committed and pushed.

---

### 125. EOS pull and Phase-2 run manifest & pairing (`m17_phase2_manifest.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/m17_phase2_manifest.py \
  > outputs/real/m17_burnin_rc/logs/b2_phase2_manifest.log 2>&1
```

**What it does:**
- After syncing the newest confirmed EOS runs (`837` new regular files, `327.7 MB`, `b1_pull.log`) into
  `data/eos_2026-12-02_m17/results/`, inventories all confirmed runs, checks every `C1`/`C4` `.trc` file's size and
  sha256 against the run YAML, tags runs appearing in `outputs/real/m14_all_runs/shots.npz` (`train` split) as
  in-sample vs held-out, and builds paired tables (`burnin`, `incoming_repeat`, `burnin_repeat`, `bench_day`, and
  `bench_15d` = bench runs `15.0 ± 2.0 d` apart) in `outputs/real/m17_burnin_rc/phase2/{runs.csv, pairs.csv,
  manifest_meta.json}`.

**Expect (observed 2026-12-02, `b2_phase2_manifest.log`, `manifest_meta.json`):**
- `n_runs: 253` (`125 incoming_A`, `108 burnin_A`, `20 bench_check`), `runs_not_confirmed: []`,
  `n_traces_ok: 10120 / 10120`, `runs_with_bad_traces: []`, `board_B_values: ['LVR5B-0001']`, `n_in_sample_runs: 189`.
- Pairs: `105 burnin` (gap `14.901–15.192 d`, median `15.028 d`; `8` held-out pairs: `LVR5A-00228`, `00291`,
  `00303`, `00713`, `00916`, `01303`, `01382`, `01409`), `12 incoming_repeat` (median `0.018 d`), `3 burnin_repeat`
  (`0.004 d`), `19 bench_day` (`1.031 d`), `10 bench_15d` (`13.979–16.837 d`, median `14.928 d`).

---

### 126. Phase-2 answers across all 253 runs (`m17_phase2_answers.py`)

**Known-good command:** in vfe-peak-ml:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 micromamba run -n $ENV python -u \
  diagnostics/m17_phase2_answers.py > outputs/real/m17_burnin_rc/logs/b3_phase2_answers.log 2>&1
```

**What it does:**
- Runs all `5,060` shots (`1,265` per voltage) of the `253` runs through the stock finder, all 18 P0 networks on one
  shared Card-network call per shot (ripple key `blind` for all, `stage` for the six ripple-score networks), stock
  `v2.4`, and the step-124 `R3` ensemble (`15` networks), snaps every landmark to the raw trace maximum within
  `±0.02 ms`, and computes stock `measure_at` widths and amplitudes into
  `outputs/real/m17_burnin_rc/phase2/{shots.npz, shots.csv, shots_meta.json}`.
- Post-rename smoke check (`py_compile` + module import) passed (`import ok: 7 ('blind', 'stage')`).

**Expect (observed 2026-12-02, `b3_phase2_answers.log`, `shots_meta.json`):**
- `n_runs: 253`, `n_shots: 5060`, `card_fingerprint: 583c40373de9...`, `finder_four_peaks: 4961`,
  `card_peaks_missing: 60`, `snap_check: 20,180 card peaks compared, largest |mine - measure_at| = 0.0 ms`,
  `ensemble_state_blind: {two: 3151, merged: 1872, none: 17, no_window: 20}`,
  `shots_state_changed_by_stage_key: 1`, runtime `752.1 s` (24 processes).

---

### 127. Phase-2 burn-in shifts, controls, Tower-2 drift & widths (`m17_phase2_shifts.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/m17_phase2_shifts.py \
  > outputs/real/m17_burnin_rc/logs/b4_phase2_shifts.log 2>&1
```

**What it does:**
- Computes before-vs-after timing shifts per pair and voltage across four references (`mid = (A2+B2)/2`, `A2`, `B2`,
  `none` = raw scope time) plus intra-card gaps (`B1 − A1`, `B2 − A2`, `P02 − P01`, `A1 − P02`), shot-bootstrap
  uncertainties (`2,000` draws), 18-network model spread, pooled control floors (`1.4826 × MAD` over
  `incoming_repeat`, `burnin_repeat`, `bench_day`), `bench_15d` checks, width/amplitude ratios, `v2.4`/finder/stage-key
  cross-checks, and four plots (`shifts_tower1_reference_{mid,none}.png`, `shifts_tower2_stability.png`,
  `shifts_widths_amplitudes.png`).

**Expect (observed 2026-12-02, `b4_phase2_shifts.log`, `shift_population.csv`, `floors.csv`, `shift_summary.json`):**
- **P0 two-hump collapse (`525` shots/V across `105` burn-in pairs):** `two` drops `9V 79.24 → 38.10%`,
  `10V 68.76 → 8.76%` (`merged 31.05 → 89.52%`), `11V 90.67 → 60.19%`, `12V 91.24 → 61.14%`; clean paired two-hump
  counts `n = 41 / 11 / 68 / 71`, paired `merged` counts `n = 13 / 39 / 11 / 11`.
- **Tower-1 burn-in shifts (medians, ms, 9 / 10 / 11 / 12 V):**
  - `A1` (`n = 105`): `mid` `−0.380 / −0.243 / −0.237 / −0.157` (floor `0.030`); `none`
    `−0.540 / −0.376 / −0.354 / −0.250` (floor `0.031`).
  - `B1` (`n = 105`): `mid` `−0.706 / −0.564 / −0.551 / −0.541` (floor `0.025`, `105/105` beyond); `none`
    `−0.819 / −0.659 / −0.609 / −0.624` (floor `0.029`).
  - `B1 − A1` (reference-free, `n = 105`): `−0.312 / −0.309 / −0.300 / −0.372` (floor `0.012`, `104–105/105` beyond;
    `bench_15d` `−0.020 / −0.019 / −0.016 / +0.013`).
  - `P01 (C)` (`n = 41/11/68/71`): `mid` `+0.030 / +0.091 / +0.117 / +0.121`; `none`
    `+0.008 / +0.021 / +0.019 / +0.024`.
  - `P02 (D)` (`n = 41/11/68/71`): `mid` `−0.237 / −0.194 / +0.059 / +0.049`; `none`
    `−0.270 / −0.215 / −0.030 / −0.029`.
  - `merged (C+D)` (`n = 13/39/11/11`): `mid` `−0.073 / −0.232 / −0.338 / −0.320`; `none`
    `−0.120 / −0.238 / −0.319 / −0.321`.
- **Tower-2 15-day drift (`bench_15d`, `floors.csv`):** in scope time, `A2` drifts `−0.0890 ms`, `B2` drifts
  `−0.1281 ms`, `B2 − A2` drifts `−0.0330 ms` (while bench Tower-1 stays near zero: `A1 +0.0200 ms`, `B1 +0.0089 ms`),
  adding `~+0.12–0.13 ms` to `mid`-referenced Tower-1 shifts. In burn-in pairs, `B2 − A2` shifts
  `−0.0394 / −0.0394 / −0.0428 / −0.0424 ms` (`floor = 0.0105 ms`).
- **Widths, amplitudes & outlier:** `A1` width `−6.50 / −5.40 / −4.40 / −2.46%`; `B1` width
  `+0.13 / −0.62 / −1.31 / +20.12%` (12 V overlap jump; `B1` amplitude `+5.66%`); `B2` width `−2.35` to `−1.52%`;
  same-day control outlier `LVR5A-00955` (`incoming_repeat`, `01138 → 01146`, `0.018 d`): `A1|mid = +0.677 / +0.704 /
  +0.701 / +0.658 ms`.

---

### 128. Phase-2 enable-RC capacitance inversion (`m17_phase2_rc.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/m17_phase2_rc.py \
  > outputs/real/m17_burnin_rc/logs/b5_phase2_rc.log 2>&1
```

**What it does:**
- Maps each pair's turn-on shift into `ΔC/C = τ_1/τ_0 − 1` under ASSUMED first-order RC circuit constants (`τ dV/dt +
  V = Vin(t)` integrated on each shot's `10 µs` C1 trace, firing at `V_th = r × median_before Vin(t_th)`, fixed
  `apex = fire + δ`, `R = 100 kΩ` cancels in `ΔC/C`), sweeping `r ∈ {0.1, 0.3, 0.5, 0.7, 0.9}` × `δ ∈ {0.0–1.5} ms`
  for `ref` and `abs` (`165,480` rows), runs cross-voltage `χ²/dof` and width scaling (`H0` vs `H1`) tests, and plots
  `rc_{dcc_per_converter,cross_voltage,sensitivity_r_delta,width_test}.png`.
- Visual inspection caught overlapping per-panel x-axis labels in `rc_sensitivity_r_delta.png`;
  `diagnostics/m17_phase2_rc.py:555` was updated to a shared `figure.supxlabel(...)` and `rc_sensitivity_r_delta.png`
  replotted cleanly from `rc_population.csv`.

**Expect (observed 2026-12-02, `b5_phase2_rc.log`, `rc_population.csv`, `rc_crossvoltage_totals.csv`, `rc_width_test.csv`):**
- Checks 4–5 ok: IIR vs closed-form `< 1e-9 V`; synthetic `+2.000%` recovered as `+2.000004%` (analytic `+1.9915%`);
  `0` unsolved burn-in shots at `(0.5, 1.0)` and `(0.1, 1.0)`.
- **Nominal `(r = 0.5, δ = 1.0 ms)` ASSUMED (`ΔC/C`, %, 9 / 10 / 11 / 12 V):**
  - `A (A1) ref`: `−3.59 / −3.00 / −3.31 / −2.37` (`abs`: `−5.07 / −4.41 / −4.73 / −3.55`)
  - `B (B1) ref`: `−5.42 / −5.34 / −6.21 / −6.70` (`abs`: `−5.88 / −5.80 / −6.78 / −7.54`)
  - `C (P01) ref`: `+0.28 / +1.12 / +1.59 / +1.40` (`abs`: `−0.09 / +0.21 / +0.04 / +0.04`)
  - `D (P02) ref`: `−2.70 / −2.95 / +0.69 / +0.44` (`abs`: `−2.93 / −3.47 / −0.61 / −0.65`)
  - Tower-2 closure (`abs`): `A2 −0.45 / −0.22 / −0.27 / −0.43` (`χ²/dof 1.40`), `B2 −0.40 / −0.28 / −0.28 / −0.42`
    (`χ²/dof 0.93`).
- **Cross-voltage consistency (`δ = 1.0 ms`):** fails at `r = 0.5` (`ref χ²/dof`: `A 9.72`, `B 17.57`, `C 4.57`,
  `D 15.02`); grid minimum at edge `r = 0.1` (`A 3.64`, `B 2.05`, `C 4.44`, `D 8.80`; `A ref −3.25 / −2.71 / −2.77 /
  −1.89%`, `B ref −4.19 / −3.80 / −4.65 / −4.86%`), **but** `r = 0.1` inflates per-card `median_dcc_error` by `2–4×`
  (`0.40–0.57%` vs `0.14–0.33%`) and control scatter by `3–5×` (`0.65–1.38%` vs `0.21–0.47%`), lowering `χ²` partly
  via a larger denominator `σ²`.
- **Width scaling (`n = 420`, `r = 0.5, δ = 1.0 ms`):** `A1` prefers `H1` (`med |resid| 2.03%` vs `H0 4.84%`); `B1`
  prefers `H0` (`1.73%` vs `5.84%`).

---

### 129. Phase-3 forward temperature → drift → waveform model (`m17_phase3_forward.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/m17_phase3_forward.py \
  --threshold-fraction 0.5 --latency-ms 1.0 \
  > outputs/real/m17_burnin_rc/logs/b6_phase3_forward_threshold_fraction_0.5_latency_1.0ms.log 2>&1
micromamba run -n $ENV python -u diagnostics/m17_phase3_forward.py \
  --threshold-fraction 0.1 --latency-ms 1.0 \
  > outputs/real/m17_burnin_rc/logs/b6_phase3_forward_threshold_fraction_0.1_latency_1.0ms.log 2>&1
```

**What it does:**
- Drives ASSUMED Arrhenius logarithmic (`E_a = 0.7 eV`, `t_0 = 1 h`) and cycle-count power (`m = 0.5`) drift laws with
  an ASSUMED 10-cycle thermal profile (`25 → 80 → 25 °C`, `90.0 h`, `t_eq = 65.2425 h`), calibrates amplitudes in
  leave-one-card-out over all `105` burn-in pairs (`420` rows; `8` held-out pairs reported separately), computes
  predicted shifts on each card's before `Vin(t)`, and warps the before median waveform (`shift_only` and
  `shift_rescale`).
- Two fixes applied after the initial `r = 0.5` probe (`scratch/2026-12-02_m17_phase3_roundtrip_probe.py`):
  1. Non-monotone `shift_rescale` warps (`m17_phase3_forward.py:292-293`) fall back to `predictions["shift_only"]`
     instead of unshifted `before_wave`.
  2. `p0_window` upper bound (`m17_phase3_forward.py:45-46, 294-299`) capped at
     `min(before["A1"] - 0.3, before["A1_start"] - 0.05) ms`.

**Expect (observed 2026-12-02, `b6_phase3_forward_threshold_fraction_{0.5,0.1}_latency_1.0ms.log`):**
- Checks 1–2 ok (`zero warp = input`; `+0.1 ms` shift preserves apex/height), Check 3 assert pass, `420` rows each.
- **`(r = 0.5, δ = 1.0 ms)` ASSUMED:** `non-monotone warps {'shift_only': 0, 'shift_rescale': 23}`; targets
  `P01 +1.417%, P02 −0.417%, A1 −3.077%, B1 −5.963%`; `a1b1_window` LOO median gain (`9/10/11/12 V`):
  `shift_only` `77.5 / 75.9 / 68.9 / 67.9%`, `shift_rescale` `78.7 / 78.8 / 78.1 / 76.0%` (held-out `76.2 / 74.8 /
  78.9 / 78.3%`); `A1 |error|` `0.048 / 0.057 / 0.045 / 0.125 ms`, `B1 |error|` `0.121 / 0.097 / 0.028 / 0.044 ms`;
  `A1 / B1 |roundtrip|` `0.037–0.039 / 0.027–0.044 ms` (closes to `+0.0003 / −0.0011 ms` at 10 V when using `after Vin`).
- **`(r = 0.1, δ = 1.0 ms)` ASSUMED:** `non-monotone warps {'shift_only': 0, 'shift_rescale': 34}`; targets
  `P01 +1.518%, P02 +0.239%, A1 −2.704%, B1 −4.270%`; `a1b1_window` LOO median gain: `shift_only`
  `62.1 / 69.8 / 60.5 / 62.7%`, `shift_rescale` `68.2 / 76.4 / 67.7 / 69.4%` (held-out `72.2 / 79.5 / 69.9 / 72.8%`);
  `B1 |error|` improves at 9–10 V (`0.090 / 0.049 ms`), **but** `A1 / B1 |roundtrip|` jumps `4–5×` to
  `0.120–0.193 / 0.120–0.229 ms`.
- **Visual overlay caveat:** in `overlays_held_out_{1,2}.png`, the measured `after` waveform's `+1.2 A` `A1` rising
  cliff moves `~0.25–0.38 ms` earlier than `before["A1_start"]`, entering the tail of `p0_window`; `shift_rescale`'s
  `p0_window` gain (`63–73%` vs `20–32%` `shift_only`) tracks that rising cliff, not P0-hump shape fidelity.

---

### 130. Local Phase 1–3 summary and private Google Doc Tab 6 (`Burn-In Shifts, RC Capacitance & Forward Model`)

**Known-good command:** in vfe-peak-ml:
```bash
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json \
  > scratch/gdoc_tab6_m17_before.json
micromamba run -n $ENV python -u scratch/build_tab6_m17_burnin_rc.py \
  > scratch/build_tab6_m17_burnin_rc.log 2>&1
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json \
  > scratch/gdoc_tab6_m17_after.json
micromamba run -n $ENV python -u scratch/verify_tab6_m17_burnin_rc.py
gdocs readonly export 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --tab t.wf7g3n7e5u7 \
  --format pdf --output scratch/gdoc_tab6_m17_preview.pdf
```

**What it does:**
- Writes the local first-person Phase 1–3 study summary `outputs/real/m17_burnin_rc/summary.md` (git-ignored) and
  creates Tab 6 (`t.wf7g3n7e5u7`, `"Burn-In Shifts, RC Capacitance & Forward Model"`, index 5) on the private Google
  Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`, leaving Tabs 1–5 and Google Slides untouched; no permission
  changes).
- `scratch/build_tab6_m17_burnin_rc.py` loads every table cell directly from `outputs/real/m17_burnin_rc/{phase1,
  phase2,phase3}/`, audits all strings for clean-text discipline (first-person singular, zero internal paths/scripts/
  forbidden tokens), populates 6 styled tables (`table_col_widths` summing to `750`), 5 sections, caveats/hardware
  inputs needed, and 16 figure captions, then uploads all 16 visually inspected plots (8 Phase-2 + 4 Phase-3 `r = 0.5`
  + 4 Phase-3 `r = 0.1`) at `468 pt` width with `1.6 s` spacing and retry backoff.
- `scratch/verify_tab6_m17_burnin_rc.py` diffs pre/post JSON snapshots across Tabs 1–5 (separating rotating
  `.contentUri` leaves), checks every live Tab 6 table row against disk, confirms all 16 captions + `468 pt` inline
  images in order, and audits live text.

**Expect (observed 2026-12-02):**
- Batch audit: `0 violations across 583 items, 49 ops`; Tab 6 created as `t.wf7g3n7e5u7` (index 5).
- Live verifier (`verify_tab6_m17_burnin_rc.py`): `0` structural AST diffs across all 5 untouched tabs (`t.0`,
  `t.s2z0078fs0km`, `t.n8mufxadfja8`, `t.k72t4l728sy5`, `t.wjw1v2x1f5mp`), **`105 / 105`** live checks passed
  (`6 / 6` tables, `16 / 16` figures + `468 pt` inline images), `0` clean-text violations, `0` forbidden-token hits
  on live Tab 6 plain text (`scratch/tab6_m17_live.txt`, `25,971` bytes).
- Exported Tab 6 PDF (`scratch/gdoc_tab6_m17_preview.pdf`, `17` letter pages, `4.0 MB`) rendered with `pdftoppm` and
  visually inspected: all tables, captions, and 16 embedded plots crisp and unclipped.
