# VFE-board QC peak finding (ML) — Runbook (detail), steps 131–133: RC schematic, balanced ratio & P0–A1–B1 plots, 10×/20× extrapolations, refined KCL superposition & Google Doc Tabs 6–8

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02, continuing my burn-in RC study (m17) from step 130. Nothing in the tester is edited or shipped;
all real data and outputs under `outputs/real/m17_burnin_rc/` remain local and git-ignored; only runbook
documentation is committed and pushed.

---

### 131. Local CircuiTikZ RC schematic, balanced ratio / `P0, A1, B1` overlays, and `10×` / `20×` extrapolations

**Known-good command:** in vfe-peak-ml:
```bash
pdflatex -interaction=nonstopmode -output-directory=scratch scratch/m17_rc_circuit_diagram.tex && \
pdftoppm -png -r 220 -singlefile scratch/m17_rc_circuit_diagram.pdf \
  outputs/real/m17_burnin_rc/phase2/plots/rc_circuit_and_forward_diagram
micromamba run -n $ENV python -u diagnostics/m17_phase3_forward.py --threshold-fraction 0.5 --latency-ms 1.0 \
  > outputs/real/m17_burnin_rc/logs/b6_phase3_forward_threshold_fraction_0.5_latency_1.0ms.log 2>&1
micromamba run -n $ENV python -u diagnostics/m17_phase3_forward.py --threshold-fraction 0.1 --latency-ms 1.0 \
  > outputs/real/m17_burnin_rc/logs/b6_phase3_forward_threshold_fraction_0.1_latency_1.0ms.log 2>&1
micromamba run -n $ENV python -u scratch/m17_phase3_10x_burnin.py \
  > outputs/real/m17_burnin_rc/logs/b7_phase3_10x_extrapolation.log 2>&1
micromamba run -n $ENV python -u scratch/m17_phase3_20x_burnin.py \
  > outputs/real/m17_burnin_rc/logs/b8_phase3_20x_extrapolation.log 2>&1
```

**What it does:**
- Renders the parallel enable-RC circuit schematic and deterministic five-step Phase-3 forward pipeline locally with
  `pdflatex` (`circuitikz`) + `pdftoppm` (`rc_circuit_and_forward_diagram.png`, zero external diagram services).
- Updates plotting only in `diagnostics/m17_phase3_forward.py` (`plot_overlay_with_ratio`, `plot_overlays`,
  `plot_residuals`; zero numerical changes): attaches bottom `Measured after / Best predicted (shift + width rescale)`
  ratio strips (`1.0` dashed line, `±10%` band, masking bins `< 0.05 A`) to every overlay, splits the 8 held-out
  cards into 4 balanced 2-card figures (`overlays_held_out_{1..4}.png`, `~1.6:1` per panel), adds 2 balanced `2×2`
  continuous Card-A figures (`overlays_held_out_p0_a1_b1_{1,2}.png` spanning `P0, A1, B1` together), and adjusts
  `forward_residuals.png` to `10.6 × 5.2 in`.
- Propagates the calibrated Arrhenius logarithmic (`E_a = 0.7 eV, t_0 = 1 h`) and cycle-count power (`m = 0.5`) laws
  (`ASSUMED`) at nominal `r = 0.5, δ = 1.0 ms` (`ASSUMED`) across all `105` burn-in cards (`420` rows) to `10×`
  (`100` cycles = `900 h`, `t_eq = 652.43 h`) and `20×` (`200` cycles = `1,800 h`, `t_eq = 1,304.85 h`), emitting
  JSON summaries (`extrapolation_{10x,20x}_summary.json`) and balanced `2`-card waveform + ratio figures.

**Expect (observed 2026-12-02, `b7_phase3_10x_extrapolation.log`, `b8_phase3_20x_extrapolation.log`):**
- **`10×` (`900 h`, `ASSUMED`):** Arrhenius log scales `1.5458×` (`ΔC/C`: `P01 +2.19%, P02 −0.64%, A1 −4.76%, B1
  −9.22%`; `A1` `−0.558 / −0.447 / −0.402 / −0.390 ms`, `B1` `−1.332 / −1.062 / −0.869 / −0.806 ms`, `B1 − A1` gap
  `1.013–1.514 ms`, `0/420` `B1 ≤ A1` crossings, `0/420` non-monotone `shift_only`); cycle power `N^0.5` scales
  `3.1623×` (`A1 −9.73%, B1 −18.86%`; `B1 − A1` gap collapses to `0.256 / 0.509 / 0.749 / 0.924 ms`, `1/420` `B1 ≤ A1`,
  `55/420` non-monotone `shift_only`, `420/420` non-monotone `shift_rescale`).
- **`20×` (`1,800 h`, `ASSUMED`):** Arrhenius log scales `1.7110×` (`A1 −5.27%, B1 −10.20%`; `A1` `−0.616` to `−0.431 ms`,
  `B1` `−1.482` to `−0.902 ms`, `B1 − A1` gap `0.922–1.456 ms`, `0/420` crossings or non-monotone `shift_only`);
  cycle power scales `4.4721×` (`A1 −13.76%, B1 −26.67%`; `A1` `−1.570` to `−1.140 ms`, `B1` `−3.651` to `−2.566 ms`,
  `B1 − A1` gap inverts negative at 9 V to `−0.291 ms` [`104/105 = 99%` reversing] and collapses to `+0.047 ms` at 10 V
  [`27/105 = 26%`]; totals `/420`: `131` `B1 ≤ A1`, `267` `P01 ≥ P02`, `1` `A1 ≤ P02`, `364` non-monotone `shift_only`,
  `420` non-monotone `shift_rescale`).

---

### 132. Residual forensics, two-batch step discovery, V-dependent `ΔC/C(V)` & Kirchhoff pulse superposition (`m17_phase3_refined.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/m17_phase3_refined.py \
  > outputs/real/m17_burnin_rc/logs/b9_phase3_refined.log 2>&1
```

**What it does:**
- Audits Phase-3 residuals across all `105` burn-in cards (`420` rows, `r = 0.5, δ = 1.0 ms` ASSUMED), splits the
  dataset by pre-burn-in batch date (`2026-11-05 → 2026-11-20` vs `2026-11-11 → 2026-11-26`), checks within-batch
  post-oven test-time drift (`t_after`) and 10 strictly pre-burn-in scope covariates via LOO standardized ridge
  regression, and benchmarks seven deterministic (zero-ML) models strictly leave-one-card-out: `baseline`, original
  `shift_only` & `shift_rescale` warps, voltage-dependent `ΔC/C(V)` warp, `V-dep. + Batch` warp, and exact telescoping
  Kirchhoff additive pulse superposition (`I_before ≡ I_pre + ΔI_P0 + ΔI_A1 + ΔI_B1 + ΔI_T2`, zero-shift identity
  asserted `< 1e-12 A`, post-B1 plateau cut `t_c3` found via `valley_time` strictly before Tower-2 `A2` rises).
- Writes `outputs/real/m17_burnin_rc/phase3/refined/{refined_summary.json, refined_per_card.csv}` and 5 balanced
  comparison plots (`refined_{batch_and_loo_benchmark, covariates_and_timing_err, 10v_overlays_comparison,
  12v_overlays_comparison, 20x_superposition_10v}.png`).

**Expect (observed 2026-12-02, `b9_phase3_refined.log`, `refined_summary.json`):**
- **Two-batch step discovery (10 V, Batch 1 `2026-11-05 → 20` `n = 56` vs Batch 2 `2026-11-11 → 26` `n = 49`):**
  - Resolves the Tower-2 drift puzzle: `abs A2/B2` is near zero in Batch 1 (`+0.003 / −0.022 ms`) and jumps sharply
    negative in Batch 2 (`−0.128 / −0.190 ms`, Mann-Whitney `p = 1.3e-18`).
  - Genuine Card-A batch shift persists after midpoint referencing and in reference-free `Δ(B1 − A1)`: `ref A1 ΔC/C`
    `−2.56% → −3.34%` (`p = 2.3e-9`), `ref B1 ΔC/C` `−4.80% → −5.69%` (`p = 1.2e-14`, IQR `0.72% → 0.37%`), `ref-free
    Δ(B1 − A1)` `−0.290 → −0.320 ms` (`p = 7.0e-6`). Within-batch `t_after` (`5.6–7.1 h` spans) shows no correlation
    (`p = 0.26, 0.91`), ruling out hour-scale room-temperature recovery.
- **Within-batch scope covariates (10 V LOO ridge):** near-zero predictive power (`A1 LOO R² = −0.022`, `B1 LOO R² =
  −0.079`; top scope feature `B1` vs `gap_B1_A1_ms` `ρ = −0.285`, `p = 0.0032`).
- **LOO `A1–B1` RMSE gain across all `105` cards (`9 / 10 / 11 / 12 V`):**
  - Original shift-only warp: `77.5 / 75.9 / 68.9 / 67.9%`; original shift+rescale warp: `78.7 / 78.8 / 78.1 / 76.0%`
    (held-out `76.2 / 74.8 / 78.9 / 78.3%`).
  - `V-dep.` warp rescale: `80.4 / 83.1 / 79.0 / 81.2%` (`B1 |err|` drops `0.121 → 0.051 ms` at 9 V, `0.097 → 0.033 ms`
    at 10 V); `V-dep. + Batch` warp rescale: `80.5 / 83.0 / 78.5 / 81.7%`.
  - **`V-dep. + Batch` Kirchhoff superposition (shift-only):** **`82.9 / 85.1 / 83.2 / 81.0%`** (rescale: `82.2 / 84.2 /
    81.7 / 79.8%`; held-out `84.1 / 85.5 / 80.9 / 77.8%`).
- **12 V B1 amplitude diagnosis & `20×` KCL superposition:** even exact KCL superposition retains `−178 mA` B1 peak
  bias at 12 V (A1 settles before B1 peaks, proving the `+5.7%` 12 V B1 surge is intrinsic); at `20×` cycle power
  (10 V), KCL superposition achieves `0/420` non-monotone failures (coalesced surge peak median `4.05 A`, 90th pct
  `4.41 A`).

---

### 133. Private Google Doc Tab 6 v4, Tab 7 (`20× Burn-In Extrapolation`), and Tab 8 (`Refined Forward Model & Superposition`)

**Known-good command:** in vfe-peak-ml:
```bash
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json \
  > scratch/gdoc_tabs678_before.json
micromamba run -n $ENV python -u scratch/update_tab6_rc_diagram_details_10x.py > scratch/update_tab6_v4.log 2>&1
micromamba run -n $ENV python -u scratch/build_tab7_m17_20x_burnin.py > scratch/build_tab7_v2.log 2>&1
micromamba run -n $ENV python -u scratch/build_tab8_m17_refined.py > scratch/build_tab8_refined.log 2>&1
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json \
  > scratch/gdoc_tabs678_after.json
micromamba run -n $ENV python -u scratch/verify_tabs678.py
```

**What it does:**
- Updates Tab 6 (`t.wf7g3n7e5u7`) in place to v4 (`8` tables, `28` balanced `468 pt` figures including Figure 5 RC
  schematic, full 6-stage non-ML Phase-3 specification + calibrated `A_k`/`B_k` Table 6, ratio overlays, `2×2`
  `P0, A1, B1` views, and Section 4.1 `10×` table + 2-card figures).
- Creates and populates dedicated Tab 7 (`t.oem4ehmb79v5`, `"20× Burn-In Extrapolation (ASSUMED)"`, index 6: `2`
  tables, `6` balanced figures) and dedicated Tab 8 (`t.s0lql8mpjbdt`, `"Refined Forward Model & Superposition"`,
  index 7: `3` tables, `5` balanced figures), leaving Tabs 1–5 and Google Slides untouched (Doc remains private).

**Expect (observed 2026-12-02, `verify_tabs678.py`):**
- Tabs 1–5 AST diff: `structural_diffs = 0` across all five untouched tabs (`t.0`, `t.s2z0078fs0km`, `t.n8mufxadfja8`,
  `t.k72t4l728sy5`, `t.wjw1v2x1f5mp`).
- Tab 6 v4 (`t.wf7g3n7e5u7`): `144/144` checks passed (`8/8` tables, `28/28` `468 pt` figures, `0` clean-text
  violations; 30-page PDF preview inspected).
- Tab 7 v2 (`t.oem4ehmb79v5`): `29/29` checks passed (`2/2` tables, `6/6` `468 pt` figures, `0` clean-text violations;
  8-page PDF preview inspected).
- Tab 8 (`t.s0lql8mpjbdt`): `40/40` checks passed (`3/3` tables, `5/5` `468 pt` figures, `0` clean-text violations;
  all 7 PDF pages visually verified).
- Forbidden-token grep across live plain text, batch JSONs, and scripts: `ALL_TABS_678_ZERO_AI_HITS`.
