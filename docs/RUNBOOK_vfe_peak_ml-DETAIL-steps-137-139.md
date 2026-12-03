# VFE-board QC peak finding (ML) — Runbook (detail), steps 137–139: literature-driven extrapolation tests, per-model Before/After/Predicted overlays, and Google Doc Tab 9

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-03, continuing my burn-in RC study (m17) from step 136. Nothing in the tester is edited or shipped; all
real data, summary JSONs, plots, equation cards, and PDF previews under `outputs/real/m17_burnin_rc/` and `scratch/`
remain local and git-ignored; only runbook documentation is committed and pushed.

---

### 137. Phase-4 literature-driven extrapolation and real-data signature tests (`m17_phase4_lit_extrapolation_tests.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/m17_phase4_lit_extrapolation_tests.py
```

**What it does:**
- Runs closed-form algebraic self-checks before touching real waveforms: re-integrates the step-134 smooth `10`-cycle
  `80 °C` `ASSUMED` thermal profile (`t_eq(1×, 0.7 eV)`), verifies exact `1×` normalization of both logarithmic and KWW
  multipliers, confirms the unsaturated KWW limit (`S_∞ → ∞, β = 0.5` → `√20`), and re-checks the Phase-3 RK4 nonlinear
  `C(V)` solver accuracy.
- **Test 1 — Pre-burn-in shelf-age (`t_pre` at `25 °C`) & `E_a` identifiability + `%/decade` consistency:** maps room-temp
  shelf age `t_pre ∈ {1 h, 1 d, 7 d, 15 d, 30 d, 90 d, 180 d}` onto the `80 °C` Arrhenius clock via
  `AF(80 °C / 25 °C) = exp[(E_a/k_B)(1/T_amb − 1/T_ref)]` (`69.63` at `E_a = 0.7 eV`) over `E_a ∈ [0.5, 1.2] eV`,
  computing `2× / 1×` and `20× / 1×` multipliers and the implied aging rates `k_A1`, `k_B1` (`%/dec`) required to match
  my `10 V` `1×` median shifts (`A1 −2.50%`, `B1 −5.13%`) against published zero-bias X7R (`1.0–2.5%/dec`) and Y5V/Z5U
  (`5–7%/dec`) bands.
- **Test 2 — KWW stretched-exponential `0× → 20×` KCL morphing (`105` cards, `10 V`):** propagates six `1×`-anchored
  aging laws (`kww_tight`, `log_nominal_1h`, `kww_broad_b03`, `kww_moderate`, `log_shelf_30d`, `power_ceiling`) through
  monotone-free `V-dep.+Batch` Kirchhoff additive pulse superposition (`0/105` KCL failures).
- **Test 3 — Real-data literature signatures:**
  - **3a (`bench_15d`):** inverts observed 15-day room-temperature drift on the Tower-1 bench card (`A1 −0.17%`,
    `B1 −0.34%`, avg `−0.25%`) and fixed Tower-2 `LVR5B-0001` (`A2 −1.00%`, `B2 −0.90%`, avg `−0.95%`) into implied
    board ages under `2.0%/dec` X7R room-temperature logarithmic aging.
  - **3b (`420`-row strict LOO RK4 from `κ_0 = 0.05 V⁻¹`):** benchmarks `M1` static NL-`C(V)` (`1`-param `ΔC_0/C_0`,
    Batch), `M2` aged NL-`C(V)` (`ΔC_0/C_0 + Δκ_bias`), `M3` static NL-`C(V)` + linear enable latency `Δδ(V)`, and `M4`
    full `V-dep.+Batch` reference across all `420` card-voltage rows.
- **Test 4 — Experimental design power (`2× / 3×` & `150 °C` de-aging):** uses my empirical `105`-card `10 V`
  `Δ(B1 − A1)` spread and `0.0117 ms` control floor to compute paired and conservative unpaired `n_min(5σ)` card counts
  at `2×` and `3×` plus single-card `150 °C` de-aging (`> T_c`) recovery SNR.
- Writes `outputs/real/m17_burnin_rc/phase4_lit_tests/lit_extrapolation_tests_summary.json` and 4 `300 dpi` plots:
  `lit_test1_shelf_age_identifiability.png`, `lit_test2_kww_vs_log_kcl_morphing.png`,
  `lit_test3_real_data_signatures.png`, and `lit_test4_2x_3x_discriminating_power.png`.

**Expect (real 1-week curve, `t_eq(1×, 0.7 eV) = 34.71 h`; Test 1–2 values copied 2026-12-03 from Doc 2 Tab 4 Tables 6–7,
not re-read from `outputs/real/m17_burnin_rc/phase4_lit_tests/lit_extrapolation_tests_summary.json`):**
- **Analytic checks:** the residuals below were recorded on the earlier trapezoid curve (`t_eq = 54.588236 h`) and have
  not been re-recorded for the real curve: `log_scale_1x_err = 0.0`, `log_scale_20x_diff_vs_phase3 = 6.7e-15`,
  `kww_scale_1x_err = 0.0`, `kww_unsaturated_20x_err = 7.8e-7`, `kww_asymptote_err = 0.0`,
  `rk4_nl_cv_step_max_err_V = 5.7e-12 V`, `rk4_nl_cv_zero_limit_err_V = 2.4e-10 V`.
- **Test 1 (`E_a = 0.7 eV` `ASSUMED`, `AF = 69.63`, `t_eq = 34.71 h`; 10 V 1× shifts `A1 −2.50%`, `B1 −5.13%`):**
  - `1 h (fresh)` (`t0_eq = 0.01 h`, `3.38 dec`): `2× = 1.089×`, `20× = 1.384×`, `k_A1 = 0.74%/dec`, `k_B1 = 1.52%/dec`.
  - `1 d` (`0.34 h`, `2.01 dec`): `2× = 1.149×`, `20× = 1.646×`, `k_A1 = 1.25%/dec`, `k_B1 = 2.56%/dec` (B1 at the upper
    edge of zero-bias X7R `1.0–2.5%/dec`).
  - `7 d` (`2.41 h`, `1.19 dec`): `2× = 1.241×`, `20× = 2.073×`, `k_A1 = 2.11%/dec`, `k_B1 = 4.32%/dec`.
  - `15 d` (`5.17 h`, `0.89 dec`): `2× = 1.306×`, `20× = 2.402×`, `k_A1 = 2.82%/dec`, `k_B1 = 5.78%/dec`.
  - `30 d` (`10.34 h`, `0.64 dec`): `2× = 1.388×`, `20× = 2.868×`, `k_A1 = 3.92%/dec`, `k_B1 = 8.02%/dec` (B1 needs DC
    bias).
  - `90 d` (`31.02 h`, `0.33 dec`): `2× = 1.565×`, `20× = 4.197×`, `k_A1 = 7.68%/dec`, `k_B1 = 15.73%/dec`.
  - `180 d` (`62.04 h`, `0.19 dec`): `2× = 1.690×`, `20× = 5.627×`, `k_A1 = 12.97%/dec`, `k_B1 = 26.58%/dec` (unphysical
    for zero-bias Class-II MLCC).
  - `E_a ∈ [0.5, 0.9] eV` band: `20×` spans `1.54×–1.80×` (`1 d`) and `2.26×–3.90×` (`30 d`).
  - The log law crosses `√20 = 4.472×` at `t_pre = 105.2 d` (`E_a = 0.7 eV`); `N^0.5` is the upper limit of the
    `β = 0.5` KWW family only, not a general bound.
- **Test 2 (`105` cards, `10 V`, `0/105` KCL failures, `0.0%` `B1 ≤ A1` crossings; `0×` gap `+1.804 ms`, `1×` `+1.510 ms`):**
  - `kww_tight (β=0.5, S_∞=1.5)`: `20× = 1.489×`, gap `+1.340 ms` (`[+1.216, +1.507]`), peak `I = 3.75 A` (`q90 3.96 A`).
  - `log_nominal_1h (t_0=1 h, E_a=0.7 eV)`: `1.830×`, gap `+1.211 ms` (`[+1.080, +1.377]`), peak `I = 3.75 A` (`3.96 A`).
  - `kww_broad_b03 (β=0.3, S_∞=3.0)`: `1.892×`, gap `+1.189 ms` (`[+1.056, +1.352]`), peak `I = 3.75 A`.
  - `kww_moderate (β=0.5, S_∞=2.5)`: `2.245×`, gap `+1.062 ms` (`[+0.919, +1.211]`), peak `I = 3.75 A`.
  - `log_shelf_30d (30 d, E_a=0.7 eV)`: `2.868×`, gap `+0.830 ms` (`[+0.695, +0.985]`), peak `I = 3.75 A`.
  - `power_ceiling` (code key; `N^0.5`, an ASSUMED worst-case reference, not a general bound): `4.472×`, gap `+0.338 ms` (`[+0.211, +0.481]`), peak
    `I = 4.17 A` (`q90 4.54 A`; among the tested laws, the surge occurs only under `N^0.5`).
- **Test 3:**
  - **3a:** Tower-1 bench (`−0.25%` in `15 d`) matches `2.0%/dec` X7R aging at `44.1 d` shelf age; fixed Tower-2
    `LVR5B-0001` (`−0.95%` in `15 d` plus `6 d` Batch-2 − Batch-1 jump `A2 −0.131 ms / B2 −0.168 ms`) would require an
    unphysically fresh `7.6 d`-old board, confirming a bench/re-seating offset.
    Open tension: at `44.1 d` and `E_a = 0.7 eV` the 1× burn-in shifts imply `k_A1 = 4.84%/dec`, `k_B1 = 9.94%/dec`
    (2.4–5× the `2.0%/dec` used for the age inversion) and `20× = 3.23×`; one zero-bias log law at `0.7 eV` cannot fit
    both the bench age and the burn-in drift (candidates: higher `E_a`, DC-bias aging, or a Tower-1 bench offset).
  - **3b:** `M1` `83.61%` (`A1 0.0447`, `B1 0.0521 ms`), `M2` `85.71%` (`0.0405 / 0.0416 ms`), `M3` `84.21%`
    (`0.0411 / 0.0387 ms`), `M4` `86.90%` (`0.0321 / 0.0313 ms`, `10 V` `90.81%`). Fitted `Δκ_bias` takes opposite signs
    on `A1` (`−0.0089` Batch 1 / `−0.0102 V⁻¹` Batch 2) vs `B1` (`+0.0075` / `+0.0075 V⁻¹`), falsifying a uniform
    dielectric `Δκ_bias` shift and implicating converter-specific `δ(V)` (`A1 +0.031..+0.032`, `B1 −0.042..−0.043 ms/V`)
    plus `12 V` `P0–A1` overlap.
- **Test 4 (`10 V` `Δ(B1 − A1)` median `−0.3113 ms`, Batch 1 `−0.2899`, Batch 2 `−0.3200 ms`, within-batch robust SD
  `0.0262 ms = 8.4%`, all-cards robust SD `0.0310 ms`, control floor `0.0117 ms`):**
  - Paired (conservative unpaired) `n_min(5σ)` at `2× / 3×`: `Log (t_0=1 h)` vs `N^0.5` = `2 / 1` (`4 / 1`); vs
    `Log (30 d)` = `3 / 2` (`8 / 3`); vs `KWW DC-bias (S_∞=2.5)` = `6 / 3` (`15 / 5`); `KWW DC-bias` vs `N^0.5` =
    `5 / 3` (`11 / 3`); `Log (t_0=1 h)` vs `KWW tight (S_∞=1.5)` degenerate (`0.0044 ms` at `2×`, `n = 381`; `0.0021 ms`
    at `3×`, `n = 1962`; both stay flat at `3.75 A` at `20×`).
  - `150 °C` de-aging (`1–2 h > T_c`) on 1 sacrificial card: `+0.249` to `+0.311 ms` recovery vs `σ_repeat = 0.0166 ms`
    (`15.0σ–18.8σ` single-card SNR).

---

### 138. Per-model Before/After/Predicted overlays and Tab 9 LaTeX equation cards (`m17_phase4_per_model_overlays.py`, `m17_compile_tab9_equations.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/m17_phase4_per_model_overlays.py
micromamba run -n $ENV python -u scratch/m17_compile_tab9_equations.py
```

**What it does:**
- `scratch/m17_phase4_per_model_overlays.py` builds dedicated `3 × 2` per-model overlays (one panel per literature model:
  Measured Before `0×`, Measured After `1×`, strict leave-one-card-out Predicted `1×` KCL with bottom `After/Pred (1×)`
  ratio strip, plus Predicted `2×`, `10×`, and `20×`) on two independent held-out `10 V` cards (`LVR5A-00228` and
  `LVR5A-01303`), cross-checking every `1×` LOO RMSE against `outputs/real/m17_burnin_rc/phase3/refined/refined_per_card.csv`
  within `1e-5 A`. Writes `lit_test5_per_model_before_after_pred_LVR5A_00228.png`,
  `lit_test6_per_model_before_after_pred_LVR5A_01303.png`, and `per_model_overlays_summary.json` under
  `outputs/real/m17_burnin_rc/phase4_lit_tests/`.
- `scratch/m17_compile_tab9_equations.py` compiles 2 standalone `300 dpi` `pdflatex` equation cards under
  `outputs/real/m17_burnin_rc/equations/`: `eq_tab9_shelf_log_kww.png` (shelf-age Arrhenius clock, `1×`-anchored KWW, and
  `S_∞ → ∞` `N^0.5` limit) and `eq_tab9_dc_bias_power.png` (aged NL-`C(V)` ODE vs latency slope, 15-day age inversion,
  and paired `n_{5σ}` / `150 °C` SNR formulas).

**Expect (observed 2026-12-03, `per_model_overlays_summary.json` + visual inspection):**
- `LVR5A-00228` (Batch `2026-11-11`): baseline `A1–B1` RMSE `1.20037 A` → strict LOO KCL `1×` RMSE `0.11503 A`
  (`90.42%` gain, `< 1e-5 A` vs `refined_per_card.csv`); `20×` gap ranges `+1.362 ms` (`kww_tight`) down to `+0.324 ms`
  (`power_ceiling`, peak `I` `4.10 → 4.64 A`).
- `LVR5A-01303` (Batch `2026-11-11`): baseline `A1–B1` RMSE `1.12365 A` → strict LOO KCL `1×` RMSE `0.21040 A`
  (`81.28%` gain, `< 1e-5 A` vs `refined_per_card.csv`); `20×` gap ranges `+1.247 ms` (`kww_tight`) down to `+0.198 ms`
  (`power_ceiling`, peak `I` `3.89 → 4.69 A`).
- Both `300 dpi` equation cards (`242 KB` and `243 KB`) and both `3 × 2` overlay figures (`1.4 MB` each) visually
  verified crisp with zero legend/badge overlap or right-edge clipping.

---

### 139. Private Google Doc Tab 9 (`Literature Review & Extrapolation Tests`) build, 3-part restructure, Figs 5–6 append, plain-English rewrite, and 9-tab verification

**Known-good command:** in vfe-peak-ml:
```bash
DOC="1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8"
# 1. Create Tab 9 (requires --title flag, <= 50 chars) and populate strict 3-part structure (v2):
gdocs mutate create-tab "$DOC" --title "Literature Review & Extrapolation Tests" --index 8
micromamba run -n $ENV python -u scratch/build_tab9_m17_lit_tests.py
# 2. Surgically append Figures 5–6 (per-model Before/After/Predicted overlays) and fix "/" strings via batch replace:
micromamba run -n $ENV python -u scratch/append_tab9_figs56.py
gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd -f scratch/gdoc_tab9_sec3_fix.json
# 3. Snapshot, rewrite Section 1 in plain English (keeping Tables 1–2, Sec 2–3, Eqs 1–2, Figs 1–6 untouched), and apply lead fix:
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_tab9_v4_before.json
micromamba run -n $ENV python -u scratch/update_tab9_sec1_plain.py
gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd -f scratch/gdoc_tab9_exec_fix.json
# 4. Re-snapshot all 9 tabs, run full 9-tab AST + invariant verifier, export 11-page PDF and audit restricted names:
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_tab9_v4_after.json
micromamba run -n $ENV python -u scratch/verify_tabs_1_to_9.py
gdocs readonly export "$DOC" --tab t.fgttkdqso1dd --format pdf --output scratch/gdoc_tab9_v4_preview.pdf
pdftoppm -png -r 120 -f 1 -l 4 scratch/gdoc_tab9_v4_preview.pdf scratch/tab9_v4_preview/page
```

**What it does:**
- Creates private Tab 9 (`t.fgttkdqso1dd`, `Literature Review & Extrapolation Tests`) with no sharing changes and builds
  a strict 3-part sequential structure (`1. Literature Review → 2. Resulting Extrapolation Laws, Mathematical Equations &
  Quantitative Test Summary (Tables 3–6) → 3. Plots (Figures 1–6)`), embedding both compiled equation cards and all six
  `468 pt` plots while passing pre-upload clean-text, zero-raw-LaTeX, and zero-tofu (`TOFU_GLYPH_RE`) guards.
- Rewrites Section 1 prose in plain English (`scratch/update_tab9_sec1_plain.py`: explains RC timing, ferroelectric
  domains, Curie temperature `T_c ≈ 120–130 °C`, domain-wall pinning, oxygen vacancies, Arrhenius acceleration, de-aging,
  and all three candidate curves without jargon) without disturbing Tables 1–2, Equations 1–2, or Figures 1–6.
- Verifies all 9 live tabs via `scratch/verify_tabs_1_to_9.py` against `scratch/gdoc_tab9_v4_before.json` and visually
  audits exported PDF pages (`scratch/gdoc_tab9_v4_preview.pdf`).

**Expect (observed 2026-12-03, `verify_tabs_1_to_9.py` + `gdoc_tab9_v4_preview.pdf` QA):**
- Tabs 1–8 AST diff (`t.0`, `t.s2z0078fs0km`, `t.n8mufxadfja8`, `t.k72t4l728sy5`, `t.wjw1v2x1f5mp`, `t.wf7g3n7e5u7`,
  `t.oem4ehmb79v5`, `t.s0lql8mpjbdt`): `structural_diffs = 0`; Google Slides untouched.
- Tab 9 v4 (`t.fgttkdqso1dd`): `76/76` checks pass (`6/6` tables, `2/2` compiled LaTeX eqs, `6/6` plots all `468 pt`,
  strict 3-part block order `Sec1(5) < T1–T2(9,16) < Sec2(19) < Eq1–2(25,27) < T3–T6(38..52) < Sec3(54) <
  Fig1–6(56,58,60,62,64,66)`, plain-English Section 1 terms verified, `0` raw LaTeX/tofu/clean-text/restricted-name hits).
- Exported 11-page PDF (`scratch/gdoc_tab9_v4_preview.pdf`, `3.6 MB`): `pdftotext` restricted-name grep returns
  `ZERO_RESTRICTED_NAME_HITS`; Pages 1–4 and 7, 9, 10, 11 visually verified clean.
