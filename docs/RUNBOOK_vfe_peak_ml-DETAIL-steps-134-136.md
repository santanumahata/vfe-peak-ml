# VFE-board QC peak finding (ML) — Runbook (detail), steps 134–136: higher-order ODEs, smooth `T(t)`, `0×→20×` KCL morphing, rendered LaTeX cards/spec PDF, and Tab 8 references

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02 to 2026-12-03, continuing my burn-in RC study (m17) from step 133. Nothing in the tester is edited
or shipped; all real data, figures, LaTeX cards, and PDFs under `outputs/real/m17_burnin_rc/` remain local and
git-ignored; only runbook documentation is committed and pushed.

---

### 134. Smooth `ASSUMED` thermal cycle, matched-frame higher-order ODE benchmark, and granular `0× → 20×` KCL morphing (`m17_phase3_higher_order_and_morph.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/m17_phase3_higher_order_and_morph.py
```

**What it does:**
- Verifies both higher-order enable-node ODE solvers against closed-form analytic step responses before running on data
  (`rlc_overdamped`, `rlc_underdamped`, `rlc_zero_limit`, `nl_cv_step`, `nl_cv_zero_limit`) and evaluates all `420`
  card-voltage rows (`105` burn-in cards × `9–12 V`, `r = 0.5, δ = 1.0 ms ASSUMED`, zero ML weights) in **matched-frame
  `before_vin`** (exact round-trip `< 10⁻⁸ ms`) to isolate ODE physics from Batch-2 raw scope-time `Vin` frame jitter.
- Compares a smooth realistic `ASSUMED` 10-cycle (`90 h`) burn-in thermal cycle (concave logarithmic heating `0–1.5 h`
  with `β = 8`, `4.5 h` dwell at `80 °C`, exponential cooling `6.0–8.5 h` with `τ_cool = 1.0 h`, `0.5 h` rest at
  `25 °C`) against the step-129 piecewise-linear trapezoid on cumulative Arrhenius soak `t_eq` and re-calibrated
  `10×`/`20×` scaling.
- Benchmarks strictly leave-one-card-out across all `420` rows: (a) 2nd-order linear RLC / two-pole ODE
  `τ_ind τ_conv d²V_en/dt² + τ_conv dV_en/dt + V_en = Vin(t)` with `τ_ind = ρ_{L/C} τ_before` swept over
  `ρ_{L/C} ∈ {0, 0.05, 0.10, 0.25, 0.50}` (`ζ_damp = ∞ → 0.71`), and (b) charge-conserving nonlinear Class-II MLCC
  DC-bias ODE `C(V_en) = C_0 / (1 + κ_bias V_en)` swept over `κ_bias ∈ {0, 0.02, 0.05, 0.10, 0.20} V⁻¹` plus a
  2-parameter linear-in-`V` aging variant at `κ_bias = 0.05 V⁻¹`.
- Steps `V-dep. + Batch` KCL additive pulse superposition through `16` trajectory multipliers (`0, 0.5, 1, 1.5, 2, 3, 4,
  5, 6, 8, 10, 12, 14, 16, 18, 20×`; `11` displayed curves on overlays/waterfalls) across all `105` cards at `10 V`.
- Writes `outputs/real/m17_burnin_rc/phase3/refined/refined_higher_order_summary.json` and 5 balanced `220 dpi` plots:
  `refined_temperature_profile_and_drift.png`, `refined_higher_order_ode_benchmark.png`,
  `refined_morphing_1x_to_20x_full.png`, `refined_morphing_1x_to_20x_zoom_and_laws.png`, and
  `refined_morphing_trajectories_105cards.png`.

**Expect (observed 2026-12-02, `outputs/real/m17_burnin_rc/phase3/refined/refined_higher_order_summary.json`):**
- **Analytic verification:** `rlc_overdamped 6.0e-11 V`, `rlc_underdamped 1.4e-11 V`, `rlc_zero_limit 0.0 V`,
  `nl_cv_step 5.7e-12 V`, `nl_cv_zero_limit 2.4e-10 V`.
- **Smooth `T(t)` vs trapezoid (`90 h → 20×`, `ASSUMED`):** `t_eq(90 h) = 54.59 h` vs `65.24 h` (`ratio 0.8367`); once
  re-calibrated to the measured `1×` endpoint shifts, `10×` log scale moves `1.5458× → 1.5690×` and `20×` log scale
  moves `1.7110× → 1.7413×` (`+1.77%`, minor vs the `2.6×` divergence against `N^0.5` = `4.4721×`).
- **420-row LOO higher-order ODE benchmark (matched-frame `Vin`):**
  - Baseline 1st-order RC (`ρ_{L/C} = 0`): single-`ΔC/C` `B1` `9–12 V` spread `1.24%`, `B1 |err| 0.0588 ms`,
    single-`ΔC/C` KCL gain `81.45%`; `V-dep.+Batch` `B1 |err| 0.0315 ms`, KCL gain `86.88%` (`10 V` `90.83%`).
  - Critically damped 2nd-order RLC (`ρ_{L/C} = 0.25, ζ_damp = 1.00`, sharp single-`ΔC/C` optimum): `B1` spread drops
    `57%` to `0.53%`, `B1 |err|` drops `37%` to `0.0368 ms`, single-`ΔC/C` KCL gain rises `+4.19 pp` to `85.64%`
    (underdamped `ρ_{L/C} = 0.50` degrades to `0.76% / 0.0373 ms / 85.05%`).
  - Nonlinear MLCC `C(V)` (`κ_bias = 0.02–0.20 V⁻¹`): modest single-`ΔC/C` movement (`B1` spread `1.22% → 1.12%`,
    single-`ΔC/C` gain `81.61% → 82.53%`; 2-param linear-in-`V` aging at `κ_bias = 0.05`: `86.08%`, `B1 |err|
    0.0363 ms`).
  - With `V-dep.+Batch` calibration enabled, all ODE orders converge to `86.82–86.96%` KCL gain (`B1 |err|
    0.0286–0.0315 ms`), showing empirical voltage calibration was largely absorbing 2nd-order charging curvature
    (hardware origin unverified without board schematic).
- **Granular `0× → 20×` KCL morphing (`105` cards, `10 V`, `0/420` failures):** smooth Arrhenius log stabilizes median
  `B1 − A1` gap at `+1.244 ms` (`10–90th` `+1.115` to `+1.414 ms`) with flat peak current `3.75 A`; `N^0.5` narrows
  median gap `+1.804 → +0.338 ms` (`10th` `+0.211 ms`, `0%` crossing) and drives coalesced peak current upward above
  `~10×` to `4.17 A` median (`4.54 A` 90th pct).

---

### 135. Local `pdflatex` rendering of 8 descriptive-variable equation cards and 5-page standalone math + literature spec PDF (`m17_compile_latex_equations.py`)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/m17_compile_latex_equations.py
```

**What it does:**
- Compiles 8 standalone `pdflatex` (`amsmath`, `amssymb`, `standalone`) equation cards rendered at `300 dpi` (`pdftoppm`)
  with self-describing variable names (`V_en`, `τ_conv`, `Δt_bin`, `α_decay`, `w_curr`, `t_src/dst`, `t_lookup`,
  `M_burn`, `scale_law`, `t_cut,0..3`, `I_cut,m`, `t_cycle`, `t_cool`, `τ_ind`, `ρ_{L/C}`, `ζ_damp`, `κ_bias`,
  `w_scale`) and inline `Symbols:` keys:
  - Tab 6 (3 cards): `eq_tab6_rc_ode.png`, `eq_tab6_aging_calib.png`, `eq_tab6_time_warp.png`.
  - Tab 7 (2 cards): `eq_tab7_20x_scaling.png`, `eq_tab7_20x_morph_breakdown.png`.
  - Tab 8 (3 cards): `eq_tab8_refined_kcl.png`, `eq_tab8_higher_order_smooth.png`, `eq_tab8_kcl_morph_full.png`.
- Compiles the 5-page standalone reference PDF
  `outputs/real/m17_burnin_rc/equations/waveform_morphing_math_spec.pdf` (Sections 1–4 full derivations + Section 5
  `References, Verbatim Quotes & Assumption Audit` with primary verbatim citations from Plessner 1956, KEMET,
  Knowles/Syfer, JEDEC JEP122/JESD47/JESD85, JEDEC JESD22-A104, TDK, Johanson Dielectrics, and the local wired-enable
  LVR hardware log `lvr-tester-mlpm/vendor/lvr_scope/stress_reconstruction.py:21-33`) and renders `120 dpi` page PNGs
  (`scratch/latex_eq_build/spec_page-{1..5}.png`) for visual QA.
- Literature review settled the extrapolation roles (all unverified BOM/oven parameters remain tagged `ASSUMED`):
  smooth-`T(t)` Arrhenius logarithmic aging is the nominal 1-point model for Class-II MLCC + SMD resistor `RC` timers
  (Plessner 1956; Schulze & Ogino 1988; KEMET/Knowles/Murata/TDK/Teverovsky NASA NEPP; thin/thick-film resistor drift
  is `≤ 0.1–0.5%` per `1,000 h` at `85 °C`, Vishay Doc. 28809), `N^0.5` is retained strictly as an uncalibrated
  worst-case stress ceiling (Prokopowicz & Vaskas 1969 is catastrophic TDDB/IR lifetime; JEDEC JEP122 Coffin–Manson is
  thermo-mechanical fatigue), and KWW stretched exponential (Tsurumi et al. 2005/2008; Genenko et al. 2015) is flagged
  for powered DC-bias / core-shell aging once a `2×`/`3×` duration point exists.

**Expect (observed 2026-12-03):**
- All 8 `300 dpi` PNG cards (`138–331 KB`) and `waveform_morphing_math_spec.pdf` (`413,994 bytes`, `5` pages) compile
  cleanly with zero right-edge clipping (visually inspected across all 8 cards and `spec_page-{1..5}.png`).
- `pdftotext outputs/real/m17_burnin_rc/equations/waveform_morphing_math_spec.pdf -` and
  `scratch/latex_eq_build/waveform_morphing_math_spec.tex` pass zero restricted-name grep (`COMPILED_PDF_ZERO_AI_HITS`).

---

### 136. Descriptive-variable sync across Google Doc Tabs 6–8, Tab 8 Section 6 (`References & Motivation Audit`) surgical append, and full 8-tab verification

**Known-good command:** in vfe-peak-ml:
```bash
DOC="1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8"
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_refs_before.json
# 1. Sync all 8 descriptive-variable equation cards + 30 prose/table symbol updates (retry-backed, idempotent):
micromamba run -n $ENV python -u scratch/sync_descriptive_vars_tabs678.py
# 2. Build audited Section 6 + Table 5 batch payload via scratch/build_tab8_m17_refined.py (0 raw LaTeX, 0 tofu),
#    check live Tab 8 endIndex (19491 -> append at 19490), and append in place without re-uploading existing images:
gdocs mutate batch "$DOC" --tab t.s0lql8mpjbdt --index 19490 -f scratch/gdoc_tab8_section6_append.json
# 3. Re-snapshot all 8 tabs, verify AST/tables/eqs/figs/clean-text/zero-tofu, and export Tab 8 PDF for visual QA:
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_tabs678_v5_after.json
micromamba run -n $ENV python -u scratch/verify_tabs678.py
gdocs readonly read "$DOC" --tab t.s0lql8mpjbdt > scratch/tab8_v6_live.txt
gdocs readonly export "$DOC" --tab t.s0lql8mpjbdt --format pdf --output scratch/gdoc_tab8_v6_preview.pdf
pdftoppm -png -r 120 -f 14 -l 17 scratch/gdoc_tab8_v6_preview.pdf scratch/refs_pdf_check/tab8
```

**What it does:**
- `scratch/gdoc_math_clean.py` converts all inline TeX tokens to clean Google-Docs Unicode (`clean_batch_ops`) and
  enforces both `RAW_LATEX_RE` and `TOFU_GLYPH_RE` (`[\u2095-\u209C\u1D2C-\u1D6A]`, catching missing Roboto glyphs like
  `ₖ` and `ᵐ` before upload).
- `scratch/sync_descriptive_vars_tabs678.py` updates all 8 embedded LaTeX equation images (`replace-image-safe` with
  `10–65 s` exponential retry backoff on transient Drive `403 rateLimitExceeded` + progress checkpoint JSON) and `30`
  matching prose/table symbol replacements across Tabs 6–8 in place.
- `scratch/build_tab8_m17_refined.py` (`build_tab8_section6_ops`, `t5`) builds the 5-op Section 6 payload (`horizontal-rule`,
  Heading 2, verbatim literature & hardware-log bullets, bold caption, styled `9×3` Table 5 separating sourced physics
  from `ASSUMED` placeholders); `gdocs mutate batch --index 19490` appends it cleanly in 1 API call (`116` requests)
  below Figure 10.
- `scratch/verify_tabs678.py` compares the live 8-tab JSON against `scratch/gdoc_tabs678_v5_before.json` across Tabs
  1–5 and validates every table row, equation card, figure (`468 pt`), required phrase, clean-text rule, and
  zero raw-LaTeX / zero-tofu invariant across Tabs 6–8.

**Expect (observed 2026-12-03, `verify_tabs678.py` + exported PDF visual QA):**
- Tabs 1–5 AST diff: `structural_diffs = 0` across all five frozen tabs (`t.0`, `t.s2z0078fs0km`, `t.n8mufxadfja8`,
  `t.k72t4l728sy5`, `t.wjw1v2x1f5mp`); Google Slides untouched.
- Tab 6 v5 (`t.wf7g3n7e5u7`): `151/151` (`8/8` tables, `3/3` compiled LaTeX eqs, `28/28` plots, `0` raw LaTeX/tofu,
  `0` clean-text violations).
- Tab 7 v4 (`t.oem4ehmb79v5`): `34/34` (`2/2` tables, `2/2` compiled LaTeX eqs, `6/6` plots, `0` raw LaTeX/tofu, `0`
  clean-text violations).
- Tab 8 v5 (`t.s0lql8mpjbdt`): `84/84` (`5/5` tables incl. Table 5 audit, `3/3` compiled LaTeX eqs, `10/10` plots,
  `0` raw LaTeX/tofu, `0` clean-text violations; 17-page PDF `gdoc_tab8_v6_preview.pdf` pages 14–17 visually verified
  crisp with zero tofu boxes and clean Table 5 styling).
- Restricted-name grep across live Tabs 6–8 exports and `.tex`/PDF spec: `ALL_TABS_AND_SPEC_V8_ZERO_AI_HITS` and
  `COMPILED_PDF_ZERO_AI_HITS`.
