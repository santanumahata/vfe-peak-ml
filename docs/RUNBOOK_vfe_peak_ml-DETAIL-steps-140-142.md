# VFE-board QC peak finding (ML) — Runbook (detail), steps 140–142: equation references, equation-card citation fixes, and N^0.5 / NEPP / Test 3A prose fixes on Google Doc 2

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-03, continuing my burn-in RC study (m17) from step 139. The target is private Google Doc 2,
`LVR Burn-In Capacitance Drift, RC Forward Model & Extrapolation` (`1n8SPHeCQIriWIuF81mu-hzGs7qO-A3s7CkZIcdj8Oq0`):
Tab 1 `t.wf7g3n7e5u7`, Tab 2 `t.oem4ehmb79v5`, Tab 3 `t.s0lql8mpjbdt`, Tab 4 `t.fgttkdqso1dd`, Tab 5 TO-DO
`t.y9z1wrz7qh3m` (never edited). Nothing in the tester is edited or shipped; scripts, op files, snapshots, logs and PNGs
under `scratch/` and `outputs/real/m17_burnin_rc/` stay local and git-ignored; only runbook documentation is committed.

Every step below follows the citation policy in Conventions (`Citation policy for burn-in equations`): a source is
attached only to a term it directly states; anything else is written `ASSUMED` or `form borrowed by analogy from X`.

---

### 140. Per-equation reference lines (11) and bibliography [18]–[25] (`add_burnin_equation_refs.py`)

**Known-good command:** in vfe-peak-ml:
```bash
export PATH="$HOME/<gdocs-plugin-dir>/gdocs:$PATH"
gdocs auth login            # once per machine; approve in the browser
DOC="1n8SPHeCQIriWIuF81mu-hzGs7qO-A3s7CkZIcdj8Oq0"
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_burnin_after.json
micromamba run -n $ENV python -u scratch/add_burnin_equation_refs.py
micromamba run -n $ENV python -u scratch/verify_burnin_equation_refs.py > scratch/verify_burnin_after_nepp_fix.log
tail -6 scratch/verify_burnin_after_nepp_fix.log
```

**What it does:**
- `add_burnin_equation_refs.py` (`main()`) reads live Doc 2 JSON, finds each equation image by heading prefix, and inserts
  one `References (Eq. N): …` paragraph under each of the 11 equation images on Tabs 1–4, plus the Tab 4 bibliography
  entries `[18]`–`[25]` (op key `tab4_bib_18_to_25`). Inserts run per tab, highest index first, one
  `gdocs mutate batch --index` call each; op JSONs land in `scratch/burnin_eq_ref_ops/`. An equation that already has
  its References line is skipped (`[SKIP]`), so a rerun is safe.
- New bibliography entries (DOIs checked against Crossref): `[20]` Coffin (1954) + Manson (1953) only, borrowed by
  analogy; `[22]` Stone (1974), pp. 111–133; `[23]` Kneip & Gasser (1992), DOI `10.1214/aos/1176348769`; `[24]` Vishay
  X7R time-dependent drift white paper (Coppens, Bershadsky, Rogers, Ward); `[25]` Würth ANP123a (Kalbitz & Puhane
  2024). Murata aging link is the `faqs/capacitor/ceramiccapacitor/char/0006` page.
- `verify_burnin_equation_refs.py` snapshots live Doc 2 to `scratch/gdoc_burnin_eq_refs_after.json`, checks each
  References line's minimum verified link count, checks `[18]`–`[25]`, compares tables/images/Tab 5 against
  `scratch/gdoc_burnin_after.json`, exports Tabs 1–4 to PDF and greps them for forbidden or stale strings, and renders QA
  pages to `scratch/eq_refs_qa_pages/`.

**Expect (observed 2026-12-03, `scratch/verify_burnin_after_nepp_fix.log`):**
- Tabs 1–4: `8 / 2 / 5 / 10` tables, `31 / 8 / 13 / 10` images (`25` tables, `62` images in total, unchanged); links
  `3 → 18`, `0 → 9`, `21 → 36`, `97 → 134`; Tab 5 `100% byte-identical`.
- Equation link minimums `5, 7, 3, 5, 4, 2, 6, 7, 7, 10, 9` all met; `0` forbidden/stale hits in the 4 PDFs; last line
  `=== ALL EQUATION-REFERENCE CHECKS PASSED ===`.

---

### 141. Equation-card citation fixes (9 cards) and in-place image swap

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python scratch/m17_compile_latex_equations.py
micromamba run -n $ENV python scratch/m17_compile_tab9_equations.py
micromamba run -n $ENV python -c "import sys; sys.path.insert(0, 'scratch'); import m17_build_capacitance_tables_and_eq as card_module; card_module.compile_equation_card('eq_tab9_capacitance_inversion_and_extrap', card_module.CAPACITANCE_EQ_TEX)"
DOC="1n8SPHeCQIriWIuF81mu-hzGs7qO-A3s7CkZIcdj8Oq0"
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_burnin_pre_card_swap.json
gdocs mutate batch "$DOC" --tab t.wf7g3n7e5u7  -f scratch/burnin_card_swap_ops/tab1.json
gdocs mutate batch "$DOC" --tab t.oem4ehmb79v5 -f scratch/burnin_card_swap_ops/tab2.json
gdocs mutate batch "$DOC" --tab t.s0lql8mpjbdt -f scratch/burnin_card_swap_ops/tab3.json
gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_card_swap_ops/tab4.json
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_burnin_after_card_swap.json
micromamba run -n $ENV python -u scratch/verify_burnin_equation_refs.py > scratch/verify_burnin_after_card_fixes.log
```

**What it does:**
- Edits the LaTeX in three scripts so each card says only what its sources state:
  - `m17_compile_latex_equations.py` (6 cards: `aging_calib`, `time_warp`, `20x_scaling`, `morph_breakdown`,
    `higher_order`, `kcl_morph_full`): clock origin, `t0 = 1 h`, `E_a`, exponent, `τ_ind`, the `1/(1+κV)` form, fixed `R`
    and the optional width rescaling are all `ASSUMED`; `kcl_morph_full` writes `\ln(1 + M_burn t_eq(1×)/t_0)` in full.
  - `m17_compile_tab9_equations.py` (2 cards): `shelf_log_kww` is retitled `Extrapolation Laws (Log: Literature; KWW:
    DC-Bias MLCC Literature; Power Limit: ASSUMED)`; the old "ceiling" line becomes `β = 0.5: scale_KWW ≤ M_burn^0.5
    for all S∞` plus `(upper limit of this family only; ASSUMED worst-case reference, not a general bound)` and the
    `105 d` / `1.0–2.5 %/dec` sentence; `dc_bias_power` marks `κ₀` and its form `ASSUMED` and calls `n_5σ` a median-`5σ`
    count (`≈ 50 %` power).
  - `m17_build_capacitance_tables_and_eq.py` (`CAPACITANCE_EQ_TEX`): adds `u` to Symbols and `R and EN threshold
    unchanged (ASSUMED)`. Only `compile_equation_card(...)` is called; `main()` would also rebuild the summary JSON.
- PNGs land in `outputs/real/m17_burnin_rc/equations/` (`300 dpi`).
- Each `burnin_card_swap_ops/tab{1,2,3,4}.json` holds, per card, highest index first, a pair
  `{"op":"delete-range","start":S,"end":S+1}` + `{"op":"insert-image-from-file","start":S,"image_path":"<abs png>",
  "image_width":468}`. Indices used on 2026-12-03: Tab 1 `23313, 22603`; Tab 2 `4327, 1567`; Tab 3 `18644, 10853`;
  Tab 4 `35488, 34807, 28860`. Re-read the snapshot and recompute indices before any rerun.

**Expect (observed 2026-12-03):**
- No new `Overfull \hbox` beyond the `12–15 pt` overflows that predate this pass (they stay inside the card padding);
  QA PNGs show no clipped lines.
- 9 images replaced in place at `468 pt`; image and table counts unchanged (`62`, `25`); the verifier passes as in
  step 140 (`scratch/verify_burnin_after_card_fixes.log`).

---

### 142. N^0.5 wording, Vishay link, NEPP and [9] wording, Test 3A open tension (prose and table cells)

**Known-good command:** in vfe-peak-ml:
```bash
DOC="1n8SPHeCQIriWIuF81mu-hzGs7qO-A3s7CkZIcdj8Oq0"
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_burnin_pre_nepp_fix.json
gdocs mutate sed "$DOC" --tab t.s0lql8mpjbdt -f scratch/burnin_ceiling_ops/tab3.sed --dry-run
gdocs mutate sed "$DOC" --tab t.s0lql8mpjbdt -f scratch/burnin_ceiling_ops/tab3.sed
gdocs mutate sed "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_ceiling_ops/tab4.sed --dry-run
gdocs mutate sed "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_ceiling_ops/tab4.sed
gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_ceiling_ops/tab4_family_a_link.json
gdocs mutate sed "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_ceiling_ops/tab4_nepp_jedec.sed --dry-run
gdocs mutate sed "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_ceiling_ops/tab4_nepp_jedec.sed
gdocs mutate sed "$DOC" --tab t.fgttkdqso1dd --regex -f scratch/burnin_ceiling_ops/tab4_test3a_tension.sed --dry-run
gdocs mutate sed "$DOC" --tab t.fgttkdqso1dd --regex -f scratch/burnin_ceiling_ops/tab4_test3a_tension.sed
micromamba run -n $ENV python -u scratch/verify_burnin_equation_refs.py > scratch/verify_burnin_after_nepp_fix.log
# Family A aging-rate / E_a sentence, [10] manufacturer links, new [26]-[27] (indices from the snapshot below):
gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_burnin_pre_kemet_fix.json
micromamba run -n $ENV python scratch/build_kemet_ea_fix_ops.py
gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd --index 25372 -f scratch/burnin_kemet_ea_ops/tab4_bib_26_27.json
gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_kemet_ea_ops/tab4_family_a_and_ref10.json
micromamba run -n $ENV python -u scratch/verify_burnin_equation_refs.py > scratch/verify_burnin_after_kemet_fix.log
```

**What it does:**
- `tab3.sed` (5 expressions) and `tab4.sed` (14 expressions): "ceiling", "upper bound" and "proving" wording for
  `N^0.5` becomes `ASSUMED worst-case reference (not a general bound)`; Coffin–Manson is described as a metal/solder
  cycles-to-failure law used by analogy only. Table cells are addressed as `|T.R.C|` (table numbered 1-based per tab),
  e.g. `s/|5.4.2|ASSUMED upper bound/ASSUMED worst-case reference/`.
- `tab4_family_a_link.json` (raw Docs API ops at index `6504`): `deleteContentRange 6504–6526`, `insertText` `Vishay X7R
  drift white paper`, `updateTextStyle` copying the old run's style (`fontSize 10.5`, foreground colour, underline,
  Roboto 400) with the Vishay link; `tabId` is set in every range.
- `tab4_nepp_jedec.sed`: the Teverovsky / NASA NEPP crack-screening paper is described as showing that cracking changes
  capacitance and DF only slightly while IR/DWV screening often misses cracks; `[5]` gets its real title (`The
  Effectiveness of Screening Techniques for Revealing Cracks in High Volumetric Efficiency MLCCs`); `[9]` says
  `E_a = 0.7 eV` is a common semiconductor-IC default used as an `ASSUMED` placeholder, not an MLCC value. The `[5]`
  description line was changed by one more `--regex -e` expression with no commas.
- `tab4_test3a_tension.sed`: appends the open tension to Test 3A (`44.1 d`, `E_a = 0.7 eV` → `k(A1) = 4.84`,
  `k(B1) = 9.94 %/dec`, `2.4–5×` the `2.0 %/dec` used for the age inversion, `20×` log multiplier `3.23×`; candidates:
  higher `E_a`, DC-bias aging, or a Tower-1 bench offset).
- Step-137 Expect block in `RUNBOOK_vfe_peak_ml-DETAIL-steps-137-139.md` is rewritten from Doc 2 Tab 4 Tables 6–7
  (real-curve values; analytic residuals marked as from the old `54.59 h` curve; `105.2 d` crossover; 3A tension);
  the code key `power_ceiling` is kept.

**Expect (observed 2026-12-03, `scratch/verify_burnin_after_nepp_fix.log`):**
- Dry runs list one match per expression; applied runs leave link counts unchanged except Family A (old link → Vishay);
  JEP122 link runs are preserved.
- Verifier: same counts as step 140 (`18 / 9 / 36 / 134` links, `62` images, `25` tables, Tab 5 byte-identical),
  `=== ALL EQUATION-REFERENCE CHECKS PASSED ===`.
- `build_kemet_ea_fix_ops.py` asserts the old text at Tab 4 `6405–6687` (Family A), `19456–19637` (`[10]`) and the
  empty paragraph at `25372` before writing op files to `scratch/burnin_kemet_ea_ops/`. The raw batch deletes each
  range, inserts the new text, then sets every run's style explicitly (plain `#202124` or link `#1155CC` underlined;
  `10.5 pt` Family A, `9.2 pt` `[10]`), because inserted text otherwise inherits the preceding link run.
  - Family A now quotes only what each source states (checked by me 2026-12-03 with `curl` + `pdftotext`/Crossref):
    X7R typical `1–2.5 %/dec` (Knowles AN0006 `1 %`, ATC/KYOCERA AVX `1.5–2.5 %`, Johanson `2.5 %`, Vishay `1–2 %`),
    KEMET maximum X5R `5.0 %` / Y5V `7.0 %` (YAGEO-hosted C1006 / C1005 datasheets), Z5U `4–6 %`, Y5V `6–7 %`;
    `E_a`: Mason 1955 `≈ 0.82 eV` (19 kcal/mol, two temperatures), Vorotiahin et al. 2020 range `0.4–1.1 eV`, none
    found for DC-bias drift; `0.7 eV` stays the `ASSUMED` JEDEC default. Murata (no number in text) and TDK (403) are
    no longer listed as giving a rate.
  - `[10]` links: KEMET X5R/Y5V datasheets, ATC note, Murata FAQ (current URL), Knowles AN0006, two Johanson notes.
  - New `[26]` Mason (1955), DOI `10.1121/1.1907500`; `[27]` Vorotiahin, Morozovska & Genenko (2020), DOI
    `10.1016/j.actamat.2019.11.048`.
- After the Family A fix (`scratch/verify_burnin_after_kemet_fix.log`): Tab 4 links `97 → 140`, other counts unchanged,
  `=== ALL EQUATION-REFERENCE CHECKS PASSED ===`; PDF pages 3 and 8 visually clean.
- Stale-source pass (13 anchored edits, Tabs 3–4), run after the Family A fix:
  ```bash
  gdocs readonly read "$DOC" --comments=false --json > scratch/gdoc_burnin_pre_stale_fix.json
  micromamba run -n $ENV python scratch/build_stale_source_fix_ops.py
  gdocs mutate batch "$DOC" --tab t.s0lql8mpjbdt -f scratch/burnin_stale_source_ops/t_s0lql8mpjbdt.json
  gdocs mutate batch "$DOC" --tab t.fgttkdqso1dd -f scratch/burnin_stale_source_ops/t_fgttkdqso1dd.json
  micromamba run -n $ENV python -u scratch/verify_burnin_equation_refs.py > scratch/verify_burnin_after_stale_fix.log
  ```
  `build_stale_source_fix_ops.py` anchors each edit on its old text, which must occur exactly once in the tab
  (body and table cells), copies the plain and link text styles from the same paragraph (`fields: "*"`), and writes
  one raw batch per tab, highest index first. What changed (each source read by me on 2026-12-03):
  - Tab 3 §6 KEMET quote: re-attributed to KEMET "Application Notes for Multilayer Ceramic Capacitors", "Effect of
    Time", catalog F3101 MIL-PRF-39014, p. 7 (YAGEO-hosted PDF); the rate table (`C0G None; X7R 2.0%; Z5U 5.0% per
    decade of time`) sits outside the quote marks. Knowles → AN0006 "Capacitance Ageing of Ceramic Capacitors".
  - Tab 3 §6 TDK quote: TDK Electronics ABC "Capacitors Part 3 'Ceramic Capacitors [2]'" (`electronics_primer/6`),
    trim marked `[H]igh`; Johanson quote as printed (`dielectric constant of [sic] capacitance`, `higher k`).
  - Tab 4 Family B and Table 3 KWW row: Tsurumi 2005/2008 two stages (immediate nonlinear-permittivity drop, "ends
    before 10 s in this figure", not aging; then 90° domain switching fitted with a KWW-form eq. 1 that saturates);
    Genenko 2015 removed from every DC-bias claim; `[4]` now describes the review as PZT/BNT/KNN aging and fatigue.
  - Tab 4 Table 3 log row: `E_a` as in Family A; links KEMET F3101 / Knowles / Murata; mislabelled "TDK / NASA NEPP"
    link removed. Table 1: C0G row → KEMET "C0G None" + Knowles "Negligible"; Class-II row without Genenko / NEPP.
  - Tab 4 `[12]`: dead TDK links → TDK "Replacing Electrolytic Capacitor with MLCC" guide (Note 1: DC bias) and the
    Electronics ABC page.
- After the stale-source pass (`scratch/verify_burnin_after_stale_fix.log`): links Tab 3 `36` (one-for-one swaps),
  Tab 4 `139` (`−1`: 13 edits drop Genenko and NEPP links, add Mason and Vorotiahin), images and tables unchanged,
  Tab 5 byte-identical, `=== ALL EQUATION-REFERENCE CHECKS PASSED ===`; scan of Tabs 1–4 for DigiKey, dead TDK URLs,
  `faqs/products`, `0.5–0.9 eV`, `Genenko 2015`, `Technical Guide` returns none; the 4 remaining "NASA NEPP" mentions
  are the corrected crack-screening ones (Family C, `[5]`). PDF pages Tab 3 p16–17, Tab 4 p2–4, p7 visually clean.
