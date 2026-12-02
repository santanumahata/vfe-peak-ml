# VFE-board QC peak finding (ML) — Runbook (detail), steps 120–123: 2026-12-02 Google Doc & Slides updates and six-model waveform audits

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02 updating the private Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`) and private Google
Slides deck (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`) from step 109's state (2 tabs, 17 slides) to 5 tabs and
22 slides without changing permissions or touching earlier tabs/slides. Step 120 adds the ripple-shape score retest
(steps 118–119) as Doc Tab 3 and Slides `16/18`–`17/18` and updates Tab 2 in place from 3 to 4 models. Step 121 adds
the all-runs, six-channel, and dip-rule studies (steps 110–117) as Doc Tab 4 and Slides `18/21`–`20/21` (Appendix stays
last as `21/21`). Step 122 expands Tab 2 from a 10% (240-shot, 4-model) audit to a 20% (480-shot, 80-figure) audit of
all six seed-1 models. Step 123 evaluates all 2,392 unseen T1 validation shots across all six seed-1 models and adds
Tab 5 containing all 321 hollow-marker shots (55 figures). Nothing in the tester is shipped or committed.

### 120. Ripple-shape score in Google Doc Tab 3, Google Slides `16/18`–`17/18`, and 4-model 10% Tab 2 update

**Known-good command:** in vfe-peak-ml (authenticated `gdocs` / `gslides` CLIs, private to owner account):
```bash
# 1) Add Doc Tab 3 ("Ripple-Shape Score as a Network Input") and Slides 16/18-17/18 (deck 17 -> 19 slides):
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_m13_before.json
gslides readonly read 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo --json > scratch/gslides_m13_before.json
micromamba run -n $ENV python -u scratch/build_ripple_shape_gworkspace.py
gdocs mutate create-tab 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 \
  --title "Ripple-Shape Score as a Network Input" --index 2 --json > scratch/gdoc_tab3_m13_created.json
gdocs mutate batch 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --tab t.n8mufxadfja8 -f scratch/gdoc_tab3_m13_batch.json
gslides mutate batch 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo -f scratch/gslides_m13_batch.json --json > scratch/gslides_m13_res.json
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_m13_after.json
gslides readonly read 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo --json > scratch/gslides_m13_after.json
micromamba run -n $ENV python -u scratch/verify_ripple_shape_gworkspace.py

# 2) Build 4-model 10% audit (240 shots, 40 PNGs) and update Tab 2 in place (later expanded to 20% / 6 models in step 122):
micromamba run -n $ENV python -u scratch/make_gdoc_random_10pct_waveforms_with_ripple_shape.py \
  > scratch/2026-12-02_random_10pct_with_ripple_shape.log 2>&1
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_tab2_m13_before.json
micromamba run -n $ENV python -u scratch/inspect_tab2_m13_precheck.py
micromamba run -n $ENV python -u scratch/apply_tab2_m13_text_and_row.py
micromamba run -n $ENV python -u scratch/swap_tab2_m13_images.py
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_tab2_m13_after.json
micromamba run -n $ENV python -u scratch/verify_tab2_m13_update.py
```

**What it does:** `scratch/build_ripple_shape_gworkspace.py` writes clean-text-audited batch JSONs for Tab 3
(`t.n8mufxadfja8`, 8 sections, 3 tables, 0 images) and Slides `16/18` (`slide_1796177514746018372_0`, method +
9×7 reference table) and `17/18` (`slide_1796177514746450444_77`, result + 3×5 comparison table), keeping Appendix
(`slide_1796126057200485540_264`) last as `18/18` and renumbering all 16 existing page-number boxes.
`scratch/make_gdoc_random_10pct_waveforms_with_ripple_shape.py` adds the ripple-shape score (`★`, track 4) to the
240-shot 10% audit (`outputs/real/m13_ripple_shape/random_10pct_summary.json` and 40 PNGs in
`outputs/real/m13_ripple_shape/random_10pct_plots/`), and the Tab 2 helper scripts precheck exact string counts, apply
8 tab-scoped text replacements, insert and style Table 2 row 4, and swap all 40 inline images in place via
`gdocs mutate replace-image-safe`.

**Expect (observed 2026-12-02):**
- Tab 3 + Slides `16–17` (`verify_ripple_shape_gworkspace.py`): `DOC_TAB1_DIFFS: 0` (12 signed-URL rotations),
  `DOC_TAB2_DIFFS: 0` (40 rotations); `SLIDES_PAGE_BOX_UPDATES: 16`, `SLIDES_UNEXPECTED_DIFFS: 0` (9 rotations);
  `LIVE_NUMBER_CHECKS: 76` (0 mismatches); `LIVE_CLEAN_TEXT: doc=163, slides=90` (0 violations); previews in
  `scratch/m13_preview/` clean.
- 4-model 10% audit (`scratch/2026-12-02_random_10pct_with_ripple_shape.log`): exact closure on the three existing
  models against step 109; `ripple-shape score, seed 1`: P0 `<=0.02 ms` `221/240 (92.08%)`, `<=0.05 ms` `224/240
  (93.33%)`, med `0.0032`, max `1.6740 ms`, states `two=171, merged=67, none=2, review=15`; all 4 agree `220/240
  (91.67%)`, pairwise vs CR-median `233/240 (97.08%)`; forbidden-token audit passed on `25,170` plot text items.
- Tab 2 in-place update (`verify_tab2_m13_update.py`): `TAB1_DIFFS: 0`, `TAB3_DIFFS: 0`, `TAB2_EXPECTED_PARA_CHANGES:
  45`, `TAB2_TABLE2_ROW_ADDED: 1`, `TAB2_IMAGE_SWAPS: 40` (all `468.0 pt` wide), `TAB2_UNEXPECTED_DIFFS: 0`,
  `NUMBER_CHECKS: 10`, `CAPTION_AND_IMAGE_CHECKS: 120` (0 mismatches), `CLEAN_TEXT_AUDIT: 126` (0 violations).

### 121. 2026-12-02 P0-network retests and dip rule in Google Doc Tab 4 and Google Slides `18/21`–`20/21`

**Known-good command:** in vfe-peak-ml:
```bash
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_2026-12-02_before.json
gslides readonly read 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo --json > scratch/gslides_2026-12-02_before.json
micromamba run -n $ENV python -u scratch/build_2026_12_02_update.py
gdocs mutate create-tab 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 \
  --title "Network Retests and the Dip Rule" --index 3 --json > scratch/gdoc_tab4_2026_12_02_created.json
gdocs mutate batch 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --tab t.k72t4l728sy5 \
  -f scratch/gdoc_tab4_2026_12_02_batch.json > scratch/gdoc_tab4_2026_12_02_batch.log 2>&1
gdocs mutate insert-image-from-file 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 \
  outputs/real/m16_dip_rule/dip_study/dip_fraction_histogram.png \
  --tab t.k72t4l728sy5 --after "Figure 1:"
gslides mutate batch 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo \
  -f scratch/gslides_2026_12_02_batch.json --json > scratch/gslides_2026_12_02_res.json
gslides mutate insert-image-from-file 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo \
  --slide slide_1796217737736532570_98 \
  --file outputs/real/m16_dip_rule/dip_study/dip_fraction_histogram.png \
  --x 292 --y 60 --width 410 --height 287
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_2026-12-02_after.json
gslides readonly read 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo --json > scratch/gslides_2026-12-02_after.json
micromamba run -n $ENV python -u scratch/verify_2026_12_02_update.py
```

**What it does:** `scratch/build_2026_12_02_update.py` cross-checks every number against the runbook and score logs and
writes audited batch JSONs for Doc Tab 4 (`t.k72t4l728sy5`, `"Network Retests and the Dip Rule"`, 4 sections: Summary,
One Network on All Runs, All Inputs Together, No Minimum Rise for a P0 Hump; 3 tables + `dip_fraction_histogram.png` as
Figure 1 `kix.tkz9cprbyplk`, `468 pt` wide) and three new slides inserted before Appendix (`19 -> 22` slides total):
`18/21` (`slide_1796217737736176892_0`, `"No retest beats today's P0 input"`, 7×7 summary table), `19/21`
(`slide_1796217737736436969_65`, `"All six inputs together: no gain"`, 3×6 table), and `20/21`
(`slide_1796217737736532570_98`, `"No minimum rise for a P0 hump"`, histogram + 3 bullets), keeping Appendix last as
`21/21` and renumbering 18 existing page-number boxes.

**Expect (observed 2026-12-02):** `verify_2026_12_02_update.py` reports `0` structural diffs on Tabs 1–3 (`8 / 23 / 0`
signed-URL rotations), Tab 4 Figure 1 `kix.tkz9cprbyplk` at `468 pt`, `SLIDES_PAGE_BOX_UPDATES: 18`,
`SLIDES_UNEXPECTED_DIFFS: 0` (7 rotations), `LIVE_NUMBER_AND_STRUCTURE_CHECKS: 91` (0 mismatches), `LIVE_CLEAN_TEXT:
doc=123, slides=85` (0 violations); visual previews in `scratch/dec2_preview/` clean.

### 122. Tab 2 expansion to 20% random unseen-shot audit (`n = 480`, 80 figures, all six seed-1 models)

**Known-good command:** in vfe-peak-ml:
```bash
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_tab2_20pct_before.json
micromamba run -n $ENV python -u scratch/make_gdoc_random_20pct_6models.py
micromamba run -n $ENV python -u scratch/upload_tab2_random_20pct_6models.py > scratch/2026-12-02_tab2_20pct_upload.log 2>&1
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_tab2_20pct_after.json
micromamba run -n $ENV python -u scratch/verify_tab2_20pct_6models.py
```

**What it does:** `scratch/make_gdoc_random_20pct_6models.py` expands the stratified sample from 240 to 480 unseen T1
validation shots (`20.07%` of `2,392`, `120` per voltage, fixed seed `20261201`, preserving the original 240 shots as
an exact subset), evaluates all six seed-1 models (`CR-median input` `▼`, `fitted-subtracted input` `■`, `fitted extra
channel` `◆`, `ripple-shape score` `★`, `all runs` `✚`, `all inputs together (six channels)` `●`), asserts fixed
Card-network identity (`< 1e-9 s`) and exact 240-shot closure against `outputs/real/m13_ripple_shape/random_10pct_summary.json`,
renders 80 six-shot PNGs into `scratch/random_t1_20pct_6models_plots/` (`p0_model_random20_{9,10,11,12}V_{01..20}.png`),
and writes `scratch/random_t1_20pct_6models_summary.json`. `scratch/upload_tab2_random_20pct_6models.py` renames Tab 2
(`t.s2z0078fs0km`) to `"20% Random Waveform Audit"`, replaces Tab 2's body only (`--replace-all --tab t.s2z0078fs0km`),
and inserts all 80 PNGs idempotently (`1.6 s` spacing + retry backoff, checkpointed in `scratch/tab2_20pct_upload_progress.json`).

**Expect (observed 2026-12-02):** 240-shot closure PASS; plot audit passes on `52,052` text items across 80 figures;
shared Card peaks vs. stock finder (`n = 480`): all four `<=0.02 ms` `443/480 (92.29%)`, `<=0.05 ms` `472/480
(98.33%)`, `<=0.10 ms` `479/480 (99.79%)`, max `0.1045 ms`. Summary `P0` (`n = 480`) and hump states:

| Model (seed 1) | P0 ≤ 0.02 ms | P0 ≤ 0.05 ms | Med / Max P0 diff (ms) | two | merged | none | review |
|---|---|---|---|---|---|---|---|
| CR-median input | 441 / 480 (91.88%) | 447 / 480 (93.12%) | 0.0027 / 2.0804 | 341 | 135 | 4 | 25 |
| fitted-subtracted input | 428 / 480 (89.17%) | 444 / 480 (92.50%) | 0.0034 / 2.0827 | 343 | 126 | 11 | 30 |
| fitted extra channel | 442 / 480 (92.08%) | 448 / 480 (93.33%) | 0.0031 / 2.0827 | 343 | 136 | 1 | 25 |
| ripple-shape score | 440 / 480 (91.67%) | 447 / 480 (93.12%) | 0.0033 / 2.0819 | 342 | 133 | 5 | 29 |
| all runs | 442 / 480 (92.08%) | 448 / 480 (93.33%) | 0.0030 / 2.0837 | 339 | 140 | 1 | 32 |
| all inputs together (six channels) | 441 / 480 (91.88%) | 451 / 480 (93.96%) | 0.0032 / 2.0842 | 345 | 133 | 2 | 22 |

All six models agree on hump state on `424/480 (88.33%)` and differ on `56/480 (11.67%)` (first four `436/480`, first
three `448/480`). `verify_tab2_20pct_6models.py` passes `254/254` live checks (0 mismatches), `80/80` `468.0 pt` images,
`0` structural diffs on Tabs 1, 3, 4 (`12 / 0 / 1` rotations), and `0` clean-text/forbidden-token violations (`182` items);
exported PDF previews (`scratch/tab2_20pct_preview/`) clean.

### 123. Google Doc Tab 5: all hollow-marker unseen T1 validation waveforms (`n = 321 / 2,392`, 55 figures)

**Known-good command:** in vfe-peak-ml:
```bash
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_tab5_hollow_before.json
micromamba run -n $ENV python -u scratch/make_gdoc_hollow_marker_6models.py > scratch/2026-12-02_hollow_marker_6models.log 2>&1
micromamba run -n $ENV python -u scratch/upload_tab5_hollow_marker_6models.py > scratch/2026-12-02_tab5_hollow_upload.log 2>&1
gdocs readonly read 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --comments=false --json > scratch/gdoc_tab5_hollow_after.json
micromamba run -n $ENV python -u scratch/verify_tab5_hollow_marker_6models.py
```

**What it does:** `scratch/make_gdoc_hollow_marker_6models.py` runs all six seed-1 models across all `2,392` unseen T1
validation shots (`598`/voltage), verifies exact 480-shot bit-for-bit closure against step 122's summary, filters every
shot where ≥1 model draws a hollow review-candidate marker (`hump_review` with `hump_candidates`), renders `55`
equivalent six-model PNGs into `scratch/hollow_marker_t1_val_6models_plots/` (`p0_model_hollow_{9,10,11,12}V_{01..NN}.png`,
proportionally trimming the last batch of any voltage to its actual 1–6 row count with constant header height), and
writes `scratch/hollow_marker_t1_val_6models_summary.json`. `scratch/upload_tab5_hollow_marker_6models.py` creates Tab
5 (`t.wjw1v2x1f5mp`, `"All Hollow-Marker Waveforms"`, index 4), populates Tables 1–2, state-agreement + multiplicity
text, and 55 captions, and uploads all 55 PNGs idempotently (checkpointed in `scratch/tab5_hollow_upload_progress.json`,
retrying both rate limits and transient Drive-to-Docs `"problem retrieving the image"` errors).

**Expect (observed 2026-12-02):** 480-shot closure PASS; `0` review flags lacked candidates across all `14,352`
evaluations; `321 / 2,392 (13.42%)` filtered shots across `73 / 117` val runs (`9 V`: `72` shots / `12` figs, `10 V`:
`150 / 25`, `11 V`: `44 / 8` [last fig 2 rows], `12 V`: `55 / 10` [last fig 1 row]); hollow-marker multiplicity across
1–6 models: `114 / 64 / 53 / 31 / 30 / 29`; plot audit passes on `34,940` text items across 55 figures; shared Card
peaks (`n = 321`): `<=0.02 ms` `313/321 (97.51%)`, `<=0.05 ms` `321/321 (100.00%)`, max `0.0393 ms`. Per-model (`n =
321`, hollow column out of `2,392`):

| Model (seed 1) | P0 ≤ 0.02 ms | P0 ≤ 0.05 ms | Med / Max P0 diff (ms) | two | merged | none | hollow (of 2,392) |
|---|---|---|---|---|---|---|---|
| CR-median input | 243 / 321 (75.70%) | 246 / 321 (76.64%) | 0.0051 / 1.7126 | 96 | 201 | 24 | 134 (5.60%) |
| fitted-subtracted input | 212 / 321 (66.04%) | 233 / 321 (72.59%) | 0.0069 / 1.7100 | 82 | 193 | 46 | 157 (6.56%) |
| fitted extra channel | 241 / 321 (75.08%) | 245 / 321 (76.32%) | 0.0052 / 1.7118 | 98 | 200 | 23 | 133 (5.56%) |
| ripple-shape score | 227 / 321 (70.72%) | 232 / 321 (72.27%) | 0.0063 / 1.7157 | 93 | 199 | 29 | 151 (6.31%) |
| all runs | 240 / 321 (74.77%) | 245 / 321 (76.32%) | 0.0053 / 1.7169 | 92 | 214 | 15 | 150 (6.27%) |
| all inputs together (six channels) | 229 / 321 (71.34%) | 245 / 321 (76.32%) | 0.0061 / 1.7091 | 106 | 189 | 26 | 124 (5.18%) |

All six models agree on hump state on `86/321 (26.79%)` and differ on `235/321 (73.21%)`.
`verify_tab5_hollow_marker_6models.py` passes `179/179` live checks (0 mismatches), `55/55` `468.0 pt` images, `0`
structural diffs on Tabs 1–4 (`12 / 80 / 0 / 1` rotations), and `0` clean-text/forbidden-token violations (`157` items);
exported PDF previews (`scratch/tab5_hollow_preview/`) clean.
