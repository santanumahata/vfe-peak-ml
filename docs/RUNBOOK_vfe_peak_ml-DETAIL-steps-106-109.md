# VFE-board QC peak finding (ML) — Runbook (detail), steps 106–109: self-contained P0-model study deliverables and unseen-shot waveform audits

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-01. Packages the three-input P0-model study of steps 99–102 (plus the 15.0 ms P01 clock-lock check
of steps 103–105 in the Google deliverables) into four self-contained artefacts dated 2026-12-01: a 12-page LaTeX
report (`writeup/outputs/p0_model_report.pdf`), a 16-slide Metropolis Beamer talk (`talk/outputs/p0_model_slides.pdf`),
a private Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`, Tab 1 report + Tab 2 10% random multi-model
waveform audit), and a private 17-slide Google Slides deck (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`). All
deliverables use the three exact input names (`CR-median input`, `fitted-subtracted input`, `fitted extra channel`),
keep internal repository paths and script names out of rendered pages/slides, and pass automated numeric, visual, and
clean-text audits. Nothing is shipped or committed; the tester is unchanged.

### 106. Self-contained P0-model study figures, TikZ diagrams, LaTeX report (12 pages), and Metropolis Beamer talk (16 slides)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u writeup/make_p0_model_figures.py
mkdir -p scratch/tikz_build
for diag in p0_model_window_channels p0_model_readout_decision; do
  pdflatex -interaction=nonstopmode -output-directory=scratch/tikz_build writeup/src/diagrams/${diag}.tex
  pdftoppm -png -r 300 -singlefile scratch/tikz_build/${diag}.pdf writeup/plots/${diag}
  cp writeup/plots/${diag}.png talk/plots/${diag}.png
done
mkdir -p writeup/outputs talk/outputs
pdflatex -interaction=nonstopmode -output-directory=writeup/outputs writeup/src/p0_model_report.tex
pdflatex -interaction=nonstopmode -output-directory=writeup/outputs writeup/src/p0_model_report.tex
pdflatex -interaction=nonstopmode -output-directory=talk/outputs talk/src/p0_model_slides.tex
pdflatex -interaction=nonstopmode -output-directory=talk/outputs talk/src/p0_model_slides.tex
micromamba run -n $ENV python -u scratch/verify_p0_study_numbers.py
```

**What it does:** `writeup/make_p0_model_figures.py` (pseudocode `workflow/pseudocode/2026-12-01_p0_model_figures.md`)
reads `outputs/real/m12_background_input/{score_summary.json,score_per_model.csv,logs/*}` and two T1 validation
windows from `outputs/real/m8_v2_0/shots.npz` (9 V `smooth`, 10 V `ripple`), renders five Matplotlib figures
(`p0_model_summary_metrics.png`, `p0_model_per_voltage.png`, `p0_model_training_curves.png`,
`p0_model_example_windows.png`, plus `p0_model_bench_merged_display.png` rendered offline via the tester's own
`PlotPanel` with `QT_QPA_PLATFORM=offscreen` using `CR-median input, seed 1` on four local T4 `.trc` traces), checks
`PlotPanel` vs. `ml_peaks_row` closure on all four hump-state cases (`two`, `merged`, `merged + review`,
`none + review`) and 18 logs (198 epochs) against `metrics.json` within `1e-5`, audits all rendered text items, and
mirrors all PNGs to both `writeup/plots/` and `talk/plots/`. The two standalone TikZ diagrams
(`writeup/src/diagrams/p0_model_window_channels.tex`, `p0_model_readout_decision.tex`) are compiled locally (no
external diagram renderer) and mirrored to `talk/plots/`. Two-pass `pdflatex` builds the 12-page report
(`writeup/outputs/p0_model_report.pdf`, `% \src{...}` comments on every reported number) and the 16-slide Beamer deck
(`talk/outputs/p0_model_slides.pdf`). `scratch/verify_p0_study_numbers.py` cross-checks every `% \src` path on disk,
every summary/per-voltage/verdict number, all 9 per-model rows and 64-char SHA-256 checksums, training/closure stats,
and byte parity across `writeup/plots/` and `talk/plots/`.

**Expect (observed 2026-12-01):** `writeup/outputs/p0_model_report.pdf` builds cleanly (12 pages, 0 undefined
references, 0 `Overfull \hbox`); `talk/outputs/p0_model_slides.pdf` builds cleanly (16 slides, 0 content-slide
overflows); `7/7` core PNGs are byte-identical in `writeup/plots/` and `talk/plots/`; `make_p0_model_figures.py`
built-in audit passes on 145 rendered text items; `scratch/verify_p0_study_numbers.py` passes all 883 checks (103
`% \src` paths on disk, 312 summary/per-V/verdict checks across all 4 deliverables, 324 per-model scores & SHA-256
checks, 144 training/closure checks); 0 forbidden framing/path/pronoun hits across `.tex`, `.py`, and `pdftotext`.

### 107. Google Doc (Tab 1, 14 sections) and Google Slides (17 slides), including the 15.0 ms P01 clock-lock section and slide

**Known-good command:** in vfe-peak-ml (via authenticated `gdocs` / `gslides` CLIs, private to owner account, no sharing):
```bash
# Initial mirror of the 12-section report + Section 13 (step 108) into Google Doc 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8:
gdocs mutate import-md scratch/p0_model_report_gdoc.md --update 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --auto-fit-tables
# Insert core Figures 1-7 via gdocs mutate insert-image-from-file (468 pt wide, aspect preserved).
# Initial 16-slide deck into Google Slides 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo:
gslides mutate batch 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo -f scratch/p0_model_slides_batch.json --json
# Insert core Figures 1-7 via gslides mutate insert-image-from-file at native aspect ratios.
# Surgical addition of the 15.0 ms P01 clock-lock result (step 105, scratch/2026-12-01_hump_clock_lock.png):
gslides mutate batch 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo -f scratch/gslides_sec14_batch.json --json > scratch/gslides_sec14_res.json
gslides mutate insert-image-from-file 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo \
  --slide slide_1796138812776526584_0 --file scratch/2026-12-01_hump_clock_lock.png --x 326 --y 52 --width 376 --height 326
gdocs mutate batch 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 -f scratch/gdoc_sec14_batch.json
gdocs mutate insert-image-from-file 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 \
  scratch/2026-12-01_hump_clock_lock.png --after "Labelled hump time against A1's edge time"
```

**What it does:** mirrors the self-contained study into a pageless Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`,
Tab 1 `t.0`) and a 16:9 Metropolis-styled Google Slides deck (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`), then
surgically adds the step-105 15.0 ms P01 clock-lock finding (including the burn-in caveat and A1-edge-relative window
clarification): Slide `15/16` (`The P01 Hump at 15.0 ms: Converter C, Not Background`, `slide_1796138812776526584_0`,
reordered after `Discussion: What the Numbers Show` and before Appendix `16/16`, renumbering only the 15 existing
page-number boxes `1/16`–`16/16`) and Doc Tab 1 Section 14 (5 paragraphs, 5×4 Table 10, and Figure 12 at `468 × 406 pt`).

**Expect (observed 2026-12-01):** AST diff (`scratch/gslides_before.json` vs. `scratch/gslides_after.json`) reports
`0` unexpected diffs across the title slide, slides `1/16`–`14/16`, and Appendix `16/16` (17 slides total; uniform
image scale `106.1156`); AST diff (`scratch/gdoc_before.json` vs. `scratch/gdoc_after.json`) confirms Sections 1–13
text/tables/images (`0..215`) are byte-identical (only `borderBottom` added on trailing element `216` as section
divider); exported slide thumbnails and Doc pages 1–24 visually verified clean; 0 forbidden/pronoun hits.

### 108. 1% random unseen-shot audit (`n = 24`, with `Vin` overlay) in Google Doc Tab 1 Section 13

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/make_gdoc_random_waveforms.py
# Replace the four Section 13 inline images in Tab 1 (t.0) safely without altering Tab 1 text:
# gdocs mutate replace-image-safe 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 writeup/plots/p0_model_random_t1_<V>.png --image-id <oid>
```

**What it does:** draws a 1.00% stratified random sample of the 2,392 unseen T1 validation shots (`24` shots = `6` per
voltage at 9, 10, 11, and 12 V, fixed seed `20261201`) from `outputs/real/m8_v2_0/shots.npz`, runs the retained
`CR-median input, seed 1` model (`outputs/real/m12_background_input/cr_median_s1/peak_model.json`), compares against
the stock finder on card peaks (`A1`, `B1`, `A2`, `B2`) and summary `P0`, renders 4 six-shot comparison figures
(`writeup/plots/p0_model_random_t1_{9,10,11,12}V.png`, full turn-on trace left + P0 zoom right, with input voltage
`Vin [V]` overlaid on a right-hand y-axis), writes exact counts to `scratch/random_t1_audit_summary.json`, and
updates Figures 8–11 in Tab 1 Section 13 (Table 9 + Figures 8–11; `writeup/outputs/p0_model_report.pdf` untouched).

**Expect (observed 2026-12-01):** `A1` `23/24` (`95.83%`) ≤ 0.02 ms, `24/24` (`100.00%`) ≤ 0.05 ms (median `0.0037 ms`,
max `0.0272 ms`); `B1`, `A2`, `B2` all `24/24` (`100.00%`) ≤ 0.02 ms (medians `0.0018`, `0.0036`, `0.0025 ms`; max
`0.0057`, `0.0111`, `0.0056 ms`); summary `P0` (`n = 24`) `22/24` (`91.67%`) ≤ 0.02 ms, `23/24` (`95.83%`) ≤ 0.05 ms
(median `0.0024 ms`, max `0.2908 ms` on Run `00670` shot `3` at 11 V, resolved as `two`); hump states `14 two`
(`58.33%`), `10 merged` (`41.67%`), `0 none` (`0.00%`), `1 review` (`4.17%`, Run `00687` shot `0` at 10 V). Built-in
text audit passes on `2,430` text items across the 4 figures; Tab 1 text 100% unchanged after `replace-image-safe`.

### 109. 10% random unseen-shot multi-model audit (`n = 240`, 40 figures with `Vin` overlay) in Google Doc Tab 2

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u scratch/make_gdoc_random_10pct_waveforms.py
gdocs mutate create-tab 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --title "10% Random Waveform Audit" --index 1 --json > scratch/gdoc_tab2_created.json
micromamba run -n $ENV python -u scratch/upload_tab2_random_10pct.py
```

**What it does:** draws a 10.03% stratified random sample of the 2,392 unseen T1 validation shots (`240` shots = `60`
per voltage at 9, 10, 11, and 12 V, fixed seed `20261201`) from `outputs/real/m8_v2_0/shots.npz` (slicing each archive
array once before spawning `8` worker processes), evaluates all three seed-1 study models (`CR-median input`,
`fitted-subtracted input`, `fitted extra channel`), asserts fixed Card-network identity across all three (`< 1e-9 s`),
renders 40 six-shot PNGs (`scratch/random_t1_10pct_plots/p0_model_random10_{9,10,11,12}V_{01..10}.png`, 180 DPI) with
full trace (left) and P0 zoom (right), `Vin [V]` right y-axis, and three vertically staggered P0 marker tracks
(`▼ CR-median input`, `■ fitted-subtracted input`, `◆ fitted extra channel`; warm-rust P0 zoom title whenever models
disagree on hump state), writes `scratch/random_t1_10pct_summary.json`, builds `scratch/gdoc_tab2_batch.json`, and
populates Google Doc Tab 2 (`t.s2z0078fs0km`) with summary Tables 1–2 and all 40 captioned PNGs (idempotent upload with
retry backoff on transient Drive rate limits).

**Expect (observed 2026-12-01):** shared Card peaks vs. stock finder: `A1` `222/240` (`92.50%`) ≤ 0.02 ms, `236/240`
(`98.33%`) ≤ 0.05 ms, `239/240` (`99.58%`) ≤ 0.10 ms (median `0.0029 ms`, max `0.1045 ms`); `B1`, `A2`, `B2` all
`240/240` (`100.00%`) ≤ 0.02 ms (medians `0.0016`, `0.0034`, `0.0020 ms`). Summary `P0` (`n = 240`) and hump states:

| Model (seed 1) | P0 ≤ 0.02 ms | P0 ≤ 0.05 ms | Med / Max P0 diff (ms) | two | merged | none | review |
|---|---|---|---|---|---|---|---|
| CR-median input | 220 / 240 (91.67%) | 223 / 240 (92.92%) | 0.0027 / 1.6764 | 171 (71.25%) | 66 (27.50%) | 3 (1.25%) | 12 (5.00%) |
| fitted-subtracted input | 213 / 240 (88.75%) | 222 / 240 (92.50%) | 0.0033 / 1.6697 | 175 (72.92%) | 59 (24.58%) | 6 (2.50%) | 13 (5.42%) |
| fitted extra channel | 218 / 240 (90.83%) | 221 / 240 (92.08%) | 0.0031 / 1.6738 | 173 (72.08%) | 66 (27.50%) | 1 (0.42%) | 15 (6.25%) |

All three models agree on hump state on `222/240` shots (`92.50%`) and disagree on `18/240` (`7.50%`); pairwise with
`CR-median input`: `227/240` (`94.58%`) for `fitted-subtracted input` and `231/240` (`96.25%`) for `fitted extra
channel`. Built-in plot audit passes on `25,552` text items across 40 figures; live Doc re-read
(`scratch/gdoc_with_tab2_after.json`) confirms Tab 1 text 100% unchanged (`12` images, all `468 pt` wide), Tab 2 has
`2` tables and `40/40` paired `Figure N:` caption + `468 pt` PNG images, visual exports clean, and 0 forbidden/pronoun
hits across Tab 1, Tab 2, and all scripts.
