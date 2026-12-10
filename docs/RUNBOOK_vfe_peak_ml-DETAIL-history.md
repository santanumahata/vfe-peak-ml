# VFE-board QC peak finding (ML) — Runbook (detail): history by step range

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Steps 17–21 retrain on the finder's own P0 and on synthetic merged peaks, compare that
model with today's finder and show every held-out shot of one test type in the tester GUI.

Steps 22–24 prepare my own review as the label source: today's finder against an
out-of-sample network answer on every shot, the disputed shots in the GUI ordered by the size
of the difference, and the figure behind the candidate-peak rule the review uses.

Steps 25–31 finish the review and use it: the disputes that hold no decision are found and
answered automatically, the rest by a written rule; the answers become labels, the network is
retrained on them and scored with the finder against the corrected reference, the shots that
held a decision get their own GUI folder, and a note for my guide is built.

Steps 32–43 study the C+D bump (P0) in front of A1: the background of a window aligned on A1's
left edge (the switching ripple), pseudo windows with two synthetic converter humps on real
donors, a second rule-based P0 finder (v2), the stock P0 re-run on the windows, blind eye picks
on held-out shots, a P0 network trained on pseudo windows and fine-tuned with v2's labels,
scores against pseudo truth and against the eye picks, a small A1–B2 network, a short note and a
detailed report.

Steps 44–55 take a pull of new runs from EOS through the existing chain: list the runs after the
last local one and copy the incoming_A and burnin_A runs, build their dataset, run today's finder,
the finder's P0 relabel and both networks (model a, the review-label U-Net; model b, the P0-study
pair) on every shot, compare them landmark by landmark, pair each card's incoming_A run with its
burnin_A run and measure the change with the tester's own point summary, and write a summary PDF
and a detailed report.

Steps 56–58 run model b inside the tester GUI on this laptop, check its answers against
`src/predict_runs.py` on every new shot and on the GUI's own inputs, and take my four reports into one.

Steps 59–62 decouple peak detection from post-detection guard flags in `lvr-tester-mlpm`, add localized
B1/Tower-1 amplitude scaling to Card U-Net augmentation, retrain Peak Model v1.2 on `lxplus-gpu.cern.ch`
across 432 EOS runs (`00449..00932`, holding out short and gate runs), validate blind on `00933..00936`
and `00905`/`00882`/`00920`/`00876`, ship v1.2 into `lvr-tester-mlpm`, and build the 30-page v1.2 slide deck.

Steps 63–67 build the two-part burn-in and ML peak-finding presentation (`talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`,
39 pages): ML-free Part 1 figures (stock-finder 10 V histograms and discrete-day date trend), `conf >= 0.5` filtered
discrepancy waveforms plus a 99-panel Backup gallery, headless v1.2 Operator GUI captures on run `00729`, and a live
CPU inference benchmark comparing Peak Model v1.2 against the stock finder.

Steps 68–74 pull the Nov 23–24 EOS runs (`00937..01095`, 153 `incoming_A` + 2 `bench_check`), upgrade `lvr-tester-mlpm`
to voltage-aware Peak Model v2.0 (`I + Vin`, 3-channel Card & P0 U-Nets, Ohm's-law-coupled pseudo windows, physics
absent-Tower-1 & all-absent synthesis, and `conf_min = 0.50` card absence detection fixing blind `00876 LVR5A-00267`
20/20), train and validate across 583 runs / 11,704 shots on LXPLUS Tesla T4 GPU (`LCG_110_cuda`), score all 553
confirmed EOS runs (`00449..01095`), generate `Vin`-free pairwise relative-shift plots for Part 1 (Stock Finder, ML-free)
and Part 2 (ML v2.0), and compile/verify the 46-page presentation `talk/outputs/burnin_and_ml_peak_finding_santanu.pdf`.

Steps 75–78 diagnose the 10–12 V ramp-clipping saturation in `v2.0`'s P0 voltage channel, measure the exact RL bench
impedance ($R_{\mathrm{eff}} = 0.433\,\Omega$, $L_{\mathrm{eff}} = 27.4\,\mu\text{H}$, $\tau = 63.3\,\mu\text{s}$,
$R^2 = 0.993$) and quadrature ripple suppression (2–4× cleaner hump/ripple SNR in `Vin`), upgrade Stage-2 P0 U-Net to
4-channel RL-coupled Peak Model `v2.1` (`I`, `Vin/12`, causal RL-aligned high-pass `Vin` sag, `-dVin/dt`) with R+L
pseudo windows, retrain/export locally on RTX 4070 (`seed=1`, 16+6 epochs, exact closure 0/2,392 differ), verify dual
blind EOS gates (`00933..00936` P0 `100% <= 0.1 ms`, `p99 0.062 ms`; `01092..01095` pass; `00876` 20/20 clean), re-score
all 553 EOS runs, update the presentation to 47 pages (`burnin_and_ml_peak_finding_santanu.pdf`), and build the
standalone technical report `writeup/outputs/lvr_peak_ml_v2_1_report.pdf`.

Step 79 finds that the P0 fine-tune of `v2.1` drops every one-hump window, fine-tunes with them included and exports
the candidate `v2.2-onehump`.

Steps 80–85 run `v2.2-onehump` from a fresh lxplus clone of Onur's tester (my 33 changed files on top) on every shot of
all 820 confirmed A runs on EOS and on the release-gate test sets T2–T4, T4 being the 267 new A runs of 25–27 November;
count P01/P02 only at hump confidence ≥ 0.5 and set every burn-in number that uses them side by side without and with
that cut; and build the 8-page report `writeup/outputs/lvr_peak_ml_v2_2_report.pdf` for Onur and Werner.

Steps 86–93 move a lone pseudo label to P01, train and gate the `v2.3-lonehump` candidate, check it by eye on 60 T4
shots and report it against the stock finder on T4. Steps 94–97 add the hump-state read-out `v2.4-merged` (P01 =
converter C, P02 = converter D of card A, named only when both humps pass the labels' size tests, else "P01 and P02
merged" with a review flag), export it with v2.3's weights, score it against v2.3 and trace its unflagged losses to the
P0 network. Decided 2026-12-01: `v2.4-merged` is the candidate; v2.2 stays shipped. Step 98 makes the plot panel and
`ml/ml_peaks.csv` show the merged hump and, on review shots, both network humps.

Steps 99–102 retest a background-subtracted current as the P0 network's input: the current above the labels' fitted
background in place of today's current above one median of the quiet stretch, or beside it as a fifth channel. Three
inputs × seeds 1–3 are trained on the laptop (the interactive lxplus-gpu T4 ran 30–50× slower and was stopped),
exported with the v2.4 read-out and scored against a win rule fixed before training: no input beats today's, which
stays.

Steps 103–105 diagnose the 15.0 ms P01 bump at 10–12 V (fitted background on 9 shots, RC/slip test on 14 shots, and
clock test against A1's edge across all 2,392 T1 shots): P01 stays at a fixed scope time at every voltage including
9 V (no ripple), so the bump is converter C and the rule labels stand. Steps 106–109 package the self-contained
2026-12-01 study into a 12-page LaTeX report, a 16-slide Beamer talk, a private Google Doc (Tab 1 with 14 sections
including the 15.0 ms clock-lock section and a 1% = 24-shot `Vin`-overlaid random audit, plus Tab 2 with a 10% =
240-shot, 40-figure multi-model `Vin`-overlaid audit), and a 17-slide Google Slides deck.

Steps 110–113 (2026-12-02) retrain the P0 network of today's input on all runs so far: the 466 T1 training runs plus
the T4 runs of 25–27 Nov (runs of the T4 eye-check shots and runs with a dropped shot left out), 13,592 training
shots in 680 runs in place of 9,312 in 466; the 117 T1 validation runs stay as they were. Today's code first gives
back the T1 dataset, its labels and its anchors bit for bit. Three seeds trained on the laptop are scored against
the win rule fixed before training: better on the T1 two-hump and one-hump labels, two clear eye picks worse on
average, so the all-runs network does not win and today's network stays. The ripple-shape retest of the same day is
recorded under steps 118–119.

Steps 114–115 (2026-12-02) follow two requests of the day. Step 114 adds `background_input` `all_inputs` to the
tester: one P0 input with every input tested so far (today's four channels, the current above the labels' fitted
background, the ripple-shape score), with its tests; steps 116–117 train and score it. Step 115
asks whether a hump needs a minimum rise above the lowest point between it and the other hump, relative to its
height above the floor, after v2.4 named P02 on a nearly flat shelf (run 00491, shot 0, 9 V: dip fraction 0.036).
Four of my 100 clear eye picks that saw two humps lie below 0.05 (lowest 0.022) and the histogram has no valley, so
no cut drops the shelves without dropping humps I see: no dip rule, and the labels and the read-out stay.

Steps 116–117 (2026-12-02) train the six-channel P0 network on the m8 T1 training runs with step 101's recipe
(seeds 1–3, the m13 ripple reference) and score it with step 102's measures and win rule, fixed before training,
against step 101's cr_median seeds: A −0.52, B −1.26, C +2.93 points, so it does not win and v2.4 stays the
candidate. The same day the card was cut to the chain that rebuilds and checks v2.4 (Conventions).

Steps 118–119 (2026-12-02, executed early before steps 110–117) study split-Gaussian bump shapes of switching ripple
versus P0 humps on the 9,312 m8 training windows, port the 5-channel `ripple_shape_score` input and 8-reference
`ripple-reference` command into the tester with exact port closure (200/200 windows), train and export seeds 1–3 on the
laptop (closures pass, 0/2,392 differ), and score them against step 101's cr_median seeds: A −1.30, B −0.31, C −0.24
points at ~3.6× slower inference, so it does not win and cr_median stays.

Steps 120–123 (2026-12-02) bring the private Google Doc (`1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8`) and private
Google Slides deck (`1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo`) up to date (5 tabs, 22 slides, Appendix kept last
as `21/21`): Tab 3 and Slides `16/18`–`17/18` for the ripple-shape score (plus an in-place 4-model Tab 2 update), Tab 4
and Slides `18/21`–`20/21` for the all-runs, six-channel, and dip-rule work, Tab 2 expanded to a 20% (`n = 480`, 80 figures) six-model unseen-shot audit with `Vin`, and Tab 5 added with all 321
hollow-marker unseen T1 validation shots across all six seed-1 models (55 proportionally sized figures).

Steps 124–130 (2026-12-02) execute the three-phase m17 burn-in RC study and publish it to the private Google Doc.
Phase 1 (step 124) verifies that all 18 exported P0 networks share one identical Card-network weight fingerprint,
benchmarks five ensemble rules under a rule fixed before inspecting burn-in data, and selects R3 (15 networks without
fitted_subtracted, plurality state vote, median peak time; A 90.62%, B 93.04%, C 3.41%). Phase 2 (steps 125–128)
pulls 837 new EOS files (`253` confirmed runs, `10,120` verified traces, `5,060` shots, `105` burn-in pairs incl.
`8` held out, plus same-day and 15-day controls), measures strong negative burn-in shifts on A1 and B1 in both
`mid = (A2+B2)/2` and raw scope time `none` alongside the reference-free `B1 − A1` gap and the Tower-2 `bench_15d`
drift caveat, documents the post-burn-in P0 two-hump collapse (10 V `68.8% → 8.8%`), and maps shifts to enable
`ΔC/C (%)` under ASSUMED circuit constants across `(r, δ)` (`A −3.6%` to `−2.4%`, `B −6.7%` to `−5.3%` at nominal
`r = 0.5, δ = 1.0 ms`; cross-voltage `χ²/dof` and width scaling tested, showing `r = 0.1`'s lower `χ²/dof` is
heavily aided by `2–4×` larger `σ_dcc`). Phase 3 (step 129) builds a leave-one-card-out forward model driven by an
ASSUMED 10-cycle `25 → 80 → 25 °C` profile (`90 h`) with non-monotone `shift_rescale → shift_only` fallback and
capped P0 window, cutting `A1–B1` RMSE by `76–79%` at `r = 0.5` (`68–76%` at `r = 0.1`, where `Vin(t)` round-trip
error jumps `4–5×`). Step 130 writes local `outputs/real/m17_burnin_rc/summary.md` and adds verified Tab 6
(`t.wf7g3n7e5u7`, 6 tables, 16 visually inspected plots, `105/105` live checks, `0` AST diffs on Tabs 1–5).

Steps 131–133 (2026-12-02) extend the m17 forward study and expand the private Google Doc to eight tabs. Step 131 adds
a local CircuiTikZ enable-RC + pipeline schematic, attaches bottom `After / Pred` ratio strips to balanced 2-card and
`2×2` `P0, A1, B1` overlays, and projects all `105` burn-in cards to `10×` (`900 h`) and `20×` (`1,800 h`) under the
`ASSUMED` trapezoid thermal profile. Step 132 audits Phase-3 residuals across all `420` rows, uncovering two discrete
production burn-in batches (`2026-11-05 → 20` `n = 56` vs `2026-11-11 → 26` `n = 49`) that resolve both the Tower-2
step (`p = 1.3e-18`) and genuine Card-A shift split (`p = 1.2e-14`), shows pre-burn-in scope covariates carry zero
within-batch LOO skill (`R² < 0`), and introduces voltage-dependent `ΔC/C(V)` + exact Kirchhoff additive pulse
superposition (raising LOO `A1–B1` gain to `81.0–85.1%` with `0/420` `20×` failures while proving the `12 V` `+5.7%`
B1 surge is intrinsic). Step 133 updates Tab 6 to v4 (`8T/28F`) and creates verified Tab 7 (`20×`, `t.oem4ehmb79v5`)
and Tab 8 (refined model, `t.s0lql8mpjbdt`).

Steps 134–136 (2026-12-02 to 2026-12-03) complete the higher-order ODE sensitivity tests, smooth thermal-profile check,
rendered LaTeX derivations, and primary literature audit across Tabs 6–8 and a standalone PDF. Step 134 verifies
2nd-order RLC and nonlinear MLCC `C(V)` solvers to `< 10⁻¹⁰ V` in matched-frame `Vin`, shows smooth logarithmic-rise /
exponential-cool `T(t)` shifts re-calibrated `20×` Arrhenius scaling by only `+1.77%` (`1.7413×` vs `1.7110×`), finds a
critically damped 2nd-order RLC (`ρ_{L/C} = 0.25`) sharp optimum under single `ΔC/C` (`B1` spread `1.24% → 0.53%`, KCL
gain `81.45% → 85.64%`, all ODE orders converging to `86.82–86.96%` under `V-dep.+Batch`), and renders granular
`0× → 20×` KCL morphing trajectories (`0/420` failures). Step 135 renders 8 `300 dpi` descriptive-variable `pdflatex`
equation cards and a 5-page standalone spec + verbatim-citation PDF (`waveform_morphing_math_spec.pdf`), backed by a
literature review establishing Arrhenius logarithmic aging as the nominal 1-point Class-II MLCC model (`N^0.5` kept as
a worst-case ceiling; KWW stretched exponential flagged for multi-point DC-bias tests). Step 136 syncs all 8 equation
cards and `30` matching prose/table symbols across Tabs 6–8 with zero raw-LaTeX / zero-tofu enforcement and appends
Section 6 (`References, Verbatim Citations & Motivation Audit` + Table 5) cleanly at the end of Tab 8 (`--index 19490`,
Tab 6 `151/151`, Tab 7 `34/34`, Tab 8 `84/84`, Tabs 1–5 `0` AST diffs, PDF previews verified).

Steps 137–139 (2026-12-03) execute the Phase-4 literature-driven extrapolation tests, build dedicated per-model
Before/After/Predicted waveform overlays, and add verified Tab 9 to the private Google Doc. Step 137 maps room-temp
shelf age `t_pre` onto the `80 °C` Arrhenius clock (showing `t_pre = 1 d` puts both `A1` `1.14%/dec` and `B1`
`2.33%/dec` inside zero-bias X7R `1.0–2.5%/dec`, whereas `180 d` requires an unphysical `18.71%/dec`), propagates six
`1×`-anchored logarithmic, KWW stretched-exponential, and `N^0.5` models across all `105` `10 V` cards via KCL
superposition (`0/105` failures; peak inrush stays flat at `3.75 A` for all physical log/KWW models and climbs to
`4.17 A` exclusively under `N^0.5`), checks `bench_15d` room-temp aging (`44.1 d` plausible for Tower-1 vs `7.6 d`
unphysical for Tower-2 `LVR5B-0001`), falsifies a uniform aged dielectric `Δκ_bias` via opposite-sign 420-row LOO RK4
fits (`A1 −0.0089/−0.0102` vs `B1 +0.0075 V⁻¹`), and quantifies paired `2×/3×` discrimination (`n = 2–6` cards at `2×`,
`n = 1–3` at `3×`) plus single-card `150 °C` de-aging (`15.0σ–18.8σ`). Step 138 builds `3 × 2` per-model Before/After/
Predicted overlays on held-out `LVR5A-00228` (`90.42%` `1×` LOO gain) and `LVR5A-01303` (`81.28%` gain, `< 1e-5 A` vs
`refined_per_card.csv`) plus 2 `300 dpi` Tab 9 `pdflatex` equation cards. Step 139 creates and verifies Tab 9 v4
(`t.fgttkdqso1dd`, `Literature Review & Extrapolation Tests`, strict 3-part layout `Literature Review → Extrapolation &
Equations → Plots`, plain-English Section 1, `76/76` live checks, Tabs 1–8 `0` AST diffs, 11-page PDF preview clean).

**2026-12-03 — Steps 140–142 (Doc 2 citation pass).** I added a `References (Eq. N)` line under each of the 11
extrapolation/prediction equation images on Doc 2 Tabs 1–4 and bibliography entries `[18]`–`[25]` on Tab 4, citing a
source only where it states the term directly and tagging every other term `ASSUMED` or `by analogy`. A read-only
audit of the cards then showed the cards themselves still implied support they did not have, so I recompiled 9 cards
with `ASSUMED` tags and swapped them in place at `468 pt`. I reworded `N^0.5` from "ceiling / upper bound" to an
`ASSUMED` worst-case reference (it bounds only the `β = 0.5` KWW family; a log law passes it at `20×` for shelf age
`≥ 105.2 d`), replaced the Family A link with the Vishay X7R drift white paper, corrected the NEPP paper's description
(crack screening, not aging) and the `[9]` `E_a` wording, and added the open Test 3A tension (bench age `44.1 d` needs
`4.84 / 9.94 %/dec`, `2.4–5×` the assumed `2.0`). The live verifier passes (links `18 / 9 / 36 / 134`, `62` images,
`25` tables, Tab 5 byte-identical). I then checked the manufacturer aging rates and the aging `E_a` myself and
rewrote Tab 4 Family A: the dead DigiKey "KEMET" link became KEMET datasheets (X5R `5.0 %`, Y5V `7.0 %` maximum), X7R
`1–2.5 %/dec` is now tied to Knowles, ATC, Johanson and Vishay, and "`E_a ≈ 0.5–0.9 eV`" became Mason 1955 (`≈ 0.82
eV`, two temperatures) plus the `0.4–1.1 eV` review range, with no `E_a` found for DC-bias drift; `[26]`–`[27]` were
added. A last pass fixed the rest: the Tab 3 KEMET quote is real but comes from KEMET's F3101 leaded-MLCC
catalog, not a DigiKey article; the TDK quote comes from TDK's Electronics ABC page, not a "technical guide"; the
Johanson quote now matches its source; Genenko et al. (2015), a PZT/BNT/KNN review, no longer backs the DC-bias
two-stage claim, which now rests on Tsurumi et al. (2005, 2008) as they state it; and the dead TDK links point at
live pages.

Steps 143–149 (2026-12-04) start Stage 2 of my SPICE → 8-peak finder → burn-in plan: the m18 spice8 finder, a copy of
the production U-Net with 25 outputs (visible peak and branch apex of eight converters, nine unmixed currents), trained
only on shots of my Stage 1 circuit and scored on the existing real benchmarks with a win rule fixed before training
(steps 143–145). An early model on 10k shots of the pooled v6 deck found no real A1 or B1: that card A is a 63-card
average with humps 2–3 times too smooth. Card A then came from seven per-card fits, and the model got a 0.5 A zoom
input channel. The full model, trained on 100k such shots on a CERN GPU (step 146), fails both parts of the win rule:
of the eight rows only the card peak B1 passes, and the C2/D2 audit fails (step 147). The error anatomy (step 148)
shows two sim-to-real problems: the synthetic C1 → D1 gap is about twice the real P01 → P02 gap, so the network puts
the second hump 0.8 ms late; and card B's A2 and B2 lose confidence at 11–12 V. A no-zoom ablation on the same shards
(step 149) shows that the zoom channel is not the single cause of the second: without it B2 holds through 11 V and A2
is lost at every voltage. The first sent the simulator back to the LVR v5 schematics (spice/reverse runbook steps
24–26).

On 2026-12-05 I tried to build the next m18 training set from the schematic deck (spice/reverse runbook steps
27–31): per-run templates fitted to the 43 replay runs that are in no benchmark set, every shot smoothed around its
template, half of the after-burn-in shots moved back to before-burn-in timing by the Stage 1 burn-in shift, the
production missing-tower modes, and labels at the deck's own hump time. Before any training I checked 2,000-shot smoke
shards against T1 with `diagnostics/m18_p0_geometry.py` and `m18_sharpness.py`, and both template sets failed. Fitted
to the current alone, the templates put card A's humps about 1 ms late (the deck builds the B1 hump with A1's charge),
although the training runs' own finder times sit at or before T1. Pinned to those times, the templates are on time,
but their A1, B1 and A2 humps are 39–85 % less sharp than real (A1 0.13–0.36 A against 0.57–0.84 A), and C1 and D1
are both visible on 1–3 % of shots against a two-hump share of 54–88 % on T1; a charge-pulse option of the deck did
not change that. So no shards were generated at scale and no model was trained; a Stage 1 study of the card-hump
shape comes first. On the way I found that win-rule part 2 rests on a v5 shift that the real D hump does not follow
at 9 V (gotchas): from the next training on, part 2 is reported against both v5 and the real T1 shifts.

Steps 151–161 (2026-12-08 to 2026-12-10) put a new finder for the early humps into the LVR tester next to Onur's
finder, which stays the default. I first wired v2.4-merged into a review after a live run (step 151), then replaced it
by the 15-network ensemble `R3` (step 152) and added a test that merges a second hump only when it is both flat and
low, after the size tests above the dip and curvature alone each lost real humps on the benchmark. `R3` was too slow
in the window (about 22 s for a 20-shot run), so the tester now runs a pair, `cr_median_s1` + `all_runs_s1`, about
1.4 s for the same run; three measured fixes followed (naming from 0.40, a lone hump still needs 0.5, the surer
network's times when the two spread), and on the T1 two-hump labels the pair finds P02 on 95.35 % of shots against
the finder's 82.97 % (step 153). The comparison went into galleries, a PDF of all 583 runs and a DAQ proposal deck
(step 154). From all result YAMLs on EOS I derived new burn-in timing windows for card A with Onur's stock rule and
p0.5 / p99.5 edges, judged within one tester version because the burn-in runs all use a version that is not on
GitLab (step 155). Two merge requests went from my fork through lxplus: !2, the `burnin_A` windows, open for review;
!1, the review switched off (steps 156–157). A study of the finder-to-pair gap on all 11,704 shots set the review
tolerance to 0.2 ms (step 158). I then redesigned !1's review so a flagged shot offers the two candidate peaks blind,
numbered, for the operator to pick and confirm (step 160), amended !1 with it, and closed !1 until the ML part is
final. The local deck of step 159 then got the blind-pick frames and four histogram frames of the 20 new
burn-in windows, each checked against !2's `burnin_A.yaml` (step 161); the Google Slides deck and the mail still
show the review before the redesign.
