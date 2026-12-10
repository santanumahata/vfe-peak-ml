# VFE-board QC peak finding (ML) — Runbook (detail), step 161: the two-MR deck after the blind pick

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog. Gotchas of this step:
`RUNBOOK_vfe_peak_ml-DETAIL-gotchas-tester.md`, "## Decks and PDFs".
**Card:** `RUNBOOK_vfe_peak_ml.md` — step 161 is on it (histograms and deck build).
**Before this step:** `RUNBOOK_vfe_peak_ml-DETAIL-steps-156-160.md` (step 159 made the deck, step 160 the blind pick).

Work of 2026-12-10. The deck `talk/src/two_merge_requests_lvr_tester.tex` (preamble `preamble_metropolis_daq.tex`;
untracked) is the local copy of the two merge requests !2 (burn-in limits, `f0ebb52`) and !1 (review of the early
humps, `0a9cfcc`). It is not the Google Slides deck, the mail or the !1 description (all three still show the
pre-blind-pick review).

---

### 161. Deck: !1 frames to the blind pick, histograms of the 20 new limits, new waveforms for "Problem 2"

**Known-good commands:** from the study repo:
```bash
micromamba run -n $ENV python scratch/2026-12-10_mr_deck/burnin_limit_histograms_for_deck.py \
    > scratch/2026-12-10_mr_deck/burnin_limit_histograms.log 2>&1
micromamba run -n $ENV python scratch/2026-12-10_mr_deck/peak0_example_shots_for_deck.py \
    > scratch/2026-12-10_mr_deck/peak0_candidates.log 2>&1
cd talk/src && for pass in 1 2; do pdflatex -interaction=nonstopmode -output-directory=../outputs \
    two_merge_requests_lvr_tester.tex > ../outputs/two_merge_requests_lvr_tester_pass$pass.log 2>&1; done
# written, not yet run: the four shots I pick from peak0_candidates.pdf (C01-C54), 2 x 2 -> talk/plots/mr_problem2_shots.png
# micromamba run -n $ENV python scratch/2026-12-10_mr_deck/peak0_example_shots_for_deck.py C03 C11 C20 C41
```

**What it does:**
- *!1 frames* (Solution 2, rule code, hook, overview row, title date, header comments) say what commit `0a9cfcc`
  does: both networks name humps, no vote; the ML finder is the prediction closest to the finder's peak 0; within
  0.2 ms the shot is auto, otherwise "asked" with two alike numbered grey triangles; click or key 1 / 2 then
  "Confirm choice (Enter)", or "None of these (N)". Counts from `scratch/2026-12-09_tolerance/new_rule_review.log`:
  auto 11,486 shots; asked 217 shots in 64 runs (finder far 172 in 54 runs, no prediction 44 in 25 runs, no finder
  peak 0 1 in 1 run). The picture is a crop of `mr_slide7_gui_review_blind.png` (run 00912 shot 6, 10 V).
- *Histograms* (`burnin_limit_histograms_for_deck.py`): imports `scratch/2026-12-09_burnin_limits/proposed_limits_all_data.py`
  unchanged, recomputes the 20 windows of !2 (five `burnin_A` rows × 9/10/11/12 V, stock `window()` on trimmed run
  means) and stops unless every window equals `limits.per_vin` of `burnin_A.yaml` on `mr3-burnin-limits` within 1e-3;
  then one PNG per voltage (2 × 3 panels, `incoming_A` grey and `burnin_A` orange run means, today's window dashed
  black, the new one solid blue, the title counts the current-era burn-in runs outside each). Deck pages 6–9, macro
  `\burninhistframe{<V>}`.
- *Waveforms* (`peak0_example_shots_for_deck.py`): without arguments, a gallery `peak0_candidates.pdf` of 54
  candidates, one per run with an "asked: finder far" shot (the largest gap), traces from
  `outputs/real/m8_v2_0/shots.npz` (row order asserted equal to the CSV's); with four numbers, the 2 × 2 picture
  for deck page 7 ("Problem 2", still the old four shots of runs 00670, 00775, 00647, 00681). Marks: default finder
  = grey diamond and dotted line, ML finder = large orange triangle, other humps small grey triangles.

**Expect (observed 2026-12-10):** histogram log first line `[hist] all 20 recomputed windows equal MR !2's burnin_A.yaml`,
four `wrote` lines. Burn-in runs of the current era (tester `8ce0f7e`) outside the window, today → new, at 9 / 10 /
11 / 12 V: `B1_onset` 16→0, 34→0, 36→0, 39→0; `A1_B1` 22→0, 11→1, 10→1, 20→4; `P0_onset` 3→2, 3→3, 4→1, 3→2;
`B1_A2` 2→1, 0→0, 0→0, 0→0; `A1_onset` 0→0 everywhere. Gallery log: `54 candidates (one per run with a 'finder far'
shot)`. Deck: 18 pages (was 14), both passes exit 0, one known overfull box on the title page, assistant-name
check 0 in text, metadata and source; three read-only checkers compared the !1 frames with `0a9cfcc`.

**Not done:** page 7 shows the old four shots until I pick four candidates; the three stale comments in !1 and its
commit message (`TODO.md`); Google Slides, mail and the !1 description.
