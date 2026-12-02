# VFE-board QC peak finding (ML) — Runbook (detail), step 124: m17 Phase 1, the 18-network P0 ensemble

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02, Phase 1 of my burn-in RC study (m17): before any burn-in number is looked at, the 18 exported
P0 networks (six P0 inputs × seeds 1–3; they share one card network) are combined into one ensemble read-out, five
combination rules are scored with step 102's measures, and one rule is picked by a criterion fixed in the grill of
2026-12-02 (design: `workflow/pseudocode/2026-12-02_m17_phase1_ensemble.md`). Nothing in the tester is edited,
shipped or committed.

### 124. 18-network P0 ensemble: one card-net call per shot, five rules, pick fixed before any burn-in number

**Known-good command:** in vfe-peak-ml:
```bash
mkdir -p outputs/real/m17_burnin_rc/logs
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 micromamba run -n $ENV python -u \
  diagnostics/m17_phase1_cache.py > outputs/real/m17_burnin_rc/logs/a1_phase1_cache.log 2>&1
micromamba run -n $ENV python -u diagnostics/m17_phase1_benchmark.py \
  > outputs/real/m17_burnin_rc/logs/a2_phase1_benchmark.log 2>&1
```

**What it does:**
- `diagnostics/m17_ensemble.py` (new, shared with Phase 2) loads the 18 networks (`m12_background_input/{cr_median,
  fitted_subtracted,fitted_extra_channel}_s{1,2,3}`, `m13_ripple_shape/ripple_shape_score_s*`, `m14_all_runs/
  all_runs_s*`, `m15_six_channel/all_inputs_s*`), checks each against v2.4 with step 102's `check_models_agree` plus
  the binning, runs the card network once per shot and hands its logits to every network's stock
  `find_peaks_binned` (an instance attribute shadows `card_logits` for that one call), packs each answer into one
  row, and combines the rows with the rules R1–R5: R1 all 18, plurality, median; R2 the six seed-1 networks; R3 the
  15 without fitted_subtracted; R4 all 18, confidence-weighted vote; R5 all 18, trimmed mean dropping ⌊n/6⌋ at each
  end. Disagreement flag: winning hump state under 2/3 of the votes, or the agreeing networks' MAD on P01, P02 or
  the merged hump above 0.02 ms; review flag: at least half of the agreeing networks raise `hump_review`.
- `diagnostics/m17_phase1_cache.py` (new) runs every network on the 2,392 T1 validation shots, my 128 clear eye
  picks and the 42 sure T4 eye shots, in two ripple-key modes for the six networks that take a key: `map` (the run
  map stored in each network, as steps 117/119) and `blind` (`<vin>|before` for every shot, the Phase-2 setting).
  The card network is checked first: card-weight fingerprints of the 18 files, then full stock calls against the
  shared-card calls on every 20th T1 shot and all T4 shots (every answer field equal, times within 1e-9 s).
- `diagnostics/m17_phase1_benchmark.py` (new) scores each network from the cache with step 102's formulas, which
  must give back each network's published per-model numbers (steps 102, 113, 117, 119) exactly; then the five
  rules. Pick rule (fixed before any burn-in number): on all items, A ≥ mean − spread, B ≥ mean − spread,
  C ≤ mean + spread of the cr_median seeds; the two flags together catch a larger share of the rule's own A/B/C
  errors than cr_median's `hump_review` catches of its own (seed mean) and flag at most twice its share of T1 shots;
  among the rules that pass, highest B, then A, then fewer networks; none → v2.4 as one network. Decided with the
  `blind` key; `map` reported.

**Expect (observed 2026-12-02):**
- Cache (`a1_phase1_cache.log`): `card weights: 1 distinct fingerprint(s) over 18 networks (583c40373de9)`;
  `benchmark shots: {'t1': 2392, 'eye': 128, 't4': 42}`; T1 label kinds one 558, two 1826; card logits
  `(2562, 4, 1280) float32` in 6 s; `card identity: 18 networks x 162 shots, every answer field equal; largest
  difference 0.0e+00`; packed answers `(2, 18, 2562, 24)` in 145 s (24 processes); networks that differ between
  `map` and `blind`: the six ripple-shape and six-channel networks only; 227 s in all.
- Benchmark (`a2_phase1_benchmark.log`): `closure: 18 networks give back their published numbers, largest
  difference 0.0e+00`; limits A ≥ 89.58 %, B ≥ 90.73 %, C ≤ 4.84 %; cr_median's `hump_review` catches 36.6 % of
  its errors and flags 5.49 % of T1 shots (seed means). With the `blind` key, %:

| rule | networks | vote, time | A | B | C | T4 sure | flags catch | flagged T1 |
|---|---|---|---|---|---|---|---|---|
| R1 | 18 | plurality, median | 89.84 | 92.66 | 3.94 | 73.81 | 49.7 of 169 errors | 6.86 |
| R2 | 6 (seed 1) | plurality, median | 89.84 | 91.95 | 3.41 | 71.43 | 53.6 of 179 | 7.40 |
| R3 | 15 (no fitted_subtracted) | plurality, median | 90.62 | 93.04 | 3.41 | 71.43 | 52.5 of 158 | 7.11 |
| R4 | 18 | weighted, median | 89.84 | 92.39 | 3.41 | 73.81 | 50.3 of 171 | 6.86 |
| R5 | 18 | plurality, trimmed mean | 89.84 | 92.44 | 3.94 | 73.81 | 48.6 of 173 | 6.86 |
| cr_median seeds | 1 | mean (spread) | 91.15 (1.56) | 91.71 (0.99) | 4.30 (0.54) | 68.25 (7.14) | 36.6 | 5.49 |

  All five pass every part of the rule. Winner `R3`, ahead of R1 by B +0.38 points (7 of 1,826 labels) and A +0.78
  (1 pick): the five rules are within cr_median's seed spread of each other, and the fixed order decides. With the
  `map` key the numbers are the same except the flagged T1 share (6.81 % for R1, R4, R5) and R3's C (3.58 %, flags
  catch 52.8 % of 159).
- Outputs in `outputs/real/m17_burnin_rc/phase1/`: `ensemble_cache.npz`, `cache_shots.csv`, `cache_meta.json`,
  `benchmark_table.csv`, `benchmark_summary.json`, `ensemble_spec.json` (R3: networks with file and tensor sha256,
  card fingerprint, vote, time, flags, `ripple_key_mode` blind).
