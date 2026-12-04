# VFE-board QC peak finding (ML) — Runbook (detail), steps 143–145: the m18 spice8 8-peak finder (Stage 2), trained on SPICE shots

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only (unchanged: m18 is not the candidate unless it passes its win rule).

Work of 2026-12-04, Stage 2 of my SPICE → 8-peak finder → burn-in plan. One U-Net (the production `PeakUNetN`,
copied) gives, for each of C1, D1, A1, B1, C2, D2, A2 and B2:
- the visible peak (the convention the existing benchmarks score);
- the SPICE branch-current apex;
- the unmixed branch currents plus the rest.

It trains on shots from my Stage 1 circuit (spice/reverse) and is scored on the existing real benchmarks against R3
(step 124), with a win rule fixed before training. Code in `src/spice8_*.py` and `diagnostics/m18_*.py`; pseudocode
`workflow/pseudocode/2026-12-04_m18_spice8.md`. Data and outputs (`data/m18_spice8/`, `outputs/real/m18_spice8/`) stay
local and git-ignored. Nothing in the tester is edited.

---

### 143. Benchmark run list: no benchmark run's supply enters training

**Known-good command:** in vfe-peak-ml:
```bash
python3 diagnostics/m18_benchmark_runs.py
```

**What it does:** collects the tester run numbers of every real benchmark set:
- T1, the validation rows of `outputs/real/m8_v2_0/shots.npz`;
- the P0-study eye picks, all runs of `data/real_shots.npz`;
- the T4 eye shots and their trace folders;
- the T2/T3 gate runs of steps 80–85.

The Stage 2 builder trains only on supplies of replay runs outside this union; the other replay runs feed the
synthetic validation set.

**Expect (observed 2026-12-04):** T1 117, eye-pick shots 147, T4 eye shots 50, T4 trace folders 81, gates 12 runs;
union 329 runs, written to `outputs/real/m18_spice8/benchmark_run_numbers.json`. Of the 128 replay runs, 85 are in
the union (validation supplies) and 43 are not (training supplies).

### 144. Stage 2 synthetic shards (built in spice/reverse)

**Known-good command:** in `~/Documents/spice/reverse` (the C/D fit once, then both splits, detached so that the
generation survives the session):
```bash
python3 diagnostics/2026-12-04_cd_geometry_fit.py > diagnostics/2026-12-04_cd_geometry_fit.log 2>&1
OUT=/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/data/m18_spice8
RUNS=/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/outputs/real/m18_spice8/benchmark_run_numbers.json
setsid nohup bash -c "python3 src/stage2_dataset.py --benchmark-runs $RUNS --out $OUT --split validation \
  --count 10000 --seed 2 > diagnostics/2026-12-04_stage2_dataset_validation.log 2>&1; \
  python3 src/stage2_dataset.py --benchmark-runs $RUNS --out $OUT --split train --count 100000 --seed 1 \
  > diagnostics/2026-12-04_stage2_dataset_train.log 2>&1" > /dev/null 2>&1 < /dev/null &
python3 /home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/diagnostics/m18_p0_geometry.py $OUT/validation
```

**What it does:** domain-randomized shots of the v6 deck (`fits/stage1_params_pooled_v6.json` = the Stage 1 v5 base
plus an early trigger for C1, see Gotchas).
- **Training priors:** card B's delay log-σ 0.05 (card B drawn as a population, not as LVR5B-0001); card A's C1/D1
  delay log-σ 0.4 and early-trigger σ 0.12 V (two separate humps through merged ones). Also 15 % card-A-absent and
  4 % all-absent shots, as the production augmentation.
- **Labels per converter:**
  - fire time and branch apex;
  - the visible peak: the most prominent maximum of at least 10 mA in [apex − 0.15, apex + 0.5] ms of the clean
    current, the taller hump on a shared maximum, else a shoulder at the flattest point;
  - a state: absent / visible / merged / shoulder.
- **Shards:** 5,000 shots, resumable. The inputs `current` and `vin` are float32; the targets `current_clean` and
  `branch` (8 × 5000) are float16; plus `labels.npz`.

**Expect (observed 2026-12-04):**
- **Run split:** `runs: 43 train, 85 validation`; the supply fit takes 84 s.
- **Throughput:** about 9.6 shots/s on 30 workers; about 125 kB per shot.
- **Geometry check (800-shot smoke):** C1 − A1 and D1 − A1 (p5/p50/p95) contain the real T1 P01 − A1 and
  P02 − A1 at every setting except D at 9 V, which reaches −2.05 ms against the real −2.22 ms. C and D are both
  visible in 31–46 % of shots (real T1 two-hump share 0.54–0.88).

### 145. Copied U-Net check and the win-rule baseline (before any training)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python diagnostics/m18_unet_copy_check.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 micromamba run -n $ENV python -u diagnostics/m18_score.py --baseline-only
```

**What it does:**
- The first command loads the production `PeakUNetN` weights into the copy in `src/spice8_model.py` and compares the
  outputs.
- The second rebuilds the step-102 benchmark shots exactly as `diagnostics/m17_phase1_cache.py` does (checked row by
  row against `cache_shots.csv`). It then scores the production card net's A1–B2 on the 2,392 T1 shots, within
  0.02 ms of `card_ms`, taking the answers from the m17 ensemble cache.

**The win rule (fixed before training):**
- **No regression against R3:** each of A, B, C, T4 within one binomial standard error of R3 (blind key).
- **Card peaks:** A1–B2 no worse than the production card net minus one standard error, floored at one shot,
  because the standard error is 0 at 100 %.
- **C2/D2 audit** (`diagnostics/m18_c2d2_audit.py`):
  - 5-shot spread no larger than A2's and B2's;
  - shifts between settings within 0.05 ms of the v5 SPICE prediction;
  - closure within 2× the synthetic closure error.

**Expect (observed 2026-12-04):**
- **Copy check:** `max |production - copied| = 0.000e+00` for both shapes (base 8 / levels 3 / 4 outputs and
  base 32 / levels 5 / 25 outputs).
- **Production card-net baseline (`outputs/real/m18_spice8/baseline_card_net.json`):** A1 0.92893, B1 1.0,
  A2 0.99958, B2 1.0 (n 2,392).
- **Limits:**

  | Row | Limit |
  |---|---|
  | A | ≥ 0.88049 |
  | B | ≥ 0.9245 |
  | C | ≤ 0.04173 |
  | T4 | ≥ 0.64458 |
  | A1 | ≥ 0.92368 |
  | B1 | ≥ 0.99958 |
  | A2 | ≥ 0.99916 |
  | B2 | ≥ 0.99958 |
