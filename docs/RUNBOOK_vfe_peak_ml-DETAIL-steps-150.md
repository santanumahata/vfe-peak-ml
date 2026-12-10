# VFE-board QC peak finding (ML) — Runbook (detail), step 150: the m17 P0 ensemble `R3` on a random 20 % of the T1 labelled shots

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog. The ensemble itself is step 124
(`RUNBOOK_vfe_peak_ml-DETAIL-steps-124.md`).
**Card:** `RUNBOOK_vfe_peak_ml.md` — unchanged (this step does not change the candidate).

Work of 2026-12-07. I wanted to see how the ensemble finds the peaks on a random part of the data. Nothing is trained
and no network is run: the script reads the 18 networks' cached answers from step 124 and combines the 15 networks of
rule `R3` again.

---

### 150. `R3` (15 networks, plurality vote on the hump state, median peak time) on a random 20 % of T1

**Known-good command:** from the repo root:
```bash
micromamba run -n $ENV python -I diagnostics/m17_ensemble_random20.py > scratch/m17_random20.log 2>&1
tail -n 8 scratch/m17_random20.log
```

**What it does:** (1) loads `outputs/real/m17_burnin_rc/phase1/ensemble_cache.npz` and `cache_shots.csv` (step 124's
cache, "blind" key mode, the mode step 124 scored); (2) combines the 15 networks of `R3` with
`m17_ensemble.combine_rule`; (3) draws 20 % of the 2,392 T1 shots with `numpy.random.default_rng(0)`, 478 shots;
(4) tabulates the label kind (none, one hump, two humps) against the ensemble state and the ensemble-minus-label peak
times (one-hump label: the ensemble's single hump; two-hump label: P01 and P02, only when the ensemble also calls
two); (5) plots 12 random shots of the sample with the trace (input current, from `outputs/real/m8_v2_0/shots.npz`,
indexed by `dataset_row`), the 15 network picks, the ensemble pick and the label. `data/real_shots.npz` is not the
file `dataset_row` indexes: it has 2,984 rows against 11,704 in `m8_v2_0/shots.npz`.

**Expect (observed 2026-12-07, from `summary.json`):**
- **Label kind against ensemble state:**

  | Label | Ensemble: none | merged | two |
  |---|---|---|---|
  | none (2) | 1 | 1 | 0 |
  | one hump (112) | 3 | 107 | 2 |
  | two humps (364) | 1 | 22 | 341 |

  Two-hump labels called two: 341 of 364 (93.7 %). One-hump labels called two: 2 of 112 (1.8 %). No shot has state
  `no_window`.
- **Peak time, ensemble minus label:**

  | Peak | Shots | Median (ms) | MAD (ms) |
  |---|---|---|---|
  | one-hump label | 109 | +0.0005 | 0.0020 |
  | two-hump label, P01 | 341 | +0.0004 | 0.0015 |
  | two-hump label, P02 | 341 | +0.00002 | 0.0014 |

- **Gallery:** in 10 of the 12 shots shown the ensemble line sits on the label. One shot (10 V, two-hump label) is
  called merged and carries the review flag. One shot (12 V, two-hump label) has P02 at about 15.47 ms against the
  label at about 15.25 ms, with no flag.

![label against ensemble state, and the time residuals](../outputs/real/m17_burnin_rc/phase1/random20/summary.png)

![12 random shots of the sample](../outputs/real/m17_burnin_rc/phase1/random20/gallery.png)

Outputs in `outputs/real/m17_burnin_rc/phase1/random20/`: `sample_table.csv` (one row per sampled shot: label,
ensemble state, ensemble times, flags), `summary.png`, `gallery.png`, `summary.json`. Log: `scratch/m17_random20.log`.

**Not checked:** how many of the 22 two-hump labels called merged carry a review flag, and why the 12 V shot above is
unflagged. The sample is one draw (seed 0); the full-benchmark numbers of step 124 (`R3`: A 90.62 %, B 93.04 %,
C 3.41 %) are the reference, and this step does not repeat them.
