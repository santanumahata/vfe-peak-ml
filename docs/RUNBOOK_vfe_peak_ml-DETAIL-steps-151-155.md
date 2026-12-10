# VFE-board QC peak finding (ML) — Runbook (detail), steps 151–155: the new finder inside the tester

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog. Gotchas of these steps:
`RUNBOOK_vfe_peak_ml-DETAIL-gotchas-tester.md`.
**Card:** `RUNBOOK_vfe_peak_ml.md` — step 153 is on it (the check of today's tester candidate).

Work of 2026-12-08 and 2026-12-09. I wanted the tester to keep its finder as default and to show the operator the
shots where a model and the finder disagree on peak 0. The model went from v2.4-merged (step 151) to the 15-network
ensemble `R3` (step 152) to a pair of two networks, `cr_median_s1` + `all_runs_s1` (step 153). Every tester change
here lives in the worktree `../lvr-tester-mlpm` on branch `ml-peak-ensemble`, pushed only to my private GitHub
repository `santanumahata/lvr-tester` (remote `github`). The merge requests built from it are steps 156–160.

Shared conventions of these steps:
- Benchmark sets: T1 labels (558 one-hump, 1,826 two-hump, of 2,392 validation shots), my 128 eye picks, 42 sure T4
  shots; 2,562 shots in all. Count rows read "one-hump called two / two-hump called two / eye as picked / T4 as
  picked".
- The tester's ML test set (six files): `tests/test_ensemble.py tests/test_plot_panel.py tests/test_gui_ml_views.py
  tests/test_live.py tests/test_point_ml.py tests/test_peak_model.py`.
- Throwaway scripts sit in `scratch/2026-12-08_live_p02_review/`, `scratch/2026-12-08_tester_ensemble_r3/` and
  `scratch/2026-12-09_burnin_limits/`; they are run from the study repo root unless the block says `cd`.

---

### 151. Live P02 review in the tester with v2.4-merged (superseded by steps 152–153 and 160)

**Known-good command:** in `../lvr-tester-mlpm`:
```bash
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_plot_panel.py tests/test_gui_ml_views.py \
    tests/test_live.py tests/test_point_ml.py tests/test_peak_model.py > ../vfe-peak-ml/scratch/2026-12-08_live_p02_review/pytest.log 2>&1
```

**What it does:** after a live run reaches FINISHED, `plot_panel.begin_live_review()` lists the shots where the
finder's peak 0 and the model's P02 (else its merged hump) disagree; the operator answers per shot; unanswered rows
are written to `review.csv` as `not_reviewed`; CONFIRM is never locked. The live review is one plot with the model's
triangles on the trace and no candidate circles. The tester's `lvr_tester/ml/peak_model.json` was swapped from v2.2
to the v2.4-merged export (md5 `cf38587a…`); the v2.2 file stays in `outputs/real/m9_v2_2/peak_model_v2_2.json`
(md5 `7582d5e2…`). The step-95 export was rerun with `--fixture` to get v2.4 reference shots for the model-pin tests
(closure 0 of 2,392 shots differ; weights sha256 `f46d6cd1…` equal; the JSON md5 differs only in metadata).

**Expect (observed 2026-12-08):** 122 passed before the swap; after the swap 2 model-pin tests failed until the new
`tests/fixtures/peak_model/reference_shots.npz` (md5 `3e7c4e37…`) and the four hump-state keys were in; whole tests
folder then 14 failed, 933 passed (the 14 are environment failures, step 156). Offscreen check on a copy of replay
run 00729 (LVR5A-01051, 20 shots): 9 and 10 V agree 5 each, 11 and 12 V flagged 5 each.

Branches: `ml-peak-shadow` (`eedd6a5` v2.4 model, `4ba4f41` the review) and `ml-peak-shadow-on` (`753eeba`,
`bench.yaml` mode `"shadow"`), pushed to the private GitHub repository on 2026-12-08.

---

### 152. The 15-network ensemble `R3` in the tester, and the flat-and-low test

**Known-good command:** in `../lvr-tester-mlpm`, then from the study repo:
```bash
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ensemble.py tests/test_plot_panel.py \
    tests/test_gui_ml_views.py tests/test_live.py tests/test_point_ml.py tests/test_peak_model.py
cd ../vfe-peak-ml && micromamba run -n $ENV python diagnostics/check_tester_ensemble_against_cache.py \
    ../lvr-tester-mlpm ../lvr-tester-mlpm/internal/peak_ensemble_r3 > scratch/2026-12-08_tester_ensemble_r3/cache_check_flat_and_low.log 2>&1
```

**What it does:** new `lvr_tester/ml/ensemble.py` loads the networks named in a specification
(`lvr_tester/ml/peak_ensemble_r3.json`, per-network sha256, written from
`outputs/real/m17_burnin_rc/phase1/ensemble_spec.json`) from a git-ignored folder (`internal/peak_ensemble_r3/`, 15
symlinks to the study's files, 152 MB), runs the shared card network once per shot, then each hump network, then the
step-124 plurality vote, median time and review flags; same answer keys as v2.4. A missing or altered network file
gives "Finder only". The panel reads the input voltage from `_V<n>V` in the shot file name. The check script
compares the tester's ensemble with the study's cached vote on 295 shots (T1 240, eye 13, T4 42).

Too-small hump: on run 01205, 9 V I judged the second hump a shoulder. Measured on the benchmark before choosing:
| Rule | Counts |
|---|---|
| no test | 19 / 1735 / 118 / 31 |
| rise above the dip ≥ 0.06 A | 9 / 1169 / 89 / 26 (566 two-hump labels lost: dropped) |
| ratio 0.15 | 13 / 1517 / 115 / 30 (merges 5 of my two-hump picks: dropped) |
| curvature only, −2 A/ms² | drops broad 9 V humps and P02 at the A1 foot (dropped) |
| flat **and** low: curvature > −2 A/ms² (or no top within ±0.10 ms) and rise < 0.05 A | 18 / 1719 / 117 / 31 (kept) |

Curvature is 2·c2 of a least-squares parabola over ±0.10 ms around each voted hump on the 5-bin smoothed trace; only
`two` votes are tested; a failed hump is dropped and the vote becomes `merged` at the other hump; the review flag
stays as voted. Spec block `flat_and_low` (`max_curvature_a_per_ms2 −2.0`, `min_rise_a 0.05`, `fit_half_width_ms
0.10`, `smooth_bins 5`), model version `ensemble-R3-15-flat-low`.

**Expect (observed 2026-12-08):** 110 passed (three files) / 141 passed (six files); cache check `shots with any
difference: 0 of 295`, states merged 68, two 226, none 1, 0.419 s per shot; run 01205 9 V as shipped: merged at
15.377 ms (P02 curvature −1.10 A/ms², rise 0.034 A). Hump triangles are drawn 3 points above their humps
(`HUMP_MARK_GAP_POINTS`), so the peak stays visible. Commits on `ml-peak-ensemble`: `de83600` (ensemble), `ad4b597`
(triangles), `6ea05d2` (flat-and-low).

---

### 153. The tester pair `cr_median_s1` + `all_runs_s1`, naming 0.40, lone hump 0.5, surer-network time

**Known-good command:** in `../lvr-tester-mlpm`, then from the study repo:
```bash
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ensemble.py tests/test_plot_panel.py \
    tests/test_gui_ml_views.py tests/test_live.py tests/test_point_ml.py tests/test_peak_model.py \
    > ../vfe-peak-ml/scratch/2026-12-08_tester_ensemble_r3/pytest_surer.log 2>&1
cd ../vfe-peak-ml && micromamba run -n $ENV python scratch/2026-12-08_tester_ensemble_r3/score_tester_pair_on_benchmark.py \
    ../lvr-tester-mlpm > scratch/2026-12-08_tester_ensemble_r3/score_tester_pair_surer.log 2>&1
```

**What it does:** the scorer runs the tester's own `PeakEnsemble.find_peaks_binned` on all 2,562 benchmark shots and
scores it and the finder against the labels and picks. The pair lives in `lvr_tester/ml/peak_ensemble_pair.json` with
its networks in `internal/peak_ensemble_pair/` (`cr_median_s1.json` →
`outputs/real/m12_background_input/cr_median_s1/peak_model.json`, and `all_runs_s1.json`); `peak_ensemble_r3.json`
is untouched. Why this pair: R3's FINISHED review took 21–23 s for 20 shots in the window (load 1.0 s; about 1.1 s per
shot), the pair 1.35–1.47 s (load 0.09 s). The ripple network was dropped at my request; of 7 measured partners for
`all_runs_s1`, `cr_median_s1` (no ripple input) gave 8 / 1692 / 118 / 29. Then three fixes, each measured first:
1. **Naming from 0.40** (spec `hump_conf_min 0.40`; `peak_model.py` names humps with `humps.conf_min` when set; the
   model's own P0 keeps 0.5): run 01179, 12 V, where `all_runs_s1` saw P02 at 0.43 and the 1–1 tie went to merged.
2. **A lone (merged) hump still needs 0.5** (`peak_model.py named_humps`): run 01222, 10 V had a false merged hump on
   the foot of A1's rise; local height floors 0.03–0.08 A only lost P02 hits and were dropped.
3. **Surer-network time** (rule `time_when_spread: surer_network`, pair spec only; R3 keeps the median): when the
   agreeing networks' times spread over 0.02 ms, the agreeing network with the larger vote weight gives the times.
   Run 00621, 9 V had two merged answers on different humps whose median sat in the dip.

**Expect (observed 2026-12-09, model `ensemble-pair-cr-median-flat-low-c040-lone050-surer`):** 146 passed, 8
subtests; counts 11 / 1716 / 118 / 30, T1 flagged 113; T1 two-hump P02 right: pair 1741 (95.35 %), finder 1515
(82.97 %); T1 one-hump right: pair 539 (96.59 %); eye two-hump 95.05 %, eye one-hump 96.30 %; run 00621 9 V merged at
16.446 ms. Commits on `ml-peak-ensemble`: `54241da` (pair), `2675f07` (0.40 + lone 0.5), `bd06679` (surer).

---

### 154. Finder against the pair: galleries, all-runs PDF, DAQ proposal deck

**Known-good commands:** from the study repo (the first in `../lvr-tester-mlpm`):
```bash
cd ../lvr-tester-mlpm && micromamba run -n $ENV python ../vfe-peak-ml/scratch/2026-12-08_live_p02_review/make_p02_gallery.py pair
micromamba run -n $ENV python scratch/2026-12-08_tester_ensemble_r3/all_runs_finder_vs_pair_pdf.py ../lvr-tester-mlpm \
    > scratch/2026-12-08_tester_ensemble_r3/all_runs_finder_vs_pair.log 2>&1
cd talk/src && for pass in 1 2; do pdflatex -interaction=nonstopmode -output-directory=../outputs daq_proposal_pair.tex > /dev/null; done
```

**What it does:** the gallery sorts the 60 T4 eye-check shots of 25–27 November by the review rule into "agree",
"flagged" and "merged" sheets (shots in file order; counts are not rates, the 60 were chosen by category). The
all-runs PDF shows every one of the 583 runs once, the shot where finder and pair differ most, with the pair's
humps as hollow downward markers above the trace. The deck `talk/src/daq_proposal_pair.tex` (preamble
`preamble_metropolis_daq.tex`) compares the default finder with the pair.

**Expect (observed 2026-12-09):** gallery groups agree 25, flagged 3, merged 26, merged with review flag 5, none 1;
all-runs PDF 98 pages (shown shot per run: differ 204, no new peak 33, agree 346); deck 28 pages, one known overfull
box on the title page. Deck commits in this repo: `0513709`, `4470045` (not pushed then).

---

### 155. Burn-in timing limits for card A from all EOS records

**Known-good commands:** from the study repo (lxplus needs my Kerberos ticket):
```bash
rsync -a --prune-empty-dirs --include='*/' --include='*.yaml' --exclude='*' \
    lxplus.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-09/results/
S=scratch/2026-12-09_burnin_limits && mkdir -p $S/lvr-tester_stock/internal
git -C ../lvr-tester-mlpm archive origin/main | tar -x -C $S/lvr-tester_stock
ln -s "$PWD/data/eos_2026-12-09/results" $S/lvr-tester_stock/results
cd $S/lvr-tester_stock && micromamba run -n $ENV python scripts/build_results_db.py --rebuild > ../build_results_db.log 2>&1 && cd -
D=scratch/2026-12-09_burnin_limits
micromamba run -n $ENV python $D/proposed_limits_all_data.py $D/lvr-tester_stock > $D/proposed_limits_all_data_p0p5.log 2>&1
micromamba run -n $ENV python $D/burnin_limits_era_pdf.py $D/lvr-tester_stock > $D/burnin_limits_era_pdf.log 2>&1
```

**What it does:** copies every result YAML (no traces) from the tester's EOS results folder, builds the stock results
database from an unpatched export of GitLab main (`3bbad75`), and applies the stock limit rule (lo/hi = min/max ∓ 0.25
× spread) to all incoming and burn-in runs, with p0.5 / p99.5 edges in place of min/max (`TRIM_PERCENT = 0.5`). The
era PDF compares burn-in with incoming runs within one tester version: every `burnin_A` run is on tester commit
`8ce0f7e` (recorded in the run YAMLs, not on GitLab), so incoming runs of older versions are left out of the shifts.
Plots use a linear y axis; `incoming_B` is in the rule but not drawn.

**Expect (observed 2026-12-09):** EOS 1,285 run folders, last run 01765 (4 December); local copy 1,303 YAMLs (1,034
`incoming_A`, 163 `burnin_A`, 18 `incoming_B`); database 1,241 records; within the `8ce0f7e` era 817 `incoming_A` and
163 `burnin_A` runs, reference rows move +0.002 / +0.003 ms at 10 V, no recorded window changed; bench windows on
`8ce0f7e` equal GitLab main's test types (56 of 56). Median per-card shift at 10 V, burn-in minus incoming within the
era (27–28 cards; `burnin_limits_era_pdf.log` lines 20–33): B1_onset −0.629, P0_onset −0.444, A1_onset −0.330, A1_B1
−0.228, B1_A2 +0.498 ms; burn-in runs outside today's 10 V B1_onset window 34 of 157. Proposal at 10 V: B1_onset [12.342,
13.764] → [11.843, 13.890] ms (burn-in runs outside 34 → 0); A1_B1 [0.184, 1.001] → [0.114, 0.958] ms. The combined
PDF `scratch/2026-12-09_burnin_limits/burnin_limits_proposal_and_all_runs_finder_vs_ml.pdf` has 113 pages.

**Not checked:** why the tester version `8ce0f7e` that the bench runs is missing from GitLab (flagged for Onur).
