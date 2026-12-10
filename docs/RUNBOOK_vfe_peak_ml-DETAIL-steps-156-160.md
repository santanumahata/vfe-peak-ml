# VFE-board QC peak finding (ML) — Runbook (detail), steps 156–160: merge requests to the LVR tester

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog. Gotchas of these steps:
`RUNBOOK_vfe_peak_ml-DETAIL-gotchas-tester.md`.
**Card:** `RUNBOOK_vfe_peak_ml.md` — step 160 is on it (full suite and the push route).
**After this:** `RUNBOOK_vfe_peak_ml-DETAIL-steps-161.md` — the local deck brought to the blind pick (2026-12-10).

Work of 2026-12-09 and 2026-12-10. Two merge requests on GitLab `opotok/lvr-tester`, both from my fork
`smahata/lvr-tester`:
- **!2** "Post burn-in parameter limit update for card A", branch `mr3-burnin-limits`, `f0ebb52`: open, not Draft.
- **!1** "Draft: ML model integration for the first peak", branch `mr1-ml-review-off`, `0a9cfcc`: closed by me on
  2026-12-10 until the ML part is final; reopening keeps branch, commit and discussion.

Worktrees of `/home/santanu/Documents/vfe_peak_ml/lvr-tester` (all cut from GitLab main `3bbad75`):
`../lvr-tester-mr` (branch `mr3-burnin-limits`; also holds `mr1-ml-review-off` and `mr2-ml-review-on`) and
`../lvr-tester-mr1-dev` (`mr1-ml-review-off`, the redesign). Pushes never go to `origin` (Onur's GitLab): branches
travel as a git bundle to lxplus and are pushed from the lxplus clone `~/Documents/vfe_peak_ml/lvr-tester` to its
remote `fork` (`https://:@gitlab.cern.ch:8443/smahata/lvr-tester.git`), each push after my go.

---

### 156. Build the MR branches from GitLab main, and the baseline test failures

**Known-good commands:**
```bash
cd ../lvr-tester-mlpm && git worktree add ../lvr-tester-mr -b mr1-ml-review-off origin/main
cd ../lvr-tester-mr && QT_QPA_PLATFORM=offscreen micromamba run -n $ENV python -m pytest -q -p no:cacheprovider \
    > ../vfe-peak-ml/scratch/2026-12-09_burnin_limits/mr_baseline_main.log 2>&1
grep -E "^(SUB)?FAILED" ../vfe-peak-ml/scratch/2026-12-09_burnin_limits/mr_baseline_main.log | sed 's/ - .*//' | sort \
    > ../vfe-peak-ml/scratch/2026-12-09_burnin_limits/mr_baseline_all_failed.txt
```

**What it does:** MR 1 is a lean slice of `ml-peak-ensemble` (step 153) on GitLab main: only what the review imports
(`lvr_tester/ml/` with the pair specification and `peak_model.json`, `review_strip.py`, `plot_panel.py`, tests and
the reference shots), plus a `peak_model` block in `configuration/bench.yaml` with `mode: "off"`, `path:
lvr_tester/ml/peak_ensemble_pair.json`, `weights_dir: internal/peak_ensemble_pair`. `main_window.py` gets
`_init_live_review()` (reads that block once; it logs why the review is off only when the mode is "shadow" and a
file is missing, mode "off" is silent); FINISHED opens the review;
`_finish_record` closes it. Left out: the runner flag, point ML, retraining and validation scripts, replay, R3. In
mode `"off"` no model is loaded (gate in `live.load`); in `"shadow"` the model is asked only once the review opens.
Provenance home paths in `peak_model.json` became repository-relative. The network files (10.5 MB each) are not in
the repository; they go once into `internal/peak_ensemble_pair/`. MR 2 (`mr2-ml-review-on`) is the one-line switch
to `"shadow"` and stays on the fork. MR 3 (`mr3-burnin-limits`, became !2): `burnin_A.yaml` gets the step-155
proposal for five timing rows (A1_onset, B1_onset, P0_onset, A1_B1, B1_A2 at 9–12 V, 20 rows marked `# burn-in`);
`tests/test_pair_test_types.py` exempts those rows (card A only) and checks they stay; `tests/test_peak0_limits.py`
exempts `burnin_A` P0_onset; `scripts/propose_limits.py` no longer writes `burnin_A`.

**Expect (observed 2026-12-09):** baseline on unmodified main: 14 failed, 809 passed, 19 skipped (environment
failures: central upload, preflight, process model, disposition, results database). Every MR branch is judged by
"no new failure against this list". MR 3: 20 rows differ from main, all equal to the proposal; limits tests 77 passed;
full suite no new failures; 4 files, +88 / −36. Containment: !1 adds 16 files and modifies 4 (`bench.yaml`,
`main_window.py`, `plot_panel.py`, `tests/test_plot_panel.py`); `burnin_B.yaml` and `app.yaml` unchanged.

---

### 157. Push through lxplus to the fork, and open the merge requests

**Known-good commands:** (lxplus needs my Kerberos ticket; probe first)
```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 lxplus.cern.ch hostname
B=/home/santanu/Documents/vfe_peak_ml/vfe-peak-ml/scratch/2026-12-09_tolerance/mr1_redesign_0a9cfcc.bundle
git -C ../lvr-tester-mr1-dev bundle create $B origin/main..mr1-ml-review-off
git bundle verify $B && git bundle list-heads $B && md5sum $B
scp -o BatchMode=yes -q $B lxplus.cern.ch:~/
ssh -o BatchMode=yes lxplus.cern.ch 'md5sum ~/mr1_redesign_0a9cfcc.bundle'
ssh -o BatchMode=yes -o ConnectTimeout=15 lxplus.cern.ch 'cd ~/Documents/vfe_peak_ml/lvr-tester \
  && git ls-remote fork refs/heads/mr1-ml-review-off \
  && git fetch -f ~/mr1_redesign_0a9cfcc.bundle mr1-ml-review-off:mr1-ml-review-off \
  && git push --force-with-lease=mr1-ml-review-off:<sha the fork had> fork mr1-ml-review-off'
```

**What it does:** the bundle carries only the commits on top of GitLab main; the md5 is compared on both sides before
anything is pushed; the lease makes the push fail if the fork moved meanwhile. The fork was made on the GitLab web
page (Fork, namespace `smahata`, main branch only); a first push to a missing fork path had auto-created a stray
private project, which I deleted (removed for good on 2026-12-16). !1 and !2 were opened in the browser from the fork
branches into `opotok/lvr-tester` main and later retitled; the MR state is read back through the GitLab API in the
signed-in browser tab (`/api/v4/projects/opotok%2Flvr-tester/merge_requests?state=opened`), since the project is
private.

**Expect (observed 2026-12-10):** bundle one head `mr1-ml-review-off` `0a9cfcc`; md5 equal on both sides;
`+ ee068cb...0a9cfcc mr1-ml-review-off -> mr1-ml-review-off (forced update)`; API: !2 `draft false`, `mergeable`,
`f0ebb52`; !1 `draft true`, `0a9cfcc`, then `state closed`.

---

### 158. Review tolerance 0.2 ms: finder peak 0 against the nearest pair hump on every shot

**Known-good commands:** from the study repo:
```bash
micromamba run -n $ENV python scratch/2026-12-09_tolerance/finder_vs_pair_gap_pdf.py ../lvr-tester-mlpm \
    > scratch/2026-12-09_tolerance/finder_vs_pair_gap.log 2>&1
micromamba run -n $ENV python scratch/2026-12-09_tolerance/gap_band_gallery_pdf.py ../lvr-tester-mlpm 0.1:0.2 0.2:0.3 \
    > scratch/2026-12-09_tolerance/gap_band_gallery_0p1_0p3.log 2>&1
```

**What it does:** runs all 11,704 shots of `outputs/real/m8_v2_0/shots.npz` through the tester pair and computes the
signed gap = finder P0 − nearest named hump (P01, P02 or merged); counts flagged shots per tolerance; the gallery
draws at most one shot per run per gap band with a ±0.3 ms zoom. Reading of the galleries: gaps of 0.02–0.1 ms are
the same hump (finder on its flank, pair on its top); 0.1–0.3 ms mostly the same broad hump, with real disagreements
from about +0.14 ms; 0.2–1.0 ms different features. I set `ML_TOL_MS = 0.2` in !1 (same MR, amended).

**Expect (observed 2026-12-09):** |gap| p50 0.0026, p90 0.0078, p95 0.0155, p99 0.6731 ms; one side empty on 59
shots; flagged shots (runs): 0.02 ms 597 (136), 0.05 ms 382 (103), 0.10 ms 301 (86), 0.20 ms 270 (82), 0.50 ms 189
(70), 1.00 ms 87 (46). Network `cr_median_s1` alone at 0.2 ms: 272 shots in 88 runs
(`single_network_gap_gallery_pdf.py`).

---

### 159. Slides and mail for the two merge requests

**Known-good command:** from the study repo:
```bash
cd talk/src && for pass in 1 2; do pdflatex -interaction=nonstopmode -output-directory=../outputs \
    two_merge_requests_lvr_tester.tex > ../outputs/two_merge_requests_lvr_tester_pass$pass.log 2>&1; done
```

**What it does:** `talk/src/two_merge_requests_lvr_tester.tex` (preamble `preamble_metropolis_daq.tex`; !2 first;
pictures `talk/plots/mr_*.png` cropped from the limits PDF, the gap galleries and an offscreen window grab) is the
local deck; my Google Slides deck carries the same text, edited with Find and replace in the browser pane. The mail
text (limits MR first, slide link) was written in chat; nothing was sent from here. Both describe the review as it
was before the blind pick of step 160: the Google Slides deck and the mail need an update before !1 is reopened;
the local deck was updated in step 161.

**Expect (observed 2026-12-09):** 14 pages (18 after step 161), both passes exit 0, one known overfull box on the
title page; no assistant names or internal paths in the PDF text.

---

### 160. Peak 0 review redesign (blind pick), amend and push !1, then close !1

**Known-good commands:** in `../lvr-tester-mr1-dev`, then from the study repo:
```bash
QT_QPA_PLATFORM=offscreen micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests \
    > ../vfe-peak-ml/scratch/2026-12-09_mr_slides/mr1_redesign_full_suite_final.log 2>&1
grep -E "^(SUB)?FAILED" ../vfe-peak-ml/scratch/2026-12-09_mr_slides/mr1_redesign_full_suite_final.log | sed 's/ - .*//' \
    | sort | diff ../vfe-peak-ml/scratch/2026-12-09_burnin_limits/mr_baseline_all_failed.txt - && echo "same failures as main"
cd ../vfe-peak-ml && micromamba run -n $ENV python scratch/2026-12-09_tolerance/new_rule_review_gallery_pdf.py \
    ../lvr-tester-mr1-dev ../lvr-tester-mlpm/internal/peak_ensemble_pair > scratch/2026-12-09_tolerance/new_rule_review.log 2>&1
micromamba run -n $ENV python scratch/2026-12-09_tolerance/ml_vs_finder_peak0_pdf.py > scratch/2026-12-09_tolerance/ml_vs_finder_peak0.log 2>&1
```

**What it does:** the rule (`plot_panel.py`, `ML_TOL_MS = 0.2`): predictions are every hump either network names (P01,
P02, merged), with no vote between them; the "ML finder" is the prediction closest to the finder's peak 0 (the
earliest when the finder has none). Within 0.2 ms the shot is answered automatically with the closest prediction;
otherwise it is flagged. On a flagged shot the ML finder and the finder's peak 0 are shown blind: two alike grey
triangles numbered 1 and 2 left to right, never named, no legend, the finder's own peak 0 line hidden. A click
within 20 px or key 1 / 2 selects (orange, larger, without a redraw, so a toolbar zoom stays); "Confirm choice
(Enter)" saves `ml` or `finder`; "None of these (N)" saves `none` at once. An answer for another shot within the
double-click interval is ignored. The view opens on the whole trace to 30 ms, with "Zoom to humps" as a toggle;
overlapping markers are stacked upward at their own times. `review.csv` adds `source` and `predictions`; the run's
results and verdicts stay the finder's. `ensemble.py` / `live.py` also return each network's humps. The design is in
`workflow/pseudocode/2026-12-10_peak0_review_redesign.md` (rounds 1–2 and code reviews). The two PDFs run the pair
over all shots with that rule (CSV `scratch/2026-12-09_tolerance/new_rule_review.csv`) and compare the chosen peak 0
time with the finder's. The amended commit went through the step-157 route.

**Expect (observed 2026-12-10):** full suite 14 failed, 926 passed, 19 skipped, same failures as main; mutation checks
of the review all caught. New rule over 11,704 shots: auto 11,486; asked because the finder is far 172 shots in 54
runs; asked with no prediction 44 shots in 25 runs; no finder peak 0 1 shot. ML against finder: within 0.05 ms 11,382
shots; 0.05–0.2 ms (auto) 104; above 0.2 ms (asked) 172; median |ML − finder| 0.0019 ms, 95 % below 0.0122 ms. Commit
`0a9cfcc` (author smahata, no trailers) on the fork with lease on `ee068cb`; !1 closed afterwards.

**Not done:** the MR description, Google Slides and mail still describe the review before the blind pick (the local
deck was updated in step 161); three comments in the !1 code (`configuration/bench.yaml:175`,
`lvr_tester/ui/plot_panel.py:571` and `:1189`), the docstring of `_init_live_review` (`main_window.py:897-899`, "one
log line says why") and the commit message (same words) still carry the earlier wording; the worktree
`../lvr-tester-mr1-dev` is kept.
