# VFE-board QC peak finding (ML) — Gotchas of the new finder in the tester and the merge requests (steps 151 on)

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md`. New gotchas of the tester integration, the limits study and the
merge requests go here; Google Docs / Slides ones go to `RUNBOOK_vfe_peak_ml-DETAIL-gotchas-gdocs.md`.

## The model inside the tester

- **Symptom:** after swapping the tester's `peak_model.json`, `tests/test_peak_model.py::ShippedModel` fails twice
  (`test_reproduces_the_training_code_on_real_shots`, `test_one_call_on_a_raw_record`) (step 151).
  **Cause:** both pin the shipped model: `tests/fixtures/peak_model/reference_shots.npz` carries the old weights hash,
  and the key assertion lists the old answer keys.
  **Fix:** rerun the model's export with `--fixture` into scratch, copy the reference shots into
  `tests/fixtures/peak_model/reference_shots.npz`, add the new answer keys to the assertion.
- **Symptom:** a re-exported model JSON has a different md5 from the shipped one, although closure passes (step 151).
  **Cause:** the JSON carries metadata (creation date, uncommitted-path count, spelling of input paths).
  **Fix:** compare the weights sha256 (`tensors_sha256`), not the file md5.
- **Symptom:** the ensemble gets no input voltage for networks with the ripple key, on shots written by a helper
  script (step 152).
  **Cause:** the panel reads the voltage from `_V<n>V` in the shot file name.
  **Fix:** write shots as `shot_{n:05d}_V{vin}.npz`; `ensemble.voltage_label` accepts `'10V'`, `'10'`, `10`, `10.0`.
- **Symptom:** the FINISHED review with `R3` took about 23 s for 20 shots, not the 9 s predicted from the cache check
  (step 153).
  **Cause:** the cache check feeds already-binned shots (0.42 s per shot); the window starts from the raw trace (about
  1.1 s per shot with 15 networks). Loading is only about 1 s (`live.load()` caches once per process).
  **Fix:** time `live.load()` and `begin_live_review()` separately on a replayed run in the window; never estimate the
  window cost from the cache-check rate.
- **Symptom:** after a naming change (confidence 0.40) the cache check reports differences (step 153).
  **Cause:** `diagnostics/check_tester_ensemble_against_cache.py` compares with the study's vote made at 0.5.
  **Fix:** check end to end with `scratch/2026-12-08_tester_ensemble_r3/score_tester_pair_on_benchmark.py` (the
  tester's own `PeakEnsemble` on the 2,562 benchmark shots).
- **Symptom:** each cache-check run overwrites the previous result (step 153).
  **Cause:** the check writes a fixed `cache_check_summary.json`.
  **Fix:** keep each run's log under its own name (`cache_check_pair.log`, `cache_check_cr_median.log`).
- **Symptom:** a clear two-hump shot (run 01179, 12 V) comes out as one merged hump at P01 (step 153).
  **Cause:** one network sees P02 at confidence 0.43 (below the naming 0.5) and votes merged; in a 1–1 tie a `two`
  vote is weighted by its weaker hump, a `merged` vote by its own confidence, so merged wins.
  **Fix:** the pair names humps from 0.40 (`hump_conf_min` in the pair specification); a lone merged hump still needs
  0.5.
- **Symptom:** the pair puts its peak in the dip between two humps (run 00621, 9 V, 15.983 ms) (step 153).
  **Cause:** both networks say `merged` but on different humps; the median of two is their average.
  **Fix:** `time_when_spread: surer_network` in the pair specification: over 0.02 ms spread the surer agreeing
  network gives the times.
- **Symptom:** drawn eye picks sit near −1 ms on the inrush humps at the start of the trace (step 152).
  **Cause:** in the study cache `eye_pos_ms` is in ms from the A1 edge; T4 picks and T1 labels are trace times.
  **Fix:** add the entry's `edge_ms` for the eye set before drawing.
- **Symptom:** `KeyError: 'none'` in a script that histograms T1 label kinds (step 152).
  **Cause:** T1 labels have a third kind, `none`, besides `one` and `two`.
  **Fix:** guard on the kinds the script uses.
- **Symptom:** a size test for a too-small second hump flips hundreds of real two-hump labels (rise above the dip
  ≥ 0.06 A: 566 of 1,826) or drops broad 9 V humps and P02 at the foot of A1 (curvature alone) (step 152).
  **Cause:** close real humps have a shallow saddle, so their rise above the dip is small; curvature measures
  sharpness, not size, and the ±0.10 ms fit window takes in the A1 edge.
  **Fix:** drop a hump only when it is flat **and** low (curvature above −2 A/ms² or no top inside ±0.10 ms, and rise
  below 0.05 A); measure every candidate rule on the benchmark and draw the shots it changes before choosing.
- **Symptom:** the review shows nothing for a run (run 00876, 9–11 V) (step 156).
  **Cause:** the board has no finder P0 there and the model's state is `no_window` (A1/B1 not found).
  **Fix:** the review says so in words ("new finder: A1/B1 not found - no early-hump window"); for demonstrations use
  run 00729 or 00912.

## Tests and worktrees

- **Symptom:** the full tester suite fails with 14 failures (central upload, preflight, process model, disposition,
  results database), and background pytest jobs end with exit code 1 (steps 151, 156).
  **Cause:** environment failures that also occur on unmodified GitLab main (`subprocess.CREATE_NEW_PROCESS_GROUP` is
  Windows-only, no server, no database).
  **Fix:** compare `grep -E "^(SUB)?FAILED" … | sed 's/ - .*//' | sort` with
  `scratch/2026-12-09_burnin_limits/mr_baseline_all_failed.txt` (14 lines); a plain `^FAILED` misses the
  `SUBFAILED` lines (12 lines, false difference).
- **Symptom:** an offscreen window script prints `FileNotFoundError: 'C:\Users\…\python.exe'` from
  `check_instruments` (step 159).
  **Cause:** the window's instrument preflight launches the bench PC's Windows Python.
  **Fix:** none needed for screenshots or review checks; the script still exits 0 and writes its output.
- **Symptom:** `ls .git/hooks: Not a directory` in a tester worktree (step 151).
  **Cause:** `lvr-tester-mlpm`, `lvr-tester-mr` and `lvr-tester-mr1-dev` are worktrees of
  `/home/santanu/Documents/vfe_peak_ml/lvr-tester`; their `.git` is a file.
  **Fix:** local ignore lines go into `/home/santanu/Documents/vfe_peak_ml/lvr-tester/.git/info/exclude`.
- **Symptom:** `grep -rn` over `lvr_tester/` returns a 10 MB result (step 158).
  **Cause:** it matches inside the one-line 10.5 MB `lvr_tester/ml/peak_model.json`.
  **Fix:** `grep -rn --include=*.py --include=*.yaml`.
- **Symptom:** a GUI test meant to catch a squeezed review-strip label passes with the fix removed (step 160).
  **Cause:** a top-level widget cannot shrink below its minimum size, so the row is never squeezed.
  **Fix:** put the strip in a 700 px parent column, as in the window.
- **Symptom:** a test that the finder's peak 0 line is hidden passes with the line drawn (step 160).
  **Cause:** `_mark_peaks` returns early when the run has no campaign peaks.
  **Fix:** the test writes a `campaign_peaks.csv` row first.
- **Symptom:** after a click, a test's saved marker reference no longer matches the panel (step 160).
  **Cause:** the panel redraws on an answer.
  **Fix:** re-read `panel._review_markers` after each answer.

## Limits from the EOS records

- **Symptom:** `sqlite3: command not found`; then `no such table: runs` (step 155).
  **Cause:** no sqlite3 command-line tool on this laptop; the stock results database has `results`,
  `result_measurements`, `result_peaks` and view `v_measurements`.
  **Fix:** Python `sqlite3.connect('file:<db>?mode=ro', uri=True)` and query `results` / `v_measurements`.
- **Symptom:** a plot script reads the stock `propose_limits` proposal with the wrong shape (step 155).
  **Cause:** `build(con, since)` returns `{vin: {key: {"window": [lo, hi], "min", "max", "spread", "n", …}}}`.
  **Fix:** read `proposal[vin][key]["window"]`.
- **Symptom:** burn-in shifts appear on the reference card that is never burned in (step 155).
  **Cause:** burn-in runs (all on tester version `8ce0f7e`) were paired with incoming runs of older versions.
  **Fix:** compare within one tester version (`8ce0f7e`); there the reference rows move +0.002 / +0.003 ms at 10 V.
- **Symptom:** the stock min/max rule on all runs gives windows that can never fire (9 V B1_amp [1.2, 5.854]) (step
  155).
  **Cause:** single outlier runs set the min/max edges.
  **Fix:** feed the stock rule only values between p0.5 and p99.5 (`TRIM_PERCENT = 0.5`).
- **Symptom:** `ls: cannot open directory '/eos/project/e/ebsm36': Operation not permitted` (step 155).
  **Cause:** my account can read the results folder but not list its parents or Onur's user area.
  **Fix:** use `/eos/project/e/ebsm36/LVRv5/lvr-tester/results/` directly.

## lxplus and GitLab

- **Symptom:** `ssh -o BatchMode=yes lxplus.cern.ch` → `Permission denied (publickey,gssapi-with-mic,keyboard-
  interactive)` (steps 155, 157).
  **Cause:** no valid Kerberos ticket on this laptop at that moment.
  **Fix:** probe with `ssh -o BatchMode=yes -o ConnectTimeout=10 lxplus.cern.ch hostname`; on refusal I run `kinit`.
- **Symptom:** a push to the fork printed "The project you were looking for could not be found", then GitLab said
  "The private project smahata/lvr-tester was successfully created" (step 157).
  **Cause:** the fork did not exist; GitLab creates a plain private project on a push to a missing path (it cannot
  take merge requests into `opotok/lvr-tester`); the ssh script's `set -e` did not stop at a failed command inside a
  pipe.
  **Fix:** make the fork on the web page (Fork) and check "Forked from"; ssh scripts use `set -e -o pipefail` and check
  `git ls-remote fork refs/heads/main` equals origin's before pushing.
- **Symptom:** `curl https://gitlab.cern.ch/api/v4/projects/opotok%2Flvr-tester/merge_requests/1` → `404 Project Not
  Found` (step 157).
  **Cause:** the project is private.
  **Fix:** read the same API URL in the signed-in browser tab on gitlab.cern.ch.
- **Symptom:** a commit command is refused by the tool hook ("the commit command names an assistant or model"), and
  `git add -A` / `git add -N .` is refused (steps 153, 156, 160).
  **Cause:** the name check was in the same command line as `git commit` and spelled the names out; the hook also
  blocks staging everything.
  **Fix:** commit in its own command; check names with `grep -niwf <pattern file>` in a separate command; stage by
  path.

## Decks and PDFs

- **Symptom:** tables missing from Beamer frames (step 154).
  **Cause:** a frame whose body starts with a braced `{…}` group takes that group as the frame subtitle.
  **Fix:** `\vspace{0pt}` right after `\begin{frame}{…}`.
- **Symptom:** LaTeX error at `\\[3pt]` after a closing `}` of a `{\tiny …}` group (step 154).
  **Cause:** a line break after the group ends, in vertical mode.
  **Fix:** `\par}\vspace{3pt}`.
- **Symptom:** a scripted deck edit stops with `AssertionError: (0, …)` (step 153).
  **Cause:** the old string did not match the source text.
  **Fix:** grep the exact lines first; the edit script asserts each old string occurs exactly once.
- **Symptom:** `ValueError: zero-size array to reduction operation minimum` while drawing a shot (step 154).
  **Cause:** a shot with no finite A1 edge, so no bins before the edge.
  **Fix:** drop non-finite marks; fall back to the latest mark + 2 ms for the edge; use the whole shown stretch when
  nothing is before it.
- **Symptom:** `\includegraphics[trim=548bp …,clip]` of a window screenshot shows the wrong strip (only the axis label
  "time [ms]") (step 161).
  **Cause:** pdflatex reads a PNG without a resolution tag as 0.75 bp per pixel, so a 1600 × 1000 px image is 1200 × 750
  bp; the trim had been written in pixels.
  **Fix:** write `trim` in bp = pixels × 0.75 (here `trim=411bp 97.5bp 13.5bp 450bp`), then look at the page.
- **Symptom:** a slide and the !1 commit message say "one log line says why" the review is off, but nothing is logged
  with the default mode (steps 160, 161).
  **Cause:** `_init_live_review()` (`lvr_tester/ui/main_window.py`) returns False silently when the mode is not
  "shadow"; it logs only a missing specification or network file.
  **Fix:** the deck says "A missing file is written to the log; mode "off" is silent". The commit message and the
  docstring still carry the old words (`TODO.md`).
