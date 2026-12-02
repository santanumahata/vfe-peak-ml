# VFE-board QC peak finding (ML) — Runbook (detail), steps 80–85: v2.2-onehump on the newest runs, hump confidence cut, report

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-11-28. Peak Model `v2.2-onehump` (`lvr_tester/ml/peak_model.json` among my 33 changed tester files, md5
`7582d5e2fae1552c85a251bb7cc4ba3c`) runs from a fresh clone of Onur's tester on every shot of all confirmed A runs on EOS
and on the release-gate test sets, the newest of them the 267 A runs of 25–27 November (T4). Steps 84–85 then count
P01/P02 only at hump confidence ≥ 0.5 and build the report for Onur and Werner. Scoring and gates run on `lxplus909`
(`LCG_110_cuda`, CPU); figures, tables and the report on the laptop (`$ENV`). No model is trained or shipped. Every
re-run writes into its own run folder (Conventions, "Run folders and the hump confidence cut").

### 80. Fresh tester clone on lxplus, my 33 changed files on top, tests before and after

**Known-good command:**
```bash
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch '
cd /eos/user/s/<cern-user>/vfe_peak_ml/code || exit 1
git clone https://:@gitlab.cern.ch:8443/opotok/lvr-tester.git lvr-tester_20261128
git -C lvr-tester_20261128 log --oneline -1
mkdir -p vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/eval vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate'
# Tests on Onur's main (again after the copy below, into pytest_mlpm_overlay.log):
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'bash -c "
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128
python -m pytest -q -p no:cacheprovider > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/pytest_main_3bbad75.log 2>&1"'
# On the laptop, in ../lvr-tester-mlpm: copy my changed files, md5 local vs lxplus
git diff --name-only 3bbad75 > ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt
rsync -a --files-from=../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt -e "ssh -o BatchMode=yes" ./ <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128/
xargs -a ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt md5sum > ../vfe-peak-ml/scratch/2026-11-28_md5_local.txt
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128 && md5sum $(cat)' < ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt > ../vfe-peak-ml/scratch/2026-11-28_md5_remote.txt
diff ../vfe-peak-ml/scratch/2026-11-28_md5_local.txt ../vfe-peak-ml/scratch/2026-11-28_md5_remote.txt && echo "all 33 match"
# On lxplus, in vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs, after both test runs:
grep ^FAILED pytest_main_3bbad75.log > failed_main_3bbad75.txt
grep ^FAILED pytest_mlpm_overlay.log > failed_mlpm_overlay.txt
diff failed_main_3bbad75.txt failed_mlpm_overlay.txt && echo same-failures
```

**Expect (observed 2026-11-28):**
- Clone at `main` `3bbad75` ("Re-derive the peak 0 windows from a full re-analysis of the batch"), 180 files.
- 33 files in the list, `all 33 match`; `lvr_tester/ml/peak_model.json` md5 `7582d5e2fae1552c85a251bb7cc4ba3c`.
- `git status --short --untracked-files=all` on the clone: 34 entries, the 33 plus `Z:\nonexistent\dir\r.sqlite`, which
  the tester's own test suite writes.
- Tests: `main` 14 failed / 608 passed; with my files 14 failed / 659 passed; `same-failures`.

### 81. Score every shot of every confirmed A run with v2.2, pull to the laptop

**Known-good command:**
```bash
rsync -av -e "ssh -o BatchMode=yes" diagnostics/score_v20_on_eos.py <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml && md5sum diagnostics/score_v20_on_eos.py'
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'bash -c "
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml
nohup python -u diagnostics/score_v20_on_eos.py \
  --repo /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128 \
  --model /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128/lvr_tester/ml/peak_model.json \
  --pairs outputs/real/eos_2026-11-20/burnin/pairs.csv --shifts outputs/real/eos_2026-11-20/burnin/shifts.csv \
  --out outputs/real/m9_v2_2/run_2026-11-28/eval --workers 8 --all-shots \
  > outputs/real/m9_v2_2/run_2026-11-28/logs/score_all_shots.log 2>&1 < /dev/null"'
mkdir -p outputs/real/m9_v2_2/run_2026-11-28/eval && rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/eval/ \
  outputs/real/m9_v2_2/run_2026-11-28/eval/
```
`nohup` gives no protection on lxplus (Gotchas, `KillUserProcesses`); this run finished inside its ssh session.

**Expect (observed 2026-11-28):**
- `Burn-in+ctrl runs: 128 | All confirmed production A runs on EOS: 820`, then
  `Wrote …/eval/v20_burnin_shot_peaks.csv (2560 rows)`, `Wrote …/eval/v20_all_cards_10V.csv (818 runs)`,
  `Wrote …/eval/all_shots.csv (16400 rows)`, `Saved …/eval/v20_showcase_waveforms.npz (7 waveforms)`.
- `v20_burnin_shot_peaks.csv` md5 `a9dd8e7139e8414ef327e6fe73ffc959`, the same as the 25 Nov file in
  `outputs/real/m9_v2_2/eval/`.
- All-cards table: 571 → 818 runs; every one of the 571 old rows is in the new table unchanged; runs above `01095`:
  19 → 266.
- `all_shots.csv` holds 820 runs, 267 of them above `01095`; `00876` and `01138` have no clean 10 V shot and so no
  all-cards row.

### 82. Release gates T2–T4 with `ml_validate.py`, T4 in 12 chunks

**Known-good command:**
```bash
# On the laptop: the runs above 01095 in Onur's EOS folder, one row each (run, test_type, state, started_utc, n_C1, n_C4)
ssh -o BatchMode=yes <cern-user>@lxplus.cern.ch '
cd <eos-results> || exit 1
printf "run\ttest_type\tstate\tstarted_utc\tn_C1\tn_C4\n"
for d in [0-9][0-9][0-9][0-9][0-9]_*; do
  n=${d%%_*}; (( 10#$n > 1095 )) || continue; y="$d/$d.yaml"
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$d" \
    "$(sed -n "s/^  test_type: *//p" "$y" | head -1)" \
    "$(sed -n "/^disposition:/,/^[^ ]/s/^  state: *//p" "$y" | head -1)" \
    "$(sed -n "s/^  started_utc: *//p" "$y" | head -1)" \
    "$(ls "$d/trc" 2>/dev/null | grep -c "^C1--")" \
    "$(ls "$d/trc" 2>/dev/null | grep -c "^C4--")"
done' | tr -d '\r' > scratch/2026-11-28_eos_new_runs.tsv
# Per-day lists of the new incoming_A/burnin_A runs, then 4 chunks per day, to EOS
for day in 2026-11-25 2026-11-26 2026-11-27; do
  awk -F'\t' -v day="$day" 'NR>1 && ($2=="incoming_A" || $2=="burnin_A") { d=$4; gsub(/\x27/,"",d); if (substr(d,1,10)==day) print "<eos-results>/" $1 }' \
    scratch/2026-11-28_eos_new_runs.tsv > scratch/2026-11-28_T4_runs_$day.txt
done
for day in 2026-11-25 2026-11-26 2026-11-27; do
  split -n l/4 -d --additional-suffix=.txt scratch/2026-11-28_T4_runs_$day.txt scratch/2026-11-28_T4_runs_${day}_part
done
rsync -av -e "ssh -o BatchMode=yes" scratch/2026-11-28_T4_runs_2026-11-2?_part0?.txt \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/
# One T4 chunk; 12 such calls, each in its own ssh session, all side by side (T2 and T3: the card's python lines,
# same wrapper, without the keepalive options)
ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=30 <cern-user>@lxplus909.cern.ch 'bash -c "
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128
xargs -a ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/2026-11-28_T4_runs_2026-11-25_part00.txt -x -n 1000 \
  python -u scripts/ml_validate.py --model lvr_tester/ml/peak_model.json \
  --report ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/ml_validate_T4_2026-11-25_part00.json \
  > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/ml_validate_T4_2026-11-25_part00.log 2>&1 < /dev/null"'
```

**Expect (observed 2026-11-28):**
- Run lists: 102 runs on 25 Nov, 79 on 26 Nov, 86 on 27 Nov, no run twice; chunks of 26/26/25/25, 20/20/20/19 and
  22/21/22/21 runs; on EOS 267 lines, 267 unique.
- Every log ends `GATES: pass`: T2 `00933-00936`, T2 `01092-01095`, T3 edge (`00876`, `00882`, `00905`, `00920`) and
  all 12 T4 chunks.
- T2 `vs_finder` identical to the 25 Nov reports (`outputs/real/m9_v2_2/ml_validate_v2_2_<set>.json`), `incomplete` 0,
  no gate failures.
- `ml_validate.py` runs in one process at about 3.6 s per shot.
- The first T4 try, one call per test day with `nohup` and no keepalive, died with its three ssh sessions
  (`server lxplus909.cern.ch not responding`; node up 15 days, no `ml_validate` left, no report): Gotchas,
  `KillUserProcesses`. Its logs `ml_validate_T4_2026-11-25.log`, `…-26.log`, `…-27.log` stay in `logs/`.

### 83. Figures and tables of `run_2026-11-28` (D1–D4)

**Known-good command:**
```bash
micromamba run -n $ENV python diagnostics/plot_v22_relative_and_burnin.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d1_plot_v22_relative_and_burnin.log 2>&1
cd outputs/real/m9_v2_2 && for f in v22_pair_shifts.csv v22_summary.csv v22_relative_shifts_10V.csv multivolt_table.tex v22_summary.json; do printf "%-28s " $f; if cmp -s burnin/$f run_2026-11-28/burnin/$f; then echo identical; else echo DIFFERS; fi; done; cd ../../..
micromamba run -n $ENV python diagnostics/validate_v22_suite.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d2_validate_v22_suite.log 2>&1
cmp outputs/real/m9_v2_2/validation_v22_summary.json outputs/real/m9_v2_2/run_2026-11-28/validation_v22_summary.json && echo "summary identical to 25 Nov"
micromamba run -n $ENV python diagnostics/plot_discrepancy_v22.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d3_plot_discrepancy_v22.log 2>&1
micromamba run -n $ENV python diagnostics/plot_v22_test_sets.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d4_plot_v22_test_sets.log 2>&1
```

**Expect (observed 2026-11-28):**
- D1: `ALL v2.2 PLOTS DONE!`; the five `burnin/` files identical to the 25 Nov ones in `outputs/real/m9_v2_2/burnin/`;
  13 PNGs in `plots/`.
- D2: `validation_v22_summary.json` differs from 25 Nov (`cmp` exits 1) in 7 values, four residual statistics and the
  three confidences on run `00876`, by at most 3.7e-6 relative; every share is identical.
- D3: the discrepancy figure and 11 backup PNGs (99 panels: 46 < 4-peak misses + 53 shift discrepancies); all 12 PNGs
  identical (`cmp`) to the copies in `talk/plots/`.
- D4: `Checks passed: 267 T4 runs, 5,340 T4 shots; 820 runs, 16,400 shots in all; runs without 20 shots: 0`; writes
  `test_sets_vs_finder.csv`, `t4_p01_p02_summary.json` and five PNGs (`test_sets_vs_finder`, `t4_hump_count_by_voltage`,
  `t4_p01_p02_confidence`, `t4_p02_minus_p01_by_voltage`, `p01_p02_vs_date_10V`).

### 84. P01/P02 at hump confidence ≥ 0.5: re-score, figures with the cut, no-cut vs cut table

**Known-good command:**
```bash
scp -q -o BatchMode=yes diagnostics/score_v20_on_eos.py \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/
md5sum diagnostics/score_v20_on_eos.py
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch \
  md5sum /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/score_v20_on_eos.py
ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=30 <cern-user>@lxplus909.cern.ch 'bash -c "
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml
mkdir -p outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/logs
python -u diagnostics/score_v20_on_eos.py \
  --repo /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128 \
  --model /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128/lvr_tester/ml/peak_model.json \
  --pairs outputs/real/eos_2026-11-20/burnin/pairs.csv --shifts outputs/real/eos_2026-11-20/burnin/shifts.csv \
  --out outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/eval --workers 8 --all-shots \
  --min-hump-confidence 0.5 \
  > outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/logs/score_all_shots.log 2>&1 < /dev/null"'
# On the laptop: pull, check that the cut leaves the per-shot tables alone
cd outputs/real/m9_v2_2
rsync -a -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/ \
  run_2026-11-28_min_hump_confidence_0p5/
md5sum run_2026-11-28/eval/all_shots.csv run_2026-11-28_min_hump_confidence_0p5/eval/all_shots.csv
md5sum run_2026-11-28/eval/v20_burnin_shot_peaks.csv \
  run_2026-11-28_min_hump_confidence_0p5/eval/v20_burnin_shot_peaks.csv
diff <(cut -d, -f1-6,11-25 run_2026-11-28/eval/v20_all_cards_10V.csv) \
     <(cut -d, -f1-6,11-25 run_2026-11-28_min_hump_confidence_0p5/eval/v20_all_cards_10V.csv) && echo "diff of unaffected columns: empty"
cd ../../..
# D1, D3 and D4 with the cut, then the no-cut vs cut table (D5)
run_folder=outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5
micromamba run -n $ENV python diagnostics/plot_v22_relative_and_burnin.py \
  --run-dir $run_folder --min-hump-confidence 0.5 \
  > $run_folder/logs/d1_plot_v22_relative_and_burnin.log 2>&1
micromamba run -n $ENV python diagnostics/plot_discrepancy_v22.py \
  --run-dir $run_folder \
  > $run_folder/logs/d3_plot_discrepancy_v22.log 2>&1
micromamba run -n $ENV python diagnostics/plot_v22_test_sets.py \
  --run-dir $run_folder \
  --validate-dir outputs/real/m9_v2_2/run_2026-11-28/validate --min-hump-confidence 0.5 \
  > $run_folder/logs/d4_plot_v22_test_sets.log 2>&1
micromamba run -n $ENV python diagnostics/compare_min_hump_confidence.py \
  --no-cut-summary outputs/real/m9_v2_2/burnin/v22_summary.csv \
  --cut-summary $run_folder/burnin/v22_summary.csv \
  --output-csv $run_folder/p01_p02_no_cut_vs_cut.csv
# The two re-run logs to EOS, md5 local = EOS
rsync -av -e "ssh -o BatchMode=yes" $run_folder/logs/d1_plot_v22_relative_and_burnin.log \
  $run_folder/logs/d4_plot_v22_test_sets.log <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/$run_folder/logs/
md5sum $run_folder/logs/d1_plot_v22_relative_and_burnin.log $run_folder/logs/d4_plot_v22_test_sets.log
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch "md5sum /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/$run_folder/logs/d1_plot_v22_relative_and_burnin.log /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/$run_folder/logs/d4_plot_v22_test_sets.log"
```

**Expect (observed 2026-11-28):**
- Scoring script md5 `614235197bfd8b3ba02ee8d2fbfc5261` on both sides.
- The same row counts as step 81 (2560 rows, 818 runs, 16400 rows, 7 waveforms).
- `all_shots.csv` md5 `2b773c0d5e778ec0cf3664069a351846` and `v20_burnin_shot_peaks.csv` md5
  `a9dd8e7139e8414ef327e6fe73ffc959` with and without the cut; `diff of unaffected columns: empty`. The cut acts only
  in the run means.
- D1 log line `[v22] P01/P02 counted at model confidence >= 0.5`.
- D4: the `Checks passed` line of step 83 and `Per-run 10 V means match the all-cards table of the run on 818 runs`.
- D5 `p01_p02_no_cut_vs_cut.csv (52 rows)`: every P01 row keeps its 56 pairs and its median shift (10 V: `P01_t`
  `+0.022` ms, `P01_amp` `+0.079` A); the pairs with a P02 drop to 21 (9 V), 10 (10 V), 36 (11 V) and 40 (12 V); at
  10 V the median shift of `P02_t` goes `−0.290 → −0.246` ms, `P01_P02` `−0.363 → −0.237` ms, `P02_A1`
  `−0.016 → −0.042` ms.
- The two logs on EOS: md5 `0612ce98413a65c5814cd297aa584c2f` (D1) and `3251b9f3e391bf5057c2c40a05ff8303` (D4) on
  both sides.

### 85. Report for Onur and Werner

**Known-good command:**
```bash
cd writeup/src
for pass in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_2_report.tex > /dev/null 2>&1; echo "pass $pass exit=$?"; done
grep -n '^!\|Overfull\|undefined' ../outputs/lvr_peak_ml_v2_2_report.log; grep -o 'Output written on .*' ../outputs/lvr_peak_ml_v2_2_report.log
pdftotext ../outputs/lvr_peak_ml_v2_2_report.pdf - | grep -n -E 'outputs/|diagnostics/|writeup/|scripts/|\.py|\.csv|\.json|\.npz|/eos/' ; echo "path hits: $?"
```

**Expect (observed 2026-11-28):**
- `pass 1 exit=0`, `pass 2 exit=0`; no `!`, `Overfull` or `undefined` line;
  `Output written on ../outputs/lvr_peak_ml_v2_2_report.pdf (8 pages, 1493625 bytes).`
- `path hits: 1`: no file path or script name in the PDF text; the sources sit in `%` comments of the `.tex` only.
