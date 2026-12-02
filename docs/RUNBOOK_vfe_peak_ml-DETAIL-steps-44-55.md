# VFE-board QC peak finding (ML) — Runbook (detail), steps 44–55: a pull of new runs from EOS — dataset, finder, both networks on every shot, agreement, before vs after burn-in, reports

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

First pull: 2026-11-20, tag `2026-11-20` (Conventions: one pull, one tree). `<eos-results>` is the tester's
results folder on EOS and `<cern-user>` my lxplus login, both in `knowledge/lvr_tester.md` (local only);
`<last-local-run>` is the highest run number already in `data/archive_yaml`. The tag is also written into four
scripts (Conventions), so a new pull changes it there and in every command below. `ssh` and `rsync` need a valid
Kerberos ticket (`klist`); their warning about a post-quantum key exchange goes to stderr and is harmless.

### 44. List the new runs on EOS
**Known-good command:**
```bash
ssh -o BatchMode=yes <cern-user>@lxplus.cern.ch '
  cd <eos-results> || exit 1
  printf "run\ttest_type\tunder_test\tboard_under_test\texpected_peaks\tn_C1\tn_C4\tsize_MB\n"
  for d in [0-9][0-9][0-9][0-9][0-9]_*; do
    n=${d%%_*}
    [ "$n" -gt <last-local-run> ] || continue
    y="$d/$d.yaml"
    tt=$(sed -n "s/^  test_type: *//p" "$y" | head -1)
    ut=$(sed -n "s/^  under_test: *//p" "$y" | head -1)
    bd=$(sed -n "s/^  board_under_test: *//p" "$y" | head -1)
    ep=$(sed -n "s/^  expected_peaks: *//p" "$y" | head -1)
    c1=$(ls "$d/trc" 2>/dev/null | grep -c "^C1--")
    c4=$(ls "$d/trc" 2>/dev/null | grep -c "^C4--")
    mb=$(du -sm "$d" | cut -f1)
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$d" "${tt:--}" "${ut:--}" "${bd:--}" "${ep:--}" "$c1" "$c4" "$mb"
  done
' > scratch/2026-11-20_eos_new_runs.tsv
sed -i 's/\r//g' scratch/2026-11-20_eos_new_runs.tsv
mkdir -p outputs/real/eos_2026-11-20 && cp -p scratch/2026-11-20_eos_new_runs.tsv outputs/real/eos_2026-11-20/eos_listing.tsv
```
**Expect:** 294 lines (header and 293 runs) on 2026-11-20, one row per run with test type, card, expected peaks,
C1 and C4 trace counts and size. Before the `sed` every field taken from a YAML ends in `\r` (the YAMLs are CRLF)
and string tests on the listing find nothing (Gotchas).

### 45. Copy the runs from EOS and check them
**Known-good command:**
```bash
awk -F'\t' 'NR>1 && ($2=="incoming_A" || $2=="burnin_A") {print $1}' scratch/2026-11-20_eos_new_runs.tsv > scratch/2026-11-20_eos_copy_runs.txt
mkdir -p data/eos_2026-11-20/archive_yaml/results
rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-20_eos_copy_runs.txt --exclude='trc/' --include='*/' --include='*.yaml' --include='*.log' --include='*.png' --include='_manifest.json' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-20/archive_yaml/results/
nohup rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-20_eos_copy_runs.txt --include='*/' --include='trc/***' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/raw/results/ > scratch/2026-11-20_rsync_trc.log 2>&1 &
awk -F'\t' '$2=="bench_check" {print $1}' scratch/2026-11-20_eos_new_runs.tsv > scratch/2026-11-20_eos_bench_check_runs.txt
mkdir -p data/eos_2026-11-20/bench_check_yaml/results
rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-20_eos_bench_check_runs.txt --exclude='trc/' --include='*/' --include='*.yaml' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-20/bench_check_yaml/results/
```
After the trace rsync has ended, every trace against the size and sha256 its run YAML records:
```bash
micromamba run -n $ENV python - <<'EOF'
import hashlib, json, pathlib, yaml
runs = pathlib.Path("scratch/2026-11-20_eos_copy_runs.txt").read_text().split()
n = nbytes = 0; bad = []
for run in runs:
    doc = yaml.safe_load(pathlib.Path(f"data/eos_2026-11-20/archive_yaml/results/{run}/{run}.yaml").read_text())
    for f in doc["files"]["trc"]["files"]:
        p = pathlib.Path(f"data/raw/results/{run}/trc/{f['name']}")
        ok = p.exists() and p.stat().st_size == f["bytes"] and hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"]
        n += 1; nbytes += p.stat().st_size if p.exists() else 0
        if not ok: bad.append(f"{run}/{f['name']}")
res = {"runs": len(runs), "traces_listed_in_yamls": n, "bytes": nbytes, "mismatches": len(bad), "bad": bad[:20],
       "on_disk_trc_files": sum(len(list(pathlib.Path(f"data/raw/results/{r}/trc").glob("*.trc"))) for r in runs)}
pathlib.Path("outputs/real/eos_2026-11-20/copy_check.json").write_text(json.dumps(res, indent=1) + "\n")
print(res)
EOF
```
**Expect:** 287 run folders with four files each (126 MB); the traces, 11480 files and 5.74 GB, in the
background (the log holds only the ssh warning; the check below counts the files); 6 bench_check YAMLs. The check prints `{'runs': 287, 'traces_listed_in_yamls': 11480, 'bytes': 5744121320, 'mismatches': 0,
'bad': [], 'on_disk_trc_files': 11480}`. `rsync -a` keeps the EOS times, so `find -newer` does not see the copy.

### 46. Dataset of the new runs
**Known-good command:**
```bash
while read r; do (cd data/raw && find results/$r/trc -name '*.trc'); done < scratch/2026-11-20_eos_copy_runs.txt | sort > data/eos_2026-11-20/members.txt
ln -s ../raw data/eos_2026-11-20/raw
micromamba run -n $ENV python -m src.real_data data/eos_2026-11-20/archive_yaml /dev/null data/eos_2026-11-20/members.txt data/eos_2026-11-20
```
**Expect:** `data/eos_2026-11-20/real_shots.npz  shots=5740  good=5674  runs=287  P0 labelled=5638`, and no
`members_to_extract.txt`: the tar argument is used only for traces missing on disk (`src/real_data.py:103-107`).
The link makes `<data_dir>/raw` the shared `data/raw`, so the builder runs unchanged and does not touch
`data/real_shots.npz`.

### 47. Today's finder on every new shot
**Known-good command:**
```bash
mkdir -p outputs/real/eos_2026-11-20/finder_all && micromamba run -n $ENV python -W ignore -m diagnostics.finder_all_shots data/eos_2026-11-20/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --workers 12 --data data/eos_2026-11-20/real_shots.npz --out outputs/real/eos_2026-11-20/finder_all > outputs/real/eos_2026-11-20/finder_all/full_run.log 2>&1
```
**Expect:** 1252 s; last lines `shots 5740   peaks found per shot {2: 20, 3: 46, 4: 5674}   P0 kind
{'turnover': 5488, 'shoulder': 225, 'none': 27}` and the path of `shots.csv`.

### 48. P0 label from the finder, new dataset
**Known-good command:**
```bash
micromamba run -n $ENV python -m src.relabel_p0_finder --data data/eos_2026-11-20/real_shots.npz --finder outputs/real/eos_2026-11-20/finder_all/shots.csv --out data/eos_2026-11-20/real_shots_p0finder.npz
```
**Expect:** `shots=5740  labelled=5674  newly_labelled_p0=36  labelled_without_finder_p0=2  moved_over_0.02ms=829
moved_over_0.1ms=571`. Its check that today's finder gives the archived card-peak times (1e-3 ms) passes; on
2026-11-20 the largest difference was 1.2e-6 ms, also on runs recorded with a tester commit not in my clone.

### 49. Both networks on every shot
**Known-good command:**
```bash
o=outputs/real/eos_2026-11-20
for m in a b; do micromamba run -n $ENV python -W ignore -m src.predict_runs --model $m --data data/eos_2026-11-20/real_shots_p0finder.npz --finder $o/finder_all/shots.csv --out $o/pred_$m.npz; done
for m in a b; do micromamba run -n $ENV python -W ignore -m src.predict_runs --model $m --out $o/old_pred_$m.npz; done
for m in a b; do micromamba run -n $ENV python -W ignore -m src.predict_runs --model $m --closure > $o/closure_$m.log 2>&1; done
```
**Expect:** new shots: `source {"hard_model": 60, "val_model": 5680}`, `no answer per landmark [0, 0, 0, 0, 0]`;
model b also `P0 rule {"highest_conf": 30, "only_confident": 868, "over_cap": 22, "tallest_confident": 4820}`.
Old dataset (defaults `--data data/real_shots_p0finder.npz --finder outputs/real/finder_all/shots.csv`):
`source {"hard_model": 60, "in_sample": 2292, "val_model": 632}`; model b `P0 rule {"highest_conf": 10,
"only_confident": 396, "tallest_confident": 2578}`. Closure: model b `{"p14_val": 1.0, "p14_hard": 1.0,
"p0_windows": 1.0}`, model a `{"val": 1.0, "hard": 1.0}` or `0.9997` on `val` (Gotchas). Model a runs on the
GPU, model b on the CPU (the device in each `metrics.json`). The hand-made checks of the P0 slot run first.

### 50. Today's finder against each network, new and old shots
**Known-good command:**
```bash
o=outputs/real/eos_2026-11-20
for m in a b; do
  micromamba run -n $ENV python -m diagnostics.crossfit_vs_finder --data data/eos_2026-11-20/real_shots_p0finder.npz --finder $o/finder_all/shots.csv --pred $o/pred_$m.npz --out $o/${m}_vs_finder > $o/${m}_vs_finder.log 2>&1
  micromamba run -n $ENV python -m diagnostics.crossfit_vs_finder --data data/real_shots_p0finder.npz --finder outputs/real/finder_all/shots.csv --pred $o/old_pred_$m.npz --out $o/old_${m}_vs_finder > $o/old_${m}_vs_finder.log 2>&1
done
```
**Expect:** each run writes `shots.csv`, `review_queue.csv` and `summary.json` (+ `.meta`) and refuses to
overwrite them. New shots, model a: `"n": 5740`, `"shots_any_disagree": 839`, `"shots_one_sided": 68` in
`summary.json` (`all`). The tables round times to 4 decimals (Gotchas).

### 51. Agreement per landmark
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.new_runs_agreement > outputs/real/eos_2026-11-20/agreement.log 2>&1
```
**Expect:** `outputs/real/eos_2026-11-20/agreement/` with `agreement.csv` (pair x landmark x test type),
`agreement_by_vin.csv`, `disagreements.csv` (one row per disagreeing landmark), `summary.json` and two PNGs; the
log ends with one line per pair and landmark (shots with both answers, shares within 0.02 and 0.1 ms, one-sided,
median) and the path of `agreement.csv`.

### 52. Replay folders for the burn-in pairs
**Known-good command:**
```bash
mkdir -p scratch/2026-11-20_replay_logs
nohup xargs -P 8 -L 1 bash -c 'micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run "$2" "$HOME/Documents/vfe_peak_ml/lvr-tester" --run "$1" --table "$4" --data "$3" --out "$5" > scratch/2026-11-20_replay_logs/"$0"_"$1".log 2>&1; echo "$0 $1 exit=$?"' < scratch/2026-11-20_replay_jobs.txt > scratch/2026-11-20_replay_jobs.log 2>&1 &
cd ~/Documents/vfe_peak_ml/replay/burnin_2026-11-20; bad=0; for m in a b; do for d in $m/*/; do c=$d/campaign_replay; n=$(ls $c/shots/*.npz 2>/dev/null | wc -l); k=$(($(wc -l < $c/replay_index.csv) - 1)); if [ "$n" != 20 ] || [ "$k" != 20 ] || [ ! -s $c/ml/campaign_peaks.csv ] || [ ! -s $c/campaign_peaks.csv ]; then echo "BAD $d shots=$n index=$k"; bad=$((bad+1)); fi; done; done; echo "folders with a problem: $bad"
```
The job file has one line per model and run: `<model> <run> <yaml_root> <data> <table> <out>`; a new run takes
`data/eos_2026-11-20/archive_yaml`, `data/eos_2026-11-20/real_shots_p0finder.npz` and
`outputs/real/eos_2026-11-20/<model>_vs_finder/shots.csv`, an old run `data/archive_yaml`, `data/real_shots.npz` and
`outputs/real/eos_2026-11-20/old_<model>_vs_finder/shots.csv`; `<out>` is
`~/Documents/vfe_peak_ml/replay/burnin_2026-11-20/<model>/<run>`. It lists every run step 53 reads: the pairs and
the control runs. The 2026-11-20 file is `scratch/2026-11-20_replay_jobs.txt` (256 lines: 128 runs, two models).
Inside the single quotes, write the env name in place of `$ENV`: the inner shell does not see the placeholder.
The check runs after the jobs have ended (`grep -c exit= scratch/2026-11-20_replay_jobs.log` = job count).
**Expect:** one folder alone takes 59 s and 57 MB; 255 folders took 53 minutes and the 128 folders of model b
21 minutes at 8 in parallel; 256 folders, 15 GB; every log line `exit=0`; the check prints
`folders with a problem: 0`. A rebuild deletes the folder's old shots and CSVs and keeps a `review.csv`.

### 53. Before vs after burn-in
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.burnin_shift ~/Documents/vfe_peak_ml/lvr-tester > outputs/real/eos_2026-11-20/burnin.log 2>&1
```
**Expect:** 2 min 36 s; first line `pairs 56  control 9  runs read 128`; `outputs/real/eos_2026-11-20/burnin/` with
`pairs.csv`, `shifts.csv`, `shift_summary.csv`, `verdicts.csv`, `setup.csv`, `date_trend.csv`,
`bench_check.csv`, `summary.json` and four PNGs. It stops if a run's finder side differs between its a and b
replay folders.

### 54. Summary PDF
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.new_runs_report > outputs/real/eos_2026-11-20/report.log 2>&1
```
**Expect:** `outputs/real/eos_2026-11-20/2026-11-20_new_runs_report.pdf 19 pages`, every number read from the
outputs of steps 44–53.

### 55. Detailed report
**Known-good command:**
```bash
micromamba run -n $ENV python -W ignore -m writeup.make_new_runs_report > outputs/real/eos_2026-11-20/make_report.log 2>&1
cd writeup/src && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs new_runs_report.tex; done
```
**Expect:** the generator prints `925 macros` and the files of `writeup/plots/real/new_runs/`. Besides the
outputs of steps 44–53 it reads `copy_check.json` (step 45), `closure_{a,b}.log` (step 49), `rerun_a_effect.txt` and
`device_check.json` (one-off checks of 2026-11-20 kept in `outputs/real/eos_2026-11-20/`), the `*_nocap` baselines
(Conventions), and for the section on how the models were built the P0 study's macros
(`writeup/plots/real/p0/numbers.tex`, `report/numbers_report.tex`, re-exported with the prefix `Pz`), its figures
(`writeup/plots/real/p0/`, steps 41–42), `data/real_shots_review.npz.meta`, the models' `metrics.json`, and for
the section on model b in the tester `tester_model_b_check{,_unrounded}.json` (step 57; the generator stops if
the check failed). Three passes exit 0, the log has no `Overfull` and no undefined reference;
`writeup/outputs/new_runs_report.pdf`, 38 pages.
