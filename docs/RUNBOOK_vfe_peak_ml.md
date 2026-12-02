# VFE-board QC peak finding (ML) — Quick Reference

**Detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Expected output per step:** steps 1–9 `RUNBOOK_vfe_peak_ml-DETAIL-steps-01-09.md`, steps 10–16 `RUNBOOK_vfe_peak_ml-DETAIL-steps-10-16.md`, steps 17–24 `RUNBOOK_vfe_peak_ml-DETAIL-steps-17-24.md`, steps 25–31 `RUNBOOK_vfe_peak_ml-DETAIL-steps-25-31.md`, steps 32–43 `RUNBOOK_vfe_peak_ml-DETAIL-steps-32-43.md`, steps 44–55 `RUNBOOK_vfe_peak_ml-DETAIL-steps-44-55.md`, steps 56–58 `RUNBOOK_vfe_peak_ml-DETAIL-steps-56-58.md`, steps 59–62 `RUNBOOK_vfe_peak_ml-DETAIL-steps-59-62.md`, steps 63–67 `RUNBOOK_vfe_peak_ml-DETAIL-steps-63-67.md`, steps 68–74 `RUNBOOK_vfe_peak_ml-DETAIL-steps-68-74.md`, steps 75–78 `RUNBOOK_vfe_peak_ml-DETAIL-steps-75-78.md`, step 79 `RUNBOOK_vfe_peak_ml-DETAIL-steps-79.md`, steps 80–85 `RUNBOOK_vfe_peak_ml-DETAIL-steps-80-85.md`, steps 86–93 `RUNBOOK_vfe_peak_ml-DETAIL-steps-86-93.md`, steps 94–98 `RUNBOOK_vfe_peak_ml-DETAIL-steps-94-98.md`, steps 99–102 `RUNBOOK_vfe_peak_ml-DETAIL-steps-99-102.md`, steps 103–105 `RUNBOOK_vfe_peak_ml-DETAIL-steps-103-105.md`, steps 106–109 `RUNBOOK_vfe_peak_ml-DETAIL-steps-106-109.md`, steps 110–113 `RUNBOOK_vfe_peak_ml-DETAIL-steps-110-113.md`, steps 114–115 `RUNBOOK_vfe_peak_ml-DETAIL-steps-114-115.md`.
**Where it runs:** this machine, `$ENV` micromamba env, RTX 4070 GPU; every command from the repo root.
**Working copy:** `~/Documents/vfe_peak_ml/vfe-peak-ml` (clone + local data and outputs).

### 1. Environment
```bash
micromamba run -n $ENV pip install --force-reinstall --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
micromamba install -n $ENV -c conda-forge pyyaml -y
```

### 2. List and unpack the archive's metadata
```bash
tar -tf ~/Downloads/results.tar > <members.txt> && mkdir <yaml_dir> && tar -xf ~/Downloads/results.tar -C <yaml_dir> --no-same-owner --no-same-permissions --wildcards '*.yaml'
```

### 3. First look at real traces
```bash
micromamba run -n $ENV python -m diagnostics.real_first_look <yaml_dir> ~/Downloads/results.tar <extract_dir> diagnostics/<date>_real_first_look.png <members.txt>
```

### 4. Build the real dataset
```bash
micromamba run -n $ENV python -m src.real_data <yaml_dir> ~/Downloads/results.tar <members.txt> data
```

### 5. Train on real traces
```bash
micromamba run -n $ENV python -m src.train_real --arch unet --out outputs/real/unet
```

### 6. Compare model sizes
```bash
for cfg in "u16 16 3" "u32 32 3" "u64 64 3" "u32l4 32 4" "u32l5 32 5"; do set -- $cfg; micromamba run -n $ENV python -m src.train_real --arch unet --base $2 --levels $3 --out outputs/real/sweep/$1; done && for cfg in "t256x4 4" "t256x8 8"; do set -- $cfg; micromamba run -n $ENV python -m src.train_real --arch transformer --d 256 --tdepth $2 --out outputs/real/sweep/$1; done
for s in 1 2; do for cfg in "<tag> <base> <levels>"; do set -- $cfg; micromamba run -n $ENV python -m src.train_real --arch unet --base $2 --levels $3 --seed $s --out outputs/real/sweep_seed/$1_s$s; done; done
micromamba run -n $ENV python -m diagnostics.real_sweep_summary
```

### 7. Failure shots
```bash
micromamba run -n $ENV python -m diagnostics.real_hard_cases outputs/real/unet outputs/real/transformer diagnostics/<date>_real_hard_cases.png
```

### 8. ML vs finder PDF
```bash
micromamba run -n $ENV python -m src.report_real outputs/real/<date>_ml_vs_finder.pdf outputs/real/sweep/u32l4 data/archive_yaml
```

### 9. Full write-up (LaTeX note)
```bash
micromamba run -n $ENV python -m writeup.make_figures && cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs vfe_peak_ml_writeup.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs vfe_peak_ml_writeup.tex
```

### 10. Result YAMLs into the repo's data folder
```bash
mkdir -p data/archive_yaml && tar -xf ~/Downloads/results.tar -C data/archive_yaml --no-same-owner --no-same-permissions --wildcards 'results/*/*.yaml'
```

### 11. Today's finder vs the network on the held-out shots
```bash
micromamba run -n $ENV python -m diagnostics.finder_vs_ml data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester
```

### 12. Tester GUI on this laptop
```bash
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest; tail -3 ~/Documents/vfe_peak_ml/lvr_tester_gui.log
```

### 13. Build a replay folder from an archived run
```bash
micromamba run -n $ENV python -m diagnostics.make_replay_run data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --run <run>
```

### 14. Replay in the GUI, side by side, with the peak review
```bash
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest --replay ~/Documents/vfe_peak_ml/replay/<run>; tail -2 ~/Documents/vfe_peak_ml/lvr_tester_gui.log; ~/Documents/vfe_peak_ml/run_lvr_tester.sh --replay ~/Documents/vfe_peak_ml/replay/<run>
```

### 15. Today's finder on every shot
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.finder_all_shots data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --workers 12 > outputs/real/finder_all/full_run.log 2>&1
```

### 16. Limits against the production-card distribution
```bash
mkdir -p ~/Documents/vfe_peak_ml/limits_study/data/records && tar -xf ~/Downloads/results.tar -C ~/Documents/vfe_peak_ml/limits_study/data/records --no-same-owner --no-same-permissions --wildcards 'results/*_P1_B[12]_*/*.yaml'
cd ~/Documents/vfe_peak_ml/limits_study && micromamba run -n $ENV python diagnostics/2026-11-13_limits_distribution.py data/records ../lvr-tester/configuration/test_types/incoming_A.yaml diagnostics/2026-11-13_limits_distribution
```

### 17. P0 label from the finder
```bash
micromamba run -n $ENV python -m src.relabel_p0_finder
```

### 18. Synthetic merged peaks
```bash
micromamba run -n $ENV python -m src.make_merges
```

### 19. Train on the relabelled and on the merged dataset
```bash
micromamba run -n $ENV python -m src.train_real --arch unet --base 32 --levels 4 --data data/real_shots_p0finder.npz --out outputs/real/p0finder/u32l4 > outputs/real/p0finder_u32l4.log 2>&1
micromamba run -n $ENV python -m src.train_real --arch unet --base 32 --levels 4 --data data/real_shots_merge.npz --out outputs/real/merge/u32l4 > outputs/real/merge_u32l4.log 2>&1
```

### 20. Today's finder vs a chosen model
```bash
mkdir -p outputs/real/finder_vs_ml_merge && micromamba run -n $ENV python -W ignore -m diagnostics.finder_vs_ml data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --data data/real_shots_p0finder.npz --pred outputs/real/merge/u32l4/predictions.npz --out outputs/real/finder_vs_ml_merge --min-conf 0.5 > outputs/real/finder_vs_ml_merge/full_run.log 2>&1
```

### 21. All held-out shots of one test type in the GUI
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --table outputs/real/finder_vs_ml_merge/shots.csv --test-type incoming_A --out ~/Documents/vfe_peak_ml/replay/all_heldout_incoming_A_merge
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest --replay ~/Documents/vfe_peak_ml/replay/all_heldout_incoming_A_merge; tail -2 ~/Documents/vfe_peak_ml/lvr_tester_gui.log; ~/Documents/vfe_peak_ml/run_lvr_tester.sh --replay ~/Documents/vfe_peak_ml/replay/all_heldout_incoming_A_merge
```

### 22. Today's finder vs the cross-fit network on every shot
```bash
micromamba run -n $ENV python -m diagnostics.crossfit_vs_finder
```

### 23. Disputed shots in the GUI, largest difference first
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --table outputs/real/crossfit_vs_finder/review_queue.csv --all-runs --keep-order --out ~/Documents/vfe_peak_ml/replay/crossfit_disputed > outputs/real/crossfit_vs_finder/replay_build.log 2>&1
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest --replay ~/Documents/vfe_peak_ml/replay/crossfit_disputed; tail -2 ~/Documents/vfe_peak_ml/lvr_tester_gui.log; ~/Documents/vfe_peak_ml/run_lvr_tester.sh --replay ~/Documents/vfe_peak_ml/replay/crossfit_disputed
```

### 24. Candidate-peak figure
```bash
micromamba run -n $ENV python -m diagnostics.candidate_maxima ~/Documents/vfe_peak_ml/replay/crossfit_disputed diagnostics/<date>_real_candidate_maxima.png
```

### 25. Which disputed peaks hold a decision
```bash
micromamba run -n $ENV python -m diagnostics.same_candidate ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester
```

### 26. Answer the disputes that need no eye
```bash
micromamba run -n $ENV python -m src.answer_same_candidate ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester
micromamba run -n $ENV python -m src.answer_same_candidate ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester --write
micromamba run -n $ENV python -m src.answer_by_rule ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester
micromamba run -n $ENV python -m src.answer_by_rule ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester --write
```

### 27. Review answers into labels
```bash
micromamba run -n $ENV python -m src.relabel_review ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester
micromamba run -n $ENV python -m src.relabel_review ~/Documents/vfe_peak_ml/replay/crossfit_disputed ~/Documents/vfe_peak_ml/lvr-tester --write
```

### 28. Retrain on the review labels
```bash
mkdir -p outputs/real/review && micromamba run -n $ENV python -m src.train_real --arch unet --base 32 --levels 4 --data data/real_shots_review.npz --out outputs/real/review/u32l4 > outputs/real/review_u32l4.log 2>&1
```

### 29. Finder, old and retrained model against the review reference
```bash
micromamba run -n $ENV python -m diagnostics.score_vs_review
```

### 30. Only the shots that hold a decision, in the GUI
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run data/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --table outputs/real/crossfit_vs_finder/review_queue_decisions.csv --all-runs --keep-order --out ~/Documents/vfe_peak_ml/replay/crossfit_decisions > outputs/real/crossfit_vs_finder/replay_decisions_build.log 2>&1
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest --replay ~/Documents/vfe_peak_ml/replay/crossfit_decisions; tail -2 ~/Documents/vfe_peak_ml/lvr_tester_gui.log; ~/Documents/vfe_peak_ml/run_lvr_tester.sh --replay ~/Documents/vfe_peak_ml/replay/crossfit_decisions
```

### 31. Review note for my guide
```bash
micromamba run -n $ENV python -m writeup.make_review_figures
micromamba run -n $ENV python -m writeup.make_training_figures
cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs review_labels_note.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs review_labels_note.tex
```

### 32. Background of the P0 window
```bash
micromamba run -n $ENV python -m diagnostics.p0_background_check --out diagnostics/<date>_real_p0_background.png
```

### 33. Pseudo P0 windows
```bash
micromamba run -n $ENV python -m src.p0_generator --n-train 20000 --n-val 4000 --seed 0 --out data/p0_pseudo.npz
```

### 34. P0 finder v2 on real and pseudo windows
```bash
micromamba run -n $ENV python -m src.p0_finder_v2 real ~/Documents/vfe_peak_ml/lvr-tester --out outputs/real/p0/v2_real.csv
micromamba run -n $ENV python -m src.p0_finder_v2 pseudo ~/Documents/vfe_peak_ml/lvr-tester --split val --out outputs/real/p0/v2_pseudo_val.csv
```

### 35. Stock P0 on the windows
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.p0_stock_on_windows real ~/Documents/vfe_peak_ml/lvr-tester --out outputs/real/p0/stock_real_binned.csv
micromamba run -n $ENV python -W ignore -m diagnostics.p0_stock_on_windows pseudo ~/Documents/vfe_peak_ml/lvr-tester --split val --out outputs/real/p0/stock_pseudo_val.csv
```

### 36. Eye-pick sheets
```bash
micromamba run -n $ENV python -m diagnostics.p0_eye_sheets --per-volt 36 --out-dir outputs/real/p0/eye
```

### 37. P0 network on pseudo windows only
```bash
nohup micromamba run -n $ENV python -W ignore -m src.train_p0 --out outputs/real/p0/net_pseudo > outputs/real/p0/net_pseudo.log 2>&1 &
```

### 38. P0 network fine-tuned with v2 labels
```bash
nohup micromamba run -n $ENV python -W ignore -m src.train_p0 --out outputs/real/p0/net_ft --init outputs/real/p0/net_pseudo/model.pt --finetune --epochs 4 --lr 3e-4 > outputs/real/p0/net_ft.log 2>&1 &
```

### 39. P0 scores
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.p0_scores --nets net_pseudo net_ft --out outputs/real/p0/scores.json > outputs/real/p0/scores.log 2>&1
```

### 40. Small A1–B2 network
```bash
nohup micromamba run -n $ENV python -W ignore -m src.train_p14 --out outputs/real/p14/u8_coarse > outputs/real/p14/u8_coarse.log 2>&1 &
```

### 41. Figures, numbers and the P0 study note
```bash
micromamba run -n $ENV python -W ignore -m writeup.make_p0_figures
micromamba run -n $ENV python -W ignore -m writeup.make_p0_report
cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_note.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_note.tex
```

### 42. v2 settings study
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.p0_v2_tuning --out outputs/real/p0/v2_tuning.json
```

### 43. Detailed P0 report
```bash
cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_report.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_report.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs p0_study_report.tex
```

### 44. List the new runs on EOS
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

### 45. Copy the runs from EOS and check them
```bash
awk -F'\t' 'NR>1 && ($2=="incoming_A" || $2=="burnin_A") {print $1}' scratch/2026-11-20_eos_new_runs.tsv > scratch/2026-11-20_eos_copy_runs.txt
mkdir -p data/eos_2026-11-20/archive_yaml/results
rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-20_eos_copy_runs.txt --exclude='trc/' --include='*/' --include='*.yaml' --include='*.log' --include='*.png' --include='_manifest.json' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-20/archive_yaml/results/
nohup rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-20_eos_copy_runs.txt --include='*/' --include='trc/***' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/raw/results/ > scratch/2026-11-20_rsync_trc.log 2>&1 &
awk -F'\t' '$2=="bench_check" {print $1}' scratch/2026-11-20_eos_new_runs.tsv > scratch/2026-11-20_eos_bench_check_runs.txt
mkdir -p data/eos_2026-11-20/bench_check_yaml/results
rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-20_eos_bench_check_runs.txt --exclude='trc/' --include='*/' --include='*.yaml' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-20/bench_check_yaml/results/
```
sha256 check of every trace (after the trace rsync has ended): the heredoc in `RUNBOOK_vfe_peak_ml-DETAIL-steps-44-55.md`, step 45.

### 46. Dataset of the new runs
```bash
while read r; do (cd data/raw && find results/$r/trc -name '*.trc'); done < scratch/2026-11-20_eos_copy_runs.txt | sort > data/eos_2026-11-20/members.txt
ln -s ../raw data/eos_2026-11-20/raw
micromamba run -n $ENV python -m src.real_data data/eos_2026-11-20/archive_yaml /dev/null data/eos_2026-11-20/members.txt data/eos_2026-11-20
```

### 47. Today's finder on every new shot
```bash
mkdir -p outputs/real/eos_2026-11-20/finder_all && micromamba run -n $ENV python -W ignore -m diagnostics.finder_all_shots data/eos_2026-11-20/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --workers 12 --data data/eos_2026-11-20/real_shots.npz --out outputs/real/eos_2026-11-20/finder_all > outputs/real/eos_2026-11-20/finder_all/full_run.log 2>&1
```

### 48. P0 label from the finder, new dataset
```bash
micromamba run -n $ENV python -m src.relabel_p0_finder --data data/eos_2026-11-20/real_shots.npz --finder outputs/real/eos_2026-11-20/finder_all/shots.csv --out data/eos_2026-11-20/real_shots_p0finder.npz
```

### 49. Both networks on every shot
```bash
o=outputs/real/eos_2026-11-20
for m in a b; do micromamba run -n $ENV python -W ignore -m src.predict_runs --model $m --data data/eos_2026-11-20/real_shots_p0finder.npz --finder $o/finder_all/shots.csv --out $o/pred_$m.npz; done
for m in a b; do micromamba run -n $ENV python -W ignore -m src.predict_runs --model $m --out $o/old_pred_$m.npz; done
for m in a b; do micromamba run -n $ENV python -W ignore -m src.predict_runs --model $m --closure > $o/closure_$m.log 2>&1; done
```

### 50. Today's finder against each network, new and old shots
```bash
o=outputs/real/eos_2026-11-20
for m in a b; do micromamba run -n $ENV python -m diagnostics.crossfit_vs_finder --data data/eos_2026-11-20/real_shots_p0finder.npz --finder $o/finder_all/shots.csv --pred $o/pred_$m.npz --out $o/${m}_vs_finder > $o/${m}_vs_finder.log 2>&1; micromamba run -n $ENV python -m diagnostics.crossfit_vs_finder --data data/real_shots_p0finder.npz --finder outputs/real/finder_all/shots.csv --pred $o/old_pred_$m.npz --out $o/old_${m}_vs_finder > $o/old_${m}_vs_finder.log 2>&1; done
```

### 51. Agreement per landmark
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.new_runs_agreement > outputs/real/eos_2026-11-20/agreement.log 2>&1
```

### 52. Replay folders for the burn-in pairs
```bash
mkdir -p scratch/2026-11-20_replay_logs
nohup xargs -P 8 -L 1 bash -c 'micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run "$2" "$HOME/Documents/vfe_peak_ml/lvr-tester" --run "$1" --table "$4" --data "$3" --out "$5" > scratch/2026-11-20_replay_logs/"$0"_"$1".log 2>&1; echo "$0 $1 exit=$?"' < scratch/2026-11-20_replay_jobs.txt > scratch/2026-11-20_replay_jobs.log 2>&1 &
cd ~/Documents/vfe_peak_ml/replay/burnin_2026-11-20; bad=0; for m in a b; do for d in $m/*/; do c=$d/campaign_replay; n=$(ls $c/shots/*.npz 2>/dev/null | wc -l); k=$(($(wc -l < $c/replay_index.csv) - 1)); if [ "$n" != 20 ] || [ "$k" != 20 ] || [ ! -s $c/ml/campaign_peaks.csv ] || [ ! -s $c/campaign_peaks.csv ]; then echo "BAD $d shots=$n index=$k"; bad=$((bad+1)); fi; done; done; echo "folders with a problem: $bad"
```

### 53. Before vs after burn-in
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.burnin_shift ~/Documents/vfe_peak_ml/lvr-tester > outputs/real/eos_2026-11-20/burnin.log 2>&1
```

### 54. Summary PDF
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.new_runs_report > outputs/real/eos_2026-11-20/report.log 2>&1
```

### 55. Detailed report
```bash
micromamba run -n $ENV python -W ignore -m writeup.make_new_runs_report > outputs/real/eos_2026-11-20/make_report.log 2>&1
cd writeup/src && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs new_runs_report.tex; done
```

### 56. Model b inside the tester GUI, on a replay folder without stored answers
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.make_replay_run data/eos_2026-11-20/archive_yaml ~/Documents/vfe_peak_ml/lvr-tester --run <run> --table outputs/real/eos_2026-11-20/b_vs_finder/shots.csv --data data/eos_2026-11-20/real_shots_p0finder.npz --out ~/Documents/vfe_peak_ml/replay/model_b_live/<run> --no-ml
~/Documents/vfe_peak_ml/run_lvr_tester.sh --selftest --replay ~/Documents/vfe_peak_ml/replay/model_b_live/<run>; tail -2 ~/Documents/vfe_peak_ml/lvr_tester_gui.log; ~/Documents/vfe_peak_ml/run_lvr_tester.sh --replay ~/Documents/vfe_peak_ml/replay/model_b_live/<run>
```

### 57. Check the tester's model b against src/predict_runs.py
```bash
micromamba run -n $ENV python -W ignore -m diagnostics.tester_model_b_check ~/Documents/vfe_peak_ml/lvr-tester > outputs/real/eos_2026-11-20/tester_model_b_check.log 2>&1
```

### 58. One report with everything
```bash
cd writeup/src && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_report.tex; done
```

### 59. Sync updated ML code to lxplus EOS and verify MD5
```bash
LOCAL=~/Documents/vfe_peak_ml/lvr-tester-mlpm
REMOTE=/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261122
FILES="lvr_tester/ml/peak_model.py lvr_tester/ml/point_ml.py lvr_tester/ml/live.py lvr_tester/ml/train/nets.py lvr_tester/ml/train/export.py tests/test_peak_model.py tests/test_ml_retrain.py"
rsync -avR -e "ssh -o BatchMode=yes" $LOCAL/./lvr_tester/ml/{peak_model,point_ml,live}.py $LOCAL/./lvr_tester/ml/train/{nets,export}.py $LOCAL/./tests/{test_peak_model,test_ml_retrain}.py <cern-user>@lxplus-gpu.cern.ch:$REMOTE/ && (cd $LOCAL && md5sum $FILES) && ssh -o BatchMode=yes <cern-user>@lxplus-gpu.cern.ch "cd $REMOTE && md5sum $FILES"
```

### 60. Retrain Peak Model v1.2 on `lxplus-gpu.cern.ch` (`LCG_110_cuda`, Tesla T4)
```bash
# On lxplus-gpu.cern.ch (explicit one command per step; holds out 00876, 00882, 00905, 00920, 00933..00936):
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261122
W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m7_v1_2
L=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv
RUNS=(); for d in <eos-results>/00*; do n=$(basename "$d" | cut -d_ -f1); (( 10#$n >= 449 && 10#$n <= 932 )) || continue; case "$n" in 00876|00882|00905|00920) continue ;; esac; RUNS+=("$d"); done
python -u scripts/ml_retrain.py dataset "${RUNS[@]}" --labels "$L" --workers 8 --out "$W/shots.npz" > "$W/01_dataset.log" 2>&1
python -u scripts/ml_retrain.py p0-labels "$W/shots.npz" --labels "$L" --out "$W/p0_labels.npz" > "$W/02_p0_labels.log" 2>&1
python -u scripts/ml_retrain.py pseudo "$W/shots.npz" --n-train 20000 --n-val 4000 --out "$W/p0_pseudo.npz" > "$W/03_pseudo.log" 2>&1
python -u scripts/ml_retrain.py train-card "$W/shots.npz" --base 8 --levels 3 --down 4 --out "$W/card" > "$W/04_train_card.log" 2>&1
python -u scripts/ml_retrain.py anchor "$W/shots.npz" --card "$W/card" --out "$W/anchor.npz" > "$W/05_anchor.log" 2>&1
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --out "$W/p0_pre" > "$W/06_train_p0_pre.log" 2>&1
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --init "$W/p0_pre/model.pt" --finetune --p0-labels "$W/p0_labels.npz" --anchor "$W/anchor.npz" --epochs 4 --lr 3e-4 --out "$W/p0" > "$W/07_train_p0_ft.log" 2>&1
python -u scripts/ml_retrain.py export "$W/shots.npz" --card "$W/card" --p0 "$W/p0" --anchor "$W/anchor.npz" --pseudo "$W/p0_pseudo.npz" --p0-labels "$W/p0_labels.npz" --version v1.2 --out "$W/peak_model_v1_2.json" --fixture "$W/reference_shots.npz" > "$W/08_export.log" 2>&1
```

### 61. Blind validation (`00933..00936`), pull, and ship v1.2 into `lvr-tester-mlpm`
```bash
# Release gates on lxplus-gpu.cern.ch:
python -u scripts/ml_validate.py <eos-results>/00933_* <eos-results>/00934_* <eos-results>/00935_* <eos-results>/00936_* --model "$W/peak_model_v1_2.json" --report "$W/ml_validate_v1_2_00933-00936.json"
# Pull to laptop, verify MD5, ship, and test:
rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus-gpu.cern.ch:"$W"/{peak_model_v1_2.json,reference_shots.npz,ml_validate_v1_2_00933-00936.json} outputs/real/m7_v1_2/
cp -p outputs/real/m7_v1_2/peak_model_v1_2.json ../lvr-tester-mlpm/lvr_tester/ml/peak_model.json && cp -p outputs/real/m7_v1_2/reference_shots.npz ../lvr-tester-mlpm/tests/fixtures/peak_model/reference_shots.npz
micromamba run -n $ENV pytest -q ../lvr-tester-mlpm/tests/{test_peak_model,test_point_ml,test_ml_validate,test_ml_retrain}.py
```

### 62. Compile the standalone v1.2 Metropolis slide deck
```bash
cd talk/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v1_2_slides.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v1_2_slides.tex
```

### 63. Stock-finder 10 V histograms and discrete-day date trend (Part 1, ML-free)
```bash
micromamba run -n $ENV python diagnostics/plot_finder_histograms_10v.py && micromamba run -n $ENV python diagnostics/plot_date_trend_slide.py
```

### 64. Replot Slide 2/9 figures (`conf >= 0.5`) and 99-panel Backup discrepancy gallery
```bash
micromamba run -n $ENV python diagnostics/burnin_v12_study.py --replot-only && micromamba run -n $ENV python diagnostics/plot_discrepancy_backup.py
```

### 65. Headless v1.2 Operator GUI screenshot capture (run `00729`)
```bash
micromamba run -n $ENV python diagnostics/capture_gui_v12.py
```

### 66. Head-to-head CPU inference benchmark (Stock Finder vs. Peak Model v1.2)
```bash
micromamba run -n $ENV python scratch/bench_inference_v12.py && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 micromamba run -n $ENV python scratch/bench_inference_v12.py
```

### 67. Compile two-part burn-in & ML slide deck (`burnin_and_ml_peak_finding_santanu.pdf`)
```bash
cd talk/src && pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex && pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex
```

### 68. Pull new EOS YAMLs (`00937..01095`, 2026-11-24 pull)
```bash
ssh -o BatchMode=yes <cern-user>@lxplus.cern.ch 'cd <eos-results> || exit 1; printf "run\ttest_type\tunder_test\tboard_under_test\texpected_peaks\tn_C1\tn_C4\n"; for d in [0-9][0-9][0-9][0-9][0-9]_*; do n=${d%%_*}; (( 10#$n > 936 )) || continue; y="$d/$d.yaml"; printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$d" "$(sed -n "s/^  test_type: *//p" "$y" | head -1)" "$(sed -n "s/^  under_test: *//p" "$y" | head -1)" "$(sed -n "s/^  board_under_test: *//p" "$y" | head -1)" "$(sed -n "s/^  expected_peaks: *//p" "$y" | head -1)" "$(ls "$d/trc" 2>/dev/null | grep -c "^C1--")" "$(ls "$d/trc" 2>/dev/null | grep -c "^C4--")"; done' | tr -d '\r' > scratch/2026-11-24_eos_new_runs.tsv
awk -F'\t' 'NR>1 && ($2=="incoming_A" || $2=="burnin_A") {print $1}' scratch/2026-11-24_eos_new_runs.tsv > scratch/2026-11-24_inc_runs.txt && awk -F'\t' 'NR>1 && $2=="bench_check" {print $1}' scratch/2026-11-24_eos_new_runs.tsv > scratch/2026-11-24_bench_runs.txt
mkdir -p data/eos_2026-11-24/{archive_yaml,bench_check_yaml}/results && rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-24_inc_runs.txt --exclude='trc/' --include='*/' --include='*.yaml' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-24/archive_yaml/results/ && rsync -a -r -m -e "ssh -o BatchMode=yes" --files-from=scratch/2026-11-24_bench_runs.txt --exclude='trc/' --include='*/' --include='*.yaml' --exclude='*' <cern-user>@lxplus.cern.ch:<eos-results>/ data/eos_2026-11-24/bench_check_yaml/results/
```

### 69. Sync Peak Model v2.0 (`I + Vin`) code and remote scripts to lxplus EOS and verify MD5
```bash
LOCAL=~/Documents/vfe_peak_ml/lvr-tester-mlpm; REMOTE=/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
FILES="lvr_tester/ml/peak_model.py lvr_tester/ml/point_ml.py lvr_tester/ml/live.py lvr_tester/ml/train/shots.py lvr_tester/ml/train/pseudo.py lvr_tester/ml/train/nets.py lvr_tester/ml/train/export.py lvr_tester/ui/plot_panel.py scripts/ml_validate.py tests/test_peak_model.py tests/test_ml_retrain.py"
rsync -a --exclude='.git' --exclude='__pycache__' --exclude='<backups-dir>' -e "ssh -o BatchMode=yes" "$LOCAL/" "<cern-user>@lxplus-gpu.cern.ch:$REMOTE/" && rsync -av -e "ssh -o BatchMode=yes" diagnostics/{build_v20_dataset_lxplus.py,audit_v20_blind_lxplus.py,score_v20_on_eos.py} "<cern-user>@lxplus-gpu.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/" && (cd "$LOCAL" && md5sum $FILES) && ssh -o BatchMode=yes <cern-user>@lxplus-gpu.cern.ch "cd $REMOTE && md5sum $FILES"
```

### 70. Build v2.0 dataset and train/export Peak Model v2.0 on idle `lxplus-gpu` (`lxplus909`, Tesla T4)
```bash
# On an idle GPU node (<cern-user>@lxplus909.cern.ch; set -eo pipefail, never -u; holds out 00876, 00882, 00905, 00920, 00933..00936, 01092..01095):
set -eo pipefail; source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124
D=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics; W=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0; L=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv; mkdir -p "$W"
python -u "$D/build_v20_dataset_lxplus.py"
python -u scripts/ml_retrain.py p0-labels "$W/shots.npz" --labels "$L" --out "$W/p0_labels.npz"
python -u scripts/ml_retrain.py pseudo "$W/shots.npz" --n-train 20000 --n-val 4000 --out "$W/p0_pseudo.npz"
python -u scripts/ml_retrain.py train-card "$W/shots.npz" --base 8 --levels 3 --down 4 --out "$W/card"
python -u scripts/ml_retrain.py anchor "$W/shots.npz" --card "$W/card" --out "$W/anchor.npz"
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --out "$W/p0_pre"
python -u scripts/ml_retrain.py train-p0 "$W/shots.npz" --pseudo "$W/p0_pseudo.npz" --jitter 25 --init "$W/p0_pre/model.pt" --finetune --p0-labels "$W/p0_labels.npz" --anchor "$W/anchor.npz" --epochs 4 --lr 3e-4 --out "$W/p0"
python -u scripts/ml_retrain.py export "$W/shots.npz" --card "$W/card" --p0 "$W/p0" --anchor "$W/anchor.npz" --pseudo "$W/p0_pseudo.npz" --p0-labels "$W/p0_labels.npz" --version v2.0 --out "$W/peak_model_v2_0.json" --fixture "$W/reference_shots.npz"
```

### 71. Blind validation, full EOS scoring (`553` runs), pull, ship v2.0, and test
```bash
# On lxplus (under LCG_110_cuda):
python -u scripts/ml_validate.py <eos-results>/00933_* <eos-results>/00934_* <eos-results>/00935_* <eos-results>/00936_* --model "$W/peak_model_v2_0.json" --report "$W/ml_validate_v2_0_00933-00936.json"
python -u scripts/ml_validate.py <eos-results>/01092_* <eos-results>/01093_* <eos-results>/01094_* <eos-results>/01095_* --model "$W/peak_model_v2_0.json" --report "$W/ml_validate_v2_0_01092-01095.json"
python -u "$D/audit_v20_blind_lxplus.py"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u "$D/score_v20_on_eos.py" --repo /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124 --model "$W/peak_model_v2_0.json" --pairs /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/eos_2026-11-20/burnin/pairs.csv --shifts /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/eos_2026-11-20/burnin/shifts.csv --out "$W/eval" --workers 8
# Pull to laptop, ship into lvr-tester-mlpm, and test ($ENV):
mkdir -p outputs/real/m8_v2_0/eval && rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:"$W"/{peak_model_v2_0.json,reference_shots.npz,shots.npz.meta,pipeline.log,blind_short_audit.json,ml_validate_v2_0_00933-00936.json,ml_validate_v2_0_01092-01095.json} outputs/real/m8_v2_0/ && rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:"$W/eval/" outputs/real/m8_v2_0/eval/
cp -p outputs/real/m8_v2_0/peak_model_v2_0.json ../lvr-tester-mlpm/lvr_tester/ml/peak_model.json && cp -p outputs/real/m8_v2_0/reference_shots.npz ../lvr-tester-mlpm/tests/fixtures/peak_model/reference_shots.npz && micromamba run -n $ENV pytest -q ../lvr-tester-mlpm/tests/{test_peak_model,test_point_ml,test_ml_validate,test_ml_retrain}.py
```

### 72. Part 1 (Stock Finder, ML-free) updated date trend & pairwise relative-shift plots
```bash
micromamba run -n $ENV python diagnostics/plot_date_trend_slide.py && micromamba run -n $ENV python diagnostics/plot_finder_relative_shifts.py
```

### 73. Part 2 (ML v2.0 `I + Vin`) relative-shift, all-cards, multi-voltage, `LVR5A-00267`, and `Vin` plots
```bash
micromamba run -n $ENV python diagnostics/plot_v20_relative_and_burnin.py
```

### 74. Recompile, audit, and visually inspect the 46-page two-part deck (`burnin_and_ml_peak_finding_santanu.pdf`)
```bash
cd talk/src && pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex && pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex && mkdir -p ../../scratch/slide_preview_v2 && pdftoppm -png -r 140 ../outputs/burnin_and_ml_peak_finding_santanu.pdf ../../scratch/slide_preview_v2/slide
```

### 75. Train & export 4-channel RL-coupled Peak Model `v2.1` locally (RTX 4070) from `m8_v2_0` inputs
```bash
W8=outputs/real/m8_v2_0; W9=outputs/real/m9_v2_1; mkdir -p "$W8/card" "$W9"
rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0/{shots.npz,p0_labels.npz,anchor.npz} "$W8/" && rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m8_v2_0/card/ "$W8/card/"
cd ../lvr-tester-mlpm && micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo "../vfe-peak-ml/$W8/shots.npz" --n-train 20000 --n-val 4000 --out "../vfe-peak-ml/$W9/p0_pseudo.npz" && micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "../vfe-peak-ml/$W8/shots.npz" --pseudo "../vfe-peak-ml/$W9/p0_pseudo.npz" --jitter 25 --seed 1 --epochs 16 --out "../vfe-peak-ml/$W9/p0_pre_s1_e16" && micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 "../vfe-peak-ml/$W8/shots.npz" --pseudo "../vfe-peak-ml/$W9/p0_pseudo.npz" --jitter 25 --seed 1 --epochs 6 --lr 3e-4 --init "../vfe-peak-ml/$W9/p0_pre_s1_e16/model.pt" --finetune --p0-labels "../vfe-peak-ml/$W8/p0_labels.npz" --anchor "../vfe-peak-ml/$W8/anchor.npz" --out "../vfe-peak-ml/$W9/p0_s1_e16" && micromamba run -n $ENV python -u scripts/ml_retrain.py export "../vfe-peak-ml/$W8/shots.npz" --card "../vfe-peak-ml/$W8/card" --p0 "../vfe-peak-ml/$W9/p0_s1_e16" --anchor "../vfe-peak-ml/$W8/anchor.npz" --pseudo "../vfe-peak-ml/$W9/p0_pseudo.npz" --p0-labels "../vfe-peak-ml/$W8/p0_labels.npz" --version v2.1 --out "../vfe-peak-ml/$W9/peak_model_v2_1_s1e16.json" --fixture "../vfe-peak-ml/$W9/reference_shots_s1e16.npz"
```

### 76. Ship `v2.1`, run 50/50 tests, sync to lxplus, run blind gates & 553-run EOS scoring
```bash
cp -p outputs/real/m9_v2_1/peak_model_v2_1_s1e16.json ../lvr-tester-mlpm/lvr_tester/ml/peak_model.json && cp -p outputs/real/m9_v2_1/reference_shots_s1e16.npz ../lvr-tester-mlpm/tests/fixtures/peak_model/reference_shots.npz && micromamba run -n $ENV pytest -q ../lvr-tester-mlpm/tests/{test_peak_model,test_point_ml,test_ml_validate,test_ml_retrain}.py
REMOTE=/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261124; RDIAG=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics; RW9=/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_1
rsync -a --exclude='.git' --exclude='__pycache__' --exclude='<backups-dir>' -e "ssh -o BatchMode=yes" ../lvr-tester-mlpm/ "<cern-user>@lxplus909.cern.ch:$REMOTE/" && rsync -av -e "ssh -o BatchMode=yes" diagnostics/{score_v20_on_eos.py,audit_v20_blind_lxplus.py} "<cern-user>@lxplus909.cern.ch:$RDIAG/" && rsync -av -e "ssh -o BatchMode=yes" outputs/real/m9_v2_1/peak_model_v2_1_s1e16.json "<cern-user>@lxplus909.cern.ch:$RW9/peak_model_v2_1.json"
# On lxplus909 (LCG_110_cuda): run ml_validate.py on 00933..00936 & 01092..01095, blind short audit on 00876/00882/00905/00920, and score_v20_on_eos.py --model "$RW9/peak_model_v2_1.json" --out "$RW9/eval" --workers 8; then rsync "$RW9/{ml_validate_v2_1_*.json,blind_short_audit.json,eval/}" to outputs/real/m9_v2_1/.
```

### 77. Generate all `v2.1` Part 2 burn-in, relative-shift, and RL-`Vin` physics figures
```bash
micromamba run -n $ENV python diagnostics/plot_v21_relative_and_burnin.py
```

### 78. Compile & visually verify both `v2.1` slide decks (47p two-part + 37p standalone ML) and standalone 17p `v2.1` report
```bash
cd talk/src && pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex && pdflatex -interaction=nonstopmode -halt-on-error -jobname=burnin_and_ml_peak_finding_santanu -output-directory=../outputs burnin_and_improvements_werner_onur.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_slides.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_slides.tex
cd ../../writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_report.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_report.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_1_report.tex
```

### 79. Fine-tune `v2.2-onehump` with one-hump windows included (P0 channel fix), export & closure
```bash
micromamba run -n $ENV python -u diagnostics/train_p0_onehump.py
cd ../lvr-tester-mlpm && micromamba run -n $ENV python -u scripts/ml_retrain.py export "../vfe-peak-ml/outputs/real/m8_v2_0/shots.npz" --card "../vfe-peak-ml/outputs/real/m8_v2_0/card" --p0 "../vfe-peak-ml/outputs/real/m9_v2_1/p0_onehump" --anchor "../vfe-peak-ml/outputs/real/m8_v2_0/anchor.npz" --pseudo "../vfe-peak-ml/outputs/real/m9_v2_1/p0_pseudo.npz" --p0-labels "../vfe-peak-ml/outputs/real/m8_v2_0/p0_labels.npz" --version v2.2-onehump --out "../vfe-peak-ml/outputs/real/m9_v2_1/peak_model_v2_2_onehump.json" --fixture "../vfe-peak-ml/outputs/real/m9_v2_1/reference_shots_v2_2_onehump.npz"
```

### 80. Fresh lxplus clone of Onur's tester (`lvr-tester_20261128`), my 33 changed files on top, tests before and after
```bash
# On lxplus909, in /eos/user/s/<cern-user>/vfe_peak_ml/code:
git clone https://:@gitlab.cern.ch:8443/opotok/lvr-tester.git lvr-tester_20261128 && mkdir -p vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/eval vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate
# On lxplus909 (under LCG_110_cuda), in lvr-tester_20261128; again after the copy below, into logs/pytest_mlpm_overlay.log:
python -m pytest -q -p no:cacheprovider > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/pytest_main_3bbad75.log 2>&1
# On the laptop, in ../lvr-tester-mlpm:
git diff --name-only 3bbad75 > ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt && rsync -a --files-from=../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt -e "ssh -o BatchMode=yes" ./ <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128/
```

### 81. Score every shot of every confirmed A run with v2.2 (`--all-shots`, 820 runs), pull to the laptop
```bash
rsync -av -e "ssh -o BatchMode=yes" diagnostics/score_v20_on_eos.py <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/
# On lxplus909 (under LCG_110_cuda), in /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u diagnostics/score_v20_on_eos.py --repo /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128 --model /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128/lvr_tester/ml/peak_model.json --pairs outputs/real/eos_2026-11-20/burnin/pairs.csv --shifts outputs/real/eos_2026-11-20/burnin/shifts.csv --out outputs/real/m9_v2_2/run_2026-11-28/eval --workers 8 --all-shots > outputs/real/m9_v2_2/run_2026-11-28/logs/score_all_shots.log 2>&1 < /dev/null
# On the laptop:
mkdir -p outputs/real/m9_v2_2/run_2026-11-28/eval && rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/eval/ outputs/real/m9_v2_2/run_2026-11-28/eval/
```

### 82. Release gates with `ml_validate.py`: T2 (`00933..00936`, `01092..01095`), T3 (`00876`, `00882`, `00905`, `00920`), T4 (267 new A runs of 25–27 Nov in 12 chunks)
```bash
# On the laptop: per-day lists of the new A runs (from scratch/2026-11-28_eos_new_runs.tsv, see detail), 4 chunks per day, to EOS
for day in 2026-11-25 2026-11-26 2026-11-27; do awk -F'\t' -v day="$day" 'NR>1 && ($2=="incoming_A" || $2=="burnin_A") { d=$4; gsub(/\x27/,"",d); if (substr(d,1,10)==day) print "<eos-results>/" $1 }' scratch/2026-11-28_eos_new_runs.tsv > scratch/2026-11-28_T4_runs_$day.txt; done
for day in 2026-11-25 2026-11-26 2026-11-27; do split -n l/4 -d --additional-suffix=.txt scratch/2026-11-28_T4_runs_$day.txt scratch/2026-11-28_T4_runs_${day}_part; done
rsync -av -e "ssh -o BatchMode=yes" scratch/2026-11-28_T4_runs_2026-11-2?_part0?.txt <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/
# On lxplus909 (under LCG_110_cuda, OMP/OPENBLAS/MKL_NUM_THREADS=1), in lvr-tester_20261128; one ssh session per call, all side by side;
# the T4 calls with -o ServerAliveInterval=60 -o ServerAliveCountMax=30 (DETAIL Gotchas, KillUserProcesses):
python -u scripts/ml_validate.py <eos-results>/00933_* <eos-results>/00934_* <eos-results>/00935_* <eos-results>/00936_* --model lvr_tester/ml/peak_model.json --report ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/ml_validate_T2_00933-00936.json > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/ml_validate_T2_00933-00936.log 2>&1 < /dev/null
python -u scripts/ml_validate.py <eos-results>/01092_* <eos-results>/01093_* <eos-results>/01094_* <eos-results>/01095_* --model lvr_tester/ml/peak_model.json --report ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/ml_validate_T2_01092-01095.json > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/ml_validate_T2_01092-01095.log 2>&1 < /dev/null
python -u scripts/ml_validate.py <eos-results>/00876_* <eos-results>/00882_* <eos-results>/00905_* <eos-results>/00920_* --model lvr_tester/ml/peak_model.json --report ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/ml_validate_T3_edge.json > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/ml_validate_T3_edge.log 2>&1 < /dev/null
# T4, 12 calls: <day> = 2026-11-25, 2026-11-26, 2026-11-27; <part> = 00, 01, 02, 03
xargs -a ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/2026-11-28_T4_runs_<day>_part<part>.txt -x -n 1000 python -u scripts/ml_validate.py --model lvr_tester/ml/peak_model.json --report ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/ml_validate_T4_<day>_part<part>.json > ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs/ml_validate_T4_<day>_part<part>.log 2>&1 < /dev/null
# On the laptop:
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/logs outputs/real/m9_v2_2/run_2026-11-28/
```

### 83. Figures and tables of `run_2026-11-28`: burn-in, validation suite, discrepancy gallery, test sets (D1–D4)
```bash
micromamba run -n $ENV python diagnostics/plot_v22_relative_and_burnin.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d1_plot_v22_relative_and_burnin.log 2>&1
micromamba run -n $ENV python diagnostics/validate_v22_suite.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d2_validate_v22_suite.log 2>&1
micromamba run -n $ENV python diagnostics/plot_discrepancy_v22.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d3_plot_discrepancy_v22.log 2>&1
micromamba run -n $ENV python diagnostics/plot_v22_test_sets.py --run-dir outputs/real/m9_v2_2/run_2026-11-28 > outputs/real/m9_v2_2/run_2026-11-28/logs/d4_plot_v22_test_sets.log 2>&1
```

### 84. P01/P02 counted only at hump confidence ≥ 0.5: re-score, figures with the cut, no-cut vs cut table (52 rows)
```bash
scp -q -o BatchMode=yes diagnostics/score_v20_on_eos.py <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/diagnostics/
# On lxplus909 (under LCG_110_cuda), in /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml, one ssh session with -o ServerAliveInterval=60 -o ServerAliveCountMax=30:
mkdir -p outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/logs && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u diagnostics/score_v20_on_eos.py --repo /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128 --model /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261128/lvr_tester/ml/peak_model.json --pairs outputs/real/eos_2026-11-20/burnin/pairs.csv --shifts outputs/real/eos_2026-11-20/burnin/shifts.csv --out outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/eval --workers 8 --all-shots --min-hump-confidence 0.5 > outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5/logs/score_all_shots.log 2>&1 < /dev/null
# On the laptop:
run_folder=outputs/real/m9_v2_2/run_2026-11-28_min_hump_confidence_0p5
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/$run_folder/ $run_folder/
micromamba run -n $ENV python diagnostics/plot_v22_relative_and_burnin.py --run-dir $run_folder --min-hump-confidence 0.5 > $run_folder/logs/d1_plot_v22_relative_and_burnin.log 2>&1
micromamba run -n $ENV python diagnostics/plot_discrepancy_v22.py --run-dir $run_folder > $run_folder/logs/d3_plot_discrepancy_v22.log 2>&1
micromamba run -n $ENV python diagnostics/plot_v22_test_sets.py --run-dir $run_folder --validate-dir outputs/real/m9_v2_2/run_2026-11-28/validate --min-hump-confidence 0.5 > $run_folder/logs/d4_plot_v22_test_sets.log 2>&1
micromamba run -n $ENV python diagnostics/compare_min_hump_confidence.py --no-cut-summary outputs/real/m9_v2_2/burnin/v22_summary.csv --cut-summary $run_folder/burnin/v22_summary.csv --output-csv $run_folder/p01_p02_no_cut_vs_cut.csv
rsync -av -e "ssh -o BatchMode=yes" $run_folder/logs/d1_plot_v22_relative_and_burnin.log $run_folder/logs/d4_plot_v22_test_sets.log <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/$run_folder/logs/
```

### 85. Report for Onur and Werner (`writeup/outputs/lvr_peak_ml_v2_2_report.pdf`, 8 pages)
```bash
cd writeup/src && for pass in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_v2_2_report.tex > /dev/null 2>&1; echo "pass $pass exit=$?"; done
```

### 86. Lone pseudo label to P01 (`lvr_tester/ml/train/pseudo.py`), tests, rebuild the pseudo P0 windows (`m10_v2_3`)
```bash
# in ../lvr-tester-mlpm, before and after the edit:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ml_retrain.py
micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo ../vfe-peak-ml/outputs/real/m8_v2_0/shots.npz --n-train 20000 --n-val 4000 --seed 0 --out ../vfe-peak-ml/outputs/real/m10_v2_3/p0_pseudo.npz > ../vfe-peak-ml/outputs/real/m10_v2_3/logs/pseudo.log 2>&1
```

### 87. Train and export `v2.3-lonehump` (seed 1) and the control on the old windows
```bash
# in ../lvr-tester-mlpm; m8=../vfe-peak-ml/outputs/real/m8_v2_0 m10=../vfe-peak-ml/outputs/real/m10_v2_3
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed 1 --epochs 16 --out $m10/p0_pre_s1_e16 > $m10/logs/b1_train_p0_pre.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed 1 --epochs 6 --lr 3e-4 --init $m10/p0_pre_s1_e16/model.pt --finetune --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz --out $m10/p0_s1_e16 > $m10/logs/b2_train_p0_finetune.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $m10/p0_s1_e16 --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz --version v2.3-lonehump --out $m10/peak_model_v2_3_lonehump.json --fixture $m10/reference_shots_v2_3_lonehump.npz > $m10/logs/b3_export.log 2>&1
# control: the same three with --pseudo ../vfe-peak-ml/outputs/real/m9_v2_1/p0_pseudo.npz, out $m10/control_oldpseudo/, --version v2.3-control-oldpseudo (logs b4-b6)
```

### 88. `--shots-csv` in `ml_validate.py`, tests; T1 validation of v2.3 and the control
```bash
# in ../lvr-tester-mlpm:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_ml_validate.py
# in vfe-peak-ml:
micromamba run -n $ENV python -u diagnostics/validate_v23_candidate.py > outputs/real/m10_v2_3/logs/c1_validate_v23_candidate.log 2>&1
```

### 89. Seeds 2 and 3 of v2.3 and the control, export, T1 validation with seeds
```bash
# in ../lvr-tester-mlpm; m8, m10 as step 87; old_pseudo=../vfe-peak-ml/outputs/real/m9_v2_1/p0_pseudo.npz
for seed in 2 3; do for variant in lonehump control; do pseudo_file=$m10/p0_pseudo.npz; [ $variant = control ] && pseudo_file=$old_pseudo; out_dir=$m10/seeds/${variant}_s$seed; micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $pseudo_file --jitter 25 --seed $seed --epochs 16 --out $out_dir/p0_pre > $m10/logs/d_seed_${variant}_s${seed}_pre.log 2>&1 && micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $pseudo_file --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init $out_dir/p0_pre/model.pt --finetune --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz --out $out_dir/p0_ft > $m10/logs/d_seed_${variant}_s${seed}_ft.log 2>&1; done; done
# export each seed as step 87 (--p0 $m10/seeds/<variant>_s<seed>/p0_ft, --version v2.3-lonehump-s<seed> | v2.3-control-oldpseudo-s<seed>)
# in vfe-peak-ml:
micromamba run -n $ENV python -u diagnostics/validate_v23_candidate.py --with-seeds > outputs/real/m10_v2_3/logs/c2_validate_v23_seeds.log 2>&1
```

### 90. lxplus: copy `lvr-tester_20261128` to `lvr-tester_20261130`, my 33 files and the v2.3 JSON, md5, tests
```bash
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code && test ! -e lvr-tester_20261130 && cp -a lvr-tester_20261128 lvr-tester_20261130 && mkdir -p vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/logs'
# in ../lvr-tester-mlpm:
xargs -a ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt md5sum > ../vfe-peak-ml/scratch/2026-12-01_md5_local.txt
rsync -av --files-from=../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt -e "ssh -o BatchMode=yes" ./ <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261130/
rsync -av -e "ssh -o BatchMode=yes" ../vfe-peak-ml/outputs/real/m10_v2_3/peak_model_v2_3_lonehump.json <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m10_v2_3/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261130 && md5sum $(cat)' < ../vfe-peak-ml/scratch/2026-11-28_mlpm_files.txt > ../vfe-peak-ml/scratch/2026-12-01_md5_remote.txt
diff ../vfe-peak-ml/scratch/2026-12-01_md5_local.txt ../vfe-peak-ml/scratch/2026-12-01_md5_remote.txt && echo "all 33 match"
# On lxplus909 (under LCG_110_cuda), in lvr-tester_20261130:
python -m pytest -q -p no:cacheprovider tests/test_ml_validate.py tests/test_ml_retrain.py tests/test_peak_model.py > ../vfe-peak-ml/scratch/2026-12-01_pytest_eos_copy.log 2>&1
```

### 91. Release gates T2–T4 with v2.3 and per-shot tables (`run_2026-12-01`), pull, compare with v2.2
```bash
# On lxplus909 (LCG_110_cuda, OMP/OPENBLAS/MKL_NUM_THREADS=1), in lvr-tester_20261130; one ssh session per call, side by side,
# with -o ServerAliveInterval=60 -o ServerAliveCountMax=30; T2/T3: the run globs of step 82 with the same --model/--report/--shots-csv pattern
xargs -a ../vfe-peak-ml/outputs/real/m9_v2_2/run_2026-11-28/validate/2026-11-28_T4_runs_<day>_part<part>.txt -x -n 1000 python -u scripts/ml_validate.py --model ../vfe-peak-ml/outputs/real/m10_v2_3/peak_model_v2_3_lonehump.json --report ../vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate/ml_validate_T4_<day>_part<part>.json --shots-csv ../vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate/shots_T4_<day>_part<part>.csv > ../vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/logs/ml_validate_T4_<day>_part<part>.log 2>&1 < /dev/null
# On the laptop (after an exit 255: DETAIL Gotchas):
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/validate/ outputs/real/m10_v2_3/run_2026-12-01/validate/
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/outputs/real/m10_v2_3/run_2026-12-01/logs/ outputs/real/m10_v2_3/run_2026-12-01/logs/
micromamba run -n $ENV python scratch/2026-12-01_compare_gate_reports.py
```

### 92. Eye check on 60 T4 shots (blind picks, then overlay and score); lone P02 count on T4
```bash
micromamba run -n $ENV python diagnostics/select_t4_eye_shots.py
rsync -a --files-from=outputs/real/m10_v2_3/run_2026-12-01/eye/eye_trc_files.txt -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-01/results/
micromamba run -n $ENV python diagnostics/plot_t4_eye_sheets.py
# picks by eye on eye/blind_sheet_01..10.png into eye/my_picks.csv
micromamba run -n $ENV python diagnostics/count_lone_p02_t4.py 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/e1_count_lone_p02_t4.log
micromamba run -n $ENV python diagnostics/plot_t4_eye_sheets.py --overlay
micromamba run -n $ENV python diagnostics/score_t4_eye_check.py 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/e2_score_t4_eye_check.log
```

### 93. Report: v2.3 vs. the stock finder on T4 (`writeup/outputs/lvr_peak_ml_t4_vs_finder_report.pdf`, 17 pages)
```bash
micromamba run -n $ENV python writeup/make_t4_vs_finder_report.py --model v2.3 --stage rank 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/f1_report_rank.log
rsync -a --files-from=outputs/real/m10_v2_3/run_2026-12-01/report/examples_trc_files.txt -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-01/results/
micromamba run -n $ENV python writeup/make_t4_vs_finder_report.py --model v2.3 --stage figures 2>&1 | tee outputs/real/m10_v2_3/run_2026-12-01/logs/f2_report_figures.log
cd writeup/src && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_t4_vs_finder_report.tex > ../outputs/t4_vs_finder_pass1.log
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../outputs lvr_peak_ml_t4_vs_finder_report.tex > ../outputs/t4_vs_finder_pass2.log
```

### 94. Hump-state read-out in the tester (`peak_model.hump_state`: P01/P02 or merged), `export --hump-state`, tests
```bash
# in ../lvr-tester-mlpm:
micromamba run -n $ENV python -m pytest -q -p no:cacheprovider tests/test_peak_model.py tests/test_ml_validate.py tests/test_ml_retrain.py > ../vfe-peak-ml/scratch/2026-12-01_pytest_hump_state.log 2>&1
```

### 95. Export `v2.4-merged` (v2.3's networks plus the `hump_state` block)
```bash
# in ../lvr-tester-mlpm; m8, m10 as step 87; m11=../vfe-peak-ml/outputs/real/m11_v2_4
mkdir -p $m11/logs
micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $m10/p0_s1_e16 --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz --version v2.4-merged --hump-state --out $m11/peak_model_v2_4_merged.json > $m11/logs/a1_export_v24.log 2>&1
```

### 96. Evaluation of v2.4 against v2.3: T1, the 144 eye picks of the P0 study, the 60 T4 eye-check picks
```bash
micromamba run -n $ENV python -u diagnostics/validate_v24_hump_state.py > outputs/real/m11_v2_4/logs/a2_validate_v24.log 2>&1
```

### 97. Why 25 two-hump T1 labels lose a hump under v2.4 without a review flag
```bash
micromamba run -n $ENV python -u diagnostics/diagnose_v24_silent_losses.py > outputs/real/m11_v2_4/logs/a3_diagnose_v24_silent_losses.log 2>&1
```

### 98. The merged hump on the plot panel and in `ml/ml_peaks.csv`; smoke run on real T4 shots
```bash
# in ../lvr-tester-mlpm:
micromamba run -n $ENV python -m pytest -q -rs -p no:cacheprovider tests/test_live.py tests/test_point_ml.py tests/test_plot_panel.py tests/test_ml_validate.py tests/test_peak_model.py tests/test_ml_retrain.py > ../vfe-peak-ml/scratch/2026-12-01_pytest_merged_hump_display.log 2>&1
# in vfe-peak-ml:
micromamba run -n $ENV python -u diagnostics/smoke_v24_merged_hump_display.py > outputs/real/m11_v2_4/logs/a4_smoke_v24_merged_hump_display.log 2>&1
```

### 99. `background_input` for the P0 input (`cr_median`, `fitted_subtracted`, `fitted_extra_channel`), tests
```bash
# in ../lvr-tester-mlpm:
micromamba run -n $ENV python -m pytest -q -rs -p no:cacheprovider tests/test_live.py tests/test_point_ml.py tests/test_plot_panel.py tests/test_ml_validate.py tests/test_peak_model.py tests/test_ml_retrain.py > ../vfe-peak-ml/scratch/2026-12-01_pytest_background_input.log 2>&1
```

### 100. lxplus: copy `lvr-tester_20261130` to `lvr-tester_20261201`, 35 files and the training data, md5, tests (T4 trainings stopped: DETAIL)
```bash
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code && test ! -e lvr-tester_20261201 && cp -a lvr-tester_20261130 lvr-tester_20261201 && mkdir -p vfe-peak-ml/outputs/real/m12_background_input/logs'
# in ../lvr-tester-mlpm:
xargs -a ../vfe-peak-ml/scratch/2026-12-01_mlpm_files.txt md5sum > ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_local.txt
rsync -av --files-from=../vfe-peak-ml/scratch/2026-12-01_mlpm_files.txt -e "ssh -o BatchMode=yes" ./ <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261201/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261201 && md5sum $(cat)' < ../vfe-peak-ml/scratch/2026-12-01_mlpm_files.txt > ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_remote.txt
diff ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_local.txt ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_remote.txt && echo "all 35 match"
# in vfe-peak-ml:
xargs -a scratch/2026-12-01_retest_data_files.txt md5sum > scratch/2026-12-01_md5_retest_data_local.txt
rsync -av --ignore-existing --files-from=scratch/2026-12-01_retest_data_files.txt -e "ssh -o BatchMode=yes" ./ <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml && md5sum $(cat)' < scratch/2026-12-01_retest_data_files.txt > scratch/2026-12-01_md5_retest_data_remote.txt
diff scratch/2026-12-01_md5_retest_data_local.txt scratch/2026-12-01_md5_retest_data_remote.txt && echo "all 9 match"
# On lxplus-gpu (under LCG_110_cuda), in lvr-tester_20261201:
python -m pytest -q -p no:cacheprovider tests/test_ml_validate.py tests/test_ml_retrain.py tests/test_peak_model.py > ../vfe-peak-ml/scratch/2026-12-01_pytest_eos_retest.log 2>&1
```

### 101. Three inputs × seeds 1–3 on the laptop (v2.3's recipe), each exported with the v2.4 read-out
```bash
# in ../lvr-tester-mlpm; m8, m10 as step 87; m12=../vfe-peak-ml/outputs/real/m12_background_input; one loop, side effects in $m12
mkdir -p $m12/logs
for background_input in cr_median fitted_subtracted fitted_extra_channel; do for seed in 1 2 3; do run=$m12/${background_input}_s${seed}
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed $seed --epochs 16 --background-input $background_input --out $run/p0_pre > $m12/logs/${background_input}_s${seed}_pre.log 2>&1 || break 2
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init $run/p0_pre/model.pt --finetune --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz --background-input $background_input --out $run/p0_ft > $m12/logs/${background_input}_s${seed}_ft.log 2>&1 || break 2
done; done > ../vfe-peak-ml/scratch/2026-12-01_laptop_train.log 2>&1
for background_input in cr_median fitted_subtracted fitted_extra_channel; do for seed in 1 2 3; do run=$m12/${background_input}_s${seed}
  micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $run/p0_ft --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz --version retest-${background_input}-s${seed} --out $run/peak_model.json --hump-state > $m12/logs/${background_input}_s${seed}_export.log 2>&1 || break 2
done; done
```

### 102. Scoring: 12 models through the v2.4 read-out, win rule fixed before training (no input beats `cr_median`)
```bash
micromamba run -n $ENV python -u diagnostics/score_background_input_retest.py > scratch/2026-12-01_score_background_input_retest.log 2>&1
```

### 103. The label rule's fitted background on the 9 shots with P01 on the 15.0 ms bump
```bash
micromamba run -n $ENV python -u diagnostics/plot_label_background_on_bump_shots.py
```

### 104. The background pulses: RC fall? Slip before P0? (9 bump shots, 5 one-hump controls)
```bash
micromamba run -n $ENV python -u diagnostics/test_background_pulses_rc.py
```

### 105. Clock test on every T1 label (P01 stays at a fixed scope time: converter C, labels stand)
```bash
micromamba run -n $ENV python -u diagnostics/test_hump_clock_lock.py > scratch/2026-12-01_hump_clock_lock.log 2>&1
```

### 106. Self-contained P0-model study figures, TikZ diagrams, 12-page LaTeX report, and 16-slide Beamer talk
```bash
micromamba run -n $ENV python -u writeup/make_p0_model_figures.py
mkdir -p scratch/tikz_build writeup/outputs talk/outputs
for diag in p0_model_window_channels p0_model_readout_decision; do
  pdflatex -interaction=nonstopmode -output-directory=scratch/tikz_build writeup/src/diagrams/${diag}.tex
  pdftoppm -png -r 300 -singlefile scratch/tikz_build/${diag}.pdf writeup/plots/${diag}
  cp writeup/plots/${diag}.png talk/plots/${diag}.png
done
pdflatex -interaction=nonstopmode -output-directory=writeup/outputs writeup/src/p0_model_report.tex
pdflatex -interaction=nonstopmode -output-directory=writeup/outputs writeup/src/p0_model_report.tex
pdflatex -interaction=nonstopmode -output-directory=talk/outputs talk/src/p0_model_slides.tex
pdflatex -interaction=nonstopmode -output-directory=talk/outputs talk/src/p0_model_slides.tex
micromamba run -n $ENV python -u scratch/verify_p0_study_numbers.py
```

### 107. Google Doc (Tab 1, 14 sections) and Google Slides (17 slides) with 15.0 ms P01 clock-lock update
```bash
gdocs mutate import-md scratch/p0_model_report_gdoc.md --update 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --auto-fit-tables
gslides mutate batch 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo -f scratch/p0_model_slides_batch.json --json
gslides mutate batch 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo -f scratch/gslides_sec14_batch.json --json > scratch/gslides_sec14_res.json
gslides mutate insert-image-from-file 1ag468ZSz-IxeugVCFx4ZSWEMRLUaM4BMTuB3346MEGo --slide slide_1796138812776526584_0 --file scratch/2026-12-01_hump_clock_lock.png --x 326 --y 52 --width 376 --height 326
gdocs mutate batch 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 -f scratch/gdoc_sec14_batch.json
gdocs mutate insert-image-from-file 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 scratch/2026-12-01_hump_clock_lock.png --after "Labelled hump time against A1's edge time"
```

### 108. 1% random unseen-shot audit (`n = 24`, `Vin` overlay) in Google Doc Tab 1 Section 13
```bash
micromamba run -n $ENV python -u scratch/make_gdoc_random_waveforms.py
# Replace Tab 1 Section 13 Figures 8-11 in place with gdocs mutate replace-image-safe (DETAIL).
```

### 109. 10% random unseen-shot multi-model audit (`n = 240`, 40 figures with `Vin` overlay) in Google Doc Tab 2
```bash
micromamba run -n $ENV python -u scratch/make_gdoc_random_10pct_waveforms.py
gdocs mutate create-tab 1B4kiszSeVJCEgZ-uVWE8j32jISC4ntREFed-50KERE8 --title "10% Random Waveform Audit" --index 1 --json > scratch/gdoc_tab2_created.json
micromamba run -n $ENV python -u scratch/upload_tab2_random_10pct.py
```

### 110. T4 runs and two T1 check runs copied from EOS; today's code gives back m8 (labels, anchor, dataset)
```bash
# in vfe-peak-ml; then in ../lvr-tester-mlpm with m8 as step 87 and check=../vfe-peak-ml/scratch/2026-12-02_m8_reproduced
cat scratch/2026-11-28_T4_runs_2026-11-2{5,6,7}.txt | xargs -n1 basename > scratch/2026-12-02_T4_run_folders.txt
rsync -a -r --files-from=scratch/2026-12-02_T4_run_folders.txt --include='*/' --include='*.yaml' --include='C1--*.trc' --include='C4--*.trc' --exclude='*' -e "ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=30" <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-02_t4/results/ > scratch/2026-12-02_T4_rsync.log 2>&1
rsync -a -r --files-from=scratch/2026-12-02_T1_check_runs.txt --include='*/' --include='*.yaml' --include='C1--*.trc' --include='C4--*.trc' --exclude='*' -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-02_t1_check/results/
rsync -a -e "ssh -o BatchMode=yes" <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv data/review_2026-11-15/
micromamba run -n $ENV python -u scripts/ml_retrain.py dataset $(sed 's#^#../vfe-peak-ml/data/eos_2026-12-02_t1_check/results/#' ../vfe-peak-ml/scratch/2026-12-02_T1_check_runs.txt) --out $check/t1_check_shots.npz --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --workers 8 --seed 0 > $check/dataset.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py p0-labels $m8/shots.npz --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --out $check/m8_p0_labels_again.npz > $check/p0_labels.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py anchor $m8/shots.npz --card $m8/card --out $check/m8_anchor_again.npz > $check/anchor.log 2>&1
micromamba run -n $ENV python diagnostics/check_m8_reproduced.py > scratch/2026-12-02_m8_reproduced/check.log 2>&1   # in vfe-peak-ml
```

### 111. The T4 runs alone through dataset, p0-labels and anchor; merged with m8 without a new run split
```bash
# in ../lvr-tester-mlpm; m14=../vfe-peak-ml/outputs/real/m14_all_runs
mkdir -p $m14/logs
micromamba run -n $ENV python -u scripts/ml_retrain.py dataset ../vfe-peak-ml/data/eos_2026-12-02_t4/results/* --out $m14/t4_shots.npz --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --workers 8 --seed 0 > $m14/logs/t4_dataset.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py p0-labels $m14/t4_shots.npz --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --out $m14/t4_p0_labels.npz > $m14/logs/t4_p0_labels.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py anchor $m14/t4_shots.npz --card $m8/card --out $m14/t4_anchor.npz > $m14/logs/t4_anchor.log 2>&1
micromamba run -n $ENV python -u diagnostics/merge_all_runs_dataset.py > outputs/real/m14_all_runs/logs/merge.log 2>&1   # in vfe-peak-ml
```

### 112. Pseudo windows on the merged set; seeds 1–3 trained and exported with step 101's recipe
```bash
# in ../lvr-tester-mlpm; m8 as step 87, m14 as step 111; one block, side effects in $m14 (DETAIL has the echo lines)
{
micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo $m14/shots.npz --n-train 20000 --n-val 4000 --seed 0 --out $m14/p0_pseudo.npz > $m14/logs/pseudo.log 2>&1 || exit 1
for seed in 1 2 3; do run=$m14/all_runs_s${seed}
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m14/shots.npz --pseudo $m14/p0_pseudo.npz --jitter 25 --seed $seed --epochs 16 --background-input cr_median --out $run/p0_pre > $m14/logs/all_runs_s${seed}_pre.log 2>&1 || break
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m14/shots.npz --pseudo $m14/p0_pseudo.npz --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init $run/p0_pre/model.pt --finetune --p0-labels $m14/p0_labels.npz --anchor $m14/anchor.npz --background-input cr_median --out $run/p0_ft > $m14/logs/all_runs_s${seed}_ft.log 2>&1 || break
  micromamba run -n $ENV python -u scripts/ml_retrain.py export $m14/shots.npz --card $m8/card --p0 $run/p0_ft --anchor $m14/anchor.npz --pseudo $m14/p0_pseudo.npz --p0-labels $m14/p0_labels.npz --version all-runs-s${seed} --out $run/peak_model.json --hump-state > $m14/logs/all_runs_s${seed}_export.log 2>&1 || break
done
} > ../vfe-peak-ml/scratch/2026-12-02_laptop_train_all_runs.log 2>&1
```

### 113. Scoring: the all-runs seeds against step 101's cr_median seeds, win rule fixed before training (does not win)
```bash
micromamba run -n $ENV python -u diagnostics/score_all_runs_network.py > scratch/2026-12-02_score_all_runs_network.log 2>&1
```

### 114. `all_inputs`: the six-channel P0 input in the tester, with its tests
```bash
micromamba run -n $ENV python -m pytest -q ../lvr-tester-mlpm/tests/test_peak_model.py ../lvr-tester-mlpm/tests/test_ml_retrain.py > scratch/2026-12-02_six_channel_tests.log 2>&1
```

### 115. Dip-fraction study of the flat P0 humps (no dip rule)
```bash
micromamba run -n $ENV python -u diagnostics/dip_fraction_study.py > scratch/2026-12-02_dip_fraction_study.log 2>&1
```
