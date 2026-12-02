# VFE-board QC peak finding (ML) — Runbook (detail), steps 110–113: one P0 network trained on all runs so far

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-02. My request of the day: one new network that learns from all the runs so far, in place of an
ensemble of the networks I have. The fifteen networks scored so far (step 102, and the ripple-shape retest of
2026-12-02, not yet in this runbook) all learned from the same 466 T1 training runs. Here the P0 network of today's
input (cr_median) is retrained with step 101's recipe on those runs plus the T4 runs of 25–27 Nov; the 117 T1
validation runs and the runs of the T4 eye-check shots stay out to judge it. I delegated the decisions (no grill);
they are listed in the design file. Step 110 copies the data and checks that today's code gives back m8; step 111
builds the T4 runs and merges them with m8 without redrawing the run split; step 112 trains and exports seeds 1–3;
step 113 scores them with step 102's rule, fixed before training. Nothing is shipped or committed. Paths:
`m8=outputs/real/m8_v2_0`, `m14=outputs/real/m14_all_runs`; tester commands run in `../lvr-tester-mlpm`. Design:
`workflow/pseudocode/2026-12-02_all_runs_network.md` (drafted, not hand-written).

### 110. T4 runs and two T1 check runs copied from EOS; today's code gives back m8 (labels, anchor, dataset)

**Known-good command:** in vfe-peak-ml, then in `../lvr-tester-mlpm` (`check=../vfe-peak-ml/scratch/2026-12-02_m8_reproduced`):
```bash
cat scratch/2026-11-28_T4_runs_2026-11-2{5,6,7}.txt | xargs -n1 basename > scratch/2026-12-02_T4_run_folders.txt
rsync -a -r --files-from=scratch/2026-12-02_T4_run_folders.txt \
  --include='*/' --include='*.yaml' --include='C1--*.trc' --include='C4--*.trc' --exclude='*' \
  -e "ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=30" \
  <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-02_t4/results/ \
  > scratch/2026-12-02_T4_rsync.log 2>&1
rsync -a -r --files-from=scratch/2026-12-02_T1_check_runs.txt \
  --include='*/' --include='*.yaml' --include='C1--*.trc' --include='C4--*.trc' --exclude='*' -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:/eos/project/e/ebsm36/LVRv5/lvr-tester/results/ data/eos_2026-12-02_t1_check/results/
rsync -a -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/data/review_2026-11-15/corrections.csv \
  data/review_2026-11-15/
# in ../lvr-tester-mlpm:
micromamba run -n $ENV python -u scripts/ml_retrain.py dataset \
  $(sed 's#^#../vfe-peak-ml/data/eos_2026-12-02_t1_check/results/#' ../vfe-peak-ml/scratch/2026-12-02_T1_check_runs.txt) \
  --out $check/t1_check_shots.npz --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --workers 8 --seed 0 \
  > $check/dataset.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py p0-labels $m8/shots.npz \
  --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --out $check/m8_p0_labels_again.npz > $check/p0_labels.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py anchor $m8/shots.npz --card $m8/card \
  --out $check/m8_anchor_again.npz > $check/anchor.log 2>&1
# in vfe-peak-ml:
micromamba run -n $ENV python diagnostics/check_m8_reproduced.py > scratch/2026-12-02_m8_reproduced/check.log 2>&1
```

**What it does:** the T4 run list of step 82 (267 A-card runs of 25–27 Nov) gives the run folders; only each run's
YAML and its C1 (Vin) and C4 (current) traces are copied, the files `shots.build` reads (`shots.py:50-66`). The two
check runs are the first training run and the first validation run of m8 among the runs that the v2.0 build put
through `shots.build` (00937–01091, `diagnostics/build_v20_dataset_lxplus.py:53-62`): 00937 (train) and 00941 (val).
m8's labels and anchor were made on lxplus on 2026-11-24 with `p0-labels ... --labels .../corrections.csv` (0
corrections applied) and `anchor ... --card m8_v2_0/card`; their `.meta` files and logs are copied to
`scratch/2026-12-02_m8_provenance/`. `diagnostics/check_m8_reproduced.py` (new) compares: G1 every label array; G2
the A1 bins and the offset; G3 every key but the split of the 40 rebuilt shots, matched by run and trace name.

**Expect (observed 2026-12-02):** T4 copy `rsync exit code 0`, 267 run folders, 5,340 C4 and 5,340 C1 traces, 267
YAMLs, 5.1 GB (one run's traces are 20 MB); check runs 20 shots and 20 MB each. `p0-labels` census as m8's
(11,704 windows; one 2,545, two 8,976, none 27, two+shoulder 136, one+shoulder 20; 0 corrections); `anchor` offset
1.1477927377204953 ms as m8's. Comparison: G1 all five label arrays equal on 11,704 shots; G2 largest A1-bin
difference 0, offset difference 0; G3 40 rebuilt shots, 40 in m8, all 17 keys equal;
`[check] G1 labels PASS, G2 anchor PASS, G3 dataset PASS`. Today's code builds, labels and anchors shots as m8's were.

### 111. The T4 runs alone through dataset, p0-labels and anchor; merged with m8 without a new run split

**Known-good command:** in `../lvr-tester-mlpm`, then in vfe-peak-ml:
```bash
mkdir -p $m14/logs
micromamba run -n $ENV python -u scripts/ml_retrain.py dataset ../vfe-peak-ml/data/eos_2026-12-02_t4/results/* \
  --out $m14/t4_shots.npz --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --workers 8 --seed 0 \
  > $m14/logs/t4_dataset.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py p0-labels $m14/t4_shots.npz \
  --labels ../vfe-peak-ml/data/review_2026-11-15/corrections.csv --out $m14/t4_p0_labels.npz > $m14/logs/t4_p0_labels.log 2>&1
micromamba run -n $ENV python -u scripts/ml_retrain.py anchor $m14/t4_shots.npz --card $m8/card \
  --out $m14/t4_anchor.npz > $m14/logs/t4_anchor.log 2>&1
# in vfe-peak-ml (custom step, standing in for a dataset rebuild):
micromamba run -n $ENV python -u diagnostics/merge_all_runs_dataset.py > outputs/real/m14_all_runs/logs/merge.log 2>&1
```

**What it does:** the three stock steps run on the T4 runs alone. `diagnostics/merge_all_runs_dataset.py` (new) puts
m8's rows first, unchanged (their train / val split included), then the T4 rows: runs holding a T4 eye-check shot
(`outputs/real/m10_v2_3/run_2026-12-01/eye/eye_shots.csv`) are dropped, runs with a dropped shot keep "hard" (not
trained on, as `shots.split_runs` does), every other T4 run goes to "train". Labels and A1 bins follow the same
rows; the offset stays m8's, so the P0 window stays v2.4's (the scoring requires it,
`diagnostics/score_background_input_retest.py:73-87`). It checks that the first 11,704 rows of every merged array are
m8's, bit for bit, and refuses to overwrite.

**Expect (observed 2026-12-02):** T4 dataset: 267 runs given, 0 skipped (not 4 peaks), 5,340 shots analysed, 5,307
kept (33 dropped, "3 card peaks"; one run lost every shot, two keep "hard"), T4's own split 211 / 53 / 2 runs,
0 card labels corrected. T4 labels: 5,307 windows; two 3,871, one 1,360, none 20, two+shoulder 52, one+shoulder 4;
0 corrections. T4 anchor: own offset 1.1355629757 ms (not used; m8's 1.1477927377 ms is kept), own A1 within
0.02 ms of the finder's 0.930. Merge: 50 eye-check runs, all 50 in T4, dropped with 1,000 shots; the first 11,704
rows are m8's bit for bit; T4 kept 4,307 shots (train 4,280 in 214 runs, hard 27 in 2 runs); merged 16,011 shots:
train 13,592 (680 runs), val 2,392 (117 runs), hard 27 (2 runs). The training set grows from 9,312 shots in 466
runs to 13,592 shots in 680 runs.

### 112. Pseudo windows on the merged set; seeds 1–3 trained and exported with step 101's recipe

**Known-good command:** in `../lvr-tester-mlpm`, one block, side effects in `$m14`:
```bash
{
echo "$(date +%T) pseudo windows"
micromamba run -n $ENV python -u scripts/ml_retrain.py pseudo $m14/shots.npz --n-train 20000 --n-val 4000 \
  --seed 0 --out $m14/p0_pseudo.npz > $m14/logs/pseudo.log 2>&1 || { echo "pseudo FAILED"; exit 1; }
for seed in 1 2 3; do run=$m14/all_runs_s${seed}
  echo "$(date +%T) seed ${seed}: pre-training"
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m14/shots.npz --pseudo $m14/p0_pseudo.npz \
    --jitter 25 --seed $seed --epochs 16 --background-input cr_median --out $run/p0_pre \
    > $m14/logs/all_runs_s${seed}_pre.log 2>&1 || { echo "seed ${seed} pre-training FAILED"; break; }
  echo "$(date +%T) seed ${seed}: fine-tuning"
  micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m14/shots.npz --pseudo $m14/p0_pseudo.npz \
    --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init $run/p0_pre/model.pt --finetune \
    --p0-labels $m14/p0_labels.npz --anchor $m14/anchor.npz --background-input cr_median --out $run/p0_ft \
    > $m14/logs/all_runs_s${seed}_ft.log 2>&1 || { echo "seed ${seed} fine-tuning FAILED"; break; }
  echo "$(date +%T) seed ${seed}: export"
  micromamba run -n $ENV python -u scripts/ml_retrain.py export $m14/shots.npz --card $m8/card --p0 $run/p0_ft \
    --anchor $m14/anchor.npz --pseudo $m14/p0_pseudo.npz --p0-labels $m14/p0_labels.npz \
    --version all-runs-s${seed} --out $run/peak_model.json --hump-state \
    > $m14/logs/all_runs_s${seed}_export.log 2>&1 || { echo "seed ${seed} export FAILED"; break; }
done
echo "$(date +%T) done"
} > ../vfe-peak-ml/scratch/2026-12-02_laptop_train_all_runs.log 2>&1
```

**What it does:** the pseudo windows are rebuilt from the merged shots with m10's settings, so the T4 training runs
are donors too; pre-training and fine-tuning use step 101's flags for today's input; the export uses m8's card
network and the merged anchor (m8's offset) and adds the v2.4 read-out.

**Expect (observed 2026-12-02):** donor pool 12,534 train / 2,177 val (m10: 8,587 / 2,177); pseudo label states
train resolved 20,881, merged 5,032, shoulder 6,348, hidden 3,198, absent 4,541, val as m10's (4,225 / 1,008 /
1,217 / 657 / 893); `P0 net (in_ch=4): train 20000 (real 0) | pseudo val 4000 on cuda` (RTX 4070 laptop); loop
04:32:08 to 04:42:16, per seed pre-training 83 s, fine-tuning 54 s, export 54 s. Fine-tuning, `val runs vs p0
labels` within 0.02 ms (4,210 labels), seeds 1 / 2 / 3: 95.82 / 96.01 / 94.96 % (step 101's cr_median: 94.75 /
95.08 / 94.42 %); pseudo val within 0.02 ms 67.89 / 70.41 / 67.00 %. Exports: 82 tensors, 1,969,702 parameters,
10.5 MB, sha256 `4766717e15b24076..` / `74f98dcdf11cdd9a..` / `c89fff99d411a2d3..`; every closure
`{"n_shots": 2392, … "pass": true} 0 shots differ`, worst answer difference 3.07e-5 bins.

### 113. Scoring: the all-runs seeds against step 101's cr_median seeds, win rule fixed before training (does not win)

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/score_all_runs_network.py > scratch/2026-12-02_score_all_runs_network.log 2>&1
```

**What it does:** `diagnostics/score_all_runs_network.py` (new) runs step 102's scoring (imported from
`diagnostics/score_background_input_retest.py`) on seven models: v2.3 seed 1 (= v2.4) for the self-check, step 101's
cr_median seeds 1–3 as the baseline, the all-runs seeds 1–3; the same check of card network, P0 window and read-out;
the T1 time per shot of each model. Win rule as step 102's, fixed before training: on seed means against the
cr_median seeds, (A) better by more than max(cr_median spread, 2 picks = 1.56 points), (B) better by more than the
cr_median spread, (C) worse by no more than the cr_median spread.

**Expect (observed 2026-12-02):** `7 models: same card net, P0 window and hump_state block`; 558 one-hump and 1,826
two-hump T1 labels; self-check `ok` four times (92.97 / 92.44 / 5.02 / 69.05 %); step-102 closure largest difference
0; T1 11.0–11.6 ms per shot for every model. Mean (spread) over seeds 1–3, %:

| network | (A) eye picks exact | (B) two-hump called two | (C) one-hump called two | T4 sure exact |
|---|---|---|---|---|
| cr_median (T1 training runs) | 91.15 (1.56) | 91.71 (0.99) | 4.30 (0.54) | 68.25 (7.14) |
| all runs (T1 + T4 training runs) | 89.58 (1.56) | 92.79 (1.20) | 3.23 (2.33) | 69.05 (0.00) |

Per seed, all runs: A 90.62 / 89.06 / 89.06, B 92.94 / 93.32 / 92.11, C 3.41 / 1.97 / 4.30, T4 69.05 each. Verdict:
`all_runs vs cr_median: A_eye_exact -1.56, B_twohump_two_at_labels_ALL +1.08, C_onehump_called_two_ALL -1.08
points; rules {'A': False, 'B': True, 'C': True}; does not win`. B is higher at every voltage (9 V 93.10 vs 91.92 %,
10 V 83.13 vs 81.58 %, 11 V 95.73 vs 94.71 %, 12 V 95.56 vs 94.79 %); C is lower at 10 V (2.86 vs 5.35 %) and 11 V
(2.28 vs 2.74 %), equal at 9 V (2.31 %) and higher at 12 V (7.31 vs 5.94 %). The all-runs seeds match two fewer clear
eye picks on average (114.7 against 116.7 of 128); which picks they lose is not checked. Today's network stays.
Outputs: `m14/score_summary.json`, `m14/score_per_model.csv`.
