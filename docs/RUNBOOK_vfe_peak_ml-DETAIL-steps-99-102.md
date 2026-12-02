# VFE-board QC peak finding (ML) — Runbook (detail), steps 99–102: background-subtracted P0 input, retested

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, conventions, gotchas, changelog.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Work of 2026-12-01. My question of the day: would subtracting the background help the P0 network find P01 and P02?
The network's current channel is the current minus one median of the quiet stretch 4.4–2.4 ms before A1's edge
(bins 260–459), in 0.5 A units, clipped to −1…4. The rule labels and the v2.4 read-out use a fitted background
instead: a line plus one folded ripple period at 10–12 V, a constant plus a falling exponential at 9 V, fitted on
the same bins and carried over the window (`lvr_tester/ml/train/p0_window.py:110-137`). A test with a one-channel
network (2026-11-21) found the subtracted input 5.5 points worse on the eye picks
(`talk/src/lvr_peak_ml_v1_2_slides.tex:153-161`); today's network also sees three Vin channels, so I retested.
Step 99 adds a `background_input` setting to the tester (default: today's input, unchanged); step 100 prepares
lxplus and stops the T4 trainings, which ran 30–50× slower than the laptop; step 101 trains three inputs × seeds 1–3
on the laptop and exports each with the v2.4 read-out; step 102 scores them with a win rule fixed before training.
Result: no input beats today's; today's input stays. Nothing is shipped or committed. Paths:
`m8=outputs/real/m8_v2_0`, `m10=outputs/real/m10_v2_3`, `m12=outputs/real/m12_background_input`; tester commands
run in `../lvr-tester-mlpm`. Design: `workflow/pseudocode/2026-12-01_background_input_retest.md` (drafted, not
hand-written).

### 99. `background_input` for the P0 input (`cr_median`, `fitted_subtracted`, `fitted_extra_channel`), tests

**Known-good command:** in `../lvr-tester-mlpm`:
```bash
micromamba run -n $ENV python -m pytest -q -rs -p no:cacheprovider tests/test_live.py tests/test_point_ml.py \
  tests/test_plot_panel.py tests/test_ml_validate.py tests/test_peak_model.py tests/test_ml_retrain.py \
  > ../vfe-peak-ml/scratch/2026-12-01_pytest_background_input.log 2>&1
```

**What changed:** `lvr_tester/ml/peak_model.py`: `P0_BACKGROUND_INPUTS`; `check_background_input` (a setting that does
not fit `in_channels` is refused); `fitted_background_current` (one `fit_background` per window, same 0.5 A scale and
clip as channel 1); `p0_features` reads `p0_net.background_input` (absent = `cr_median`, the input of every model up to
v2.4): `fitted_subtracted` replaces channel 1 (4 channels), `fitted_extra_channel` adds the fitted current as channel 5.
`lvr_tester/ml/train/nets.py`: `train_p0(..., background_input=)` sets the channel count, refuses a fitted input
without Vin, writes the setting into the input settings and `metrics.json`; the jitter gain stays on the two Vin
channels. `lvr_tester/ml/train/export.py`: Vin settings for 4 or 5 channels; `background_input` written only when it is
not `cr_median`, so a default export is unchanged. `scripts/ml_retrain.py`: `train-p0 --background-input`. Tests: 5 in
`tests/test_peak_model.py` (class `BackgroundInput`: the default bit for bit, both fitted variants against the formula,
the ripple taken out, five mismatches refused, the bench read-out building five channels from the JSON), 3 in
`tests/test_ml_retrain.py` (both fitted inputs train, export and pass the closure; the command-line flag reaches
`metrics.json`; an unknown value exits 2) and 2 asserts in its v2 test (default: `cr_median`, no key in the JSON).
Backups of the six files: `<backup dir>/…20261201T095254.orig`; diff
`scratch/2026-12-01_background_input_retest.diff`.

**Expect (observed 2026-12-01):** `128 passed, 7 subtests passed in 8.57s` (120 before, step 98).

### 100. lxplus: copy `lvr-tester_20261130` to `lvr-tester_20261201`, 35 files and the training data, md5, tests; T4 trainings stopped

**Known-good command:** as step 90, with the new names (paths in `scratch/`):
```bash
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch '
cd /eos/user/s/<cern-user>/vfe_peak_ml/code || exit 1
test -e lvr-tester_20261201 && { echo "lvr-tester_20261201 exists, stop"; exit 1; }
cp -a lvr-tester_20261130 lvr-tester_20261201
git -C lvr-tester_20261201 log --oneline -1
ls -l vfe-peak-ml/outputs/real/m8_v2_0 vfe-peak-ml/outputs/real/m10_v2_3 vfe-peak-ml/outputs/real/m11_v2_4
mkdir -p vfe-peak-ml/outputs/real/m12_background_input/logs'
# in ../lvr-tester-mlpm: step 90's 33 files + tests/test_live.py, tests/test_plot_panel.py
xargs -a ../vfe-peak-ml/scratch/2026-12-01_mlpm_files.txt md5sum > ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_local.txt
rsync -av --files-from=../vfe-peak-ml/scratch/2026-12-01_mlpm_files.txt -e "ssh -o BatchMode=yes" ./ \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261201/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261201 && md5sum $(cat)' \
  < ../vfe-peak-ml/scratch/2026-12-01_mlpm_files.txt > ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_remote.txt
diff ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_local.txt ../vfe-peak-ml/scratch/2026-12-01_md5_retest_code_remote.txt && echo "all 35 match"
# in vfe-peak-ml: the m8 inputs and card, m10/p0_pseudo.npz, the v2.4 JSON (9 files); never overwrite a file on EOS
xargs -a scratch/2026-12-01_retest_data_files.txt md5sum > scratch/2026-12-01_md5_retest_data_local.txt
rsync -av --ignore-existing --files-from=scratch/2026-12-01_retest_data_files.txt -e "ssh -o BatchMode=yes" ./ \
  <cern-user>@lxplus909.cern.ch:/eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml/
ssh -o BatchMode=yes <cern-user>@lxplus909.cern.ch 'cd /eos/user/s/<cern-user>/vfe_peak_ml/code/vfe-peak-ml && md5sum $(cat)' \
  < scratch/2026-12-01_retest_data_files.txt > scratch/2026-12-01_md5_retest_data_remote.txt
diff scratch/2026-12-01_md5_retest_data_local.txt scratch/2026-12-01_md5_retest_data_remote.txt && echo "all 9 match"
# in ../lvr-tester-mlpm:
ssh -o BatchMode=yes <cern-user>@lxplus-gpu.cern.ch 'bash -c "
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONDONTWRITEBYTECODE=1
cd /eos/user/s/<cern-user>/vfe_peak_ml/code/lvr-tester_20261201
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q -p no:cacheprovider tests/test_ml_validate.py tests/test_ml_retrain.py tests/test_peak_model.py"' \
  > ../vfe-peak-ml/scratch/2026-12-01_pytest_eos_retest.log 2>&1
```

**Expect (observed 2026-12-01):** `3bbad75 Re-derive the peak 0 windows from a full re-analysis of the batch`;
`all 35 match`; `all 9 match`: only `m10/p0_pseudo.npz` and `m11_v2_4/peak_model_v2_4_merged.json` were sent, the
`m8_v2_0` files of 24 November were already on EOS and are byte-identical; `Tesla T4, 15360 MiB` and
`55 passed, 7 subtests passed in 43.04s` (47 for these three files in step 98, plus 8).

**Tried and stopped:** the nine trainings of step 101 on lxplus-gpu, one ssh session per input (`ssh -o BatchMode=yes
-o ServerAliveInterval=60 -o ServerAliveCountMax=30 <cern-user>@lxplus-gpu.cern.ch 'bash -s' <<'EOF'`, LCG_110_cuda,
the seed loop of step 101 inside with `< /dev/null` on each call, logs in EOS
`m12_background_input/logs/`). Epoch 1 of seed 1's pre-training took 161.5 s (cr_median, lxplus902), 202.2 s
(fitted_subtracted, lxplus901) and 272.5 s (fitted_extra_channel, lxplus902), against 4.8 s on the laptop (step 87):
3.5–6 h per session at that pace. Stopped from the laptop at 10:27:48; the EOS logs end at 10:29:48–10:30:44 (epoch
2–3) and no `model.pt` was written. Cause not found (main detail, Gotchas). Local session logs:
`scratch/2026-12-01_t4_train_{cr_median,fitted_subtracted,fitted_extra_channel}.log`.

### 101. Three inputs × seeds 1–3 on the laptop (v2.3's recipe), each exported with the v2.4 read-out

**Known-good command:** in `../lvr-tester-mlpm`; `m8`, `m10` as step 87,
`m12=../vfe-peak-ml/outputs/real/m12_background_input`:
```bash
mkdir -p $m12/logs
for background_input in cr_median fitted_subtracted fitted_extra_channel; do
  for seed in 1 2 3; do
    run=$m12/${background_input}_s${seed}
    echo "$(date +%T) ${background_input} seed ${seed}: pre-training"
    micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz \
      --jitter 25 --seed $seed --epochs 16 --background-input $background_input --out $run/p0_pre \
      > $m12/logs/${background_input}_s${seed}_pre.log 2>&1 || break 2
    echo "$(date +%T) ${background_input} seed ${seed}: fine-tuning"
    micromamba run -n $ENV python -u scripts/ml_retrain.py train-p0 $m8/shots.npz --pseudo $m10/p0_pseudo.npz \
      --jitter 25 --seed $seed --epochs 6 --lr 3e-4 --init $run/p0_pre/model.pt --finetune \
      --p0-labels $m8/p0_labels.npz --anchor $m8/anchor.npz --background-input $background_input --out $run/p0_ft \
      > $m12/logs/${background_input}_s${seed}_ft.log 2>&1 || break 2
  done
done > ../vfe-peak-ml/scratch/2026-12-01_laptop_train.log 2>&1
for background_input in cr_median fitted_subtracted fitted_extra_channel; do
  for seed in 1 2 3; do
    run=$m12/${background_input}_s${seed}
    micromamba run -n $ENV python -u scripts/ml_retrain.py export $m8/shots.npz --card $m8/card --p0 $run/p0_ft \
      --anchor $m8/anchor.npz --pseudo $m10/p0_pseudo.npz --p0-labels $m8/p0_labels.npz \
      --version retest-${background_input}-s${seed} --out $run/peak_model.json --hump-state \
      > $m12/logs/${background_input}_s${seed}_export.log 2>&1 || break 2
  done
done
```

**Expect (observed 2026-12-01):**
- `P0 net (in_ch=4)` for cr_median and fitted_subtracted, `(in_ch=5)` for fitted_extra_channel, `on cuda` (RTX 4070
  laptop); 2.5 min per cr_median seed, 3.9 min per fitted seed (one background fit per window); loop 10:27:48 to
  about 10:58.
- Fine-tuning, `val runs vs p0 labels` within 0.02 ms (4,210 labels), seeds 1 / 2 / 3: cr_median 94.75 / 95.08 /
  94.42 %, fitted_subtracted 91.50 / 91.21 / 91.73 %, fitted_extra_channel 94.56 / 94.73 / 94.94 %.
- Exports: 82 tensors, 1,969,702 parameters (1,969,846 with five input channels: 16 filters × 9 taps more), 10.5 MB;
  every closure `{"n_shots": 2392, … "pass": true} 0 shots differ`, worst P0 difference 1.04e-4 bins.
- Same seed, laptop and data as v2.3's seed 1: pre-training epoch-1 loss 0.53587 here, 0.53340 in step 87; the runs
  are not bit-reproducible although the input features are (step 99 test). Cause not checked; nondeterministic GPU
  kernels are the likely one (UNVERIFIED).

### 102. Scoring: 12 models through the v2.4 read-out, win rule fixed before training

**Known-good command:** in vfe-peak-ml:
```bash
micromamba run -n $ENV python -u diagnostics/score_background_input_retest.py \
  > scratch/2026-12-01_score_background_input_retest.log 2>&1
```

**What it does:** the nine networks of step 101 and v2.3's three laptop seeds (seed 1 = the v2.4 JSON; seeds 2–3 with
v2.4's `hump_state` block attached in memory), all checked to carry the same card net, P0 window and block. Per model:
(A) exact agreement with the 128 clear eye picks of the P0 study; (B) T1 two-hump labels called "two" with both humps
within 0.02 ms; (C) T1 one-hump labels called "two"; (B) and (C) per voltage; exact agreement on the 42 sure T4
eye-check shots (reported only). The T1, eye-pick and T4 code is imported from `diagnostics/validate_v24_hump_state.py`.
Win rule on seed means against the cr_median retrain, fixed before training: (A) better by more than max(baseline
spread, two picks = 1.56 points), (B) better by more than the baseline spread, (C) worse by no more than the baseline
spread.

**Expect (observed 2026-12-01):** self-check `ok` four times (v2.3 seed 1 gives back v2.4's published 92.97 /
92.44 / 5.02 / 69.05 %); 558 one-hump and 1,826 two-hump T1 labels; 45–68 s of T1 per model. Mean (spread) over
seeds 1–3, %:

| input | (A) eye picks exact | (B) two-hump called two | (C) one-hump called two | T4 sure exact |
|---|---|---|---|---|
| cr_median | 91.15 (1.56) | 91.71 (0.99) | 4.30 (0.54) | 68.25 (7.14) |
| fitted_subtracted | 85.42 (1.56) | 88.39 (0.99) | 7.11 (2.69) | 69.84 (7.14) |
| fitted_extra_channel | 90.36 (3.12) | 91.88 (0.99) | 6.45 (1.61) | 73.81 (4.76) |
| v2.3 laptop seeds | 92.19 (1.56) | 92.37 (0.16) | 5.02 (2.15) | 71.43 (7.14) |

Against cr_median, (A) / (B) / (C) in points: fitted_subtracted −5.73 / −3.32 / +2.81, fitted_extra_channel
−0.78 / +0.16 / +2.15; neither passes any of the three rules, so today's input stays. Per voltage, (B) is lower with the
subtracted input at every voltage (9 V 89.13 vs 91.92 %, 10 V 74.49 vs 81.58 %, 11 V 92.22 vs 94.71 %, 12 V 92.51 vs
94.79 %); with the extra channel (B) stays within the spreads and (C) rises at 10–12 V (10 V 8.83 vs 5.35 %, 11 V 4.11
vs 2.74 %, 12 V 8.22 vs 5.94 %). The cr_median retrain and v2.3's laptop seeds differ by 1.04 / 0.66 / 0.72 points on
(A) / (B) / (C) and 3.18 on T4, each within the larger of the two seed spreads.
Outputs: `m12/score_summary.json`, `m12/score_per_model.csv`; scoring script
`diagnostics/score_background_input_retest.py` (new).
