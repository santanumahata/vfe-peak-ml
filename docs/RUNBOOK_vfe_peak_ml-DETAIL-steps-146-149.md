# VFE-board QC peak finding (ML) — Runbook (detail), steps 146–149: the first full m18 spice8 model (CERN GPU), its scores and error anatomy, the no-zoom ablation

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog; m18 gotchas in
`RUNBOOK_vfe_peak_ml-DETAIL-gotchas-m18.md`.
**Card:** `RUNBOOK_vfe_peak_ml.md` — unchanged (m18 is not the candidate: it fails its win rule).

Work of 2026-12-04, continuing steps 143–145. An early model on 10k shots of the pooled v6 deck found no real A1 or
B1 (step 146), so the full model trains on shots whose card A comes from seven per-card fits (spice/reverse runbook
steps 22–23), with a 0.5 A zoom input channel and current weight 10. It trains on a CERN GPU, fails both parts of the
win rule, and the error anatomy locates two sim-to-real problems: the C/D gap of the synthetic data, and card B
answers that lose confidence at 11–12 V. The no-zoom ablation (step 149) shows that the zoom channel is not the
single cause of the second: without it B2 holds through 11 V and A2 is lost at every voltage. The simulator rebuild
from the LVR schematics that follows is in the spice/reverse runbook (steps 24–26).

---

### 146. Training on a CERN GPU (lxplus HTCondor): `full_100k`

**Known-good command:** the three `src/spice8_*.py` files copied to `~/private/m18_spice8_gen/train/src/` on lxplus,
then in vfe-peak-ml:
```bash
md5sum src/spice8_*.py
ssh <cern-user>@lxplus.cern.ch "md5sum ~/private/m18_spice8_gen/train/src/spice8_*.py"
ssh <cern-user>@lxplus.cern.ch "cd ~/private/m18_spice8_gen/train/condor && condor_submit train.sub"
ssh <cern-user>@lxplus.cern.ch "condor_q <cluster> -af ClusterId ProcId JobStatus; condor_q -better-analyze <cluster>"
```
The job files:
```bash
# ~/private/m18_spice8_gen/train/condor/run_train.sh
#!/bin/bash
# m18 spice8 full training on a CERN GPU (A100 / H100 / H200): wait until all 20 training shards are on EOS,
# copy them and the 2 validation shards to the job scratch area, train 20 epochs, copy the model folder to EOS.
set -e
EOS=/eos/user/s/<cern-user>/m18_spice8
SCRATCH=$_CONDOR_SCRATCH_DIR
for attempt in $(seq 1 240); do                     # up to 4 h for the last shard jobs, checked every minute
  count=$(xrdfs eosuser.cern.ch ls -R $EOS/train 2>/dev/null | grep -c "done.json" || true)
  [ "$count" -ge 20 ] && break
  sleep 60
done
echo "training shards on EOS: $count"
mkdir -p $SCRATCH/data/m18_spice8
xrdcp -r root://eosuser.cern.ch/$EOS/train $SCRATCH/data/m18_spice8/
xrdcp -r root://eosuser.cern.ch/$EOS/validation $SCRATCH/data/m18_spice8/
source /cvmfs/sft.cern.ch/lcg/views/LCG_110_cuda/x86_64-el9-gcc13-opt/setup.sh
cd /afs/cern.ch/user/s/<cern-user>/private/m18_spice8_gen/train
python3 -u src/spice8_train.py --data $SCRATCH/data/m18_spice8 --out $SCRATCH/outputs --tag full_100k \
  --epochs 20 --batch 64 --workers 7
xrdcp -r -f $SCRATCH/outputs/full_100k root://eosuser.cern.ch/$EOS/models/
```
```
# ~/private/m18_spice8_gen/train/condor/train.sub
executable     = run_train.sh
output         = logs/train.out
error          = logs/train.err
log            = logs/train.log
request_gpus   = 1
requirements   = (TARGET.GPUs_Capability >= 8.0)
request_cpus   = 8
request_memory = 24000
request_disk   = 40000000
+JobFlavour    = "workday"
queue
```

**What it does:** waits for the 20 training shards, copies them and the 2 validation shards from EOS to the job's
scratch area, trains with the defaults of `src/spice8_train.py` (4 input channels with the 0.5 A zoom channel,
current weight 10, AdamW and one-cycle at 1e-3, bf16 autocast), and copies `full_100k/` back to EOS. It runs on the
CVMFS LCG_110_cuda view (torch 2.11.0).

Before it, on the laptop's RTX 4070 (torch 2.14.1+cu126): `early_10k`, recorded arguments `--tag early_10k --epochs
20 --batch 64 --current-weight 1.0 --workers 4 --max-validation 2000` on 10k shots of the pooled v6 deck, 3 input
channels (today's code needs `--no-zoom` for that), 28.2 min; and `smoke_zoom`, 1 epoch on an 800-shot template shard.

**Expect (observed 2026-12-04):**
- **md5:** `spice8_data.py` 73e6c02f…, `spice8_model.py` 74aea38b…, `spice8_train.py` 39292129…, equal on both sides.
- **Queue:** before the start, `-better-analyze` shows 0 matching slots and 40 that would match if drained: the pool
  was busy, not the requirements wrong.
- **Run:** `condor_history` gives status 4, exit code 0, 1,059 s; about 47 s per epoch; best epoch 18, validation loss
  0.004319; 99,999 training and 9,999 validation shots; 8,010,521 parameters.
- **Synthetic validation, epoch 20, within 0.02 ms:**

  | | C1 | D1 | A1 | B1 | C2 | D2 | A2 | B2 |
  |---|---|---|---|---|---|---|---|---|
  | visible | 0.8753 | 0.7756 | 0.9599 | 0.9769 | 0.9219 | 0.8594 | 0.9179 | 0.9846 |
  | apex | 0.8607 | 0.7659 | 0.9626 | 0.9681 | 0.8779 | 0.8977 | 0.9752 | 0.9621 |

  Closure median 0.05517 A at the best epoch.

### 147. Copy the model from EOS and score it (win rule, parts 1 and 2)

**Known-good command:** in vfe-peak-ml:
```bash
rsync -av -e "ssh -o BatchMode=yes" <cern-user>@lxplus.cern.ch:/eos/user/s/<cern-user>/m18_spice8/models/full_100k/ \
  outputs/real/m18_spice8/full_100k/
md5sum outputs/real/m18_spice8/full_100k/*
ssh <cern-user>@lxplus.cern.ch "md5sum /eos/user/s/<cern-user>/m18_spice8/models/full_100k/*"
OMP_NUM_THREADS=1 micromamba run -n $ENV python -u diagnostics/m18_score.py --tag full_100k
micromamba run -n $ENV python -u diagnostics/m18_c2d2_audit.py --tag full_100k
```

**What it does:** step 145's scoring (the step-102 benchmark shots, the m17 measures, the card peaks against the
production card net) and the C2/D2 audit on the replay shots of the 85 runs whose supplies never entered training;
they write `score_summary.json` and `c2d2_audit.json` next to the model.

**Expect (observed 2026-12-04):** the three files (32 MB) with equal md5 on both sides; both parts fail.
- **Part 1** (`early_10k` from its own `score_summary.json`):

  | Row | early_10k | full_100k | Limit |
  |---|---|---|---|
  | A eye exact | 0.0 | 0.10156 | ≥ 0.88049 |
  | B two-hump called two | 0.0 | 0.05696 | ≥ 0.9245 |
  | C one-hump called two | 0.0 | 0.54122 | ≤ 0.04173 |
  | T4 sure exact | 0.0 | 0.11905 | ≥ 0.64458 |
  | card A1 | 0.0 | 0.8541 | ≥ 0.92368 |
  | card B1 | 0.0 | 1.0 | ≥ 0.99958 |
  | card A2 | 0.54222 | 0.77508 | ≥ 0.99916 |
  | card B2 | 1.0 | 0.4444 | ≥ 0.99958 |

- **Part 2** (1,700 shots of 85 runs): confident apex C2 0.0141, B2 0.1112, B1 0.5141, the other five 0.96–0.99;
  D2 shifts against 12 V within 0.015 ms of SPICE (pass), its 5-shot spread up to 0.0026 ms above A2's (fail); A2's
  9 V shift 0.7498 ms against SPICE 0.6704 ms; closure 0.3949 A on real shots against 0.05517 A synthetic (limit
  0.11034 A).

### 148. Error anatomy of the real-data misses

**Known-good command:** in vfe-peak-ml:
```bash
OMP_NUM_THREADS=1 micromamba run -n $ENV python -u diagnostics/m18_error_anatomy.py --tag full_100k
```

**What it does:** runs the network once on the benchmark shots and keeps per converter and head the raw time, the
confidence and the read-out time. On T1: card peaks against their labels (raw and read out, found and not found), the
C1/D1 humps turned into the hump answer as `p0_answer` does (states, P01/P02 errors, gap error, where the extra
answer of a one-hump shot sits). On the replay shots: the share of confident answers per converter, head and setting.
It writes `error_anatomy.json` next to the model.

**Expect (observed 2026-12-04):** the within-0.02 shares and measures B and C reproduce step 147 exactly.
- **Card peaks:** confident answers are timed within about ±0.01 ms (read-out p5–p95 for B1, A2, B2); A2 and B2 miss
  by not being confident (found but off 0.17 % and 0 %); B2's unconfident maxima sit about 0.1 ms off either way.
- **Card B and supply voltage:** replay visible-head confident share of B2 0.962 / 0.666 / 0.002 / 0.000 at 9 / 10 /
  11 / 12 V, of A2 0.965 → 0.355.
- **C1/D1:** P01 right (median −0.009 ms on shots called two); the second hump a median 0.787 ms after the real P02;
  on one-hump shots called two the extra answer a median 1.159 ms after the label.
- **Synthetic gap (inline check on the validation labels):** C1 → D1 visible gap p5–p95 0.45 / 0.74 / 1.09 / 1.41 /
  2.06 ms against the real P01 → P02 0.29 / 0.45 / 0.52 / 0.60 / 0.77 ms (26.7 % of synthetic gaps inside the real
  range); per card-A template medians 1.03–1.25 ms (templates 0, 1, 2, 3, 6) and 0.64–0.69 ms (4, 5); the pooled v6
  data 0.72 ms. Relative to A1: real P01 −2.14, P02 −1.62 ms; synthetic C1 −2.46, D1 −1.40 ms (medians).

### 149. No-zoom ablation on the same shards, and its scores

**Known-good command:** the job files next to the `full_100k` ones; then
```bash
ssh <cern-user>@lxplus.cern.ch "cd ~/private/m18_spice8_gen/train/condor && condor_submit train_nozoom.sub"
```
`run_train_nozoom.sh` is `run_train.sh` with three changes: no wait loop (the shards are on EOS), `--tag nozoom_100k
--no-zoom`, and `$SCRATCH/outputs/nozoom_100k` copied to EOS; `train_nozoom.sub` is `train.sub` with
`executable = run_train_nozoom.sh` and the logs `logs/train_nozoom.{out,err,log}`.

Once the job is done, in vfe-peak-ml: the status check, the copy with md5 checks, and the scripts of steps 147 and 148
with the new tag (`<scratch>` is any folder for the logs):
```bash
timeout 90 ssh -o BatchMode=yes <cern-user>@lxplus.cern.ch \
  "condor_q <cluster> -af ClusterId ProcId JobStatus; \
   ls -la /eos/user/s/<cern-user>/m18_spice8/models/; \
   tail -n 5 ~/private/m18_spice8_gen/train/condor/logs/train_nozoom.out"
rsync -av -e "ssh -o BatchMode=yes" \
  <cern-user>@lxplus.cern.ch:/eos/user/s/<cern-user>/m18_spice8/models/nozoom_100k/ \
  outputs/real/m18_spice8/nozoom_100k/
md5sum outputs/real/m18_spice8/nozoom_100k/*
timeout 90 ssh -o BatchMode=yes <cern-user>@lxplus.cern.ch \
  "md5sum /eos/user/s/<cern-user>/m18_spice8/models/nozoom_100k/*"
OMP_NUM_THREADS=1 micromamba run -n $ENV python -u diagnostics/m18_score.py --tag nozoom_100k \
  > <scratch>/nozoom_score.log 2>&1
micromamba run -n $ENV python -u diagnostics/m18_c2d2_audit.py --tag nozoom_100k \
  > <scratch>/nozoom_c2d2.log 2>&1
OMP_NUM_THREADS=1 micromamba run -n $ENV python -u diagnostics/m18_error_anatomy.py --tag nozoom_100k \
  > <scratch>/nozoom_anatomy.log 2>&1
```

**What it does:** the full_100k training without the zoom channel (3 input channels), everything else equal, to tell
whether the zoom channel causes card B's loss of confidence at 11–12 V (`early_10k` had no zoom channel and found B2
on every T1 shot). The scripts read `in_channels` from the model's `metrics.json` (3 when absent) and build the
network and its input to match (`diagnostics/m18_score.py:89`, `m18_c2d2_audit.py:74`, `m18_error_anatomy.py:61`);
they write `score_summary.json`, `c2d2_audit.json` and `error_anatomy.json` next to the model.

**Expect (observed 2026-12-04):** both parts of the win rule fail; card B's loss moves from B2 to A2.
- **Run:** `1 job(s) submitted`; later `condor_q` lists nothing and `nozoom_100k/` is on EOS. About 44 s per epoch,
  best epoch 19, validation loss 0.004743 (full_100k: epoch 18, 0.004319). The three files (32 MB) with equal md5 on
  both sides (`model.pt` 7678070c…, `metrics.json` a6690e9b…, `history.json` 707f9919…); the three scripts exit 0.
- **Synthetic validation, epoch 20, within 0.02 ms** (A2 and B2 as full_100k's in step 146):

  | | C1 | D1 | A1 | B1 | C2 | D2 | A2 | B2 |
  |---|---|---|---|---|---|---|---|---|
  | visible | 0.8424 | 0.7292 | 0.9578 | 0.9755 | 0.9063 | 0.8429 | 0.9214 | 0.9833 |
  | apex | 0.8485 | 0.7557 | 0.9573 | 0.9646 | 0.876 | 0.8929 | 0.9733 | 0.9613 |

  Closure median 0.06321 A at the best epoch.
- **Part 1** (full_100k from step 147):

  | Row | full_100k | nozoom_100k | Limit |
  |---|---|---|---|
  | A eye exact | 0.10156 | 0.1875 | ≥ 0.88049 |
  | B two-hump called two | 0.05696 | 0.21522 | ≥ 0.9245 |
  | C one-hump called two | 0.54122 | 0.9086 | ≤ 0.04173 |
  | T4 sure exact | 0.11905 | 0.47619 | ≥ 0.64458 |
  | card A1 | 0.8541 | 0.68436 | ≥ 0.92368 |
  | card B1 | 1.0 | 0.33152 | ≥ 0.99958 |
  | card A2 | 0.77508 | 0.03554 | ≥ 0.99916 |
  | card B2 | 0.4444 | 0.89967 | ≥ 0.99958 |

- **Card B and supply voltage:** replay visible-head confident share at 9 / 10 / 11 / 12 V of B2 0.972 / 0.960 /
  0.951 / 0.475 (full_100k 0.962 / 0.666 / 0.002 / 0.000), of A2 0.153 / 0.009 / 0.000 / 0.000 (full_100k 0.965 /
  0.887 / 0.593 / 0.355). On T1 the found share falls for B1 (1.000 → 0.342) and A2 (0.777 → 0.036); confident
  answers are still timed within about ±0.01 ms (read-out p5–p95 for B1, A2, B2).
- **C1/D1:** two-hump shots called two 0.9885 (full_100k 0.61993), P01 median +0.003 ms, the second hump a median
  0.743 ms after the real P02 (0.787 ms); one-hump shots called two 0.9086, the extra answer a median 1.090 ms after
  the label (1.159 ms).
- **Part 2** (1,700 shots of 85 runs): confident apex C2 0.0029, A2 0.2306, D2 0.3441, B2 0.6912, B1 0.8859, the
  other three 0.97–1.00; D2 shifts against 12 V within 0.015 ms of SPICE at 9–11 V (pass), its 5-shot spread passes
  at 9–10 V and fails at 11–12 V; closure 0.7365 A on real shots against 0.06321 A synthetic (limit 0.12642 A).
- **Reading:** the T1 card peaks A2 / B2 score 0.77508 / 0.4444 with the zoom channel (`full_100k`) and 0.03554 /
  0.89967 without it (`nozoom_100k`; `early_10k`, which also differs in data and current weight, 0.54222 / 1.0). So
  the zoom channel moves the loss between A2 and B2 rather than causing it. Both 100k models score A2 and B2 alike on
  synthetic validation, so real card-B shots likely sit outside the training distribution (inference, UNVERIFIED).
