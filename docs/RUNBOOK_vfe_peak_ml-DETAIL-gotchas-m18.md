# VFE-board QC peak finding (ML) — Gotchas of the m18 spice8 finder (steps 143–149)

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md`. The first six entries were moved word for word from
`RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md` on 2026-12-04; new m18 gotchas go here.

- **Symptom:** Stage 2 synthetic labels: 61–93 % of the C1, D1, A1, B1, C2, D2 humps come out as "shoulder" (label =
  the branch apex) when the visible-label rule of `src/p0_generator.py:22-25` is applied to SPICE shots (step 144).
  **Cause:** the rail capacitance behind the 0.4 Ω source supplies each inrush first, so the total-current maximum lags
  the branch apex by a median 0.10–0.25 ms (90th percentile up to 0.52 ms), beyond the rule's ±15 bins.
  **Fix:** the most prominent maximum of at least 10 mA in [apex − 0.15, apex + 0.5] ms; on a shared maximum the taller
  hump keeps it; no maximum: a shoulder at the flattest point (spice/reverse `src/stage2_dataset.py`, `visible_labels`).
- **Symptom:** synthetic C1 − A1 −1.49 to −1.60 ms and D1 − A1 −1.02 to −1.12 ms against real T1 P01 − A1 −1.97 to
  −2.35 ms and P02 − A1 −1.49 to −1.70 ms (medians, 9–12 V, `diagnostics/m18_p0_geometry.py`); C and D both visible
  in 6–36 % of synthetic shots against a real two-hump share of 0.54–0.88 (step 144).
  **Cause:** the Stage 1 v5 deck, fitted to the replay campaign's pooled mean (half the runs after burn-in, where C and D
  merge), put C1 on the real D hump and D1 on A1's foot. The real C hump fires before card A's trigger and shifts less
  at 9 V (+0.41 ms against A1's +0.65 ms).
  **Fix:** the v6 deck = v5 plus an early trigger for C1 on the same filtered Vin, with C1/D1 delays fitted to the 8 real
  median gaps (spice/reverse `diagnostics/2026-12-04_cd_geometry_fit.py`), and wider C/D training priors; v5 stays the
  Stage 1 base.
- **Symptom:** after the app was restarted, the Stage 2 generation had written no shard although it had run for minutes.
  **Cause:** a job started as a background task of the session dies when the session ends, and a shard is written only
  when complete.
  **Fix:** start long generations detached (`setsid nohup bash -c "..." &`, step 144); the builder skips complete shards
  when restarted.
- **Symptom:** the m18 win rule's card-peak limit for B1 and B2 equals 1.0, so any single miss fails.
  **Cause:** the production card net scores 100 % there, and the binomial standard error √(p(1−p)/n) is 0 at p = 1.
  **Fix:** one standard error floored at one shot, 1/n (`diagnostics/m18_score.py`).
- **Symptom:** `KeyError: 'card_ok'` on the shots dict of `validate_v23_candidate.load_validation_shots()`.
  **Cause:** the loader keeps only some arrays of `outputs/real/m8_v2_0/shots.npz` (same rows, no card labels).
  **Fix:** read `card_ok` and `card_ms` from that file by row (`diagnostics/m18_score.py`, `card_scores`).
- **Symptom:** `nvidia-smi` prints `Failed to initialize NVML: Driver/library version mismatch` and torch reports
  `cuda.is_available() = False` on the RTX 4070 laptop.
  **Cause:** an unattended driver upgrade (2026-12-04 03:11, 580.178.04 → 580.196.07, `/var/log/dpkg.log`) left the
  old kernel module loaded.
  **Fix:** a full OS reboot (restarting the app or the session is not one); check `uptime -s` and
  `cat /proc/driver/nvidia/version` before training.
- **Symptom:** the first m18 model (`early_10k`) found no real A1 or B1 (0 % on T1, confidence 0.15 and 0.06) while
  B2 scored 1.0 (step 146).
  **Cause:** card A of the pooled v6 deck is a 63-card average whose A1/B1 humps are 2–3 times smoother than real ones
  (sharpness A1 0.30–0.38 A against 0.57–0.84 A, B1 0.37–0.43 A against 1.07–1.52 A; `diagnostics/m18_sharpness.py`).
  **Fix:** card A from seven per-card fits (spice/reverse runbook steps 22–23), a 0.5 A zoom input channel and current
  weight 10 (step 146).
- **Symptom:** after the OS reboot the laptop CPU stayed near 1.1 GHz under load, also in the performance profile.
  **Cause:** not found.
  **Fix:** shards built on lxplus HTCondor (spice/reverse step 23) and the full training on a CERN GPU (step 146).
- **Symptom:** `ssh <cern-user>@lxplus.cern.ch "condor_q ...; condor_history ..."` ends with exit 143 at a 60 s
  `timeout`.
  **Cause (likely, UNVERIFIED):** `condor_history` reads the schedd's history and can take over a minute.
  **Fix:** check `condor_q` and list the EOS output folder instead, or give `condor_history` a longer timeout (it
  answered within 120 s once).
- **Symptom:** the GPU job stays idle and `condor_q -better-analyze` reports 0 matching slots.
  **Cause:** every slot with a capability ≥ 8.0 GPU was busy; 40 slots "would match if drained".
  **Fix:** none needed; it started about half an hour after the last shard reached EOS.
- **Symptom:** on real T1 shots the network puts the second C/D hump a median 0.79 ms after P02 and calls 54 % of
  one-hump shots "two" (steps 147–148).
  **Cause:** the training shots' C1 → D1 gap (median 1.09 ms) is about twice the real P01 → P02 gap (0.52 ms); the
  card-A templates' C1/D1 delays come from single-run fits with no gap constraint.
  **Fix (open):** the simulator rebuilt from the LVR v5 schematics (spice/reverse runbook steps 24–26) puts the C/D
  humps right on average, but its per-run templates (steps 27–31, 2026-12-05) give either late or too flat card humps,
  so there are no new shards yet.
- **Symptom:** card B's A2 and B2 lose confidence at 11–12 V on real shots (B2 confident on 96 % of replay shots at
  9 V, on none at 12 V), although `early_10k` found B2 on every T1 shot (steps 147–148).
  **Cause:** not the zoom channel alone (step 149): without it B2 holds through 11 V (95 % confident) but A2 is lost
  at every voltage (15 % at 9 V, none at 11–12 V); with it, the other way round. Both 100k models score card B alike
  on synthetic validation, so real card-B shots likely sit outside the training distribution (UNVERIFIED).
  **Fix:** none yet; the current weight, the card-A templates and the data size are not ablated.
- **Symptom:** found on 2026-12-05 before any new training: the C2/D2 audit (win rule part 2) checks the network's
  shifts between settings against the v5 prediction, which moves C2 and D2 alike from 12 V to 9 V (+0.662 and +0.663
  ms, spice/reverse `diagnostics/2026-12-04_v5_apex_times.json`); the real T1 medians move the C humps (P02) +0.63 ms
  but the D humps (P01) only +0.44 ms, and the schematic deck's fit 4 moves C2 +0.59 ms and D2 +0.13 ms.
  **Cause:** v5 starts all C/D chips from one common trigger, so it cannot move C and D by different amounts; a
  network that finds the real D2 hump would miss the v5 reference at 9 V by about 0.2 ms, past the 0.05 ms tolerance.
  **Fix:** decided for the next training, before it runs: part 2 is reported against both the v5 reference (as fixed
  on 2026-12-04) and the real T1 shifts (C2 ↔ P02, D2 ↔ P01), side by side. The mapping assumes card B's C/D humps move
  like the real combined humps (UNVERIFIED); `diagnostics/m18_c2d2_audit.py` still reads only the v5 file.
