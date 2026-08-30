# ICML 2022 Baseline Engineering Validation

Completed 2026-08-28 on the local RTX 4060 Laptop GPU. These are engineering
checks, not Stage I evidence.

## Ten-volume pilot

- Ledger: `runs/icml2022-engineering-10vol-random-r4.jsonl`
- Condition: `random_r4`
- Volumes: 10 complete acquisition volumes
- Procedure identity: `icml2022_ttt_varnet_self_validation_v1_pilot_e5_w1`
- Result: all 10 No-TTA and TTA executions completed; every row contains baseline and
  adapted NMSE/PSNR/SSIM, raw deltas, relative NMSE benefit, runtime, and TTT diagnostics.
- Delta PSNR: mean `+1.3521 dB`, range `[-0.2963, +3.2773] dB`.
- Delta SSIM: mean `+0.007788`, range `[-0.000558, +0.024232]`.
- Delta NMSE: mean `-0.005779`, range `[-0.020766, +0.001187]`.
- Adaptation time: mean `430.3 s`, range `[228.2, 1444.2] s` per volume.
- Mean validation loss: `1.13485` initially and `0.96889` finally.
- Early-stop fraction: zero. Validation continued improving during the five-step pilot,
  so the shortened stopping rule correctly did not fire.

The delta range is only an engineering observation. It must not be used for the Stage I
go/no-go decision because the pilot has one condition and five optimization steps rather
than the locked maximum 2500 epochs and 100-epoch stopping window.

The author rule cannot stop before roughly 302 updates. Linear extrapolation from the
measured five-update throughput gives approximately 40 GPU-days for 30 volumes across
five conditions even if every slice stops at first eligibility, and roughly 300 GPU-days
near the 2500-update cap. This estimate is for the local 8 GB RTX 4060 Laptop GPU and is
only a scheduling estimate, not an experimental result.

## Condition-path smoke

- Ledger: `runs/icml2022-engineering-condition-smoke.jsonl`
- One full volume completed under `random_r6`, `random_r8`, `equispaced_r4`, and
  `equispaced_r8`.
- Procedure identity: `icml2022_ttt_varnet_self_validation_v1_pilot_e1_w1`.
- All acceleration, mask-family, and compound-operator paths completed and wrote valid
  No-TTA/TTA metric triples and deltas.

## Verification

- Official repository commit: `761d82233e38c05645eb97adbd3bfeca8a93889a`.
- Official checkpoint SHA-256: `0753fa9723e4321fcb99ae961d685929c7fccfe559e9bd450d80901ee366af87`.
- BART executable SHA-256: `0d3f74354d15e869055cfbec0fc3276677271cf6ab2438a8858e43646bfe21a7`.
- Static checks passed.
- Test suite: 58 passed.
