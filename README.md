# Measure Before You Adapt MRI

This project asks one narrow question: can measurements available before test-time
adaptation predict the volume-specific benefit of a fixed MRI reconstruction TTA
procedure?

The primary Stage-II target is the paired PSNR improvement over the same frozen backbone:

```text
delta_psnr_db = PSNR_fixed_tta - PSNR_no_tta
```

Positive values are beneficial; the first worthwhile-TTA threshold is `+0.5 dB`.
The deployed predictor never receives a fully sampled target, an adapted reconstruction,
a TTA trajectory, or a post-adaptation metric. SSIM and NMSE remain auxiliary outcomes.

## Study Flow

1. Run the public ICML 2022 jointly trained VarNet on all acquired measurements (`No-TTA`).
2. Run a second frozen forward with predeclared probe lines hidden.
3. Extract acquisition, initial-image, and held-out measurement features.
4. Run the public per-slice TTT recipe with a 5% self-validation split and sliding-window early stopping.
5. Reconstruct once more from all acquired measurements.
6. Use the fully sampled target offline to materialize per-volume benefit labels.
7. Test single-condition heterogeneity, then evaluate delta-PSNR prediction with strict
   volume-level cross-validation and disjoint train/test volumes.

The early feasibility reports used internal go/no-go thresholds. Those scripts remain for
reproducibility, but the formal ICASSP analysis reports the continuous distributions and locked
feature comparisons without applying the old mechanical decision rule.

## Preserved Components

Only generic MRI infrastructure remains from the earlier repository: Cartesian MRI
operators and masks, fastMRI reading/cropping, image metrics, and synthetic engineering
data. The earlier research method and its experiment stack are not part of this tree.

The formal Stage I baseline is Darestani et al. (ICML 2022), not a normal supervised
fastMRI VarNet. The public repository commit, joint supervised/self-supervised knee
checkpoint hash, 12-cascade architecture, BART ESPIRiT command, TTT optimizer, and
self-validation early-stop rule are locked in `configs/study.yaml` and
`evidence/icml2022_baseline_lock.md`.

## Environment

The existing environment is on E:

```bash
cd /mnt/e/cs/文章/icssa2027/SafeTTA-MRI
export PYTHONPATH="$PWD/src"
```

Run focused verification:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
```

## Real-Data Workflow

Set a private ID salt after locking the checkpoint and public TTA reference, then run the
resumable oracle study:

```bash
export MBA_MRI_ID_SALT='<private-value-at-least-16-bytes>'

.venv/bin/python scripts/run_oracle_study.py \
  --data-root multicoil_train \
  --checkpoint ../ttt_for_deep_learning_cs/varnet_model_checkpoints/varnet_model_checkpoints/knee_with_self_supervision.pt \
  --official-repo ../ttt_for_deep_learning_cs \
  --bart ../tools/bart-0.9.00/usr/bin/bart \
  --study-config configs/study.yaml \
  --output runs/oracle-benefit.jsonl \
  --device cuda --maximum-volumes 30
```

Run a 10-volume engineering pilot with shortened TTT before the formal study:

```bash
.venv/bin/python scripts/run_oracle_study.py \
  --data-root multicoil_train \
  --checkpoint ../ttt_for_deep_learning_cs/varnet_model_checkpoints/varnet_model_checkpoints/knee_with_self_supervision.pt \
  --official-repo ../ttt_for_deep_learning_cs \
  --bart ../tools/bart-0.9.00/usr/bin/bart \
  --study-config configs/study.yaml \
  --output runs/icml2022-engineering-pilot.jsonl \
  --device cuda --maximum-volumes 10 --allow-pilot \
  --ttt-max-epochs 10 --ttt-window-size 1
```

Pilot overrides change the procedure identity and are not manuscript results. Without
`--allow-pilot`, the runner enforces the locked 2500-epoch/100-window recipe and at least
30 volumes per condition. Every ledger row contains baseline/adapted NMSE, PSNR, SSIM,
their deltas, runtime, and early-stop diagnostics.

Analyze the completed ledger:

```bash
.venv/bin/python scripts/analyze_benefit_study.py \
  --ledger runs/oracle-benefit.jsonl \
  --analysis-config configs/analysis.yaml \
  --output runs/benefit-report.json
```

No gate is trained for the heterogeneity experiment. The formal study first reports whether delta
PSNR remains heterogeneous within each locked condition. Center/scanner grouping is deliberately
deferred.

Run the first CPU-only predictor feasibility test on the completed Stage-I ledger:

```bash
.venv/bin/python scripts/analyze_delta_psnr.py \
  --ledger runs/stage1-random-r4-central5.jsonl \
  --analysis-config configs/analysis.yaml \
  --output runs/stage1-random-r4-central5-delta-psnr-report.json
```

This reports Ridge regression with five volume-level folds for acquisition-only,
initial-quality-only, measurement-only, acquisition-plus-initial,
initial-plus-measurement, and all pre-TTA features. It also reports 95% percentile
confidence intervals from complete-volume bootstrap resampling. The binary control is
`delta_psnr_db > 0.5`.

The primary hypothesis test is the paired out-of-fold comparison of
`initial-quality-only` versus `initial-plus-measurement`; its bootstrap intervals are
reported for MAE gain, Spearman gain, and worthwhile-volume AUROC gain.

## Formal ICASSP Experiment Suite

The locked 85-volume, three-condition execution and analysis workflow is specified in
[`formal_experiment_plan.markdown`](formal_experiment_plan.markdown). The exact current cohort and
missing jobs are checked in under `manifests/`; CPU-side formal analyses live in
`formal_experiments/` and refuse to run on an incomplete 255-record master ledger.
