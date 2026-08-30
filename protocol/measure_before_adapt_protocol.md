# Measure Before You Adapt MRI: Protocol Draft

Status: **Stage I baseline locked; engineering validation pending**.

## Estimand

The analysis unit is an acquisition volume. For one frozen source checkpoint and one
fixed TTA procedure, the primary oracle target is

\[
B_v = \frac{N_v^{0}-N_v^{TTA}}{N_v^{0}},
\]

where `N` is pooled volume NMSE. Positive values indicate benefit. Delta PSNR and delta
SSIM are secondary labels.

## Fixed Candidate Generator

The backbone is the authors' public 12-cascade, 18-channel VarNet checkpoint trained on
fastMRI knee with joint supervised/self-supervised loss. Its SHA-256 and repository commit
are immutable study inputs. TTT is per slice: Adam at `1e-4`, at most 2500 epochs, a 5%
two-dimensional acquired-sample self-validation set, and the authors' 100-epoch moving
window early-stop comparison after epoch 300. Sensitivity maps use
`bart ecalib -d0 -m1` and the authors' norm scaling. All model parameters adapt.

No gate, target metric, or oracle label enters adaptation. Shortened epochs/windows and
RSS sensitivity fallback are allowed only with `--allow-pilot`; those rows have a distinct
procedure identity and cannot enter the formal ledger.

## Pre-Adaptation Evidence

Before TTA, the source model produces:

- the ordinary No-TTA reconstruction from all acquired lines;
- a probe reconstruction with predeclared non-ACS acquired lines removed.

Features contain acquisition descriptors, ordinary initial-image statistics, and errors
between the probe reconstruction and hidden acquired measurements, summarized across
frequency bands, coils, and slices. Fully sampled targets and adapted outputs are excluded.

## Stage I: Heterogeneity

Stage I uses only No-TTA/TTA oracle deltas. Each condition requires at least 30 volumes.
The go/no-go question is whether delta PSNR has meaningful within-condition dispersion,
including positive, near-zero, and negative cases. If a condition moves almost uniformly,
the project stops. No gate is trained and center/scanner grouping is deferred.

## Stage II: Prediction

The first predictor feasibility test targets volume-level `delta_psnr_db` only. Models
start with Ridge regression and five volume-level cross-validation folds. Required
controls are acquisition-only, initial-quality-only, measurement-only,
acquisition-plus-initial, initial-plus-measurement, and all pre-adaptation features.
Report 95% percentile confidence intervals from complete-volume bootstrap resampling.
The binary control is whether `delta_psnr_db > 0.5 dB`; SSIM and NMSE remain auxiliary
outcomes. Hyperparameters and thresholds are development-locked.
The primary null is that measurement features add no information beyond initial
features; it is assessed with paired out-of-fold differences and complete-volume
bootstrap confidence intervals.

## Stage III: Unseen-Shift Utility

Evaluation is leave-one-shift-family-out. Predictor-training and predictor-test volumes are
disjoint before retrospective shifts are generated; a fold fails if any volume ID appears
on both sides. Report regression error, rank association, worthwhile-benefit AUROC,
adaptation coverage, deployed NMSE/PSNR, harm among adapted volumes, compute time, and gap
to the oracle policy. Always-TTA and Never-TTA are mandatory controls.

## Claim Boundary

The study may claim pre-adaptation, volume-specific benefit prediction only for the frozen
backbone, fixed TTA, data, and shift families tested. It does not establish clinical safety,
patient-level guarantees, universal selective TTA, or ground-truth-free image quality.
