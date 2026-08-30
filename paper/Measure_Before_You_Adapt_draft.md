# Measure Before You Adapt: Predicting Volume-Specific Test-Time Adaptation Benefit in MRI Reconstruction

> Internal structure draft. No real-data results have been generated.

## Abstract

Test-time adaptation can improve MRI reconstruction under acquisition shift, but its
volume-specific benefit is unknown before optimization is run. We study a fixed pretrained
reconstruction model and a fixed self-supervised adaptation procedure, and ask whether
their paired reconstruction benefit can be predicted using only measurements available
before adaptation. A held-out acquired-k-space probe, the sampling operator, and the
initial reconstruction form a low-dimensional feature vector. The primary evaluation
holds out entire acquisition-shift families and uses disjoint volumes for predictor fitting
and testing. The method is evaluated by benefit prediction, selective reconstruction
utility, harmful-adaptation rate, compute coverage, and oracle gap. RESULT REQUIRED.

## 1. Introduction

Prior work establishes how to adapt MRI reconstruction models at test time and how to
estimate reconstruction error without a fully sampled reference. Neither question is the
same as predicting the incremental effect of one specified adaptation procedure before it
runs. A poor initial reconstruction may be unrepairable by that procedure; a moderate one
may still benefit. We therefore treat fixed TTA as an intervention and its paired
No-TTA-to-TTA change as the prediction target.

Contributions, conditional on successful experiments:

1. a volume-level benchmark for pre-adaptation prediction of fixed-TTA benefit;
2. measurement-grounded features derived from an independent acquired-k-space probe;
3. strict unseen-shift evaluation separating benefit prediction from OOD detection and
   initial-quality estimation;
4. selective utility analysis against Always-TTA, Never-TTA, and Oracle policies.

## 2. Method

The fixed intervention is Darestani et al.'s public ICML 2022 VarNet TTT baseline: the
joint supervised/self-supervised knee checkpoint, BART ESPIRiT sensitivity estimation,
all-parameter Adam adaptation, and self-validation early stopping. The repository commit,
checkpoint digest, and hyperparameters are content-addressed in the baseline lock. No
ordinary supervised fastMRI VarNet is used for the primary experiment.

For volume `v`, define relative NMSE benefit as

\[
B_v=(N_v^0-N_v^{TTA})/N_v^0.
\]

The predictor receives no post-adaptation quantity. Its feature groups are acquisition,
initial-image, and probe measurement evidence. The first model is regularized linear
regression; more complex predictors are permitted only after the linear go/no-go test.

## 3. Experiments

Stage I reports within-condition delta PSNR, delta SSIM, and delta NMSE distributions for
the acceleration, mask-family, and compound-operator shifts. Each condition has at least
30 volumes. No predictor or gate is trained in Stage I. Stage II compares the required
controls. Stage III holds out complete shift families with disjoint volume roles and reports
prediction and deployment-policy endpoints. All thresholds are fixed in the protocol.

## 4. Results

RESULT REQUIRED.

## 5. Limitations

The predictor is tied to one backbone/TTA pair. Retrospective masks do not establish
prospective scanner performance. Marginal volume metrics do not establish diagnostic
quality or patient-level safety. Failed heterogeneity or unseen-shift prediction criteria
terminate the study rather than motivating post-hoc model expansion.
