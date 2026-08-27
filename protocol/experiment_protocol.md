# SafeTTA-MRI v1 preregistration protocol draft

Status: **not sealed**. This document is the human-readable projection of
`configs/protocol.yaml`. Hyperparameters may change only from source-training or development
evidence until both files are marked sealed and a dated semantic hash manifest is created.
The sealing utility rejects the present `preregistration_draft`/`false` state. Fully sampled
test targets may never influence model, preprocessing, stopping, exclusion, or analysis choices.

Signal normalization is locked to one complex-magnitude RMS scale per slice, computed only from
that slice's `theta` measurements. Source training and volume-level benchmark execution use the
same unit; the test-time residual latent remains shared across slices. Sensitivity maps are also
estimated separately per slice from ACS contained in `theta`.

## Scope, data unit, and model identity

The primary study is retrospective 2-D multi-coil Cartesian reconstruction under shifts in the
one-dimensional sampling mask, realized acceleration, and ACS fraction. Noise is a likelihood
shift; anatomy and contrast are image-distribution shifts; neither is pooled into the primary
operator endpoint. The candidate dataset is NYU fastMRI multi-coil knee, subject to documented
lawful access and the current data agreement.

The minimum analysis unit supported by the public file structure is one acquisition volume.
Every slice from one HDF5 acquisition remains in one role. Cross-volume independence and
patient-disjointness are unverified without an authorized grouping key; a released filename is
not proof of patient identity. If such a key is obtained and verified before sealing, the design
must be upgraded to patient-disjoint roles and patient-cluster inference. Otherwise the explicit
unknown-dependence limitation is retained. The proposed backbone is named a compact conditioned
unrolled SENSE network, not a faithful canonical VarNet reproduction.

## Factorial estimands and expected design

The four core systems share the same backbone, source-mask exposure, raw parameter count, and
training budget:

- B3: same operator-encoder architecture fed a versioned fixed legal descriptor, no TTA;
- B4: fixed-descriptor encoder plus the 32-D residual-latent TTA;
- B5: spatial operator encoder, no TTA;
- P: spatial operator encoder plus the 32-D residual-latent TTA.

For method `m`, volume `v`, training seed `t`, condition `c`, and the locked mask-seed set
\(\mathcal R\), first compute

\[
\bar N_{m,vtc}=|\mathcal R|^{-1}\sum_{r\in\mathcal R}
\operatorname{NMSE}_{m,vtcr}.
\]

For comparator `j`, the unit-level composite contrast and reported relative effect are

\[
d^{(j)}_{vt}=\frac{1}{3}\sum_{c\in\{C1,C2,C3\}}
[\log\bar N_{P,vtc}-\log\bar N_{j,vtc}],
\qquad
\tilde d^{(j)}_v=\frac{1}{3}\sum_{t=1}^{3}d^{(j)}_{vt},
\qquad
\exp(\operatorname{mean}_{v}\tilde d^{(j)}_v)-1.
\]

Mask repetitions are therefore arithmetically averaged before the log contrast, and conditions
receive equal weight. The measurement-split seed is derived deterministically from volume,
condition, and mask seed rather than forming another replication axis. The three named training
seeds are fixed prespecified algorithmic repeats. They are averaged within volume for the primary
estimand and are never resampled as a seed population. Confirmatory log-NMSE estimands are P−B5,
P−B4, and

\[
I=(P-B5)-(B4-B3).
\]

The three-estimand family receives Holm adjustment, and every p-value-based confirmatory gate uses
its Holm-adjusted value. The P-versus-B5 claim additionally requires at least 3% point improvement
and a 95% interval that excludes no improvement; these practical-effect requirements do not replace
the multiplicity gate and do not establish that the population effect exceeds 3%. C0 is a separate
no-harm estimand whose central 95% interval upper endpoint may not exceed 2% degradation relative
to B5. Confidence intervals use 10,000 paired acquisition-volume bootstrap replicates after the
fixed-seed average. The primary two-sided p value uses a studentized wild bootstrap on the same
seed-averaged volume contrasts; the paired sign-flip result is symmetry-dependent sensitivity
analysis only. Per-seed point estimates, range, and standard deviation are descriptive and cannot be
generalized to a training-seed population. The frozen conditioning contrast B5-versus-B3 is
prespecified as a secondary estimate with the same volume-only bootstrap interval, but is not part
of the confirmatory Holm family or the final claim gate. Before sealing, the exact implementation
must pass prespecified synthetic diagnostics for marginal interval coverage, raw and Holm type-I
error, family-wise error, compound-gate false passage, and the C0 boundary.

Calibration uses the exact unique acquisition-volume count in the expected design, three fixed
training checkpoints, exactly 2,000 simulations per scenario, exactly 2,000 inner bootstrap
replicates, and exactly 5,000 p-value replicates. The data-generating standard deviations for the
volume, training-seed, and volume-by-seed components are respectively 0.03, 0.03, and 0.02.
Gaussian, Student-t(3), and centered-lognormal
generators must all pass under the fixed-checkpoint target: the 95% Monte Carlo Wilson lower bound
for each marginal 95% interval coverage is at least 0.925; the corresponding Wilson upper bounds are
at most 0.07 for raw type-I, Holm type-I, family-wise error, and C0 boundary error, and at most 0.05
for compound-gate false passage. The random-training-seed-superpopulation scenario is a mandatory
stress test and limitation demonstration, not an acceptance target. The six scenario RNG seeds are
locked as 420101/420102 for Gaussian fixed/stress, 420201/420202 for Student-t(3), and
420301/420302 for centered lognormal; no adaptive rerun may replace an inspected scenario. A
statistician or responsible author must review and sign the content-addressed calibration record
before sealing.

Before sealing, an immutable expected-design manifest must enumerate every planned volume ×
condition × mask seed × training seed × method cell and bind its slice-role hash; it contains no
observed terminal status or result. Method properties and the permitted failure action remain locked
once in the seal-bound protocol configuration rather than being duplicated per cell. The
measurement-split seed is a deterministic hash of `(volume_id, condition_id, mask_seed)`, not an
additional replication axis.
After execution, a separate terminal manifest is deterministically materialized from the append-only
run ledger and binds exactly one terminal outcome to every planned cell. Completed, deployed frozen
fallback, failed, OOM, NaN, and rollback events remain in the ledger; neither the planned manifest nor
its seal is rewritten. An unexplained missing or duplicate terminal cell makes the affected estimand
not evaluable; it is never silently dropped.

## Leakage-control invariant

For each acquired one-dimensional Cartesian mask, ACS lines are assigned to `theta`. Remaining
lines are stratified into four normalized-`|ky|` bands and assigned in the locked 70/20/10
proportions to `theta`, `lambda_opt`, and `gamma_guard`. At least four `lambda_opt` and two
`gamma_guard` lines are required; an ineligible condition fails rather than being silently
rebalanced.

- `y_theta`, statistics computed only from `y_theta`, and sensitivity maps estimated only from
  ACS inside `theta` may enter the network and every data-consistency layer.
- `y_lambda_opt` may enter only the optimization loss.
- `y_gamma_guard` may enter only detached guard evaluation and checkpoint/rollback selection.
- The fully sampled reference may enter only offline metric computation.
- Full acquired `y_omega` may enter only one final reconstruction after residual selection.

The complete binary acquisition mask is observable metadata and may be encoded. This does not
authorize any held-out measurement value, held-out-derived scale, coil map, or feature to enter
reconstruction. All compared methods receive the same acquired-measurement budget.

## Adaptation slices, objective, and guard

For `N` slices, set `e=floor(0.1*N)` and let the central eligible count be `m=N-2e`. If `m>=8`,
select, for `j=0,...,7`,

\[
s_j=e+\left\lfloor j(m-1)/7+1/2\right\rfloor.
\]

If fewer than eight central slices are eligible, all eligible slices are used and the fallback
is recorded. All unselected and edge slices form an explicit non-adaptation evaluation subset.
Selection consumes positions only, never images, anatomy, filenames, or quality metrics.
The primary image endpoint uses the complete reconstructed volume, including both adaptation and
non-adaptation slices. The two subsets are reported separately as secondary transfer/memorization
diagnostics. A bound slice-role manifest records the volume slice count, all three index sets,
selector version, and a per-volume hash before the expected design is sealed.

Only one volume-shared 32-D residual latent is optimized; the operator encoder, backbone,
sensitivity estimator, FiLM/DC heads, and preprocessing statistics remain frozen. Development
defaults are Adam, learning rate 0.01, latent L2 0.001, gradient clip 1, and at most 20 steps,
with guard checks every two steps. Every reached checkpoint is compared with the strict global
guard minimum. Patience is three consecutive checks without a new strict global minimum. The
0.1% relative margin is applied only once after optimization, comparing the best adapted guard
checkpoint with `u=0`; failure to cross it deploys `u=0`. Both best and selected checkpoints are
recorded.

## Development-only guard validity

The guard proxy is audited only on the development split and only after adaptation has returned.
Every reached guard checkpoint, including `u=0`, retains a detached in-memory residual snapshot.
The target is then used offline to reconstruct and score those fixed candidates; it cannot alter
optimization, stopping, the best-guard checkpoint, the acceptance gate, or rollback. This
target-bearing evaluator is a separate entry point and is absent from formal test execution.

For checkpoint (j), guard score is the relative reduction from the step-zero gamma loss, and
true harm delta is the relative NMSE increase from the step-zero reconstruction. Step zero defines
the baseline and is excluded from candidate-level association, discrimination, confusion,
utility, and risk-coverage calculations. The precommitted development report contains Spearman
association between guard score and negative NMSE harm delta, tie-aware AUROC for distinguishing
non-harm from material harm, false-acceptance and false-rejection rates, accepted fraction, mean
accepted gain, retained positive gain, and a risk-coverage curve. Material harm remains a strict
NMSE increase above 10%; guard acceptance reuses the adaptation protocol's strict 0.1% relative
improvement margin.

False acceptance is the number of accepted candidates with material harm divided by all accepted
candidates. False rejection is the number of rejected candidates without material harm divided by
all rejected candidates. The report stores both numerators and denominators; a zero denominator is
reported as unavailable rather than converted to zero.

Single-class AUROC and constant-input correlation are reported as unavailable with denominators
and reasons, never as zero. The JSON report is schema validated and bound to a canonical
checkpoint-row CSV. These diagnostics test whether the proxy is useful; they do not certify image
quality. Weak association, poor harm discrimination, or unfavorable false-acceptance behavior
must remain visible and restrict the claim.

## Operators, seeds, and metric contract

Source training uses VDR `(R, ACS)=(4,8%)` and `(6,6%)`. Half of training examples use the
prespecified split-robust augmentation: the conditioner sees the full acquisition mask while
20% of non-ACS acquired lines are removed from input/data consistency; ACS is never removed.
The current source-only candidate configuration fixes six cascades, latent width 32, regularizer
widths 24/32, a two-layer operator encoder with hidden width 24 and kernel size 5, FiLM strength
0.1, and DC base/minimum/maximum/modulation-bound values 0.1/0.0001/1.0/0.5. These behavior
scalars enter both the source configuration and architecture signature; matching tensor shapes
alone are insufficient checkpoint identity. The candidate further fixes Adam with learning rate
`0.001` and no weight decay, gradient clipping at 1,
at most 50 epochs or 100,000 optimizer steps, and development-L1 early stopping with patience
eight. It is stored separately so source training cannot read any development-operator or sealed
test table; its semantic hash and exact bytes must both be bound by the final protocol seal.
Training seeds are `104729`, `130363`, and `155921`; planned evaluation-mask seeds are `314159`
and `271828`. Development conditions D0--D2 are the only source for tuning.

After all eligibility, model, analysis, and provenance checks pass, sealed testing uses C0 VDR
`(4,8%)`, C1 VDR `(8,4%)`, C2 bounded-jitter equispaced `(4,8%)`, and C3 bounded-jitter
equispaced `(8,4%)`. C1--C3 form the primary shift composite; C0 is the ID safety condition.

Image metrics use `reconstruction_rss` and magnitude predictions. Both are center-cropped to the
target-width square. NMSE pools squared error and reference energy over the full volume. PSNR
uses pooled volume MSE and the maximum of the cropped reference volume. SSIM is computed per
slice with that same volume-level data range, then averaged without slice weights. Missing-k
NMSE pools complex error and reference energy on the realized acquisition-mask complement.
Zero reference energy, invalid shapes, NaN, and negative infinity are explicit failures. Exact
reconstruction retains the conventional PSNR of positive infinity in memory and is serialized
as a null numeric value plus an explicit infinity flag. Exact zero NMSE makes the prespecified
log-NMSE confirmatory contrast not evaluable rather than being silently floored. Slice-role
eligibility is frozen in the bound manifest.

## Scientific and method-validity failures

The operator-conditioning contribution is unsupported if P does not improve over B4 or if the
interaction is not in the prespecified beneficial direction. Residual adaptation is unsupported
if P does not beat B5 by both the 3% meaningful threshold and interval rule. Reliability wording
is controlled by the conservative material-harm rule: in every locked OOD condition and the
primary composite, the volume-cluster-bootstrap 95% upper confidence bound for the fraction of
volume-by-training-seed cells with more than 10% NMSE degradation must not exceed 10%. The
observed numerator, denominator, point fraction, and interval are all reported, but the point
fraction alone cannot pass this claim gate. Reliability claims also fail if C0 violates the 2%
no-harm bound. Upper-tail q90,
rollback, execution-fallback, and failure rates are prespecified descriptive secondary outcomes,
not thresholded reliability gates. Any measurement leakage, target-guided test
tuning, patient/group overlap, unexplained missing cell, unequal measurement budget, or silent
run deletion invalidates the affected experiment rather than becoming an exclusion.

## Governance boundary

No fastMRI file may be used until lawful access and the applicable DUA/institutional conditions
are documented locally. Raw data, access URLs, identifying metadata, and restricted files must
not be redistributed. This work is for reconstruction research only and makes no clinical safety
or diagnostic-performance claim. Human authors must verify citations, governance, declarations,
authorship, and every manuscript result before submission.
