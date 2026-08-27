# SafeTTA-MRI: Measurement-Validated Low-Dimensional Test-Time Adaptation under Unseen MRI Sampling Operators

> Internal evidence-bound draft, 2026-08-18. Not submission-ready.
>
> Authors, affiliations, results, declarations, and final venue formatting are unresolved. Text marked RESULT REQUIRED or HUMAN VERIFICATION REQUIRED must not appear in a submitted version.

## Abstract

Deep accelerated MRI reconstruction can degrade when deployment uses a sampling operator not represented during source training, while unconstrained test-time updates can improve some volumes and harm others. We propose SafeTTA-MRI, which freezes the reconstruction network and adapts only a 32-dimensional volume-level residual latent. Acquired k-space is divided into disjoint reconstruction-input, optimization, and guard sets; held-out guard loss selects a checkpoint or rolls back to the frozen reconstruction. The guard is treated as an empirical risk proxy rather than a certificate. On development data, every reached checkpoint is evaluated against the fully sampled target only after adaptation has finished, enabling prespecified tests of guard-quality association, harmful-update AUROC, false acceptance, retained gain, and risk coverage without target-guided deployment. We will compare frozen, operator-conditioned, full-network TTA, low-dimensional TTA, and guarded low-dimensional TTA under held-out acceleration and mask-family shifts. RESULT REQUIRED: acquisition-volume count, paired NMSE effects with 95% intervals, harm and guard-diagnostic results, adaptation time, and peak memory. Conclusions will be limited to the acquisition settings evaluated.

## 1. Introduction

Accelerated MRI reconstructs an image from undersampled multi-coil k-space measurements and is naturally expressed as an inverse problem with an acquisition-dependent forward operator. Classical compressed sensing and parallel imaging, as well as learned variational and model-based networks, combine data fidelity with image priors to resolve the resulting ambiguity. [claim:C001] [evidence:E001,E002,E003,E004]

Learned reconstruction systems are commonly optimized for a limited collection of sampling patterns, acceleration factors, contrasts, anatomies, and scanner conditions. Published robustness studies report performance losses under distribution and acquisition changes, motivating both broader training distributions and explicit adaptation. [claim:C002] [evidence:E009,E019]

Two relevant research lines now overlap. First, universal or context-conditioned systems encode acquisition context, sampling masks, or forward operators to support multiple reconstruction tasks. Representative examples include MAC-ReconNet, MCI-HyperNet, mask-aware reconstruction, conditional learned iterative reconstruction, and neural-operator models that span undersampling patterns and resolutions. [claim:C003] [evidence:E011,E012,E015,E020,E021]

Second, physics-based self-supervision partitions acquired measurements so that withheld samples can supervise reconstruction without fully sampled targets. SSDU established this principle for database training; scan-specific fine-tuning, zero-shot self-supervision, test-time training, adaptive layers, and patient-level adaptation subsequently applied related signals at inference. [claim:C004] [evidence:E006,E007,E008,E009,E010,E013]

These precedents rule out a broad claim that operator-aware MRI adaptation is new. More recent systems also combine operator/noise awareness with self-supervised fine-tuning, hypernetworks with inference-time adaptation, or LoRA with MRI personalization. [claim:C005] [evidence:E014,E016,E017,E018]

This paper instead asks a narrower, falsifiable question: can extremely low-dimensional adaptation retain useful gains under unseen sampling operators while reducing harmful updates, and does held-out k-space loss identify those harmful candidates? SafeTTA-MRI separates a known operator descriptor \(z_0=E_\psi(\phi)\) from a volume-specific residual \(u_v\), updates only \(u_v\in\mathbb R^{32}\), and uses a held-out measurement guard to select or reject adaptation. Our planned contributions are:

1. a volume-shared, 32-dimensional residual latent update that leaves reconstruction weights and sensitivity estimation frozen;
2. a leakage-controlled three-way k-space adaptation procedure with explicit checkpoint selection and rollback;
3. a development-only, post-adaptation audit that quantifies whether guard improvement predicts true image-domain benefit or material harm;
4. a comparison against frozen, operator-conditioned, unguarded low-dimensional, and full-network adaptation baselines under prespecified operator shifts.

These are hypotheses to be tested, not established advantages.

## 2. Method

### 2.1 Forward model and scope

For volume \(v\), slice \(s\), and receiver coil \(c\), measurements follow

\[
y_{vsc}=P_{\Omega_\phi}\mathcal F(S_{vsc}\odot x_{vs})+\epsilon_{vsc},
\]

where \(x_{vs}\in\mathbb C^{H\times W}\), \(S_{vsc}\) is a coil-sensitivity map, \(\mathcal F\) is the two-dimensional Fourier transform, and \(P_{\Omega_\phi}\) selects acquired Cartesian phase-encoding lines. The associated operator and adjoint are

\[
A_{\phi,vs}x=
\{P_{\Omega_\phi}\mathcal F(S_{vsc}\odot x)\}_{c=1}^{C},
\]

\[
A_{\phi,vs}^{*}y=
\sum_{c=1}^{C}S_{vsc}^{*}\odot
\mathcal F^{-1}(P_{\Omega_\phi}y_c).
\]

The primary study treats

\[
\phi=(m_\Omega,R_{\mathrm{eff}},r_{\mathrm{ACS}})
\]

as the observed sampling-operator descriptor. Here \(m_\Omega\) is the full one-dimensional binary sampling mask, \(R_{\mathrm{eff}}\) is computed from the realized sampling rate, and \(r_{\mathrm{ACS}}\) is the autocalibration fraction. Noise changes are treated as likelihood shifts, while anatomy and contrast changes are treated as image-distribution shifts. Scanner or protocol changes are not labeled operator-only shifts.

### 2.2 Sampling-operator-conditioned unrolled SENSE network

For each phase-encode location \(j\), the operator encoder receives

\[
q_j=[m_\Omega(j),\,2j/(W-1)-1].
\]

A two-layer one-dimensional convolutional encoder (hidden width 24, kernel size 5) with global pooling is concatenated with \(\log R_{\mathrm{eff}}\) and \(r_{\mathrm{ACS}}\), yielding

\[
z_0=E_\psi(m_\Omega,\log R_{\mathrm{eff}},r_{\mathrm{ACS}})
\in\mathbb R^{32}.
\]

The reconstruction backbone is a compact six-cascade unrolled SENSE network. It is VarNet-like in using learned regularization interleaved with explicit multi-coil data consistency, but it is not presented as a faithful reproduction of the canonical VarNet architecture. In cascade \(k\), its regularizer bottleneck is modulated by

\[
h_k'=
\left[1+0.1\tanh\gamma_k(z)\right]\odot h_k
+0.1\tanh\beta_k(z),
\]

and its data-consistency step is

\[
\tau_k(z)=\tau_{\min}+(\tau_{\max}-\tau_{\min})
\sigma\!\left(\ell_k+\rho\tanh(a_k^\top z)\right).
\]

The implementation uses FiLM strength 0.1, \(\tau_{\min}=10^{-4}\), \(\tau_{\max}=1\), \(\rho=0.5\), and initializes \(\ell_k\) so that \(\tau_k(0)=0.1\). Both FiLM and data-consistency modulation are bounded to stabilize the identity-like initialization. Encoder, FiLM, and DC behavior scalars are part of the source configuration and architecture identity rather than implicit constructor defaults. These values remain development settings until the protocol is sealed. Sensitivity maps are estimated only from ACS lines and are shared across all matched comparisons.

Writing \(A_{\Theta,s}\) for the SENSE operator restricted to the network-input lines, the complete cascade is

\[
r_s^k=x_s^k-\tau_k(z)A_{\Theta,s}^{*}
\left(A_{\Theta,s}x_s^k-y_{s,\Theta}\right),
\qquad
x_s^{k+1}=r_s^k+D_{\theta_k}(r_s^k;z),
\]

initialized by \(x_s^0=A_{\Theta,s}^{*}y_{s,\Theta}\). Source training minimizes mean magnitude-L1 error against the center-cropped reconstruction_rss target after undoing the \(\Theta\)-only scale. The current sensitivity candidate zero-fills the centered ACS block, applies the centered orthonormal inverse FFT to each coil, and normalizes the resulting coil images pointwise by root-sum-square. It remains an engineering candidate until a sealed development-only validation accepts it.

### 2.3 Residual latent adaptation

For each test volume, SafeTTA-MRI introduces

\[
z_v=z_0+u_v,\qquad u_v^{(0)}=0,\qquad u_v\in\mathbb R^{32}.
\]

Only \(u_v\) is trainable at test time. The operator encoder, reconstruction network, FiLM heads, data-consistency heads, sensitivity estimator, and preprocessing statistics remain frozen. A single \(u_v\) is shared across all slices in a volume to restrict per-slice memorization.

This decomposition does not assert that \(u_v\) identifies a physical scanner parameter. It is a constrained residual latent whose value is learned from measurements.

### 2.4 Leakage-controlled measurement split

Following the self-validation principle in ZS-SSL, the acquired set is divided into

\[
\Omega=
\Theta\;\dot\cup\;\Lambda_{\mathrm{opt}}\;\dot\cup\;\Gamma_{\mathrm{guard}}.
\]

All ACS lines are assigned to \(\Theta\). Remaining acquired phase-encode lines are stratified into four bands by normalized \(|k_y|\) and assigned in the locked 70/20/10 proportions to \(\Theta\), \(\Lambda_{\mathrm{opt}}\), and \(\Gamma_{\mathrm{guard}}\), respectively. A condition is invalid rather than silently rebalanced if it cannot provide at least four optimization and two guard lines. Measurement values in \(\Theta\) are the only values available to the reconstruction input, normalization, sensitivity estimator, and every data-consistency layer. Values in \(\Lambda_{\mathrm{opt}}\) are used only for the adaptation gradient. Values in \(\Gamma_{\mathrm{guard}}\) never contribute to gradients and are used only for prespecified checkpoint selection and rollback.

Normalization uses one complex-magnitude RMS scale per slice, estimated only from that slice's \(\Theta\) values; source training and testing use the same unit. Coil sensitivities are likewise estimated per slice from ACS contained in \(\Theta\), whereas the adapted residual latent remains shared by the volume.

The full mask \(m_\Omega\) is known acquisition metadata and can be encoded, even though held-out measurement values cannot enter the network. This distinction is enforced by unit tests.

### 2.5 Adaptation loss and guard

Let a volume contain \(N\) slices. The selector reads positions only: it excludes \(e=\lfloor0.1N\rfloor\) positions at each edge from adaptation eligibility and, when the remaining \(m=N-2e\) positions contain at least \(k=8\) slices, selects

\[
s_j=e+\left\lfloor\frac{j(m-1)}{k-1}+\frac12\right\rfloor,
\qquad j=0,\ldots,k-1.
\]

Short volumes use every eligible central slice and record this fallback. All other slices remain in a prespecified non-adaptation subset. The primary endpoint uses every reconstructed slice in the volume; adaptation and non-adaptation subsets are secondary diagnostics. A sealed slice-role manifest stores these sets and their hashes. Let \(\mathcal C_v\) denote the resulting adaptation set. Reconstruction from \(\Theta\) is

\[
\hat x_s(u)=
f_\theta(y_{s,\Theta},M_\Theta,S_s;M_\Omega,z_0+u).
\]

We optimize

\[
\mathcal L_{\mathrm{opt}}(u)=
\frac{1}{|\mathcal C_v|}
\sum_{s\in\mathcal C_v}
\frac{
\|P_{\Lambda_{\mathrm{opt}}}\mathcal F S_s\hat x_s(u)
-y_{s,\Lambda_{\mathrm{opt}}}\|_2^2
}{
\|y_{s,\Lambda_{\mathrm{opt}}}\|_2^2+\varepsilon
}
+\lambda_u\frac{\|u\|_2^2}{32}.
\]

Here \(S_s\) denotes the complete coil-map set, each norm aggregates complex residuals over coils and held-out frequencies, and \(\varepsilon=10^{-8}\). The development candidate uses \(\lambda_u=10^{-3}\).

The optimizer, learning rate, regularization, step budget, guard frequency, checkpoint set, and rollback margin are fixed on a development set before sealed testing. The candidate set includes \(u=0\). Every reached guard checkpoint is compared with the strict global minimum; patience counts consecutive checks without a new global minimum. The margin is applied only once after optimization, between the best adapted checkpoint and the unadapted baseline. An adapted checkpoint is deployed only if it crosses that locked relative margin; otherwise the method returns \(u=0\). Audit output distinguishes the best proxy checkpoint from the checkpoint actually selected for deployment.

After selection, the final image is reconstructed once from all acquired measurements:

\[
\hat x_{vs}^{\mathrm{final}}=
f_\theta(y_{vs,\Omega},M_\Omega,S_{vs};M_\Omega,z_0+u_v^\star).
\]

Guard improvement is only a measurement-proxy criterion. It does not guarantee image-domain improvement or accuracy in unmeasured k-space.

### 2.6 Development-only guard validity audit

The deployment algorithm never receives a fully sampled target. On development data only, we
retain detached residual snapshots for \(u=0\) and every reached guard checkpoint. After
adaptation returns and the deployed checkpoint is fixed, a separate evaluator reconstructs each
candidate and computes its true NMSE and PSNR. Step zero supplies the per-volume baseline but is
excluded from candidate-level statistics.

We define guard score as relative held-out-loss reduction and harm delta as relative NMSE increase
from step zero. Prespecified diagnostics are Spearman association with negative harm delta,
tie-aware AUROC for distinguishing non-harm from greater-than-10% material harm, false-acceptance
and false-rejection rates at the deployment margin, accepted fraction, mean accepted NMSE gain,
retained positive gain, and risk coverage. Missing classes or constant inputs are reported as not
estimable. This audit can falsify the guard rationale; it cannot certify unmeasured anatomy or
clinical safety.

## 3. Experimental protocol

### 3.1 Data and governance

The primary candidate dataset is NYU fastMRI multi-coil knee. Dataset access requires the current NYU fastMRI Data Sharing Agreement; the data cannot be redistributed and are not approved for clinical use. [claim:C006] [evidence:E005,E022]

HUMAN VERIFICATION REQUIRED: institutional data-governance or ethics determination, access holder, dataset version, access date, exact train/development/test manifests, exclusions, and retention requirements.

The official fastMRI loader documentation describes each HDF5 file as one MR acquisition. We therefore make acquisition-volume-disjoint splits and keep every slice from an acquisition in one split. The released filename is not treated as a verified patient identifier; patient-disjointness and cross-volume independence remain unverified unless an authorized linkage key is available. Acquisition volume is therefore the prespecified analysis unit, not a verified patient-level independent unit. Slices, mask seeds, and test-time split seeds are nested technical repetitions. [claim:C007] [evidence:E023]

### 3.2 Acquisition shifts

Source training uses variable-density random Cartesian masks with \((R,\mathrm{ACS})=(4,8\%)\) and \((6,6\%)\). Half of training minibatches use split-robust augmentation: the conditioner receives full \(M_\Omega\), while the reconstruction input and data-consistency path receive a randomly thinned \(M_\Theta,y_\Theta\).

The current source-only configuration uses six cascades with 24/32 regularizer channels, Adam at \(10^{-3}\), gradient clipping at 1, a 100,000-step/50-epoch cap, and development magnitude-L1 checkpoint selection with patience eight. The final sealed protocol binds both its semantic hash and exact source bytes.

After development choices are frozen, sealed testing uses:

- C0: VDR, \(R=4\), ACS 8% — in-distribution safety;
- C1: VDR, \(R=8\), ACS 4% — acceleration/calibration extrapolation;
- C2: bounded-jitter equispaced, \(R=4\), ACS 8% — family shift;
- C3: bounded-jitter equispaced, \(R=8\), ACS 4% — compound shift.

Synthetic noise or anatomy/contrast experiments are secondary and are not pooled into the operator-only primary endpoint.

### 3.3 Matched factorial comparison

All four core cells use the same conditioned unrolled SENSE backbone, source masks, raw parameter count, and training budget. The control initializer contains the same mask-encoder architecture as the spatial initializer but always receives the version-1 width-64 descriptor with every fourth line and a centered four-line ACS block; consequently it is invariant to the observed test operator without introducing a high-dimensional unused parameter table:

| Operator initializer | Test-time update | ID |
|---|---|---|
| fixed-descriptor encoder \(E_\psi(\phi_{\mathrm{fixed}})\) | none | B3 |
| fixed-descriptor encoder \(E_\psi(\phi_{\mathrm{fixed}})\) | 32D latent | B4 |
| spatial encoder \(E_\psi(\phi)\) | none | B5 |
| spatial encoder \(E_\psi(\phi)\) | 32D latent | P (SafeTTA-MRI) |

Within each training seed, B3 and B4 load the identical fixed-descriptor source checkpoint, while B5 and P load the identical spatial-encoder source checkpoint. This factorial estimates the conditioning effect, adaptation effect, and their interaction. The implemented context baselines are a zero-filled SENSE adjoint and smoothed complex TV-SENSE. Before submission, at least one reproducible external MRI reconstruction or adaptation baseline must be selected and evaluated under the same measurements and target-isolation rules; it is not currently implemented and is not represented as a repository capability.

### 3.4 Outcomes and statistical analysis

The acquisition volume is the analysis unit under an explicit unverified-patient-dependence limitation. For method \(m\), training seed \(t\), condition \(c\), and mask-seed set \(\mathcal R\), first define the arithmetic technical-repeat mean

\[
\bar N_{m,vtc}=|\mathcal R|^{-1}\sum_{r\in\mathcal R}
\mathrm{NMSE}_{m,vtcr}.
\]

The P-versus-\(j\) unit-level composite contrast is then

\[
d^{(j)}_{vt}=\frac{1}{3}\sum_{c\in\{C1,C2,C3\}}
\left[\log\bar N_{P,vtc}-\log\bar N_{j,vtc}\right].
\]

Mask repetitions are thus equally aggregated before the log contrast, and conditions are equally weighted. The three named training seeds are fixed, prespecified algorithmic repeats rather than a sampled training-seed population. For the primary estimand we first compute

\[
\tilde d^{(j)}_v=\frac{1}{3}\sum_{t=1}^{3}d^{(j)}_{vt},
\]

then report \(\exp(\operatorname{mean}_v\tilde d^{(j)}_v)-1\). Its 95% interval uses 10,000 paired acquisition-volume bootstrap resamples; training checkpoints are held fixed in every resample. Inference therefore targets the acquisition-volume population conditional on those three checkpoints, not a hypothetical training-seed population. Per-seed effects, their range, and their standard deviation are descriptive. The confirmatory family contains P versus B5, P versus B4, and the factorial interaction

\[
I=(P-B5)-(B4-B3),
\]

all on the log-NMSE scale. A two-sided studentized wild-bootstrap test is applied to the same seed-averaged volume contrasts, and all three p-value-based confirmatory gates use Holm-adjusted values. The original paired sign-flip test is retained only as a symmetry-dependent sensitivity analysis. The primary P-versus-B5 claim additionally requires an observed point improvement of at least 3%, a 95% interval excluding no improvement, and its Holm-adjusted test gate; the 3% filter is not a confidence statement that the population effect exceeds 3%. C0 is evaluated separately as a no-harm estimand whose central 95% interval upper endpoint must not exceed 2% degradation. B5-versus-B3 is reported as a prespecified secondary conditioning estimate with the same volume-only bootstrap interval, outside the confirmatory Holm family. The exact procedure must pass prespecified synthetic type-I, family-wise-error, and marginal-coverage diagnostics before sealing. Before execution, an immutable expected-design manifest enumerates every planned volume-by-condition-by-mask-seed-by-training-seed-by-method identity and binds its slice-role hash, but no observed result; method properties and the permitted failure action are locked once in the seal-bound protocol configuration. A separate post-run terminal manifest is deterministically materialized from the append-only ledger and binds exactly one terminal outcome to each planned cell without rewriting the sealed design. The measurement-split seed is deterministically derived from the volume, condition, and mask seed rather than treated as another replication axis. A prespecified execution failure that successfully deploys the matching frozen reconstruction remains an intention-to-deploy outcome and contributes its frozen metrics; fallback use is reported separately. A pending, duplicate, unexplained missing, or failed cell with no deployed output makes the affected estimand not evaluable.

The locked image-metric convention mirrors the archived fastMRI evaluator's target-width square crop, whole-volume NMSE and PSNR, and slice-wise SSIM using one reference-volume maximum as the data range. [claim:C008] [evidence:E025]

Both prediction and `reconstruction_rss` target are therefore center-cropped to the target-width square; the target is magnitude-valued; NMSE pools squared error and reference energy over the full volume; PSNR uses pooled volume MSE and the maximum of the cropped reference volume as data range; and SSIM is computed per slice with that same volume-level data range before an unweighted within-volume mean. Missing-k NMSE pools complex error and reference energy only over the complement of the realized acquisition mask. Zero-reference, perfect-reconstruction serialization, and exact-zero log-NMSE rules are fixed before sealing.

Secondary outcomes are volume-level PSNR, SSIM, missing-k NMSE, condition-specific material-harm rate, upper-tail q90 relative degradation, adaptation-only time, frozen-inference time, peak-memory ratio, execution-fallback rate, and failure rate. Raw negative adaptation means any positive NMSE change; material harm means more than 10% NMSE degradation; normal guard rollback, execution fallback, and failure are separate events. Material-harm reporting includes the observed numerator/denominator, point fraction, and volume-cluster-bootstrap interval. Reliability wording requires the 95% upper confidence bound—not only the observed fraction—to remain at or below 10% separately for C1, C2, C3, and the composite. These operational rates retain the prespecified volume-by-fixed-seed cell denominator after mask-seed aggregation and are not used to infer a training-seed population. Failed runs, normal guard checkpoint selection, execution fallback, NaN, and out-of-memory events are distinguished in the run ledger.

Guard-proxy validity is reported separately from the sealed-test efficacy family. The development
artifact includes checkpoint-level Spearman association, harmful-update AUROC, false acceptance
and rejection, accepted fraction, retained positive gain, and risk-coverage coordinates overall
and by acquisition condition. These descriptive diagnostics do not enter checkpoint selection or
the confirmatory Holm family.

## 4. Results

RESULT REQUIRED. This section will be populated only from a verified formal analysis and its immutable report bundle. The renderer independently binds the analysis, result bundle, raw outcomes, metrics, and resources; it rejects a non-evaluable analysis or hash drift, but preserves scientifically negative `fail` outcomes. It emits machine-readable tables, figure data/selection, and a LaTeX fragment without exporting MRI images. Accountable authors must still verify every displayed value and interpretation.

Required primary table:

| Method | C0 NMSE | C1 NMSE | C2 NMSE | C3 NMSE | Composite relative change | Raw-negative rate | Material-harm n/N [95% CI] | Time/volume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-filled SENSE adjoint (implementation required) | — | — | — | — | — | n/a | n/a | — |
| Smoothed complex TV-SENSE (implementation required) | — | — | — | — | — | n/a | n/a | — |
| B3 Fixed descriptor, frozen | — | — | — | — | — | n/a | n/a | — |
| B4 Fixed descriptor + TTA | — | — | — | — | — | — | — | — |
| B5 OpCond, frozen | — | — | — | — | reference | n/a | n/a | — |
| P (SafeTTA-MRI) | — | — | — | — | — [95% CI —, —] | — | —/— [—, —] | — |

Required figures:

1. method/data-flow diagram that makes the \(\Theta,\Lambda,\Gamma\) separation explicit;
2. conditioning-by-TTA interaction plot with volume-level paired distributions;
3. quality-versus-adaptation-time Pareto curve;
4. guard risk-coverage and held-out-score versus true-NMSE-change plots from development data;
5. representative and worst-case images with error maps whose volume/condition selections come from the bound deterministic rule; actual image export additionally requires the applicable data-use, privacy, and publication review.

No value may be selected or rounded manually from console output.

## 5. Discussion

RESULT REQUIRED. The discussion will answer the following conditional questions:

- What was the prespecified secondary B5-versus-B3 conditioning effect and uncertainty?
- Did residual adaptation improve over conditioning-only?
- Was the complete method better than matched-budget generic latent TTA?
- Did guard-gated deployment meet the prespecified condition-specific harm and C0 no-harm gates, and what did the descriptive q90, rollback, execution-fallback, and failure rates show?
- Did performance depend on mask family, acceleration, ACS fraction, or their interaction?
- How strongly did guard score associate with true NMSE change, how well did it discriminate material harm, and what false-acceptance and retained-gain tradeoff resulted?
- Which volumes or structures deteriorated?

Anticipated limitations that remain valid regardless of outcome include retrospective Cartesian undersampling, one principal dataset, proxy image-quality metrics without a reader study, imperfect coil-sensitivity estimation, and the inability of measured k-space consistency to certify unmeasured anatomy. Clinical safety or diagnostic benefit cannot be inferred.

## 6. Conclusion

RESULT REQUIRED. The conclusion must be limited to the prespecified operator shifts and supported volume-level estimates. If P (SafeTTA-MRI) does not outperform both B5 and B4, or the prespecified interaction is unsupported, the conclusion must report that the proposed decomposition did not demonstrate incremental value under the tested conditions.

## Compliance and declarations

- Data governance/ethics: HUMAN AUTHOR REQUIRED.
- Funding and sponsor role: HUMAN AUTHOR REQUIRED.
- Competing interests: HUMAN AUTHOR REQUIRED.
- Author contributions: HUMAN AUTHOR REQUIRED.
- Code/model/data availability: HUMAN AUTHOR REQUIRED; do not promise unrestricted fastMRI redistribution.
- AI assistance disclosure: HUMAN AUTHOR REQUIRED according to current IEEE/venue policy.

## References

See `references.bib`. All bibliographic metadata and claim support require final human verification.
