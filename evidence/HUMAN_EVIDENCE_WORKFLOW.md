# Human evidence workflow before formal sealing

Status: instructions only. This file is not an authorization, ethics determination, sensitivity
result, or seal artifact.

The software can bind bytes, enforce schemas, recompute numerical decisions, and prove that a
declared development access log does not overlap the sealed-test IDs in the bound split. It cannot
decide whether a data-use agreement applies, whether an institutional determination is sufficient,
whether an observation is scientifically authentic, or whether an author is accountable. Those
decisions remain human responsibilities.

## 1. Private governance evidence

Keep the five source records under `evidence/private/` or another access-controlled local location:

1. official dataset-release/version evidence;
2. the accepted terms or DUA and version;
3. the institutional IRB/ethics/data-governance determination;
4. the named access authorization;
5. retention, redistribution, and aggregate-publication rules.

Prepare a metadata JSON that matches `schemas/data_governance_attestation.schema.json` except that
it omits `manifest_sha256` and each nested `evidence_sha256`. Identifiers must be non-secret audit
identifiers, not names, emails, paths, credentials, patient IDs, or DUA text. The accountable human
sets the decision and review metadata only after reading the actual records.

Build the path-free attestation:

```powershell
uv run python scripts/build_governance_attestation.py `
  --metadata '<human-reviewed governance metadata JSON>' `
  --dataset-release-evidence '<private release record>' `
  --terms-or-dua-evidence '<private terms/DUA record>' `
  --institutional-determination-evidence '<private institutional record>' `
  --access-authorization-evidence '<private authorization record>' `
  --retention-and-disclosure-evidence '<private retention/disclosure record>' `
  --output '<new path-free governance attestation JSON>'
```

The command uses exclusive creation. A schema-valid `authorized` result proves only that the exact
private bytes and human declarations were bound; it does not replace legal or ethics review.

## 2. Full role split and sensitivity-development access

The formal split manifest must explicitly and disjointly enumerate source-training,
source-development, TTA-development, and sealed-test acquisition-volume IDs. If no authorized
patient grouping key exists, retain `analysis_unit=acquisition_volume`,
`patient_disjointness=unverified_without_authorized_grouping_key`, and the patient-dependence
limitation. Do not infer a patient identity from a released filename.

Sensitivity-estimator validation must run through an instrumented reader that records every
accessed pseudonymous volume ID. The raw development ledger must exactly cover all and only the
TTA-development IDs and contain one finite observation for each acceptance endpoint and volume.
It must never access a sealed-test ID. The acceptance plan must be time-stamped before the
observations and specify only development-approved endpoints, directions, aggregations, and
thresholds.

After the final protocol configuration, implementation manifest, and full split artifact are
fixed, build both sensitivity artifacts atomically:

```powershell
uv run python scripts/build_sensitivity_validation.py `
  --protocol-config configs/protocol.yaml `
  --implementation-manifest '<implementation manifest>' `
  --data-split-manifest '<full role-split manifest>' `
  --raw-development-ledger '<instrumented raw TTA-development ledger>' `
  --acceptance-plan '<predeclared sensitivity acceptance plan>' `
  --ledger-output '<new bound sensitivity-development ledger>' `
  --validation-output '<new recomputed sensitivity validation manifest>'
```

The builder recomputes endpoint means and the accept/reject decision. A rejected candidate remains
an engineering default and blocks formal use; thresholds must not be changed after observations to
force acceptance.

## 3. Statistical calibration

The fixed-seed, acquisition-volume procedure must be calibrated at the exact unique volume count
in the planned design. Run all fixed-conditional generators and the mandatory random-seed
superpopulation stress scenario specified in `configs/protocol.yaml`. Low-repetition smoke output
is diagnostic only. A responsible statistician must review the content-addressed outputs against
the predeclared Wilson-interval criteria; the stress scenario cannot authorize a training-seed
population claim.

Do this only after the final protocol bytes, expected-design manifest, and strict implementation
manifest exist. Set `$nVolumes` to the exact number of unique acquisition-volume IDs in that
expected design; do not choose it from a favorable simulation result. The following six runs are
the complete locked design. Their simulation counts, resampling counts, data-generating scales,
and RNG seeds must not be changed after any output is inspected.

```powershell
$nVolumes = <exact unique volume count from expected design>
$calibrationDir = '<new private calibration-output directory>'
$scenarios = @(
  @{Generator='gaussian'; Target='fixed_conditional'; Seed=420101},
  @{Generator='gaussian'; Target='random_superpopulation_stress'; Seed=420102},
  @{Generator='student_t3'; Target='fixed_conditional'; Seed=420201},
  @{Generator='student_t3'; Target='random_superpopulation_stress'; Seed=420202},
  @{Generator='centered_lognormal'; Target='fixed_conditional'; Seed=420301},
  @{Generator='centered_lognormal'; Target='random_superpopulation_stress'; Seed=420302}
)

foreach ($scenario in $scenarios) {
  $artifact = Join-Path $calibrationDir "$($scenario.Generator)-$($scenario.Target).json"
  uv run --extra dev --extra analysis python scripts/simulate_inference_calibration.py `
    --simulations 2000 `
    --volumes $nVolumes `
    --training-seeds 3 `
    --bootstrap-replicates 2000 `
    --permutations 5000 `
    --confidence-level 0.95 `
    --family-wise-alpha 0.05 `
    --volume-effect-sd 0.03 `
    --seed-effect-sd 0.03 `
    --volume-seed-effect-sd 0.02 `
    --distribution $scenario.Generator `
    --seed-target $scenario.Target `
    --pvalue-method studentized_wild_bootstrap `
    --rng-seed $scenario.Seed `
    --output $artifact
}
```

An accountable statistician must then create a local reviewer-metadata JSON containing only
`reviewer_id`, `reviewer_role`, `reviewed_at_utc`, and
`human_statistical_review_completed`. The identifiers must be non-secret audit identifiers, the
timestamp must be UTC, and the completion flag may be true only after all six exact artifacts have
been reviewed. Build the derived evidence once:

```powershell
uv run --extra dev --extra analysis python scripts/build_inference_calibration_evidence.py `
  --project-root . `
  --protocol-config configs/protocol.yaml `
  --expected-design '<expected-design manifest>' `
  --implementation-manifest '<implementation manifest>' `
  --reviewer-metadata '<human statistician review metadata JSON>' `
  --scenario gaussian fixed_conditional "$calibrationDir/gaussian-fixed_conditional.json" `
  --scenario gaussian random_superpopulation_stress "$calibrationDir/gaussian-random_superpopulation_stress.json" `
  --scenario student_t3 fixed_conditional "$calibrationDir/student_t3-fixed_conditional.json" `
  --scenario student_t3 random_superpopulation_stress "$calibrationDir/student_t3-random_superpopulation_stress.json" `
  --scenario centered_lognormal fixed_conditional "$calibrationDir/centered_lognormal-fixed_conditional.json" `
  --scenario centered_lognormal random_superpopulation_stress "$calibrationDir/centered_lognormal-random_superpopulation_stress.json" `
  --output '<new inference-calibration evidence JSON>'
```

The evidence builder recomputes the Wilson-bound decisions and binds the exact protocol,
implementation, expected design, and scenario bytes. An `accepted` artifact is required for formal
execution, but it is not evidence that the assumed simulation distributions describe all future
MRI data or that three named training seeds form an inferential population.

## 4. Finalization order

The intended one-way order is:

1. finish development without sealed-test target inspection;
2. build the draft slice-role and expected-design manifests from structural metadata only;
3. resolve governance, full split, source checkpoints, central ablations/strong comparators, and
   the complete statistical-calibration design without running the sealed-test reconstruction;
4. finalize every scientific field and future seal-requirement path in `configs/protocol.yaml`, then set
   `status: sealed` and `sealed_test_locked: true` without changing the design axes;
5. build the strict implementation manifest from those final repository bytes;
6. run the six exact statistical-calibration scenarios and build the human-reviewed, recomputed
   inference-calibration evidence bound to the expected design and implementation;
7. build the strict environment snapshot bound to the implementation, lockfile, and final config;
8. build the sensitivity-development ledger and recomputed decision from the same final hashes;
9. create the protocol seal once; never overwrite any bound artifact;
10. run the target-free formal preflight before the first formal reconstruction.

If an artifact cannot be built without changing an earlier bound input, stop, revise while the
study is still a draft, regenerate all downstream artifacts, and obtain human approval again. Never
patch a sealed artifact after test results are visible.
