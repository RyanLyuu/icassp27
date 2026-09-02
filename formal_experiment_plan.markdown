# SafeTTA-MRI Formal Experiment Execution Plan

## 1. Scope and locked question

The formal study evaluates one fixed reconstruction model and one fixed TTA procedure. It does
not compare or select multiple TTA methods. The primary target is volume-condition-level
`delta_psnr_db = PSNR_TTA - PSNR_No-TTA`; `delta_ssim` and `delta_nmse` are auxiliary outcomes.

The three acquisition conditions are locked to:

| Condition | Mask | Acceleration | ACS | Intended comparison |
|---|---|---:|---:|---|
| `random_r4` | variable-density random | 4 | 8% | anchor |
| `random_r6` | variable-density random | 6 | 6% | acceleration severity |
| `equispaced_r4` | jittered equispaced | 4 | 8% | sampling pattern |

All conditions use the same 85 pseudonymous volumes and the same five-slice central subset.

## 2. Baseline lock

The runner must use the following unchanged protocol from `configs/study.yaml`:

- Joint supervised/self-supervised knee VarNet from the ICML 2022 official repository.
- Official repository commit `761d82233e38c05645eb97adbd3bfeca8a93889a`.
- Checkpoint SHA-256 `0753fa9723e4321fcb99ae961d685929c7fccfe559e9bd450d80901ee366af87`.
- Twelve cascades and approximately 29.45M parameters.
- BART `ecalib -d0 -m1`; RSS sensitivity fallback is forbidden in formal runs.
- Per-slice adaptation of all model parameters with Adam, learning rate `1e-4`.
- Maximum 2500 epochs, 5% acquired-sample self-validation, 100-epoch sliding-window stop.
- Exactly five central slices aggregated to a volume-level record.

No formal command may use `--allow-pilot`, `--ttt-max-epochs`, or `--ttt-window-size`.

## 3. Reusable results and missing work

Source ledger: `runs/rq2-115.jsonl` (read-only).

| Condition | Reusable | Required | Missing |
|---|---:|---:|---:|
| `random_r4` | 85 | 85 | 0 |
| `random_r6` | 30 | 85 | 55 |
| `equispaced_r4` | 0 | 85 | 85 |
| Total | 115 | 255 | 140 |

The checked-in cohort is `manifests/formal_cohort.csv`. The exact work queue is
`manifests/missing_ttt_jobs.csv`; it must contain 140 jobs before the new run and zero jobs after
the final merge. `manifests/formal_cohort_status.json` is the machine-readable readiness gate.

Existing 115 records remain eligible for RQ1, RQ2, selective TTA, and volume-aggregated trajectory
analysis. They do not contain original-source slice indices, per-slice stopped epochs, per-slice
final validation losses, experiment git commit, config hash, or the separately preregistered
high-frequency-energy property. Audit fields must remain marked as legacy unavailable. They must
not be fabricated and the 115 TTA jobs must not be rerun merely to fill audit columns. The missing
high-frequency property is recovered by a No-TTA-only sidecar pass described below; this pass does
not execute adaptation or alter any historical metric.

For new jobs, ledger schema v2 records mask seed, staged central-slice indices, each slice's stopped
epoch and final validation loss, TTA wall clock, checkpoint hash, official commit, experiment code
commit, and config hash. It also records analysis-only high-frequency energy without changing the
locked 8 acquisition + 7 initial + 15 measurement predictor features.

## 4. Compute estimate

The current 115 records average approximately 15.1 minutes of cumulative worker time per
volume-condition. The missing 140 jobs represent approximately 35 GPU-worker hours.

- RTX 5090 24GB with four previously validated concurrent workers: 11-13 wall-clock hours.
- No-TTA-only high-frequency sidecar backfill for 115 reusable records: approximately 0.5-1.5 hours.
- Ledger merge, 5000-replicate analyses, tables, and figures: approximately 0.5-2 hours.
- Reserve 16 hours for the normal run and 20 hours to absorb long-tail early stopping and I/O.

Do not raise concurrency above four without a separate memory smoke test. A failed worker is
resumed from its own JSONL ledger; completed keys are skipped.

## 5. Remote preflight

Run from a clean checkout of the committed experiment code. Do not place SSH credentials, the
private ID salt, raw paths, HDF5 files, checkpoints, or output ledgers in git.

```bash
cd /root/autodl-tmp/SafeTTA-MRI
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR=/tmp/mba_mri_matplotlib
export MBA_MRI_ID_SALT='<same-private-salt-used-for-the-115-record-cohort>'

python -m pip install -e '.[formal]'
git status --short
git rev-parse HEAD
python -m pytest -q -p no:cacheprovider
python -m formal_experiments.build_manifest \
  --config configs/formal_experiments.yaml \
  --ledger runs/rq2-115.jsonl \
  --manifest manifests/formal_cohort.csv \
  --missing-manifest manifests/missing_ttt_jobs.csv \
  --status manifests/formal_cohort_status.json
```

Verify before GPU execution:

- `missing_records` equals 140.
- Completed counts are 85, 30, and 0 for `random_r4`, `random_r6`, and `equispaced_r4`.
- All 85 cohort IDs resolve from the staged HDF5 set under the same private salt.
- The checkpoint hash check and BART path check pass.
- The checkout is clean so the recorded experiment commit is unambiguous.

## 6. GPU execution

Divide the 85 staged central-five HDF5 volumes across four disjoint data directories. The shard
builder uses hardlinks because the fastMRI reader intentionally rejects symbolic links, balances
workers by missing volume-condition job count, and fails if any cohort volume is absent:

```bash
python scripts/prepare_formal_shards.py \
  --data-root /root/autodl-tmp/central5_all \
  --volume-id-root /root/autodl-tmp/central5_all \
  --missing-manifest manifests/missing_ttt_jobs.csv \
  --output-root /root/autodl-tmp/formal_shards \
  --workers 4
```

Keep the original cohort root in `--volume-id-root` so pseudonymous IDs remain stable across
worker directories.

Launch one process per worker directory, each with its own append-only output ledger. Example for
worker 0:

```bash
python scripts/run_oracle_study.py \
  --data-root /root/autodl-tmp/formal_shards/worker_0 \
  --volume-id-root /root/autodl-tmp/central5_all \
  --partitioned-run \
  --cohort-manifest manifests/missing_ttt_jobs.csv \
  --checkpoint /root/autodl-tmp/ttt_for_deep_learning_cs/varnet_model_checkpoints/varnet_model_checkpoints/knee_with_self_supervision.pt \
  --official-repo /root/autodl-tmp/ttt_for_deep_learning_cs \
  --bart /root/autodl-tmp/tools/bart-0.9.00/usr/bin/bart \
  --study-config configs/study.yaml \
  --output runs/formal_worker_0.jsonl \
  --device cuda
```

Repeat for workers 1-3. The missing-job manifest restricts execution to the 55 `random_r6` and 85
`equispaced_r4` records. It prevents accidental `random_r4` reruns and excludes `random_r8`,
`equispaced_r8`, scanner, center, and natural-shift extensions.

After all four workers become stable, monitoring can stop. Before shutting down the instance,
confirm all worker processes exited successfully and copy the four JSONL files plus logs back to
the project workspace.

Backfill the one analysis-only property that was not stored in schema v1. This command performs
only the frozen No-TTA reconstruction; it never invokes `run_official_ttt`:

```bash
python scripts/backfill_repairability_features.py \
  --data-root /root/autodl-tmp/central5_all \
  --volume-id-root /root/autodl-tmp/central5_all \
  --cohort-manifest manifests/formal_cohort.csv \
  --checkpoint /root/autodl-tmp/ttt_for_deep_learning_cs/varnet_model_checkpoints/varnet_model_checkpoints/knee_with_self_supervision.pt \
  --official-repo /root/autodl-tmp/ttt_for_deep_learning_cs \
  --bart /root/autodl-tmp/tools/bart-0.9.00/usr/bin/bart \
  --study-config configs/study.yaml \
  --output runs/legacy_repairability_sidecar.csv \
  --device cuda
```

## 7. Merge and hard readiness gate

Merge by rebuilding the formal manifest from the immutable old ledger and all new worker ledgers:

```bash
python -m formal_experiments.build_manifest \
  --config configs/formal_experiments.yaml \
  --ledger runs/rq2-115.jsonl \
  --ledger runs/formal_worker_0.jsonl \
  --ledger runs/formal_worker_1.jsonl \
  --ledger runs/formal_worker_2.jsonl \
  --ledger runs/formal_worker_3.jsonl \
  --analysis-sidecar runs/legacy_repairability_sidecar.csv \
  --manifest manifests/formal_cohort_after_run.csv \
  --missing-manifest manifests/missing_ttt_jobs_after_run.csv \
  --status manifests/formal_cohort_status_after_run.json \
  --master-ledger results/formal/master_ledger.csv
```

Formal analysis may start only when all of the following are true:

- `formal_analysis_ready` is `true`.
- `missing_records` is 0.
- There are exactly 255 unique `(volume_id, condition)` keys.
- Each condition has exactly 85 records.
- There are exactly 85 unique volume IDs and each appears in all three conditions.
- Backbone, TTA procedure, checkpoint hash, feature schema, and target definitions are coherent.
- `repair_high_frequency_energy` is available for all 255 records after schema-v2 values and the
  legacy No-TTA-only sidecar are merged.
- Duplicate keys cause an error; they are never silently retained or averaged.

## 8. CPU formal analysis

Install the project with the `formal` optional dependency, then execute:

```bash
export MPLCONFIGDIR=/tmp/mba_mri_matplotlib
python -m formal_experiments.run_all \
  --config configs/formal_experiments.yaml \
  --master-ledger results/formal/master_ledger.csv
```

The pipeline refuses an incomplete master ledger. It performs:

1. RQ1 within-condition distributions, beneficial/negligible/harmful proportions, complete-volume
   bootstrap CIs, and paired cross-condition repairability rank correlations.
2. RQ2 locked six-way Ridge comparison using true OOF predictions from grouped five-fold CV.
3. RQ2B unseen-condition plus unseen-volume evaluation.
4. Within-condition and fold-wise condition-demeaned target sanity checks.
5. RQ3 OOF selective TTA, condition-stratified coverage-matched random control, oracle, actual epoch
   compute, wall-clock compute, and threshold sweep.
6. RQ4 raw and normalized q10 confound checks, condition fixed effects, trajectory interpretation,
   and the exploratory compact-model replication audit.

## 9. Leakage prohibitions

- Group and resampling unit is `volume_id`, never a slice or a volume-condition row.
- All conditions of a volume remain in the same train/test fold and bootstrap cluster.
- Feature standardization is fitted only on the training fold through a pipeline.
- GT, No-TTA PSNR, post-TTA statistics, stopped epoch, validation loss, `delta_ssim`, and
  `delta_nmse` are forbidden predictor inputs.
- Cross-condition training excludes both the target condition and every held-out test volume's
  other conditions.
- Selective TTA is evaluated from stored OOF predictions, never predictions fitted on the same
  evaluation records.
- q10 and q10-plus-slice-variation remain labeled post-hoc exploratory unless at least 20 entirely
  new unique volumes, absent from the 115-record exploration ledger, are evaluated once under
  frozen definitions.
- Harmful cases, outliers, failed hypotheses, and negative measurement-feature results are retained.

## 10. Required outputs

The completed pipeline writes:

```text
results/formal/
  master_ledger.csv
  heterogeneity_summary.csv
  paired_condition_correlations.csv
  prediction_oof.csv
  prediction_metrics.csv
  cross_condition_oof.csv
  cross_condition_metrics.csv
  selective_tta_metrics.csv
  selective_tta_threshold_sweep.csv
  repairability_metrics.csv
  bootstrap_results/
  figures/                 # every figure as PNG and PDF
  tables/                  # machine-readable CSV tables
  RESULTS_SUMMARY.md
```

`RESULTS_SUMMARY.md` reports supported, unsupported, negative, and anomalous results under RQ1,
RQ2, selective TTA, repairability, and robustness checks. No conclusion is hard-coded into the
analysis.
