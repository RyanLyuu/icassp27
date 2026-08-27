# SafeTTA-MRI

SafeTTA-MRI studies test-time adaptation for accelerated multi-coil MRI when the
sampling mask at test time differs from the masks seen during training.

The model backbone and sampling-operator encoder are frozen at test time. Only a
small volume-level latent vector is updated. Acquired k-space is split into three
disjoint parts:

- `theta`: reconstruction input and data consistency;
- `lambda`: self-supervised adaptation loss;
- `gamma`: held-out guard loss used for early stopping and rollback.

The guard is a quality proxy, not a clinical safety certificate. Development-only
diagnostics compare guard decisions with target NMSE after adaptation has finished;
targets never enter adaptation or checkpoint selection.

## Status

Implemented:

- 2D multi-coil Cartesian MRI operators and retrospective masks;
- compact operator-conditioned unrolled reconstruction network;
- frozen, latent-only guarded adaptation;
- B3/B4/B5/P paired benchmark;
- zero-filled and iterative classical baselines;
- checkpoint-level guard diagnostics;
- source training, formal benchmark, result materialization, and statistical analysis;
- synthetic tests for the complete SafeTTA data flow.

Not yet completed:

- training source checkpoints on authorized fastMRI data;
- sealing the current draft protocol;
- running the real benchmark and filling the paper tables.

No real-data result is included in this repository.

## Project Layout

```text
configs/                     experiment and source-training settings
src/safetta_mri/
  conditioning.py            sampling-mask encoder
  model.py                   compact conditioned reconstruction network
  system.py                  model/latent integration
  adaptation.py              latent TTA, guard checks, rollback
  benchmark.py               B3/B4/B5/P paired evaluation
  safety_diagnostics.py      guard-vs-quality statistics
  fastmri.py, data.py        fastMRI readers and volume metadata
  operators.py, masks.py     MRI forward/adjoint operators and masks
  training.py                source-model training
  statistics.py              paired statistical analysis
scripts/                     command-line entry points
tests/                       executable behavior and leakage-boundary tests
protocol/experiment_protocol.md
paper/                       ICASSP draft and references
```

`schemas/`, `evidence/`, and the provenance modules support the formal result
runner. They are not part of the reconstruction method itself.

## Environment

The existing virtual environment is `.venv` under this E-drive project. Keep package
caches and temporary files on E as well. Do not create another environment on C.

From WSL:

```bash
cd /mnt/e/cs/文章/icssa2027/SafeTTA-MRI
export UV_CACHE_DIR=/mnt/e/.codex-cache/icssa2027/uv
export TMPDIR=/mnt/e/.codex-cache/icssa2027/tmp
```

## Quick Verification

Run the focused algorithm tests:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest \
  tests/test_adaptation.py \
  tests/test_benchmark.py \
  tests/test_safety_diagnostics.py \
  tests/test_safety_diagnostic_runner.py \
  -q -p no:cacheprovider
```

Run a synthetic end-to-end volume:

```bash
.venv/bin/python scripts/run_synthetic_smoke.py \
  --output runs/synthetic_smoke.json \
  --device cpu
```

Synthetic output verifies engineering behavior only. It is not a paper result.

## Main Real-Data Workflow

Real-data commands require an authorized fastMRI directory and a private salt of at
least 16 bytes:

```bash
export SAFETTA_ID_SALT='<private-local-value>'
```

1. Audit the data structure without writing raw paths:

```bash
.venv/bin/python scripts/audit_fastmri_data.py \
  --data-root '<fastMRI-root>' \
  --output '<audit.json>'
```

2. Train the two source checkpoint types used by the four-cell experiment. Repeat for
the three seeds in `configs/protocol.yaml`:

```bash
.venv/bin/python scripts/train_source.py \
  --data-root '<fastMRI-root>' \
  --source-config configs/source_training.yaml \
  --split-manifest '<source-split.json>' \
  --checkpoint '<checkpoint.pt>' \
  --seed 104729 \
  --initializer-kind spatial_encoder \
  --device cuda
```

Use `fixed_descriptor_encoder` for B3/B4 and `spatial_encoder` for B5/P.

3. Prepare the test design, seal the protocol after all draft decisions are resolved,
and run the main benchmark:

```bash
.venv/bin/python scripts/prepare_formal_design.py --help
.venv/bin/python scripts/seal_protocol.py --help
.venv/bin/python scripts/run_formal_benchmark.py --help
```

4. Convert raw outcomes into tables and run the paired analysis:

```bash
.venv/bin/python scripts/materialize_results.py --help
.venv/bin/python scripts/analyze_results.py --help
```

The checked-in protocol is deliberately `preregistration_draft`; formal execution
must fail until it is completed and sealed.

## Paper

The working manuscript is `paper/SafeTTA-MRI_ICASSP2027_draft.md`. Its result cells
remain placeholders until real checkpoints and test outcomes exist.
