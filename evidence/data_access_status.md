# Real-data readiness

Status date: 2026-08-28

The local `multicoil_train/` directory is available, but a manuscript run still requires:

- an exact canonical VarNet checkpoint and its SHA-256 identity;
- confirmation that the fixed TTA matches the public procedure claimed in the paper;
- a frozen study configuration and planned volume count;
- a private pseudonym salt supplied through `MBA_MRI_ID_SALT`.

Raw paths, filenames, identifiers, access credentials, and the private salt must not be
committed. The runner derives path-free HMAC volume IDs and assigns predictor roles before
retrospective conditions are generated.

```bash
export MBA_MRI_ID_SALT='<private-value-at-least-16-bytes>'
.venv/bin/python scripts/run_oracle_study.py \
  --data-root multicoil_train \
  --checkpoint '<canonical-varnet-checkpoint>' \
  --study-config configs/study.yaml \
  --output runs/oracle-benefit.jsonl \
  --device cuda
```

No synthetic run may be reported as empirical MRI evidence.
The current fixed-step TTA is pilot-only and requires the explicit `--allow-pilot` flag.
