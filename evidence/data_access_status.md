# Real-data access and governance status

Status date: 2026-08-18  
Status: **not ready for real-data execution**

This file records only non-sensitive readiness states. Do not place credentials, access URLs,
raw paths, released filenames, patient identifiers, salts, DUA text, or restricted metadata
here. Private authorization evidence belongs under `evidence/private/`, which is excluded from
version control.

| Requirement | State | Evidence needed before use |
|---|---|---|
| Authorized fastMRI access | missing | Accountable human records lawful access basis and access date locally |
| Applicable data-use agreement | missing | Human-reviewed DUA/version and allowed-use summary |
| Institutional ethics/secondary-use determination | unresolved | Actual approval, exemption, waiver, or documented not-applicable determination |
| Dataset release/version | missing | Version or acquisition date and official citation |
| Local data root | not recorded | User supplies a local authorized directory at run time; never commit the path |
| Private pseudonymization salt | missing | At least 16 bytes, supplied only through `SAFETTA_ID_SALT`; the same private value must be used for audit, split construction, source training, and benchmark lookup |
| Acquisition-volume structural audit | not run | `scripts/audit_fastmri_data.py` output with no raw paths |
| Patient grouping key | unavailable/unverified | Authorized linkage key and audit, or retain the explicit patient-overlap limitation |
| Volume-disjoint split manifest | missing | Pseudonymous IDs, split labels, grouping unit, seed and manifest hash |
| Development/sealed-test eligibility | not established | Inclusion/exclusion rules applied before target inspection |

Until every applicable row is resolved, real-data commands must be treated as blocked by
governance rather than replaced with fabricated or synthetic paper results. The permitted next
audit, once lawful access is documented, is:

```powershell
$env:SAFETTA_ID_SALT = '<private value supplied locally>'
uv run --extra dev --extra analysis python scripts/audit_fastmri_data.py `
  --data-root '<authorized local directory>' `
  --output evidence/private/fastmri_structure_audit.json
```

The generated audit proves acquisition-volume structure only. It does not prove that separate
files belong to separate patients. Both the audit and formal readers derive the same path-free
HMAC pseudonym from the data-root-relative volume path; an unsalted filename hash is rejected.

After the private human records exist, follow `HUMAN_EVIDENCE_WORKFLOW.md` to create the path-free
schema-v2 governance attestation. A hand-written boolean authorization is not accepted by the
formal seal; the builder binds the exact private records and an accountable human review while
explicitly disclaiming legal/ethics judgment by the software.
