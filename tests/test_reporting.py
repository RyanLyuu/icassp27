from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from safetta_mri.provenance import canonical_config_bytes, canonical_config_hash
from safetta_mri.reporting import (
    REPORT_BUNDLE_FILENAME,
    REPORT_OUTPUT_FILENAMES,
    build_result_report,
    publish_result_report,
    validate_result_report_bundle,
)
from safetta_mri.results import METRIC_COLUMNS, RESOURCE_COLUMNS


def _json_bytes(value: dict[str, object]) -> bytes:
    return canonical_config_bytes(value) + b"\n"


def _csv_bytes(rows: list[dict[str, object]], columns: tuple[str, ...]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
    return {
        "mean": sum(ordered) / len(ordered),
        "median": median,
        "p90": ordered[-1],
        "maximum": ordered[-1],
    }


def _fixture(*, status: str = "pass") -> dict[str, object]:
    volumes = ("vol-a", "vol-b", "vol-c")
    conditions = ("C0", "C1", "C2", "C3")
    seeds = (17, 18)
    methods = ("B3", "B4", "B5", "P")
    primary = ("C1", "C2", "C3")
    raw_records = []
    metric_rows = []
    resource_rows = []
    values: dict[tuple[str, str, int, str], float] = {}
    volume_scale = {"vol-a": 0.95, "vol-b": 1.0, "vol-c": 1.05}
    method_scale = {"B3": 0.060, "B4": 0.050, "B5": 0.040, "P": 0.030}
    if status == "fail":
        method_scale["P"] = 0.055
    for volume in volumes:
        for condition in conditions:
            for seed in seeds:
                for method in methods:
                    nmse = (
                        method_scale[method]
                        * volume_scale[volume]
                        * (1.0 + 0.01 * (int(condition[-1]) + seed - 17))
                    )
                    values[(volume, condition, seed, method)] = nmse
                    key = {
                        "volume_id": volume,
                        "condition_id": condition,
                        "mask_seed": 29,
                        "training_seed": seed,
                        "method": method,
                    }
                    metric = {
                        "volume_id": volume,
                        "n_slices": 8,
                        "data_range": 1.0,
                        "nmse": nmse,
                        "ssim": 0.9,
                        "missing_k_nmse": nmse * 0.5,
                        "unit": "volume",
                        "slice_role_sha256": "a" * 64,
                        "psnr_db": 30.0,
                        "psnr_is_positive_infinity": False,
                        "nmse_is_zero": False,
                    }
                    adapted = method in {"B4", "P"}
                    peak = 120 if method == "B4" else 130 if method == "P" else 100
                    raw_records.append(
                        {
                            "run_id": hashlib.sha256(
                                json.dumps(key, sort_keys=True).encode()
                            ).hexdigest(),
                            **key,
                            "status": "completed",
                            "metrics": metric,
                            "adaptation_seconds": 0.2 if adapted else None,
                            "frozen_inference_seconds": None if adapted else 0.1,
                            "peak_memory_bytes": peak,
                        }
                    )
                    metric_rows.append(
                        {
                            **key,
                            "nmse": nmse,
                            "psnr_db": 30.0,
                            "psnr_is_positive_infinity": False,
                            "ssim": 0.9,
                            "missing_k_nmse": nmse * 0.5,
                            "data_range": 1.0,
                            "n_slices": 8,
                            "nmse_is_zero": False,
                            "slice_role_sha256": "a" * 64,
                            "endpoint_slice_scope": "full_volume_all_slices",
                        }
                    )
                    resource_rows.append(
                        {
                            **key,
                            "adaptation_seconds": 0.2 if adapted else 0.0,
                            "frozen_inference_seconds": 0.1,
                            "peak_memory_bytes": peak,
                            "frozen_peak_memory_bytes": 100,
                            "terminal_status": "adapted" if adapted else "frozen",
                            "fallback_used": False,
                        }
                    )

    def comparison(method: str, reference: str, scope: tuple[str, ...]) -> dict[str, object]:
        log_values = [
            math.log(values[(volume, condition, seed, method)])
            - math.log(values[(volume, condition, seed, reference)])
            for volume in volumes
            for seed in seeds
            for condition in scope
        ]
        point = sum(log_values) / len(log_values)
        relative = math.expm1(point)
        return {
            "method": method,
            "reference": reference,
            "conditions": list(scope),
            "n_volumes": len(volumes),
            "n_training_seeds": len(seeds),
            "n_volume_training_seed_cells": len(volumes) * len(seeds),
            "mean_log_ratio": point,
            "nmse_ratio": math.exp(point),
            "relative_nmse_change": relative,
            "ratio_ci_low": math.exp(point - 0.01),
            "ratio_ci_high": math.exp(point + 0.01),
            "ci_low": math.expm1(point - 0.01),
            "ci_high": math.expm1(point + 0.01),
            "confidence_level": 0.95,
            "holm_adjusted_p_value": 0.01,
        }

    def interaction(scope: tuple[str, ...]) -> dict[str, object]:
        log_values = [
            math.log(values[(volume, condition, seed, "P")])
            - math.log(values[(volume, condition, seed, "B5")])
            - math.log(values[(volume, condition, seed, "B4")])
            + math.log(values[(volume, condition, seed, "B3")])
            for volume in volumes
            for seed in seeds
            for condition in scope
        ]
        point = sum(log_values) / len(log_values)
        return {
            "conditions": list(scope),
            "mean_log_nmse_interaction": point,
            "multiplicative_interaction": math.exp(point),
            "log_interaction_ci_low": point - 0.01,
            "log_interaction_ci_high": point + 0.01,
            "multiplicative_interaction_ci_low": math.exp(point - 0.01),
            "multiplicative_interaction_ci_high": math.exp(point + 0.01),
            "holm_adjusted_p_value": 0.01,
        }

    comparisons = {}
    for name, method, reference in (("P_vs_B5", "P", "B5"), ("P_vs_B4", "P", "B4")):
        comparisons[name] = {
            "composite": comparison(method, reference, primary),
            "by_condition": {
                condition: comparison(method, reference, (condition,)) for condition in primary
            },
        }
    secondary = {
        "B5_vs_B3": {
            "role": "prespecified_secondary",
            "protocol_explicit": True,
            "multiplicity_family_member": False,
            "claim_gate": False,
            "composite": comparison("B5", "B3", primary),
            "by_condition": {
                condition: comparison("B5", "B3", (condition,)) for condition in primary
            },
        }
    }
    adapted_resources = [row for row in resource_rows if row["method"] in {"B4", "P"}]
    by_method = {}
    for method in ("B4", "P"):
        selected = [row for row in adapted_resources if row["method"] == method]
        by_method[method] = {
            "n_cells": len(selected),
            "adaptation_seconds": _distribution(
                [float(row["adaptation_seconds"]) for row in selected]
            ),
            "frozen_inference_seconds": _distribution(
                [float(row["frozen_inference_seconds"]) for row in selected]
            ),
            "peak_memory_multiplier": _distribution(
                [
                    float(row["peak_memory_bytes"]) / float(row["frozen_peak_memory_bytes"])
                    for row in selected
                ]
            ),
            "fallback_count": 0,
            "fallback_rate": 0.0,
        }
    gate_status = "pass" if status == "pass" else "fail"
    analysis = {
        "analysis_id": "fixture",
        "analysis_version": "3.0.0",
        "analysis_status": status,
        "expected_design": {
            "design_id": "design-v1",
            "slice_role_manifest_sha256": "3" * 64,
            "n_volumes": len(volumes),
            "n_training_seeds": len(seeds),
            "n_mask_repetitions": 1,
        },
        "terminal_manifest": {
            "planned_design_sha256": "b" * 64,
            "environment_snapshot_sha256": "1" * 64,
            "sensitivity_validation_sha256": "4" * 64,
            "inference_calibration_sha256": "7" * 64,
        },
        "independence": {
            "analysis_unit": "acquisition_volume",
            "patient_disjoint_limitation": True,
            "patient_level_claim_permitted": False,
        },
        "analysis_parameters": {"primary_conditions": list(primary)},
        "seal_binding": {
            "status": "pass",
            "expected_design_sha256": "b" * 64,
            "seal_manifest_sha256": "c" * 64,
            "protocol_config_sha256": "d" * 64,
            "protocol_document_sha256": "e" * 64,
            "implementation_manifest_sha256": "f" * 64,
            "environment_snapshot_sha256": "1" * 64,
            "source_checkpoint_manifest_sha256": "2" * 64,
            "slice_role_manifest_sha256": "3" * 64,
            "sensitivity_validation_sha256": "4" * 64,
            "sensitivity_validation_decision": "accepted",
            "inference_calibration_sha256": "7" * 64,
            "inference_calibration_decision": "accepted",
        },
        "results": {
            "comparisons": comparisons,
            "secondary_comparisons": secondary,
            "factorial_log_nmse_interaction": {
                "composite": interaction(primary),
                "by_condition": {condition: interaction((condition,)) for condition in primary},
            },
            "C0_P_vs_B5": comparison("P", "B5", ("C0",)),
            "efficiency": {"status": "pass", "by_method": by_method},
        },
        "gates": {
            "seal_binding": {"status": "pass"},
            "minimum_improvement_vs_B5": {
                "point_relative_improvement": 0.25,
                "minimum_improvement": 0.03,
                "protocol_default_status": gate_status,
                "protocol_default_rule": "locked minimum effect rule",
            },
            "benefit_vs_B4": {
                "observed_nmse_ratio": 0.6 if status == "pass" else 1.1,
                "status": gate_status,
                "decision_rule": "locked benefit rule",
            },
            "factorial_interaction": {
                "observed_log_nmse_interaction": interaction(primary)["mean_log_nmse_interaction"],
                "status": gate_status,
                "decision_rule": "locked interaction rule",
            },
            "C0_no_harm_vs_B5": {
                "observed_nmse_ratio": comparison("P", "B5", ("C0",))["nmse_ratio"],
                "status": gate_status,
                "decision_rule": "locked C0 rule",
            },
            "degradation_fraction": {
                "by_condition": {
                    condition: {
                        "maximum_fraction": 0.1,
                        "observed_fraction": 0.0 if status == "pass" else 1.0,
                        "protocol_default_status": gate_status,
                        "protocol_default_rule": "observed <= maximum",
                    }
                    for condition in primary
                },
                "primary_composite": {
                    "maximum_fraction": 0.1,
                    "observed_fraction": 0.0 if status == "pass" else 1.0,
                    "protocol_default_status": gate_status,
                    "protocol_default_rule": "observed <= maximum",
                },
                "protocol_default_status": gate_status,
            },
            "adaptation_time": {
                "observed_maximum_seconds": 0.2,
                "maximum_adaptation_seconds_per_volume": 10.0,
                "status": "pass",
                "decision_rule": "time <= maximum",
            },
            "peak_memory": {
                "observed_maximum_multiplier": 1.3,
                "maximum_peak_memory_multiplier": 2.0,
                "status": "pass",
                "decision_rule": "memory <= maximum",
            },
        },
    }
    raw_payload = b"".join(_json_bytes(record) for record in raw_records)
    metrics_payload = _csv_bytes(metric_rows, METRIC_COLUMNS)
    resources_payload = _csv_bytes(resource_rows, RESOURCE_COLUMNS)
    result_bundle = {
        "schema_version": 1,
        "design_id": "design-v1",
        "planned_design_sha256": "b" * 64,
        "seal_manifest_sha256": "c" * 64,
        "protocol_config_sha256": "d" * 64,
        "protocol_document_sha256": "e" * 64,
        "implementation_manifest_sha256": "f" * 64,
        "environment_snapshot_sha256": "1" * 64,
        "source_checkpoint_manifest_sha256": "2" * 64,
        "slice_role_manifest_sha256": "3" * 64,
        "sensitivity_validation_sha256": "4" * 64,
        "inference_calibration_sha256": "7" * 64,
        "execution_config_sha256": "5" * 64,
        "verified_context_sha256": "6" * 64,
        "materialized_at_utc": "2026-08-18T01:02:03.000000+00:00",
        "artifacts": {
            "raw_outcomes": {
                "sha256": hashlib.sha256(raw_payload).hexdigest(),
                "size_bytes": len(raw_payload),
            },
            "terminal_manifest": {"sha256": hashlib.sha256(b"t").hexdigest(), "size_bytes": 1},
            "ledger": {"sha256": hashlib.sha256(b"l").hexdigest(), "size_bytes": 1},
            "metrics": {
                "sha256": hashlib.sha256(metrics_payload).hexdigest(),
                "size_bytes": len(metrics_payload),
            },
            "resources": {
                "sha256": hashlib.sha256(resources_payload).hexdigest(),
                "size_bytes": len(resources_payload),
            },
        },
    }
    result_bundle["bundle_manifest_sha256"] = canonical_config_hash(result_bundle)
    result_bundle_payload = _json_bytes(result_bundle)
    names = {
        "analysis": "analysis.json",
        "result_bundle": "result-bundle.json",
        "raw_outcomes": "raw.jsonl",
        "metrics": "metrics.csv",
        "resources": "resources.csv",
    }
    analysis["inputs"] = {
        role: {
            "filename": names[role],
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        for role, payload in {
            "result_bundle": result_bundle_payload,
            "raw_outcomes": raw_payload,
            "metrics": metrics_payload,
            "resources": resources_payload,
        }.items()
    }
    analysis_payload = _json_bytes(analysis)
    return {
        "analysis_payload": analysis_payload,
        "result_bundle_payload": result_bundle_payload,
        "raw_outcomes_payload": raw_payload,
        "metrics_payload": metrics_payload,
        "resources_payload": resources_payload,
        "input_filenames": names,
        "volumes": volumes,
    }


def _build(fixture: dict[str, object]):
    return build_result_report(
        analysis_payload=fixture["analysis_payload"],
        result_bundle_payload=fixture["result_bundle_payload"],
        raw_outcomes_payload=fixture["raw_outcomes_payload"],
        metrics_payload=fixture["metrics_payload"],
        resources_payload=fixture["resources_payload"],
        input_filenames=fixture["input_filenames"],
        created_at=datetime(2026, 8, 18, 1, 2, 3, tzinfo=UTC),
    )


def _build_with(fixture: dict[str, object], **overrides: object):
    arguments = {
        "analysis_payload": fixture["analysis_payload"],
        "result_bundle_payload": fixture["result_bundle_payload"],
        "raw_outcomes_payload": fixture["raw_outcomes_payload"],
        "metrics_payload": fixture["metrics_payload"],
        "resources_payload": fixture["resources_payload"],
        "input_filenames": fixture["input_filenames"],
    }
    arguments.update(overrides)
    return build_result_report(**arguments)


def test_builds_pass_report_with_exact_bindings_and_no_medical_images() -> None:
    fixture = _fixture()
    artifacts = _build(fixture)
    validated = validate_result_report_bundle(artifacts.bundle)
    assert validated["analysis_status"] == "pass"
    assert validated["human_author_verification_required"] is True
    assert validated["patient_limitation"]["patient_level_claim_permitted"] is False
    selection = json.loads(artifacts.output_payloads["image_selection_manifest_json"])
    assert selection["contains_medical_images"] is False
    assert selection["medical_image_export_permitted"] is False
    serialized = b"".join(artifacts.output_payloads.values())
    assert b"vol-a" not in serialized
    assert b"E:\\" not in serialized
    for role, payload in artifacts.output_payloads.items():
        assert artifacts.bundle["outputs"][role]["sha256"] == hashlib.sha256(payload).hexdigest()


def test_fail_analysis_is_reported_without_converting_it_to_success() -> None:
    artifacts = _build(_fixture(status="fail"))
    assert artifacts.bundle["analysis_status"] == "fail"
    assert artifacts.bundle["claim_gate_status"] == "fail"
    latex = artifacts.output_payloads["latex_results_fragment"].decode()
    assert "primary claim is not supported" in latex


def test_not_evaluable_and_nonfinite_analysis_are_rejected() -> None:
    fixture = _fixture()
    analysis = json.loads(fixture["analysis_payload"])
    analysis["analysis_status"] = "not_evaluable"
    with pytest.raises(ValueError, match="not_evaluable"):
        _build_with(fixture, analysis_payload=_json_bytes(analysis))
    bad = fixture["analysis_payload"].replace(
        b'"analysis_status":"pass"', b'"x":NaN,"analysis_status":"pass"'
    )
    with pytest.raises(ValueError, match="strict JSON"):
        _build_with(fixture, analysis_payload=bad)

    incoherent = json.loads(fixture["analysis_payload"])
    incoherent["gates"]["benefit_vs_B4"]["status"] = "fail"
    with pytest.raises(ValueError, match="inconsistent with the primary claim gates"):
        _build_with(fixture, analysis_payload=_json_bytes(incoherent))


def test_hash_drift_and_missing_grid_cell_are_rejected() -> None:
    fixture = _fixture()
    changed_metrics = fixture["metrics_payload"].replace(b"0.028", b"0.029", 1)
    with pytest.raises(ValueError, match="exact bytes drifted"):
        _build_with(fixture, metrics_payload=changed_metrics)

    lines = fixture["raw_outcomes_payload"].splitlines(keepends=True)
    truncated = b"".join(lines[:-1])
    bundle = json.loads(fixture["result_bundle_payload"])
    bundle["artifacts"]["raw_outcomes"] = {
        "sha256": hashlib.sha256(truncated).hexdigest(),
        "size_bytes": len(truncated),
    }
    bundle["bundle_manifest_sha256"] = canonical_config_hash(
        {key: value for key, value in bundle.items() if key != "bundle_manifest_sha256"}
    )
    bundle_payload = _json_bytes(bundle)
    analysis = json.loads(fixture["analysis_payload"])
    analysis["inputs"]["result_bundle"]["sha256"] = hashlib.sha256(bundle_payload).hexdigest()
    analysis["inputs"]["raw_outcomes"]["sha256"] = hashlib.sha256(truncated).hexdigest()
    with pytest.raises(ValueError, match="same grid"):
        _build_with(
            fixture,
            analysis_payload=_json_bytes(analysis),
            result_bundle_payload=bundle_payload,
            raw_outcomes_payload=truncated,
        )


def test_selection_rule_uses_worst_and_median_nearest_volume() -> None:
    fixture = _fixture()
    artifacts = _build(fixture)
    figure = json.loads(artifacts.output_payloads["figure_data_json"])
    selection = json.loads(artifacts.output_payloads["image_selection_manifest_json"])
    rows = figure["p_vs_b5_primary_by_volume"]
    worst_value = max(item["p_vs_b5_relative_nmse_change"] for item in rows)
    worst = min(
        (item for item in rows if item["p_vs_b5_relative_nmse_change"] == worst_value),
        key=lambda item: item["volume_token"],
    )
    median = sorted(item["p_vs_b5_relative_nmse_change"] for item in rows)[len(rows) // 2]
    representative = min(
        rows,
        key=lambda item: (
            abs(item["p_vs_b5_relative_nmse_change"] - median),
            item["volume_token"],
        ),
    )
    by_role = {item["role"]: item for item in selection["selections"]}
    assert by_role["worst"]["volume_token"] == worst["volume_token"]
    assert by_role["representative"]["volume_token"] == representative["volume_token"]


def test_transactional_publication_is_exclusive_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = _build(_fixture())
    output = tmp_path / "report"
    publish_result_report(artifacts, project_root=tmp_path, output_dir=output)
    original = (output / REPORT_BUNDLE_FILENAME).read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        publish_result_report(artifacts, project_root=tmp_path, output_dir=output)
    assert (output / REPORT_BUNDLE_FILENAME).read_bytes() == original

    rollback_output = tmp_path / "rollback"
    real_link = os.link
    calls = 0

    def failing_link(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("injected link failure")
        real_link(source, destination)

    monkeypatch.setattr(os, "link", failing_link)
    with pytest.raises(OSError, match="injected"):
        publish_result_report(artifacts, project_root=tmp_path, output_dir=rollback_output)
    assert not any(
        (rollback_output / filename).exists() for filename in REPORT_OUTPUT_FILENAMES.values()
    )
    assert not (rollback_output / REPORT_BUNDLE_FILENAME).exists()
    assert not list(rollback_output.glob(".result-report.*.tmp"))
