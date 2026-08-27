"""End-to-end tests for the immutable formal benchmark entry point."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from calibration_fixture import write_inference_calibration_fixture
from test_results import _context, _write_json

import safetta_mri.formal_runner as formal_runner_module
from safetta_mri.benchmark import build_slice_role_manifest
from safetta_mri.environment import capture_environment_snapshot
from safetta_mri.evidence import (
    build_sensitivity_development_ledger,
    build_sensitivity_validation_manifest,
    render_json_artifact,
)
from safetta_mri.fastmri import derive_volume_id
from safetta_mri.formal_runner import (
    generate_source_checkpoint_manifest,
    run_formal_benchmark,
)
from safetta_mri.provenance import (
    canonical_config_hash,
    hash_artifact,
    load_config_file,
    seal_protocol,
)
from safetta_mri.results import (
    load_raw_outcomes_jsonl,
    materialize_results,
    publish_materialized_results,
    verify_materialized_result_bundle,
    verify_result_bindings,
)
from safetta_mri.training import (
    SourceCheckpointMetadata,
    build_source_checkpoint_identity,
    build_source_system_from_mapping,
    save_source_checkpoint,
)

ID_SALT = "formal-runner-private-salt"


def _source_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "model": {
            "architecture_id": "compact_conditioned_unrolled_sense_v1",
            "cascades": 1,
            "latent_dim": 4,
            "hidden_channels": 4,
            "bottleneck_channels": 4,
            "operator_encoder_hidden_channels": 4,
            "operator_encoder_kernel_size": 3,
            "film_strength": 0.1,
            "base_dc_step": 0.1,
            "minimum_dc_step": 0.0001,
            "maximum_dc_step": 1.0,
            "dc_modulation_bound": 0.5,
        },
        "source_operators": {
            "family": "variable_density_random",
            "conditions": [{"id": "S0", "effective_acceleration": 4, "acs_fraction": 0.08}],
        },
        "training": {
            "optimizer": "adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "epochs": 1,
            "max_steps": 1,
            "gradient_clip_norm": 1.0,
            "amp_policy": "disabled",
            "augmentation_probability": 0.5,
            "augmentation_removal_fraction": 0.2,
            "checkpoint_selection": {
                "metric": "development_magnitude_l1",
                "direction": "minimize",
            },
            "early_stopping_patience": 1,
        },
    }


def _write_checkpoints(
    directory: Path,
    source_config: dict[str, object],
    split_hash: str,
    *,
    training_seeds: tuple[int, ...] = (17,),
) -> None:
    directory.mkdir()
    config_hash = canonical_config_hash(source_config)
    for seed in training_seeds:
        for index, kind in enumerate(("fixed_descriptor_encoder", "spatial_encoder")):
            torch.manual_seed(seed * 10 + index)
            system = build_source_system_from_mapping(source_config, initializer_kind=kind)
            optimizer = torch.optim.Adam(system.parameters(), lr=0.001)
            identity = build_source_checkpoint_identity(
                system,
                config_hash=config_hash,
                split_manifest_hash=split_hash,
                seed=seed,
                initializer_kind=kind,
            )
            save_source_checkpoint(
                directory / f"group-{seed}-{index}.pt",
                system,
                optimizer,
                SourceCheckpointMetadata(
                    identity=identity,
                    epoch=0,
                    step=1,
                    selection_metric="development_magnitude_l1",
                    selection_direction="minimize",
                    selection_value=0.25 + index,
                ),
            )


def _write_kspace_only(path: Path) -> None:
    rng = np.random.default_rng(11)
    kspace = (rng.normal(size=(3, 2, 8, 64)) + 1j * rng.normal(size=(3, 2, 8, 64))).astype(
        np.complex64
    )
    with h5py.File(path, "w") as handle:
        handle.create_dataset("kspace", data=kspace)


def _add_target(path: Path) -> None:
    rng = np.random.default_rng(12)
    target = np.abs(rng.normal(size=(3, 8, 8))).astype(np.float32) + 0.1
    with h5py.File(path, "a") as handle:
        handle.create_dataset("reconstruction_rss", data=target)


def _reseal_real_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _context(tmp_path)
    source_config = _source_config()
    source_path = tmp_path / "configs" / "source.json"
    _write_json(source_path, source_config)

    split_path = tmp_path / "evidence" / "data_split_manifest.json"
    split = load_config_file(split_path)
    assert isinstance(split, dict) and isinstance(split["source_split"], dict)
    split_hash = canonical_config_hash(split["source_split"])
    checkpoint_directory = tmp_path / "checkpoint-artifacts"
    _write_checkpoints(
        checkpoint_directory,
        source_config,
        split_hash,
        training_seeds=(17, 18, 19),
    )
    checkpoint_manifest = generate_source_checkpoint_manifest(
        source_config=source_config,
        source_split_manifest_hash=split_hash,
        checkpoint_directory=checkpoint_directory,
        expected_training_seeds=[17, 18, 19],
    )
    _write_json(tmp_path / "evidence" / "checkpoints.json", checkpoint_manifest)

    data_root = tmp_path / "sealed-test-data"
    data_root.mkdir()
    volume_path = data_root / "released-volume.h5"
    _write_kspace_only(volume_path)
    volume_id = derive_volume_id(volume_path, data_root=data_root, id_salt=ID_SALT)

    slice_manifest = build_slice_role_manifest({volume_id: 3}, requested=1, edge_fraction=0.0)
    slice_path = tmp_path / "evidence" / "slice-roles.json"
    _write_json(slice_path, slice_manifest)
    slice_hash = hash_artifact(slice_path)
    role_hash = slice_manifest["volumes"][0]["slice_role_sha256"]
    planned_path = tmp_path / "evidence" / "planned-design.json"
    planned = load_config_file(planned_path)
    assert isinstance(planned, dict)
    planned["volume_ids"] = [volume_id]
    planned["slice_role_manifest_sha256"] = slice_hash
    for cell in planned["cells"]:
        cell["volume_id"] = volume_id
        cell["slice_role_sha256"] = role_hash
    _write_json(planned_path, planned)

    split_payload = dict(split)
    split_payload.pop("manifest_sha256")
    split_payload["volume_id_derivation"] = "hmac_sha256_data_root_relative_path_v1"
    split_payload["sealed_test_volume_ids"] = [volume_id]
    _write_json(
        split_path,
        {**split_payload, "manifest_sha256": canonical_config_hash(split_payload)},
    )

    config_path = tmp_path / "configs" / "protocol.json"
    config = load_config_file(config_path)
    assert isinstance(config, dict)
    source_model = source_config["model"]
    assert isinstance(source_model, dict)
    config["model"].update(
        {
            "backbone": source_model["architecture_id"],
            **{key: value for key, value in source_model.items() if key != "architecture_id"},
        }
    )
    config["source_training"]["isolated_config_semantic_sha256"] = canonical_config_hash(
        source_config
    )
    config["identifiers"] = {
        "volume_id_derivation": "hmac_sha256_data_root_relative_path_v1",
        "salt_environment_variable": "SAFETTA_ID_SALT",
    }
    config["measurement_split"]["minimum_lambda_lines"] = 1
    config["measurement_split"]["minimum_gamma_lines"] = 1
    config["adaptation"]["max_steps"] = 1
    config["adaptation"]["guard_check_every"] = 1
    config["adaptation"]["guard_patience_checks"] = 1
    _write_json(config_path, config)
    environment_path = tmp_path / "evidence" / "environment_snapshot.json"
    environment_path.unlink()
    capture_environment_snapshot(
        uv_lock_path=tmp_path / "uv.lock",
        implementation_manifest_path=tmp_path / "evidence" / "implementation.json",
        protocol_config_path=config_path,
        output=environment_path,
        captured_at=datetime(2026, 8, 18, tzinfo=UTC),
    )

    config_hash = canonical_config_hash(config)
    implementation_hash = hash_artifact(tmp_path / "evidence" / "implementation.json")
    split_artifact_hash = hash_artifact(split_path)
    updated_split = load_config_file(split_path)
    assert isinstance(updated_split, dict)
    ledger = build_sensitivity_development_ledger(
        {
            "schema_version": 1,
            "purpose": "sensitivity_development_observations_v1",
            "run_id": "fixture-sensitivity-dev-v1",
            "instrumentation_id": "fixture-complete-access-audit-v1",
            "evaluator_id": "fixture-evaluator",
            "recorded_at_utc": "2026-08-18T02:00:00+00:00",
            "estimator_id": "engineering-acs-zero-fill-rss-v1",
            "access_audit_scope": "complete_instrumented_sensitivity_validation_run_v1",
            "access_log_complete": True,
            "accessed_volume_ids": ["tta-dev-1"],
            "observations": [
                {
                    "volume_id": "tta-dev-1",
                    "endpoint_id": "map_nmse",
                    "observed_value": 0.01,
                }
            ],
        },
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_artifact_hash,
        data_split_manifest=updated_split,
    )
    ledger_path = tmp_path / "evidence" / "sensitivity-development-ledger.json"
    ledger_path.write_bytes(render_json_artifact(ledger))
    sensitivity = build_sensitivity_validation_manifest(
        protocol_config_sha256=config_hash,
        implementation_manifest_sha256=implementation_hash,
        data_split_manifest_sha256=split_artifact_hash,
        data_split_manifest=updated_split,
        development_ledger_sha256=hash_artifact(ledger_path),
        development_ledger=ledger,
        acceptance_plan={
            "plan_id": "fixture-sensitivity-plan-v1",
            "declared_at_utc": "2026-08-18T01:00:00+00:00",
            "criteria": [
                {
                    "endpoint_id": "map_nmse",
                    "aggregation": "mean_over_tta_development_volumes",
                    "direction": "at_most",
                    "threshold": 0.02,
                }
            ],
        },
        expected_estimator_id="engineering-acs-zero-fill-rss-v1",
    )
    (tmp_path / "evidence" / "sensitivity.json").write_bytes(render_json_artifact(sensitivity))
    write_inference_calibration_fixture(
        project_root=tmp_path,
        protocol_config_path=config_path,
        expected_design_path=planned_path,
        implementation_manifest_path=tmp_path / "evidence" / "implementation.json",
    )

    seal_path = tmp_path / "evidence" / "seal.json"
    seal_path.unlink()
    seal_protocol(
        protocol_path=tmp_path / "protocol" / "experiment.md",
        config_path=config_path,
        output_path=seal_path,
        project_root=tmp_path,
        created_at=datetime(2026, 8, 18, tzinfo=UTC),
    )
    bindings = verify_result_bindings(
        project_root=tmp_path,
        seal_manifest_path=seal_path,
        planned_design_path=planned_path,
    )
    monkeypatch.setenv("SAFETTA_ID_SALT", ID_SALT)
    return {
        "bindings": bindings,
        "seal": seal_path,
        "planned": planned_path,
        "checkpoints": checkpoint_directory,
        "data_root": data_root,
        "volume": volume_path,
    }


def test_checkpoint_manifest_generator_uses_real_bytes_and_rejects_extra(tmp_path: Path) -> None:
    source_config = _source_config()
    checkpoint_directory = tmp_path / "checkpoints"
    split_hash = "a" * 64
    _write_checkpoints(checkpoint_directory, source_config, split_hash)
    manifest = generate_source_checkpoint_manifest(
        source_config=source_config,
        source_split_manifest_hash=split_hash,
        checkpoint_directory=checkpoint_directory,
        expected_training_seeds=[17],
    )
    assert manifest["schema_version"] == 2
    assert {item["checkpoint_artifact_sha256"] for item in manifest["checkpoints"]} == {
        hash_artifact(path) for path in checkpoint_directory.iterdir()
    }
    assert len({item["checkpoint_state_sha256"] for item in manifest["checkpoints"]}) == 2

    (checkpoint_directory / "extra.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="extra entry"):
        generate_source_checkpoint_manifest(
            source_config=source_config,
            source_split_manifest_hash=split_hash,
            checkpoint_directory=checkpoint_directory,
            expected_training_seeds=[17],
        )


def test_checkpoint_manifest_generator_rejects_tampered_v2_metadata(tmp_path: Path) -> None:
    source_config = _source_config()
    checkpoint_directory = tmp_path / "checkpoints"
    split_hash = "a" * 64
    _write_checkpoints(checkpoint_directory, source_config, split_hash)
    checkpoint = next(checkpoint_directory.glob("*.pt"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["metadata"]["config_hash"] = "b" * 64
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="checkpoint_group_id"):
        generate_source_checkpoint_manifest(
            source_config=source_config,
            source_split_manifest_hash=split_hash,
            checkpoint_directory=checkpoint_directory,
            expected_training_seeds=[17],
        )


def test_formal_runner_dry_run_avoids_target_then_executes_exact_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _reseal_real_context(tmp_path, monkeypatch)
    output = tmp_path / "results" / "raw.jsonl"
    output.parent.mkdir()
    summary = run_formal_benchmark(
        project_root=tmp_path,
        seal_manifest_path=context["seal"],
        planned_design_path=context["planned"],
        checkpoint_directory=context["checkpoints"],
        data_root=context["data_root"],
        raw_outcomes_path=output,
        dry_run=True,
    )
    assert summary.status == "validated_dry_run"
    assert summary.formal_evidence is False
    assert summary.targets_accessed is False
    assert not output.exists()

    _add_target(context["volume"])
    summary = run_formal_benchmark(
        project_root=tmp_path,
        seal_manifest_path=context["seal"],
        planned_design_path=context["planned"],
        checkpoint_directory=context["checkpoints"],
        data_root=context["data_root"],
        raw_outcomes_path=output,
    )
    records = load_raw_outcomes_jsonl(output)
    assert summary.status == "formal_benchmark_complete"
    assert summary.formal_evidence is True
    assert summary.terminal_cells == summary.planned_cells == len(records) == 48
    assert summary.completed_cells > 0
    assert all(record["execution_scope"] == "sealed_formal" for record in records)
    assert all(
        record["environment_snapshot_sha256"] == context["bindings"].environment_snapshot_sha256
        for record in records
    )
    assert len({record["run_id"] for record in records}) == 48
    assert summary.raw_outcomes_sha256 == hash_artifact(output)
    assert str(tmp_path) not in repr(summary.to_dict())
    assert ID_SALT not in repr(summary.to_dict())
    with pytest.raises(FileExistsError, match="resume is forbidden"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=output,
        )


def test_formal_runner_expands_common_target_failure_to_every_planned_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _reseal_real_context(tmp_path, monkeypatch)
    output = tmp_path / "raw-failed.jsonl"
    summary = run_formal_benchmark(
        project_root=tmp_path,
        seal_manifest_path=context["seal"],
        planned_design_path=context["planned"],
        checkpoint_directory=context["checkpoints"],
        data_root=context["data_root"],
        raw_outcomes_path=output,
    )
    records = load_raw_outcomes_jsonl(output)
    assert summary.terminal_cells == summary.failed_cells == len(records) == 48
    assert summary.completed_cells == 0
    assert {record["failure_code"] for record in records} == {"volume_loading_failed"}
    assert len({record["run_id"] for record in records}) == 48
    materialized = materialize_results(records, bindings=context["bindings"])
    formal_dir = tmp_path / "formalized"
    bundle = publish_materialized_results(
        materialized,
        project_root=tmp_path,
        bindings=context["bindings"],
        raw_outcomes_path=output,
        result_bundle_path=formal_dir / "result-bundle.json",
        terminal_manifest_path=formal_dir / "terminal.json",
        ledger_path=formal_dir / "runs.jsonl",
        metrics_path=formal_dir / "metrics.csv",
        resources_path=formal_dir / "resources.csv",
    )
    assert bundle["environment_snapshot_sha256"] == context["bindings"].environment_snapshot_sha256
    assert (
        verify_materialized_result_bundle(
            project_root=tmp_path,
            bindings=context["bindings"],
            result_bundle_path=formal_dir / "result-bundle.json",
            raw_outcomes_path=output,
            terminal_manifest_path=formal_dir / "terminal.json",
            ledger_path=formal_dir / "runs.jsonl",
            metrics_path=formal_dir / "metrics.csv",
            resources_path=formal_dir / "resources.csv",
        )
        == bundle
    )


def test_formal_runner_rejects_live_implementation_and_environment_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _reseal_real_context(tmp_path, monkeypatch)
    implementation_file = tmp_path / "src" / "safetta_mri" / "fixture.py"
    implementation_file.write_bytes(implementation_file.read_bytes() + b"# drift\n")
    with pytest.raises(ValueError, match="live implementation bytes differ"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=tmp_path / "implementation-drift.jsonl",
            dry_run=True,
        )

    implementation_file.write_text('"""Formal implementation fixture."""\n', encoding="utf-8")
    import safetta_mri.environment as environment_module

    live = environment_module.collect_live_environment()
    drifted = deepcopy(live)
    packages = drifted["packages"]
    assert isinstance(packages, list) and packages
    packages[0] = {**packages[0], "version": str(packages[0]["version"]) + ".drift"}
    monkeypatch.setattr(environment_module, "collect_live_environment", lambda: drifted)
    with pytest.raises(ValueError, match="live environment differs"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=tmp_path / "environment-drift.jsonl",
            dry_run=True,
        )


def test_unexpected_midrun_error_leaves_no_final_or_private_staging_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _reseal_real_context(tmp_path, monkeypatch)
    _add_target(context["volume"])
    output = tmp_path / "raw-interrupted.jsonl"

    def unexpected_internal_error(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise LookupError("simulated non-captured internal failure")

    monkeypatch.setattr(
        formal_runner_module,
        "run_paired_volume_benchmark",
        unexpected_internal_error,
    )
    with pytest.raises(LookupError, match="simulated"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=output,
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".*.partial"))


def test_formal_runner_rejects_salt_volume_and_checkpoint_artifact_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _reseal_real_context(tmp_path, monkeypatch)
    output = tmp_path / "out.jsonl"
    monkeypatch.setenv("SAFETTA_ID_SALT", "different-private-salt")
    with pytest.raises(ValueError, match="volume set"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=output,
            dry_run=True,
        )

    monkeypatch.setenv("SAFETTA_ID_SALT", ID_SALT)
    extra_volume = context["data_root"] / "extra.h5"
    _write_kspace_only(extra_volume)
    with pytest.raises(ValueError, match="volume set"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=output,
            dry_run=True,
        )
    extra_volume.unlink()

    checkpoint = next(iter(context["checkpoints"].glob("*.pt")))
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="extra or modified"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=context["seal"],
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=output,
            dry_run=True,
        )


def test_formal_runner_rejects_sealed_state_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _reseal_real_context(tmp_path, monkeypatch)
    manifest_path = tmp_path / "evidence" / "checkpoints.json"
    manifest = load_config_file(manifest_path)
    assert isinstance(manifest, dict)
    manifest["checkpoints"][0]["checkpoint_state_sha256"] = "e" * 64
    _write_json(manifest_path, manifest)
    seal_path = context["seal"]
    seal_path.unlink()
    seal_protocol(
        protocol_path=tmp_path / "protocol" / "experiment.md",
        config_path=tmp_path / "configs" / "protocol.json",
        output_path=seal_path,
        project_root=tmp_path,
        created_at=datetime(2026, 8, 18, tzinfo=UTC),
    )
    with pytest.raises(ValueError, match="loaded module state"):
        run_formal_benchmark(
            project_root=tmp_path,
            seal_manifest_path=seal_path,
            planned_design_path=context["planned"],
            checkpoint_directory=context["checkpoints"],
            data_root=context["data_root"],
            raw_outcomes_path=tmp_path / "raw.jsonl",
            dry_run=True,
        )


def test_formal_runner_cli_has_no_scientific_override_flags() -> None:
    script = Path(__file__).parents[1] / "scripts" / "run_formal_benchmark.py"
    namespace: dict[str, object] = {"__file__": str(script), "__name__": "not_main"}
    exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), namespace)
    parser = namespace["_parser"]()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--project-root",
                ".",
                "--seal-manifest",
                "seal.json",
                "--planned-design",
                "planned.json",
                "--checkpoint-directory",
                "checkpoints",
                "--data-root",
                "data",
                "--raw-outcomes",
                "raw.jsonl",
                "--mask-seed",
                "999",
            ]
        )
