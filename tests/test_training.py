"""Tests for source-only masks, augmentation, training, and checkpoint provenance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from safetta_mri.conditioning import SamplingOperatorEncoder
from safetta_mri.fastmri import (
    FastMRIVolumeReader,
    build_source_split_manifest,
)
from safetta_mri.model import CompactConditionedVarNet
from safetta_mri.provenance import canonical_config_hash
from safetta_mri.system import (
    ConditionedReconstructionSystem,
    FixedDescriptorOperatorInitializer,
    RACSOnlyOperatorInitializer,
    SpatialOperatorInitializer,
)
from safetta_mri.training import (
    MODEL_ARCHITECTURE_ID,
    SourceCheckpointMetadata,
    build_source_checkpoint_identity,
    build_source_system_from_mapping,
    compute_source_supervised_loss,
    deterministic_training_item_order,
    load_source_checkpoint,
    make_split_robust_input_mask,
    model_architecture_signature,
    sample_source_mask,
    save_source_checkpoint,
    source_model_config_from_mapping,
    source_operator_protocol_from_mapping,
    source_training_config_from_mapping,
    source_training_step,
)

ID_SALT = "test-source-training-id-salt-32-bytes"


def _source_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "model": {
            "architecture_id": MODEL_ARCHITECTURE_ID,
            "cascades": 1,
            "latent_dim": 8,
            "hidden_channels": 4,
            "bottleneck_channels": 6,
            "operator_encoder_hidden_channels": 4,
            "operator_encoder_kernel_size": 5,
            "film_strength": 0.1,
            "base_dc_step": 0.1,
            "minimum_dc_step": 0.0001,
            "maximum_dc_step": 1.0,
            "dc_modulation_bound": 0.5,
        },
        "source_operators": {
            "family": "variable_density_random",
            "conditions": [{"id": "S0", "effective_acceleration": 4, "acs_fraction": 0.125}],
        },
        "training": {
            "optimizer": "adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "epochs": 2,
            "max_steps": 0,
            "gradient_clip_norm": 1.0,
            "amp_policy": "cuda_if_available",
            "augmentation_probability": 0.5,
            "augmentation_removal_fraction": 0.2,
            "checkpoint_selection": {
                "metric": "development_magnitude_l1",
                "direction": "minimize",
            },
            "early_stopping_patience": 2,
        },
    }


def _write_training_volume(path: Path, *, offset: float = 0.0) -> None:
    rng = np.random.default_rng(123)
    kspace = (
        rng.standard_normal((2, 2, 16, 32)) + 1j * rng.standard_normal((2, 2, 16, 32))
    ).astype(np.complex64)
    target = (np.abs(rng.standard_normal((2, 16, 12))) + offset).astype(np.float32)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("kspace", data=kspace)
        handle.create_dataset("reconstruction_rss", data=target)


def _tiny_system(
    seed: int = 0,
    initializer_kind: str = "spatial_encoder",
    *,
    film_strength: float = 0.1,
    base_dc_step: float = 0.1,
    minimum_dc_step: float = 0.0001,
    maximum_dc_step: float = 1.0,
    dc_modulation_bound: float = 0.5,
) -> ConditionedReconstructionSystem:
    torch.manual_seed(seed)
    encoder = SamplingOperatorEncoder(latent_dim=8, hidden_channels=4)
    if initializer_kind == "spatial_encoder":
        initializer = SpatialOperatorInitializer(encoder)
    elif initializer_kind == "fixed_descriptor_encoder":
        initializer = FixedDescriptorOperatorInitializer(encoder)
    elif initializer_kind == "r_acs_only_encoder":
        initializer = RACSOnlyOperatorInitializer(encoder)
    else:
        raise ValueError("bad initializer kind")
    backbone = CompactConditionedVarNet(
        latent_dim=8,
        num_cascades=1,
        hidden_channels=4,
        bottleneck_channels=6,
        film_strength=film_strength,
        base_dc_step=base_dc_step,
        minimum_dc_step=minimum_dc_step,
        maximum_dc_step=maximum_dc_step,
        dc_modulation_bound=dc_modulation_bound,
    )
    return ConditionedReconstructionSystem(initializer, backbone)


def test_source_protocol_is_vdr_only_and_rejects_test_or_seal_material() -> None:
    protocol = source_operator_protocol_from_mapping(_source_config())
    model = source_model_config_from_mapping(_source_config())
    training = source_training_config_from_mapping(_source_config())
    assert protocol.family == "variable_density_random"
    assert protocol.conditions[0].condition_id == "S0"
    assert training.optimizer == "adam"
    assert training.checkpoint_selection_direction == "minimize"
    assert model.operator_encoder_hidden_channels == 4
    assert model.operator_encoder_kernel_size == 5
    assert model.dc_modulation_bound == 0.5

    leaked = _source_config()
    leaked["test_operators"] = [
        {"id": "C3", "family": "jittered_equispaced", "effective_acceleration": 8}
    ]
    with pytest.raises(ValueError, match="cannot access test/seal"):
        source_operator_protocol_from_mapping(leaked)

    sealed = _source_config()
    sealed["sealed_test_locked"] = True
    with pytest.raises(ValueError, match="cannot access test/seal"):
        source_operator_protocol_from_mapping(sealed)

    wrong_family = _source_config()
    source = wrong_family["source_operators"]
    assert isinstance(source, dict)
    source["family"] = "jittered_equispaced"
    with pytest.raises(ValueError, match="variable_density_random"):
        source_operator_protocol_from_mapping(wrong_family)

    incomplete_training = _source_config()
    training_mapping = incomplete_training["training"]
    assert isinstance(training_mapping, dict)
    training_mapping.pop("weight_decay")
    with pytest.raises(ValueError, match="missing fields"):
        source_training_config_from_mapping(incomplete_training)

    incomplete_model = _source_config()
    model_mapping = incomplete_model["model"]
    assert isinstance(model_mapping, dict)
    model_mapping.pop("film_strength")
    with pytest.raises(ValueError, match=r"model mapping.*missing fields"):
        source_model_config_from_mapping(incomplete_model)


def test_formal_source_system_passes_every_behavior_choice_from_config() -> None:
    config = _source_config()
    system = build_source_system_from_mapping(config, initializer_kind="spatial_encoder")
    encoder = system.initializer.encoder
    backbone = system.backbone

    assert encoder.hidden_channels == 4
    assert encoder.kernel_size == 5
    assert backbone.film_strength == 0.1
    assert backbone.base_dc_step == 0.1
    assert backbone.minimum_dc_step == 0.0001
    assert backbone.maximum_dc_step == 1.0
    assert backbone.dc_modulation_bound == 0.5
    for cascade in backbone.cascades:
        assert cascade.regularizer.bottleneck_film.modulation_strength == 0.1
        assert cascade.dc_step.base_step == 0.1
        assert cascade.dc_step.minimum_step == 0.0001
        assert cascade.dc_step.maximum_step == 1.0
        assert cascade.dc_step.modulation_bound == 0.5

    r_acs_system = build_source_system_from_mapping(config, initializer_kind="r_acs_only_encoder")
    assert isinstance(r_acs_system.initializer, RACSOnlyOperatorInitializer)
    assert r_acs_system.initializer.encoder.hidden_channels == encoder.hidden_channels
    assert r_acs_system.initializer.encoder.kernel_size == encoder.kernel_size


def test_source_mask_uses_explicit_seed_and_existing_vdr_family() -> None:
    condition = source_operator_protocol_from_mapping(_source_config()).conditions[0]
    first = sample_source_mask(
        64,
        condition,
        volume_id="vol-a",
        slice_index=2,
        epoch=1,
        mask_seed=99,
    )
    second = sample_source_mask(
        64,
        condition,
        volume_id="vol-a",
        slice_index=2,
        epoch=1,
        mask_seed=99,
    )
    changed = sample_source_mask(
        64,
        condition,
        volume_id="vol-a",
        slice_index=2,
        epoch=1,
        mask_seed=100,
    )

    assert first.metadata.family == "variable_density_random"
    assert torch.equal(first.full_mask, second.full_mask)
    assert first.metadata.seed == second.metadata.seed
    assert not torch.equal(first.full_mask, changed.full_mask)
    assert bool(first.full_mask[first.acs_mask].all())


def test_split_robust_augmentation_is_deterministic_50_percent_and_preserves_acs() -> None:
    full = torch.zeros(100, dtype=torch.bool)
    full[::3] = True
    acs = torch.zeros_like(full)
    acs[46:54] = True
    full[acs] = True

    first = make_split_robust_input_mask(
        full,
        acs,
        volume_id="vol-a",
        slice_index=4,
        epoch=2,
        augmentation_seed=77,
        probability=1.0,
    )
    second = make_split_robust_input_mask(
        full,
        acs,
        volume_id="vol-a",
        slice_index=4,
        epoch=2,
        augmentation_seed=77,
        probability=1.0,
    )
    non_acs_count = int((full & ~acs).sum())

    assert torch.equal(first.input_mask, second.input_mask)
    assert first.seed == second.seed
    assert first.removed_line_count == round(non_acs_count * 0.2)
    assert bool(first.input_mask[acs].all())
    assert torch.equal(first.input_mask & acs, acs)
    assert torch.equal(full, full.clone())  # the conditioner mask is unchanged

    # The deterministic hash gate implements the specified probability rather
    # than using process-global RNG state.
    applied = 0
    for index in range(400):
        result = make_split_robust_input_mask(
            full,
            acs,
            volume_id=f"vol-{index}",
            slice_index=0,
            epoch=0,
            augmentation_seed=77,
        )
        applied += int(result.applied)
    assert 0.43 <= applied / 400 <= 0.57


def test_supervised_loss_has_exact_crop_scale_and_finite_gradients(tmp_path: Path) -> None:
    path = tmp_path / "source.h5"
    _write_training_volume(path)
    sample = FastMRIVolumeReader(path, data_root=tmp_path, id_salt=ID_SALT).read_slice(0)
    condition = source_operator_protocol_from_mapping(_source_config()).conditions[0]
    system = _tiny_system()

    output = compute_source_supervised_loss(
        system,
        sample,
        condition,
        mask_seed=5,
        augmentation_seed=7,
        epoch=0,
        enable_augmentation=True,
        training_config=source_training_config_from_mapping(_source_config()),
    )
    output.loss.backward()

    assert output.prediction_rss.shape == output.target_rss.shape == (12, 12)
    assert output.scale.ndim == 0 and output.scale.item() > 0
    assert torch.isfinite(output.loss)
    assert torch.equal(output.full_mask, output.full_mask.clone())
    assert bool(output.input_mask[output.acs_mask].all())
    gradients = [parameter.grad for parameter in system.parameters() if parameter.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)


def test_source_training_step_is_finite_and_updates_parameters(tmp_path: Path) -> None:
    path = tmp_path / "source.h5"
    _write_training_volume(path)
    sample = FastMRIVolumeReader(path, data_root=tmp_path, id_salt=ID_SALT).read_slice(0)
    condition = source_operator_protocol_from_mapping(_source_config()).conditions[0]
    system = _tiny_system()
    optimizer = torch.optim.Adam(system.parameters(), lr=1e-3)
    before = {name: value.detach().clone() for name, value in system.state_dict().items()}

    result = source_training_step(
        system,
        optimizer,
        sample,
        condition,
        mask_seed=5,
        augmentation_seed=7,
        epoch=0,
        training_config=source_training_config_from_mapping(_source_config()),
    )

    assert np.isfinite(result.loss) and result.loss >= 0
    assert np.isfinite(result.scale) and result.scale > 0
    assert any(
        not torch.equal(before[name], after)
        for name, after in system.state_dict().items()
        if after.dtype.is_floating_point or after.is_complex()
    )


def test_all_checkpoint_initializer_groups_train_with_shared_source_provenance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "source.h5"
    _write_training_volume(path)
    sample = FastMRIVolumeReader(path, data_root=tmp_path, id_salt=ID_SALT).read_slice(0)
    condition = source_operator_protocol_from_mapping(_source_config()).conditions[0]
    training = source_training_config_from_mapping(_source_config())
    identities = {}

    for kind in ("spatial_encoder", "fixed_descriptor_encoder", "r_acs_only_encoder"):
        system = _tiny_system(12, kind)
        optimizer = torch.optim.Adam(
            system.parameters(),
            lr=training.learning_rate,
            weight_decay=training.weight_decay,
        )
        result = source_training_step(
            system,
            optimizer,
            sample,
            condition,
            mask_seed=8,
            augmentation_seed=9,
            epoch=0,
            training_config=training,
        )
        assert np.isfinite(result.loss)
        identities[kind] = build_source_checkpoint_identity(
            system,
            config_hash="d" * 64,
            split_manifest_hash="e" * 64,
            seed=44,
            initializer_kind=kind,
        )

    spatial = identities["spatial_encoder"]
    fixed = identities["fixed_descriptor_encoder"]
    r_acs = identities["r_acs_only_encoder"]
    assert spatial.config_hash == fixed.config_hash == "d" * 64
    assert r_acs.config_hash == spatial.config_hash
    assert spatial.split_manifest_hash == fixed.split_manifest_hash == r_acs.split_manifest_hash
    assert spatial.split_manifest_hash == "e" * 64
    assert spatial.seed == fixed.seed == r_acs.seed == 44
    assert (
        len({spatial.checkpoint_group_id, fixed.checkpoint_group_id, r_acs.checkpoint_group_id})
        == 3
    )


def test_fixed_descriptor_initializer_is_invariant_to_realized_source_operator() -> None:
    system = _tiny_system(3, "fixed_descriptor_encoder")
    first_mask = torch.zeros(64)
    second_mask = torch.zeros(64)
    first_mask[::4] = 1
    second_mask[1::5] = 1
    first = system.operator_latent(first_mask, 4.0, 0.08)
    second = system.operator_latent(second_mask, 8.0, 0.04)

    torch.testing.assert_close(first, second)


def test_training_item_order_is_epoch_seed_deterministic_and_role_preserving() -> None:
    conditions = source_operator_protocol_from_mapping(_source_config()).conditions
    counts = {"train-vol-a": 7, "train-vol-b": 5}
    first = deterministic_training_item_order(counts, conditions, seed=91, epoch=0)
    repeated = deterministic_training_item_order(counts, conditions, seed=91, epoch=0)
    next_epoch = deterministic_training_item_order(counts, conditions, seed=91, epoch=1)

    assert first == repeated
    assert first != next_epoch
    assert {item.volume_id for item in first} == set(counts)
    assert len(first) == sum(counts.values()) * len(conditions)


@pytest.mark.parametrize(
    "changed_behavior",
    [
        {"film_strength": 0.2},
        {"base_dc_step": 0.2},
        {"minimum_dc_step": 0.001},
        {"maximum_dc_step": 0.8},
        {"dc_modulation_bound": 0.7},
    ],
)
def test_architecture_signature_hashes_scalar_behavior_with_same_tensor_schema(
    changed_behavior: dict[str, float],
) -> None:
    reference = _tiny_system(11)
    changed = _tiny_system(11, **changed_behavior)

    reference_schema = {
        name: (tuple(tensor.shape), tensor.dtype) for name, tensor in reference.state_dict().items()
    }
    changed_schema = {
        name: (tuple(tensor.shape), tensor.dtype) for name, tensor in changed.state_dict().items()
    }
    assert changed_schema == reference_schema
    assert model_architecture_signature(changed) != model_architecture_signature(reference)


def test_fixed_descriptor_values_are_part_of_architecture_signature() -> None:
    reference = _tiny_system(11, "fixed_descriptor_encoder")
    changed = _tiny_system(11, "fixed_descriptor_encoder")
    with torch.no_grad():
        changed.initializer.fixed_descriptor_mask[1] = ~changed.initializer.fixed_descriptor_mask[1]

    assert {
        name: (tuple(tensor.shape), tensor.dtype) for name, tensor in reference.state_dict().items()
    } == {
        name: (tuple(tensor.shape), tensor.dtype) for name, tensor in changed.state_dict().items()
    }
    assert model_architecture_signature(changed) != model_architecture_signature(reference)


def test_r_acs_identity_matches_parameter_schema_but_has_distinct_versioned_signature() -> None:
    spatial = _tiny_system(13, "spatial_encoder")
    reference = _tiny_system(13, "r_acs_only_encoder")
    changed = _tiny_system(13, "r_acs_only_encoder")
    with torch.no_grad():
        changed.initializer.r_acs_descriptor_version.add_(1)

    spatial_parameters = {
        name: (tuple(parameter.shape), parameter.dtype)
        for name, parameter in spatial.named_parameters()
    }
    r_acs_parameters = {
        name: (tuple(parameter.shape), parameter.dtype)
        for name, parameter in reference.named_parameters()
    }
    assert r_acs_parameters == spatial_parameters
    assert model_architecture_signature(reference) != model_architecture_signature(spatial)
    assert model_architecture_signature(changed) != model_architecture_signature(reference)


def test_r_acs_checkpoint_roundtrip_rejects_kind_and_behavior_buffer_tampering(
    tmp_path: Path,
) -> None:
    source = _tiny_system(17, "r_acs_only_encoder")
    optimizer = torch.optim.Adam(source.parameters(), lr=1e-3)
    identity = build_source_checkpoint_identity(
        source,
        config_hash="7" * 64,
        split_manifest_hash="8" * 64,
        seed=19,
        initializer_kind="r_acs_only_encoder",
    )
    metadata = SourceCheckpointMetadata(
        identity=identity,
        epoch=0,
        step=0,
        selection_metric="development_magnitude_l1",
        selection_direction="minimize",
        selection_value=1.0,
    )
    checkpoint = tmp_path / "r-acs.pt"
    save_source_checkpoint(checkpoint, source, optimizer, metadata)

    restored = _tiny_system(23, "r_acs_only_encoder")
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
    assert (
        load_source_checkpoint(
            checkpoint,
            restored,
            restored_optimizer,
            expected_identity=identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        ).identity.initializer_kind
        == "r_acs_only_encoder"
    )

    spatial = _tiny_system(23, "spatial_encoder")
    spatial_identity = build_source_checkpoint_identity(
        spatial,
        config_hash="7" * 64,
        split_manifest_hash="8" * 64,
        seed=19,
        initializer_kind="spatial_encoder",
    )
    with pytest.raises(ValueError, match="initializer kind"):
        load_source_checkpoint(
            checkpoint,
            spatial,
            torch.optim.Adam(spatial.parameters(), lr=1e-3),
            expected_identity=spatial_identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["model_state"]["initializer.r_acs_descriptor_version"].add_(1)
    tampered_buffer = tmp_path / "r-acs-tampered-buffer.pt"
    torch.save(payload, tampered_buffer)
    with pytest.raises(ValueError, match="behavior buffer"):
        load_source_checkpoint(
            tampered_buffer,
            restored,
            restored_optimizer,
            expected_identity=identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["metadata"]["initializer_kind"] = "spatial_encoder"
    tampered_kind = tmp_path / "r-acs-tampered-kind.pt"
    torch.save(payload, tampered_kind)
    with pytest.raises(ValueError, match="checkpoint_group_id"):
        load_source_checkpoint(
            tampered_kind,
            restored,
            restored_optimizer,
            expected_identity=identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )


def test_checkpoint_load_rejects_same_schema_behavior_drift(tmp_path: Path) -> None:
    source = _tiny_system(23)
    source_optimizer = torch.optim.Adam(source.parameters(), lr=1e-3)
    source_identity = build_source_checkpoint_identity(
        source,
        config_hash="a" * 64,
        split_manifest_hash="b" * 64,
        seed=3,
        initializer_kind="spatial_encoder",
    )
    checkpoint = tmp_path / "source.pt"
    save_source_checkpoint(
        checkpoint,
        source,
        source_optimizer,
        SourceCheckpointMetadata(
            identity=source_identity,
            epoch=0,
            step=0,
            selection_metric="development_magnitude_l1",
            selection_direction="minimize",
            selection_value=1.0,
        ),
    )

    drifted = _tiny_system(23, film_strength=0.2)
    drifted_identity = build_source_checkpoint_identity(
        drifted,
        config_hash="a" * 64,
        split_manifest_hash="b" * 64,
        seed=3,
        initializer_kind="spatial_encoder",
    )
    assert drifted_identity.model_architecture_signature != (
        source_identity.model_architecture_signature
    )
    with pytest.raises(ValueError, match="architecture signature"):
        load_source_checkpoint(
            checkpoint,
            drifted,
            torch.optim.Adam(drifted.parameters(), lr=1e-3),
            expected_identity=drifted_identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )


def test_checkpoint_roundtrip_corruption_and_hash_mismatch(tmp_path: Path) -> None:
    source_path = tmp_path / "source.h5"
    _write_training_volume(source_path)
    sample = FastMRIVolumeReader(source_path, data_root=tmp_path, id_salt=ID_SALT).read_slice(0)
    condition = source_operator_protocol_from_mapping(_source_config()).conditions[0]
    system = _tiny_system(2)
    optimizer = torch.optim.Adam(system.parameters(), lr=1e-3)
    source_training_step(
        system,
        optimizer,
        sample,
        condition,
        mask_seed=1,
        augmentation_seed=2,
        epoch=0,
        training_config=source_training_config_from_mapping(_source_config()),
    )
    identity = build_source_checkpoint_identity(
        system,
        config_hash="a" * 64,
        split_manifest_hash="b" * 64,
        seed=3,
        initializer_kind="spatial_encoder",
    )
    metadata = SourceCheckpointMetadata(
        identity=identity,
        epoch=4,
        step=5,
        selection_metric="development_magnitude_l1",
        selection_direction="minimize",
        selection_value=0.25,
    )
    checkpoint = tmp_path / "source.pt"
    save_source_checkpoint(checkpoint, system, optimizer, metadata)

    restored = _tiny_system(99)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.5)
    loaded = load_source_checkpoint(
        checkpoint,
        restored,
        restored_optimizer,
        expected_identity=identity,
        expected_selection_metric="development_magnitude_l1",
        expected_selection_direction="minimize",
        map_location="cpu",
    )
    assert loaded == metadata
    for name, value in system.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name])
    assert restored_optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)

    fixed_system = _tiny_system(99, "fixed_descriptor_encoder")
    fixed_identity = build_source_checkpoint_identity(
        fixed_system,
        config_hash="a" * 64,
        split_manifest_hash="b" * 64,
        seed=3,
        initializer_kind="fixed_descriptor_encoder",
    )
    with pytest.raises(ValueError, match="initializer kind"):
        load_source_checkpoint(
            checkpoint,
            fixed_system,
            torch.optim.Adam(fixed_system.parameters()),
            expected_identity=fixed_identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )

    untouched = _tiny_system(101)
    untouched_before = {name: value.clone() for name, value in untouched.state_dict().items()}
    mismatched_identity = build_source_checkpoint_identity(
        untouched,
        config_hash="c" * 64,
        split_manifest_hash="b" * 64,
        seed=3,
        initializer_kind="spatial_encoder",
    )
    with pytest.raises(ValueError, match="config hash"):
        load_source_checkpoint(
            checkpoint,
            untouched,
            torch.optim.Adam(untouched.parameters()),
            expected_identity=mismatched_identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )
    for name, value in untouched.state_dict().items():
        torch.testing.assert_close(value, untouched_before[name])

    tampered_values = {
        "model_architecture_id": "different_architecture_v1",
        "model_architecture_signature": "f" * 64,
        "training_objective_version": "different_objective_v1",
        "mask_generator_version": "different_mask_v1",
        "sensitivity_estimator_id": "different_sensitivity_v1",
        "checkpoint_group_id": "srcgrp-" + "0" * 64,
        "selection_metric": "different_metric",
    }
    for index, (field, value) in enumerate(tampered_values.items()):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert isinstance(payload, dict) and isinstance(payload["metadata"], dict)
        payload["metadata"][field] = value
        tampered = tmp_path / f"tampered-{index}.pt"
        torch.save(payload, tampered)
        with pytest.raises(ValueError):
            load_source_checkpoint(
                tampered,
                restored,
                restored_optimizer,
                expected_identity=identity,
                expected_selection_metric="development_magnitude_l1",
                expected_selection_direction="minimize",
            )

    checkpoint.write_bytes(b"not a torch checkpoint")
    with pytest.raises(ValueError, match="corrupt"):
        load_source_checkpoint(
            checkpoint,
            restored,
            restored_optimizer,
            expected_identity=identity,
            expected_selection_metric="development_magnitude_l1",
            expected_selection_direction="minimize",
        )


def test_training_cli_help_missing_inputs_and_path_free_dry_run(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "scripts" / "train_source.py"
    environment = os.environ.copy()
    environment["SAFETTA_ID_SALT"] = ID_SALT
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(project_root / "src"), environment.get("PYTHONPATH", "")])
    )
    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "--dry-run" in help_result.stdout
    assert "--initializer-kind" in help_result.stdout
    assert "--learning-rate" not in help_result.stdout
    assert "--epochs" not in help_result.stdout

    missing_result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--data-root",
            str(tmp_path / "missing"),
            "--source-config",
            str(tmp_path / "missing.yaml"),
            "--split-manifest",
            str(tmp_path / "missing.json"),
            "--checkpoint",
            str(tmp_path / "source.pt"),
            "--seed",
            "1",
            "--initializer-kind",
            "spatial_encoder",
            "--dry-run",
        ],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_result.returncode != 0

    data_root = tmp_path / "data"
    data_root.mkdir()
    _write_training_volume(data_root / "one.h5")
    _write_training_volume(data_root / "two.h5", offset=1.0)
    readers = [
        FastMRIVolumeReader(data_root / name, data_root=data_root, id_salt=ID_SALT)
        for name in ("one.h5", "two.h5")
    ]
    manifest = build_source_split_manifest(
        [reader.metadata.volume_id for reader in readers], seed="split"
    )
    config_path = tmp_path / "source.json"
    manifest_path = tmp_path / "manifest.json"
    config_path.write_text(json.dumps(_source_config()), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    dry_result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--data-root",
            str(data_root),
            "--source-config",
            str(config_path),
            "--split-manifest",
            str(manifest_path),
            "--checkpoint",
            str(tmp_path / "source.pt"),
            "--seed",
            "1",
            "--initializer-kind",
            "r_acs_only_encoder",
            "--dry-run",
        ],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_result.returncode == 0, dry_result.stderr
    summary = json.loads(dry_result.stdout)
    assert summary["status"] == "validated_dry_run"
    assert summary["initializer_kind"] == "r_acs_only_encoder"
    assert summary["checkpoint_consumers"] == ["R0", "RT"]
    assert summary["training_choices_source"] == "source_config_only"
    assert summary["test_or_seal_material_accessed"] is False
    assert str(data_root) not in dry_result.stdout
    assert not (tmp_path / "source.pt").exists()

    override_result = subprocess.run(
        [
            *dry_result.args,
            "--learning-rate",
            "0.1",
        ],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert override_result.returncode != 0
    assert "unrecognized arguments" in override_result.stderr

    actual_config = _source_config()
    actual_training = actual_config["training"]
    assert isinstance(actual_training, dict)
    actual_training["epochs"] = 1
    actual_training["max_steps"] = 1
    actual_training["early_stopping_patience"] = None
    actual_config_path = tmp_path / "actual-source.json"
    actual_config_path.write_text(json.dumps(actual_config), encoding="utf-8")
    actual_checkpoint = tmp_path / "actual-source.pt"
    actual_result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--data-root",
            str(data_root),
            "--source-config",
            str(actual_config_path),
            "--split-manifest",
            str(manifest_path),
            "--checkpoint",
            str(actual_checkpoint),
            "--seed",
            "1",
            "--initializer-kind",
            "fixed_descriptor_encoder",
            "--device",
            "cpu",
        ],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert actual_result.returncode == 0, actual_result.stderr
    actual_summary = json.loads(actual_result.stdout)
    assert actual_summary["selected_best_epoch"] == 0
    assert actual_summary["numeric_training_diagnostics_emitted"] is False
    assert "development_l1_mean" not in actual_summary
    assert actual_checkpoint.is_file()

    actual_system = build_source_system_from_mapping(
        actual_config,
        initializer_kind="fixed_descriptor_encoder",
    )
    actual_training_config = source_training_config_from_mapping(actual_config)
    actual_optimizer = torch.optim.Adam(
        actual_system.parameters(),
        lr=actual_training_config.learning_rate,
        weight_decay=actual_training_config.weight_decay,
    )
    actual_identity = build_source_checkpoint_identity(
        actual_system,
        config_hash=canonical_config_hash(actual_config),
        split_manifest_hash=manifest.semantic_hash,
        seed=1,
        initializer_kind="fixed_descriptor_encoder",
    )
    selected = load_source_checkpoint(
        actual_checkpoint,
        actual_system,
        actual_optimizer,
        expected_identity=actual_identity,
        expected_selection_metric="development_magnitude_l1",
        expected_selection_direction="minimize",
        map_location="cpu",
    )
    assert selected.epoch == 0
    assert selected.step == 1
