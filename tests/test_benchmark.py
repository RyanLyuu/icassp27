"""Tests for the formal paired volume benchmark boundary."""

from __future__ import annotations

import json

import pytest
import torch
from torch import Tensor, nn

import safetta_mri.benchmark as benchmark_module
from safetta_mri.adaptation import (
    AdaptationCheckpoint,
    AdaptationRecord,
    GuardedAdaptationConfig,
    GuardedAdaptationResult,
)
from safetta_mri.benchmark import (
    BenchmarkCheckpointSet,
    BenchmarkCondition,
    BenchmarkProtocol,
    MethodCheckpoint,
    VolumeCase,
    assert_json_safe,
    build_slice_role_manifest,
    module_state_sha256,
    run_paired_volume_benchmark,
)
from safetta_mri.conditioning import SamplingOperatorEncoder
from safetta_mri.metrics import VolumeMetricRecord
from safetta_mri.operators import multi_coil_adjoint, multi_coil_forward
from safetta_mri.system import (
    ConditionedReconstructionSystem,
    FixedDescriptorOperatorInitializer,
    SpatialOperatorInitializer,
)


class _TinyBackbone(nn.Module):
    """Small differentiable stand-in retaining the production backbone contract."""

    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.gain = nn.Parameter(torch.tensor(0.8))
        self.batch_sizes: list[int] = []

    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        latent: Tensor,
    ) -> Tensor:
        self.batch_sizes.append(int(input_kspace.shape[0]))
        base = multi_coil_adjoint(input_kspace, sensitivity_maps, input_mask)
        height, width = base.shape[-2:]
        yy = torch.linspace(-1.0, 1.0, height, device=base.device, dtype=base.real.dtype)
        xx = torch.linspace(-1.0, 1.0, width, device=base.device, dtype=base.real.dtype)
        pattern = torch.outer(yy, xx).to(dtype=base.dtype)
        adjustment = latent[:, 0].reshape(-1, 1, 1).to(base.dtype) * pattern
        return self.gain.to(base.dtype) * base + adjustment


class _OOMBackbone(_TinyBackbone):
    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        latent: Tensor,
    ) -> Tensor:
        del input_kspace, sensitivity_maps, input_mask, latent
        raise torch.cuda.OutOfMemoryError("synthetic out of memory")


class _NonfiniteBackbone(_TinyBackbone):
    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        latent: Tensor,
    ) -> Tensor:
        del input_mask, latent
        shape = (input_kspace.shape[0], *input_kspace.shape[-2:])
        return torch.full(shape, complex(float("nan"), 0.0), dtype=input_kspace.dtype)


class _AdaptationOOMBackbone(_TinyBackbone):
    """Fail only on the selected-slice batch, leaving frozen deployment valid."""

    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        latent: Tensor,
    ) -> Tensor:
        if input_kspace.shape[0] == 1:
            raise torch.cuda.OutOfMemoryError("synthetic adaptation-only out of memory")
        return super().forward(input_kspace, sensitivity_maps, input_mask, latent)


class _AdaptationNonfiniteBackbone(_TinyBackbone):
    """Return non-finite values only during selected-slice adaptation."""

    def forward(
        self,
        input_kspace: Tensor,
        sensitivity_maps: Tensor,
        input_mask: Tensor,
        latent: Tensor,
    ) -> Tensor:
        if input_kspace.shape[0] == 1:
            shape = (input_kspace.shape[0], *input_kspace.shape[-2:])
            return torch.full(shape, complex(float("nan"), 0.0), dtype=input_kspace.dtype)
        return super().forward(input_kspace, sensitivity_maps, input_mask, latent)


def _system(*, spatial: bool, backbone: nn.Module | None = None) -> ConditionedReconstructionSystem:
    encoder = SamplingOperatorEncoder(latent_dim=2, hidden_channels=2, kernel_size=3)
    initializer = (
        SpatialOperatorInitializer(encoder)
        if spatial
        else FixedDescriptorOperatorInitializer(encoder)
    )
    return ConditionedReconstructionSystem(initializer, backbone or _TinyBackbone())


def _checkpoints(
    *,
    fixed_backbone: nn.Module | None = None,
    spatial_backbone: nn.Module | None = None,
) -> BenchmarkCheckpointSet:
    torch.manual_seed(11)
    fixed_system = _system(spatial=False, backbone=fixed_backbone)
    spatial_system = _system(spatial=True, backbone=spatial_backbone)
    fixed = MethodCheckpoint.from_system(
        fixed_system,
        artifact_sha256="1" * 64,
        training_seed=17,
    )
    spatial = MethodCheckpoint.from_system(
        spatial_system,
        artifact_sha256="2" * 64,
        training_seed=17,
    )
    return BenchmarkCheckpointSet(b3=fixed, b4=fixed, b5=spatial, p=spatial)


def _case(*, target_scale: float = 1.0, training_seed: int = 17) -> VolumeCase:
    generator = torch.Generator().manual_seed(91)
    real = torch.randn((3, 8, 16), generator=generator)
    imag = torch.randn((3, 8, 16), generator=generator)
    image = torch.complex(real, imag)
    sensitivity = torch.ones((3, 1, 8, 16), dtype=torch.complex64)
    full_kspace = multi_coil_forward(image, sensitivity, torch.ones(16, dtype=torch.bool))
    target = image.abs()[..., 4:12] * target_scale
    return VolumeCase(
        volume_id="vol-0001",
        full_kspace=full_kspace,
        target_magnitude=target,
        condition=BenchmarkCondition(
            condition_id="C1",
            family="jittered_equispaced",
            effective_acceleration=2.0,
            acs_fraction=0.25,
        ),
        mask_seed=29,
        training_seed=training_seed,
    )


def _protocol(**changes: object) -> BenchmarkProtocol:
    values: dict[str, object] = {
        "config_sha256": "a" * 64,
        "protocol_sha256": "b" * 64,
        "implementation_sha256": "c" * 64,
        "adaptation": GuardedAdaptationConfig(
            max_steps=1,
            learning_rate=1e-2,
            latent_l2=1e-3,
            gradient_clip_norm=1.0,
            guard_check_every=1,
            guard_patience_checks=1,
            minimum_relative_guard_improvement=1e-3,
            rollback_if_guard_not_improved=True,
        ),
        "requested_adaptation_slices": 1,
        "adaptation_edge_fraction": 0.0,
        "split_fractions": (0.5, 0.25, 0.25),
        "split_frequency_bands": 2,
        "min_lambda_lines": 1,
        "min_gamma_lines": 1,
    }
    values.update(changes)
    return BenchmarkProtocol(**values)  # type: ignore[arg-type]


def test_formal_protocol_requires_bound_accepted_sensitivity_validation() -> None:
    with pytest.raises(ValueError, match="requires seal and sensitivity-validation hashes"):
        _protocol(execution_scope="sealed_formal")
    with pytest.raises(ValueError, match="requires an accepted sensitivity validation"):
        _protocol(
            execution_scope="sealed_formal",
            seal_sha256="a" * 64,
            sensitivity_validation_sha256="b" * 64,
        )

    formal = _protocol(
        execution_scope="sealed_formal",
        seal_sha256="a" * 64,
        sensitivity_validation_sha256="b" * 64,
        sensitivity_formal_use_approved=True,
    )
    assert formal.execution_scope == "sealed_formal"


def test_volume_case_is_path_free_and_validates_tensor_contract() -> None:
    case = _case()
    assert case.full_kspace.shape == (3, 1, 8, 16)
    assert case.target_magnitude.shape == (3, 8, 8)
    assert not hasattr(case, "source_path")

    with pytest.raises(ValueError, match="pseudonymous"):
        VolumeCase(
            volume_id="C:/raw/subject.h5",
            full_kspace=case.full_kspace,
            target_magnitude=case.target_magnitude,
            condition=case.condition,
            mask_seed=1,
            training_seed=17,
        )
    with pytest.raises(TypeError, match="complex64 or complex128"):
        VolumeCase(
            volume_id="vol-bad",
            full_kspace=case.full_kspace.real,
            target_magnitude=case.target_magnitude,
            condition=case.condition,
            mask_seed=1,
            training_seed=17,
        )
    bad_target = case.target_magnitude.clone()
    bad_target[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        VolumeCase(
            volume_id="vol-bad",
            full_kspace=case.full_kspace,
            target_magnitude=bad_target,
            condition=case.condition,
            mask_seed=1,
            training_seed=17,
        )


def test_checkpoint_hashes_and_exact_pair_relationships_are_enforced() -> None:
    system = _system(spatial=False)
    with pytest.raises(ValueError, match="does not match"):
        MethodCheckpoint(
            system=system,
            artifact_sha256="1" * 64,
            state_sha256="0" * 64,
            training_seed=17,
        )

    first = MethodCheckpoint.from_system(system, artifact_sha256="1" * 64, training_seed=17)
    duplicate_system = _system(spatial=False)
    duplicate_system.load_state_dict(system.state_dict())
    duplicate = MethodCheckpoint.from_system(
        duplicate_system, artifact_sha256="1" * 64, training_seed=17
    )
    spatial_system = _system(spatial=True)
    spatial = MethodCheckpoint.from_system(
        spatial_system, artifact_sha256="2" * 64, training_seed=17
    )
    with pytest.raises(ValueError, match="exactly one shared fixed"):
        BenchmarkCheckpointSet(b3=first, b4=duplicate, b5=spatial, p=spatial)


def test_paired_run_has_shared_operator_partition_and_all_terminal_cells() -> None:
    case = _case()
    checkpoints = _checkpoints()
    outcomes = run_paired_volume_benchmark(
        case,
        protocol=_protocol(),
        checkpoints=checkpoints,
    )

    assert [outcome.method for outcome in outcomes] == ["B3", "B4", "B5", "P"]
    assert len({outcome.record["run_id"] for outcome in outcomes}) == 4
    assert len({outcome.record["acquisition_mask_sha256"] for outcome in outcomes}) == 1
    assert len({outcome.record["partition_sha256"] for outcome in outcomes}) == 1
    assert (
        len({json.dumps(outcome.record["split_counts"], sort_keys=True) for outcome in outcomes})
        == 1
    )
    assert all(outcome.status == "completed" for outcome in outcomes)
    assert all(outcome.record["fallback_used"] is False for outcome in outcomes)
    assert all(outcome.record["fallback_description"] is None for outcome in outcomes)
    assert all(outcome.record["failure_reason"] is None for outcome in outcomes)
    assert all(outcome.record["n_reconstructed_slices"] == 3 for outcome in outcomes)
    assert all(outcome.record["adaptation_indices"] == [1] for outcome in outcomes)
    assert all(outcome.record["non_adaptation_indices"] == [0, 2] for outcome in outcomes)
    assert all(outcome.record["metrics"] is not None for outcome in outcomes)
    assert all(outcome.record["adaptation_subset_metrics"] is not None for outcome in outcomes)
    assert all(outcome.record["non_adaptation_subset_metrics"] is not None for outcome in outcomes)
    assert all(outcome.record["peak_memory_bytes"] is None for outcome in outcomes)
    assert all(outcome.record["peak_memory_numerator_bytes"] is None for outcome in outcomes)
    assert all(
        outcome.record["frozen_peak_memory_bytes_denominator"] is None for outcome in outcomes
    )
    assert all(outcome.record["peak_memory_ratio_vs_frozen"] is None for outcome in outcomes)
    assert outcomes[0].record["adaptation_seconds"] is None
    assert outcomes[2].record["adaptation_seconds"] is None
    assert isinstance(outcomes[1].record["adaptation_seconds"], float)
    assert isinstance(outcomes[3].record["adaptation_seconds"], float)
    assert isinstance(outcomes[0].record["frozen_inference_seconds"], float)
    assert isinstance(outcomes[2].record["frozen_inference_seconds"], float)
    assert all(isinstance(outcome.record["final_inference_seconds"], float) for outcome in outcomes)
    assert all(outcome.record["adaptation_target_access"] is False for outcome in outcomes)
    assert all(outcome.record["model_selection_target_access"] is False for outcome in outcomes)
    role_hashes = {outcome.record["slice_role_sha256"] for outcome in outcomes}
    assert len(role_hashes) == 1
    role_hash = next(iter(role_hashes))
    for outcome in outcomes:
        for name in (
            "metrics",
            "adaptation_subset_metrics",
            "non_adaptation_subset_metrics",
        ):
            metric = outcome.record[name]
            assert isinstance(metric, dict)
            assert metric["slice_role_sha256"] == role_hash
    json.dumps([outcome.to_dict() for outcome in outcomes], allow_nan=False)

    fixed_backbone = checkpoints.b3.system.backbone
    spatial_backbone = checkpoints.b5.system.backbone
    assert isinstance(fixed_backbone, _TinyBackbone)
    assert isinstance(spatial_backbone, _TinyBackbone)
    assert 1 in fixed_backbone.batch_sizes and 3 in fixed_backbone.batch_sizes
    assert 1 in spatial_backbone.batch_sizes and 3 in spatial_backbone.batch_sizes


def test_target_mutation_cannot_change_latent_or_guard_selection_and_residual_resets() -> None:
    checkpoints = _checkpoints()
    protocol = _protocol()
    first = run_paired_volume_benchmark(
        _case(target_scale=1.0), protocol=protocol, checkpoints=checkpoints
    )
    second = run_paired_volume_benchmark(
        _case(target_scale=1.7), protocol=protocol, checkpoints=checkpoints
    )

    for index in (1, 3):
        assert (
            first[index].record["selected_latent_sha256"]
            == second[index].record["selected_latent_sha256"]
        )
        assert first[index].record["guard_audit"] == second[index].record["guard_audit"]
        assert first[index].record["residual_initial_norm"] == 0.0
        assert second[index].record["residual_initial_norm"] == 0.0
    assert first[3].record["metrics"] != second[3].record["metrics"]


def test_normal_guard_baseline_selection_is_completed_not_fallback() -> None:
    strict_baseline_gate = GuardedAdaptationConfig(
        max_steps=1,
        learning_rate=1e-2,
        latent_l2=1e-3,
        gradient_clip_norm=1.0,
        guard_check_every=1,
        guard_patience_checks=1,
        minimum_relative_guard_improvement=1.0,
        rollback_if_guard_not_improved=True,
    )
    outcomes = run_paired_volume_benchmark(
        _case(),
        protocol=_protocol(adaptation=strict_baseline_gate),
        checkpoints=_checkpoints(),
    )

    for index in (1, 3):
        outcome = outcomes[index]
        assert outcome.status == "completed"
        assert outcome.record["fallback_used"] is False
        assert outcome.record["fallback_description"] is None
        assert outcome.record["guard_selected_baseline"] is True
        assert outcome.record["guard_rolled_back"] is True
        assert outcome.record["guard_audit"]["selected_step"] == 0


def test_normal_guard_rewind_to_earlier_checkpoint_is_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def select_earlier_checkpoint(**kwargs: object) -> GuardedAdaptationResult:
        base = kwargs["base_latent"]
        assert isinstance(base, Tensor)
        selected = torch.full_like(base, 0.1)
        last = torch.full_like(base, 0.2)
        history = (
            AdaptationRecord(0, None, None, None, None, 1.0, True),
            AdaptationRecord(1, 0.8, 0.8, 0.0, 0.1, 0.7, True),
            AdaptationRecord(2, 0.7, 0.7, 0.0, 0.1, 0.9, False),
        )
        checkpoints = (
            AdaptationCheckpoint(0, torch.zeros_like(base), 1.0, True),
            AdaptationCheckpoint(1, selected.clone(), 0.7, True),
            AdaptationCheckpoint(2, last.clone(), 0.9, False),
        )
        return GuardedAdaptationResult(
            selected_residual=selected,
            selected_latent=base.detach() + selected,
            last_residual=last,
            best_step=1,
            best_guard_loss=0.7,
            selected_step=1,
            steps_completed=2,
            baseline_guard_loss=1.0,
            selected_guard_loss=0.7,
            acceptance_gate_passed=True,
            stopped_early=False,
            rolled_back=True,
            stop_reason="max_steps",
            history=history,
            checkpoints=checkpoints,
        )

    monkeypatch.setattr(
        benchmark_module,
        "guarded_latent_adaptation",
        select_earlier_checkpoint,
    )
    outcomes = run_paired_volume_benchmark(
        _case(), protocol=_protocol(), checkpoints=_checkpoints()
    )

    for index in (1, 3):
        outcome = outcomes[index]
        assert outcome.status == "completed"
        assert outcome.record["fallback_used"] is False
        assert outcome.record["guard_rolled_back"] is True
        assert outcome.record["guard_selected_baseline"] is False
        assert outcome.record["guard_audit"]["best_step"] == 1
        assert outcome.record["guard_audit"]["selected_step"] == 1


def test_source_state_mutation_is_an_explicit_failure_not_a_dropped_cell() -> None:
    checkpoints = _checkpoints()
    with torch.no_grad():
        next(checkpoints.b3.system.parameters()).add_(1.0)

    outcomes = run_paired_volume_benchmark(_case(), protocol=_protocol(), checkpoints=checkpoints)

    assert len(outcomes) == 4
    assert outcomes[0].status == outcomes[1].status == "failed"
    assert outcomes[0].record["failure_code"] == "source_state_mutated"
    assert outcomes[1].record["failure_code"] == "source_state_mutated"
    assert outcomes[2].status == "completed"
    assert outcomes[3].status == "completed"


def test_adaptation_execution_failures_deploy_exact_matching_frozen_outputs() -> None:
    oom_fallback = run_paired_volume_benchmark(
        _case(),
        protocol=_protocol(),
        checkpoints=_checkpoints(
            fixed_backbone=_AdaptationOOMBackbone(),
            spatial_backbone=_AdaptationOOMBackbone(),
        ),
    )
    for adapted_index, frozen_index, frozen_method in ((1, 0, "B3"), (3, 2, "B5")):
        adapted = oom_fallback[adapted_index]
        frozen = oom_fallback[frozen_index]
        assert frozen.status == "completed"
        assert adapted.status == "completed_with_fallback"
        assert adapted.record["fallback_used"] is True
        assert adapted.record["failure_code"] == "out_of_memory"
        assert isinstance(adapted.record["failure_reason"], str)
        assert adapted.record["failure_reason"]
        assert frozen_method in adapted.record["fallback_description"]
        assert adapted.record["deployment_source_method"] == frozen_method
        assert isinstance(adapted.record["adaptation_seconds"], float)
        assert adapted.record["adaptation_seconds"] >= 0.0
        assert adapted.record["metrics"] == frozen.record["metrics"]
        assert (
            adapted.record["adaptation_subset_metrics"]
            == frozen.record["adaptation_subset_metrics"]
        )
        assert (
            adapted.record["non_adaptation_subset_metrics"]
            == frozen.record["non_adaptation_subset_metrics"]
        )
        assert adapted.record["selected_latent_sha256"] == frozen.record["selected_latent_sha256"]
        assert adapted.record["n_reconstructed_slices"] == 3

    nonfinite_fallback = run_paired_volume_benchmark(
        _case(),
        protocol=_protocol(),
        checkpoints=_checkpoints(spatial_backbone=_AdaptationNonfiniteBackbone()),
    )
    assert nonfinite_fallback[2].status == "completed"
    assert nonfinite_fallback[3].status == "completed_with_fallback"
    assert nonfinite_fallback[3].record["failure_code"] in {
        "nonfinite_execution",
        "nonfinite_adaptation",
    }
    assert isinstance(nonfinite_fallback[3].record["adaptation_seconds"], float)
    assert nonfinite_fallback[3].record["adaptation_seconds"] >= 0.0
    assert nonfinite_fallback[3].record["metrics"] == nonfinite_fallback[2].record["metrics"]


def test_base_failure_leaves_adapted_cell_failed_without_false_fallback() -> None:
    outcomes = run_paired_volume_benchmark(
        _case(),
        protocol=_protocol(),
        checkpoints=_checkpoints(spatial_backbone=_OOMBackbone()),
    )

    assert len(outcomes) == 4
    assert outcomes[2].status == outcomes[3].status == "failed"
    assert outcomes[2].record["failure_code"] == "out_of_memory"
    assert outcomes[3].record["failure_code"] == "out_of_memory"
    assert outcomes[2].record["fallback_used"] is False
    assert outcomes[3].record["fallback_used"] is False
    assert outcomes[3].record["fallback_description"] is None
    assert outcomes[3].record["metrics"] is None


def test_shared_setup_failure_expands_to_every_expected_method_cell() -> None:
    outcomes = run_paired_volume_benchmark(
        _case(),
        protocol=_protocol(min_lambda_lines=50),
        checkpoints=_checkpoints(),
    )

    assert len(outcomes) == 4
    assert [outcome.method for outcome in outcomes] == ["B3", "B4", "B5", "P"]
    assert all(outcome.status == "failed" for outcome in outcomes)
    assert all(
        outcome.record["failure_stage"] == "shared_acquisition_preprocessing"
        for outcome in outcomes
    )


def test_json_boundary_rejects_absolute_paths_and_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="absolute filesystem path"):
        assert_json_safe({"raw_path": "C:/private/subject.h5"})
    with pytest.raises(ValueError, match="non-finite"):
        assert_json_safe({"metric": float("nan")})


def test_slice_role_manifest_is_order_invariant_partitioned_and_hash_sensitive() -> None:
    first = build_slice_role_manifest(
        {"vol-b": 11, "vol-a": 7},
        requested=3,
        edge_fraction=0.1,
    )
    reordered = build_slice_role_manifest(
        {"vol-a": 7, "vol-b": 11},
        requested=3,
        edge_fraction=0.1,
    )
    changed = build_slice_role_manifest(
        {"vol-a": 7, "vol-b": 11},
        requested=2,
        edge_fraction=0.1,
    )

    assert first == reordered
    assert first["manifest_sha256"] != changed["manifest_sha256"]
    assert [record["volume_id"] for record in first["volumes"]] == ["vol-a", "vol-b"]
    for record in first["volumes"]:
        n_slices = record["n_slices"]
        adaptation = set(record["adaptation_indices"])
        non_adaptation = set(record["non_adaptation_indices"])
        primary = record["primary_evaluation_indices"]
        assert adaptation.isdisjoint(non_adaptation)
        assert adaptation | non_adaptation == set(range(n_slices))
        assert primary == list(range(n_slices))
        assert len(record["slice_role_sha256"]) == 64
    json.dumps(first, allow_nan=False)


def test_slice_role_hash_is_stable_in_records_and_changes_with_role_rule() -> None:
    checkpoints = _checkpoints()
    unchanged_first = run_paired_volume_benchmark(
        _case(), protocol=_protocol(), checkpoints=checkpoints
    )
    unchanged_second = run_paired_volume_benchmark(
        _case(target_scale=1.2), protocol=_protocol(), checkpoints=checkpoints
    )
    changed = run_paired_volume_benchmark(
        _case(),
        protocol=_protocol(requested_adaptation_slices=2, config_sha256="d" * 64),
        checkpoints=checkpoints,
    )

    first_hash = unchanged_first[0].record["slice_role_sha256"]
    assert first_hash == unchanged_second[0].record["slice_role_sha256"]
    assert first_hash != changed[0].record["slice_role_sha256"]
    assert all(outcome.record["slice_role_sha256"] == first_hash for outcome in unchanged_first)


def test_positive_infinite_psnr_has_explicit_finite_json_representation() -> None:
    serialized = benchmark_module._metric_dict(
        VolumeMetricRecord(
            volume_id="vol-perfect",
            n_slices=1,
            data_range=1.0,
            nmse=0.0,
            psnr=float("inf"),
            ssim=1.0,
            missing_k_nmse=0.0,
        ),
        slice_role_sha256="e" * 64,
    )

    assert serialized["nmse"] == 0.0
    assert serialized["nmse_is_zero"] is True
    assert serialized["psnr_db"] is None
    assert serialized["psnr_is_positive_infinity"] is True
    assert "psnr" not in serialized
    json.dumps(serialized, allow_nan=False)

    finite = benchmark_module._metric_dict(
        VolumeMetricRecord(
            volume_id="vol-finite",
            n_slices=1,
            data_range=1.0,
            nmse=0.1,
            psnr=23.5,
            ssim=0.8,
        ),
        slice_role_sha256="f" * 64,
    )
    assert finite["psnr_db"] == 23.5
    assert finite["psnr_is_positive_infinity"] is False
    assert finite["nmse_is_zero"] is False


def test_module_state_hash_is_stable_and_sensitive_to_parameters() -> None:
    system = _system(spatial=True)
    before = module_state_sha256(system)
    assert module_state_sha256(system) == before
    with torch.no_grad():
        next(system.parameters()).add_(0.25)
    assert module_state_sha256(system) != before
