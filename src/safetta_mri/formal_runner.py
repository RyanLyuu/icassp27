"""Fail-closed execution of the seal-bound SafeTTA-MRI benchmark grid.

The public runner has no behavior-bearing scientific arguments.  It first
reconstructs the formal protocol and conditions from verified seal bindings,
then proves that checkpoint bytes and pseudonymous test volumes exactly cover
the sealed manifests.  Raw outcomes are published to a newly created JSONL
file; existing or partial output is never resumed or silently skipped.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from torch import Tensor

from safetta_mri.benchmark import (
    BenchmarkCheckpointSet,
    BenchmarkCondition,
    MethodCheckpoint,
    VolumeCase,
    module_state_sha256,
    run_paired_volume_benchmark,
)
from safetta_mri.fastmri import center_crop_reconstruction_rss, derive_volume_id
from safetta_mri.provenance import (
    canonical_config_bytes,
    canonical_config_hash,
    hash_artifact,
    load_config_file,
    validate_source_checkpoint_manifest,
)
from safetta_mri.results import (
    ResultBindings,
    benchmark_conditions_from_verified_seal,
    benchmark_protocol_from_verified_seal,
    load_raw_outcomes_jsonl,
    validate_raw_outcome_against_bindings,
    verify_result_bindings,
)
from safetta_mri.training import (
    InitializerKind,
    SourceCheckpointMetadata,
    SourceTrainingConfig,
    backbone_architecture_signature,
    build_source_checkpoint_identity,
    build_source_system_from_mapping,
    load_source_checkpoint,
    read_source_checkpoint_metadata,
    source_training_config_from_mapping,
)

__all__ = [
    "FormalBenchmarkSummary",
    "generate_source_checkpoint_manifest",
    "run_formal_benchmark",
]

_METHODS = ("B3", "B4", "B5", "P")
_ADAPTED_METHODS = frozenset({"B4", "P"})
_CHECKPOINT_SUFFIXES = frozenset({".pt", ".pth"})
_HDF5_SUFFIXES = frozenset({".h5", ".hdf5"})
_SALT_ENVIRONMENT_VARIABLE = "SAFETTA_ID_SALT"


@dataclass(frozen=True, slots=True)
class FormalBenchmarkSummary:
    """Path-free execution summary safe for stdout and run orchestration."""

    status: Literal["validated_dry_run", "formal_benchmark_complete"]
    formal_evidence: bool
    targets_accessed: bool
    planned_cells: int
    terminal_cells: int
    completed_cells: int
    failed_cells: int
    seal_sha256: str
    planned_design_sha256: str
    source_checkpoint_manifest_sha256: str
    environment_snapshot_sha256: str
    raw_outcomes_sha256: str | None
    raw_paths_emitted: bool = False
    private_salt_emitted: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "formal_evidence": self.formal_evidence,
            "targets_accessed": self.targets_accessed,
            "planned_cells": self.planned_cells,
            "terminal_cells": self.terminal_cells,
            "completed_cells": self.completed_cells,
            "failed_cells": self.failed_cells,
            "seal_sha256": self.seal_sha256,
            "planned_design_sha256": self.planned_design_sha256,
            "source_checkpoint_manifest_sha256": (self.source_checkpoint_manifest_sha256),
            "environment_snapshot_sha256": self.environment_snapshot_sha256,
            "raw_outcomes_sha256": self.raw_outcomes_sha256,
            "raw_paths_emitted": self.raw_paths_emitted,
            "private_salt_emitted": self.private_salt_emitted,
        }


@dataclass(frozen=True, slots=True)
class _VolumeArtifact:
    """Private path plus path-free, target-free structural metadata."""

    volume_id: str
    path: Path
    n_slices: int
    coils: int
    encoding_height: int
    encoding_width: int
    kspace_dtype: np.dtype[object]


def _regular_directory_under_root(path: Path | str, project_root: Path, *, label: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_dir():
        raise NotADirectoryError(f"{label} must be a directory")
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{label} must be under project_root") from exc
    cursor = project_root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"{label} cannot traverse a symlink")
    return resolved


def _new_output_path(path: Path | str, project_root: Path) -> Path:
    candidate = Path(path)
    if candidate.exists() or candidate.is_symlink():
        raise FileExistsError("raw outcome output already exists; resume is forbidden")
    parent = candidate.parent.resolve(strict=True)
    if not parent.is_dir():
        raise NotADirectoryError("raw outcome parent must be an existing directory")
    try:
        parent.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("raw outcome output must be under project_root") from exc
    return parent / candidate.name


def _private_staging_path(final_path: Path) -> Path:
    """Return an unpredictable same-directory name for transactional staging."""

    return final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.partial")


def _publish_hard_link_exclusive(staging_path: Path, final_path: Path) -> None:
    """Expose a fully verified inode at ``final_path`` without overwrite semantics."""

    try:
        os.link(staging_path, final_path)
    except FileExistsError as exc:
        raise FileExistsError("raw outcome output appeared during execution") from exc
    except OSError as exc:
        raise OSError(
            "filesystem cannot publish raw outcomes with an exclusive same-directory hard link"
        ) from exc


def _bound_artifact_path(
    seal_manifest_path: Path,
    project_root: Path,
    *,
    role: str,
) -> Path:
    seal = load_config_file(seal_manifest_path)
    if not isinstance(seal, Mapping) or not isinstance(seal.get("bound_artifacts"), list):
        raise ValueError("verified seal has no bound artifact table")
    matches = [
        item
        for item in seal["bound_artifacts"]
        if isinstance(item, Mapping) and item.get("role") == role
    ]
    if len(matches) != 1:
        raise ValueError(f"verified seal does not bind exactly one {role}")
    record = matches[0]
    relative = record.get("relative_path")
    expected_hash = record.get("artifact_sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        raise ValueError(f"verified seal {role} record is malformed")
    path = project_root / Path(relative)
    if path.is_symlink():
        raise ValueError(f"bound {role} must not be a symlink")
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"bound {role} escaped project_root") from exc
    if hash_artifact(resolved) != expected_hash:
        raise ValueError(f"bound {role} changed after result-binding verification")
    return resolved


def _protocol_config_path(seal_manifest_path: Path, project_root: Path) -> Path:
    seal = load_config_file(seal_manifest_path)
    if not isinstance(seal, Mapping) or not isinstance(seal.get("config"), Mapping):
        raise ValueError("verified seal has no config record")
    record = seal["config"]
    relative = record.get("relative_path")
    expected_hash = record.get("artifact_sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        raise ValueError("verified seal config record is malformed")
    path = (project_root / Path(relative)).resolve(strict=True)
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("bound protocol config escaped project_root") from exc
    if hash_artifact(path) != expected_hash:
        raise ValueError("bound protocol config changed after result-binding verification")
    return path


def _optimizer(system: torch.nn.Module, training: SourceTrainingConfig) -> torch.optim.Optimizer:
    if training.optimizer != "adam":
        raise ValueError("sealed source optimizer is unsupported")
    return torch.optim.Adam(
        system.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )


def _optimizer_hyperparameter_contract(
    optimizer: torch.optim.Optimizer,
) -> tuple[dict[str, object], ...]:
    """Return behavior-bearing optimizer options without parameter identities."""

    return tuple(
        {key: value for key, value in group.items() if key != "params"}
        for group in optimizer.param_groups
    )


def _checkpoint_files(checkpoint_directory: Path) -> tuple[Path, ...]:
    entries = sorted(checkpoint_directory.iterdir(), key=lambda item: item.name)
    if not entries:
        raise ValueError("checkpoint artifact directory is empty")
    files: list[Path] = []
    for entry in entries:
        if entry.is_symlink():
            raise ValueError("checkpoint artifact directory contains a symlink")
        if not entry.is_file() or entry.suffix.lower() not in _CHECKPOINT_SUFFIXES:
            raise ValueError("checkpoint artifact directory contains an extra entry")
        files.append(entry)
    return tuple(files)


def _manifest_checkpoint_key(entry: Mapping[str, object]) -> tuple[int, InitializerKind]:
    seed = entry.get("seed")
    kind = entry.get("initializer_kind")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("checkpoint manifest seed is invalid")
    if kind not in {"fixed_descriptor_encoder", "spatial_encoder"}:
        raise ValueError("checkpoint manifest initializer kind is invalid")
    return seed, kind  # type: ignore[return-value]


def _metadata_matches_manifest(
    metadata: SourceCheckpointMetadata, entry: Mapping[str, object]
) -> None:
    for field, value in metadata.to_dict().items():
        expected = entry.get(field)
        if field == "selection_value":
            if float(expected) != float(value):
                raise ValueError("checkpoint selection value differs from the sealed manifest")
        elif expected != value:
            raise ValueError(f"checkpoint {field} differs from the sealed manifest")


def _load_checkpoint_sets(
    *,
    bindings: ResultBindings,
    source_config: Mapping[str, object],
    checkpoint_directory: Path,
    device: torch.device,
) -> dict[int, BenchmarkCheckpointSet]:
    files = _checkpoint_files(checkpoint_directory)
    expected_entries = {
        _manifest_checkpoint_key(entry): entry for entry in bindings.source_checkpoints
    }
    if len(expected_entries) != len(bindings.source_checkpoints):
        raise ValueError("sealed checkpoint manifest contains a duplicate group")
    if len(files) != len(expected_entries):
        raise ValueError("checkpoint artifact directory does not exactly cover the manifest")
    expected_hashes = {
        str(entry["checkpoint_artifact_sha256"]): key for key, entry in expected_entries.items()
    }
    if len(expected_hashes) != len(expected_entries):
        raise ValueError("sealed checkpoint manifest contains duplicate artifact hashes")
    files_by_key: dict[tuple[int, InitializerKind], Path] = {}
    observed_hashes: set[str] = set()
    for path in files:
        digest = hash_artifact(path)
        if digest in observed_hashes:
            raise ValueError("checkpoint directory contains duplicate artifact bytes")
        observed_hashes.add(digest)
        key = expected_hashes.get(digest)
        if key is None:
            raise ValueError("checkpoint directory contains an extra or modified artifact")
        files_by_key[key] = path
    if set(files_by_key) != set(expected_entries):
        raise ValueError("checkpoint artifact directory is missing a sealed artifact")

    training = source_training_config_from_mapping(source_config)
    systems: dict[tuple[int, InitializerKind], MethodCheckpoint] = {}
    for key, entry in expected_entries.items():
        seed, kind = key
        system = build_source_system_from_mapping(source_config, initializer_kind=kind).to(device)
        identity = build_source_checkpoint_identity(
            system,
            config_hash=str(entry["config_hash"]),
            split_manifest_hash=str(entry["split_manifest_hash"]),
            seed=seed,
            initializer_kind=kind,
        )
        if identity.to_dict() != {field: entry[field] for field in identity.to_dict()}:
            raise ValueError("checkpoint identity cannot be reproduced from the source config")
        if backbone_architecture_signature(system) != entry["backbone_architecture_signature"]:
            raise ValueError("checkpoint backbone signature differs from the constructed system")
        optimizer = _optimizer(system, training)
        expected_optimizer_contract = _optimizer_hyperparameter_contract(optimizer)
        metadata = load_source_checkpoint(
            files_by_key[key],
            system,
            optimizer,
            expected_identity=identity,
            expected_selection_metric=training.checkpoint_selection_metric,
            expected_selection_direction=training.checkpoint_selection_direction,
            map_location=device,
        )
        if _optimizer_hyperparameter_contract(optimizer) != expected_optimizer_contract:
            raise ValueError("checkpoint optimizer settings differ from the source config")
        if hash_artifact(files_by_key[key]) != entry["checkpoint_artifact_sha256"]:
            raise ValueError("checkpoint artifact changed while it was being loaded")
        _metadata_matches_manifest(metadata, entry)
        state_hash = module_state_sha256(system)
        if state_hash != entry["checkpoint_state_sha256"]:
            raise ValueError("loaded module state differs from the sealed checkpoint manifest")
        systems[key] = MethodCheckpoint(
            system=system,
            artifact_sha256=str(entry["checkpoint_artifact_sha256"]),
            state_sha256=state_hash,
            training_seed=seed,
        )

    result: dict[int, BenchmarkCheckpointSet] = {}
    seeds = sorted({seed for seed, _ in systems})
    for seed in seeds:
        fixed = systems[(seed, "fixed_descriptor_encoder")]
        spatial = systems[(seed, "spatial_encoder")]
        result[seed] = BenchmarkCheckpointSet(
            b3=fixed,
            b4=fixed,
            b5=spatial,
            p=spatial,
        )
    return result


def _discover_hdf5_files(data_root: Path) -> tuple[Path, ...]:
    if data_root.is_symlink():
        raise ValueError("data root must not be a symlink")
    resolved_root = data_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise NotADirectoryError("data root must be a directory")
    candidates: list[Path] = []
    for current, directory_names, file_names in os.walk(resolved_root, followlinks=False):
        current_path = Path(current)
        for directory_name in directory_names:
            if (current_path / directory_name).is_symlink():
                raise ValueError("data root contains a directory symlink")
        for file_name in file_names:
            path = current_path / file_name
            if path.is_symlink():
                raise ValueError("data root contains a file symlink")
            if path.suffix.lower() in _HDF5_SUFFIXES:
                if not path.is_file():
                    raise ValueError("HDF5 candidate must be a regular file")
                candidates.append(path)
    if not candidates:
        raise ValueError("data root contains no HDF5 volume artifacts")
    return tuple(sorted(candidates))


def _inspect_kspace_only(path: Path, *, volume_id: str) -> _VolumeArtifact:
    """Inspect only k-space; dry-run deliberately never opens the target dataset."""

    try:
        with h5py.File(path, "r") as handle:
            if "kspace" not in handle or not isinstance(handle["kspace"], h5py.Dataset):
                raise ValueError("HDF5 volume is missing a kspace dataset")
            dataset = handle["kspace"]
            if dataset.ndim != 4 or any(int(size) <= 0 for size in dataset.shape):
                raise ValueError("kspace must have non-empty slices/coils/height/width axes")
            if not np.issubdtype(dataset.dtype, np.complexfloating):
                raise TypeError("kspace must have a complex dtype")
            shape = tuple(int(size) for size in dataset.shape)
            dtype = dataset.dtype
    except OSError as exc:
        raise ValueError("HDF5 volume is unreadable") from exc
    return _VolumeArtifact(
        volume_id=volume_id,
        path=path,
        n_slices=shape[0],
        coils=shape[1],
        encoding_height=shape[2],
        encoding_width=shape[3],
        kspace_dtype=dtype,
    )


def _discover_test_volumes(
    *,
    data_root: Path,
    id_salt: str,
    bindings: ResultBindings,
) -> dict[str, _VolumeArtifact]:
    root = data_root.resolve(strict=True)
    artifacts: dict[str, _VolumeArtifact] = {}
    for path in _discover_hdf5_files(root):
        volume_id = derive_volume_id(path, data_root=root, id_salt=id_salt)
        if volume_id in artifacts:
            raise ValueError("data root derives a duplicate pseudonymous volume ID")
        artifacts[volume_id] = _inspect_kspace_only(path, volume_id=volume_id)
    expected = set(bindings.slice_roles)
    if set(artifacts) != expected:
        raise ValueError(
            "data root volume set does not exactly equal sealed_test "
            f"(missing={len(expected - set(artifacts))}, extra={len(set(artifacts) - expected)})"
        )
    for volume_id, artifact in artifacts.items():
        role = bindings.slice_roles[volume_id]
        if artifact.n_slices != role["n_slices"]:
            raise ValueError("HDF5 slice count differs from the sealed slice-role manifest")
        if artifact.encoding_height < 2 or artifact.encoding_width < 2:
            raise ValueError("HDF5 encoding height/width must both be at least two")
        primary = role["primary_evaluation_indices"]
        if primary != list(range(artifact.n_slices)):
            raise ValueError("sealed primary indices do not cover the HDF5 volume")
    return artifacts


def _load_kspace(artifact: _VolumeArtifact, device: torch.device) -> Tensor:
    try:
        with h5py.File(artifact.path, "r") as handle:
            dataset = handle["kspace"]
            array = np.array(dataset[:], copy=True)
    except (OSError, KeyError) as exc:
        raise ValueError("kspace became unavailable during execution") from exc
    if (
        tuple(array.shape)
        != (
            artifact.n_slices,
            artifact.coils,
            artifact.encoding_height,
            artifact.encoding_width,
        )
        or array.dtype != artifact.kspace_dtype
    ):
        raise ValueError("kspace structure changed after preflight")
    if not np.all(np.isfinite(array)):
        raise ValueError("kspace contains NaN or Infinity")
    return torch.from_numpy(array).to(device)


def _load_target(artifact: _VolumeArtifact, device: torch.device) -> Tensor:
    """Load the official target only at the offline-evaluation execution boundary."""

    try:
        with h5py.File(artifact.path, "r") as handle:
            if "reconstruction_rss" not in handle or not isinstance(
                handle["reconstruction_rss"], h5py.Dataset
            ):
                raise ValueError("HDF5 volume is missing reconstruction_rss")
            dataset = handle["reconstruction_rss"]
            if dataset.ndim != 3 or not np.issubdtype(dataset.dtype, np.floating):
                raise ValueError("reconstruction_rss must be a real [slices,height,width] dataset")
            target = np.array(dataset[:], copy=True)
    except OSError as exc:
        raise ValueError("reconstruction_rss became unavailable during execution") from exc
    if target.shape[0] != artifact.n_slices:
        raise ValueError("target slice count differs from sealed k-space")
    if target.shape[-2] < target.shape[-1]:
        raise ValueError("target height must be at least its width")
    if target.shape[-2] > artifact.encoding_height or target.shape[-1] > artifact.encoding_width:
        raise ValueError("target crop exceeds the encoding height or width")
    if not np.all(np.isfinite(target)) or np.any(target < 0):
        raise ValueError("target must contain finite nonnegative values")
    tensor = center_crop_reconstruction_rss(torch.from_numpy(target)).to(device)
    if not bool((tensor.max() > 0).item()):
        raise ValueError("target volume must have positive dynamic range")
    return tensor


def _base_grid(bindings: ResultBindings) -> tuple[tuple[str, str, int, int], ...]:
    methods_by_base: dict[tuple[str, str, int, int], set[str]] = {}
    ordered: list[tuple[str, str, int, int]] = []
    for cell in bindings.planned_cells:
        base = (
            str(cell["volume_id"]),
            str(cell["condition_id"]),
            int(cell["mask_seed"]),
            int(cell["training_seed"]),
        )
        if base not in methods_by_base:
            methods_by_base[base] = set()
            ordered.append(base)
        method = str(cell["method"])
        if method in methods_by_base[base]:
            raise ValueError("sealed planned grid repeats a method cell")
        methods_by_base[base].add(method)
    if any(methods != set(_METHODS) for methods in methods_by_base.values()):
        raise ValueError("every planned base cell must contain exactly B3/B4/B5/P")
    if len(ordered) * len(_METHODS) != len(bindings.planned_cells):
        raise ValueError("planned grid cardinality is inconsistent")
    return tuple(ordered)


def _checkpoint_entry(bindings: ResultBindings, *, seed: int, method: str) -> Mapping[str, object]:
    matches = [
        entry
        for entry in bindings.source_checkpoints
        if entry["seed"] == seed and method in entry["methods"]  # type: ignore[operator]
    ]
    if len(matches) != 1:
        raise ValueError("no unique sealed checkpoint for a planned method cell")
    return matches[0]


def _failed_cell(
    *,
    bindings: ResultBindings,
    volume_id: str,
    condition_id: str,
    mask_seed: int,
    training_seed: int,
    method: str,
    failure_code: str,
    failure_stage: str,
) -> dict[str, object]:
    key = {
        "volume_id": volume_id,
        "condition_id": condition_id,
        "mask_seed": mask_seed,
        "training_seed": training_seed,
        "method": method,
    }
    checkpoint = _checkpoint_entry(bindings, seed=training_seed, method=method)
    return {
        "schema_version": 1,
        "run_id": canonical_config_hash(key),
        "expected_design_key": key,
        **key,
        "config_sha256": bindings.protocol_config_sha256,
        "protocol_sha256": bindings.protocol_document_sha256,
        "implementation_sha256": bindings.implementation_manifest_sha256,
        "environment_snapshot_sha256": bindings.environment_snapshot_sha256,
        "checkpoint_artifact_sha256": checkpoint["checkpoint_artifact_sha256"],
        "checkpoint_state_sha256": checkpoint["checkpoint_state_sha256"],
        "sensitivity_estimator_id": bindings.sensitivity_validation["estimator_id"],
        "execution_scope": "sealed_formal",
        "seal_sha256": bindings.seal_manifest_sha256,
        "normalization_unit": "slice_within_acquisition_volume",
        "sensitivity_validation_sha256": bindings.sensitivity_validation_sha256,
        "sensitivity_formal_use_approved": True,
        "target_access_phase": "offline_evaluation_only",
        "adaptation_target_access": False,
        "model_selection_target_access": False,
        "full_measurement_final_pass": False,
        "memory_scope": "end_to_end_method_peak_gpu_allocated_bytes",
        "residual_initialization": "zero_per_volume",
        "residual_initial_norm": 0.0 if method in _ADAPTED_METHODS else None,
        "status": "failed",
        "fallback_used": False,
        "fallback_description": None,
        "failure_code": failure_code,
        "failure_stage": failure_stage,
        "failure_reason": f"{failure_code} during {failure_stage}",
        "metrics": None,
        "adaptation_subset_metrics": None,
        "non_adaptation_subset_metrics": None,
        "adaptation_seconds": None,
        "frozen_inference_seconds": None,
        "final_inference_seconds": None,
        "peak_memory_bytes": None,
        "peak_memory_numerator_bytes": None,
        "frozen_peak_memory_bytes_denominator": None,
        "peak_memory_ratio_vs_frozen": None,
        "selected_latent_sha256": None,
        "n_reconstructed_slices": 0,
        "guard_audit": None,
        "guard_rolled_back": None,
        "guard_selected_baseline": None,
        "deployment_source_method": None,
    }


class _ExclusiveJsonlWriter:
    def __init__(self, path: Path) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        self._descriptor = os.open(path, flags, 0o600)
        self._closed = False

    def append(self, record: Mapping[str, object]) -> None:
        if self._closed:
            raise RuntimeError("raw outcome writer is closed")
        payload = canonical_config_bytes(dict(record)) + b"\n"
        view = memoryview(payload)
        while view:
            written = os.write(self._descriptor, view)
            if written <= 0:
                raise OSError("raw outcome append made no progress")
            view = view[written:]
        os.fsync(self._descriptor)

    def close(self) -> None:
        if not self._closed:
            os.fsync(self._descriptor)
            os.close(self._descriptor)
            self._closed = True


def _device(value: str | torch.device) -> torch.device:
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("formal benchmark device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def run_formal_benchmark(
    *,
    project_root: Path | str,
    seal_manifest_path: Path | str,
    planned_design_path: Path | str,
    checkpoint_directory: Path | str,
    data_root: Path | str,
    raw_outcomes_path: Path | str,
    device: str | torch.device = "cpu",
    dry_run: bool = False,
) -> FormalBenchmarkSummary:
    """Validate or execute the complete seal-bound grid without scientific overrides."""

    if not isinstance(dry_run, bool):
        raise TypeError("dry_run must be boolean")
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError("project_root must be a directory")
    seal_path = Path(seal_manifest_path)
    design_path = Path(planned_design_path)
    # This is deliberately the first scientific operation.  Nothing executable
    # is built from caller input before the sealed result context is verified.
    bindings = verify_result_bindings(
        project_root=root,
        seal_manifest_path=seal_path,
        planned_design_path=design_path,
    )
    protocol = benchmark_protocol_from_verified_seal(bindings)
    conditions = benchmark_conditions_from_verified_seal(bindings)
    condition_by_id = {
        condition.condition_id: condition
        for condition in conditions
        if isinstance(condition, BenchmarkCondition)
    }
    if set(condition_by_id) != {"C0", "C1", "C2", "C3"}:
        raise ValueError("verified formal conditions are incomplete")
    grid = _base_grid(bindings)

    resolved_seal = seal_path.resolve(strict=True)
    source_config_path = _bound_artifact_path(resolved_seal, root, role="source_training_config")
    source_config = load_config_file(source_config_path)
    if not isinstance(source_config, Mapping):
        raise ValueError("bound source training config must be a mapping")
    protocol_config = load_config_file(_protocol_config_path(resolved_seal, root))
    if not isinstance(protocol_config, Mapping):
        raise ValueError("bound protocol config must be a mapping")
    identifiers = protocol_config.get("identifiers")
    if (
        not isinstance(identifiers, Mapping)
        or identifiers.get("salt_environment_variable") != _SALT_ENVIRONMENT_VARIABLE
    ):
        raise ValueError("sealed protocol must use SAFETTA_ID_SALT")
    id_salt = os.environ.get(_SALT_ENVIRONMENT_VARIABLE)
    if id_salt is None:
        raise ValueError("private volume-ID salt is unavailable")

    selected_device = _device(device)
    checkpoint_root = _regular_directory_under_root(
        checkpoint_directory, root, label="checkpoint artifact directory"
    )
    checkpoint_sets = _load_checkpoint_sets(
        bindings=bindings,
        source_config=source_config,
        checkpoint_directory=checkpoint_root,
        device=selected_device,
    )
    if set(checkpoint_sets) != {base[3] for base in grid}:
        raise ValueError("loaded checkpoint seeds do not exactly cover the planned grid")
    volumes = _discover_test_volumes(data_root=Path(data_root), id_salt=id_salt, bindings=bindings)

    if dry_run:
        return FormalBenchmarkSummary(
            status="validated_dry_run",
            formal_evidence=False,
            targets_accessed=False,
            planned_cells=len(bindings.planned_cells),
            terminal_cells=0,
            completed_cells=0,
            failed_cells=0,
            seal_sha256=bindings.seal_manifest_sha256,
            planned_design_sha256=bindings.planned_design_sha256,
            source_checkpoint_manifest_sha256=(bindings.source_checkpoint_manifest_sha256),
            environment_snapshot_sha256=bindings.environment_snapshot_sha256,
            raw_outcomes_sha256=None,
        )

    output = _new_output_path(raw_outcomes_path, root)
    staging = _private_staging_path(output)
    writer = _ExclusiveJsonlWriter(staging)
    completed = 0
    failed = 0
    emitted_keys: set[tuple[str, str, int, int, str]] = set()
    cached_volume: str | None = None
    cached_kspace: Tensor | None = None
    cached_target: Tensor | None = None
    cached_load_failure = False
    published = False
    raw_outcomes_hash: str | None = None
    try:
        for volume_id, condition_id, mask_seed, training_seed in grid:
            if cached_volume != volume_id:
                cached_volume = volume_id
                cached_kspace = None
                cached_target = None
                cached_load_failure = False
                try:
                    # K-space is loaded and validated before the official target.
                    # The latter is materialized only for the offline evaluation run.
                    cached_kspace = _load_kspace(volumes[volume_id], selected_device)
                    cached_target = _load_target(volumes[volume_id], selected_device)
                except (MemoryError, OSError, RuntimeError, TypeError, ValueError):
                    cached_load_failure = True

            records: list[dict[str, object]]
            if cached_load_failure or cached_kspace is None or cached_target is None:
                records = [
                    _failed_cell(
                        bindings=bindings,
                        volume_id=volume_id,
                        condition_id=condition_id,
                        mask_seed=mask_seed,
                        training_seed=training_seed,
                        method=method,
                        failure_code="volume_loading_failed",
                        failure_stage="formal_volume_loading",
                    )
                    for method in _METHODS
                ]
            else:
                try:
                    case = VolumeCase(
                        volume_id=volume_id,
                        full_kspace=cached_kspace,
                        target_magnitude=cached_target,
                        condition=condition_by_id[condition_id],
                        mask_seed=mask_seed,
                        training_seed=training_seed,
                    )
                    records = [
                        outcome.to_dict()
                        for outcome in run_paired_volume_benchmark(
                            case,
                            protocol=protocol,  # type: ignore[arg-type]
                            checkpoints=checkpoint_sets[training_seed],
                        )
                    ]
                except (MemoryError, OSError, RuntimeError, TypeError, ValueError):
                    records = [
                        _failed_cell(
                            bindings=bindings,
                            volume_id=volume_id,
                            condition_id=condition_id,
                            mask_seed=mask_seed,
                            training_seed=training_seed,
                            method=method,
                            failure_code="paired_execution_failed",
                            failure_stage="paired_benchmark_dispatch",
                        )
                        for method in _METHODS
                    ]
            if [str(record["method"]) for record in records] != list(_METHODS):
                raise RuntimeError("paired benchmark returned a non-canonical method set")
            for record in records:
                record["environment_snapshot_sha256"] = bindings.environment_snapshot_sha256
                key = (
                    str(record["volume_id"]),
                    str(record["condition_id"]),
                    int(record["mask_seed"]),
                    int(record["training_seed"]),
                    str(record["method"]),
                )
                expected_base = (volume_id, condition_id, mask_seed, training_seed)
                if key[:4] != expected_base or key in emitted_keys:
                    raise RuntimeError("benchmark output key does not match its planned cell")
                validate_raw_outcome_against_bindings(record, bindings)
                writer.append(record)
                emitted_keys.add(key)
                if record["status"] == "failed":
                    failed += 1
                else:
                    completed += 1
        writer.close()
        expected_keys = {
            (
                str(cell["volume_id"]),
                str(cell["condition_id"]),
                int(cell["mask_seed"]),
                int(cell["training_seed"]),
                str(cell["method"]),
            )
            for cell in bindings.planned_cells
        }
        if emitted_keys != expected_keys:
            raise RuntimeError("raw outcome staging did not exactly cover the sealed grid")
        reloaded = load_raw_outcomes_jsonl(staging)
        reloaded_keys = {
            (
                str(record["volume_id"]),
                str(record["condition_id"]),
                int(record["mask_seed"]),
                int(record["training_seed"]),
                str(record["method"]),
            )
            for record in reloaded
        }
        if len(reloaded) != len(expected_keys) or reloaded_keys != expected_keys:
            raise RuntimeError("staged raw outcome file failed exact-coverage verification")
        raw_outcomes_hash = hash_artifact(staging)
        _publish_hard_link_exclusive(staging, output)
        published = True
        staging.unlink()
    except BaseException:
        with suppress(OSError):
            writer.close()
        if published:
            with suppress(OSError):
                output.unlink(missing_ok=True)
        with suppress(OSError):
            staging.unlink(missing_ok=True)
        raise
    if raw_outcomes_hash is None:  # pragma: no cover - success path assigns before publication
        raise AssertionError("raw outcome artifact hash was not computed")
    return FormalBenchmarkSummary(
        status="formal_benchmark_complete",
        formal_evidence=True,
        targets_accessed=True,
        planned_cells=len(expected_keys),
        terminal_cells=len(reloaded),
        completed_cells=completed,
        failed_cells=failed,
        seal_sha256=bindings.seal_manifest_sha256,
        planned_design_sha256=bindings.planned_design_sha256,
        source_checkpoint_manifest_sha256=bindings.source_checkpoint_manifest_sha256,
        environment_snapshot_sha256=bindings.environment_snapshot_sha256,
        raw_outcomes_sha256=raw_outcomes_hash,
    )


def generate_source_checkpoint_manifest(
    *,
    source_config: Mapping[str, object],
    source_split_manifest_hash: str,
    checkpoint_directory: Path | str,
    expected_training_seeds: Sequence[int],
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    """Build a schema-v2 manifest from strictly loaded checkpoint bytes.

    This pre-seal helper accepts no filenames or initializer assignments.  Each
    artifact identifies itself through its validated v2 metadata, and the
    directory must contain exactly two groups per expected training seed.
    """

    config_hash = canonical_config_hash(source_config)
    training = source_training_config_from_mapping(source_config)
    seeds = tuple(expected_training_seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected training seeds must be non-empty and unique")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("expected training seeds must be nonnegative integers")
    directory = Path(checkpoint_directory).resolve(strict=True)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("checkpoint artifact directory must be a non-symlink directory")
    files = _checkpoint_files(directory)
    if len(files) != len(seeds) * 2:
        raise ValueError("checkpoint directory must contain exactly two artifacts per seed")
    paths_by_key: dict[tuple[int, InitializerKind], Path] = {}
    artifact_hashes: set[str] = set()
    for path in files:
        metadata = read_source_checkpoint_metadata(path)
        key = (metadata.identity.seed, metadata.identity.initializer_kind)
        if key in paths_by_key:
            raise ValueError("checkpoint directory contains a duplicate source group")
        if key[0] not in seeds:
            raise ValueError("checkpoint directory contains an unexpected training seed")
        digest = hash_artifact(path)
        if digest in artifact_hashes:
            raise ValueError("checkpoint directory contains duplicate artifact bytes")
        artifact_hashes.add(digest)
        paths_by_key[key] = path
    expected_keys = {
        (seed, kind) for seed in seeds for kind in ("fixed_descriptor_encoder", "spatial_encoder")
    }
    if set(paths_by_key) != expected_keys:
        raise ValueError("checkpoint directory does not exactly cover the source groups")

    selected_device = _device(device)
    entries: list[dict[str, object]] = []
    for seed in sorted(seeds):
        for kind in ("fixed_descriptor_encoder", "spatial_encoder"):
            typed_kind: InitializerKind = kind
            path = paths_by_key[(seed, typed_kind)]
            system = build_source_system_from_mapping(
                source_config, initializer_kind=typed_kind
            ).to(selected_device)
            identity = build_source_checkpoint_identity(
                system,
                config_hash=config_hash,
                split_manifest_hash=source_split_manifest_hash,
                seed=seed,
                initializer_kind=typed_kind,
            )
            optimizer = _optimizer(system, training)
            expected_optimizer_contract = _optimizer_hyperparameter_contract(optimizer)
            metadata = load_source_checkpoint(
                path,
                system,
                optimizer,
                expected_identity=identity,
                expected_selection_metric=training.checkpoint_selection_metric,
                expected_selection_direction=training.checkpoint_selection_direction,
                map_location=selected_device,
            )
            if _optimizer_hyperparameter_contract(optimizer) != expected_optimizer_contract:
                raise ValueError("checkpoint optimizer settings differ from the source config")
            entries.append(
                {
                    **metadata.to_dict(),
                    "methods": (
                        ["B3", "B4"] if typed_kind == "fixed_descriptor_encoder" else ["B5", "P"]
                    ),
                    "backbone_architecture_signature": backbone_architecture_signature(system),
                    "checkpoint_artifact_sha256": hash_artifact(path),
                    "checkpoint_state_sha256": module_state_sha256(system),
                }
            )
    manifest = {
        "schema_version": 2,
        "source_training_config_semantic_sha256": config_hash,
        "checkpoints": entries,
    }
    return validate_source_checkpoint_manifest(
        manifest,
        expected_training_seeds=seeds,
        source_training_config_semantic_sha256=config_hash,
        expected_split_manifest_hash=source_split_manifest_hash,
    )
