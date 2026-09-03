from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from formal_experiments.execution import load_volume_id_map, worker_volume_ids
from formal_experiments.io import merge_analysis_sidecars, write_csv
from formal_experiments.statistics import (
    INITIAL_FEATURES,
    complete_volume_bootstrap_indices,
    ridge_oof,
)
from measure_before_adapt_mri.benefit import (
    BenefitObservation,
    ReconstructionMetrics,
    load_benefit_ledger,
)


def _observation() -> BenefitObservation:
    return BenefitObservation(
        volume_id="volume-01",
        condition_id="random_r4",
        shift_family="acceleration",
        predictor_role="predictor_train",
        backbone_id="locked-varnet",
        fixed_tta_id="official-ttt",
        feature_protocol_id="measurement-probe-v1",
        features={"image_magnitude_q10": 0.1},
        baseline=ReconstructionMetrics(nmse=0.1, psnr_db=30.0, ssim=0.9),
        adapted=ReconstructionMetrics(nmse=0.08, psnr_db=31.0, ssim=0.91),
        adaptation_seconds=2.0,
        mask_seed=7,
        central_slice_indices=(10, 11, 12, 13, 14),
        checkpoint_sha256="a" * 64,
        official_code_commit="b" * 40,
        experiment_code_commit="c" * 40,
        experiment_config_sha256="d" * 64,
        slice_tta_diagnostics=tuple(
            {"slice_index": float(index), "stopped_epoch": 301.0, "validation_final": 0.1}
            for index in range(10, 15)
        ),
        analysis_features={"repair_high_frequency_energy": 0.2},
    )


def test_schema_v2_round_trip_and_v1_backward_compatibility(tmp_path: Path) -> None:
    row = _observation()
    v2_path = tmp_path / "v2.jsonl"
    v2_path.write_text(json.dumps(row.to_dict()) + "\n", encoding="utf-8")
    assert load_benefit_ledger(v2_path) == (row,)

    legacy = row.to_dict()
    for field in (
        "mask_seed",
        "central_slice_indices",
        "checkpoint_sha256",
        "official_code_commit",
        "experiment_code_commit",
        "experiment_config_sha256",
        "slice_tta_diagnostics",
        "analysis_features",
    ):
        legacy.pop(field)
    legacy["schema_version"] = 1
    v1_path = tmp_path / "v1.jsonl"
    v1_path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    loaded = load_benefit_ledger(v1_path)[0]
    assert loaded.schema_version == 1
    assert loaded.mask_seed is None
    assert loaded.central_slice_indices == ()


def test_group_kfold_keeps_all_conditions_of_a_volume_together() -> None:
    records: list[dict[str, object]] = []
    groups: list[str] = []
    conditions = ("random_r4", "random_r6", "equispaced_r4")
    for volume_index in range(10):
        for condition_index, condition in enumerate(conditions):
            signal = float(volume_index + condition_index / 10)
            row: dict[str, object] = {
                "delta_psnr_db": signal * 0.5,
                "condition": condition,
            }
            row.update(
                {feature: signal + offset for offset, feature in enumerate(INITIAL_FEATURES)}
            )
            records.append(row)
            groups.append(f"volume-{volume_index}")
    predicted, folds = ridge_oof(
        records,
        INITIAL_FEATURES,
        target="delta_psnr_db",
        groups=groups,
        n_splits=5,
        penalty=1.0,
        seed=19,
    )
    assert np.isfinite(predicted).all()
    for volume_id in set(groups):
        volume_folds = {folds[index] for index, value in enumerate(groups) if value == volume_id}
        assert len(volume_folds) == 1


def test_private_volume_id_map_and_worker_partitions(tmp_path: Path) -> None:
    mapping = tmp_path / "volume_ids.csv"
    mapping.write_text(
        "filename,volume_id\nfile1.h5,volume-01\nfile2.h5,volume-02\n",
        encoding="utf-8",
    )
    assert load_volume_id_map(mapping) == {
        "file1.h5": "volume-01",
        "file2.h5": "volume-02",
    }

    keys = {
        ("volume-01", "random_r6"),
        ("volume-01", "equispaced_r4"),
        ("volume-02", "equispaced_r4"),
        ("volume-03", "random_r6"),
    }
    partitions = [
        worker_volume_ids(keys, workers=2, worker_index=index) for index in range(2)
    ]
    assert partitions[0].isdisjoint(partitions[1])
    assert partitions[0] | partitions[1] == {"volume-01", "volume-02", "volume-03"}


def test_complete_volume_bootstrap_resamples_conditions_as_one_cluster() -> None:
    volume_ids = tuple(f"volume-{index}" for index in range(6) for _ in range(3))
    for indices in complete_volume_bootstrap_indices(volume_ids, replicates=10, seed=23):
        counts = np.bincount(indices, minlength=len(volume_ids))
        for start in range(0, len(volume_ids), 3):
            assert counts[start] == counts[start + 1] == counts[start + 2]


def test_analysis_sidecar_fills_only_repairability_fields(tmp_path: Path) -> None:
    records: list[dict[str, object]] = [
        {"volume_id": "volume-01", "condition": "random_r4", "delta_psnr_db": 1.0}
    ]
    sidecar = tmp_path / "repairability.csv"
    write_csv(
        sidecar,
        [
            {
                "volume_id": "volume-01",
                "condition": "random_r4",
                "checkpoint_sha256": "a" * 64,
                "repair_high_frequency_energy": 0.25,
            }
        ],
    )
    merged = merge_analysis_sidecars(records, [sidecar])
    assert merged[0]["repair_high_frequency_energy"] == 0.25
    assert "checkpoint_sha256" not in merged[0]
