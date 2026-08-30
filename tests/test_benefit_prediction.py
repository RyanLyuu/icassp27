from __future__ import annotations

import pytest

from measure_before_adapt_mri.benefit import BenefitObservation, ReconstructionMetrics
from measure_before_adapt_mri.benefit_prediction import (
    BenefitStudyConfig,
    analyze_benefit_study,
    analyze_delta_psnr_prediction,
    leave_one_shift_family_out,
)


def _row(
    *,
    volume: str,
    condition: str,
    family: str,
    role: str,
    benefit: float,
    signal: float,
) -> BenefitObservation:
    baseline_nmse = 0.1
    return BenefitObservation(
        volume_id=volume,
        condition_id=condition,
        shift_family=family,
        predictor_role=role,  # type: ignore[arg-type]
        backbone_id="varnet-hash",
        fixed_tta_id="fixed-tta-v1",
        feature_protocol_id="probe-v1",
        features={
            "acq_acceleration": float(ord(family[-1]) - ord("A") + 4),
            "image_variation": signal * 0.2,
            "probe_relative_l2": signal,
        },
        baseline=ReconstructionMetrics(nmse=baseline_nmse, psnr_db=30.0, ssim=0.90),
        adapted=ReconstructionMetrics(
            nmse=baseline_nmse * (1.0 - benefit),
            psnr_db=30.0 + benefit,
            ssim=0.90 + benefit * 0.05,
        ),
        adaptation_seconds=1.0,
    )


def _study_rows() -> list[BenefitObservation]:
    rows: list[BenefitObservation] = []
    for family_index, family in enumerate(("familyA", "familyB", "familyC")):
        condition = f"condition-{family[-1]}"
        for index, benefit in enumerate((-0.20, -0.08, 0.08, 0.20)):
            rows.append(
                _row(
                    volume=f"train-{family_index}-{index}",
                    condition=condition,
                    family=family,
                    role="predictor_train",
                    benefit=benefit,
                    signal=benefit + family_index * 0.01,
                )
            )
        for index, benefit in enumerate((-0.12, 0.12)):
            rows.append(
                _row(
                    volume=f"test-{family_index}-{index}",
                    condition=condition,
                    family=family,
                    role="predictor_test",
                    benefit=benefit,
                    signal=benefit + family_index * 0.01,
                )
            )
    return rows


def _config() -> BenefitStudyConfig:
    return BenefitStudyConfig(
        stage1_minimum_volumes_per_condition=4,
        stage1_minimum_within_condition_sd=0.01,
        stage1_minimum_harmful_fraction=0.20,
        stage1_minimum_worthwhile_fraction=0.20,
        stage1_minimum_eligible_conditions=2,
        stage2_minimum_mean_spearman=-1.0,
        stage2_minimum_spearman_gain_over_best_baseline=-2.0,
    )


def test_staged_analysis_runs_loso_and_required_controls() -> None:
    report = analyze_benefit_study(_study_rows(), _config())
    assert report["stage1_heterogeneity"]["decision"] == "go"  # type: ignore[index]
    stage2 = report["stage2_prediction"]
    assert stage2["decision"] == "go"  # type: ignore[index]
    loso = stage2["loso"]  # type: ignore[index]
    assert set(loso["folds"]) == {"familyA", "familyB", "familyC"}
    model_names = set(loso["pooled"]["models"])
    assert model_names == {
        "acquisition_only",
        "image_only",
        "simple_probe",
        "measurement_grounded",
        "ood_score",
        "learned_initial_quality",
        "oracle_initial_quality",
    }
    assert set(loso["pooled"]["policies"]) == {"always_tta", "never_tta", "oracle"}


def test_loso_rejects_any_train_test_volume_overlap() -> None:
    rows = _study_rows()
    rows.append(
        _row(
            volume="test-0-0",
            condition="extra-B",
            family="familyB",
            role="predictor_train",
            benefit=0.05,
            signal=0.05,
        )
    )
    with pytest.raises(ValueError, match="volume leakage"):
        leave_one_shift_family_out(rows, _config())


def test_delta_psnr_prediction_reports_volume_level_controls() -> None:
    report = analyze_delta_psnr_prediction(_study_rows(), _config(), n_splits=3)
    assert report["target"] == "delta_psnr_db"
    assert report["volume_level_folds"] is True
    assert report["n_volumes"] == 18
    assert report["n_splits"] == 3
    assert set(report["models"]) == {
        "acquisition_only",
        "initial_quality_only",
        "measurement_only",
        "acquisition_plus_initial",
        "initial_plus_measurement",
        "all_features",
    }
    for model in report["models"].values():
        assert model["model"] == "ridge"
        assert model["pooled"]["n"] == 18
        assert model["bootstrap"]["method"] == "volume_bootstrap_percentile"
        assert set(model["bootstrap"]["ci95"]) == {
            "mae",
            "rmse",
            "spearman",
            "worthwhile_auroc",
        }
    comparison = report["primary_comparison"]
    assert comparison["baseline"] == "initial_quality_only"
    assert comparison["augmented"] == "initial_plus_measurement"
    assert comparison["paired_bootstrap"]["method"] == "paired_volume_bootstrap_percentile"
    assert set(comparison["paired_bootstrap"]["ci95"]) == {
        "mae_gain",
        "spearman_gain",
        "worthwhile_auroc_gain",
    }
