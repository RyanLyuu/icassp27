from __future__ import annotations

import json
from pathlib import Path

import pytest

from measure_before_adapt_mri.benefit import (
    BenefitObservation,
    ReconstructionMetrics,
    load_benefit_ledger,
    write_benefit_ledger,
)


def _row() -> BenefitObservation:
    return BenefitObservation(
        volume_id="volume-01",
        condition_id="random-r4",
        shift_family="acceleration",
        predictor_role="predictor_train",
        backbone_id="varnet-checkpoint",
        fixed_tta_id="fixed-tta-v1",
        feature_protocol_id="probe-v1",
        features={"acq_acceleration": 4.0, "probe_relative_l2": 0.2},
        baseline=ReconstructionMetrics(nmse=0.10, psnr_db=30.0, ssim=0.90),
        adapted=ReconstructionMetrics(nmse=0.08, psnr_db=31.0, ssim=0.92),
        adaptation_seconds=2.5,
        tta_diagnostics={"ttt_stopped_epoch_mean": 402.0},
    )


def test_benefit_definition_and_ledger_round_trip(tmp_path: Path) -> None:
    row = _row()
    assert row.relative_nmse_benefit == pytest.approx(0.2)
    assert row.delta_nmse == pytest.approx(-0.02)
    assert row.delta_psnr_db == pytest.approx(1.0)
    path = tmp_path / "ledger.jsonl"
    write_benefit_ledger(path, [row])
    assert load_benefit_ledger(path) == (row,)


def test_ledger_rejects_tampered_oracle_target_and_non_string_identity(tmp_path: Path) -> None:
    payload = _row().to_dict()
    payload["oracle_targets"]["relative_nmse_benefit"] = 99.0  # type: ignore[index]
    path = tmp_path / "tampered.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent"):
        load_benefit_ledger(path)

    payload = _row().to_dict()
    payload["volume_id"] = None
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="volume_id"):
        load_benefit_ledger(path)
