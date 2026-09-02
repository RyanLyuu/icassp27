"""Oracle ledger execution for the public ICML 2022 TTT checkpoint."""

from __future__ import annotations

import time

import torch
from torch import Tensor

from measure_before_adapt_mri.benefit import (
    BenefitObservation,
    PredictorRole,
    ReconstructionMetrics,
)
from measure_before_adapt_mri.fastmri import center_crop_prediction
from measure_before_adapt_mri.metrics import evaluate_volume
from measure_before_adapt_mri.official_ttt import (
    OfficialTTTConfig,
    OfficialVarNetAdapter,
    run_official_ttt,
)
from measure_before_adapt_mri.pre_adaptation import (
    FEATURE_PROTOCOL_ID,
    extract_pre_adaptation_features,
    extract_repairability_features,
)
from measure_before_adapt_mri.reconstruction import ReconstructionOutput

__all__ = ["extract_official_repairability_features", "run_official_oracle_volume"]


def _metric_triplet(prediction: Tensor, target: Tensor, volume_id: str) -> ReconstructionMetrics:
    prepared = center_crop_prediction(prediction, target)
    # The public evaluation notebook independently matches each predicted
    # slice's mean and standard deviation to its reference slice.
    spatial_axes = (-2, -1)
    prepared = (prepared - prepared.mean(dim=spatial_axes, keepdim=True)) / prepared.std(
        dim=spatial_axes, correction=0, keepdim=True
    ).clamp_min(torch.finfo(prepared.dtype).eps)
    prepared = prepared * target.std(dim=spatial_axes, correction=0, keepdim=True) + target.mean(
        dim=spatial_axes, keepdim=True
    )
    data_range = float(target.max().item())
    if data_range <= 0.0:
        raise ValueError("target volume must have a positive data range")
    record = evaluate_volume(prepared, target, volume_id=volume_id, data_range=data_range)
    if record.psnr is None:
        raise ValueError("perfect reconstructions are not supported by the benefit ledger")
    return ReconstructionMetrics(nmse=record.nmse, psnr_db=record.psnr, ssim=record.ssim)


@torch.no_grad()
def _run(model: OfficialVarNetAdapter, kspace: Tensor, mask: Tensor) -> ReconstructionOutput:
    complex_images: list[Tensor] = []
    magnitudes: list[Tensor] = []
    sensitivities: list[Tensor] = []
    for start in range(0, kspace.shape[0], 1):
        output = model(kspace[start : start + 1], mask)
        complex_images.append(output.complex_image.detach().cpu())
        magnitudes.append(output.magnitude_image.detach().cpu())
        sensitivities.append(output.sensitivity_maps.detach().cpu())
    return ReconstructionOutput(
        complex_image=torch.cat(complex_images),
        magnitude_image=torch.cat(magnitudes),
        sensitivity_maps=torch.cat(sensitivities),
    )


@torch.no_grad()
def extract_official_repairability_features(
    *,
    source_model: OfficialVarNetAdapter,
    full_kspace: Tensor,
    acquired_mask: Tensor,
) -> dict[str, float]:
    """Backfill analysis-only pre-TTA properties without executing adaptation."""

    acquired = full_kspace * acquired_mask.reshape(1, 1, 1, -1)
    source_model.eval()
    baseline_output = _run(source_model, acquired, acquired_mask)
    return extract_repairability_features(baseline_output.complex_image)


def run_official_oracle_volume(
    *,
    source_model: OfficialVarNetAdapter,
    full_kspace: Tensor,
    target_magnitude: Tensor,
    acquired_mask: Tensor,
    probe_mask: Tensor,
    effective_acceleration: float,
    acs_fraction: float,
    volume_id: str,
    condition_id: str,
    shift_family: str,
    predictor_role: PredictorRole,
    backbone_id: str,
    tta_config: OfficialTTTConfig,
    seed: int,
    mask_seed: int | None = None,
    central_slice_indices: tuple[int, ...] = (),
    checkpoint_sha256: str | None = None,
    official_code_commit: str | None = None,
    experiment_code_commit: str | None = None,
    experiment_config_sha256: str | None = None,
) -> BenefitObservation:
    """Run author No-TTA and author TTT, keeping target access at the oracle boundary."""
    acquired = full_kspace * acquired_mask.reshape(1, 1, 1, -1)
    source_model.eval()
    baseline_output = _run(source_model, acquired, acquired_mask)
    input_mask = acquired_mask & ~probe_mask
    with torch.no_grad():
        probe_output = _run(source_model, acquired, input_mask)
        features = extract_pre_adaptation_features(
            acquired_kspace=acquired,
            initial_reconstruction=baseline_output.complex_image,
            probe_reconstruction=probe_output.complex_image.detach().cpu(),
            sensitivity_maps=probe_output.sensitivity_maps.detach().cpu(),
            acquired_mask=acquired_mask,
            reconstruction_input_mask=input_mask,
            probe_mask=probe_mask,
            effective_acceleration=effective_acceleration,
            acs_fraction=acs_fraction,
        )
        analysis_features = extract_repairability_features(baseline_output.complex_image)
    started = time.perf_counter()
    adapted_slices: list[Tensor] = []
    stopped_epochs: list[int] = []
    validation_initial: list[float] = []
    validation_final: list[float] = []
    validation_minimum: list[float] = []
    for index in range(acquired.shape[0]):
        adaptation = run_official_ttt(
            source_model=source_model,
            acquired_kspace=acquired[index : index + 1],
            acquired_mask=acquired_mask,
            config=tta_config,
            seed=seed + index,
        )
        adapted_model = OfficialVarNetAdapter(
            adaptation.adapted_model, bart_executable=source_model.bart_executable
        )
        slice_output = _run(adapted_model, acquired[index : index + 1], acquired_mask)
        adapted_slices.append(slice_output.magnitude_image)
        stopped_epochs.append(adaptation.stopped_epoch)
        validation_initial.append(adaptation.validation_loss_history[0])
        validation_final.append(adaptation.validation_loss_history[-1])
        validation_minimum.append(min(adaptation.validation_loss_history))
    adapted_magnitude = torch.cat(adapted_slices, dim=0)
    baseline_metrics = _metric_triplet(baseline_output.magnitude_image, target_magnitude, volume_id)
    adapted_metrics = _metric_triplet(adapted_magnitude, target_magnitude, volume_id)
    return BenefitObservation(
        volume_id=volume_id,
        condition_id=condition_id,
        shift_family=shift_family,
        predictor_role=predictor_role,
        backbone_id=backbone_id,
        fixed_tta_id=tta_config.procedure_id,
        feature_protocol_id=FEATURE_PROTOCOL_ID,
        features=features,
        analysis_features=analysis_features,
        mask_seed=mask_seed,
        central_slice_indices=central_slice_indices,
        checkpoint_sha256=checkpoint_sha256,
        official_code_commit=official_code_commit,
        experiment_code_commit=experiment_code_commit,
        experiment_config_sha256=experiment_config_sha256,
        slice_tta_diagnostics=tuple(
            {
                "slice_index": float(slice_index),
                "stopped_epoch": float(stopped_epoch),
                "validation_initial": initial,
                "validation_final": final,
                "validation_minimum": minimum,
            }
            for slice_index, stopped_epoch, initial, final, minimum in zip(
                central_slice_indices or tuple(range(len(stopped_epochs))),
                stopped_epochs,
                validation_initial,
                validation_final,
                validation_minimum,
                strict=True,
            )
        ),
        tta_diagnostics={
            "ttt_stopped_epoch_mean": float(sum(stopped_epochs) / len(stopped_epochs)),
            "ttt_stopped_epoch_max": float(max(stopped_epochs)),
            "ttt_early_stopped_fraction": float(
                sum(epoch < tta_config.max_epochs for epoch in stopped_epochs) / len(stopped_epochs)
            ),
            "ttt_validation_initial_mean": float(sum(validation_initial) / len(validation_initial)),
            "ttt_validation_final_mean": float(sum(validation_final) / len(validation_final)),
            "ttt_validation_minimum_mean": float(sum(validation_minimum) / len(validation_minimum)),
        },
        baseline=baseline_metrics,
        adapted=adapted_metrics,
        adaptation_seconds=time.perf_counter() - started,
    )
