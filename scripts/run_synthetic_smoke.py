"""Run an end-to-end non-clinical engineering smoke test of SafeTTA data flow."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from safetta_mri.adaptation import (
    GuardedAdaptationConfig,
    ReconstructionPhase,
    freeze_reconstructor,
    guarded_latent_adaptation,
    reconstruct_final_full_measurements,
)
from safetta_mri.conditioning import SamplingOperatorEncoder
from safetta_mri.masks import generate_cartesian_mask
from safetta_mri.metrics import evaluate_volume
from safetta_mri.model import CompactConditionedVarNet
from safetta_mri.operators import multi_coil_forward
from safetta_mri.preprocessing import preprocess_theta_kspace, unscale_complex_image
from safetta_mri.splits import split_cartesian_mask
from safetta_mri.synthetic import generate_complex_phantom, generate_sensitivity_maps
from safetta_mri.system import LatentReconstructionAdapter


def _build_volume(
    *,
    slices: int,
    height: int,
    width: int,
    coils: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    base = generate_complex_phantom(height, width, device=device)
    images = []
    for index in range(slices):
        shifted = torch.roll(base, shifts=(index - slices // 2, index % 2), dims=(-2, -1))
        phase = torch.exp(torch.tensor(1j * 0.025 * index, dtype=base.dtype, device=device))
        images.append(shifted * phase)
    volume = torch.stack(images)
    sensitivities = generate_sensitivity_maps(coils, height, width, device=device)
    return volume, sensitivities.unsqueeze(0).expand(slices, -1, -1, -1).contiguous()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=20270818)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)

    slices, coils, height, width = 4, 4, 64, 128
    image, true_sensitivity = _build_volume(
        slices=slices,
        height=height,
        width=width,
        coils=coils,
        device=device,
    )
    acquired_cpu, mask_metadata = generate_cartesian_mask(
        width,
        effective_acceleration=4,
        acs_fraction=0.0625,
        seed=args.seed,
        family="variable_density_random",
    )
    acquired = acquired_cpu.to(device=device)
    acs = torch.zeros(width, dtype=torch.bool, device=device)
    acs[mask_metadata.acs_start : mask_metadata.acs_stop] = True
    split = split_cartesian_mask(
        acquired_cpu.numpy(),
        volume_id="synthetic-engineering-volume",
        condition_id="SMOKE",
        mask_seed=args.seed,
        acs_width=mask_metadata.acs_count,
        min_lambda_lines=4,
        min_gamma_lines=2,
    )
    theta = torch.from_numpy(np.array(split.theta, copy=True)).to(device)
    lambda_mask = torch.from_numpy(np.array(split.lambda_opt, copy=True)).to(device)
    gamma_mask = torch.from_numpy(np.array(split.gamma_guard, copy=True)).to(device)

    full_reference_kspace = multi_coil_forward(
        image,
        true_sensitivity,
        torch.ones(width, dtype=torch.bool, device=device),
    )
    y_acquired = multi_coil_forward(image, true_sensitivity, acquired)
    y_theta = multi_coil_forward(image, true_sensitivity, theta)
    preprocessing = preprocess_theta_kspace(y_theta, theta, acs)
    normalized_y_lambda = (
        multi_coil_forward(image, true_sensitivity, lambda_mask) / preprocessing.scale
    )
    normalized_y_gamma = (
        multi_coil_forward(image, true_sensitivity, gamma_mask) / preprocessing.scale
    )
    normalized_y_full = y_acquired / preprocessing.scale

    encoder = SamplingOperatorEncoder(latent_dim=32).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        base_latent = encoder(
            acquired.to(torch.float32),
            mask_metadata.actual_effective_acceleration,
            mask_metadata.acs_count / width,
        )
    backbone = CompactConditionedVarNet(
        latent_dim=32,
        num_cascades=2,
        hidden_channels=8,
        bottleneck_channels=12,
    ).to(device)
    reconstructor = freeze_reconstructor(LatentReconstructionAdapter(backbone))
    config = GuardedAdaptationConfig(
        max_steps=4,
        learning_rate=1e-2,
        latent_l2=1e-3,
        gradient_clip_norm=1.0,
        guard_check_every=1,
        guard_patience_checks=3,
        minimum_relative_guard_improvement=1e-3,
        rollback_if_guard_not_improved=True,
    )

    if use_cuda:
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    adaptation = guarded_latent_adaptation(
        reconstructor=reconstructor,
        y_theta=preprocessing.normalized_input_kspace,
        theta_mask=theta,
        full_mask=acquired,
        sensitivity=preprocessing.sensitivity_maps,
        base_latent=base_latent,
        y_lambda=normalized_y_lambda,
        lambda_mask=lambda_mask,
        y_gamma=normalized_y_gamma,
        gamma_mask=gamma_mask,
        config=config,
    )
    baseline_normalized = reconstruct_final_full_measurements(
        phase=ReconstructionPhase.FINAL_FULL_MEASUREMENTS,
        reconstructor=reconstructor,
        y_full=normalized_y_full,
        full_mask=acquired,
        sensitivity=preprocessing.sensitivity_maps,
        latent=base_latent,
    )
    adapted_normalized = reconstruct_final_full_measurements(
        phase=ReconstructionPhase.FINAL_FULL_MEASUREMENTS,
        reconstructor=reconstructor,
        y_full=normalized_y_full,
        full_mask=acquired,
        sensitivity=preprocessing.sensitivity_maps,
        latent=adaptation.selected_latent,
    )
    if use_cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    baseline = unscale_complex_image(baseline_normalized, preprocessing.scale)
    adapted = unscale_complex_image(adapted_normalized, preprocessing.scale)
    all_lines = torch.ones(width, dtype=torch.bool, device=device)
    baseline_kspace = multi_coil_forward(baseline, true_sensitivity, all_lines)
    adapted_kspace = multi_coil_forward(adapted, true_sensitivity, all_lines)
    baseline_metrics = evaluate_volume(
        baseline,
        image,
        volume_id="synthetic-engineering-volume",
        data_range=1.0,
        reconstructed_kspace=baseline_kspace,
        full_reference_kspace=full_reference_kspace,
        acquired_mask=acquired,
        multi_coil_kspace=True,
    )
    adapted_metrics = evaluate_volume(
        adapted,
        image,
        volume_id="synthetic-engineering-volume",
        data_range=1.0,
        reconstructed_kspace=adapted_kspace,
        full_reference_kspace=full_reference_kspace,
        acquired_mask=acquired,
        multi_coil_kspace=True,
    )

    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "engineering_smoke_only": True,
        "manuscript_evidence_allowed": False,
        "warning": (
            "Synthetic phantom, analytic coil maps, and untrained random weights validate "
            "execution and leakage boundaries only; quality metrics are not scientific results."
        ),
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "shape": {"slices": slices, "coils": coils, "height": height, "width": width},
        "mask": mask_metadata.as_dict(),
        "split_counts": {
            "theta": int(theta.sum().item()),
            "lambda_opt": int(lambda_mask.sum().item()),
            "gamma_guard": int(gamma_mask.sum().item()),
        },
        "model_parameters": sum(parameter.numel() for parameter in backbone.parameters()),
        "adapted_parameters": int(base_latent.numel()),
        "adaptation_seconds": elapsed,
        "peak_gpu_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if use_cuda else None
        ),
        "adaptation": {
            "steps_completed": adaptation.steps_completed,
            "best_step": adaptation.best_step,
            "selected_step": adaptation.selected_step,
            "baseline_guard_loss": adaptation.baseline_guard_loss,
            "best_guard_loss": adaptation.best_guard_loss,
            "selected_guard_loss": adaptation.selected_guard_loss,
            "acceptance_gate_passed": adaptation.acceptance_gate_passed,
            "rolled_back": adaptation.rolled_back,
            "stop_reason": adaptation.stop_reason,
            "history": [asdict(record) for record in adaptation.history],
        },
        "baseline_metrics": baseline_metrics.to_dict(),
        "adapted_metrics": adapted_metrics.to_dict(),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
