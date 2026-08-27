"""Run synthetic engineering smoke checks for the classical baseline candidates."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from safetta_mri.baselines import (
    load_classical_baselines_config,
    run_complex_tv_sense,
    run_zero_filled_sense,
)
from safetta_mri.masks import generate_cartesian_mask
from safetta_mri.operators import multi_coil_forward
from safetta_mri.splits import split_cartesian_mask
from safetta_mri.synthetic import generate_complex_phantom, generate_sensitivity_maps


def _volume(
    *,
    slices: int,
    coils: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    base = generate_complex_phantom(height, width, device=device)
    images = torch.stack(
        [torch.roll(base, shifts=(index, index % 2), dims=(-2, -1)) for index in range(slices)]
    )
    sensitivity = generate_sensitivity_maps(coils, height, width, device=device)
    return images, sensitivity.unsqueeze(0).expand(slices, -1, -1, -1).contiguous()


def _json_write(path: Path, payload: dict[str, object]) -> None:
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classical_baselines.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reconstruction-output",
        type=Path,
        help="Optional engineering-only NPZ containing both reconstructed complex volumes.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=20270818)
    args = parser.parse_args()

    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)

    config = load_classical_baselines_config(args.config)
    slices, coils, height, width = 2, 4, 32, 64
    image, true_sensitivity = _volume(
        slices=slices,
        coils=coils,
        height=height,
        width=width,
        device=device,
    )
    full_mask_cpu, mask_metadata = generate_cartesian_mask(
        width,
        effective_acceleration=4.0,
        acs_fraction=0.125,
        seed=args.seed,
        family="variable_density_random",
    )
    split = split_cartesian_mask(
        full_mask_cpu.numpy(),
        volume_id="synthetic-classical-baseline-smoke",
        condition_id="engineering-smoke",
        mask_seed=args.seed,
        acs_width=mask_metadata.acs_count,
        min_lambda_lines=2,
        min_gamma_lines=1,
    )
    full_mask = full_mask_cpu.to(device=device)
    theta_mask = torch.from_numpy(np.array(split.theta, copy=True)).to(device=device)
    acs_mask = torch.zeros(width, dtype=torch.bool, device=device)
    acs_mask[mask_metadata.acs_start : mask_metadata.acs_stop] = True
    all_lines = torch.ones(width, dtype=torch.bool, device=device)
    full_kspace = multi_coil_forward(image, true_sensitivity, all_lines)
    acquired_view = full_mask.reshape(1, 1, 1, -1)
    y_acquired = torch.where(
        acquired_view,
        full_kspace,
        torch.zeros((), dtype=full_kspace.dtype, device=device),
    )

    zero_filled = run_zero_filled_sense(
        y_acquired=y_acquired,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=config,
    )
    tv_sense = run_complex_tv_sense(
        y_acquired=y_acquired,
        full_mask=full_mask,
        theta_mask=theta_mask,
        acs_mask=acs_mask,
        config=config,
    )

    reconstruction_written = args.reconstruction_output is not None
    if args.reconstruction_output is not None:
        reconstruction_path = args.reconstruction_output.resolve()
        reconstruction_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            reconstruction_path,
            zero_filled_sense=zero_filled.reconstruction.detach().cpu().numpy(),
            complex_tv_sense=tv_sense.reconstruction.detach().cpu().numpy(),
        )

    payload: dict[str, object] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "engineering_smoke_only": True,
        "manuscript_evidence_allowed": False,
        "sealed_analysis_compatible": False,
        "warning": (
            "Synthetic phantom and analytic coil maps validate execution, determinism, "
            "normalization, and leakage boundaries only; no quality metric is a paper result."
        ),
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "shape": {"slices": slices, "coils": coils, "height": height, "width": width},
        "mask": mask_metadata.as_dict(),
        "split_counts": {
            "theta": int(theta_mask.sum().item()),
            "lambda_opt": int(np.asarray(split.lambda_opt).sum()),
            "gamma_guard": int(np.asarray(split.gamma_guard).sum()),
        },
        "reconstruction_volume_written": reconstruction_written,
        "zero_filled_sense": zero_filled.diagnostics.to_dict(),
        "complex_tv_sense": tv_sense.diagnostics.to_dict(),
    }
    _json_write(args.output, payload)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
