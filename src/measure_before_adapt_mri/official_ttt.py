"""Standalone implementation of the ICML 2022 VarNet TTT recipe.

The public repository depends on an obsolete Lightning/BART stack.  This
module keeps its checkpoint-compatible neural network and notebook TTT loop in
plain PyTorch so the experiment can run in the locked research environment.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from measure_before_adapt_mri.reconstruction import ReconstructionOutput

__all__ = [
    "OfficialTTTConfig",
    "OfficialTTTResult",
    "OfficialVarNetAdapter",
    "load_official_knee_varnet",
    "run_official_ttt",
]


def _official_unet(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("mli_ttt_unet_model", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import official U-Net from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _complex_mul(x: Tensor, y: Tensor) -> Tensor:
    return torch.stack((x[..., 0] * y[..., 0] - x[..., 1] * y[..., 1],
                        x[..., 0] * y[..., 1] + x[..., 1] * y[..., 0]), dim=-1)


def _complex_conj(x: Tensor) -> Tensor:
    return torch.stack((x[..., 0], -x[..., 1]), dim=-1)


def _fft2(x: Tensor, inverse: bool = False) -> Tensor:
    if x.shape[-1] != 2:
        raise ValueError("official complex tensors must use a final real/imaginary axis")
    value = torch.view_as_complex(x.contiguous())
    value = torch.fft.ifftshift(value, dim=(-2, -1))
    value = torch.fft.ifft2(value, dim=(-2, -1), norm="ortho") if inverse else torch.fft.fft2(
        value, dim=(-2, -1), norm="ortho"
    )
    value = torch.fft.fftshift(value, dim=(-2, -1))
    return torch.view_as_real(value)


class _NormUnet(nn.Module):
    def __init__(self, unet_type: type[nn.Module], chans: int = 18, pools: int = 4) -> None:
        super().__init__()
        self.unet = unet_type(in_chans=2, out_chans=2, chans=chans, num_pool_layers=pools, drop_prob=0)

    @staticmethod
    def _to_channels(x: Tensor) -> Tensor:
        b, c, h, w, two = x.shape
        if two != 2:
            raise ValueError("complex tensor final dimension must be two")
        return x.permute(0, 4, 1, 2, 3).contiguous().view(b, 2 * c, h, w)

    @staticmethod
    def _to_complex(x: Tensor) -> Tensor:
        b, c2, h, w = x.shape
        return x.view(b, 2, c2 // 2, h, w).permute(0, 2, 3, 4, 1)

    @staticmethod
    def _norm(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, c, h, w = x.shape
        grouped = x.contiguous().view(b, 2, c // 2 * h * w)
        mean = grouped.mean(dim=2).view(b, 2, 1, 1, 1).expand(b, 2, c // 2, 1, 1).contiguous().view(b, c, 1, 1)
        std = grouped.std(dim=2).view(b, 2, 1, 1, 1).expand(b, 2, c // 2, 1, 1).contiguous().view(b, c, 1, 1)
        return (x - mean) / std, mean, std

    @staticmethod
    def _pad(x: Tensor) -> tuple[Tensor, tuple[tuple[int, int], tuple[int, int], int, int]]:
        def floor_ceil(n: int) -> tuple[int, int]:
            return math.floor(n), math.ceil(n)

        _, _, h, w = x.shape
        w_mult = ((w - 1) | 15) + 1
        h_mult = ((h - 1) | 15) + 1
        w_pad = floor_ceil((w_mult - w) / 2)
        h_pad = floor_ceil((h_mult - h) / 2)
        return F.pad(x, w_pad + h_pad), (h_pad, w_pad, h_mult, w_mult)

    @staticmethod
    def _unpad(x: Tensor, h_pad: tuple[int, int], w_pad: tuple[int, int], h_mult: int, w_mult: int) -> Tensor:
        return x[..., h_pad[0] : h_mult - h_pad[1], w_pad[0] : w_mult - w_pad[1]]

    def forward(self, x: Tensor) -> Tensor:
        channels = self._to_channels(x)
        normalized, mean, std = self._norm(channels)
        padded, sizes = self._pad(normalized)
        result = self.unet(padded)
        result = self._unpad(result, *sizes)
        result = result * std + mean
        return self._to_complex(result)


class _VarNetBlock(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))
        self.register_buffer("zero", torch.zeros(1, 1, 1, 1, 1))

    def forward(self, current: Tensor, reference: Tensor, mask: Tensor) -> Tensor:
        soft_dc = torch.where(mask, current - reference, self.zero) * self.dc_weight
        return current - soft_dc - _fft2(self.model(_fft2(current, inverse=True)))


class _SSIMBuffer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.ones(1, 1, 7, 7) / 49.0)


class _OfficialVarNet(nn.Module):
    def __init__(self, unet_type: type[nn.Module], cascades: int = 12, chans: int = 18, pools: int = 4) -> None:
        super().__init__()
        self.cascades = nn.ModuleList(
            [_VarNetBlock(_NormUnet(unet_type, chans=chans, pools=pools)) for _ in range(cascades)]
        )
        self.ssim_loss = _SSIMBuffer()

    def forward(self, masked_kspace: Tensor, mask: Tensor) -> Tensor:
        prediction = masked_kspace.clone()
        for cascade in self.cascades:
            prediction = cascade(prediction, masked_kspace, mask)
        return _fft2(prediction, inverse=True)


def _rss_kspace(kspace: Tensor) -> Tensor:
    """Match the official notebook's RSS-ifft-then-fft preprocessing."""
    image = _fft2(kspace, inverse=True)
    rss = torch.sqrt(image.square().sum(dim=1, keepdim=True).clamp_min(1e-12))
    return _fft2(rss)


def _rss_sensitivity(kspace: Tensor) -> Tensor:
    image = _fft2(kspace, inverse=True)
    rss = torch.sqrt(image.square().sum(dim=(1, 4), keepdim=True).clamp_min(1e-12)).squeeze(-1)
    return image / rss.unsqueeze(-1)


def _write_cfl(name: Path, value: np.ndarray) -> None:
    dimensions = tuple(int(item) for item in value.shape)
    name.with_suffix(".hdr").write_text(
        "# Dimensions\n" + " ".join(str(item) for item in dimensions) + "\n",
        encoding="ascii",
    )
    value.astype(np.complex64).T.tofile(name.with_suffix(".cfl"))


def _read_cfl(name: Path) -> np.ndarray:
    lines = name.with_suffix(".hdr").read_text(encoding="ascii").splitlines()
    dimensions = tuple(int(item) for item in lines[1].split())
    size = math.prod(dimensions)
    value = np.fromfile(name.with_suffix(".cfl"), dtype=np.complex64, count=size)
    return value.reshape(dimensions[::-1]).T


def _bart_environment(executable: Path) -> dict[str, str]:
    environment = dict(os.environ)
    root = executable.parents[2]
    library = root / "usr" / "lib" / "x86_64-linux-gnu"
    paths = (library, library / "blas", library / "lapack")
    previous = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = ":".join(
        [*(str(item) for item in paths), *([previous] if previous else [])]
    )
    return environment


def _bart_sensitivity(kspace: Tensor, executable: Path) -> Tensor:
    """Run the exact ``bart ecalib -d0 -m1`` command used by the notebooks."""
    if kspace.shape[0] != 1:
        raise ValueError("BART sensitivity estimation is per slice")
    array = kspace[0].detach().cpu().numpy()
    bart_input = np.moveaxis(array, 0, 2)[None, ...]
    with tempfile.TemporaryDirectory(prefix="mba-bart-") as directory:
        root = Path(directory)
        input_name = root / "input"
        output_name = root / "sensitivity"
        _write_cfl(input_name, bart_input)
        subprocess.run(
            [str(executable), "ecalib", "-d0", "-m1", str(input_name), str(output_name)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=_bart_environment(executable),
        )
        sensitivity = _read_cfl(output_name)
    while sensitivity.ndim > 4 and sensitivity.shape[-1] == 1:
        sensitivity = sensitivity[..., 0]
    if sensitivity.ndim != 4 or sensitivity.shape[0] != 1:
        raise RuntimeError(f"unexpected BART sensitivity shape: {sensitivity.shape}")
    result = np.moveaxis(sensitivity[0], 2, 0)[None, ...]
    return torch.from_numpy(np.ascontiguousarray(result)).to(kspace.device)


@dataclass(frozen=True, slots=True)
class OfficialTTTConfig:
    procedure_id: str = "icml2022_ttt_varnet_self_validation_v1"
    learning_rate: float = 1e-4
    max_epochs: int = 2500
    window_size: int = 100
    validation_fraction: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.procedure_id or any(item in self.procedure_id for item in "/\\"):
            raise ValueError("procedure_id must be a path-free identifier")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if self.max_epochs <= 0 or self.window_size <= 0:
            raise ValueError("max_epochs and window_size must be positive")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must lie in (0, 1)")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")


@dataclass(frozen=True, slots=True)
class OfficialTTTResult:
    adapted_model: nn.Module
    train_loss_history: tuple[float, ...]
    validation_loss_history: tuple[float, ...]
    stopped_epoch: int
    adapted_parameter_count: int
    procedure_id: str


class OfficialVarNetAdapter(nn.Module):
    """Expose author VarNet through the repository reconstruction contract."""

    def __init__(self, model: _OfficialVarNet, *, bart_executable: Path | None = None) -> None:
        super().__init__()
        self.varnet = model
        self.bart_executable = bart_executable

    @property
    def implementation_status(self) -> str:
        return "official_bart_ecalib" if self.bart_executable else "pilot_rss_sensitivity_fallback"

    def _prepare(self, acquired_kspace: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        model_device = next(self.varnet.parameters()).device
        acquired_kspace = acquired_kspace.to(model_device)
        mask = mask.to(model_device)
        if acquired_kspace.ndim != 4 or not acquired_kspace.is_complex():
            raise ValueError("acquired_kspace must be complex [slices, coils, height, width]")
        lines = mask.to(dtype=acquired_kspace.real.dtype).reshape(1, 1, 1, -1, 1)
        coil = torch.view_as_real((acquired_kspace * mask.reshape(1, 1, 1, -1)).contiguous())
        rss = _rss_kspace(coil)
        sens = (
            torch.view_as_real(_bart_sensitivity(acquired_kspace, self.bart_executable))
            if self.bart_executable is not None
            else _rss_sensitivity(coil)
        )
        model_mask = lines.expand(rss.shape[0], 1, rss.shape[2], rss.shape[3], 1).bool()
        return rss, model_mask, sens

    def forward(self, acquired_kspace: Tensor, mask: Tensor) -> ReconstructionOutput:
        rss, model_mask, sens = self._prepare(acquired_kspace, mask)
        output = self.varnet(rss, model_mask)
        complex_image = torch.view_as_complex(output[:, 0].contiguous())
        return ReconstructionOutput(
            complex_image=complex_image,
            magnitude_image=complex_image.abs(),
            sensitivity_maps=torch.view_as_complex(sens.contiguous()),
        )


def load_official_knee_varnet(
    checkpoint: Path | str,
    *,
    official_repo: Path | str,
    bart_executable: Path | str | None = None,
    allow_sensitivity_fallback: bool = False,
    expected_sha256: str | None = None,
    device: torch.device | str = "cpu",
) -> OfficialVarNetAdapter:
    path = Path(checkpoint)
    if expected_sha256 is not None:
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    bart_path = None if bart_executable is None else Path(bart_executable).resolve(strict=True)
    if bart_path is None and not allow_sensitivity_fallback:
        raise RuntimeError("formal ICML 2022 TTT requires BART ecalib; fallback is pilot-only")
    if bart_path is not None and not bart_path.is_file():
        raise FileNotFoundError(bart_path)
    unet_module = _official_unet(Path(official_repo) / "varnet" / "functions" / "unet_model.py")
    model = _OfficialVarNet(unet_module.UnetModel)
    value = torch.load(path, map_location="cpu", weights_only=False)
    state: Mapping[str, Tensor] = value.get("model_state_dict", value) if isinstance(value, Mapping) else {}
    if not state:
        raise ValueError("official checkpoint must contain model_state_dict")
    model.load_state_dict(dict(state), strict=True)
    return OfficialVarNetAdapter(model, bart_executable=bart_path).to(device).eval()


def _normalized_l1(prediction: Tensor, target: Tensor, epsilon: float = 1e-12) -> Tensor:
    return (prediction - target).abs().sum() / target.detach().abs().sum().clamp_min(epsilon)


def _should_stop(validation_history: list[float], *, epoch: int, window_size: int) -> bool:
    if epoch <= 3 * window_size:
        return False
    recent = sum(validation_history[-window_size:]) / window_size
    previous = sum(validation_history[-2 * window_size : -window_size]) / window_size
    return recent > previous


@torch.no_grad()
def _scale_sensitivity(
    model: _OfficialVarNet,
    rss: Tensor,
    model_mask: Tensor,
    sensitivity: Tensor,
) -> Tensor:
    """Match the sensitivity scaling function in the official notebooks."""
    image = model(rss, model_mask)
    prepared_sensitivity = sensitivity.clone()
    prepared_sensitivity[prepared_sensitivity.abs() == 0.0] = prepared_sensitivity.abs().max()
    coils = _complex_mul(
        image.expand(-1, sensitivity.shape[1], -1, -1, -1), prepared_sensitivity
    )
    forward = _fft2(coils) * model_mask.to(coils.dtype)
    input_norm = torch.linalg.vector_norm(_fft2(rss, inverse=True))
    coil_images = _fft2(forward, inverse=True)
    output_rss = torch.sqrt(coil_images.square().sum(dim=(1, 4)).clamp_min(1e-12))
    output_norm = torch.linalg.vector_norm(output_rss)
    return sensitivity * (input_norm / output_norm.clamp_min(1e-12))


def run_official_ttt(
    *,
    source_model: OfficialVarNetAdapter,
    acquired_kspace: Tensor,
    acquired_mask: Tensor,
    config: OfficialTTTConfig,
    seed: int,
) -> OfficialTTTResult:
    """Run the notebook TTT loop with its 5% held-out self-validation mask."""
    candidate = copy.deepcopy(source_model.varnet)
    candidate.train()
    rss, model_mask, sensitivity = source_model._prepare(acquired_kspace, acquired_mask)
    sensitivity = _scale_sensitivity(source_model.varnet, rss, model_mask, sensitivity)
    measured = torch.view_as_real(acquired_kspace.to(rss.device).contiguous())
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected = torch.nonzero(model_mask[0, 0, :, :, 0], as_tuple=False)
    count = max(1, int(selected.shape[0] * config.validation_fraction))
    random_ids = torch.randint(selected.shape[0], (count,), generator=generator)
    ids = selected.index_select(0, random_ids.to(selected.device))
    train_mask = model_mask.clone()
    train_mask[:, :, ids[:, 0], ids[:, 1], :] = False
    optimizer = torch.optim.Adam(candidate.parameters(), lr=config.learning_rate)
    train_history: list[float] = []
    validation_history: list[float] = []
    for epoch in range(config.max_epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = candidate(rss, model_mask)
        prepared_sensitivity = sensitivity.clone()
        prepared_sensitivity[prepared_sensitivity.abs() == 0.0] = prepared_sensitivity.abs().max()
        coil_images = _complex_mul(
            prediction.expand(-1, sensitivity.shape[1], -1, -1, -1),
            prepared_sensitivity,
        )
        forward = _fft2(coil_images) * model_mask.to(rss.dtype)
        train_loss = _normalized_l1(
            forward * train_mask.to(rss.dtype), measured * train_mask.to(rss.dtype)
        )
        validation = _normalized_l1(
            forward[:, :, ids[:, 0], ids[:, 1], :],
            measured[:, :, ids[:, 0], ids[:, 1], :],
        )
        if not torch.isfinite(train_loss):
            raise RuntimeError("official TTT produced a non-finite training loss")
        train_loss.backward()
        optimizer.step()
        if _should_stop(
            validation_history, epoch=epoch, window_size=config.window_size
        ):
            return OfficialTTTResult(candidate.eval(), tuple(train_history), tuple(validation_history), epoch + 1, sum(p.numel() for p in candidate.parameters()), config.procedure_id)
        train_history.append(float(train_loss.detach().item()))
        validation_history.append(float(validation.detach().item()))
    return OfficialTTTResult(candidate.eval(), tuple(train_history), tuple(validation_history), config.max_epochs, sum(p.numel() for p in candidate.parameters()), config.procedure_id)
