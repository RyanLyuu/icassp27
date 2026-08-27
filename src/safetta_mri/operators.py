"""Complex-valued Cartesian MRI encoding operators.

The functions in this module use centered, orthonormal two-dimensional Fourier
transforms.  Spatial dimensions are always the final two axes.  For the
multi-coil operators, the coil dimension is the third axis from the end and
all earlier axes are arbitrary leading dimensions (for example, batch and
slice dimensions).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

__all__ = [
    "fft2c",
    "ifft2c",
    "multi_coil_adjoint",
    "multi_coil_forward",
]

_COMPLEX_DTYPES = (torch.complex64, torch.complex128)
_SPATIAL_DIMS = (-2, -1)


def _validate_complex_tensor(tensor: Tensor, name: str, *, min_ndim: int = 2) -> None:
    """Validate the common contract for a complex MRI tensor."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim < min_ndim:
        raise ValueError(
            f"{name} must have at least {min_ndim} dimensions, got shape {tuple(tensor.shape)}"
        )
    if tensor.dtype not in _COMPLEX_DTYPES:
        raise TypeError(
            f"{name} must have dtype torch.complex64 or torch.complex128, got {tensor.dtype}"
        )
    if tensor.shape[-2] <= 0 or tensor.shape[-1] <= 0:
        raise ValueError(
            f"{name} must have non-empty spatial dimensions, got shape {tuple(tensor.shape)}"
        )


def _validate_sensitivities(
    reference: Tensor,
    sensitivity_maps: Tensor,
    *,
    reference_name: str,
    reference_has_coils: bool,
) -> None:
    """Validate sensitivity-map shape, dtype, and device against a reference."""
    _validate_complex_tensor(sensitivity_maps, "sensitivity_maps", min_ndim=3)

    expected_shape = (
        tuple(reference.shape)
        if reference_has_coils
        else (*reference.shape[:-2], sensitivity_maps.shape[-3], *reference.shape[-2:])
    )
    if tuple(sensitivity_maps.shape) != expected_shape:
        relation = "kspace" if reference_has_coils else "image plus one coil axis"
        raise ValueError(
            "sensitivity_maps must have exactly the same leading/spatial "
            f"dimensions as {reference_name} and shape {relation}; expected "
            f"{expected_shape}, got {tuple(sensitivity_maps.shape)}"
        )
    if sensitivity_maps.shape[-3] <= 0:
        raise ValueError("sensitivity_maps must contain at least one coil")
    if sensitivity_maps.dtype != reference.dtype:
        raise TypeError(
            f"sensitivity_maps dtype ({sensitivity_maps.dtype}) must match "
            f"{reference_name} dtype ({reference.dtype})"
        )
    if sensitivity_maps.device != reference.device:
        raise ValueError(
            f"sensitivity_maps device ({sensitivity_maps.device}) must match "
            f"{reference_name} device ({reference.device})"
        )


def _is_binary(mask: Tensor) -> bool:
    """Return whether every mask element is exactly zero or one."""
    return bool(torch.all((mask == 0) | (mask == 1)).item())


def _prepare_mask(
    mask: Tensor,
    *,
    target: Tensor,
    image_shape: Sequence[int],
) -> Tensor:
    """Validate and reshape a binary sampling mask for a coil-space target."""
    if not isinstance(mask, Tensor):
        raise TypeError(f"mask must be a torch.Tensor, got {type(mask).__name__}")
    if mask.ndim == 0:
        raise ValueError("mask must have at least one dimension")
    allowed_integer_dtypes = (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    )
    is_unsupported_non_float = (
        not mask.dtype.is_floating_point
        and mask.dtype != torch.bool
        and mask.dtype not in allowed_integer_dtypes
    )
    if mask.is_complex() or is_unsupported_non_float:
        raise TypeError(f"mask must be Boolean or real numeric, got {mask.dtype}")
    if mask.device != target.device:
        raise ValueError(f"mask device ({mask.device}) must match data device ({target.device})")
    if mask.dtype.is_floating_point and not bool(torch.isfinite(mask).all().item()):
        raise ValueError("mask must contain only finite values")
    if not _is_binary(mask):
        raise ValueError("mask must be binary and contain only zeros and ones")

    spatial_shape = tuple(target.shape[-2:])
    if mask.shape[-1] != spatial_shape[-1]:
        raise ValueError(
            f"mask final dimension must equal k-space width {spatial_shape[-1]}, "
            f"got shape {tuple(mask.shape)}"
        )
    prepared = mask
    leading_shape = tuple(image_shape[:-2])
    # Per-example line masks [..., W] need explicit singleton coil and height
    # axes. Standard right-aligned broadcasting would otherwise align an
    # example axis with the spatial height.
    if tuple(mask.shape) == (*leading_shape, spatial_shape[-1]):
        prepared = mask.reshape(*leading_shape, 1, 1, spatial_shape[-1])
    # A line mask with an explicit singleton row and a mask following all image
    # axes both omit the coil dimension.
    elif tuple(mask.shape) == (*leading_shape, 1, spatial_shape[-1]) or tuple(mask.shape) == tuple(
        image_shape
    ):
        prepared = mask.unsqueeze(-3)

    try:
        broadcast_shape = torch.broadcast_shapes(tuple(prepared.shape), tuple(target.shape))
    except RuntimeError as exc:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} is not broadcastable to coil k-space "
            f"shape {tuple(target.shape)}"
        ) from exc
    if tuple(broadcast_shape) != tuple(target.shape):
        raise ValueError(
            f"mask shape {tuple(mask.shape)} would broadcast to {tuple(broadcast_shape)}, "
            f"not the required k-space shape {tuple(target.shape)}"
        )

    real_dtype = torch.float32 if target.dtype == torch.complex64 else torch.float64
    return prepared.to(dtype=real_dtype)


def fft2c(data: Tensor) -> Tensor:
    """Apply a centered, orthonormal 2-D FFT over the final two dimensions.

    Parameters
    ----------
    data:
        A ``complex64`` or ``complex128`` tensor with shape ``(..., H, W)``.

    Returns
    -------
    Tensor
        A tensor with the same shape, dtype, and device as ``data``.
    """
    _validate_complex_tensor(data, "data")
    shifted = torch.fft.ifftshift(data, dim=_SPATIAL_DIMS)
    transformed = torch.fft.fft2(shifted, dim=_SPATIAL_DIMS, norm="ortho")
    return torch.fft.fftshift(transformed, dim=_SPATIAL_DIMS)


def ifft2c(data: Tensor) -> Tensor:
    """Apply the inverse centered, orthonormal 2-D FFT.

    Parameters
    ----------
    data:
        A ``complex64`` or ``complex128`` tensor with shape ``(..., H, W)``.

    Returns
    -------
    Tensor
        A tensor with the same shape, dtype, and device as ``data``.
    """
    _validate_complex_tensor(data, "data")
    shifted = torch.fft.ifftshift(data, dim=_SPATIAL_DIMS)
    transformed = torch.fft.ifft2(shifted, dim=_SPATIAL_DIMS, norm="ortho")
    return torch.fft.fftshift(transformed, dim=_SPATIAL_DIMS)


def multi_coil_forward(
    image: Tensor,
    sensitivity_maps: Tensor,
    mask: Tensor,
) -> Tensor:
    """Apply the masked multi-coil Cartesian MRI forward operator.

    This computes ``mask * FFT(S * image)``.  ``image`` has shape
    ``(..., H, W)`` and ``sensitivity_maps`` has shape ``(..., C, H, W)``;
    every leading dimension must match exactly.  A mask may be a phase-encode
    line mask ``(W,)``, a spatial mask ``(H, W)``, an image-aligned mask
    ``(..., H, W)``, or any explicitly coil-aligned binary mask broadcastable
    to ``(..., C, H, W)``.

    Parameters
    ----------
    image:
        Complex image tensor with arbitrary leading batch/slice dimensions.
    sensitivity_maps:
        Complex coil sensitivity tensor.  Its dtype and device must match
        ``image``.
    mask:
        Boolean or real/integer binary sampling mask on the same device.

    Returns
    -------
    Tensor
        Masked coil k-space with shape ``(..., C, H, W)``.
    """
    _validate_complex_tensor(image, "image")
    _validate_sensitivities(
        image,
        sensitivity_maps,
        reference_name="image",
        reference_has_coils=False,
    )
    coil_images = image.unsqueeze(-3) * sensitivity_maps
    sampling_mask = _prepare_mask(mask, target=coil_images, image_shape=image.shape)
    return fft2c(coil_images) * sampling_mask


def multi_coil_adjoint(
    kspace: Tensor,
    sensitivity_maps: Tensor,
    mask: Tensor,
) -> Tensor:
    """Apply the adjoint masked multi-coil Cartesian MRI operator.

    This computes ``sum_c conj(S_c) * IFFT(mask * kspace_c)``.  ``kspace`` and
    ``sensitivity_maps`` must both have shape ``(..., C, H, W)`` and match in
    shape, dtype, and device.

    Parameters
    ----------
    kspace:
        Complex coil k-space with arbitrary leading batch/slice dimensions.
    sensitivity_maps:
        Complex coil sensitivity tensor matching ``kspace`` exactly.
    mask:
        Boolean or real/integer binary sampling mask on the same device.

    Returns
    -------
    Tensor
        Coil-combined complex image with shape ``(..., H, W)``.
    """
    _validate_complex_tensor(kspace, "kspace", min_ndim=3)
    _validate_sensitivities(
        kspace,
        sensitivity_maps,
        reference_name="kspace",
        reference_has_coils=True,
    )
    image_shape = (*kspace.shape[:-3], *kspace.shape[-2:])
    sampling_mask = _prepare_mask(mask, target=kspace, image_shape=image_shape)
    coil_images = ifft2c(kspace * sampling_mask)
    return torch.sum(torch.conj(sensitivity_maps) * coil_images, dim=-3)
