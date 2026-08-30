"""Tests for complex Cartesian MRI encoding operators."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from measure_before_adapt_mri.operators import (
    fft2c,
    ifft2c,
    multi_coil_adjoint,
    multi_coil_forward,
)


def _complex_randn(*shape: int, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    real = torch.randn(shape, dtype=real_dtype)
    imag = torch.randn(shape, dtype=real_dtype)
    return torch.complex(real, imag)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", [(7, 9), (2, 3, 8, 11)])
def test_fft2c_ifft2c_roundtrip(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    image = _complex_randn(*shape, dtype=dtype)

    reconstructed = ifft2c(fft2c(image))

    tolerance = 2e-6 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(reconstructed, image, rtol=tolerance, atol=tolerance)
    assert reconstructed.dtype == dtype


def test_forward_mask_zeroes_unsampled_phase_encode_lines() -> None:
    torch.manual_seed(1)
    image = _complex_randn(2, 3, 8, 10)
    sensitivities = _complex_randn(2, 3, 4, 8, 10)
    line_mask = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1, 0, 1], dtype=torch.bool)

    encoded = multi_coil_forward(image, sensitivities, line_mask)
    expected_unmasked = fft2c(image.unsqueeze(-3) * sensitivities)

    assert encoded.shape == (2, 3, 4, 8, 10)
    torch.testing.assert_close(encoded[..., line_mask], expected_unmasked[..., line_mask])
    assert torch.count_nonzero(encoded[..., ~line_mask]).item() == 0


def test_per_batch_line_masks_preserve_the_batch_axis() -> None:
    torch.manual_seed(43)
    image = _complex_randn(2, 7, 9)
    sensitivities = _complex_randn(2, 3, 7, 9)
    masks = torch.zeros(2, 9, dtype=torch.bool)
    masks[0, ::2] = True
    masks[1, 1::2] = True

    batched = multi_coil_forward(image, sensitivities, masks)
    separate = torch.stack(
        [multi_coil_forward(image[index], sensitivities[index], masks[index]) for index in range(2)]
    )

    torch.testing.assert_close(batched, separate)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_forward_adjoint_inner_product_identity(dtype: torch.dtype) -> None:
    torch.manual_seed(2)
    image = _complex_randn(2, 3, 9, 12, dtype=dtype)
    sensitivities = _complex_randn(2, 3, 5, 9, 12, dtype=dtype)
    probe = _complex_randn(2, 3, 5, 9, 12, dtype=dtype)
    mask = torch.randint(0, 2, (2, 3, 9, 12), dtype=torch.bool)

    forward_image = multi_coil_forward(image, sensitivities, mask)
    adjoint_probe = multi_coil_adjoint(probe, sensitivities, mask)
    lhs = torch.vdot(forward_image.reshape(-1), probe.reshape(-1))
    rhs = torch.vdot(image.reshape(-1), adjoint_probe.reshape(-1))
    relative_error = torch.abs(lhs - rhs) / torch.maximum(
        torch.maximum(torch.abs(lhs), torch.abs(rhs)),
        torch.tensor(torch.finfo(lhs.real.dtype).eps, dtype=lhs.real.dtype),
    )

    assert relative_error.item() < 1e-5


@pytest.mark.parametrize(
    ("operation", "match"),
    [
        (
            lambda: fft2c(torch.randn(4, 4)),
            "complex64 or torch.complex128",
        ),
        (
            lambda: multi_coil_forward(
                _complex_randn(2, 8, 8),
                _complex_randn(3, 8, 8),
                torch.ones(8, dtype=torch.bool),
            ),
            "image plus one coil axis",
        ),
        (
            lambda: multi_coil_adjoint(
                _complex_randn(2, 3, 8, 8),
                _complex_randn(2, 4, 8, 8),
                torch.ones(8, dtype=torch.bool),
            ),
            "same leading/spatial dimensions",
        ),
        (
            lambda: multi_coil_forward(
                _complex_randn(2, 8, 8),
                _complex_randn(2, 3, 8, 8),
                torch.ones(7, dtype=torch.bool),
            ),
            "final dimension",
        ),
        (
            lambda: multi_coil_forward(
                _complex_randn(2, 8, 8),
                _complex_randn(2, 3, 8, 8),
                torch.full((8,), 0.5),
            ),
            "binary",
        ),
    ],
)
def test_invalid_shapes_dtypes_and_masks_raise(
    operation: Callable[[], object],
    match: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        operation()
