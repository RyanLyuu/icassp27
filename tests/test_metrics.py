"""Tests for offline MRI metrics and volume-only aggregation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from measure_before_adapt_mri.metrics import (
    aggregate_slice_metrics,
    evaluate_slice_metrics,
    evaluate_volume,
    missing_kspace_nmse,
    nmse,
    psnr,
    ssim,
    validate_volume_metric_records,
)


def test_identical_complex_images_use_magnitude_and_have_ideal_metrics() -> None:
    reference = np.arange(1, 65, dtype=np.float64).reshape(8, 8).astype(np.complex128)
    phase_rotated = reference * np.exp(1j * 0.73)

    assert nmse(phase_rotated, reference, input_kind="slice") == pytest.approx(0.0, abs=1e-28)
    assert np.isposinf(psnr(reference, reference, input_kind="slice", data_range=64.0))
    assert ssim(
        phase_rotated,
        reference,
        input_kind="slice",
        data_range=64.0,
    ) == pytest.approx(1.0)


def test_known_scaling_has_expected_nmse_and_explicit_range_psnr() -> None:
    reference = torch.ones((8, 8), dtype=torch.float32)
    reconstruction = 2.0 * reference

    assert nmse(reconstruction, reference, input_kind="slice") == pytest.approx(1.0)
    assert psnr(
        reconstruction,
        reference,
        input_kind="slice",
        data_range=1.0,
    ) == pytest.approx(0.0)
    assert psnr(
        reconstruction,
        reference,
        input_kind="slice",
        data_range=2.0,
    ) == pytest.approx(20.0 * np.log10(2.0))


def test_missing_k_nmse_uses_only_acquired_complement() -> None:
    full_reference = np.ones((8, 8), dtype=np.complex64)
    acquired = np.zeros((8, 8), dtype=bool)
    acquired[:, :4] = True

    # Arbitrarily bad acquired entries are ignored; exact missing entries give zero error.
    reconstruction = full_reference.copy()
    reconstruction[acquired] = 1_000.0 + 500.0j
    assert missing_kspace_nmse(
        reconstruction,
        full_reference,
        acquired,
        input_kind="slice",
    ) == pytest.approx(0.0)

    # Setting only the unacquired complement to zero gives numerator == denominator.
    reconstruction[~acquired] = 0.0
    assert missing_kspace_nmse(
        reconstruction,
        full_reference,
        acquired,
        input_kind="slice",
    ) == pytest.approx(1.0)


def test_volume_evaluation_pools_errors_and_returns_one_record() -> None:
    reference = np.stack(
        (
            np.ones((8, 8), dtype=np.float64),
            np.full((8, 8), 2.0, dtype=np.float64),
        )
    )
    reconstruction = reference.copy()
    reconstruction[0] = 0.0

    record = evaluate_volume(
        reconstruction,
        reference,
        volume_id="volume-001",
        data_range=2.0,
    )

    # Pooled NMSE = 64 / (64 + 256), not the pseudo-replicated slice mean 0.5.
    assert record.nmse == pytest.approx(0.2)
    assert record.psnr == pytest.approx(10.0 * np.log10(4.0 / 0.5))
    assert record.ssim == pytest.approx(
        ssim(reconstruction, reference, input_kind="volume", data_range=2.0)
    )
    assert record.volume_id == "volume-001"
    assert record.n_slices == 2
    assert record.unit == "volume"
    assert "slice_index" not in record.to_dict()


def test_explicit_slice_components_must_aggregate_to_volume() -> None:
    reference = np.stack((np.ones((8, 8)), np.full((8, 8), 2.0)))
    reconstruction = reference.copy()
    reconstruction[0] = 0.0
    slices = [
        evaluate_slice_metrics(
            reconstruction[index],
            reference[index],
            volume_id="volume-002",
            slice_index=index,
            data_range=2.0,
        )
        for index in range(2)
    ]

    record = aggregate_slice_metrics(slices)
    assert record.unit == "volume"
    assert record.n_slices == 2
    assert record.nmse == pytest.approx(0.2)
    validate_volume_metric_records([record])

    with pytest.raises(ValueError, match="slice-level statistical input is forbidden"):
        validate_volume_metric_records(slices)  # type: ignore[arg-type]


def test_volume_missing_k_components_are_pooled() -> None:
    image_reference = np.ones((2, 8, 8), dtype=np.float32)
    image_reconstruction = image_reference.copy()
    full_kspace = np.ones((2, 8, 8), dtype=np.complex64)
    reconstructed_kspace = full_kspace.copy()
    acquired = np.zeros((8, 8), dtype=bool)
    acquired[:, :4] = True
    reconstructed_kspace[0, :, 4:] = 0.0

    record = evaluate_volume(
        image_reconstruction,
        image_reference,
        volume_id="volume-003",
        data_range=1.0,
        reconstructed_kspace=reconstructed_kspace,
        full_reference_kspace=full_kspace,
        acquired_mask=acquired,
    )

    assert record.missing_k_nmse == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("function", "kwargs", "match"),
    [
        (nmse, {"input_kind": "slice"}, "reference energy is zero"),
        (
            psnr,
            {"input_kind": "slice", "data_range": 0.0},
            "strictly positive",
        ),
        (nmse, {"input_kind": "volume"}, "must have shape"),
    ],
)
def test_metrics_reject_zero_denominator_range_and_ambiguous_shape(
    function: object,
    kwargs: dict[str, object],
    match: str,
) -> None:
    reconstruction = np.zeros((8, 8), dtype=np.float64)
    reference = np.zeros((8, 8), dtype=np.float64)
    with pytest.raises(ValueError, match=match):
        function(reconstruction, reference, **kwargs)  # type: ignore[operator]


def test_metrics_reject_nonfinite_shape_mismatch_and_empty_complement() -> None:
    reference = np.ones((8, 8), dtype=np.float64)
    nonfinite = reference.copy()
    nonfinite[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        nmse(nonfinite, reference, input_kind="slice")
    with pytest.raises(ValueError, match="same shape"):
        nmse(reference[:, :-1], reference, input_kind="slice")

    with pytest.raises(ValueError, match="complement is empty"):
        missing_kspace_nmse(
            reference.astype(np.complex64),
            reference.astype(np.complex64),
            np.ones_like(reference, dtype=bool),
            input_kind="slice",
        )

    zero_missing_reference = np.zeros((8, 8), dtype=np.complex64)
    acquired = np.zeros((8, 8), dtype=bool)
    with pytest.raises(ValueError, match=r"reference energy.*zero"):
        missing_kspace_nmse(
            zero_missing_reference,
            zero_missing_reference,
            acquired,
            input_kind="slice",
        )
