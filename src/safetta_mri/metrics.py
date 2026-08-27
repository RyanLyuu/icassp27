"""Offline MRI image and missing-k-space metrics with volume-level aggregation.

Image metrics operate on either one explicitly labelled ``(H, W)`` slice or one
explicitly labelled ``(S, H, W)`` volume. Complex images are compared by magnitude by
default. The statistical unit returned by :func:`evaluate_volume` is always one volume;
slices are nested components and are never emitted as independent observations.

``missing_kspace_nmse`` compares reconstructed k-space against a *fully sampled*
reference only on the complement of the acquired mask. It is therefore an offline
evaluation metric and must not enter adaptation, checkpoint selection, or model input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from skimage.metrics import structural_similarity
from torch import Tensor

__all__ = [
    "SliceMetricComponents",
    "VolumeMetricRecord",
    "aggregate_slice_metrics",
    "evaluate_slice_metrics",
    "evaluate_volume",
    "missing_k_nmse",
    "missing_kspace_nmse",
    "nmse",
    "psnr",
    "ssim",
    "validate_volume_metric_records",
]

Array = NDArray[np.generic] | Tensor
InputKind = Literal["slice", "volume"]
ComplexMode = Literal["magnitude", "real"]


@dataclass(frozen=True, slots=True)
class SliceMetricComponents:
    """Additive components for one slice nested within a volume.

    This is deliberately not a statistical result. Pass a complete sequence of these
    components to :func:`aggregate_slice_metrics` before inference or tabulation.
    """

    volume_id: str
    slice_index: int
    spatial_shape: tuple[int, int]
    data_range: float
    squared_error: float
    reference_energy: float
    pixel_count: int
    ssim: float
    missing_k_squared_error: float | None = None
    missing_k_reference_energy: float | None = None
    missing_k_sample_count: int | None = None
    unit: str = field(default="slice_component", init=False)


@dataclass(frozen=True, slots=True)
class VolumeMetricRecord:
    """One offline metric record for one independent MRI volume."""

    volume_id: str
    n_slices: int
    data_range: float
    nmse: float
    psnr: float
    ssim: float
    missing_k_nmse: float | None = None
    unit: str = field(default="volume", init=False)

    def to_dict(self) -> dict[str, str | int | float | None]:
        """Return a JSON/CSV-friendly record that preserves the analysis unit."""

        return asdict(self)


def _as_numpy(
    array: Array,
    name: str,
    *,
    allow_bool: bool = False,
) -> NDArray[np.generic]:
    if isinstance(array, Tensor):
        detached = array.detach().resolve_conj().resolve_neg().cpu()
        # NumPy has no native bfloat16 representation.
        if detached.dtype == torch.bfloat16:
            detached = detached.float()
        result = detached.numpy()
    elif isinstance(array, np.ndarray):
        result = array
    else:
        raise TypeError(f"{name} must be a numpy.ndarray or torch.Tensor")

    if result.size == 0:
        raise ValueError(f"{name} must not be empty")
    if (result.dtype == np.bool_ and not allow_bool) or not (
        np.issubdtype(result.dtype, np.number)
        or np.issubdtype(result.dtype, np.complexfloating)
        or (allow_bool and result.dtype == np.bool_)
    ):
        raise TypeError(f"{name} must contain real or complex numeric values")
    if not bool(np.all(np.isfinite(result))):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _validate_kind(input_kind: InputKind) -> None:
    if input_kind not in ("slice", "volume"):
        raise ValueError("input_kind must be explicitly 'slice' or 'volume'")


def _validate_data_range(data_range: float) -> float:
    if isinstance(data_range, bool) or not np.isscalar(data_range):
        raise TypeError("data_range must be a finite positive scalar")
    value = float(data_range)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("data_range must be finite and strictly positive")
    return value


def _image_pair(
    reconstruction: Array,
    reference: Array,
    *,
    input_kind: InputKind,
    complex_mode: ComplexMode,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    _validate_kind(input_kind)
    if complex_mode not in ("magnitude", "real"):
        raise ValueError("complex_mode must be 'magnitude' or 'real'")

    prediction = _as_numpy(reconstruction, "reconstruction")
    target = _as_numpy(reference, "reference")
    if prediction.shape != target.shape:
        raise ValueError(
            "reconstruction and reference must have exactly the same shape; "
            f"got {prediction.shape} and {target.shape}"
        )

    expected_ndim = 2 if input_kind == "slice" else 3
    if prediction.ndim != expected_ndim:
        expected = "(H, W)" if input_kind == "slice" else "(S, H, W)"
        raise ValueError(
            f"{input_kind} image input must have shape {expected}; got {prediction.shape}"
        )
    if any(length <= 0 for length in prediction.shape):
        raise ValueError("image dimensions must all be non-empty")

    transform = np.abs if complex_mode == "magnitude" else np.real
    prediction_real = np.asarray(transform(prediction), dtype=np.float64)
    target_real = np.asarray(transform(target), dtype=np.float64)
    # Conversion to float64 can expose overflow that was not present in a lower-precision
    # representation's finite check.
    if not np.all(np.isfinite(prediction_real)) or not np.all(np.isfinite(target_real)):
        raise ValueError("processed reconstruction and reference must remain finite")
    return prediction_real, target_real


def _squared_error_components(
    prediction: NDArray[np.float64], target: NDArray[np.float64]
) -> tuple[float, float, int]:
    difference = prediction - target
    squared_error = float(np.sum(np.square(difference), dtype=np.float64))
    reference_energy = float(np.sum(np.square(target), dtype=np.float64))
    if not np.isfinite(squared_error) or not np.isfinite(reference_energy):
        raise ValueError("squared-error components overflowed; rescale the image values")
    return squared_error, reference_energy, int(target.size)


def nmse(
    reconstruction: Array,
    reference: Array,
    *,
    input_kind: InputKind,
    complex_mode: ComplexMode = "magnitude",
) -> float:
    """Return global normalized mean-squared error for one slice or volume.

    The definition is ``sum((|x_hat|-|x|)^2) / sum(|x|^2)`` under the default
    magnitude comparison. A zero-energy reference is undefined and raises an error.
    """

    prediction, target = _image_pair(
        reconstruction,
        reference,
        input_kind=input_kind,
        complex_mode=complex_mode,
    )
    numerator, denominator, _ = _squared_error_components(prediction, target)
    if denominator <= 0.0:
        raise ValueError("NMSE is undefined because reference energy is zero")
    value = numerator / denominator
    if not np.isfinite(value):
        raise ValueError("NMSE is not finite")
    return float(value)


def psnr(
    reconstruction: Array,
    reference: Array,
    *,
    data_range: float,
    input_kind: InputKind,
    complex_mode: ComplexMode = "magnitude",
) -> float:
    """Return PSNR in dB using the caller-specified ``data_range``.

    For a volume, MSE is computed over all voxels. An exact reconstruction has the
    conventional value ``+inf``; all non-perfect outputs are required to be finite.
    """

    scale = _validate_data_range(data_range)
    prediction, target = _image_pair(
        reconstruction,
        reference,
        input_kind=input_kind,
        complex_mode=complex_mode,
    )
    squared_error, _, pixel_count = _squared_error_components(prediction, target)
    if squared_error == 0.0:
        return float("inf")
    mse = squared_error / pixel_count
    value = 20.0 * np.log10(scale) - 10.0 * np.log10(mse)
    if not np.isfinite(value):
        raise ValueError("PSNR is not finite; check image scaling and data_range")
    return float(value)


def _ssim_slice(
    prediction: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    data_range: float,
    win_size: int | None,
) -> float:
    minimum_spatial_size = min(target.shape[-2:])
    if minimum_spatial_size < 3:
        raise ValueError("SSIM requires both spatial dimensions to be at least 3")

    if win_size is None:
        window = min(7, minimum_spatial_size)
        if window % 2 == 0:
            window -= 1
    else:
        if isinstance(win_size, bool) or not isinstance(win_size, int):
            raise TypeError("win_size must be an odd integer or None")
        window = win_size
    if window < 3 or window % 2 == 0 or window > minimum_spatial_size:
        raise ValueError(
            "win_size must be an odd integer of at least 3 no larger than either spatial axis"
        )

    value = float(
        structural_similarity(
            target,
            prediction,
            data_range=data_range,
            win_size=window,
            channel_axis=None,
        )
    )
    if not np.isfinite(value):
        raise ValueError("SSIM is not finite")
    return value


def ssim(
    reconstruction: Array,
    reference: Array,
    *,
    data_range: float,
    input_kind: InputKind,
    complex_mode: ComplexMode = "magnitude",
    win_size: int | None = None,
) -> float:
    """Return SSIM for one slice or the unweighted mean SSIM within one volume.

    ``data_range`` is mandatory and is never inferred from the test reference. For a
    volume, scikit-image SSIM is computed separately on every 2-D slice and averaged
    within that volume; the resulting scalar remains one volume-level observation.
    """

    scale = _validate_data_range(data_range)
    prediction, target = _image_pair(
        reconstruction,
        reference,
        input_kind=input_kind,
        complex_mode=complex_mode,
    )
    if input_kind == "slice":
        return _ssim_slice(prediction, target, data_range=scale, win_size=win_size)

    values = [
        _ssim_slice(prediction[index], target[index], data_range=scale, win_size=win_size)
        for index in range(target.shape[0])
    ]
    return float(np.mean(values, dtype=np.float64))


def _kspace_pair_and_complement(
    reconstructed_kspace: Array,
    full_reference_kspace: Array,
    acquired_mask: Array,
    *,
    input_kind: InputKind,
    multi_coil: bool,
) -> tuple[NDArray[np.generic], NDArray[np.generic], NDArray[np.bool_]]:
    _validate_kind(input_kind)
    if not isinstance(multi_coil, bool):
        raise TypeError("multi_coil must be Boolean")

    prediction = _as_numpy(reconstructed_kspace, "reconstructed_kspace")
    target = _as_numpy(full_reference_kspace, "full_reference_kspace")
    if prediction.shape != target.shape:
        raise ValueError(
            "reconstructed_kspace and full_reference_kspace must have exactly the same "
            f"shape; got {prediction.shape} and {target.shape}"
        )

    expected_ndim = 2 + int(input_kind == "volume") + int(multi_coil)
    if prediction.ndim != expected_ndim:
        layouts = {
            ("slice", False): "(H, W)",
            ("slice", True): "(C, H, W)",
            ("volume", False): "(S, H, W)",
            ("volume", True): "(S, C, H, W)",
        }
        raise ValueError(
            f"{input_kind} k-space with multi_coil={multi_coil} must have shape "
            f"{layouts[(input_kind, multi_coil)]}; got {prediction.shape}"
        )

    mask = _as_numpy(acquired_mask, "acquired_mask", allow_bool=True)
    if np.iscomplexobj(mask):
        raise TypeError("acquired_mask must be Boolean or real binary")
    if not bool(np.all((mask == 0) | (mask == 1))):
        raise ValueError("acquired_mask must be binary and contain only zeros and ones")
    mask_bool = np.asarray(mask, dtype=np.bool_)

    # Preserve the meaning of image-aligned volume masks by inserting a singleton coil
    # dimension before broadcasting to (S, C, H, W).
    if multi_coil:
        image_aligned_shape = (
            prediction.shape[-2:]
            if input_kind == "slice"
            else (prediction.shape[0], *prediction.shape[-2:])
        )
        if mask_bool.shape == image_aligned_shape:
            mask_bool = np.expand_dims(mask_bool, axis=-3)

    # A per-volume/slice phase-encode line mask can be represented by (S, W).
    if input_kind == "volume" and mask_bool.shape == (prediction.shape[0], prediction.shape[-1]):
        insertions = 2 if multi_coil else 1
        for _ in range(insertions):
            mask_bool = np.expand_dims(mask_bool, axis=-2)

    try:
        acquired = np.broadcast_to(mask_bool, prediction.shape)
    except ValueError as exc:
        raise ValueError(
            f"acquired_mask shape {mask.shape} is not broadcastable to k-space shape "
            f"{prediction.shape}"
        ) from exc

    complement = np.asarray(~acquired, dtype=np.bool_)
    if not bool(np.any(complement)):
        raise ValueError("missing-k NMSE is undefined because the acquired complement is empty")
    return prediction, target, complement


def _missing_k_components(
    prediction: NDArray[np.generic],
    target: NDArray[np.generic],
    complement: NDArray[np.bool_],
) -> tuple[float, float, int]:
    residual = prediction[complement] - target[complement]
    selected_target = target[complement]
    squared_error = float(np.sum(np.square(np.abs(residual)), dtype=np.float64))
    reference_energy = float(np.sum(np.square(np.abs(selected_target)), dtype=np.float64))
    if not np.isfinite(squared_error) or not np.isfinite(reference_energy):
        raise ValueError("missing-k squared-error components overflowed")
    return squared_error, reference_energy, int(np.count_nonzero(complement))


def missing_kspace_nmse(
    reconstructed_kspace: Array,
    full_reference_kspace: Array,
    acquired_mask: Array,
    *,
    input_kind: InputKind,
    multi_coil: bool = False,
) -> float:
    """Return complex NMSE only on the full reference's acquired complement.

    ``acquired_mask == 1`` identifies measurements available to reconstruction. Those
    entries are excluded, including when the reconstructed values differ. The denominator
    is full-reference energy on ``acquired_mask == 0`` and must be non-zero.
    """

    prediction, target, complement = _kspace_pair_and_complement(
        reconstructed_kspace,
        full_reference_kspace,
        acquired_mask,
        input_kind=input_kind,
        multi_coil=multi_coil,
    )
    numerator, denominator, _ = _missing_k_components(prediction, target, complement)
    if denominator <= 0.0:
        raise ValueError(
            "missing-k NMSE is undefined because full-reference energy on the acquired "
            "complement is zero"
        )
    value = numerator / denominator
    if not np.isfinite(value):
        raise ValueError("missing-k NMSE is not finite")
    return float(value)


def missing_k_nmse(
    reconstructed_kspace: Array,
    full_reference_kspace: Array,
    acquired_mask: Array,
    *,
    input_kind: InputKind,
    multi_coil: bool = False,
) -> float:
    """Alias for :func:`missing_kspace_nmse` using the manuscript's metric name."""

    return missing_kspace_nmse(
        reconstructed_kspace,
        full_reference_kspace,
        acquired_mask,
        input_kind=input_kind,
        multi_coil=multi_coil,
    )


def evaluate_slice_metrics(
    reconstruction: Array,
    reference: Array,
    *,
    volume_id: str,
    slice_index: int,
    data_range: float,
    complex_mode: ComplexMode = "magnitude",
    win_size: int | None = None,
    reconstructed_kspace: Array | None = None,
    full_reference_kspace: Array | None = None,
    acquired_mask: Array | None = None,
    multi_coil_kspace: bool = False,
) -> SliceMetricComponents:
    """Compute nested components for one slice; aggregate them before analysis."""

    if not isinstance(volume_id, str) or not volume_id.strip():
        raise ValueError("volume_id must be a non-empty string")
    if isinstance(slice_index, bool) or not isinstance(slice_index, int) or slice_index < 0:
        raise ValueError("slice_index must be a non-negative integer")
    scale = _validate_data_range(data_range)
    prediction, target = _image_pair(
        reconstruction,
        reference,
        input_kind="slice",
        complex_mode=complex_mode,
    )
    squared_error, reference_energy, pixel_count = _squared_error_components(prediction, target)
    slice_ssim = _ssim_slice(
        prediction,
        target,
        data_range=scale,
        win_size=win_size,
    )

    optional_kspace = (reconstructed_kspace, full_reference_kspace, acquired_mask)
    if any(value is not None for value in optional_kspace) and not all(
        value is not None for value in optional_kspace
    ):
        raise ValueError(
            "reconstructed_kspace, full_reference_kspace, and acquired_mask must be "
            "provided together"
        )
    missing_components: tuple[float | None, float | None, int | None] = (None, None, None)
    if reconstructed_kspace is not None:
        k_prediction, k_target, complement = _kspace_pair_and_complement(
            reconstructed_kspace,
            full_reference_kspace,  # type: ignore[arg-type]
            acquired_mask,  # type: ignore[arg-type]
            input_kind="slice",
            multi_coil=multi_coil_kspace,
        )
        missing_components = _missing_k_components(k_prediction, k_target, complement)

    return SliceMetricComponents(
        volume_id=volume_id.strip(),
        slice_index=slice_index,
        spatial_shape=(int(target.shape[-2]), int(target.shape[-1])),
        data_range=scale,
        squared_error=squared_error,
        reference_energy=reference_energy,
        pixel_count=pixel_count,
        ssim=slice_ssim,
        missing_k_squared_error=missing_components[0],
        missing_k_reference_energy=missing_components[1],
        missing_k_sample_count=missing_components[2],
    )


def aggregate_slice_metrics(
    slices: Sequence[SliceMetricComponents],
    *,
    volume_id: str | None = None,
) -> VolumeMetricRecord:
    """Aggregate nested slice components into exactly one volume metric record.

    NMSE and PSNR use pooled sums rather than a mean of per-slice ratios. SSIM is the
    explicitly defined unweighted within-volume mean. Missing-k NMSE likewise pools the
    complex squared-error numerator and full-reference denominator over slices.
    """

    if not isinstance(slices, Sequence) or isinstance(slices, (str, bytes)):
        raise TypeError("slices must be a sequence of SliceMetricComponents")
    if not slices:
        raise ValueError("at least one slice component is required")
    if any(not isinstance(record, SliceMetricComponents) for record in slices):
        raise TypeError("every item must be a SliceMetricComponents record")

    first = slices[0]
    if volume_id is not None and (not isinstance(volume_id, str) or not volume_id.strip()):
        raise ValueError("volume_id must be a non-empty string")
    if not isinstance(first.volume_id, str) or not first.volume_id.strip():
        raise ValueError("volume_id must be a non-empty string")
    resolved_id = first.volume_id.strip() if volume_id is None else volume_id.strip()
    if any(record.volume_id != resolved_id for record in slices):
        raise ValueError("all slice components must belong to the same requested volume_id")
    if len({record.slice_index for record in slices}) != len(slices):
        raise ValueError("slice_index values must be unique within a volume")
    if any(record.spatial_shape != first.spatial_shape for record in slices):
        raise ValueError("all slices in a volume must have the same spatial shape")
    if any(record.data_range != first.data_range for record in slices):
        raise ValueError("all slices in a volume must use the same data_range")

    scalar_fields = ("squared_error", "reference_energy", "data_range", "ssim")
    for record in slices:
        for name in scalar_fields:
            value = float(getattr(record, name))
            if not np.isfinite(value):
                raise ValueError(f"slice {record.slice_index} has non-finite {name}")
        if record.squared_error < 0.0 or record.reference_energy < 0.0:
            raise ValueError("squared-error and reference-energy components must be nonnegative")
        if record.pixel_count != int(np.prod(record.spatial_shape, dtype=np.int64)):
            raise ValueError("pixel_count must equal the slice spatial size")

    squared_error = float(sum(record.squared_error for record in slices))
    reference_energy = float(sum(record.reference_energy for record in slices))
    pixel_count = int(sum(record.pixel_count for record in slices))
    if reference_energy <= 0.0:
        raise ValueError("volume NMSE is undefined because pooled reference energy is zero")
    volume_nmse = squared_error / reference_energy
    volume_psnr = (
        float("inf")
        if squared_error == 0.0
        else float(20.0 * np.log10(first.data_range) - 10.0 * np.log10(squared_error / pixel_count))
    )
    volume_ssim = float(np.mean([record.ssim for record in slices], dtype=np.float64))

    optional_missing_fields = (
        "missing_k_squared_error",
        "missing_k_reference_energy",
        "missing_k_sample_count",
    )
    for record in slices:
        present = [getattr(record, name) is not None for name in optional_missing_fields]
        if any(present) and not all(present):
            raise ValueError("each missing-k component record must be complete")
    missing_flags = [record.missing_k_squared_error is not None for record in slices]
    if any(missing_flags) and not all(missing_flags):
        raise ValueError("missing-k components must be present for every slice or for none")
    volume_missing_k_nmse: float | None = None
    if all(missing_flags):
        for record in slices:
            values = (
                record.missing_k_squared_error,
                record.missing_k_reference_energy,
                record.missing_k_sample_count,
            )
            if any(value is None for value in values):  # pragma: no cover - guarded above
                raise ValueError("each missing-k component record must be complete")
            sample_count = record.missing_k_sample_count
            if (
                not np.isfinite(float(record.missing_k_squared_error))
                or not np.isfinite(float(record.missing_k_reference_energy))
                or float(record.missing_k_squared_error) < 0.0
                or float(record.missing_k_reference_energy) < 0.0
                or isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count < 0
            ):
                raise ValueError("missing-k components must be finite and valid")
        missing_error = float(sum(float(record.missing_k_squared_error) for record in slices))
        missing_energy = float(sum(float(record.missing_k_reference_energy) for record in slices))
        missing_count = int(sum(int(record.missing_k_sample_count) for record in slices))
        if missing_count <= 0:
            raise ValueError("volume missing-k NMSE requires at least one complement sample")
        if missing_energy <= 0.0:
            raise ValueError(
                "volume missing-k NMSE is undefined because pooled complement reference "
                "energy is zero"
            )
        volume_missing_k_nmse = missing_error / missing_energy

    outputs = (volume_nmse, volume_ssim)
    if not all(np.isfinite(value) for value in outputs):
        raise ValueError("aggregated volume metrics must be finite")
    if not (np.isfinite(volume_psnr) or np.isposinf(volume_psnr)):
        raise ValueError("aggregated volume PSNR is invalid")

    return VolumeMetricRecord(
        volume_id=resolved_id,
        n_slices=len(slices),
        data_range=first.data_range,
        nmse=float(volume_nmse),
        psnr=volume_psnr,
        ssim=volume_ssim,
        missing_k_nmse=(None if volume_missing_k_nmse is None else float(volume_missing_k_nmse)),
    )


def evaluate_volume(
    reconstruction: Array,
    reference: Array,
    *,
    volume_id: str,
    data_range: float,
    complex_mode: ComplexMode = "magnitude",
    win_size: int | None = None,
    reconstructed_kspace: Array | None = None,
    full_reference_kspace: Array | None = None,
    acquired_mask: Array | None = None,
    multi_coil_kspace: bool = False,
) -> VolumeMetricRecord:
    """Evaluate one ``(S, H, W)`` image volume and return one volume record."""

    if not isinstance(volume_id, str) or not volume_id.strip():
        raise ValueError("volume_id must be a non-empty string")
    scale = _validate_data_range(data_range)
    prediction, target = _image_pair(
        reconstruction,
        reference,
        input_kind="volume",
        complex_mode=complex_mode,
    )
    optional_kspace = (reconstructed_kspace, full_reference_kspace, acquired_mask)
    if any(value is not None for value in optional_kspace) and not all(
        value is not None for value in optional_kspace
    ):
        raise ValueError(
            "reconstructed_kspace, full_reference_kspace, and acquired_mask must be "
            "provided together"
        )

    k_prediction: NDArray[np.generic] | None = None
    k_target: NDArray[np.generic] | None = None
    complement: NDArray[np.bool_] | None = None
    if reconstructed_kspace is not None:
        k_prediction, k_target, complement = _kspace_pair_and_complement(
            reconstructed_kspace,
            full_reference_kspace,  # type: ignore[arg-type]
            acquired_mask,  # type: ignore[arg-type]
            input_kind="volume",
            multi_coil=multi_coil_kspace,
        )
        if k_prediction.shape[0] != prediction.shape[0]:
            raise ValueError("image and k-space volumes must contain the same number of slices")

    components: list[SliceMetricComponents] = []
    for index in range(target.shape[0]):
        squared_error, reference_energy, pixel_count = _squared_error_components(
            prediction[index], target[index]
        )
        slice_ssim = _ssim_slice(
            prediction[index],
            target[index],
            data_range=scale,
            win_size=win_size,
        )
        missing_components: tuple[float | None, float | None, int | None] = (None, None, None)
        if k_prediction is not None and k_target is not None and complement is not None:
            missing_components = _missing_k_components(
                k_prediction[index],
                k_target[index],
                complement[index],
            )
        components.append(
            SliceMetricComponents(
                volume_id=volume_id.strip() if isinstance(volume_id, str) else "",
                slice_index=index,
                spatial_shape=(int(target.shape[-2]), int(target.shape[-1])),
                data_range=scale,
                squared_error=squared_error,
                reference_energy=reference_energy,
                pixel_count=pixel_count,
                ssim=slice_ssim,
                missing_k_squared_error=missing_components[0],
                missing_k_reference_energy=missing_components[1],
                missing_k_sample_count=missing_components[2],
            )
        )
    return aggregate_slice_metrics(components, volume_id=volume_id)


def validate_volume_metric_records(
    records: Sequence[VolumeMetricRecord],
) -> None:
    """Reject slice-level pseudo-replication before records enter statistics."""

    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of VolumeMetricRecord values")
    if not records:
        raise ValueError("at least one volume metric record is required")
    for record in records:
        if isinstance(record, SliceMetricComponents):
            raise ValueError(
                "slice-level statistical input is forbidden; aggregate slices into one "
                "VolumeMetricRecord per volume"
            )
        if not isinstance(record, VolumeMetricRecord):
            raise TypeError("every statistical input must be a VolumeMetricRecord")
        if record.unit != "volume" or not record.volume_id.strip() or record.n_slices <= 0:
            raise ValueError("every record must identify one valid volume")
        finite_values = (record.data_range, record.nmse, record.ssim)
        if not all(np.isfinite(value) for value in finite_values):
            raise ValueError("volume data_range, NMSE, and SSIM must be finite")
        if record.data_range <= 0.0 or record.nmse < 0.0:
            raise ValueError("volume data_range must be positive and NMSE nonnegative")
        if not (np.isfinite(record.psnr) or np.isposinf(record.psnr)):
            raise ValueError("volume PSNR must be finite or positive infinity")
        if record.missing_k_nmse is not None and (
            not np.isfinite(record.missing_k_nmse) or record.missing_k_nmse < 0.0
        ):
            raise ValueError("volume missing-k NMSE must be finite and nonnegative")
