from __future__ import annotations

import pytest
import torch

from measure_before_adapt_mri.operators import multi_coil_forward
from measure_before_adapt_mri.pre_adaptation import extract_pre_adaptation_features
from measure_before_adapt_mri.synthetic import generate_complex_phantom, generate_sensitivity_maps


def _inputs() -> dict[str, object]:
    image = generate_complex_phantom(16, 16).unsqueeze(0)
    sensitivity = generate_sensitivity_maps(2, 16, 16).unsqueeze(0)
    acquired_mask = torch.ones(16, dtype=torch.bool)
    probe_mask = torch.zeros(16, dtype=torch.bool)
    probe_mask[[1, 5, 10, 14]] = True
    input_mask = acquired_mask & ~probe_mask
    acquired_kspace = multi_coil_forward(image, sensitivity, acquired_mask)
    return {
        "acquired_kspace": acquired_kspace,
        "initial_reconstruction": image,
        "probe_reconstruction": 0.8 * image,
        "sensitivity_maps": sensitivity,
        "acquired_mask": acquired_mask,
        "reconstruction_input_mask": input_mask,
        "probe_mask": probe_mask,
        "effective_acceleration": 1.0,
        "acs_fraction": 0.25,
    }


def test_features_are_strictly_pre_adaptation_and_measurement_grounded() -> None:
    features = extract_pre_adaptation_features(**_inputs())  # type: ignore[arg-type]
    assert features["probe_relative_l2"] > 0.0
    assert any(name.startswith("acq_") for name in features)
    assert any(name.startswith("image_") for name in features)
    assert any(name.startswith("probe_") for name in features)
    assert not any(
        forbidden in name for name in features for forbidden in ("target", "adapted", "tta_")
    )


def test_probe_must_be_hidden_from_probe_reconstruction_input() -> None:
    values = _inputs()
    values["reconstruction_input_mask"] = values["acquired_mask"]
    with pytest.raises(ValueError, match="disjoint"):
        extract_pre_adaptation_features(**values)  # type: ignore[arg-type]
