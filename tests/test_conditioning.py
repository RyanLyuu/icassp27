"""Unit tests for sampling-operator conditioning components."""

from __future__ import annotations

import pytest
import torch

from safetta_mri.conditioning import (
    BoundedFiLM,
    SamplingOperatorEncoder,
    bounded_film,
)


def _three_masks(width: int = 64) -> torch.Tensor:
    masks = torch.zeros(3, width)
    masks[0, ::4] = 1.0
    masks[1, 1::4] = 1.0
    masks[2, ::8] = 1.0
    center = width // 2
    masks[:, center - 3 : center + 3] = 1.0
    return masks


def test_encoder_returns_finite_batched_latents() -> None:
    torch.manual_seed(7)
    encoder = SamplingOperatorEncoder()
    output = encoder(
        _three_masks(),
        effective_acceleration=torch.tensor([3.4, 3.4, 5.8]),
        acs_fraction=torch.tensor([0.09375, 0.09375, 0.09375]),
    )

    assert output.shape == (3, 32)
    assert torch.isfinite(output).all()


def test_encoder_supports_unbatched_and_multiple_leading_axes() -> None:
    encoder = SamplingOperatorEncoder(latent_dim=12, hidden_channels=8)
    single = encoder(_three_masks()[0], 4.0, 0.08)
    volume_masks = _three_masks()[:2, None, :].expand(2, 3, -1).clone()
    volumes = encoder(
        volume_masks,
        # Prefix-shaped metadata are broadcast across the slice axis.
        effective_acceleration=torch.tensor([4.0, 6.0]),
        acs_fraction=torch.tensor([[0.08], [0.06]]),
    )

    assert single.shape == (12,)
    assert volumes.shape == (2, 3, 12)


def test_encoder_parameters_and_metadata_receive_gradients() -> None:
    torch.manual_seed(11)
    encoder = SamplingOperatorEncoder(latent_dim=16, hidden_channels=10)
    acceleration = torch.tensor([3.8, 5.7, 7.5], requires_grad=True)
    output = encoder(_three_masks(), acceleration, 0.08)

    output.square().mean().backward()

    gradients = [parameter.grad for parameter in encoder.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients if gradient is not None)
    assert acceleration.grad is not None
    assert torch.isfinite(acceleration.grad).all()
    assert torch.count_nonzero(acceleration.grad) > 0


def test_mask_pattern_and_operator_metadata_change_the_latent() -> None:
    torch.manual_seed(19)
    encoder = SamplingOperatorEncoder().eval()
    masks = _three_masks()

    pattern_latents = encoder(masks[:2], 4.0, 0.08)
    metadata_latents = encoder(
        masks[0].expand(2, -1),
        effective_acceleration=torch.tensor([4.0, 8.0]),
        acs_fraction=torch.tensor([0.08, 0.04]),
    )

    assert not torch.allclose(pattern_latents[0], pattern_latents[1])
    assert not torch.allclose(metadata_latents[0], metadata_latents[1])


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (torch.tensor(1.0), "shape"),
        (torch.ones(1), "width"),
        (torch.tensor([0.0, float("nan"), 1.0]), "finite"),
        (torch.tensor([0.0, 0.5, 1.0]), "binary"),
    ],
)
def test_encoder_rejects_invalid_masks(mask: torch.Tensor, message: str) -> None:
    encoder = SamplingOperatorEncoder()
    with pytest.raises(ValueError, match=message):
        encoder(mask, 4.0, 0.08)


@pytest.mark.parametrize(
    ("acceleration", "acs_fraction", "message"),
    [
        (0.9, 0.08, "at least one"),
        (float("nan"), 0.08, "finite"),
        (4.0, -0.01, "closed interval"),
        (4.0, 1.01, "closed interval"),
        (4.0, float("inf"), "finite"),
    ],
)
def test_encoder_rejects_invalid_metadata(
    acceleration: float,
    acs_fraction: float,
    message: str,
) -> None:
    encoder = SamplingOperatorEncoder()
    with pytest.raises(ValueError, match=message):
        encoder(_three_masks()[0], acceleration, acs_fraction)


def test_encoder_rejects_non_broadcastable_metadata() -> None:
    encoder = SamplingOperatorEncoder()
    with pytest.raises(ValueError, match="not broadcastable"):
        encoder(_three_masks(), torch.ones(2, 2), 0.08)


def test_bounded_film_is_identity_at_initialization() -> None:
    torch.manual_seed(23)
    film = BoundedFiLM(latent_dim=32, num_features=8)
    features = torch.randn(4, 8, 12, 10)
    latent = torch.randn(4, 32)

    output = film(features, latent)

    torch.testing.assert_close(output, features, rtol=0.0, atol=0.0)


def test_bounded_film_has_trainable_identity_friendly_affine() -> None:
    film = BoundedFiLM(latent_dim=6, num_features=3)
    features = torch.randn(2, 3, 4, 4, requires_grad=True)
    latent = torch.randn(2, 6)

    film(features, latent).sum().backward()

    assert features.grad is not None
    assert film.to_gamma_beta.weight.grad is not None
    assert torch.count_nonzero(film.to_gamma_beta.weight.grad) > 0
    assert film.to_gamma_beta.bias.grad is not None
    assert torch.count_nonzero(film.to_gamma_beta.bias.grad) > 0


def test_bounded_film_matches_the_specified_equation() -> None:
    features = torch.tensor([[[2.0]], [[-1.0]]])
    gamma = torch.tensor([[[0.5]], [[-0.5]]])
    beta = torch.tensor([[[0.25]], [[0.75]]])
    expected = (1.0 + 0.1 * torch.tanh(gamma)) * features + 0.1 * torch.tanh(beta)

    torch.testing.assert_close(bounded_film(features, gamma, beta), expected)


def test_bounded_film_validates_channel_and_latent_shapes() -> None:
    film = BoundedFiLM(latent_dim=5, num_features=3)
    with pytest.raises(ValueError, match="channels"):
        film(torch.randn(2, 4, 6, 6), torch.randn(2, 5))
    with pytest.raises(ValueError, match="latent must have shape"):
        film(torch.randn(2, 3, 6, 6), torch.randn(1, 5))
