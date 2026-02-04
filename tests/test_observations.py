"""Unit tests for SyntheticObservationGenerator."""

import torch

from data.synthetic_observations import ObservationConfig, SyntheticObservationGenerator


def test_shapes_and_dtypes() -> None:
    x_t = torch.randn(8, 9, 2)
    gen = SyntheticObservationGenerator()
    x_obs, mask = gen(x_t)

    assert x_obs.shape == x_t.shape
    assert mask.shape == (8, 9, 2)
    assert x_obs.dtype == torch.float32
    assert mask.dtype == torch.bool


def test_point_sampling_count() -> None:
    x_t = torch.zeros(4, 4, 2)
    config = ObservationConfig(num_points=5, p_point=1.0, p_block=0.0)
    gen = SyntheticObservationGenerator(config)
    _x_obs, mask = gen(x_t)

    # Each channel has num_points observed locations.
    assert int(mask.sum().item()) == 5 * 2


def test_block_masking_count() -> None:
    h, w = 5, 6
    x_t = torch.ones(h, w, 2)
    config = ObservationConfig(num_points=0, p_point=0.0, p_block=1.0, block_size=(2, 3))
    gen = SyntheticObservationGenerator(config)
    _x_obs, mask = gen(x_t)

    # Assumes a single block with no overlap/clipping.
    expected_ones = (h * w - (2 * 3)) * 2
    assert int(mask.sum().item()) == expected_ones


def test_observed_equals_masked_input() -> None:
    torch.manual_seed(0)
    x_t = torch.randn(6, 7, 2)
    config = ObservationConfig(num_points=10, p_point=1.0, p_block=1.0, block_size=(2, 2))
    gen = SyntheticObservationGenerator(config)
    x_obs, mask = gen(x_t)

    assert torch.allclose(x_obs, x_t * mask.to(x_t.dtype))


def test_no_masking_when_probs_zero() -> None:
    x_t = torch.randn(3, 4, 2)
    config = ObservationConfig(p_point=0.0, p_block=0.0)
    gen = SyntheticObservationGenerator(config)
    x_obs, mask = gen(x_t)

    assert mask.all()
    assert torch.allclose(x_obs, x_t)


def test_noise_applied_only_on_observed() -> None:
    torch.manual_seed(0)
    x_t = torch.ones(4, 4, 2)
    config = ObservationConfig(num_points=4, p_point=1.0, p_block=0.0, noise_std=0.1)
    gen = SyntheticObservationGenerator(config)
    x_obs, mask = gen(x_t)

    mask_f = mask.to(x_t.dtype)
    # Unobserved pixels should be zero after masking, not noisy.
    assert torch.allclose(x_obs * (1 - mask_f), torch.zeros_like(x_obs))
    # Observed pixels should differ from original in at least one location.
    assert torch.any((x_obs - x_t) * mask_f != 0)
