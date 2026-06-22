"""Behavior checks for the synthetic data generator."""

import numpy as np

from src.data import make_batch, make_pair


def test_pair_shapes_and_range():
    rng = np.random.default_rng(123)
    before, after, mask = make_pair(rng, size=32, blob_radius=3)
    for arr in (before, after, mask):
        assert arr.shape == (32, 32)
        assert arr.dtype == np.float32
    assert before.min() >= 0.0 and before.max() <= 1.0
    assert after.min() >= 0.0 and after.max() <= 1.0
    assert set(np.unique(mask)).issubset({0.0, 1.0})


def test_change_lives_inside_the_mask():
    # The after image should differ from before mostly where the mask is.
    rng = np.random.default_rng(7)
    before, after, mask = make_pair(
        rng, size=32, blob_radius=4, blob_intensity=0.9, noise=0.0
    )
    diff = np.abs(after - before)
    inside = diff[mask > 0.5].mean()
    outside = diff[mask <= 0.5].mean()
    # The planted change is far stronger than anything outside it.
    assert inside > 0.3
    assert outside < 0.05
    assert inside > 10 * (outside + 1e-6)


def test_mask_is_nonempty_but_small():
    rng = np.random.default_rng(0)
    _, _, mask = make_pair(rng, size=32, blob_radius=3)
    frac = mask.mean()
    assert frac > 0.0
    assert frac < 0.2  # a localized blob, not the whole tile


def test_batch_shapes_and_determinism():
    b1, a1, m1 = make_batch(5, size=24, seed=42)
    b2, a2, m2 = make_batch(5, size=24, seed=42)
    assert b1.shape == (5, 1, 24, 24)
    assert a1.shape == (5, 1, 24, 24)
    assert m1.shape == (5, 1, 24, 24)
    # Same seed gives identical data.
    assert np.allclose(b1.numpy(), b2.numpy())
    assert np.allclose(m1.numpy(), m2.numpy())


def test_different_seeds_differ():
    b1, _, _ = make_batch(4, size=24, seed=1)
    b2, _, _ = make_batch(4, size=24, seed=2)
    assert not np.allclose(b1.numpy(), b2.numpy())
