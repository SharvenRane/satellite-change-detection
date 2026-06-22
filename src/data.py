"""Synthetic before and after satellite image pairs with planted changes.

Each sample is a pair of single channel "satellite" tiles. The after image is
a copy of the before image with a small bright blob planted somewhere. The
ground truth change mask marks exactly where that blob was planted, so a model
that compares the two images can be scored on whether it localizes the change.
"""

from __future__ import annotations

import numpy as np
import torch


def _make_terrain(rng: np.random.Generator, size: int) -> np.ndarray:
    """Build a smooth random background that stands in for terrain texture.

    We sum a few low frequency sinusoids with random phase so the background
    has structure but no sharp edges. Values are normalized to roughly [0, 1].
    """
    yy, xx = np.meshgrid(
        np.linspace(0, 2 * np.pi, size, dtype=np.float32),
        np.linspace(0, 2 * np.pi, size, dtype=np.float32),
        indexing="ij",
    )
    field = np.zeros((size, size), dtype=np.float32)
    for _ in range(4):
        fx = rng.integers(1, 4)
        fy = rng.integers(1, 4)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.5, 1.0)
        field += amp * np.sin(fx * xx + fy * yy + phase).astype(np.float32)
    field -= field.min()
    if field.max() > 0:
        field /= field.max()
    return field


def make_pair(
    rng: np.random.Generator,
    size: int = 32,
    blob_radius: int = 3,
    blob_intensity: float = 0.9,
    noise: float = 0.02,
):
    """Create one (before, after, mask) triple.

    The before and after share the same terrain plus independent small noise.
    A circular bright blob is added to the after image. The mask is 1 inside
    the blob and 0 elsewhere.

    Returns float32 arrays: before (H, W), after (H, W), mask (H, W).
    """
    terrain = _make_terrain(rng, size)

    before = terrain + rng.normal(0, noise, size=(size, size)).astype(np.float32)
    after = terrain + rng.normal(0, noise, size=(size, size)).astype(np.float32)

    # Pick a blob center that fits fully inside the tile.
    margin = blob_radius + 1
    cy = int(rng.integers(margin, size - margin))
    cx = int(rng.integers(margin, size - margin))

    yy, xx = np.ogrid[:size, :size]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    mask = (dist2 <= blob_radius**2).astype(np.float32)

    # Plant the change only in the after image.
    after = after + blob_intensity * mask
    after = np.clip(after, 0.0, 1.0).astype(np.float32)
    before = np.clip(before, 0.0, 1.0).astype(np.float32)

    return before, after, mask


def make_batch(
    n: int,
    size: int = 32,
    seed: int = 0,
    blob_radius: int = 3,
    blob_intensity: float = 0.9,
    noise: float = 0.02,
):
    """Create a batch of pairs as torch tensors.

    Returns:
        before: (n, 1, H, W) float32
        after:  (n, 1, H, W) float32
        mask:   (n, 1, H, W) float32
    """
    rng = np.random.default_rng(seed)
    befores, afters, masks = [], [], []
    for _ in range(n):
        b, a, m = make_pair(
            rng,
            size=size,
            blob_radius=blob_radius,
            blob_intensity=blob_intensity,
            noise=noise,
        )
        befores.append(b)
        afters.append(a)
        masks.append(m)

    before = torch.from_numpy(np.stack(befores)).unsqueeze(1)
    after = torch.from_numpy(np.stack(afters)).unsqueeze(1)
    mask = torch.from_numpy(np.stack(masks)).unsqueeze(1)
    return before, after, mask
