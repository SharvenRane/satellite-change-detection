"""Siamese segmentation model for change detection.

The encoder is a small convolutional stack with shared weights. It is applied
to the before image and the after image separately, so both views pass through
identical filters. The two feature maps are combined by absolute difference,
which is the classic change detection signal: where the encodings disagree, a
change is likely. A tiny decoder turns that difference map into a per pixel
change logit at full input resolution.

The model also supports a single image mode. When only one image is available
we feed it through the same encoder twice, so the difference is zero and the
model has no change signal to work with. This makes the "two images beat one"
property testable on the exact same weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Encoder(nn.Module):
    """Shared weight feature extractor. Keeps spatial resolution intact."""

    def __init__(self, in_ch: int = 1, feat: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, feat, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat, feat, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SiameseChangeNet(nn.Module):
    """Siamese encoder plus absolute difference plus decoder head."""

    def __init__(self, in_ch: int = 1, feat: int = 16):
        super().__init__()
        self.encoder = _Encoder(in_ch=in_ch, feat=feat)
        self.decoder = nn.Sequential(
            nn.Conv2d(feat, feat, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat, 1, kernel_size=1),
        )

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        """Return per pixel change logits of shape (N, 1, H, W)."""
        fb = self.encoder(before)
        fa = self.encoder(after)
        diff = torch.abs(fa - fb)
        return self.decoder(diff)

    def forward_single(self, image: torch.Tensor) -> torch.Tensor:
        """Change logits when only one image is available.

        The same image is encoded twice so the difference map is exactly zero.
        With no temporal signal the head can only emit a constant bias, which
        is the behavior we want to compare against the two image case.
        """
        return self.forward(image, image)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss on the foreground (change) class."""
    prob = torch.sigmoid(logits)
    prob = prob.flatten(1)
    target = target.flatten(1)
    inter = (prob * target).sum(dim=1)
    denom = prob.sum(dim=1) + target.sum(dim=1)
    dice = (2 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined binary cross entropy and Dice loss for the change mask."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return bce + dice_loss(logits, target)
