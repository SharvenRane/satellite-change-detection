"""Training and evaluation helpers for the change detection model."""

from __future__ import annotations

import numpy as np
import torch

from .data import make_batch
from .model import SiameseChangeNet, loss_fn


def train_model(
    n_train: int = 48,
    size: int = 32,
    epochs: int = 60,
    lr: float = 5e-3,
    seed: int = 0,
    feat: int = 16,
    device: str = "cpu",
):
    """Train a SiameseChangeNet on synthetic pairs and return the model.

    Everything is tiny so this runs in a few seconds on CPU.
    """
    torch.manual_seed(seed)
    before, after, mask = make_batch(n_train, size=size, seed=seed)
    before, after, mask = before.to(device), after.to(device), mask.to(device)

    model = SiameseChangeNet(in_ch=1, feat=feat).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(before, after)
        loss = loss_fn(logits, mask)
        loss.backward()
        opt.step()

    model.eval()
    return model


@torch.no_grad()
def predict_mask(model: SiameseChangeNet, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """Return sigmoid change probabilities of shape (N, 1, H, W)."""
    model.eval()
    return torch.sigmoid(model(before, after))


def iou_score(pred_mask: torch.Tensor, target: torch.Tensor, thresh: float = 0.5) -> float:
    """Mean intersection over union between a probability map and a target."""
    pred = (pred_mask > thresh).float()
    target = (target > 0.5).float()
    inter = (pred * target).flatten(1).sum(dim=1)
    union = ((pred + target) > 0).float().flatten(1).sum(dim=1)
    iou = torch.where(union > 0, inter / union, torch.ones_like(union))
    return float(iou.mean().item())


def center_of_mass(prob_map: np.ndarray) -> tuple[float, float]:
    """Probability weighted centroid of a single (H, W) map."""
    total = prob_map.sum()
    if total <= 0:
        h, w = prob_map.shape
        return (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0 : prob_map.shape[0], 0 : prob_map.shape[1]]
    cy = float((yy * prob_map).sum() / total)
    cx = float((xx * prob_map).sum() / total)
    return cy, cx
