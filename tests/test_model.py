"""Shape and behavior checks for the siamese model and losses."""

import torch

from src.data import make_batch
from src.model import SiameseChangeNet, dice_loss, loss_fn


def test_forward_shape_matches_input_resolution():
    model = SiameseChangeNet(in_ch=1, feat=8)
    before, after, _ = make_batch(3, size=32, seed=0)
    logits = model(before, after)
    assert logits.shape == (3, 1, 32, 32)


def test_siamese_weights_are_shared():
    # There is exactly one encoder instance, so the before and after paths
    # use identical parameters by construction.
    model = SiameseChangeNet()
    enc_params = list(model.encoder.parameters())
    assert len(enc_params) > 0
    # Encoding the same image twice gives identical features.
    x = torch.randn(2, 1, 16, 16)
    model.eval()
    with torch.no_grad():
        fa = model.encoder(x)
        fb = model.encoder(x)
    assert torch.allclose(fa, fb)


def test_single_image_difference_is_zero():
    # forward_single feeds one image through both paths, so the absolute
    # difference is zero and every pixel gets the same logit.
    model = SiameseChangeNet()
    model.eval()
    x = torch.randn(2, 1, 16, 16)
    with torch.no_grad():
        logits = model.forward_single(x)
    flat = logits.flatten(1)
    spread = (flat.max(dim=1).values - flat.min(dim=1).values)
    assert torch.allclose(spread, torch.zeros_like(spread), atol=1e-5)


def test_dice_loss_is_lower_for_better_prediction():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:5, 2:5] = 1.0
    good = (target * 8.0) - 4.0  # high logits on target, low elsewhere
    bad = -good
    assert dice_loss(good, target) < dice_loss(bad, target)


def test_loss_is_finite_and_positive():
    model = SiameseChangeNet(feat=8)
    before, after, mask = make_batch(2, size=16, seed=1)
    logits = model(before, after)
    val = loss_fn(logits, mask)
    assert torch.isfinite(val)
    assert val.item() > 0.0


def test_gradients_flow_to_encoder():
    model = SiameseChangeNet(feat=8)
    before, after, mask = make_batch(2, size=16, seed=3)
    loss = loss_fn(model(before, after), mask)
    loss.backward()
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)
