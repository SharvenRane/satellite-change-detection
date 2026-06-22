"""End to end behavior tests: the trained model localizes planted changes and
using both images beats using one."""

import numpy as np
import torch

from src.data import make_batch
from src.train import center_of_mass, iou_score, predict_mask, train_model


def _trained_model():
    # One small training run shared by the localization tests.
    return train_model(n_train=48, size=32, epochs=60, lr=5e-3, seed=0, feat=16)


def test_mask_localizes_the_planted_change():
    model = _trained_model()
    before, after, mask = make_batch(16, size=32, seed=999)
    prob = predict_mask(model, before, after)
    iou = iou_score(prob, mask)
    # The predicted mask overlaps the planted change well above chance.
    assert iou > 0.4


def test_prediction_centroid_is_near_the_true_blob():
    model = _trained_model()
    before, after, mask = make_batch(12, size=32, seed=555)
    prob = predict_mask(model, before, after).squeeze(1).numpy()
    gt = mask.squeeze(1).numpy()

    dists = []
    for i in range(prob.shape[0]):
        py, px = center_of_mass(prob[i])
        gy, gx = center_of_mass(gt[i])
        dists.append(np.hypot(py - gy, px - gx))
    mean_dist = float(np.mean(dists))
    # On a 32x32 tile the predicted change center sits close to the truth.
    assert mean_dist < 5.0


def test_two_images_beat_one():
    model = _trained_model()
    before, after, mask = make_batch(16, size=32, seed=321)

    prob_both = predict_mask(model, before, after)
    iou_both = iou_score(prob_both, mask)

    # Single image baseline: only the after image is available, so we run the
    # model in single image mode where the temporal difference vanishes.
    model.eval()
    with torch.no_grad():
        prob_one = torch.sigmoid(model.forward_single(after))
    iou_one = iou_score(prob_one, mask)

    # The change signal comes from comparing two times. With one image the
    # model cannot localize the change, so the pair must score clearly higher.
    assert iou_both > iou_one + 0.2
    assert iou_both > 0.4


def test_training_reduces_loss():
    # A barely trained model should localize worse than a properly trained one.
    weak = train_model(n_train=48, size=32, epochs=1, lr=5e-3, seed=0, feat=16)
    strong = train_model(n_train=48, size=32, epochs=60, lr=5e-3, seed=0, feat=16)

    before, after, mask = make_batch(12, size=32, seed=222)
    iou_weak = iou_score(predict_mask(weak, before, after), mask)
    iou_strong = iou_score(predict_mask(strong, before, after), mask)
    assert iou_strong > iou_weak
