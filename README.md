# satellite-change-detection

Detect what changed between two satellite images taken at different times. The
model is a siamese segmentation network: a shared encoder looks at the before
image and the after image, the two encodings are compared, and a small decoder
turns that comparison into a per pixel change mask.

The idea behind change detection is that a single image cannot tell you what
moved or appeared. You need two views of the same place across time and you ask
where they disagree. This repo builds that signal end to end on synthetic data
so the whole thing runs offline in a few seconds on a CPU.

## How it works

There are three pieces.

**Data.** `src/data.py` generates synthetic before and after tiles. Each tile
starts from a smooth random background that stands in for terrain texture. The
before and after share that background plus a little independent sensor noise.
A small bright circular blob is then planted into the after image only, and the
ground truth mask marks exactly where it landed. That blob is the change the
model has to find.

**Model.** `src/model.py` holds the siamese network. One encoder, with weights
shared across both time steps, runs on the before image and on the after image.
The two feature maps are combined by absolute difference, which is the classic
change detection cue: wherever the encodings of the two times diverge, a change
is likely. A tiny decoder reads that difference map and emits a change logit at
full input resolution. The model also has a single image mode that feeds one
image through both paths, so the difference is exactly zero and there is no
temporal signal to work with. That mode exists so the "two images beat one"
claim can be tested on the very same weights.

**Training.** `src/train.py` trains the network with a combined cross entropy
and soft Dice loss, then offers helpers to predict masks, score intersection
over union, and compute the centroid of a predicted change region.

## Running the tests

```
python -m pytest tests/ -q
```

The tests are behavior checks rather than fixed number checks:

* the synthetic change really lives inside the ground truth mask, and almost
  nothing changes outside it
* the siamese encoder shares weights, and single image mode produces a flat
  zero difference
* the Dice loss rewards a better mask over a worse one
* a trained model localizes the planted change, with intersection over union
  well above chance and a predicted centroid close to the true blob center
* using both images beats using one image by a clear margin, on the same
  trained weights
* training for more epochs localizes the change better than barely training

## Layout

```
src/
  data.py    synthetic before and after pairs with planted changes
  model.py   siamese encoder, absolute difference, decoder head, losses
  train.py   training loop and evaluation helpers
tests/       pytest behavior tests
```

## Notes

The data here is synthetic on purpose so the project stays self contained and
fast. The architecture is the real thing though: swap the synthetic generator
for tiled pairs of real imagery and the same siamese difference network and
training loop carry over. Indices such as NDVI could feed in as extra input
channels with no change to the model structure.
