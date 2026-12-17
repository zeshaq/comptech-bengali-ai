# Closed cells in small printed grids

This [CPU candidate](../eval/grid_method.py) starts with an ordinary v5
result and one bright page. It is independent of the earlier [small-grid
proposal](../results/OCR-SMALL-GRID.md). Compare each candidate separately
against the same v5 object. Keep [the earlier recognition
study](../results/OCR-GRID-RECOGNITION.md) frozen. All work here is
offline. No model, caller or service behavior changes.

## Reproduce the development checks

Use Python 3.12.3, OpenCV 5.1.0, NumPy 2.5.5 and Pillow 13.0.0 with
RAQM. The [six tests](../eval/test_grid_method.py) draw small invented
pages in memory with the bundled Noto Serif Bengali and OpenCV's built-in
font. They require no model or study files.

```sh
OPENBLAS_NUM_THREADS=1 "$CV_PYTHON" -B -m unittest discover -s eval -p test_grid_method.py -v
```

The unequal 3 × 3 grid has seven physical cells, horizontal and vertical
spans, one empty cell, two lines in one cell and repeated Bengali text.
The checks cover both rotation signs, angles up to 5.3°, thin and faint
rules, and text above and below. A faint tilted one-pixel rule fragmented
during development. The final connectivity threshold retains those edge
pixels. A 2 × 2 case verifies that four byte-identical crops still have
four distinct positions. Controls exercise missing and detached rules,
plain and ruled writing, blank grids, side notes, ink against a rule,
multiple frames, excessive tilt and existing v5 tables. These are
development checks. They give no estimate of accuracy on new pages.

## Use with the original offline evaluator

From the repository root, with `eval` on the Python import path and a
decoded uint8 BGR array named `image`, run the following on the CPU.

```python
import cv2
import grid_method
from app import segment_v5

cv2.setNumThreads(1)
baseline = segment_v5.segment_lines_v5(image)
result = grid_method.choose(image, baseline)
active = result is not baseline
crops = segment_v5.crops_v5(image, result)
```

The input to `choose` contains only the image and the unchanged layout.
A deferral returns the original object, even on a blank page. This
preserves the original angle, order, cell tags, crop bytes and any mask.
Existing table flags, cell annotations and rule masks always cause
deferral. `propose(image)` exposes the pixel method in isolation and
raises `Ambiguous` on insufficient evidence.

An activation includes `offline_grid_method=True`, `angle`, `inverse`,
`lines` and `cells`. The older `offline_grid` flag assumes no rotation
and is specific to the original proposal.

* `angle` is the v5 deskew angle. Each `box_r` is a half-open integer
  rectangle on the expanded, full-resolution v5 canvas. All output
  pixels come from that exact slice, without masking. At zero rotation
  this is the original image slice.
* `inverse` maps canvas pixel edges to original page pixel edges.
  For the inverse OpenCV center map with linear part A and translation
  t, the edge translation is t + (0.5, 0.5) − A(0.5, 0.5). Each
  `poly` contains the actual four source corners without rounding. Add
  the crop's top-left offset to measured local coordinates before
  applying `inverse`.
* Physical cells include `cell` (zero-based row and column), `span`
  (row and column counts), `count` (number of crops) and `quad`
  (estimated source corners at rule centers). Empty cells have count
  zero. Each table line carries `cell`, `span` and zero-based `part`.
  Order is upper text, row-major cell anchors with lines in vertical
  order inside each anchor, then lower text. Surrounding lines omit
  the three table tags. Equal content never collapses an occurrence.

For a new comparison, pin the method and v5 sources. Save `cells` and
activation separately if using [freeze_route](../eval/grid_recognition.py).
It recomputes the same inverse and checks the exact raster slices on
grayscale pages. For each activation compare `inverse` and every
`poly` with the recomputed inverse and `actual` footprint. Its mask
precondition still applies to deferred baselines. Count any unsupported
case explicitly. The detector produces no text, word positions, scores
or usage. Only a separate observer can supply measured word evidence.

## Decision rule and limits

1. Require paper brightness of at least 180 at the 90th percentile.
   Threshold 12 gray levels below paper to retain faint strokes. Find
   one large connected ruling wholly inside the page. Remove disconnected
   text only from this topology calculation. Its enclosed holes are the
   candidate physical cells.
2. Estimate global tilt from the minimum-area outer rectangle. Refine
   twice by fitting one slope to all horizontal and vertical contour
   sides away from corners. Require at most 6.5° of correction. Reject
   contours extending 1.8 pixels or more from their nearest fitted side.
3. Group opposite rule faces within 11 pixels. Require 2–8 rows and
   columns, centers at least 30 pixels apart, and cell interiors at
   least 28 pixels across in each direction. Each closed rectangle
   must cover a distinct block of slots. The blocks must tile the whole
   frame exactly once. Partial sides, open frames and nonrectangular
   chambers typically fail these checks.
4. Locate lines on the deskewed canvas using contrast greater than 20
   gray levels and six blank rows between bands. Require a band height of
   at least seven pixels, five occupied columns, and support in at
   least two anchor rows and columns. Pad by two to four pixels, sharing
   available blank space between neighbors. Limit crops to 2048 × 256.
5. Reject overlapping crops, crops crossing the page or the buffered
   ruling, and uncovered foreground on either canvas. For each source
   foreground pixel outside the ruling, the bounding square of its
   transformed footprint must fit inside one crop.

The method assumes a single printed frame and horizontal text. It can
defer on specks, gradients, narrow margins, side notes or disconnected
faint strokes. Closely spaced lines can merge, and separated marks can
split. A fully closed non-table diagram with text can satisfy the same
geometry. The method cannot infer an invisible divider or establish a
reading order between arbitrary columns outside the frame. Test
deferrals and new activations on held-out pages before considering any
broader use. To roll back an offline comparison, retain the v5 baseline
and use its original crops.

The [paired development protocol](../results/GRID62-OBSERVATION.md)
specifies the independent comparisons, original-coordinate evidence,
blank controls and per-page crop budget.
