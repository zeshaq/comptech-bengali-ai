# Do handwritten margin corrections transfer to a different document collection?

The [internal margin study](../../results/MARGINS79.md) passed the
predeclared checks inside detector and recognition training. Use the
same frozen models to measure the change on the 111 pages of
Ayanabha Ghosh’s [Bongabdo (2023)](https://archive.ics.uci.edu/dataset/894/bongabdo)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [previous layout comparison](../../results/BONG76.md) used this
collection. It remains a repeated transfer diagnostic, excluded from
training, selection, tuning, threshold changes and acceptance. There
are no reference line rectangles. An improved average cannot establish
line geometry or correctness for a new document. No serving changes.

## Freeze all three routes

Use the original full-resolution scans and order, verified against
the same identity and feature digests as study 76. Authenticate the
earlier 2,065 predicted rectangles, order and original padded rasters.
Use the following three routes in this order and no others.

1. **Base** is the learned layout of study 76. Zero residuals must
   preserve each half-open box and every padded pixel hash.
2. **Median** applies the study 79 per-edge bias unchanged.
3. **Learned** uses the original three study 79 edge fits, crops,
   ensemble, caps, rounding and fallback with their sealed weights.
   Measure each proposal once on its original grayscale page at full
   resolution. Preserve the order, count and page of every proposal.

Do not load any new training or comparison pages from study 79.
Authenticate the edge model lock, inference sources, numerical
receipts, final tensors and training medians. Only the aggregate
receipts and trained states are relevant. Do not run a detector
again, reorder proposals, inspect text or join geometry by OCR.

## Blind observation and scoring

Each route supplies 2,065 occurrences. Convert BGR to grayscale in
OpenCV and use the same study 76 resizing and padding. Retain
unsupported widths as empty readings. Deduplicate supported rasters
by pixel hash across routes. Sort by width then digest. Seal and
rebuild the inventory before observation. Keep page images, page maps,
writer indices, references, source names, per-case results and hashes
on the workstation. Transfer only blind padded arrays with a numeric
inventory to the isolated L40S job. Keep the license and attribution
with the derivatives.

Use the three Both readers in ascending seed order from study 61.
Use study 76 batch 32, including all tails, FP32 without TF32,
the same raw logits and all twelve paths. Permit up to 6,195 unique
images. Verify every raw path using the same portable and wide checks
as study 79. Keep CPU decoding with and without the character prior.
Use no closed result until the new readings and the analysis plan
are sealed. Check the new Base outputs against the frozen Base in
study 76. A different set of neighbors can affect batch numerics.
Report each disagreement count and both sets of totals. Use the
new same-schedule Base for all comparisons and keep the archived
Base as a separate reproducibility check. No choosing a run.

**Primary measure** is Learned minus Base in pooled whole-page
grapheme error rate in percentage points with the character prior.
Compute Median minus Base and Learned minus Median, and all three
contrasts without the prior as secondary results. Keep the original
page normalization, including joining every predicted line in order
with one space. Score all 67,844 graphemes, 105,615 Unicode code
points and 16,792 words. Report exact pages and errors in both
directions, counts of better, tied and worse pages and writer labels,
median per-page change, leave-one-label-out pooled range, shifted
boxes, width and support changes, empty crops and pages, changes of
literal digit sequences and script, and unresolved markers.
Use study 76's paired 2,000 draws of 49 writer labels and the same
interval procedure. Writer labels do not guarantee distinct writers.

Describe consistent improvement here only if the upper limit on the
primary rate change is negative, more pages improve than worsen,
more label groups improve than worsen, and no additional page is
empty or has an unsupported crop. Report all contrasts regardless
of direction. No model decision is permitted from this panel.
