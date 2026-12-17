# Can a second look at line margins preserve handwriting?

The [detector comparison](../../results/HAND74.md) exposed changes
in recognition on rows that both layouts had located. Study 79 tests
whether original pixels close to each proposed boundary can help recover
the intended margins. It keeps every proposed line, its order and the
recognizer fixed. It does not test column layout, rotation, word evidence
or a new release.

## Training data only

Use the 414 pages and 7,456 rectangles of detector **training**,
ranks 41–126 of the [original split](DETECTOR74.md). The new head fits
on ranks 61–126. Reserve 41–60 as 20 whole folders for one internal
comparison. Earlier detection and recognition fits already used both
sets. The comparison measures a change within training data. It cannot
establish transfer to new writers, pages or wording. Never read the
original scans, references, geometric annotations or individual
predictions from any other rank, development or diagnostic set here.
The old receipts and inventory digests may be checked. Remove reference
suffixes before parsing file headers. Keep training, evaluation and
all derivatives on private local systems. No external scoring.

Take the frozen six-model detector from selection
`f22390b5fbbe971b14952767cdc0f5e20bca3e04b3ecf2af538905b7f852041c`
with nearest peaks and vote threshold 0.36. Do not repeat selection.
Restore the six final states and repeat the unmodified proposal pass.
Train only against exact one-to-one [matches](../../eval/hand_measure74.py)
at IoU ≥ 0.50. No linked text, optical reader output, filename or
folder indicator enters a model. Keep unlinked rectangles for geometry.

## Controls and comparison

Use three sets of predicted boxes. Apply the following residuals to
the original prediction, once. Clip to the page and keep the original
if an edge update would produce a degenerate box. All coordinates are
integer, half-open and unrotated. The fourth route crops annotations
directly as a diagnostic of the reference margins.

1. Zero residuals must give identical boxes and pixels.
2. Subtract systematic bias with the componentwise median of normalized
   target minus proposal edges across all matched training pairs.
3. Predict the four normalized edge offsets with a small convolutional
   head looking at grayscale image detail around each edge. Average
   the predictions of three independent fits at seeds 1217–1219.
   Use fixed training duration, including the last partial batch.
   Do not choose a checkpoint, seed or scale on comparison results.

Normalize all four differences by **proposed height**. Clip horizontal
updates to half a height, vertical ones to a quarter height. Round to
the nearest pixel with ties to even. Preserve all changed widths, even
those too wide for the recognizer. Never insert blank pixels into an
observed line to simulate recovered handwriting. Learn no shear or
rotation from axis-aligned labels.

**Primary** is the pooled change in grapheme error rate in percentage
points, learned minus unchanged, for every linked baseline match in
the 20 comparison folders. Freeze the baseline assignment once for
this contrast. Use the three frozen Both readers and the logical beam
with the training prior from [study 67](../../results/HAND67.md), with
the same grayscale conversion, resizing and padding as [study 74](../../eval/hand_crops74.py).
An unsupported crop gets empty text. The primary includes unchanged
and newly misaligned crops. Use 5,000 draws of 20 folders with replacement
in ascending rank order, NumPy PCG64 seed 7901, and linear 2.5 and
97.5 percentiles of the paired rate changes. No new fit based on the
results.

Report changes against both controls. Count exact lines gained and
lost, literal digit changes, width bucket and support changes. Report
all page text on fully linked pages with all predicted crops, including
extras. Evaluate geometry with fresh assignment independently at
0.50 and 0.75 and show both complete ordered pages and F1. Preserve
orientation, edge and close-line breakdowns. To justify work on fresh
data, require a negative upper limit on the primary, no loss of net
exact lines, no more unsupported crops, no reduction in matched counts
at either threshold or complete ordered pages at 0.50, and no increase
in full-page grapheme errors against unchanged. Passing these research
checks cannot authorize integration. Retain the original detector.
