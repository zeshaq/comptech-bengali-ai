# Training the logical reader with more variation in handwriting

The [original model](../../results/HAND-LINES.md) uses global changes
in scale, slant, contrast and brightness. Does adding local changes of
spacing and baseline, stroke thickness, or both improve the reading of
unfamiliar handwriting? Use an internal, matched 2 × 2 comparison.
Freeze this design before training.

## Scope

Reuse only the [BN-HTRd v4 training partition and attribution](DATA.md).
Keep its original 11,234 fitting lines from 127 folders and the original
702 diagnostic lines from eight other folders. Leave the latter out of
fitting. No additional pages, fonts, handwriting, lexical data, labels
or historical test sets enter this study. Earlier aggregate diagnostics
on these folders informed the choice of research question. The results
remain development evidence. Do not choose a production model on them.

## Four training conditions

Use the same logical-order [CTC architecture and training schedule](PILOT.md)
as before. Keep the six original random draws, schedule digest, starting
state and augmentation for each example. Use a separate CPU random stream
seeded with the training seed plus 61,000 for eight further uniform draws
per line, matched across all four conditions. No second raster resampling.
Apply transformations to ink intensity, zero for white. Alter fitting
inputs only. Do not change targets, CTC lengths, decoding or test images.

* **Original** repeats the original affine and photometric variation.
* **Shape** perturbs the output sampling grid before applying the same
  inverse affine map. At horizontal position x in [−1, 1], add a sine
  displacement of amplitude 0–3 pixels, wavelength 96–192 pixels and
  random phase. Taper it with 1−x². At vertical position y add a
  displacement depending on the original output x with amplitude 0–2
  pixels, wavelength 160–320 pixels and independent phase. Taper with
  1−y². Use one bilinear sampling pass, no additional blur.
* **Stroke** interpolates each pixel toward the 3 × 3 neighborhood
  maximum or minimum with equal probability and uniform strength from
  0 to 0.35. Apply this after sampling and before contrast and brightness.
* **Both** applies shape and stroke in that order.

The horizontal map is strictly increasing. The maximum derivative of
its perturbation is bounded by 12/512 + 6π/96, less than 0.221. At a
given x the vertical perturbation has derivative magnitude at most 1/6.
Each axis transformation preserves both ends. Together they map the
continuous output rectangle onto itself before applying the original
affine transform. Finite pixels may still merge or lose fine strokes.
Check extreme maps and the original control on invented inputs first.

Use a single reserved L40S in the original offline image. Use a new
process and a new random initialization per fit, identical within each
seed. Save only final states after 64 epochs and 11,456 updates each.
Use these orders to reduce sensitivity to drift.

| Seed | First | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| 1217 | Original | Shape | Both | Stroke |
| 1218 | Shape | Stroke | Original | Both |
| 1219 | Stroke | Both | Shape | Original |

Bind the original three logical fits and the new twelve to the same
input and source digests. Require paired batch, affine, further
augmentation and random state digests within each seed. GPU kernels can
be nondeterministic. Report control differences from the archived study.
Seal all twelve models before reading any diagnostic array. Retain blind
greedy paths and all original FP32 emissions, including margins. Never
mount diagnostic references or the character mapping in a GPU job.

## Endpoints

The primary comparison is **both minus original** in greedy grapheme
error percentage points over all three seeds and the same 564 less
familiar lines. Use [the original scoring rules](../../eval/line_pilot.py).
Report normalized and raw exactness, gains and losses, code points, words,
conjuncts, digit values and script, invented digits, and secondary results
on all 702 and on the other 138. Do not drop the unknown character line.
For the primary subset give shape only and stroke only relative to
original, and report the interaction of shape and stroke as the combined
effect less both individual effects. Resample writer folders jointly
across seeds and conditions with the original 8⁸ draw distribution.
Report individual seeds and writer heterogeneity. Use exact paired
percentile limits as descriptive uncertainty only.

For context, apply the [fixed decoding comparison](DECODE.md) to every
condition using the same fitting-only character prior. Report ensemble
greedy, beam and beam with prior separately. Retain full error counts
even if a later decoder changes the conclusion. Use the verified
[portable implementation](PORTABLE-BEAM.md) after internal parity, with
the original Python reference available for verification. Check every
individual greedy output against the GPU trace and verify the entire
ensemble beam with prior using a separate implementation or reference
replay. Preserve inputs, outputs and aggregate hashes. Record training
cost, peak memory and diagnostic inference cost. No tuning on this panel.
