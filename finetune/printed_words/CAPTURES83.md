# Can OCR preserve a printed amount after JPEG compression?

Document Reader's matched amount study at `704f612` found more
inspection requests on the compressed copies of correct readings.
That tested a separate checker with supplied readings. Measure the
actual [printed OCR models](../../results/PRINTED-NUMERALS.md) on a
new synthetic set, comparing the same pixels before and after one
JPEG pass. Do not open any Reader examples, change its checks or
calibrate a threshold on these results.

## One source, three captures

Prepare 2,304 single-value rectangles. Cross four paired Noto
Sans/Serif regular/bold faces, sizes 17, 21, 27 and 33 pixels, ink
contrasts 104 and 200, ASCII, Bengali and alternating digits, bare
decimal or grouped decimal with an attached taka prefix, and twelve
examples of every combination. Use one decimal point and exactly two
fractional digits. Apply Bangladeshi comma grouping to the grouped
integral part. Use seven through ten total digits with balanced
lengths, half with a leading zero, and preserve the entire spelling.
Balance which digit script starts a mixed string. Keep the original
sequence even if the numeric magnitude could be expressed differently.

Supply 192 two-value controls with a visible gap, both values bare
decimals, and 64 paper-only negatives. No labels or control hints
reach the observer. Render original 512 × 80 greyscale rectangles
with room around the printing. Use light paper with slight variation
to distinguish blanks. Freeze source ink boxes before compression.
Use the same complete rectangle uncompressed, encoded once at JPEG
quality 78, and independently encoded once at 48. Decode back to
grey pixels and store each as lossless PNG. Preserve all spatial
coordinates. Fixed quality settings describe this encoder only.

Keep the [study 78 historical checks](PANEL78.md) and that panel's
own opaque inventories. Use the development band of study 63.
Require fresh digit sequences and zero-stripped aliases across
sources, including both control values. Exclude overlap using the
stored digests only. Reject image collisions or clipped or missing
reference ink, never poor predictions or a difficult foreground.
Freeze all 2,560 groups, 7,680 anonymous PNGs and source hashes
before observation. Document and independently reproduce all
exclusions. Keep the labeled manifest locally outside Git.

## Fixed readers and handling

Observe all three mixed-digit fits, seeds 1217, 1218 and 1219. Each
sees every rectangle in the same digest order in batches of 32.
Retain raw CTC scores. Run all three modes on every input.

* **Original field** uses the original ink estimator and a single
  region if there is any detected ink, as in [the field study](READ-FIELDS.md).
* **Robust field** applies the frozen robust foreground and contrast
  correction with the same suppression of word boundaries.
* **Robust line** uses the same robust foreground with the archived
  [Varied](../../results/PRINT-SPACING59-RESULTS.md) word cuts.
  Keep every resulting region, even if the concatenation is correct.

Do not rerun, refit, correct or join outputs on account of the results.
The field modes assume a caller already knows there is one value.
Multiple values or blank inputs are deliberate tests of that assumption.
All methods are offline. No live integration or selection claim.

## Endpoints

**Primary** is exact located single fields at quality 78 minus
uncompressed for Original field, pooled across all three seeds.
Use the same fixed reference for both. Require one region, half-open
box IoU at least 0.50 and NFC-exact text with every punctuation mark,
symbol, leading zero and digit script. Missing, extra, empty or
mislocated readings fail. Preserve every reference in the denominator.
Report a compression loss only if the upper bound is below zero.
Draw 5,000 paired resamples of 2,304 whole sources in sorted group
order with replacement, NumPy PCG64 seed 8301 and linear 2.5th and
97.5th percentiles of pooled percentage-point changes. Use the
same draws throughout. Inference seeds do not create new sources.

Report the quality 48 contrast, both other processing modes,
the Robust field change against Original at each capture, each seed,
both strengths, size, script, leading zero, face and format. Count
gains and losses, exact digit strings with and without script,
punctuation mistakes, missed and extra regions, and changes at
identical positions. Report wrong singleton readings with a raw
score of at least 0.99. Also check three-way agreement on identical
nonempty NFC text and integer boxes with all scores at least 0.99.
This descriptive rule knows nothing of the reference. Show any silent
errors as well as the fraction of the fixed denominator it covers.
Show the two-value controls separately, counting correct pairs,
merges and high-scoring single answers. Show the frequency of blank
controls with detections and with nonempty answers. A field checker
cannot infer completeness from a score on one detected word.
