# Learning to locate single-column handwritten lines

The [scan comparison](../../results/HAND67.md) exposed extra crops,
missing lines and changes in recognition even on matched lines.
Study 74 tests whether a supervised detector can recover the original
line regions using page pixels alone. It cannot infer columns, read
words, certify evidence or authorize any live Reader behavior.

## Data separation

Use only the [training stage](DETECTOR74-DATA.md), receipt
`e43ee98c1f09b8e190f5a718b08563cccc72ed8e90dd047532b536860a7e6c73`.
The stage hashes the full source manifest and index. No transcription
values or diagnostic images enter detector fitting. Split on the
already shuffled anonymous folder rank. These are proxies for writers.
Rank numbers are local to this stage.

| Rank | Role | Folders | Pages | Boxes |
| --- | --- | ---: | ---: | ---: |
| 41–126 | Fit | 86 | 414 | 7,456 |
| 25–40 | Development | 16 | 76 | 1,383 |
| 0–24 | Internal geometry comparison | 25 | 129 | 2,444 |

Preserve all rectangles, including the 49 without a transcription link.
Transform both axes in the original unrotated frame. Fit, adjust
thresholds and compare architectures on the first two partitions only.
There is no landscape page in development. Keep the 129 pages out of
selection. Lock the detector, weights, decoding, baseline and script
hashes before evaluating them once. Any later fit that incorporates
these pages requires a new identity. The old recognizers already used
these folders, so the comparison assesses geometry only.

## Measurement

Compare to a fixed [row projection](../../eval/hand_projection74.py)
written without access to the data. Use the [exact one-to-one
matcher](../../eval/hand_measure74.py) at IoU ≥ 0.50 and independently
at IoU ≥ 0.75. Maximize the number of matches before their summed
intersection over union. Include every prediction. The primary metric
is the number of pages with a complete ordered match at 0.50 with no
extras. Report pooled F1 at both thresholds, unmatched boxes on both
sides, matched IoU, order inversions, complete unordered pages and the
orientation, edge and close-neighbor slices. Compare the primary and
both F1s with paired resampling of 25 whole folders using 5,000 draws
under Python Random(7401) and nearest-rank 95% limits. A positive
lower bound on the primary with no pooled F1 loss at either threshold
supports an advance over projection only.

Predeclare a separate comparison to v3 and v5 with the frozen detector
on the repeated 33 training-diagnostic pages. Keep all eight of those
folders out of all detector development. Use all 33 for geometry and
the 31 fully linked pages for the ordered page transcription. Include
every extra emitted line and every omitted region. Reuse the fixed
three Both readers and their character prior from study 67. The primary
transcription comparison is detector minus v5 in joined page grapheme
error rate with whole-folder resampling identical to 67. Keep grayscale
known boxes and v3 as controls. Repeated diagnostics cannot establish
readiness or substitute for untouched document validation.

## Initial model

Learn a convolutional detector from scratch on the workstation.
Downsample horizontally while retaining a separate feature vector at
each of 16 horizontal positions. Use a vertical sequence of residual
convolutions over their concatenation, then restore 768 distinct row
positions. Track a central band around each line with a predicted
offset to its center, height and horizontal extent. Consolidate votes
for each line before rounding to source pixels. The threshold, seed,
augmentation and loss ablations belong to development. Log every
trial and identify the selection rule before internal verification.
All model states, image features and predictions stay private.
