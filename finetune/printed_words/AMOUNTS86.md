# Can a reader learn the marks in a printed amount?

A string of digits omits the information carried by a decimal
point, a grouping comma or a currency sign. Prior [letter practice](../../results/PRINTED-ALPHA.md)
helped preserve alphanumeric identifiers at a cost to ordinary
readings. Test whether explicitly practicing the marks in an amount
helps on different sizes and lengths. Test exposure to one JPEG
round trip separately. Freeze this plan before observing the
[diagnostic compression panel](CAPTURES83.md). Use no examples,
outputs, thresholds or decisions from that panel, Reader or any
closed test. Historical exclusion digests are the only exception.

## Matched four-way training

Keep the [paired fit procedure](ALPHA-FIT.md), syllable-27
initialization and the 73,728 repeated lexical, syllable and mixed
number examples. Discard the historical monitoring set before
optimization. Keep the cuts frozen. Add 12,288 **new** sources,
with exactly one version of each in each arm. No knowledge of the
arm or amount format reaches the recognizer.

| Arm | Target and raster | JPEG before estimating ink |
| --- | --- | --- |
| digits | Digits alone | None |
| marks | Same digits with amount marks | None |
| jpeg | Digits alone | Half of the sources |
| joint | Same digits with amount marks | Same half as jpeg |

Use 24 sources per cell of four paired Noto faces (Sans, Serif,
regular or bold), sizes 18, 20, 22, 24, 26, 28, 32, 36, contrasts
110 and 195, four digit patterns (ASCII, Bengali, alternating or two
contiguous blocks) and two amount formats. The simple format has
a decimal point and two fractional digits. The grouped format also
has an attached taka prefix and Bangladeshi comma grouping of the
integral part. Never discard an initial zero. Within each cell use
three sources per combination of digit lengths 7–10 and leading
zero present or absent. Require exactly one leading zero when present.
Use balanced initial script for mixed patterns. For the twelve
JPEG sources per cell use six at quality 52 and six at 82. Pair
the quality, digits, face, paper and ink within each source.

Use study 83's grayscale 512 × 80 paper, font runs and natural
ink placement with a distinct study seed. Recenter the complete
word as its width changes. Compress only once from the original.
Use the frozen robust ink estimator and one detected region with
cuts suppressed. Preserve the original word resize. Log shifts in
width and frame count. Reject an invalid **whole training source**
before freezing for missing or clipped ink, unlocated target,
insufficient CTC frames after maximum shrink, duplicate crops or
collisions with available historical images. Unchanged JPEG
assignment means an intentional exact duplicate across two arms.
No recognition model participates in construction.

Use the six-epoch schedule with 448 steps per epoch. Require all
order, weight, initial state and random-state checks of study 54.
Matched reader seeds share all scheduled batches. Train in the
following order in fresh isolated processes on the same L40S.

| Seed | First | Second | Third | Fourth |
| ---: | --- | --- | --- | --- |
| 1217 | digits | marks | joint | jpeg |
| 1218 | marks | jpeg | digits | joint |
| 1219 | jpeg | joint | marks | digits |

## New development sources

Prepare 1,536 sources with two digit-preserving views, amount and
digits alone. Use six per cell of the four faces, sizes 17, 23, 29,
35, contrasts 96 and 182, four patterns and two formats. Each
cell has lengths 8, 10 and 12 with and without one leading zero.
Balance the mixed starting script. Hold all source factors together
when comparing views. Include 384 new single alphanumeric codes
with two Latin letters within an otherwise numeric word of length
10 or 12. Add 192 new Bengali and 192 new Latin single words from
the permitted ordinary compound vocabulary, 128 two-value controls
with a visible gap and 64 paper-only controls. Balance the two
control scripts and weight styles as feasible. Neither punctuation
nor letters advance the alternating digit slot.

Every view supplies a clean image and a separate JPEG quality 65
copy of that same image with its original half-open reference
boxes. This gives 2,496 sources, 4,032 views and 8,064 images.
Require valid source text, unclipped visible ink, unique anonymous
PNG and pixel hashes and fresh groups. No selection on detected
ink, model crops, scores or readings is allowed on development.
Audit pre-observation for cross-partition duplicates using opaque
keys. A collision invalidates the affected construction before use.

Use the 107 frozen historical digest lists of study 83 and its own
nine inventories. Use the [study 63](TYPE63.md) digit bands, including
zero-stripped forms, 24-digit aliases, literal, family, digit-script
and case exclusions. For pairs reserve both component values and
their concatenation. Do not share numeric keys across sources or
partitions. Only the paired views and intended arms reuse a number.
Keep the sources, training arrays, reference boxes and text private.
Seal training and development inventories and review them independently
before fitting. Seal all twelve states before any development inference.

## Observation and decision

Each fit uses robust foreground, one region with cuts suppressed,
the same fixed resize and all original confidence scores. Use batch
32 in digest order with no hints from labels. This assumes the caller
supplies a rectangle. Include the two-value and blank controls as
deliberate violations. No repairs, concatenation, correction, tuning
or model selection after seeing this panel.

**Primary** is the change from digits to marks in the percentage of
sources with both clean and JPEG amount readings exactly correct,
pooled over three seeds. Require one nonempty NFC-exact region at
IoU ≥ 0.50 on each view. Count every missing or extra region,
wrong symbol, digit value or script. Use 5,000 joint resamples of
1,536 whole sources in sorted digest order with replacement from
NumPy PCG64 seed 8601, preserving both captures, both views, all
seeds and all arms. Use linear 2.5th and 97.5th percentiles of
percentage-point differences. Report all seed changes and gains
and losses. Report joint minus marks, jpeg minus digits, joint
minus jpeg and the interaction for the same measure. These are
secondary comparisons. Report clean and compressed separately,
both-capture digits, digit values and script, dropped zeroes, marks,
type size, style, contrast, format, pattern, length and placement.
For each arm count wrong singleton readings at scores at least
0.99, and erroneous three-reader agreement using the exact boxes,
NFC text and 0.99 rule of study 83. Report two-value merges, blank
detections, code and script-specific word exactness separately.

Advance marks to a fresh research test only with a positive primary
lower bound and positive changes at all three seeds, no net loss on
both-capture digit-only, code, Bengali word or Latin word exactness,
and no increase in three-way high-score wrong agreement across single
amount captures. Report other arms without promoting them. The
existing reader remains the control. No result qualifies a service
or authorizes automatic numeric acceptance.

## Pre-fit amendment for foreground feasibility

The first training draft at `53d8b96` is withdrawn. Its specified
robust estimator frequently covered the paper texture. In one
18-pixel, low-contrast, seven-digit training slot, 209 of 256 proposals
were ineligible by the existing exclusions. All 47 eligible
proposals failed the joint location check. Each clean view had just
three valid boxes and neither JPEG view had any. Keep the private
failure receipt
`d53e126ae8baea2ee3a93fd8625ca7462b07c0f0e34ee7dcdca2964a081b39eb`.
The failed attempt produced no training package or fitted weights.

A separate [invented check](../../eval/print_amounts86_preflight.py)
crossed eight sizes, four styles, both contrasts and four script
patterns with a fixed eight-digit length. It tested each rectangle
with and without amount marks, clean and after one JPEG pass. The
table counts boxes at IoU ≥ 0.50 out of 256 per column.

| Estimator | Low clean | Low 52 | Low 82 | High clean | High 52 | High 82 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Robust | 204 | 98 | 89 | 208 | 124 | 109 |
| Original | 256 | 256 | 256 | 256 | 256 | 256 |

For **both training and observation** use the original
[Line.observe and Line.word](ink.py) on the uncorrected image, with
all cuts suppressed. One occupied extent is allowed. Preserve a
missed region as missing. All four training arms and their corresponding
observers must follow this version. Use fresh digit and paper seeds in
`amount86-train-2` with the same factor assignment digest
`0b784be808d57ff8b7d73f10738197718729d012fdd4c927850b5f784f854610`.
Retain the 116 historical exclusion lists. Replace an entire invalid
training source, including placement and paper, preserving the fixed
experimental factors. All other frozen choices, new development
inputs, denominators and advancement criteria stand. No observed
outputs or development localization results motivated this change.
This preflight supports construction only. It gives no estimate of
OCR accuracy or of field detection in natural documents.
