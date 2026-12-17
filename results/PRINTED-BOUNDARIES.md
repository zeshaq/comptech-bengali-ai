# Word boundaries under tight spacing and weak ink

## Prospective comparison · 17 December 2026

The original scratch model often missed faint [independent lines](PRINTED-EVIDENCE.md)
or merged tightly spaced [validation words](PRINTED-CONFIDENCE.md).
Those sets are closed. This study uses new invented inputs. Its primary
comparison is the [combined mask and gap view](../finetune/printed_words/ADAPTIVE-BOUNDARIES.md)
against the original on the same blind crops. Keep the two individual
changes as controls. All four use the same checkpoint, including the
learned gap classifier, original zero-logit boundary and greedy CTC.
There is no confidence filter or automatic correction.

**Second comparison after development.** Train the boundary classifier
on shortened spaces and compare it with a continuation on unchanged
training images for the exact same number of updates. Hold the reader
weights fixed. Cross both heads and the original head with the adaptive
mask alone and a new foreground and contrast estimator. Compare the new
training to its replay control under the same new estimator. Retain the
original head and both masks to identify trade-offs. Use the original
gap context for all six. Reuse the existing mask-only result for the
overlap. Keep this analysis separate from the original four modes.
Report every arm. No new model receives a release decision or a
transferred calibration.

## Inputs and denominators

The [generator](../finetune/printed_words/boundary_render.py) at
`3ddc889` uses the pinned RAQM environment and eight Noto font files
from the [confidence study](../finetune/printed_words/CONFIDENCE.md).
Group by an original sequence of zero to seven words. Reserve spelling
families by hash, ignoring case, exterior punctuation, numeral script,
grouping and initial zeroes in the family key only. Rebuild the prior
generator's families and exclude them. Check earlier training word
variants against digests and complete nonempty lines and PNGs against
the prior opaque inventories. This is a check on supplied sets only.
Common letter sequences, fonts and invented word components can recur.

| Quantity | Development | Blind |
| --- | ---: | ---: |
| Original groups | 512 | 1,536 |
| Distinct word families | 1,792 | 5,376 |
| Images | 3,456 | 10,368 |
| Positive / blank images | 3,328 / 128 | 9,984 / 384 |
| Reference words | 14,080 | 42,240 |
| Reference interword spaces | 10,752 | 32,256 |
| Digit-bearing words | 4,012 | 12,540 |
| Words containing virama | 2,088 | 6,156 |

* Cross plain or marked paper, strong or weak ink, and regular or
  narrow spacing. Omit the spacing change for one word and omit both
  spacing and ink changes for blanks. Every length and treatment cell
  has 64 development and 192 blind images. Compare spacing only on
  multiword lines. The original sources are the sampling units.
* The plain background has grayscale 222–250. Weak ink subtracts
  29–56 levels. The darkest possible plain weak pixel is 166, beyond
  the original foreground threshold ceiling of 155. This deliberately
  tests an extreme failure. It cannot estimate moderate contrast or
  frequency of low-contrast documents in practice.
* Marked backgrounds add shading, noise and one of a rule, dust,
  frame or crease. The shading and noise depend on image width.
  Tightening spacing on marked views also changes the exact backdrop.
  Varying the ink strength can move a measured edge by a pixel. Use
  each rendering's own reference bounds.
* An independent pixel reconstruction checked all 13,824 images and
  every one of the 56,320 original positions, including spacing, blank
  pixels, masks, fonts, placement, exact half-open edges and duplicates.
  Actual observed narrow spaces span 1–8 pixels and regular ones 6–24.
  Each individual positive gap shrank in its own pair.

| Artifact | SHA-256 |
| --- | --- |
| Stage summary | `ee059c13cda8cbcd80b051898dba00cd0dc93214daf4e5954c4d44bc2f6e6f45` |
| Development blind inputs | `cb262e2b84dd14ffca3644d4f43838f2699190d5c7953029012bb8cd99971601` |
| Development references | `762519dff9c14e39d853b4b453b921fc303ea7388d6b249c60c1af9b091da7dd` |
| Blind inputs | `4d34459cfac730bf40d3050ba3d8dd24eeeb9d385a47c24e3ec0d640ef3bdb04` |
| Blind references | `401b88d01cb7c6df793048fc03f46d987d74d3a02b83ef8fb81cb2d85cd3918e` |

## Scoring

The [evaluator](../eval/boundary_trial.py) at `6763f16` binds all four
summaries before reading labels, verifies projected observations,
recomputes the masks and checks cut counts and word rectangles. It
requires the original batch 32 and a common L40S. Its primary endpoint
is an exact, located word over **all reference words**, using text-blind
one-to-one IoU ≥ 0.5. Exact lines require every original word in
position and order, no extras and literal equality. This metric does
not add a separate line extent test. Count extra words, blanks,
digit-bearing words, leading zeroes and script-only digit changes.
Digit diagnostics use decimal subsequences. Record paired gains and
losses. For a descriptive interval draw whole groups with replacement
2,000 times with NumPy seed 1217, retaining all their views. Use sorted
entries 50 and 1,949 of the pooled percentage point changes, zero-based.

A secondary diagnostic counts a reference space when an observed
column gap spans its midpoint. Count at most one midpoint per gap.
A wide gap can span several due to missed ink. Midpoint coverage alone
does not establish precise word boundaries.

## Development results

| Mode | Correctly read and located | Missed / wrong / extra | Complete lines | Blanks empty | Exact digit sequences | Warm seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2,538 | 11,323 / 219 / 3,431 | 579 | 80 | 719 | 4.47 |
| Mask only | 5,140 | 8,415 / 525 / 2,434 | 1,134 | 128 | 1,465 | 9.29 |
| Gap only | 3,059 | 10,712 / 309 / 3,409 | 639 | 80 | 844 | 4.74 |
| Both | 6,217 | 7,134 / 729 / 2,390 | 1,256 | 128 | 1,729 | 9.43 |

The combined change recovered 3,698 words and lost 19 versus original.
It gained 690 lines and lost 13. The paired increases were 26.13 points
for words (95% interval 24.96–27.37) and 20.34 points for lines
(19.00–21.70). On strong, regular plain views it fell from 429 to
422 exact lines out of 448. Extra digit-bearing regions increased from
394 to 534, and four multi-digit words lost an initial zero. Unmatched
digit-bearing emissions are distinct from matched readings that acquired
digits. The latter rose from 31 to 94. Timings include image load,
segmentation and recognition. The number of emitted words changed.

An independent integer-IoU replay reproduced all counts and paired
intervals. The original mode produced byte-identical observations to the
unchanged observer on all development images. Among 3,620 crops with
identical image and rectangle across original and combined modes, five
had different readings. Word batch composition can change. Those five
did not change exact word scores. Development lock SHA-256
`ecd3751bd39785eaf0ceb0841992eb6d16255940634cdeb67ec2b5c0e57c260c`,
report `4789c3798c7619a9a8676cf673b7b9c5b4b00ad744c9d57e63731b6c51618d7f`.
