# Can whole-line spacing prevent false word splits?

## Frozen comparison · 17 December 2026

The [earlier blind comparison](PRINTED-BOUNDARIES.md) found substantially
more correctly read words but fewer complete lines after teaching the gap
classifier to recognize short spaces. Keep that blind set closed. This
study measures the effects of using nearby gaps and line-level statistics
on a [new set of invented lines](../finetune/printed_words/SPACING.md).
Every decision uses visible geometry and learned features. There is no
dictionary, script conversion, transcript correction or reference-text
input at inference.

**Primary comparison** is the change in complete positive lines for
context versus local. Require every word in order, with literal text
and one-to-one, text-blind bounding-box IoU of at least 0.5. Extras
invalidate the line. Also report precision and recall over every word,
empty and nonempty blanks, excess cuts, digit sequence accuracy, missing
zeroes, losses on ordinary spacing, whole lines at each length and warm
time. Compare every arm, including the original, on the same images.
Use [the previous paired estimator](../eval/boundary_trial.py) with 2,000
draws of complete source groups. Interpret intervals descriptively.
No operating point or service decision will be selected on test.

## Arms

1. **Parent** uses the original syllable-27 gap classifier.
2. **Narrow** uses its continuation on original and shortened spaces.
3. [**Relative**](../finetune/printed_words/relative_spacing.py) keeps
   all parent cuts. A new proposal from narrow must overcome the costs
   of an unusually small gap, short fragments and adjacent competing
   boundaries. A nearby wide parent cut prevents an additional split.
   This heuristic was developed on the earlier **development** data.
4. **Local** learns a new decision from a frozen narrow encoder, its
   score, normalized gap and neighboring ink run widths and edge flags.
   The same token is repeated in all five slots of each update.
5. [**Context**](../finetune/printed_words/line_context.py) substitutes
   the nearest token on each side, the line mean and a channel-wise
   maximum for four of those slots. Preserve a zero threshold. Keep
   padding out of every reduction and reassemble complete sequences
   even across 1,024-gap encoder chunks.

The last two arms have 157,249 allocated parameters each, matching
initial values, feature bytes and training order. Their effective
capacity differs. In local, the first five weight blocks in each
residual update act on the same vector and can be summed. The comparison
tests the complete implementation. It cannot isolate a context effect
at equal effective capacity. All five use robust foreground and the
same frozen CTC word reader, with the [one-batch lookahead](../finetune/printed_words/LINE-PIPELINE.md).

## Training

The [view builder](../finetune/printed_words/line_training_data.py)
at `c9d0cce` used only the original 33,792 training images. For each of
12,288 multiword lines use the original view, an earlier shortened view,
a moderate shortening and a within-line mixture of short and long gaps.
Clipping to the original width and rounding can leave gaps unchanged.
For other lines present one view if there is a cut candidate. Omit
zero-candidate lines from optimization. This changes the exposure
of multiword lines relative to previous training.

Every epoch used 63,370 line views, 1,072,137 gap presentations and
172,032 positive boundaries. Of the 43,008 true spaces, 43,000,
41,894 and 37,612 changed widths in the three altered views. No other
width changed. Neighboring changes still altered the masks for 63,360,
55,810 and 50,011 within-word positions. An independent reconstruction
counted 62,304 distinct mask-and-geometry sequences. Each alteration
affects classifier views only. The first two arrays reproduced the
previously verified training pair. All four matched between two CPU
environments.

The [trainer](../finetune/printed_words/train_context.py) at `4e3abe6`
ran 14 epochs of AdamW, unweighted binary cross entropy, batch 256,
seed 1217, 3,472 updates, peak learning rate 0.002. Both ran with
deterministic Torch settings. All 2,159,733 padding positions per
epoch were excluded. The final batch had 138 sequences. Both frozen
networks remained unchanged. The local and context arms took 22.16
and 28.81 seconds for optimization and an additional 2.44 and 2.45
seconds for frozen visual features. Both peaked at 2,428 MiB allocated
and 2,718 MiB reserved on one L40S.

Training used the original foreground, while all inference arms use the
new robust estimator. On the original nonblank training set this changed
7,204 masks, 1,679 extents and 261 gap counts. Robust foreground also
activated on 182 of 1,024 original training blanks. Those 182 produced
a single region with no candidate gap, so none of the five cut methods
can suppress it. Report blank performance on each corpus separately.

## Evidence and order

| Artifact | SHA-256 |
| --- | --- |
| Lab training input receipt | `98de356ec342a8aef1f7c6cfbd9fd19fd205d2ad50495294a78f17b62af264d5` |
| Permutations | `bb2e3160bc9971b998100bd19a695e486d8daa2fccdad0891a0f080df6a9d9b6` |
| Local weights | `475957a038be60762781b6103d7b355d235708297733c0e4cf0422aeaf502158` |
| Context weights | `52ce39ea044b279b943a8b82ddd8c512585ffdbe95e8658acfceec99d51bc3ee` |
| New split manifest summary | `d341b7fd6e9c7699187aa76cf3c8fc744cb4ba5269edf290e4906989c6c9c509` |

Use the same single reserved L40S, read-only sources and input mounts,
no network and fresh lab destinations. [Observe](../finetune/printed_words/observe_spacing.py)
at `4c953d3` in the order shown above. Parent and narrow must reproduce
all earlier development observations byte for byte. Collect **fit**
and seal the five run summaries. Verify the [CPU comparison](../eval/spacing_trial.py)
including recomputed foreground and relative decisions. Fit separate
[confidence estimates](SPACING-CONFIDENCE.md) and freeze their digest
before observing **test**. Use those fixed classifiers and estimators
with no tuning on either new split.

## Locked test results

**Context completed 105 fewer lines than local** on 4,608 positive
images. It gained 457 lines and lost 562. The difference was −2.28
percentage points with a descriptive 95% interval of −5.07 to +0.48.
It recovered 203 additional words out of 20,544, with 1,854 gains and
1,651 losses. That interval also included zero. There is no clear
complete-line improvement in the primary comparison.

Context found 470 more true spaces than local and introduced 454
additional false cuts. The extra cuts matter because a single unwanted
region invalidates a whole line. The two methods agreed on the text in
all 17,473 identical word boxes. Across the other comparisons at most
one shared box per pair changed text. The same recognizer can see
different crop batches when the proposed regions change.

### Recognition and location together

All arms returned zero regions on all 192 blank images and emitted
regions on every positive image. All 15,936 reference spaces contained
a candidate gap midpoint. The precision denominator is the number of
emitted regions. Recall uses all 20,544 reference words. Both require
the correct text in a matched region.

| Arm | Exact lines | Rate | Correct words | Emitted | Precision | Recall | F1 | Missed spaces | Extra cuts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 1,942 | 42.14% | 11,132 | 14,501 | 76.77% | 54.19% | 63.53% | 6,091 | 48 |
| Narrow | 1,558 | 33.81% | 14,257 | 24,122 | 59.10% | 69.40% | 63.84% | 1,336 | 4,914 |
| Relative | 2,649 | 57.49% | 14,912 | 17,795 | 83.80% | 72.59% | 77.79% | 3,027 | 278 |
| Local | 1,685 | 36.57% | 14,685 | 23,681 | 62.01% | 71.48% | 66.41% | 1,273 | 4,410 |
| Context | 1,580 | 34.29% | 14,888 | 24,605 | 60.51% | 72.47% | 65.95% | 803 | 4,864 |

Relative had the highest pooled line count. It gained 715 exact lines
and lost eight against parent. Its behavior depended strongly on whether
the spaces within each line were consistent.

| Arm | Regular | Middle | Narrow | Matched middle | Uneven | Gains / losses from middle to uneven |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 1,061 | 624 | 22 | 475 | 45 | 0 / 430 |
| Narrow | 473 | 403 | 290 | 275 | 227 | 26 / 74 |
| Relative | 1,061 | 870 | 483 | 689 | 51 | 1 / 639 |
| Local | 499 | 451 | 308 | 328 | 264 | 20 / 84 |
| Context | 441 | 407 | 312 | 297 | 258 | 32 / 71 |

The first three columns each use 1,152 images with 2–7 words. The last
three pair 960 images with 3–7 words by source group and paper, holding
the outer ink extent fixed. Relative missed 296 spaces on matched middle
and 1,646 on uneven. Its protection of ordinary spacing can also suppress
narrow proposals near a wide space. The aggregate difference does not
identify the cause of each miss. On regular multiword images context
lost 58 exact lines in total against local. On narrow images it gained
four in total despite finding 297 more true boundaries.

| Words per line | Positive images | Parent | Narrow | Relative | Local | Context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 192 | 190 | 165 | 184 | 163 | 162 |
| 2 | 576 | 349 | 368 | 502 | 355 | 318 |
| 3 | 768 | 319 | 339 | 447 | 368 | 287 |
| 4 | 768 | 302 | 247 | 424 | 278 | 244 |
| 5 | 768 | 272 | 151 | 383 | 178 | 221 |
| 6 | 768 | 257 | 170 | 359 | 200 | 193 |
| 7 | 768 | 253 | 118 | 350 | 143 | 155 |

### Numerals and script

The digit check counts a miss as incorrect. It retains script and order
while ignoring non-digits. For these test outputs the decimal-value and
literal digit success counts coincided. A dropped zero means that exactly
the first zero disappeared from the digit values. The last column counts
extra predicted regions containing digits, outside the gold denominator.

| Arm | Digit sequences / 5,964 | Leading-zero sequences / 2,292 | Dropped zero | Extra digit regions |
| --- | ---: | ---: | ---: | ---: |
| Parent | 3,319 | 1,308 | 0 | 859 |
| Narrow | 4,508 | 1,684 | 16 | 1,239 |
| Relative | 4,277 | 1,667 | 3 | 728 |
| Local | 4,565 | 1,710 | 4 | 1,178 |
| Context | 5,139 | 2,038 | 20 | 621 |

Context recovered 574 more digit sequences than local and dropped 16 more
leading zeros. On the 10,080 Bengali-script words, context recovered
8,678 and local 8,296. On 7,432 Latin-script words the counts were 3,718
and 4,282. Bengali-script counts include Bengali digits. Whole-word
success also requires correct non-digits and a matched box.

### Paired test differences

Each entry gives the first arm minus the second in percentage points
and the 95% interval from resampled source groups. The word measure is
joint recall. Only the first row was primary. The other comparisons
are descriptive, with no multiplicity adjustment.

| Comparison | Exact lines | Correct words |
| --- | ---: | ---: |
| Context − local | −2.28 [−5.07, 0.48] | +0.99 [−0.31, 2.32] |
| Context − narrow | +0.48 [−2.26, 3.10] | +3.07 [1.77, 4.35] |
| Context − parent | −7.86 [−10.83, −4.71] | +18.28 [16.54, 20.01] |
| Context − relative | −23.20 [−26.22, −20.13] | −0.12 [−1.70, 1.53] |
| Local − narrow | +2.76 [0.78, 4.69] | +2.08 [1.21, 2.92] |
| Local − parent | −5.58 [−8.44, −2.59] | +17.29 [15.49, 19.10] |
| Local − relative | −20.92 [−23.78, −18.11] | −1.10 [−2.66, 0.42] |
| Narrow − parent | −8.33 [−11.18, −5.47] | +15.21 [13.43, 17.04] |
| Relative − narrow | +23.68 [20.90, 26.43] | +3.19 [1.68, 4.70] |
| Relative − parent | +15.34 [14.15, 16.62] | +18.40 [17.57, 19.26] |

### Earlier splits and measured cost

The earlier development set informed the relative rule. Fit supplied
the confidence labels. Neither is an independent replication of the test.
Timings below cover one warm, ordered pass over 4,800 test images at
batch 32 on one L40S. They include preparation, lookahead and drain,
exclude setup, and do not measure service latency. Memory columns are
peak Torch allocator observations in MiB. Fixed arm order and changing
numbers of regions limit interpretation of small timing differences.

| Arm | Dev exact / 3,328 | Fit exact / 4,608 | Test seconds | Images/s | Allocated | Reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 1,769 | 2,049 | 9.328 | 514.6 | 300 | 1,612 |
| Narrow | 1,408 | 1,885 | 9.896 | 485.0 | 434 | 1,634 |
| Relative | 2,505 | 2,757 | 9.566 | 501.8 | 336 | 2,248 |
| Local | 1,464 | 2,014 | 9.998 | 480.1 | 434 | 1,628 |
| Context | 1,408 | 1,836 | 10.058 | 477.2 | 434 | 2,134 |

### Independent CPU review

The review matched both training reports and weight digests, the paired
training evidence, source pins, all 15 observer summaries and projected
predictions. The 13,056 images across development, fit and test shared
no PNG hashes, decoded rasters, source groups, nonempty full-line labels
or normalized word families across splits. These checks cover the three
splits. Exclusions against older sources rely on the renderer audit above.

The review replayed the pinned foreground implementation and relative
rule on the saved inputs and decisions. A separate rational-IoU assignment
and scoring implementation reproduced all 1,000 arm-by-stratum summaries
and all 30 paired comparisons, including the 2,000-draw intervals. The
review did not rerun the neural networks. The common typefaces and
synthetic construction restrict these conclusions to the measured data.
See the [separate confidence results](SPACING-CONFIDENCE.md) for the
errors remaining among high-scoring predictions.

| Reviewed artifact | SHA-256 |
| --- | --- |
| Development report | `9bca89fb9551913a7fb90b0b73b0726459e0a55bc1b27d7a2174d2a94ff73539` |
| Fit report | `847bca3e6021d8b2b2530bb9d25fa595dda921dc43fdbe543d33b540457955f2` |
| Test lock | `3dea4ff7c235aab1d6339829daa981a38cdb337c37d990889505d5eb58f0eb86` |
| Test report | `c7165805042207c09519eefa5cbb5213b162399a34a51b1905bea1dcff00360b` |
