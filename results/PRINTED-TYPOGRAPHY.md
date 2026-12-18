# What the printed reader learned from two more Latin fonts

**Exact natural multi-letter readings improved from 88.09% to 95.56%**
with equal weight per source. All three seeds improved. Most gains
came from Lato. Both original Noto families regressed and the
compressed fields had more high-scoring errors. Keep the existing
reader as the comparison. This is evidence for varying fonts in
training, with further work needed to preserve accuracy on familiar
faces and to read tightly spaced digits.

## Fair comparison

The [paired fit protocol](../finetune/printed_words/TYPE63.md) used
one Latin letter per training code, with the same 73,728 rehearsal
examples, 12,288 supplementary codes and 2,688 updates per model.
The Diverse arm replaced Noto Sans with Lato or Noto Serif with
Liberation Serif on the Latin runs in 6,144 examples. The other half
were identical. Varying typography changed subsequent glyph positions
and changed the frame count on 4,616 examples. Only the audited
second draft of the training set ran. Each seed used the same initial
reader, cuts, target order, weights, shuffle and random streams in
both arms. All six final checkpoints were sealed before observation.

The [unseen codes](TYPE63-FIELDS.md) used **known single-value
rectangles**. All 152,640 observations had the expected extent. There
were 25,440 distinct images, including repeated views of each of 480
sources. Different sources have different numbers of applicable font
combinations. The percentages below average within source first.
Dividing pooled counts by their denominators gives a different measure.
Percentile intervals keep all views and seeds together within 2,000
paired source resamples. They condition on the three fits.

| Exact reading | Observations per arm | Noto → Diverse | Gained / lost | Source-weighted change in points | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural, multiple letters | 30,240 | 26,770 → 28,907 | 2,518 / 381 | 7.47 | 6.48 to 8.52 |
| Natural, numeric only | 7,920 | 7,287 → 7,859 | 581 / 9 | 5.92 | 5.10 to 6.75 |
| Condensed, multiple letters | 30,240 | 21,293 → 23,660 | 3,508 / 1,141 | 8.48 | 7.25 to 9.69 |
| Condensed, numeric only | 7,920 | 5,623 → 6,641 | 1,153 / 135 | 10.64 | 9.19 to 12.01 |

The primary changes at seeds 1217, 1218 and 1219 were +7.85, +8.01
and +6.55 points. Correct counts went from 8,892 to 9,639, 8,872 to
9,637 and 9,006 to 9,631 respectively of 10,080. Across sources 288
improved, 46 regressed and 146 were unchanged. Requiring all three
lettered variants correct together improved from 8,156 to 9,111 of
10,080 natural combinations and 5,563 to 6,421 condensed combinations.

## Where the change occurred

| Latin family, natural multi-letter | Noto → Diverse out of 7,560 | Gained / lost | Change in points | Interval | Wrong with score ≥0.99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lato | 5,307 → 7,114 | 1,837 / 30 | 25.64 | 22.60 to 28.60 | 319 → 62 |
| Liberation Serif | 6,737 → 7,311 | 634 / 60 | 7.71 | 5.82 to 9.66 | 129 → 13 |
| Noto Sans | 7,336 → 7,195 | 27 / 168 | −2.08 | −3.10 to −1.26 | 38 → 57 |
| Noto Serif | 7,390 → 7,287 | 20 / 123 | −1.38 | −2.18 to −0.64 | 23 → 58 |

Both added faces were also in development. Of 581 numeric gains, 565
came from Lato. Pure Bengali numbers went from 695 to 691 of 720
natural readings and 436 to 419 condensed. The intervals include zero.
The corresponding multi-letter effects with Bengali digits only were
+1.10 and −1.09 points, also inconclusive.

On natural lettered fields, moving the second letter from remote to
adjacent changed exactness by −0.12 points for Noto and +0.16 for
Diverse. Both variants improved with varied training, by 7.48 and
7.76 points respectively. Four-letter cases improved by 7.17. Under
condensation multi-letter exactness fell 18.20 points for Noto and
17.19 for Diverse relative to natural rendering. Condensation also
changes ink height and interacts with the input width cap.

## Numeric and ordinary-word risks

* Natural multi-letter focal digit exactness rose from 29,367 to
  30,164 of 30,240, with 837 gains and 40 losses. Exact digit
  subsequences rose from 27,731 to 29,509. All 7,560 designated
  leading prefixes stayed intact. On the condensed versions correct
  prefixes went from 7,488 to 7,518.
* Of 381 formerly correct natural codes lost, 244 had an incorrect
  digit subsequence and 16 scored at least 0.99. Among 1,141 condensed
  losses, 777 had incorrect digits and 91 scored at least 0.99.
  Natural script-only field errors rose from four to seven and
  letter-to-digit events from 510 to 536. Condensed counts rose from
  51 to 70 and 1,698 to 2,141.
* Natural multi-letter errors with scores at least 0.99 fell from
  509 of 21,511 such readings to 190 of 24,240. Condensed errors
  rose from 680 of 11,562 to **897 of 13,412**. A raw CTC score
  does not establish the probability that a word is correct.
* On repeated ordinary controls, 14,096 → 14,098 of 14,208 words
  and 6,044 → 6,046 of 6,144 lines were correct. The four word
  losses all introduced digits into Latin words. Previously correct
  Latin retention fell from 3,158 to 3,154 of 3,159. Exact digit
  sequences remained 5,646 of 5,664 and no blank yielded text.
  On the substitution probe 29 more answers failed with no offsetting
  gains (−0.94 points, −1.53 to −0.45). Ordinary and lookalike
  intervals include zero. Mixed and full-number controls were unchanged.

## Execution and verification

One isolated L40S performed the six fits in 371.56 seconds of measured
training, 61.57–62.16 per fit. Peak allocated and reserved memory
were 2,304.21 and 2,380 MiB. At batch 32 the six field passes took
10.005–10.058 seconds each with peak allocation 102.61 MiB. These
are offline observer timings. No page detection, transport or user
latency was measured. An independent implementation checked all
checkpoint tensors, crop pixels, controls, 374 scoring subsets, 24
within-arm comparisons and both joint outcomes against the
[study aggregate](../eval/type63_study.py). No discrepancy was found.

| Private artifact | SHA-256 |
| --- | --- |
| Replacement training stage | `9be9fb5727995d5c09389270f9a79a7480b3c00fbfed067227feed6b21d314f0` |
| Development stage | `36175306e4e73f48d1ac49a5ca0805b18b1c4ce1237c89524ec4d1f3363570b0` |
| Six checkpoints | `95acd0987ccdad94a3f51c3c51c865ee039d4b433a76d92e0e52b3cc423009c3` |
| Aggregate | `dc1a58999d9916bf6a07fda74244d87e35b4fe36c4161beab1a2c4de1ce6095f` |
