# Withholding unreliable handwritten number fields

**A classifier trained with one misplaced symbol withheld many more false
answers.** On fields with one letter among handwritten Bengali digits,
the repeat-matched classifier let 419 of 738 repeated readings through.
The single-intrusion classifier let 34 through. This change also withheld
125 more correct numbers overall. Even after filtering it returned
1,194 wrong readings on genuine number fields and 215 readings on
controls. Neither the classifier nor a high transcription score makes
this a safe automatic decision.

## What the classifier can change

Use a caller-supplied rectangle. Keep each frozen
[varied-paper reader](HAND-NUMBERS.md) and its original transcription
and CTC score. The classifier sees the same pixels and can refer the
field for review. No transcription is repaired. A returned answer
requires both a nonempty reading and a classifier sigmoid at or above
the stated cutoff. Without a classifier every nonempty reading passes.

The [preregistered design](../finetune/hand_numbers/ROUTING.md) matched
all initial tensors, shuffles, paired scales and updates within seed.
The [three training sets](../finetune/hand_numbers/DISTRACTORS.md) share
the original 62,944 digit strings and 8,992 blank backgrounds. Distinct
replaces each number with distinct non-target symbols. Repeat preserves
repeated slots. Intruder keeps Repeat except for 26,976 multi-digit
examples in which one slot of a genuine number becomes a non-target.
The latter contrast changes both the type of negative and the number of
wholly unrelated strings seen in training.

The [new development panel](HAND-ROUTE-PROTOCOL.md) contains 41 BPS
sheets, each contributing 14 pairs under three conditions. All 3,444
fields were read by every model. The two sides share paper and layout.
There are 1,722 true numbers and 1,722 controls, of which 246 have a
single handwritten letter among digits. Totals below pool the same
images over seeds 1217, 1218 and 1219. For each seed all classifiers
received identical crops and returned identical raw text and CTC scores.
The smaller or fainter writing comes from resized isolated masks on
synthetic paper. No customer documents entered the study.

## Primary comparison at 0.50

| Policy | Correct numbers / 5,166 | Wrong numbers / 5,166 | Controls read / 5,166 | Mixed controls read / 738 | Exact among returned | Referred / 10,332 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No classifier | 3,754 | 1,378 | 4,164 | 730 | 40.38% | 1,036 |
| Distinct | 3,718 | 1,346 | 913 | 450 | 62.21% | 4,355 |
| Repeat | 3,685 | 1,315 | 754 | 419 | 64.04% | 4,578 |
| Intruder | 3,560 | 1,194 | 215 | 34 | 71.64% | 5,363 |

The **primary difference** was −52.17 percentage points in mixed
controls read, Intruder minus Repeat. The paired 95% interval was
[−60.03, −44.44]. Intruder withheld 387 formerly delivered mixed
readings but returned two new ones. It returned fewer mixed controls on
39 sheets and tied on two. Across all controls the change
was −10.43 points [−11.90, −8.94], with 588 withheld and 49 new.
On true numbers it lost 161 correct reads and recovered 36. That is
−2.42 points [−3.77, −1.41] on exact number fields. The new classifier
also withheld more wrong positive readings, −2.34 points [−3.16, −1.64].

At each draw resample the 41 sheets, keeping positives, negatives, all
views and all fitted seeds together. Use 10,000 draws, seed 1217. These
intervals describe variation across the current sheets given these fits.
Balanced synthetic prevalence makes delivery precision specific to this
panel. The additional thresholds and comparisons are descriptive.

| Controls receiving any text, each / 738 | None | Distinct | Repeat | Intruder |
| --- | ---: | ---: | ---: | ---: |
| Handwritten Bengali letters | 734 | 34 | 27 | 20 |
| Printed ASCII digits | 723 | 144 | 87 | 53 |
| Printed Latin letters | 711 | 73 | 47 | 25 |
| Printed Bengali letters | 731 | 7 | 5 | 1 |
| Geometric marks | 397 | 113 | 102 | 69 |
| Blank paper | 138 | 92 | 67 | 13 |
| Number with one handwritten letter | 730 | 450 | 419 | 34 |

The joint group outcome requires all three views of the number exact
and all three controls withheld. Across 1,722 repeated groups, counts
were 140 with no classifier, 561 for Distinct, 575 for Repeat and 600
for Intruder. The latter change over Repeat was +1.45 points [−0.17,
+2.96]. The mixed-control improvement did not yield a clear improvement
on this harder joint outcome.

## Quality and coverage

A higher review cutoff discarded many more valid readings. At 0.99,
Intruder lost 1,229 of the 3,754 correct raw readings. It still delivered
561 incorrect transcriptions and 42 controls. The classifier score and
CTC score describe different events. A high value of either is
insufficient evidence on its own.

| Classifier | Cutoff | Correct numbers | Wrong numbers | Controls read | Mixed read | Fraction returned | Exact among returned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Distinct | 0.90 | 3,671 | 1,305 | 650 | 374 | 54.45% | 65.25% |
| Repeat | 0.90 | 3,619 | 1,239 | 495 | 327 | 51.81% | 67.61% |
| Intruder | 0.90 | 3,244 | 984 | 109 | 18 | 41.98% | 74.80% |
| Distinct | 0.99 | 3,577 | 1,217 | 412 | 293 | 50.39% | 68.71% |
| Repeat | 0.99 | 3,487 | 1,085 | 295 | 225 | 47.11% | 71.65% |
| Intruder | 0.99 | 2,525 | 561 | 42 | 4 | 30.27% | 80.72% |

Of 3,200 nonempty raw readings scored at least 0.99 by CTC, 597 were
wrong. Intruder at 0.50 still delivered 110 errors among 2,583 such
readings. These counts exclude empty transcripts, which are referrals.
The five empty but high-scoring reads on positive fields remain misses.

### Where the losses occur

| Slice, 1,722 positives each | Exact without filter | Exact with Intruder at 0.50 | Wrong positives returned | Controls read | Mixed read / 246 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1217 | 1,372 | 1,303 | 296 | 67 | 13 |
| 1218 | 1,000 | 952 | 632 | 92 | 12 |
| 1219 | 1,382 | 1,305 | 266 | 56 | 9 |
| Normal | 1,527 | 1,456 | 185 | 37 | 7 |
| Faint | 1,464 | 1,391 | 239 | 69 | 10 |
| Small | 763 | 713 | 770 | 109 | 17 |

Seed and view rows are two breakdowns of the same observations. Small
writing was especially difficult for the original recognizer. One seed
accounted for all 138 raw and 13 remaining false blank readings. Keep
all seeds for follow-up work on scale and paper brightness.

## Reproduction record

All nine 342,577-parameter classifiers ran on one L40S in isolated
offline processes. Each trained on 134,880 inputs for 12 epochs, 6,744
updates. The training loops took 39.56–40.73 seconds each, 361.73
seconds total. Peak training allocation was 2,306 MiB and reservation
2,434 MiB after staging. Each combined recognizer and classifier pass
took 0.223–0.226 seconds for 3,444 already prepared crops at batch 128.
Peak allocation was 366.4 MiB with 514 MiB reserved. The measured rate
of 15,369 crops/s includes pixel transfer, CTC scoring and classifier
readback. It excludes PNG loading, resize, model loading, warmup, output
writing and any application work.

See [training](../finetune/hand_numbers/route_fit.py) at `41b40b0`,
[blind inference](../finetune/hand_numbers/route_read.py) at `4ffdd35`,
[metrics](../eval/hand_route_metrics.py) at `5af09ca` and
[run authentication](../eval/hand_route_study.py) at `dce54ed`.
The blind inputs were transferred after all nine final checkpoints
were sealed. Independent reconstruction matched 18,440 counts, 4,650
rates, 75 paired gain and loss comparisons and 135 intervals. No
recognizer selection, word-box claim or release.

| Record | SHA-256 |
| --- | --- |
| Three frozen readers plus earlier controls | `82efcf7061d6b394b29a7237516368290ffe364dc5e42bcf6ebcf2711dd32bce` |
| Nine model lock | `c655038109630b687a92983c0d4f1cc6543838fd55a804cd73c84b402bb7a78d` |
| Input manifest | `1b1b5b43520551a72e45f41fd66de34310c20679f2ecd26ef1936008b84eab0e` |
| Identical fitted pixels | `8b8be972ccd01b7967dcdc5b41e2bc6be65614ae245cd96c6ca5d37f306d79b3` |
| Aggregate output | `f32a250d867393cf9403ebbf20ad69b90b7ab308866cc397625e0ee3cada4a10` |
