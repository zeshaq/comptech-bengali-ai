# Paper borders and zoom on handwritten number fields

**The background outside a field changed what the reader saw.** Replacing
white padding with the paper's border median removed all 138 nonempty
answers on 246 blank controls from reader 1218. Keeping white padding
but centering on detected ink raised small-field accuracy from 763 to
1,582 of 1,722 readings. Applying both changes still gave a number on
every control that mixed a letter with handwritten digits when the
classifier was disabled.

Retain the combined change as a development comparison. A model needs to
recognize the wrong type of field even after its contents are magnified.
These results cannot support automatic acceptance or a new threshold.

## Design and paired results

The [factorial diagnostic](../finetune/hand_numbers/PADDING.md) follows
the [original control failures](HAND-ROUTING.md). It reuses the same
[3,444 development crops](HAND-ROUTE-PROTOCOL.md) from 41 BPS2025 v3
sheets. Each of 574 groups contains one positive and one negative in
three views. Three frozen readers make 5,166 positive readings and
5,166 control readings per mode. Their nine original classifiers
remain fixed. This is a post hoc diagnostic. The two primary contrasts
were fixed before rerunning the images.

The full-image control fits the entire source into the reader canvas.
The ink version fits the detected extent and resizes the original paper
once. It retains the same padding policy if detection is inconclusive
or the projection is unsafe. The two padding options fill uncovered
canvas with white or with the median source border color. No predicted
digit, field label or classifier output affects the transform.

| Raw reader | Normal / 1,722 | Faint / 1,722 | Small / 1,722 | Exact / 5,166 | Wrong nonempty | Control reads / 5,166 | Mixed / 738 | Blanks / 738 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full, white | 1,527 | 1,464 | 763 | 3,754 | 1,378 | 4,164 | 730 | 138 |
| Full, border | 1,653 | 1,621 | 894 | 4,168 | 955 | 3,971 | 729 | 0 |
| Ink, white | 1,565 | 1,516 | 1,582 | 4,663 | 501 | 4,177 | 738 | 138 |
| Ink, border | 1,684 | 1,663 | 1,679 | 5,026 | 138 | 4,014 | 738 | 0 |

* **Blank controls, reader 1218.** Border padding removed 138 nonempty
  answers and introduced none. The change at full size was −56.10
  percentage points [−64.63, −47.15]. The other two readers had no
  blank answers to remove. On blanks, zoom always fell back.
* **Small positive fields, all readers.** With white padding, zoom gained
  866 correct readings and lost 47. The change was +47.56 points
  [43.55, 51.39]. Zoom added 45.59 points with border padding.
* **All positive fields.** Ink with border versus full with white
  gained 1,302 and lost 30 exact answers, +24.62 points [22.76, 26.42].
  The effect of border padding at ink scale minus its effect at full
  scale was −0.99 points [−1.99, −0.06]. Each change improved the
  initial result, but simply adding both improvements overstates the gain.

These are nearest-rank paired 95% intervals over 10,000 common draws of
41 whole sheets with replacement. The draws keep all fields, views,
conditions and seeds together. They condition on the existing fitted
readers, synthesized backgrounds and chosen development sheets.

## What passes the classifiers

Each row compares full white → ink with border. A nonempty answer
requires the classifier score to reach its stated cutoff. A refusal
on a positive remains a miss. On negatives, any answer is an error,
even on perfectly legible printed digits. A complete group requires all
three positive answers exact and all three controls withheld. Each
group is evaluated once per seed. The final column counts mistakes
among returned readings with a separate raw CTC score of at least 0.99.

| Classifier | Exact positives / 5,166 | Wrong positives | Controls read / 5,166 | Mixed read / 738 | Complete / 1,722 | High CTC errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 3,754 → 5,026 | 1,378 → 138 | 4,164 → 4,014 | 730 → 738 | 140 → 326 | 597 → 986 |
| Distinct 0.50 | 3,718 → 5,011 | 1,346 → 135 | 913 → 599 | 450 → 510 | 561 → 1,394 | 236 → 328 |
| Distinct 0.90 | 3,671 → 4,999 | 1,305 → 134 | 650 → 499 | 374 → 449 | 568 → 1,437 | 195 → 291 |
| Distinct 0.99 | 3,577 → 4,966 | 1,217 → 133 | 412 → 401 | 293 → 374 | 550 → 1,460 | 147 → 243 |
| Repeat 0.50 | 3,685 → 5,010 | 1,315 → 137 | 754 → 544 | 419 → 475 | 575 → 1,415 | 204 → 320 |
| Repeat 0.90 | 3,619 → 5,000 | 1,239 → 134 | 495 → 454 | 327 → 412 | 562 → 1,453 | 172 → 272 |
| Repeat 0.99 | 3,487 → 4,945 | 1,085 → 128 | 295 → 343 | 225 → 319 | 522 → 1,464 | 134 → 228 |
| Intruder 0.50 | 3,560 → 4,935 | 1,194 → 133 | 215 → 99 | 34 → 49 | 600 → 1,522 | 110 → 94 |
| Intruder 0.90 | 3,244 → 4,829 | 984 → 126 | 109 → 62 | 18 → 32 | 508 → 1,503 | 82 → 82 |
| Intruder 0.99 | 2,525 → 4,625 | 561 → 105 | 42 → 41 | 4 → 24 | 326 → 1,412 | 49 → 68 |

With Intruder at 0.50, the combined change introduced 30 mixed-field
answers and removed 15, +2.03 points [−0.54, +5.01]. At 0.99 it
introduced 21 and removed one, +2.71 points [0.27, 5.69]. The change
in total false answers at 0.99 was just −0.02 points [−0.48, 0.50],
hiding this shift in the kinds of mistakes. At the 0.50 setting
the 99 control answers split into 49 mixed, 19 handwritten letters,
12 marks, ten ASCII numbers and nine Latin letters. No blank or
printed Bengali-letter field produced an answer there.

## A separate check of agreement

The [agreement diagnostic](../eval/field_padding_consensus.py) counts
each of the 3,444 inputs once. Require three identical, nonempty
readings, each with Intruder and CTC scores ≥ 0.99. Count every
misread positive and every delivered negative. This is a retrospective
stress check, without changes to the trial or routing policy.

| Mode | Identical nonempty | Both scores high on all three | Correct | Wrong |
| --- | ---: | ---: | ---: | ---: |
| Full, white | 1,183 | 298 | 294 | 4 |
| Full, border | 1,677 | 902 | 891 | 11 |
| Ink, white | 1,519 | 624 | 614 | 10 |
| Ink, border | 1,955 | 1,371 | 1,354 | 17 |

The 17 common errors include 11 misread positives, four mixed inputs
and two Bengali handwritten letter fields. The readers share training
sources and preprocessing. Agreement among them can preserve an error.

## Geometry, cost and replay

All 3,198 nonblank inputs supplied a usable extent. No detected pixel
was discarded and no detected extent touched the source edge. There
was some paper cropping on 3,185 inputs. The weaker diagnostic mask
lost 66,810 points on 3,051 inputs. It includes texture. An independent
paper comparison on the 246 matched blank pairs found all 642,178 darker
source points retained. Among the 1,476 other pairs neither side lost a
point darker than its counterpart at that location. This comparison can
miss ink where darkness coincides, and the masks may miss faint strokes.

Preparing all four versions on CPU took 7.30–7.41 seconds per seed.
On one L40S the per-mode loop for one reader and its three classifiers
took 0.287–0.369 seconds for 3,444 fields, exclusive of loading,
preparation and warmup. Peak allocation was 369 MiB and peak reservation
516 MiB. These figures describe offline batches.

The [observer](../finetune/hand_numbers/field_padding.py) at `406279d`
and [verifier](../eval/field_padding_study.py) at `8814a9a` reproduced
all nine original files byte for byte. Each reader returned identical
transcripts and scores across its three classifiers. Independent review
matched 73,760 count cells, 18,600 rates and 1,140 intervals. Two
Pillow environments reproduced the prepared arrays. Replay locally in
the private protocol environment. Keep the earlier reference and
prediction files unchanged.

```sh
python3 -B eval/field_padding_study.py "$LAB" | sha256sum
python3 -B eval/field_padding_consensus.py "$LAB" | sha256sum
```

| Private evidence | SHA-256 |
| --- | --- |
| Original classifier lock | `c655038109630b687a92983c0d4f1cc6543838fd55a804cd73c84b402bb7a78d` |
| Four-mode analysis | `de95bee1369d035758d9b1a8ec6b39454a7bcce511941c0d26f3c2a844726f64` |
| Agreement check | `1b2c8425cc12ea7b9529a2608717b85f9a33f9372a97b1406d7568ddb092233d` |
