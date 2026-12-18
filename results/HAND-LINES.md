# Learning Bengali handwriting in logical or visual order

**Keep ordinary Bengali code point order for the next line model.**
Moving three vowel signs toward their printed positions led to 28 more
grapheme edits across three paired fits on 564 less familiar lines.
The difference was small relative to variation between writer folders.
Conjunct recall fell by 1.55 percentage points, with losses in seven
of eight folders. The alternative did get 16 more whole lines exactly
right after normalization. It lost 104 previously exact readings while
gaining 120.

## Comparison

This is an internal development experiment on the training part of
[BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4) by Md Ataur Rahman
et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [attribution, transformations and split](../finetune/hand_lines/DATA.md).
The models started from scratch. Of 11,936 verified training lines,
11,234 from 127 writer folders went into fitting. We reserved eight
other folders, 702 lines, before training. Writer folders are a proxy
for identity. No external validation or test partition entered the trial.

Of the 702, 84 have literal transcripts seen in fitting. Our
**primary 564** exclude shared normalized five-word windows and matches
of whole shorter phrases. Familiar shorter sequences remain possible.
364 contain a word absent from fitting. The one line containing an
unseen code point stayed in both denominators. All six models missed it.

The [training plan frozen before fitting](../finetune/hand_lines/PILOT.md)
used identical images, initialization, width buckets, shuffled schedules
and augmentation draws within each seed. The [alternative labels](../finetune/hand_lines/ORDER.md)
use three extra symbols and a deterministic inverse after CTC collapse.
The logical model has the same 165 outputs. Every model completed 64
epochs, 11,456 updates and one final save with no validation feedback.
We sealed all six before decoding the anonymous images with batch 32,
FP32 and greedy CTC. We retained every output.

## Less familiar wording

Counts aggregate three readings of each line. The last column gives
reordered minus logical in percentage points with a paired 95% interval.
Low error rates and high exact-match and recall rates are preferable.

| Measure | Denominator | Logical | Reordered | Change in points [95%] |
| --- | ---: | ---: | ---: | ---: |
| Grapheme edits | 49,356 | 5,325 (10.79%) | 5,353 (10.85%) | +0.057 [−0.140, +0.335] |
| Code point edits | 78,162 | 6,856 | 6,921 | +0.083 [−0.181, +0.245] |
| Word edits | 12,528 | 3,193 | 3,232 | +0.311 [−0.229, +0.895] |
| Exact raw lines | 1,692 | 382 | 391 | +0.532 [−1.056, +2.761] |
| Exact normalized lines | 1,692 | 395 | 411 | +0.946 [−0.526, +3.081] |
| Conjuncts recovered | 3,678 | 2,884 | 2,827 | −1.550 [−3.020, −0.510] |
| All digits in order, value only | 225 | 191 | 181 | −4.444 [−17.021, 0.000] |
| All digits including script | 225 | 138 | 131 | −3.111 [−11.905, 0.000] |
| Invented digits on lines without digits | 1,467 | 17 | 14 | −0.204 [−0.969, +0.195] |

Four folders had fewer grapheme errors and four had more. Across the
1,692 paired readings, 503 improved, 513 worsened and 676 tied in edit
count. The [scorer](../eval/line_pilot.py) applies handwriting
normalization once on each side before grapheme scoring. NFC-only
exact counts equaled literal counts. The digit endpoint compares every
decimal digit in sequence, retaining zeroes. It ignores separators and
does not establish correct dates or field boundaries.

| Seed | Grapheme edits / 16,452 | Exact normalized / 564 | Conjuncts / 1,226 | Digits with script / 75 |
| --- | ---: | ---: | ---: | ---: |
| 1217 | 1,780 → 1,776 | 129 → 134 | 969 → 943 | 44 → 46 |
| 1218 | 1,750 → 1,771 | 131 → 136 | 952 → 948 | 43 → 44 |
| 1219 | 1,795 → 1,806 | 135 → 141 | 963 → 936 | 51 → 41 |

Conjunct recovery declined across all five measured classes. The largest
loss in counts was ra-phala (596 → 576 of 720), followed by reph
(361 → 349 of 456), ya-phala (614 → 604 of 756), other two-consonant
forms (1,249 → 1,240 of 1,641) and longer forms (64 → 58 of 105).
These are secondary comparisons. The data do not isolate a cause.

Intervals enumerate all 8⁸ draws of eight folders with replacement,
sharing each draw across both arms and all seeds. One draw lacked
digit-bearing lines in the primary analysis and was excluded from its
two digit rates. Eight folders provide limited evidence about new
writers. The three repetitions do not triple the number of lines.

## All 702 lines and reversal failures

Across all 2,106 readings per arm, grapheme errors tied at 5,949 of
59,859 (9.94%, difference interval −0.164 to +0.143 points). The 138
excluded lines accounted for 624 logical and 596 reordered edits.
Code point edits were 7,664 → 7,670 of 94,545 and word edits were
3,565 → 3,589 of 15,102. Exact raw lines rose from 593 to 605.
Normalized exact lines rose from 608 to 626, with 164 gains and
146 losses. Conjuncts fell from 3,608 to 3,539 of 4,482.
Digit values fell from 233 to 226 of 273 and exact script readings
from 168 to 167. Invented digit sequences fell from 22 to 19 of 1,833.

The alternative emitted 18, 18 and 19 invalid sign markers, on 17,
15 and 19 lines respectively. The inverse preserved each literal sign.
All 51 affected readings (41 distinct lines) were wrong. Of these,
47 readings on 37 distinct lines in the primary subset carried 50
invalid markers. A valid inverse on every training target does not
ensure reversibility for arbitrary model output.

## Runtime and audit

Each 6,766,725-parameter fit took 458.44–460.28 seconds of training
on one L40S, excluding preparation and final serialization. The six
training loops totaled 45.94 minutes. Training throughput was
1,562–1,568 lines/s. Peak allocated memory was 3,705–3,717 MiB and
peak reserved memory was 4,644–5,232 MiB. The timed inference batches
took 0.370–0.377 seconds per full pass on prepacked arrays. This
excludes image preparation, loading and page processing.

The [receipt and path verifier](../eval/line_study.py) bound all runs
to one private lock. An independent implementation decoded all 4,212
raw frame paths, matched 4,998 integer statistics and 1,080 rates and
reproduced the paired interval calculations. The lock SHA-256 is
`2e76ae432db648b53bbfbbdd34331f650c5787f124492c2a27f6077b8c1a0d01`.
The aggregate SHA-256 is
`0fc9635b02b7637ca515215fbd023470bff0f1b6cb4be5b6d88a032b4061622c`.

Next, test whether preserving alternative CTC paths helps the logical
model on unfamiliar words. Keep the greedy trace and measure losses of
correct digits and conjuncts separately. This model reads prepared
lines. It supplies no verified word positions or application evidence.
