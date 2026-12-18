# One letter in training helps with several in a printed identifier

**The new readers correctly transcribed both multi-letter versions in
82.80% of groups, up from 53.66%.** Changing one digit into a letter
in each supplementary training example improved the result by 29.14
percentage points. The paired 95% interval was 26.76 to 31.60 points.
All three fits improved. Each also lost two to five previously correct
ordinary lines on balance and three exact digit sequences.

Keep the one-letter examples in the next development comparison.
Retain the number-only control. The change does not justify replacing
the ordinary reader, assuming a field contains a single code or
trusting its numeric transcription.

## Matched fits

The [training plan](../finetune/printed_words/ALPHA-FIT.md) fixed
six epochs and 2,688 updates per fit. All started from the same
syllable-27 reader. The contextual cut weights stayed frozen.
Every epoch kept 73,728 original and mixed-number examples including
9,177 Latin-bearing lexical items at four times ordinary weight.
The supplementary 12,288 slots used either an invented number or
the same number with one Latin letter replacing a digit. Editing a glyph
can change total width and the number of frames. Both arms used the
same order, weights and GPU random states within each seed.

Only the [second rendering](ALPHA2.md) entered fitting or inference.
The workstation checked every normalized crop and the available opaque
exclusion lists with decimal padding up to 24 places. The
[development design](ALPHA-FIELDS.md) uses proportional typesetting,
unseen strings of 9–13 characters and known single-field rectangles.
Each code group supplies one numeric version and three with one,
two and four letters. An additional 312 pairs contain letters alone.
These are synthetic development examples. The table reports literal
accuracy with the digit alphabet, case and leading zeros preserved.
An exact field requires a single word covering its source at IoU ≥0.5.
All 56,160 new observations were nonempty and located. Geometry never
changed across readers. The smallest IoU was 0.862.

## Exact readings by seed

The first six columns of counts are out of 1,248 each. The last is
out of 312. Both multi requires the two- and four-letter versions
to be correct together. All four also requires the numeric and
one-letter versions. The parent and [earlier Latin-weighted
fits](PRINTED-RETENTION.md) had different training budgets.

| Reader | Numeric | One | Two | Four | Both multi | All four | Latin pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 888 | 755 | 640 | 479 | 385 | 338 | 219 |
| Earlier Latin 1217 | 1,165 | 1,034 | 921 | 757 | 694 | 653 | 210 |
| Earlier Latin 1218 | 1,178 | 1,054 | 929 | 762 | 699 | 661 | 211 |
| Earlier Latin 1219 | 1,157 | 1,038 | 919 | 752 | 690 | 650 | 214 |
| Number 1217 | 1,150 | 1,028 | 912 | 754 | 689 | 647 | 215 |
| One-letter training 1217 | 1,146 | 1,128 | 1,109 | 1,050 | 1,025 | 982 | 241 |
| Number 1218 | 1,149 | 1,004 | 888 | 719 | 642 | 601 | 218 |
| One-letter training 1218 | 1,161 | 1,145 | 1,127 | 1,069 | 1,043 | 1,004 | 245 |
| Number 1219 | 1,150 | 1,032 | 913 | 747 | 678 | 639 | 214 |
| One-letter training 1219 | 1,158 | 1,133 | 1,126 | 1,054 | 1,032 | 987 | 235 |

## Changes on the same inputs

Gains and losses count repeated observations across the three paired
fits. The intervals resample the original groups once per draw, keeping
all variants, arms and seeds together. Use 5,000 common draws from
NumPy PCG64 seed 5402 in sorted group order, first for the 1,248 codes
and then a separate draw for the 312 Latin pairs. The intervals describe
variation across these sources conditional on the fitted readers.

| Outcome | Number | One-letter training | Gains | Losses | Change in points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both multi | 2,009 | 3,100 | 1,116 | 25 | +29.14 [26.76, 31.60] |
| All four | 1,887 | 2,973 | 1,122 | 36 | +29.01 [26.63, 31.52] |
| Numeric | 3,449 | 3,465 | 61 | 45 | +0.43 [−0.29, 1.15] |
| One | 3,064 | 3,406 | 380 | 38 | +9.13 [7.64, 10.79] |
| Two | 2,713 | 3,362 | 671 | 22 | +17.33 [15.38, 19.42] |
| Four | 2,220 | 3,173 | 985 | 32 | +25.45 [23.13, 27.80] |
| Latin pairs | 647 | 721 | 81 | 7 | +7.91 [5.24, 10.79] |

The combined multi-letter outcome changed but stayed wrong on another
397 observations. The gain held for each digit pattern, edit position,
face, weight, size and ink level. Its magnitude depends on typography.
Across 936 multi-letter pairs per Latin family the results were
377→579 in Lato, 510→763 in Liberation Serif, 540→873 in Noto Sans
and 582→885 in Noto Serif. Numeric Lato fields were 667→688 out of
936. The other numeric families each reached at least 920 of 936 in
both arms. The Bengali typefaces were all Noto. Future testing should
separate digit shape from surrounding letter and font choices.

In equal-length four-letter answers the number of readings containing
at least one letter replaced by a digit fell from 430 to 77. The reverse
fell from 553 to 114. Here a letter is any Unicode alphabetic character.
Wrong lengths fell from 181 to 105. On letter-only fields, digit
intrusions fell from 38 to 8 across 1,872 readings.

A [secondary digit audit](../eval/alpha_digit_errors.py) explains why
normalizing the digits never rescued an exact field. In the 3,744
numeric readings per arm, 73→37 differed in length. Of the 3,671→3,707
remaining, 200→213 changed the script of a digit. Each affected digit
also changed value. Across all code views, 711→714 equal-length
readings changed digit script. Ordinal position is a diagnostic only.
Insertions and deletions may cancel even in equal-length answers.

The [position-level follow-up](../eval/alpha_shape_analysis.py) traced
the 714 affected one-letter-trained readings to 269 distinct fields
from 103 sources. All three readers made script changes on 200 of those
fields. In 101 of the 714 readings the raw score reached 0.99.
Of 958 digit positions that changed script, 903 went from ASCII 8 to Bengali ৪
(four), 54 in the reverse direction and one from ASCII 6 to Bengali
zero. The 8 → ৪ substitution was the only difference on 453 readings.
It occurred 897 times on Lato inputs. For the 1,713 comparable Lato
8 observations across readers and views with equal-length answers in
both arms, 93 such errors
appeared and 93 disappeared. Neither the original assignment nor this
retrospective analysis separates typeface from neighboring glyphs,
digit context or effective width. The [next development design](TYPE63-FIELDS.md)
holds the spelling fixed across active typefaces.

## Ordinary words and earlier probes

The older development inputs remained fixed. Across 2,048 positive
lines, exact lines fell from 2,017 in each number fit to
2,012 / 2,012 / 2,015. There was one gain and 13 losses in all.
Exact words out of 4,736 fell from 4,701 each to
4,696 / 4,696 / 4,699. Exact digit sequences and digit values
fell from 1,885 to 1,882 of 1,888 per seed. Every run had two extra
regions including one with digits. None produced any region on
128 blanks. The primary code gains do not remove the ordinary
regressions.

On the [earlier diagnostic fields](PRINTED-RETENTION.md), every
four-view substitution group required two letter-bearing and two
numeric versions. Complete groups increased from 188 / 182 / 182 to
256 / 256 / 255 of 256. Complete numeric groups went from
255 / 256 / 256 to 256 / 256 / 256. Those inputs do not cover the
typographic failures above.

## Cost and verification

Six fits took 59.27–62.15 seconds each on the same L40S. Peak
allocation was 2,304.21 MiB with 2,380 MiB reserved. The ten warm
passes of 5,616 single-field inputs took 2.215–2.238 seconds each.
Each used 175 batches of 32 and a final 16. Nearest-rank p95 was
12.6–12.9 ms per batch. Peak allocation was 102.61 MiB and reservation
176 MiB. This includes loading PNGs, ink analysis, recognition and
synchronization. It excludes model loading, warmup, file output, full
page preparation and application transport.

Use [the trainer](../finetune/printed_words/train_alpha.py) at
`1f87d47`, [the observer](../finetune/printed_words/read_alpha.py) at
`c5b31f2` and [the workstation scorer](../eval/alpha_study.py) at
`20a3015`. Only the six new models required rerunning the two older
panels. The authenticated archive supplied those observations for
the four earlier controls. The verifier covers 87,648 new observations.

```sh
set -C
python3 -B -m unittest eval.test_alpha_study eval.test_alpha_fields
python3 -B eval/alpha_study.py "$PRIVATE" > "$PRIVATE/scores/alpha54.json"
python3 -B eval/alpha_digit_errors.py "$PRIVATE"
python3 -B eval/alpha_shape_analysis.py "$PRIVATE"
```

Use a fresh destination for the aggregate. The second command
recomputes the record expected by the third. A separate implementation
rehashed the training states and transmissions, verified tensor
fingerprints, and reproduced all 1,313 field counts, 276 paired
effects, 162 transcription-change totals, 69 intervals and 144
strata. It also matched the ordinary and probe counts.

| Private artifact | SHA-256 |
| --- | --- |
| Ten-model lock | `7339bc131ec5b11054f76c87e0407683ce484c84f8f7e55cc22c2687da874589` |
| Aggregate including final LF | `ef9abdfa4b7966952242e5272fac15ace7b69eb1409730d2df81cb0eb1faea8f` |
| Secondary digit counts | `4550cd779400c8202549f8414762a820c9e314435bc6513c6c0a3b7ac3e272a4` |
| Position and typeface follow-up | `3b68a33aac753aa5a0a7ebb2b231e77957a3428f72686bcfcb03c47ff6e3e686` |
