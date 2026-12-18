# Can a second model spot risky numbers on a line?

**Keep the original reading and manual review.** With the same
1,075 of 10,752 synthetic lines referred, the detector-assisted
ranking reduced unflagged numeric errors from 35 to 15. It also
left 12 fewer correctly read words and **96 fewer complete pages**
without review. Those two losses fail the [decision rule](../finetune/printed_words/SUPPORT91.md).
No OCR values, boxes, Gateway settings or Reader decisions changed.

## What the review budget bought

One frozen [printed reader](SPACING78.md) emitted the same words
for every comparison. All refers nothing. Confidence uses the
weakest word score. Output learns issue risk from OCR features.
Visual adds estimates of the positions of numeric words from two
separately trained image models. Each ranked method passes 9,165
of 10,240 non-control lines and all 512 blank or ruled controls.
Each appearance of the same line gets the same decision.

| Measure | All | Confidence | Output | Visual |
| --- | ---: | ---: | ---: | ---: |
| Lines referred | 0 | 1,075 | 1,075 | 1,075 |
| Fields referred | 0 | 801 | 1,199 | 1,177 |
| Correct complete lines / 10,752 | 8,527 | 7,962 | 7,962 | 7,949 |
| Correct fields / 6,144 | 5,698 | 5,112 | 4,920 | 4,958 |
| Correct words / 43,008 | 39,498 | 35,568 | 35,160 | 35,148 |
| Unflagged failed fields | 446 | 231 | 25 | 9 |
| Unflagged extra claims | 231 | 150 | 10 | 6 |
| Combined errors | 677 | 381 | 35 | 15 |
| Lines with errors | 432 | 213 | 14 | 6 |
| High-scoring lines with errors | 181 | 181 | 12 | 6 |
| Pages passing every line / 8,192 | 8,192 | 4,872 | 4,588 | 4,602 |
| Fully correct automatic pages | 2,518 | 1,719 | 1,753 | 1,657 |
| Incorrect automatic pages | 5,674 | 3,153 | 2,835 | 2,945 |
| Automatic pages with numeric issues | 1,572 | 490 | 42 | 17 |

A correct field needs one isolated, located reading with the whole
literal spelling. An extra numeric claim counts separately, including
on a line that already failed. A high-scoring line has only nonempty
words scoring at least 0.99 or no words. All six remaining Visual
error lines met that condition. One incorrect numeric value passed
Visual that Output would have referred. Detecting a number's position
cannot establish its value.

Output and Visual referred 823 of the same lines and exchanged 252
each way. Visual removed 24 numeric errors from the automatic results
and introduced four. Its **primary change was −0.326 errors per 100
reference fields** with paired 95% limits **−0.613 to −0.065**.
Ten source groups improved, 500 tied and two worsened. The number
of unflagged joined fields fell from 22 to six. Both methods still
passed two split fields. No passed field dropped a leading zero or
changed only the digit script.

## Gains, losses and uncertainty

Each row compares Visual with Output. Added and removed count both
beneficial and adverse changes under the measure named. Positive
changes in correct readings are beneficial. Added failures are adverse.
Rates keep all reference units in the denominator, including referrals.
The intervals use 5,000 paired resamples of 512 complete source groups
with a fixed decision per line, PCG64 seed 9101 and linear percentiles.
The intervals describe this particular development assignment.

| Measure | Added | Removed | Change per 100 | 95% limits |
| --- | ---: | ---: | ---: | ---: |
| Combined errors per field | 4 | 24 | −0.326 | −0.613 to −0.065 |
| Failed fields | 2 | 18 | −0.260 | −0.462 to −0.082 |
| Extra claims per field | 2 | 6 | −0.065 | −0.163 to +0.033 |
| Affected lines | 2 | 10 | −0.074 | −0.140 to −0.019 |
| High-scoring affected lines | 2 | 8 | −0.056 | −0.112 to 0 |
| Correct fields | 329 | 291 | +0.618 | −0.419 to +1.661 |
| Correct words | 1,204 | 1,216 | −0.028 | −0.617 to +0.547 |
| Automatic pages | 685 | 671 | +0.171 | −1.807 to +2.124 |
| Correct automatic pages | 209 | 305 | −1.172 | −2.319 to −0.061 |
| Automatic pages with numeric issues | 9 | 34 | −0.305 | −0.598 to −0.037 |

The 8,192 page layouts reuse the lines in 49,152 placements. A page
passes only when all six lines pass. A correct page must also have
every partition and reading correct. Visual passed 14 more pages
in total, including 110 more incorrect pages. The number of passed
pages with numeric problems fell by 25. There is no assumption
about how a human would resolve any referral.

## Where the errors moved

The strongest improvement was on two compact codes. The number of
unflagged failed fields went from 18 to four. Single-code controls
went from zero to one failure each with compact and wider spacing.
The two added failures both involved leading zeroes. Neither was a
dropped-zero error.

All changes below are **added / removed**. Field counts follow the
individual reference. Combined errors also include extra claims and
follow the containing line. A line with any leading-zero field
belongs to the leading-zero line stratum. Roles can overlap within
a line. Ordinary spacing and special code spacing are separate
experiments within the panel. Do not add across strata.

| Stratum | Fields | Failed Output → Visual | Failed change | Correct change | Combined error change |
| --- | ---: | ---: | ---: | ---: | ---: |
| leading · no | 4,156 | 22 → 7 | 0 / 15 | 204 / 187 | 0 / 17 |
| leading · yes | 1,988 | 3 → 2 | 2 / 3 | 125 / 104 | 4 / 7 |
| role · code | 3,072 | 22 → 8 | 2 / 16 | 208 / 166 | 4 / 22 |
| role · number | 1,024 | 1 → 1 | 0 / 0 | 0 / 2 | 0 / 0 |
| role · price | 1,024 | 0 → 0 | 0 / 0 | 9 / 4 | 0 / 0 |
| role · stock | 1,024 | 2 → 0 | 0 / 2 | 112 / 119 | 0 / 2 |
| spacing · compact | 768 | 1 → 0 | 0 / 1 | 16 / 40 | 0 / 1 |
| spacing · middle | 768 | 1 → 0 | 0 / 1 | 25 / 40 | 0 / 1 |
| spacing · narrow | 768 | 1 → 1 | 0 / 0 | 55 / 19 | 0 / 0 |
| spacing · uneven | 768 | 0 → 0 | 0 / 0 | 25 / 26 | 0 / 0 |
| target · script · alternating | 768 | 6 → 2 | 0 / 4 | 29 / 51 | 0 / 6 |
| target · script · ascii | 768 | 12 → 4 | 0 / 8 | 9 / 35 | 0 / 10 |
| target · script · bengali | 768 | 2 → 1 | 1 / 2 | 26 / 23 | 1 / 3 |
| target · script · block | 768 | 2 → 1 | 1 / 2 | 144 / 57 | 3 / 3 |
| target · compact one | 512 | 0 → 1 | 1 / 0 | 10 / 25 | 1 / 0 |
| target · compact two | 1,024 | 18 → 4 | 0 / 14 | 14 / 78 | 0 / 19 |
| target · tracked one | 512 | 0 → 1 | 1 / 0 | 38 / 43 | 3 / 0 |
| target · tracked two | 1,024 | 4 → 2 | 0 / 2 | 146 / 20 | 0 / 3 |

## Risk estimates before referral

There were 432 lines with a numeric issue before referral. Lower
Brier scores indicate less squared prediction error. The risk at
the fixed review boundary is descriptive. Ties use the ascending
image digest. No cutoff applies to an incoming single request.

| Ranking | Brier score | Boundary | Tied | Tied and referred |
| --- | ---: | ---: | ---: | ---: |
| Confidence | 0.034019 | 0.023019 | 23 | 7 |
| Output | 0.010386 | 0.052281 | 1 | 1 |
| Visual | 0.007556 | 0.017977 | 1 | 1 |

Each entry is observed issue lines over all lines in the bin, with
the mean predicted risk in parentheses. The final bin includes 1.

| Predicted risk | Confidence | Output | Visual |
| --- | ---: | ---: | ---: |
| 0–10% | 261/10,114 (0.30%) | 26/10,052 (0.70%) | 24/10,175 (0.29%) |
| 10–20% | 58/321 (14.50%) | 31/200 (13.59%) | 27/124 (14.15%) |
| 20–30% | 36/155 (24.88%) | 33/97 (24.55%) | 9/35 (24.70%) |
| 30–40% | 26/61 (35.65%) | 19/48 (34.68%) | 10/24 (34.14%) |
| 40–50% | 10/38 (44.64%) | 16/29 (45.27%) | 10/23 (44.06%) |
| 50–60% | 10/21 (54.23%) | 15/20 (54.81%) | 7/11 (56.66%) |
| 60–70% | 4/11 (65.18%) | 14/20 (65.22%) | 17/17 (63.61%) |
| 70–80% | 6/6 (74.37%) | 25/27 (74.83%) | 11/12 (75.56%) |
| 80–90% | 5/5 (83.20%) | 31/34 (85.68%) | 15/18 (86.20%) |
| 90–100% | 16/20 (98.49%) | 222/225 (98.44%) | 302/313 (98.98%) |

## Reproduction and independent checks

Use the [panel](../finetune/printed_words/PANEL91.md) and
[execution record](../finetune/printed_words/SUPPORT91-RUN.md).
Three builds agreed across 21,504 training, 10,752 calibration
and 10,752 development images. Numeric identities, compounds
and full phrases are separate across splits. Reusable vocabulary
overlaps older studies as documented in the panel recipe. All data
are synthetic. This exercise provides no estimate for user scans.

Two 37,403-parameter detectors trained on CPU for 5,376 steps each
in 2,040.5 and 2,084.4 seconds. The 12,288 training fields produced
no colliding starts or ends. There were 11,264 images without a
numeric target. Fixed batches of 64 reproduced exactly. Changing
from 64 to three images in a blank-input probe changed the fitted
models' raw logits by up to 0.170 and 0.0054 respectively. Keep the
batch size fixed when reproducing this work.

The OCR pass took 291.53 s on calibration and 290.94 s on development.
The map passes took 47.67 and 40.12 s. Calibration had 515 affected
lines. The two logistic fits used 47 and 88 terms and converged in
12 iterations each. Development used 43,543 emitted regions and
209,062 gaps. The study froze both fits before observing development
and froze the rankings before joining the references.

An independent implementation reproduced the fitted ranks and all
90 intervals. Its first pass mistakenly kept the full positive and
control denominators as passed counts. Applying the acceptance flag
to those two numerators resolved the discrepancy. A separate check
from the frozen decisions and placements reproduced all 1,744 affected
values. The original scorer, referrals, primary result and decision
were unchanged.

| Private evidence | SHA-256 |
| --- | --- |
| Detector state check | `e8f451d1dfa54561c9426c77042ee1cf3ed8e364971d473e9952a2b5c90cb0e3` |
| Fitted regressions | `6ded5136fabc27f3ae8bb37cf7d799c7c569f0addc84459b8296cd355dd5311b` |
| Development OCR | `201dc73413e853346d466af419e84b2e56a9ed086bba5c8b1db06cbaca55ad5c` |
| Development maps | `b96bc09817478fcd5d4001fd4d4cac4e45ce0e1c9d139acdea4666a421e675c3` |
| Frozen decision receipt | `582f75d13060f2604c384d699afdb4a5230245af2dae1fa24b80fa16c79161e4` |
| Independent ranks | `0003dcf67aa1745c75901328e6cf786ed08583dfa0ce216b568f8471dcad3766` |
| Outcomes | `3a93cbdd6e086484bd7ad98eef0f3188f0fee067200942bdd143e6d6ade37630` |
| Independent replay | `3af35a3255387363fa922a04e9411f69120d9547f23339f1fa2025b2b0b91506` |
| Additional numerator audit | `7ba248b46524617ad3d1282aa5f044ec8c7fc074727802105df9718966acb29c` |
