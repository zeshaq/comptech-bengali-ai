# Mixed-digit training transfers to complete table readings

**Mixed training raised complete readings from 130 to 356 of 384.**
All three seeds improved. The six regressions were single-letter
deletions on one source. The residual numeric failures had a different
cause. Each six-digit string was cut into two correct fragments. The
four-digit prefix occupied the matched position. Both copies agreed
on that incomplete number.

## Primary comparison

The [protocol](GRID69-PROTOCOL.md) covers the same 32 invented sources
and four views used for [study 62](GRID62.md). Each of three training
seeds supplies a matched pair of checkpoints. Each reading requires
exact words, positions, order, line membership, cell structure and no
extras, with at most 16 logical calls. This is a repeat development
comparison prompted by earlier failures. Only 32 source groups contributed to these
384 readings.

| Seed | Homogeneous | Mixed | Gained | Lost | Latin weighted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1217 | 36 | 118 | 82 | 0 | 120 |
| 1218 | 56 | 118 | 66 | 4 | 118 |
| 1219 | 38 | 120 | 84 | 2 | 120 |
| Total /384 | 130 | 356 | 232 | 6 | 358 |

The change was **+58.85 percentage points** with a paired 95% interval
of **+41.67 to +75.00** from 5,000 resamples of whole sources,
conditional on the three fits. Twenty-two sources gained complete
readings, one lost and nine tied. The number correct on all twelve
readings rose from nine to 29. Latin weighting added two successes
on a single source in seed 1217, with no losses (+0.52 points,
interval 0 to +1.56). The original parent read 44/128 once. Reusing
that control in each pairing gave 224 gains and zero losses for mixed.

## What improved and what failed

Closed-cell geometry located every reference line and every word for
all readers. Six-digit mixed-script words occur twice at different
positions. Literal hits there increased from 266 to 756 of 768.
All 384 Bengali-only and 384 ASCII-only numbers were already correct.
The 490 new literal hits comprise 274 script fixes and 216 value fixes.
No correct numeric word was lost. Of 384 mixed words with leading
zeroes, both methods preserved the first zero's value in all cases.
Its script was correct in 146 versus 384. The whole number was exact
in 74 versus 384.

**The 28 remaining failures with mixed training** fell into two groups.

* Twenty-two readings omitted a single interior Latin letter, on two
  sources. Across all 6,336 ordinary words, homogeneous to mixed
  gained two and lost ten. All changes affected Latin text. Six losses
  spoiled otherwise complete tables and four affected tables already
  incomplete. All 3,168 Bangla label positions stayed exact.
* Six readings failed on the two tilted views of a third source,
  repeated over seeds. In a separate examination of the fragments,
  the extra region immediately followed the matched four digits and
  held exactly the remaining two, with the correct script in all
  twelve occurrences. Each extra stays charged. No joining or partial
  credit. For the repeated mixed word, both positions were right in
  378 of 384 readings and agreed wrongly in the other six. Homogeneous
  training had 248 wrong agreements.

The Latin-weighted variant retained the same six split failures and
20 Latin failures. Keep cuts and recognition as separate development
questions. Agreement between repeated positions cannot establish
completeness.

## All layouts and controls

Pooled over the three fits, with 3,936 reference lines, 7,872 reference
words and 1,536 numeric words per row. Exact entries require a match
in the original coordinates. Numeric entries require the whole literal.

| Layout | Training | Exact lines | Exact words | Exact numbers | Complete /384 |
| --- | --- | ---: | ---: | ---: | ---: |
| v5 | Homogeneous | 847 | 6,405 | 786 | 0 |
| v5 | Mixed | 942 | 6,857 | 1,251 | 0 |
| v5 | Latin weighted | 942 | 6,857 | 1,251 | 0 |
| Small grid | Homogeneous | 1,488 | 6,639 | 843 | 33 |
| Small grid | Mixed | 1,683 | 7,102 | 1,314 | 90 |
| Small grid | Latin weighted | 1,683 | 7,102 | 1,314 | 90 |
| Closed cells | Homogeneous | 3,420 | 7,356 | 1,034 | 130 |
| Closed cells | Mixed | 3,902 | 7,838 | 1,524 | 356 |
| Closed cells | Latin weighted | 3,904 | 7,840 | 1,524 | 358 |

Non-table controls gave the same outcome on each route. Complete ordered
readings rose from 18 to 42 of 144 ink-bearing views for both mixed
methods. All successes were ruled lists. Columns with mixed training
had 576 of 576 exact words but zero complete lines. All ten readers
produced seven false words each on the same two ruled blanks. The
other 14 of 16 blank views stayed clear. There were no false table
declarations.

## Verification and limits

The unchanged L40S observer ran on 1,357 distinct crops for 3,297
occurrences. Ten independent processes each processed 43 batches in
1.556–1.599 seconds (849–872 distinct crops/s), with peak allocations
of 299.61 MiB and reservations of 852 MiB. This excludes loading and
upstream work. All 4,030 output boxes per run matched the earlier
positions. The parent's answers and raw scores matched byte for byte.

A separate implementation verified the frozen inputs, projections,
raw responses, 15,810 counts, 14,744 paired counts and 876 effect and
interval values from the [scorer](../eval/grid69_metrics.py). This
comparison does not transfer confidence thresholds or test signed
Reader envelopes. No model selection, additional training, new service
or deployment followed. Keep a fresh test disjoint from the sources,
templates, fonts and layouts before claiming transfer to real pages.

| Private [study](../eval/grid69_study.py) receipt | SHA-256 |
| --- | --- |
| Models and original evidence | `8969938df7a746316a7e9faeb34f5c194c4d36278ae6f838d5be4defc38894e1` |
| Ordered runs | `f5adde0fa148d53eccff3a1c80c421608b4e5ee8d899d5325776d167125ff726` |
| Scored aggregate | `e7ca5d55f368c9a8d28ab525319f85a9eec77684fbe7b5a5e85e9e59cb0b2472` |
