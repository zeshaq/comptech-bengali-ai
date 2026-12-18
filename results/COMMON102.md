# Changing the crop transform lost 27 conjuncts on the same source ink

**27 of 31 lost conjuncts changed only when the transform changed.**
Both crops still contained the same original grayscale pixels at that
step. The other four losses split evenly between taking away Base-only
pixels and restoring Guard-only pixels. All 31 losses were independent
of edit-alignment ties. Keep the original rectangles for comparison.
A width limit alone cannot protect Bengali reading accuracy.

This [diagnostic](../finetune/hand_lines/COMMON102.md) revisits the
[same 697 matched detections](PAIRED101.md). It tests an ordered set
of changes to already inspected BN-HTRd v4 training scans from
Md Ataur Rahman et al., CC BY 4.0. See [attribution and processing](../finetune/hand_lines/DATA.md).
The eight folders were excluded from fitting. We did no training,
selection or deployment. This study neither uses new writers nor
estimates production error rates.

## What we held fixed

The earlier [width check](GUARD98.md) kept the learned crop if its
padded width fit in the original width class or a smaller one. Call
its choice Guard and the original detector crop Base. The two crops
generally differ in size, placement and surrounding pixels. Before
resizing either crop we retained the pixels inside their intersection
and set everything else in the rectangle to 255. This gives two
intermediate readings with **identical source content** inside
different canvases.

| Reading | Source pixels | Rectangle used for placement and scaling | Grapheme edits | Exact lines | Correct conjuncts |
| --- | --- | --- | ---: | ---: | ---: |
| B | Entire Base | Base | 1,539 | 251 | 1,282 |
| BC | Shared | Base | 1,545 | 250 | 1,280 |
| GC | Shared | Guard | 1,587 | 240 | 1,268 |
| G | Entire Guard | Guard | 1,546 | 257 | 1,268 |

All rows use the same three recognizers, mixture, beam and character
prior. Exact lines compare normalized text. The 697 lines contain
19,926 graphemes and 1,491 conjuncts.
The middle change includes resizing, placement, sampling at white
edges, rounding and the available padding and time steps. It cannot
separate those effects. Whitened margins can include paper texture,
neighboring lines or parts of the intended letters. These contrasts
depend on the intervention order.

## Which occurrence changed?

Read each four-bit pattern left to right as B, BC, GC, G. A one
means a correctly matched reference conjunct, including its attached
marks. The table uses the original diagonal-first traceback. The
separate tie check covers all minimum-edit alignments. The main
column uses the character prior.
The plain beam is a separate descriptive comparison.

| Pattern | Change | Prior | Plain |
| --- | --- | ---: | ---: |
| 1000 | Lost on removing Base-only pixels | 2 | 0 |
| 1100 | Lost on changing transform | 27 | 24 |
| 1110 | Lost on restoring Guard-only pixels | 2 | 1 |
| 1010 | Lost, regained, lost again | 0 | 0 |
| 0111 | Gained on removing Base-only pixels | 0 | 0 |
| 0011 | Gained on changing transform | 15 | 19 |
| 0001 | Gained on restoring Guard-only pixels | 2 | 4 |
| 0101 | Gained, lost, regained | 0 | 0 |
| 1101 | Correct at both ends, missed only in GC | 0 | 1 |
| 1111 | Always correct | 1,251 | 1,196 |
| 0000 | Always missed | 192 | 246 |
| Other five patterns | All | 0 | 0 |

All 31 prior losses on 29 lines and all 25 plain losses on 25 lines
kept their pattern under every optimal alignment. The prior's 27
middle losses were among lines with the **same padded width and
actual batch size**. Of those 27, 26 were in the less familiar
wording subset. We held the assignment fixed on the 697 matched lines
during these four readings.

One alignment issue matters for interpretation. Considering *all*
1,491 positions, 27 positions must take pattern 1100 and 28
can individually take it under independent tie choices. One extra possible
position lies outside the 31 originally lost conjuncts. The first
aggregate used that broader possibility count. The [revised scorer](../eval/hand_common102_score.py)
restricts the primary comparison to the actual 31 losses. Its
observed, forced and possible counts are all **27**. The full
tables remain unchanged. The [regression test](../eval/test_hand_common102_score.py)
uses four identical ambiguous readings to expose the distinction.

## What the endpoints hide

Changing the transform added 42 edits. Bringing back Guard-only
pixels saved 41 and restored 17 net exact lines. The result of
adding the three steps was seven extra edits, six more exact lines
and 14 fewer correct conjuncts. A higher count of exact lines can
coexist with worse character accuracy.

| Prior contrast | Improved / worse lines by edits | Exact lines gained / lost | Conjuncts gained / lost | Possible net conjunct change |
| --- | ---: | ---: | ---: | ---: |
| B → BC | 1 / 5 | 0 / 1 | 0 / 2 | −3 to −1 |
| BC → GC | 74 / 97 | 15 / 25 | 15 / 27 | −13 to −11 |
| GC → G | 43 / 11 | 20 / 3 | 2 / 2 | −1 to +1 |
| B → G | 103 / 101 | 35 / 29 | 17 / 31 | −15 to −13 |

Bounds come from the [optimal path totals](PAIRED101.md) with
independent tie choices even on equal texts. They are deterministic
ranges, not confidence intervals. Use endpoint bounds directly.
Adding adjacent ranges can count the same ambiguity twice.

| Middle contrast with prior | Lines | BC edits | GC edits | Conjuncts gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Less familiar wording | 562 | 1,398 | 1,450 | 13 / 26 |
| Remaining wording | 135 | 147 | 137 | 2 / 1 |
| Same padded width | 689 | 1,526 | 1,571 | 15 / 27 |
| Different padded width | 8 | 19 | 16 | 0 / 0 |
| Same actual batch size | 670 | 1,414 | 1,462 | 14 / 27 |
| Different actual batch size | 27 | 131 | 125 | 1 / 0 |
| Same width and batch size | 663 | 1,396 | 1,447 | 14 / 27 |
| Either different | 34 | 149 | 140 | 1 / 0 |

Each pair of rows partitions the same 697 detections. The sections
overlap. Exact script-preserving digit sequences across the four
readings were 57, 57, 58 and 59 out of 91. Exact decimal sequences
were 75, 75, 76 and 77 after ignoring digit script and preserving
zeroes. Neither measure had a loss. Each reading
introduced digits on one originally digit-free line.

Without the character prior, edits across the four readings were
1,740, 1,740, 1,761 and 1,732. Exact lines were 214, 214, 205 and
218. The middle step lost 25 conjuncts and gained 19. One loss
recovered at the final step. Exact digit sequences were 57, 57, 57
and 58, decimal values 77, 77, 76 and 77. The middle change gained
one and lost one script-preserving sequence. It gained one and lost
two decimal sequences. Invented-digit lines
increased from three to four in the middle step.

## Reproduction and checks

The [run instructions](../finetune/hand_lines/COMMON102-RUN.md)
preserve all 705 proposals over 33 pages. The 702 linked references
include 697 common detections, one newly matched and four missed by
both. Four more annotations lack linked text. The analysis excludes
all except the common detections from its text comparisons.

* The 705 intersections contained 128,029,411 original pixel
  occurrences. Whitening removed 193,232 nonwhite pixels on Base and
  375,034 on Guard. The corresponding resized inputs changed on
  502 and 550 proposals. Eighteen box pairs were identical.
* An independent implementation predicted every masked input byte
  before the build. A repeat matched. We kept all 1,409 original
  slots, including 17 unused Learned observations. All 505,612,800
  bytes of the original FP32 scores reproduced. For each model,
  logits on all 357 untouched slots matched its own control. Two separate
  slots with identical masked rasters also gave identical logits.
* Compiled and Python decoders agreed on 16,908 of 16,908 paths.
  The independent scoring audit matched all 4,320 measurements
  including both searches and nine groups. All 96 fixed-loss
  counts also matched. The independent implementation checked
  127,241 invented edit paths before opening the outcomes.

For the next training experiment, vary sampling and placement on
training material while retaining the same source pixels and
matching the baseline update schedule. Protect entire conjuncts,
digit strings and complete pages. This comparison gives no basis
to choose a new crop for any particular input.
