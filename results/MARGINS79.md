# Learned crop margins on handwritten Bengali lines

**Test the frozen margin model on separate pages.** On 1,405 linked
lines, learned adjustments reduced grapheme errors from 282 to 224
and raised exact normalized readings from 1,270 to 1,332. The
primary change was **−0.153 percentage points** with a paired 95%
interval of **−0.251 to −0.071**. Complete readings rose from 24
to 42 among the 75 fully linked pages. The model passed the
[prespecified research checks](../finetune/hand_lines/MARGINS79.md).

**This comparison is internal to training.** We withheld the 80
comparison scans from the three new edge models. The existing detector
had used those scans and the recognition training set included their
linked lines. The rates below will overstate what we can demonstrate
on unseen writers. Keep the original detector and every route unchanged.

## What we fitted

On 334 other [BN-HTRd v4 scans](../finetune/hand_lines/MARGINS79-DATA.md),
the fixed [line detector](HAND74.md) produced 6,038 matched proposals
out of 6,046 annotations. Three small convolutional models learned the
offset of each boundary from grayscale detail along the proposed edge.
No words, character scores or reference text entered those models. We
used the mean of the three final predictions. All proposed line counts,
order, recognition weights, beam and character prior stayed fixed.

We compared four sets of rectangles. Base uses unmodified proposals.
Median applies a fixed offset per edge learned from the same 6,038
matches. Learned predicts separate offsets per proposal. Direct uses
the annotated boxes and supplies a reference for interpretation.
It requires information unavailable to a production reader.

## Reading results

Fix the Base assignment at intersection over union (IoU) ≥ 0.50.
All 1,405 linked references had a match. Keep their original pairing
for every line comparison. Five of 1,410 annotated lines had no
transcription link. Count those in geometry. For page scoring, include
every predicted line in order on the 75 fully linked pages. These
pages contain 1,312 annotated lines. The five excluded pages explain
why the line and page error totals differ. Page scoring also counts
the spaces between lines.

| Count or rate | Base | Median | Learned | Direct |
| --- | ---: | ---: | ---: | ---: |
| Grapheme edits / 37,898 | 282 | 275 | 224 | 150 |
| Line grapheme error rate | 0.744% | 0.726% | 0.591% | 0.396% |
| Word edits / 9,617 | 182 | 176 | 118 | 70 |
| Code point edits / 60,169 | 369 | 349 | 299 | 206 |
| Normalized exact lines / 1,405 | 1,270 | 1,279 | 1,332 | 1,378 |
| Literal exact lines / 1,405 | 1,256 | 1,266 | 1,321 | 1,376 |
| Conjuncts recovered / 2,955 | 2,932 | 2,929 | 2,938 | 2,938 |
| Exact digit sequences / 217 lines with digits | 213 | 213 | 215 | 216 |
| Invented digits / 1,188 lines without digits | 1 | 1 | 1 | 0 |
| Page grapheme edits / 36,599 | 206 | 196 | 139 | 73 |
| Page grapheme error rate | 0.563% | 0.536% | 0.380% | 0.199% |
| Page word edits / 8,977 | 148 | 143 | 85 | 40 |
| Normalized exact pages / 75 | 24 | 29 | 42 | 69 |
| Literal exact pages / 75 | 22 | 27 | 39 | 69 |
| Exact page digit sequences / 59 | 56 | 56 | 57 | 58 |

Learned improved 85 lines by edit count and worsened 25. Fourteen of
20 comparison folders saw fewer line edits, three saw more and three
tied. On the fully linked pages, edits fell on 36 pages, rose on five
and stayed the same on 34. Thirteen previously exact lines and one
previously exact page became wrong. These losses matter even with a
positive net result. Learned changed the literal digits on three
lines. Two became correct, no correct digit sequence became wrong
and the one invention remained. None of the three changes was purely
a script change.

| Later minus earlier | Line error change in points [95% interval] | Exact lines gained / lost | Page error change in points [95% interval] | Exact pages gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Median − Base | −0.018 [−0.060, +0.021] | 13 / 4 | −0.027 [−0.059, −0.004] | 5 / 0 |
| Learned − Base | −0.153 [−0.251, −0.071] | 75 / 13 | −0.183 [−0.268, −0.107] | 19 / 1 |
| Learned − Median | −0.135 [−0.208, −0.065] | 68 / 15 | −0.156 [−0.221, −0.088] | 16 / 3 |
| Direct − Base | −0.348 [−0.473, −0.237] | 110 / 2 | −0.363 [−0.474, −0.259] | 45 / 0 |

These intervals use 5,000 joint draws of 20 whole folders in ascending
rank order, with replacement, NumPy PCG64 seed 7901 and linear
percentiles. Only Learned minus Base line error was primary. The
other comparisons describe this sample. Folder identity is an
imperfect proxy for writer identity.

## Placement and the limits of a margin adjustment

Each predicted route supplied 1,410 lines across all 80 scans. Fresh
one-to-one assignment at each overlap threshold found identical match
sets for all three. There were no order inversions. One unlinked
annotation had no match at 0.50 and there was one extra proposal.
No extra or missed line occurred on the fully linked pages at 0.50.

| IoU threshold | Matches | F1 | Ordered complete pages | Mean matched IoU Base / Median / Learned |
| --- | ---: | ---: | ---: | ---: |
| 0.50 | 1,409 | 99.929% | 79 / 80 | 0.94852 / 0.94853 / 0.95277 |
| 0.75 | 1,406 | 99.716% | 76 / 80 | 0.94936 / 0.94936 / 0.95354 |

On the original 1,409 matches the four-edge mean absolute error
as a fraction of proposed height fell from 0.05245 to 0.04452.
The largest reduction was on the right edge, from 0.10081 to
0.07810. Margin corrections can change recognition substantially
while leaving the matched membership fixed.

| Linked lines | Lines | Graphemes | Edits Base / Median / Learned / Direct | Correct Base / Median / Learned / Direct |
| --- | ---: | ---: | ---: | ---: |
| Touch page edge | 59 | 1,850 | 33 / 31 / 15 / 7 | 37 / 39 / 50 / 57 |
| Interior | 1,346 | 36,048 | 249 / 244 / 209 / 143 | 1,233 / 1,240 / 1,282 / 1,321 |
| Close neighbor | 4 | 74 | 2 / 2 / 2 / 0 | 2 / 2 / 2 / 4 |
| Other separation | 1,401 | 37,824 | 280 / 273 / 222 / 150 | 1,268 / 1,277 / 1,330 / 1,374 |
| Landscape | 6 | 147 | 1 / 1 / 0 / 0 | 5 / 5 / 6 / 6 |
| Portrait | 1,399 | 37,751 | 281 / 274 / 224 / 150 | 1,265 / 1,274 / 1,326 / 1,372 |

Close centers are less than 16 rows apart at height 768. These
breakdowns overlap. Only one fully linked page was landscape, so no
general conclusion on landscape or close lines is warranted.

Across all 1,410 proposals, Learned changed 1,407 rectangles and
129 raw readings, moving 33 crops to a wider bucket and 12 to a
narrower one. Median changed 1,339 rectangles and 42 raw readings,
moving three crops up and none down. From Median to Learned, 124
readings changed with 33 wider and 15 narrower bucket changes.
Every crop was supported. No unchanged box changed its text.

## Evidence and reproduction

See [fit, attribution and observation instructions](../finetune/hand_lines/MARGINS79-RUN.md).
The three L40S runs each used 176 batches for 5,563 unique rasters.
All 5,640 layout occurrences were scored. Forward passes took 2.642,
2.638 and 2.641 seconds respectively and copies 0.349, 0.344 and
0.353 seconds. Every process peaked at 545.35 MiB allocated and
1,682 MiB reserved. These times exclude training, file transfer and
CPU decoding. The eight-worker reference pass took 66.40 seconds.
Checks included all twelve reading paths on 5,485 standard-width
slots and separate wide replay on the other 78, plus two full ensemble
checks. There were no malformed markers.

The independent implementation matched all 15,815 checked values
against the [scorer](../eval/hand_margin_score79.py). The table lists
private receipt digests. No weights, handwriting or individual readings
are included.

| Evidence | SHA-256 |
| --- | --- |
| GPU observation lock | `4964a72ac26b7a1138e967ef9cc82d238ebf226eb1daee507537fe78d8c62173` |
| CPU decode summary | `afeb2e572651bdd1ff535e25b0d9eb77f30d899b436312e8320d30eb63432a71` |
| Reviewed decoding | `de9fff2ab3abcfcfd10d035a6c55585026cd85d719624063a7009daa64d53cb8` |
| Aggregate | `af8c60579407a9b3af87070898eb35eca3f7b0f0482d6736ad68542ee84f9be1` |
| Independent verifier | `d878355257e972de8550b28f395bafb65e0d2bb1d97dcf65f6c4f97c1c7f767c` |
| Independent report | `2f6bb92a42fcf51668437b94ef378063e1dddbe8c8a396509c83e19b92932acd` |
