# Detecting handwritten lines improved page coverage but cost exact line readings

**The learned detector found every line in order on 28 of 33 scans,
up from 15 with v5.** Reading the 31 fully labeled pages produced
232 fewer grapheme edits, a change from 6.94% to 5.76%. The paired
interval includes zero. At line level **90 previously exact readings
were lost and 52 gained**. Retain the earlier readers and layouts.
Neither method supports unattended transcription.

The detector passed its separate test against row projection on 129
scans. The [training source](https://doi.org/10.17632/743k6dm543.4)
is BN-HTRd v4 by Md Ataur Rahman et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This work converted images to grayscale, extracted page features,
learned line rectangles and read resized crops. It used no release set.
Document Reader retains ownership of page preparation and coordinates.
No application code, serving model or live route changed.

## Repeated scan comparison

The [previous 33 scans](HAND67.md) came from eight folders excluded
from all detector training, selection and geometry comparisons below.
Neither the detector nor the three frozen Both readers were trained on
these scans. These are repeated diagnostic pages within the training
partition. Use them to understand failure modes.

| Regions on 33 scans | Crops | Matches /706 | Missed | Extra | Mean matched IoU | Complete in order /33 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Known | 706 | 706 | 0 | 0 | 1.000 | 33 |
| v3 | 719 | 682 | 24 | 37 | 0.750 | 17 |
| v5 | 730 | 688 | 18 | 42 | 0.753 | 15 |
| Learned | 705 | 701 | 5 | 4 | 0.880 | 28 |

All methods matched all four unlabeled lines. There were no inversions
or unsupported widths. Assignment uses polygon IoU ≥ 0.50 without
transcription. A geometric miss can still overlap some text.

### Page transcription

The three Both readers use their fixed training-only character prior.
Join all emitted lines in order with spaces before normalization.
Include empty answers and extras. The 31 fully linked scans have
667 reference lines. The last two columns count pages containing digits
where all digit values or all values and scripts matched respectively.

| Input | Grapheme edits /19,677 | GER | Word edits /4,799 | Values /28 | Values and scripts /28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived JPEG | 1,075 | 5.46% | 732 | 18 | 6 |
| Known grayscale boxes | 1,075 | 5.46% | 728 | 19 | 6 |
| v3 | 1,306 | 6.64% | 781 | 16 | 5 |
| v5 | 1,365 | 6.94% | 797 | 18 | 6 |
| Learned | 1,133 | 5.76% | 775 | 17 | 6 |

Learned minus v5 was **−1.18 percentage points** (95% interval
−3.33 to +0.40). Nineteen pages improved, eleven worsened and one
tied. Five folders improved. The calculation includes all 8⁸ ordered
draws of whole folders. Relative to v3 the change was −0.88 points
(−3.05 to +0.63). Relative to known grayscale boxes it was +0.29
(−0.03 to +0.88). No route achieved an exact page. Two pages gained
correct digit values and three lost them compared with v5. For values
and scripts, two gained and two lost. No new model or correction
should be selected on these results.

Of 1,133 errors, 852 were on 26 pages with complete learned geometry.
Four pages with misses and extras accounted for 233 edits and one
page with a miss accounted for 48. All four extra regions emitted text.
Even the geometrically complete pages had 852 errors over 16,346
graphemes. Different layouts give different subsets of complete pages.

### Individual lines

Charge a missed match as an empty reading. Keep extra detections in
the page score. The line score includes two partially labeled pages.
Strict refers to [less shared wording](HAND-LINES.md).

| Input | Grapheme edits /19,953 | Word edits /5,034 | Exact /702 | Strict edits /16,452 | Strict word edits /4,176 | Strict exact /564 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived JPEG | 1,485 | 868 | 286 | 1,358 | 797 | 191 |
| Known grayscale | 1,485 | 864 | 288 | 1,358 | 793 | 193 |
| v3 | 1,880 | 937 | 285 | 1,563 | 822 | 197 |
| v5 | 1,713 | 888 | 289 | 1,425 | 782 | 201 |
| Learned | 1,566 | 918 | 251 | 1,405 | 831 | 170 |

The learned detector reduced total grapheme edits by 147 relative to
v5, yet 190 lines worsened and 158 improved. The normalized exact rate
fell 5.41 points (−11.55 to −1.43). On the strict subset it fell 5.50
points (−11.82 to −2.54). On all labeled lines, correct digit strings
including script rose from 54 to 57 of 91 and correct conjuncts from
1,263 to 1,282 of 1,494. These line gains did not carry through to
whole-page digit fidelity. Crop boundaries, pixels and batch membership
all change together.

### Where the improvement came from

An independent review [paired the detections](../eval/hand_overlap74.py)
after scoring. The two
methods matched the same 681 labeled lines. The learned crops made
**96 more edits** on those lines. The overall gain came from recovering
16 previously missed lines. Three lines that v5 had read correctly
were missed. These groups were defined after the comparison.

| Matched by | Lines | Grapheme edits with v5 | With learned crops | Change |
| --- | ---: | ---: | ---: | ---: |
| Both detectors | 681 | 1,383 | 1,479 | +96 |
| Learned only | 16 | 320 | 60 | −260 |
| v5 only | 3 | 0 | 17 | +17 |
| Neither | 2 | 10 | 10 | 0 |

On the 681 common matches, exact readings fell from 286 to 244 and
word edits rose from 805 to 889. The concern also shows up on the
13 pages that had complete geometry under both methods, where
grapheme edits rose from 479 to 486. On the 13 newly complete pages
they fell from 632 to 366. The one newly incomplete page rose from
29 to 103. On four pages incomplete under both, edits fell from
225 to 178. Check the recognizer's sensitivity to the crop margins
on separate training material before adopting any boundary change.

### Alternative decoders

Counts are joined-page grapheme edits over 19,677 in each column.
The rows share model states or inputs and are dependent. With greedy
ensemble decoding, learned crops saved only seven edits relative to
v5 and added 39 versus v3. The size of the gain depends on decoding.

| Reader | JPEG | Known | v3 | v5 | Learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy 1217 | 1,581 | 1,575 | 1,729 | 1,781 | 1,589 |
| Greedy 1218 | 1,512 | 1,510 | 1,685 | 1,752 | 1,549 |
| Greedy 1219 | 1,516 | 1,516 | 1,700 | 1,762 | 1,584 |
| Greedy ensemble | 1,416 | 1,418 | 1,487 | 1,533 | 1,526 |
| Beam | 1,263 | 1,261 | 1,436 | 1,523 | 1,322 |
| Beam with prior | 1,075 | 1,075 | 1,306 | 1,365 | 1,133 |

## What the detector learned

We trained a [552,540-parameter convolutional network](../finetune/hand_lines/row74.py)
from scratch on two downsampled channels, darkness and local contrast.
It estimates line centers and extents on single-column pages. It sees
no words or transcripts. The [data verification](../finetune/hand_lines/DETECTOR74-DATA.md)
retained all 11,283 rectangles, including 49 without linked JPEGs.
The [protocol](../finetune/hand_lines/DETECTOR74.md) separated 414 fit,
76 development and 129 comparison scans by folder. There were 86, 16 and
25 folders respectively. These groups need not identify unique writers.

The six [fits](../eval/hand_train74.py) used AdamW, 60 epochs, batches
of 12 including tails and four CPU threads per process. For each of
seeds 1217, 1218 and 1219 we compared unmodified inputs with varied
scale, translation and contrast. Inspecting early development results
prompted a second voting rule for nearby centers. The [selection rule](../finetune/hand_lines/DETECTOR74-CHOICE.md)
then fixed the six comparisons below. Only epoch 60 counted. We
averaged the raw maps in FP64, converted once to FP32 and chose the
cutoff on development. The vote cutoff has no confidence meaning.

| Development pool | Rule | Cutoff | Complete at 0.50 /76 | At 0.75 | F1 at 0.50 | At 0.75 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | Original | 0.12 | 66 | 26 | 99.27% | 93.26% |
| Fixed | Nearest peak | 0.12 | 66 | 27 | 99.35% | 93.27% |
| Varied | Original | 0.48 | 68 | 43 | 99.56% | 96.37% |
| Varied | Nearest peak | 0.54 | 69 | 41 | 99.67% | 96.34% |
| All six | Original | 0.30 | 68 | 36 | 99.49% | 95.65% |
| **All six** | **Nearest peak** | **0.36** | **70** | **35** | **99.67%** | **95.55%** |

The original projection baseline completed 15 of 76 pages at 0.50.
With the nearest peak rule, individual fixed seeds completed 62, 62
and 68 pages at their own development cutoffs. The varied seeds
completed 66, 70 and 72. Individual fits were diagnostic only. The
pooled choice therefore cannot establish a benefit from using six
networks over a single fit.

## Geometry on 129 separate scans

The [matcher](../eval/hand_measure74.py) maximizes the number of
one-to-one matches before summed overlap. A complete ordered page
requires every reference and every prediction to match in order.
The two intersection-over-union (IoU) thresholds have separate
assignments. Each row has 2,444 reference lines.

| Method | Minimum IoU | Matched | Missed | Extra | F1 | Mean matched IoU | Complete in order /129 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Projection | 0.50 | 1,913 | 531 | 218 | 83.63% | 0.724 | 30 |
| Learned | 0.50 | 2,405 | 39 | 33 | 98.53% | 0.884 | 103 |
| Projection | 0.75 | 769 | 1,675 | 1,362 | 33.62% | 0.829 | 0 |
| Learned | 0.75 | 2,284 | 160 | 154 | 93.57% | 0.894 | 54 |

There were 73 newly complete pages and no losses at IoU 0.50. The
paired gain was **56.59 percentage points** (95% interval 43.64 to
69.03). Pooled F1 rose 14.90 points (9.19 to 21.15) and 59.95 points
(54.36 to 65.57), respectively. This passes the predefined geometry
comparison with projection. Intervals use 5,000 paired draws of 25
whole folders, seed 7401. Both methods had zero inversions, so removing
the order criterion leaves the counts unchanged. All references were
already ordered by vertical center. This sample cannot test columns
or irregular reading order.

| Reference slice | Lines | Projection at 0.50 / 0.75 | Learned at 0.50 / 0.75 |
| --- | ---: | ---: | ---: |
| Portrait or square | 2,439 | 1,908 / 767 | 2,404 / 2,284 |
| Landscape | 5 | 5 / 2 | 1 / 0 |
| Close centers | 48 | 14 / 7 | 33 / 24 |
| Other centers | 2,396 | 1,899 / 762 | 2,372 / 2,260 |
| Touching an image edge | 82 | 73 / 21 | 78 / 76 |
| Interior | 2,362 | 1,840 / 748 | 2,327 / 2,208 |

The two landscape pages are a clear exception. The detector produced
14 boxes and matched one of five lines at 0.50. Projection produced
eight and matched all five. Development had no landscape pages. Only
three of 13 pages with close centers were complete at 0.50. Close
means less than 16 rows apart on a 768-row input. These reference
slices overlap and cannot attribute the unmatched predictions.

On the prepared features the six CPU networks took 1.855 seconds for
129 pages and voting took 0.121 seconds. Projection took 0.179 seconds.
These are single observations excluding feature generation, checkpoint
loading and recognition. The gain in accuracy came with higher CPU cost.

## Reproduction and checks

The [CPU selection](../eval/hand_select74.py) replayed the training
receipts, final maps, development ranking and comparison. An independent
implementation verified the geometry counts and paired intervals.
The [crop stage](../eval/hand_crops74.py) reproduced the 705 private
rasters, with 204, 422, 77 and two at widths 512, 768, 1,024 and
1,280 respectively. The observer received no page or line references.

One isolated L40S ran the [three fits](../finetune/hand_lines/emit_rows74.py)
in separate processes, in seed order. Use the [same runtime as the
previous scan study](HAND67.md), batch 32 including tails, FP32,
TF32 disabled. Forward passes including transfer to the GPU, argmax
and synchronization totaled 1.160 seconds. Full FP32 copies cost
0.113 seconds more, or 554 lines/s through all three models combined.
The largest allocator peaks were 448 MiB allocated and 1,202 MiB
reserved. This single observation excludes loading, warmup, storage,
CPU search and page preparation. No malformed greedy markers occurred.

The [workstation verifier](../eval/hand_observe74.py) checked all
three FP32 archives and reconstructed greedy paths and logical IDs.
Eight workers produced twelve reference paths per crop in 12.864 s.
Portable native replay covered 703 crops, Python repeated the two
wide cases and two native ensemble searches agreed on all 705.
The [scorer](../eval/hand_score74.py) reproduced the earlier controls.
An independent implementation reproduced all six sets of page and
line counts, paired GER intervals, and digit and exact-reading changes
for the primary comparison. Only aggregate measurements are shared.

| Private receipt | SHA-256 |
| --- | --- |
| Detector choice | `f22390b5fbbe971b14952767cdc0f5e20bca3e04b3ecf2af538905b7f852041c` |
| Independent geometry comparison | `cf7491178709a3f35c9fb31aebe45787f65162b6e98db0c930a2aebd2f14535f` |
| Scan rectangles | `26249a21007e610cfa63d5f538927d07803933cae1cbbfbf830844749a1714b8` |
| Crop inventory | `9b2c340ba31ae6e4decdf14933f3107929fc19ff6c6965f3effc232c9bd8a0e8` |
| Blind array receipt | `81c15aa18376b7e3b4ae52bf3bfe0e573972f430ded223dc383fcbdd6713bf81` |
| Raw observations | `18096a360557479124e231734e86c631a4f2a94bb5f0a95c915561a0e5ca9c09` |
| Verified decode | `97f016c724d32771a4c6bd09bbb9507eb7fa9209cc4920239a2fcc7213d03c07` |
| Page and line scores | `60fb646cc68f553ae3ff08e5ae54ac0ec3d5b2fc3ffe8935439c7c1387ed28db` |
