# Reading handwriting from full scans

**Automatic v5 crops raised page grapheme error from 5.46% to 6.94%.**
Known line boxes still yielded zero completely correct pages. Better
detection would recover part of the loss, while the recognizer itself
still needs work. The v5 detector found six more lines than v3 across
33 scans but added five more unmatched regions.

These are internal [BN-HTRd training pages](../finetune/hand_lines/PAGE67.md)
by Md Ataur Rahman et al., [version 4](https://doi.org/10.17632/743k6dm543.4)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The study grayscaled, deskewed, cropped and resized pages, then read the
crops with the existing [training comparison](HAND-VARIATION.md).
The 33 pages come from eight folders excluded from those fits. The
diagnostic lines had been examined previously. Older full rehearsal
models trained on them and are excluded. No held-out partition or
external provider took part.

## Paired page results

The [predeclared comparison](../finetune/hand_lines/RECOGNITION67.md)
used the three Both readers with the fixed training-only character prior.
The page endpoint joins every emitted line in order and normalizes the
whole string once. It includes extra detections, and uses only the 31
fully labeled pages. Two partially labeled pages contribute geometry
and labeled lines only.

| Method | Grapheme edits /19,677 | GER | Word edits /4,799 | Digit values /28 | Digits and scripts /28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived JPEG | 1,075 | 5.46% | 732 | 18 | 6 |
| Known grayscale boxes | 1,075 | 5.46% | 728 | 19 | 6 |
| v3 | 1,306 | 6.64% | 781 | 16 | 5 |
| v5 | 1,365 | 6.94% | 797 | 18 | 6 |

The primary v5 difference was **+290 edits, or +1.47 percentage points**
with an exact folder-resampled 95% interval of +0.07 to +3.79. All
16,777,216 ordered draws were included. Eighteen pages worsened,
nine improved and four tied. Six of the eight folder contributions
were positive. Leaving each folder out in turn gave +1.11 to +2.00
points. V3 versus known boxes gave +1.17 points (−0.19 to +3.55).
V5 versus v3 gave +0.30 (−0.45 to +1.06). **There is no clear
page-level choice between the automatic methods.**

The two known-box results had the same total edits but different
raw text on 11 pages. Every labeled grayscale raster differed from
its archived JPEG input. The comparison also changes batch membership
and occasionally width. It cannot isolate compression effects.

## Where lines went missing

The [frozen layouts](../finetune/hand_lines/LAYOUT67.md) use actual
crop footprints projected to the original page. The matcher assigns
one detection to at most one rectangle at polygon IoU ≥ 0.5 without
using text. It checks all 706 rectangles, including four with no text
target. Both detectors matched all four. There were no order inversions
among assigned pairs.

| Detector | Crops | Matched | Missed | Extra | Mean matched IoU | Exact order and count /33 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Known boxes | 706 | 706 | 0 | 0 | 1.000 | 33 |
| v3 | 719 | 682 | 24 | 37 | 0.750 | 17 |
| v5 | 730 | 688 | 18 | 42 | 0.753 | 15 |

For the 31 complete pages only, an exploratory breakdown of the
v5 difference found the following pattern.

| Geometric outcome | Pages | Added grapheme edits |
| --- | ---: | ---: |
| No misses or extras | 14 | −67 |
| Extras only | 6 | +131 |
| Misses and extras | 11 | +226 |

Of 37 unmatched v5 detections on these pages, 34 returned nonempty
text. All 16 missed rectangles intersected some crop. Fifteen touched
an extra detection with nonempty text. A missed assignment therefore
does not prove missing ink. Ten of 72 rectangles no wider than half
their page were missed, compared with six of 595 wider rectangles.
Inspect splits and short lines on separate training material before
changing a detector. Never discard every unmatched crop by default.

## Line recognition with misses charged

Line scoring charges a missed match as an empty reading. Additional
crops contribute through the page endpoint. The strict subset contains
564 lines with less shared wording. A normalized exact hit does not
certify punctuation or literal text.

| Route | Edits /19,953 | Exact /702 | Exact digit strings /91 | Conjuncts /1,494 | Strict edits /16,452 | Strict exact /564 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived JPEG | 1,485 | 286 | 58 | 1,286 | 1,358 | 191 |
| Known grayscale | 1,485 | 288 | 58 | 1,287 | 1,358 | 193 |
| v3 | 1,880 | 285 | 52 | 1,248 | 1,563 | 197 |
| v5 | 1,713 | 289 | 54 | 1,263 | 1,425 | 201 |

V5's 18 missed lines cost 273 extra edits versus known boxes. The
684 matches saved 45, leaving a net cost of 228. V3's misses cost
386 edits and its matches added nine. V5 therefore saved 167 edits
against v3 at line level while adding 59 on joined pages. The page
comparison includes additional text and line order, allows edits
across boundaries and has two fewer source pages.

## Secondary methods and verification

Joined-page grapheme edits, each over the same 19,677 targets. Each
greedy triple lists individual fits in order 1217, 1218 and 1219.

| Training and decoding | JPEG | Known | v3 | v5 |
| --- | ---: | ---: | ---: | ---: |
| Original individual greedy | 1554 / 1547 / 1592 | 1543 / 1548 / 1594 | 1683 / 1743 / 1712 | 1779 / 1833 / 1798 |
| Original ensemble greedy | 1,681 | 1,682 | 1,644 | 1,683 |
| Original ensemble beam | 1,277 | 1,279 | 1,483 | 1,595 |
| Original ensemble with prior | 1,178 | 1,175 | 1,302 | 1,396 |
| Both individual greedy | 1581 / 1512 / 1516 | 1575 / 1510 / 1516 | 1729 / 1685 / 1700 | 1781 / 1752 / 1762 |
| Both ensemble greedy | 1,416 | 1,418 | 1,487 | 1,533 |
| Both ensemble beam | 1,263 | 1,261 | 1,436 | 1,523 |
| Both ensemble with prior | 1,075 | 1,075 | 1,306 | 1,365 |

All twelve v5 minus known-box estimates were positive. Only the
predeclared primary interval excluded zero. These are correlated
development comparisons. They cannot establish a ranking on new writers.

Six isolated FP32 processes each read the same 1,499 anonymous inputs
for 2,155 logical crops. Each took 0.722–0.726 s for the forward path
including greedy readback and 0.078–0.083 s for the full output copies.
Peak allocated and reserved GPU memory were 447.85 and 1,202 MiB.
Only blinded padded line inputs went to the GPU host. The
[replay](../eval/hand_observe67.py) checked all greedy frames. Python
and the original native search agreed on all twelve paths for 1,493
crops per condition. The [ensemble implementation](ENSEMBLE68.md)
agreed on every weighted winner including the six longer crops.

An independent implementation checked the projected polygons and
assignments, then matched all 144 route results, 216 paired records,
folder counts and intervals in the [score](../eval/hand_score67.py)
using a separate edit-distance implementation. No release or application
changed.

| Private receipt | SHA-256 |
| --- | --- |
| Six observations | `4d06f0525fbcf85514bbb3e2375647c6074553b777593d2899b1e64cec672935` |
| Decoded paths | `fb407a1e56d48adc1cba5f999fd8b3e018ffbd9d40d2d82a1c9cdb0e39093cf7` |
| Aggregate | `94157ce5d0f712e3a9def88121356a8682475ad7dffd21fed82de7bc39211891` |
