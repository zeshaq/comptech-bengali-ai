# Fewer handwriting errors overall, more errors on many individual pages

**On all 111 Bongabdo pages the new line layout cut our reader's
grapheme error rate from 34.22% to 21.17%.** The same change in layout
reduced stock v1 from 32.91% to 20.67%. No method transcribed a full
page exactly. Retain both older layouts for comparison. The results
do not support automatic transcription, layout selection on a new
document or a change to Reader or Gateway.

We paired every page with itself. The [original question](../finetune/hand_lines/BONG76.md)
concerns the same three [Both readers](HAND-VARIATION.md) using
the same character prior on two sets of line crops. We changed only
how the layout was supplied. The [six frozen detectors](HAND74.md)
operate on grayscale page features. Both the detector and the reader
were fitted on BN-HTRd training material. Stock v1 and the beam
without the prior provide secondary checks.

## Pooled change and the typical page

| Learned layout minus v5 | Grapheme edit change | Percentage points | Paired 95% interval | Better / tied / worse pages | Median change per page |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both with prior, primary | −8,849 | −13.043 | −22.161 to −5.579 | 48 / 1 / 62 | +0.283 pp |
| Both without prior | −8,650 | −12.750 | −21.694 to −5.357 | 55 / 2 / 54 | 0.000 pp |
| Stock v1 | −8,303 | −12.238 | −20.041 to −5.820 | 62 / 2 / 47 | −0.637 pp |

The primary counts every reference grapheme once. A few large
recoveries can outweigh many small regressions. With the prior,
48 improved pages saved 10,209 edits, including 6,126 on the ten
largest recoveries. The 62 worse pages added 1,360. Across all pages
the median change was **two extra edits**. Stock v1 saved 9,146 and
added 843, with a median of five fewer edits.

The interval resamples the 49 writer labels 2,000 times with the
[previous procedure](BONGABDO-SEVEN.md). A label may cover more
than one person or repeat the same person. With the prior, 22 groups
improved and 27 worsened. Leaving out each group in turn gave pooled
changes between −14.257 and −10.659 points. For v1 the counts were
26 improved, one tied and 22 worse. The range was −13.193 to −10.338
points. The median, group counts, influence and crop breakdowns are
post hoc descriptions of these same predictions.

| Number of crops vs v5 | Pages | Reference graphemes | Edit change with prior | Without prior | Stock v1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| More | 31 | 17,037 | −9,584 | −9,381 | −8,285 |
| Equal | 59 | 37,518 | +703 | +704 | +322 |
| Fewer | 21 | 13,289 | +32 | +27 | −340 |

On 26 of the 31 pages with more crops, the prior reader improved.
On 50 of the 59 with unchanged counts, it worsened. Layouts of equal
length can use different boxes and assign ink to different rows.
These scans lack reference line boxes. The data cannot tell us how
many lines were recovered or whether any particular extra crop was
useful. Never derive a routing rule or margin setting from this panel.

## All nine readings

The denominators are 67,844 graphemes, 105,615 Unicode code points and
16,792 whitespace-delimited words across all pages. Percentages use
the complete reference totals. An empty crop remains in the ordered
join. Every crop is supported and every page has at least one crop
and nonempty text. There were no capped replies or unresolved markers.

| Reader | Layout | Grapheme edits | GER | Code point edits | CER | Word edits | WER | Empty crops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both + prior | v3 | 23,998 | 35.372% | 34,846 | 32.993% | 8,742 | 52.061% | 6 |
| Both + prior | v5 | 23,213 | 34.215% | 33,609 | 31.822% | 8,579 | 51.090% | 5 |
| Both + prior | Learned | 14,364 | 21.172% | 19,053 | 18.040% | 7,473 | 44.503% | 1 |
| Both | v3 | 24,241 | 35.730% | 34,854 | 33.001% | 8,947 | 53.281% | 5 |
| Both | v5 | 23,456 | 34.573% | 33,624 | 31.836% | 8,777 | 52.269% | 4 |
| Both | Learned | 14,806 | 21.824% | 19,063 | 18.050% | 7,699 | 45.849% | 1 |
| Stock v1 | v3 | 22,887 | 33.735% | 34,160 | 32.344% | 8,246 | 49.107% | 0 |
| Stock v1 | v5 | 22,324 | 32.905% | 33,287 | 31.517% | 8,141 | 48.481% | 0 |
| Stock v1 | Learned | 14,021 | 20.667% | 19,994 | 18.931% | 6,738 | 40.126% | 0 |

On learned boxes the character prior saved 442 grapheme edits relative
to the unweighted beam (−0.651 points, interval −1.110 to −0.257).
Against stock v1 the prior reader made 343 more grapheme edits
(+0.506 points, interval −0.911 to +1.882) and 735 more word edits.
It made 941 fewer code point edits. A lead on one metric does not
establish a better reader. Earlier exposure of stock v1 to this
collection is unknown.

## Evidence and scope

The corpus is Ayanabha Ghosh's [Bongabdo (2023)](https://archive.ics.uci.edu/dataset/894/bongabdo),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Local
derivatives include grayscale features, extracted PNGs, padded arrays,
model readings and aggregate error counts. Only anonymous crops went
to the isolated lab host. The full pages, reference text, writer labels
and occurrence maps stayed on the workstation. The [older seven-way
benchmark](BONGABDO-SEVEN.md) already used these pages. Keep the whole
collection out of selection, tuning, training and acceptance.

* A separate reconstruction verified all 5,437 crop occurrences
  (1,664 v3, 1,708 v5, 2,065 learned) and their order. The v3 and v5
  inventories shared 1,620 unique images. The learned inventory added
  2,065. All 3,817 distinct rasters were read by each Both model.
  The 512, 768, 1,024, 1,280 and 1,536 width buckets contained
  949, 2,061, 707, 86 and 14 rows respectively.
* On one L40S the three separate forward passes took 1.941, 1.945
  and 1.944 seconds, excluding copies, cold preparation and decoding.
  The [observer and replay](../eval/bong_observe76.py) verified all
  twelve decoding paths with a second implementation for 3,717 rows,
  repeated the reference on 100 wider rows, and checked both native
  ensemble searches on all 3,817. The reference took 48.42 seconds
  on eight workstation workers in this run.
* The [stock check](../eval/bong_score76.py) reused authenticated
  historical readings for 1,752 old PNGs. V1 processed 2,065 new crops
  in 259 batches in 146.17 seconds, including 130.29 seconds generating
  59,193 tokens. Peak allocator use was 2,632 MiB, reserved 3,146 MiB.
  Different batch neighbors can change v1 output. This compares full
  pipelines and is not a matched speed trial.
* The primary scorer reproduced the historical v1 totals and the
  earlier paired difference exactly. An independent implementation
  using the pinned public archive reproduced all nine totals and
  15 paired contrasts including the intervals. The [distribution
  check](../eval/bong_distribution76.py) regenerated the six relevant
  totals and three paired layout comparisons before reporting influence.

| Private record | SHA-256 |
| --- | --- |
| Detector outputs | `f05e3c53a83f4a2e6f2cddc1def21fd7ba28c176bf23105428c8f4a8739d8045` |
| Crop stage | `4278a01992a85da42421423bd1ccc500c98eb7cef577467f1ba0b9057122931b` |
| Plan | `2ef8014520461c629098647eb4bd170d05dfd505eb11300a0d70e4505511587e` |
| Emissions | `54fbba6f745ca7e82a5c652f6a4d348b103879d1aa060cbfd0be5c197d230c63` |
| Decoding | `a8e2f134e9441ddbc835f628d7c9b3c3011f31b730bc11704509233a93ead3ef` |
| V1 transfer receipt | `30987acd1fd0d3c5fbc1053e4b48187c3b4b07c14d5939cf893ebee144e55702` |
| Sealed readings | `674851220c320e42e4e953dfb8ca5f918e49e231a26bf9b270db1f0bdd79b0b1` |
| Score | `5c21515544c3de660f5c1a86804deb3ce42fec70de116d05a95b734db8a6f9dd` |
| Post hoc distribution | `081730e5ec5ea07eb3a17e3e3e716972eabe977a0b715ed9b793e0488bae2d14` |
