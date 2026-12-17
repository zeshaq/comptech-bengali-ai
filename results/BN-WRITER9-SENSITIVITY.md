# BN-HTRd writer 9 crop sensitivity, 17 December 2026

A post hoc replay of five validation pages found that **using the page
named by each annotation reduced pooled page grapheme error from 77.49%
to 15.31% for handwriting v1**. The mixed adapter moved from 78.73% to
15.41%. Its 13 empty responses on historical crops fell to zero on the
reconstructed crops. This is a diagnostic on one selected writer. It
leaves the original scores intact and provides no independent estimate
of model improvement.

## Joined-page errors

We kept all 109 original line labels in numeric page and line order. We
joined references and predictions separately with spaces within each
page, then applied the [handwriting normalization](../eval/hw_score.py)
to each joined string. Empty answers and repeated detections stayed in
the sequence. Every row sums five page-level edit distances against
4,390 code points, 2,901 graphemes and 714 words. These rates have
different boundaries from historical line-by-line scores.

| Model | Crops | Count | Empty | Code point edits | Grapheme edits | GER | Word edits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | Historical | 109 | 0 | 3402 | 2248 | 77.491% | 702 |
| v1 | Same-page boxes | 109 | 0 | 641 | 444 | 15.305% | 237 |
| v1 | Automatic v3 | 109 | 0 | 702 | 485 | 16.718% | 245 |
| v1 | Automatic v5 | 110 | 0 | 654 | 453 | 15.615% | 236 |
| Mixed | Historical | 109 | 13 | 3417 | 2284 | 78.731% | 702 |
| Mixed | Same-page boxes | 109 | 0 | 651 | 447 | 15.408% | 245 |
| Mixed | Automatic v3 | 109 | 0 | 751 | 494 | 17.029% | 260 |
| Mixed | Automatic v5 | 110 | 0 | 712 | 470 | 16.201% | 255 |

The empty column counts responses with no text after trimming outer whitespace.
Twelve historical mixed omissions occurred on page `9_5` and one on the
sliver on `9_3`. There were no token cap hits, completely empty pages
or exact pages. A second edit-distance implementation reproduced every
page's grapheme count.

| Page | Reference graphemes | v1 historical edits | v1 same-page edits | Mixed historical edits | Mixed same-page edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9_1 | 559 | 442 | 65 | 446 | 70 |
| 9_2 | 596 | 468 | 60 | 467 | 60 |
| 9_3 | 586 | 449 | 87 | 450 | 71 |
| 9_4 | 595 | 450 | 106 | 454 | 124 |
| 9_5 | 565 | 439 | 126 | 467 | 122 |

## What changed

The source is Md Ataur Rahman et al., [BN-HTRd v4](https://data.mendeley.com/datasets/743k6dm543/4),
Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We used the five public page images `9_1` through `9_5`, their corresponding
`Lines/*.txt` rectangles, the original validation records and frozen
readings. The [full crop audit](BN-CROP-AUDIT.md) covers the wider data
problem. This local reconstruction used only the five named scans.

* We decoded each page with OpenCV. For each normalized center and size
  we floored both pixel endpoints on each axis, used half-open slices and
  encoded default JPEGs. Applying each of the first four pages' annotations
  to the following scan reproduced **88 of 88** historical JPEGs byte for
  byte. Applying all 109 historical ordinals to their named scans reproduced
  zero historical JPEGs. We did not use a sixth scan to trace the last 21.
* Page `9_3` has 23 boxes for 22 labels. Its ninth box is a sliver of
  nominal width 1.999758 pixels on the named page. Flooring the endpoints
  gives a 1 × 13 crop there. The historical crop was 2 × 10. We removed
  only this box and included the final box. The remaining box centers and
  top edges increase strictly in annotation order on every page. The
  resulting line counts are 22, 22, 22, 22 and 21. This alignment is a
  geometric assumption. We did not select it by OCR output or relabel text.
* The automatic methods used their original detection order and the same
  JPEG codec. They shared 108 byte-identical crops. On pages two through
  five their crop sequences were identical. The entire v5 gain came from
  the first page. Its 22 v3 detections and 23 v5 detections shared 21
  crops. Grapheme edits fell from 105 to 73 for v1 and 100 to 76 for mixed. Each method covered all 109 annotated
  centers and covered 13 more than once. Thirteen v3 polygons and twelve
  v5 polygons contained multiple centers. These are geometry checks.
  A covered center does not establish complete ink coverage.

## Reproduction

The [replay script](../scan-service/eval/bn9_diagnostic.py) at `c642ca3`
pins the original predictions, validation manifest, source files and the
two reconstruction digests below. Preparation used Python 3.12, OpenCV
5.1.0 and NumPy 2.5.5. Keep all files private. Use the existing validation
directory with its 608-row manifest and the original `Dataset/9` directory.
Use a new staging directory.

```sh
umask 077
python3 -B -m unittest discover -s scan-service -p test_bn9_diagnostic.py
python3 -B scan-service/eval/bn9_diagnostic.py "$VAL" "$STAGE" --prepare "$WRITER9"
```

The first 109 crops follow the original validation order. Exact duplicate
JPEGs share one inference result. Every occurrence counts on its page.
The only trial inputs sent to the GPU were 220 anonymous JPEGs and their
manifest. Keep the page mapping and references on the scoring machine.

| Artifact | SHA-256 |
| --- | --- |
| `crops/manifest.jsonl` | `025d7df3bd3f6f50ae2708f56ef4712d53c93cd00c927eeda0e8f2548f32af4d` |
| `order.json` | `ee47634c73bb9afadb2ac7e77185bbc359877b4854af197fddc302dc655f224a` |

Follow the [GPU procedure](../docs/OCR-BENCH.md) and [adapter commands](../finetune/ocr_adapter/README.md)
from `fdbd5cd` using `$STAGE/crops` and two fresh outputs.
Handwriting v1 is `89dff80b34cb7c70e914d75deb67d3ab414a3c02`.
The mixed adapter SHA-256 is
`c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1`.
Both runs used one L40S, driver 580.196.07, PyTorch 2.8.0+cu128,
Transformers 5.14.1, SDPA, BF16, RGB, greedy `OCR:`, seed 42, batch
eight, dynamic cache and a 256-token cap. The earlier validation runs
used another L40S. The final five reconstructed lines also shared a batch
with different neighbors. BF16 output can vary with batch composition.

| Model | Seconds | Unique crops/s | Batch p95 ms | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 9.984 | 22.035 | 399 | 2009 | 2442 |
| Mixed | 10.095 | 21.792 | 425 | 2009 | 2324 |

These warmed timings exclude segmentation, transport and first-batch
warmup. They measure the deduplicated offline workload. Supply each
completed run directory for scoring.

```sh
python3 -B scan-service/eval/bn9_diagnostic.py "$VAL" "$STAGE" \
  --compare "$OLD_V1" "$OLD_MIXED" "$NEW_V1" "$NEW_MIXED"
```

The study changed no training data, original scores, checkpoints, prompts
or service routes. Keep the reconstructed examples outside training and
model selection. For offline rollback, reload the unchanged v1 checkpoint.
