# Can the model distinguish an empty field from faint writing?

## Development protocol, 17 December 2026

A recognizer can stop hallucinating by predicting nothing too often.
The [paper controls](OCR-ADAPTER-TRIALS.md) come from the same generator
as the empty training examples. This separate
[matched comparison](../eval/field_contrast.py) puts three kinds of
invented printed text and an empty field on **the same background**.
It uses no training labels, Reader pages or final evaluation data.

* Each of six backgrounds appears with each of eight short Bengali fields.
  The strings comprise four numbers, two words and two words with a digit.
  Across the 48 groups the backgrounds include boxes, double rules, folds,
  stains, dust and a grid. Each group has four aligned variants, shuffled
  before inference. Only hashes and relative image names leave the scorer.
* The normal and faint variants both use 42 px Noto Sans Bengali Regular
  with RAQM and ink level 10 on an 8-bit grayscale image. The mask peaks
  at 245 or 48 respectively, out of 255. The small version uses 16 px and
  a peak of 245. The blank version has no writing. These are clean renders
  and do not establish recall on actual faint handwriting.
* Compare both original models and the small and full verified adapters
  from each parent. Use the same frozen batch-eight, ordinary-cache, BF16,
  greedy `OCR:` protocol and the 256-token cap in fresh processes on one
  L40S. Count every cap. Measure nonempty blank outputs, empty positive
  outputs, exact strings after [normalization](../eval/gcer.py) retaining
  digit script, and sets where all four answers are correct. Report
  misses on faint and small examples whose normal counterpart was exact.

Prepare and score on the same workstation. Pillow 10.2.0, Python 3.12 and
the pinned Noto file produced a 192-row anonymous `manifest.jsonl` whose
SHA-256 is `5bebc480038a1d5eda78a09e0d7ba50b7fe58a9859c7cbaffcd624701c6cce1c`.
The scorer rebuilds the images and validates predictions using the exact
manifest and per-image hashes.

```sh
python3 -B eval/field_contrast.py --prepare /private/inputs
# Use /private/inputs with bench_ocr.py or finetune/ocr_adapter/predict.py.
python3 -B eval/field_contrast.py --score /private/runs/*-contrast
```

## Initial observations

The test generator and scoring rules were frozen at `87c1637`.
The following small runs used the verified BN subset and the original
3,097-row BPS input at `866f1eb`, before the
[BPS exclusion](BPS-GLYPH-AUDIT.md). Each row has the same 48 matched
groups. The positive columns count exact readings. A group is correct
only when all three strings match and the blank variant yields no text.

| Model | Empty on blank | Normal | Faint | Small | Correct groups | Empty on normal / faint / small |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Printed base | 8 | 42 | 37 | 38 | 7 | 0 / 0 / 0 |
| Base + small pilot | 41 | 46 | 40 | 35 | 31 | 0 / 1 / 3 |
| Handwriting v1 | 0 | 30 | 29 | 22 | 0 | 0 / 0 / 0 |
| v1 + small pilot | 45 | 42 | 38 | 31 | 26 | 1 / 1 / 9 |

Every blank abstention used EOS alone. The v1 parent reached the
generation cap on one small field. The v1 pilot reached it on one
blank. Both are errors. Each adapter left all 96 ordinary development
paper controls empty, which overstated performance on new backgrounds.

The paired denominator matters. Of 42 normal fields read exactly by
the v1 pilot, **15 lost their exact match at small size**, including
seven omissions. The base pilot lost 11 of 46, including three omissions.
On faint text the v1 and base pilots lost five and six exact matches,
including zero and one omissions respectively. Stock v1 lost eight
small and one faint exact match out of 30, while the printed base lost
five each out of 42. Neither original model omitted any of those
fields. Compare matched counts as well as overall accuracy when trading
off blank behavior against reading short entries.

The [fixed-size printed field experiment](../finetune/ocr_adapter/README.md#fixed-size-printed-field-comparison)
was motivated by these development observations. It uses a different
training image generator. Reusing these probes for the intervention
makes the results developmental.
