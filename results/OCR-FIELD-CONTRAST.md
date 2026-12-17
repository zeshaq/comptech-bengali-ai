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

## Verified paired training

**Full v1 read eight of 13 previously omitted fields exactly.**
The other five, all small, received incorrect readings. Three additional
blanks produced text. The [printed-field recipe](../finetune/ocr_adapter/README.md#fixed-size-printed-field-comparison)
replaced 256 of the 512 blank training targets. The ordinary paired
control kept all 512. Both used the corrected BPS set, identical image
counts, canvas sizes, data order and optimization schedules within each
size. Small had 5,105 training rows and full had 15,492. All four
new runs started from a fresh parent. Each row below uses the same
48 groups as above. Field scores count exact answers and permit no
substitution between Bengali and ASCII digits.

| Parent, size and recipe | Empty on blank | Normal | Faint | Small | Correct groups | Empty on normal / faint / small | Changed digits / 108 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Base small, blanks | 42 | 46 | 41 | 36 | 33 | 0 / 1 / 3 | 21 |
| Base small, fields | 41 | 47 | 47 | 39 | 35 | 0 / 0 / 1 | 11 |
| Base full, blanks | 41 | 46 | 42 | 35 | 30 | 0 / 1 / 3 | 21 |
| Base full, fields | 41 | 48 | 45 | 39 | 34 | 0 / 0 / 1 | 12 |
| v1 small, blanks | 45 | 40 | 36 | 31 | 27 | 2 / 2 / 4 | 27 |
| v1 small, fields | 44 | 47 | 43 | 35 | 31 | 0 / 0 / 0 | 17 |
| v1 full, blanks | 45 | 43 | 38 | 30 | 25 | 3 / 3 / 7 | 28 |
| v1 full, fields | 42 | 47 | 44 | 34 | 30 | 0 / 0 / 0 | 17 |

Each mode has 36 fields with digits. Count a change if the ordered
digits differ, including an omitted reading. All changes affected the
numeric sequence except one script-only change for the full base blank
control. All eight runs abstained on the 96 familiar paper probes.
On the new backgrounds, base small with blank training and both full
base recipes reached the cap on one blank each. Small v1 with blank
training capped on a small positive field. No other answer capped.
All empty blank answers contained only EOS.

A direct paired comparison found **zero lost exact positive readings**
when switching to fields in each of the four comparisons. Complete
groups gained and lost were 3/1 for base small, 4/0 for base full, 5/1
for v1 small and 5/0 for v1 full. The full v1 field run still lost 13
of its 47 normal exact matches at small size, compared with 15 of 43
for the blank control. None of its losses was an empty answer. The
counts cannot distinguish the effect of fewer blank targets from
adding short positive text.

### Effects beyond the matched fields

Use the [same five-set verification](../finetune/ocr_adapter/STUDY.md)
and [handwriting normalization](OCR-VERIFIED-TRAINING.md). Each pair
below goes from blanks to printed fields. Report total grapheme edits
for 499 handwritten prose lines, 401 composites and 128 printed lines.
The final column counts printed lines with a changed numeric value.

| Parent and size | Prose edits / 11,850 | Composite edits / 6,591 | Print edits / 2,596 | Value changes / 128 |
| --- | ---: | ---: | ---: | ---: |
| Base small | 2,176 → 2,176 | 716 → 710 | 59 → 62 | 20 → 21 |
| Base full | 1,857 → 1,902 | 736 → 717 | 41 → 39 | 23 → 23 |
| v1 small | 493 → 485 | 247 → 246 | 52 → 70 | 21 → 21 |
| v1 full | 447 → 447 | 229 → 240 | 58 → 45 | 20 → 21 |

For the full base, exact prose readings rose from 146 to 153 despite
more total edits. For full v1, **47 normalized prose answers changed**
despite equal edit totals. Four lines became exact and five lost exact
status. Its four writer folders changed by −3, +2, −3 and +4 edits.
Full v1 read 268 composites exactly after field training versus 273
before. Neither parent showed a uniform advantage across tasks. All
four field runs returned nonempty, uncapped text for the three sets.

### Reproduction and resource use

The trainer and text-only adapter were frozen at `5237448`. Use the
same [GPU runtime and decoding](OCR-VERIFIED-TRAINING.md) and evaluate
only the last epoch. The full base field run included the serial timing
instrumentation from the [input study](OCR-INPUT-PREFETCH.md).
Times include validation and saving. Memory is allocated / reserved
MiB, rounded. These SHA-256 values came from independent file reads.

| Field adapter | Training seconds | Peak memory | Adapter SHA-256 |
| --- | ---: | ---: | --- |
| Base small | 305.73 | 10,540 / 23,246 | `007cc9d4a21766acd75723e754bb40128b993a85f25ba7821551b158aa94ec70` |
| Base full | 1,163.69 | 10,869 / 19,208 | `69d56de23906cf605bcba89a8949755620d758551dbfa0fdd0cc645b72f518f1` |
| v1 small | 352.17 | 10,540 / 23,204 | `1e18154c2ebbc6645bc0bfc1643409e564409967ce5fd0bf921f35d59275d9d5` |
| v1 full | 1,368.54 | 10,869 / 19,060 | `a53e993b18b8a92a49214159a46c77c72951a85ff92bf355ef13d5f83c7b91be` |

Keep these comparisons developmental and retain the original snapshots
as controls. The [new numeral forms](BANGLALEKHA-TRANSFER.md) were
reserved in advance and never used for this intervention.
