# Error 01 · archived development error analysis

**Muse missed 437 of 4,596 conjuncts (9.51%).** The frozen syllable-27
reader missed 1,058 (23.02%). This supports the descriptive hypothesis
in the [locked plan](ERROR-01-PROTOCOL.md) for this development panel.
It establishes neither an error cause nor performance on fresh books.

| Reference unit | Total | Muse missed | syllable-27 missed |
|---|---:|---:|---:|
| Code points | 103,501 | 5,043 | 10,567 |
| Bengali conjuncts | 4,596 | 437 | 1,058 |
| Words | 20,206 | 1,586 | 4,600 |
| Numbers | 298 | 70 | 84 |

The harness reconciled the four archived [Real 119](REAL119.md) readers
before comparing the two candidates. Character and conjunct figures use
ordered matching. They count unmatched reference units and omit inserted
characters. Muse emitted 1,486 extra words and 57 extra numbers.
The frozen reader emitted 4,255 and 314 respectively.

## Crop bands compared with transcript line count

| Bands per page | Pages | Reference words | Muse misses | syllable-27 misses |
|---|---:|---:|---:|---:|
| Fewer | 22 | 5,305 | 808 (15.23%) | 1,631 (30.74%) |
| Equal | 52 | 11,893 | 553 (4.65%) | 1,942 (16.33%) |
| More | 17 | 3,008 | 225 (7.48%) | 1,027 (34.14%) |

The 22 pages with fewer bands account for 808 of Muse's 1,586 misses.
The grouping depends on the reference transcript. It cannot serve as an
inference-time feature. Typeface, layout, scan quality, cropping and
transcript differences may all contribute. Investigate segmentation on
separately cleared sources before changing any reader.

The [batch handler](../scripts/batch_tasks.py) reuses the archived
development ledgers, Real 114 matcher and gcer segmentation. It performed
no model calls. The previously held-out books remain closed.
