# Scaling the v1 handwriting adapter

**The full update produced the fewest errors on both handwriting
sources.** At three quarters strength the model got six more printed
lines and three more complete field groups right. It still lost four
printed digit sequences by value against the unmodified model. No
single setting resolved both handwriting and printed digit errors.

## Development results · 17 December 2026

The [protocol](../finetune/ocr_adapter/STRENGTH37.md) varies only the
multiplier of the same final `paired10-v1-full` update. Each of the 25
offline runs loaded stock v1 from scratch. Report every setting. All
1,316 development inputs were already used in other comparisons.
An improvement does not qualify a release.

| Fraction | BN exact / 499 | BN edits / 11,850 | BPS exact / 401 | BPS edits / 6,591 | BPS digits / 345 | BPS values / 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 311 | 488 | 8 | 6,794 | 11 | 96 |
| ¼ | 309 | 500 | 66 | 2,936 | 98 | 170 |
| ½ | 311 | 470 | 179 | 695 | 243 | 255 |
| ¾ | 312 | 469 | 251 | 317 | 292 | 292 |
| 1 | 313 | 447 | 273 | 229 | 308 | 308 |

Edits are grapheme operations and can exceed the reference length.
All seven capped generations were on stock BPS. Values preserve
order and initial zeroes while ignoring script. Moving from ¾ to full
reduced BPS grapheme error by 1.34 percentage points, descriptive
sheet-resampled interval 0.85–1.90 points. Of 298 BPS digit sequences
correct at full but wrong at zero, the three intermediate settings
recovered 86, 229 and 279, respectively. Of the 19 BN lines correct
only at the stock endpoint, they retained 10, nine and five. Similar
net changes in exact lines can hide different failures.

| Fraction | Printed exact / 128 | Printed digit value errors / 128 | Paper empty / 96 | Matched blank / 48 | Normal / 48 | Faint / 48 | Small / 48 | All four / 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 96 | 15 | 0 | 0 | 30 | 29 | 22 | 0 |
| ¼ | 97 | 17 | 1 | 0 | 39 | 35 | 30 | 0 |
| ½ | 97 | 17 | 86 | 30 | 47 | 40 | 34 | 20 |
| ¾ | 97 | 19 | 96 | 41 | 46 | 41 | 33 | 28 |
| 1 | 91 | 20 | 96 | 45 | 43 | 38 | 30 | 25 |

Each group uses one background and a field in three print treatments,
plus its blank. The 96 paper examples are a separate source. At ¾
all six printed lines correct only at the stock endpoint stayed exact.
The four numeric regressions relative to stock occurred within lines
that had already failed some part of exact-text matching. A single
exact-line metric cannot capture that risk.

## Checks and timing

All 25 starting BF16 projection digests agreed. The five final
digests were distinct and stable across sources. At zero and full
all ten prediction files matched the earlier runs byte for byte.
An independent replay checked all 6,580 observations, 830 measured
batches, 19 success trajectories and 50 paired comparisons, including
the uncertainty intervals. It checked the saved weight fingerprints
and receipts without independently recomputing live GPU products.

Warm time summed over the five sources was 78.15, 65.68, 65.44,
62.79 and 60.49 seconds in order. Token counts fell from 25,615 to
21,405. These runs include different answers, lengths and caps and
cannot establish an inference speedup. Maximum allocator use across
runs was 2,501 MiB allocated and 4,294 MiB reserved.

* Runner `3b45267`, CPU scorer `4ea8232`
* Base adapter SHA-256 `ea8e187ff83c729d631b3a6c0682364d77fd76e2f6a1c39ad0268f9c1521eeeb`
* Endpoint aggregate `b523f8719fb349f1c09f9dff07d2e17f8dce9936b3ed9ed7f1edbe23c796a682`
* Report SHA-256 `e3f65c06457822242925c5f5d337078dbd6a20e7943011e378df2ae857612fc8`
