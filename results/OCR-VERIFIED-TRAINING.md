# Handwriting rehearsal from two starting points

## Before the BPS exclusions

The [BN audit](BN-CROP-AUDIT.md) found misplaced pixels in a historical
mix. Before the [BPS audit](BPS-GLYPH-AUDIT.md), we ran the same small
recipe from each parent on the corrected BN subset. Retain these runs
for diagnosis. They still used all 3,097 BPS training composites.
The [paired recipe](../finetune/ocr_adapter/README.md) at `866f1eb`
used 1,549 verified BN lines, 512 synthetic blanks, 5,158 examples in
total and 1,290 optimizer steps. The two original models were evaluated
again on the exact same input order and batches.

| Parent or pilot | BN exact / 499 | BN grapheme edits / 11,850 | BPS exact / 401 | BPS grapheme edits / 6,591 | Printed exact / 128 | Changed digit sequence / 128 | Nonempty on blank / 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 137 | 2,260 | 25 | 3,520 | 113 | 14 | 96 |
| Base + pilot | 140 | 2,073 | 166 | 703 | 107 | 19 | 0 |
| v1 | 311 | 488 | 8 | 6,794 | 96 | 16 | 96 |
| v1 + pilot | 308 | 709 | 272 | 239 | 93 | 19 | 0 |

One v1 pilot output consumed the 256-token cap and caused 252 of the
709 grapheme edits on BN. The table keeps it in full. Stock v1 had
seven capped BPS outputs. The printed base had 15 capped answers on
paper. Neither pilot blanked a BN, BPS or longer printed line, but both
missed short text in the [matched field comparison](OCR-FIELD-CONTRAST.md).

Comparing v1 to a retrospective slice of an older 608-image run would
change the baseline. The same 499 images then had 313 exact readings
and 490 edits. Rebatching them directly changed 13 normalized answers
to produce 311 exact and 488 edits. The independent
[scheduling study](BN-GPU-SCHEDULING.md) reproduced the latter result.

| Pilot | Training seconds | Examples/s | Peak allocated / reserved MiB | Adapter SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Base | 305.66 | 33.75 | 10,549 / 22,670 | `537b97d4d1386597fdf260b9c9e9cf1b934e6ccdcf59a48f6bfda499178f2bb3` |
| v1 | 358.62 | 28.77 | 10,548 / 21,888 | `1fa72b26be64721117555c9b3af3505df9f736223abc8776e0debdb9ff23ee8e` |

The next intermediate set of 3,065 BPS lines still contained a
worksheet misfiled as a glyph. It served only for training performance
checks at `8a296d9` and `55e57d0`. Exclude these artifacts from model
selection.
