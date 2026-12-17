# Handwriting line pilot · training data only

Use the verified training partition of [BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4)
by Md Ataur Rahman et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The project [crop audit](../../results/BN-CROP-AUDIT.md) identifies the
physical lines. We split these training crops internally, converted to
grayscale, resized, padded and encoded their existing transcripts.
Keep this attribution and change history with the private derivatives.
This exercise reads no external validation or test partition.

## Inventory

All 11,936 RGB JPEGs match the manifest. The 670,757,712 source bytes
decode to 11,936 distinct grayscale rasters. The images span 44–2,922
pixels in width and 14–507 in height. Width divided by height has a
median of 11.24 and ranges from 1.18 to 31.09.

At a fixed grayscale threshold below 128, the median dark fraction is
7.63%, with a range of 1.02–100%. Fifty-five crops have a majority of
dark pixels and one is entirely below the threshold. The 99th minus
1st intensity percentile ranges from 64 to 255. Dark pixels touch at
least one edge in 9,975 crops. These are screening measures. They cannot
establish clipping or legibility. Keep every line with no thresholding,
contrast changes, cropping or automatic corrections.

All transcripts are nonempty and NFC. There are 1,456 lines with decimal
digits and 29 with Unicode format marks. Keep the original logical code
point sequence, including punctuation, digit scripts and format marks.
The alternative handwriting scoring normalizer `hw_score.hn` changes
1,127 references. A second application changes whitespace on 568 lines.
Apply it once per side when comparing with the existing handwriting
scorer. The project grapheme comparison uses `gcer.seg`.

| Units | All types | Fit types | Singletons in fit | Internal blind unknown occurrences / lines | Adjacent repeats in all lines |
| --- | ---: | ---: | ---: | ---: | ---: |
| NFC code points | 162 | 161 | 7 | 1 / 1 | 1,088 |
| NFC graphemes | 1,199 | 1,180 | 171 | 22 / 20 | 1,139 |
| Handwriting-normalized points | 155 | 154 | 7 | 1 / 1 | 1,726 |
| Handwriting-normalized graphemes | 1,192 | 1,173 | 171 | 22 / 20 | 1,777 |

Fit on the 161 NFC code points in ascending scalar order with IDs 1–161.
Reserve ID 0 for CTC blank and right padding. The vocabulary excludes one
character occurrence in the internal diagnostic. Keep that line in both
diagnostic denominators. The class sequence has 506,635 original code
points overall. Of these lines, 1,004 contain adjacent identical points,
and the longest repeated run is four. Code points reduce sparsity and
retain literal targets, though logical and visible glyph order may differ.

## Fixed internal split

There are 135 writer-folder tags, with 5–416 lines each. Among 11,293
distinct NFC lines, 221 occur across writers and account for 843 images.
Writer folders proxy authorship. They do not prove identity.

Sort the tags by SHA-256 of the UTF-8 string `bn-hand-lines-v1/` followed
by the original writer tag. Reserve the first eight whole folders.
Keep 11,234 lines from 127 folders for fitting. Among the remaining
702, 84 literal transcripts appear in fitting. Flag a nested **strict**
subset using one pass of `hn`, replacing Unicode punctuation with spaces
and splitting on whitespace. Exclude empty wording and any matching
five-word window within a fit line. For shorter lines exclude any match
of the complete phrase within a fit line. No window crosses a line break.

This leaves 564 lines across all eight folders with zero literal repeats.
Of these, 364 contain at least one word outside the fit inventory. This
filter still permits individual familiar words, shorter shared phrases
and overlap across line boundaries. Report all 702 and the nested 564
separately. Both are internal training diagnostics.

## Width, targets and CTC

Resize the full image to height 48 with Pillow LANCZOS and round its
aspect-preserving width to the nearest integer. Natural widths range
from 56 to 1,492 pixels, with median 540 and 95th percentile 813.
The CTC minimum is target length plus one frame per adjacent repeat.
Using only floor(width / 4) frames leaves ten NFC code point lines and
three grapheme lines short at **each** candidate cap of 1,280, 1,536
and 2,048. Two images exceed 1,280. None exceed the other caps.

Place the image eight pixels from the left on white and reserve at
least eight pixels to its right. Select the narrowest bucket that fits
using image geometry alone. Count every frame in the bucket, including
right padding. Every target then fits, with minimum frame surplus 49
for fitting and 61 for the internal diagnostic. This arithmetic permits
alignment but cannot guarantee a useful alignment over visible ink.

| Bucket | Frames at stride 4 | Fit | Blind | Of which strict |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 128 | 4,395 | 242 | 179 |
| 768 | 192 | 5,801 | 394 | 323 |
| 1,024 | 256 | 968 | 66 | 62 |
| 1,280 | 320 | 67 | 0 | 0 |
| 1,536 | 384 | 3 | 0 | 0 |

## Local reproduction

Use Python 3.12.3, Pillow 10.2.0 and NumPy 2.5.5. Set `TRAIN` to the
verified full training directory and `OUT` to a fresh path under an
owner-only directory outside Git. The audit and tests need no model.

```sh
umask 077
D=finetune/hand_lines
python3 -B -m unittest discover -s "$D" -p 'test_*.py'
python3 -B "$D/inventory.py" "$TRAIN"
python3 -B "$D/stage.py" "$TRAIN" "$OUT"
python3 -B "$D/stage.py" "$TRAIN" "$OUT" --verify
```

Only `fit/` is for fitting. For each width W, `images_W.npy` is uint8
N × 48 × W, `targets_W.npy` is little-endian int32 N × 128 and
`lengths_W.npy` is little-endian int32 N. Retain partial batches.
The independent `blind/` directory contains only the three nonempty
image buckets and their checksums. Use C-order arrays with
`allow_pickle=False`. The two `hashes.json` files pin their respective
arrays. Slot order is shuffled independently per partition and width.

Keep `vocabulary.json`, `index.jsonl` and `summary.json` on the
workstation. Decode nonblank IDs from `characters[id - 1]`. The index
maps zero-based original manifest offsets to split, bucket, zero-based
array slot and strict membership. These fields never accompany the arrays.
An independent readback found no duplicate resized crops, overlapping
writer tags, incorrect margins or mismatched fitting targets. Full
replay from the source JPEGs reproduced all arrays and index entries.

| Aggregate pin | SHA-256 |
| --- | --- |
| Training manifest | `4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619` |
| Split indices | `2607a74ff55d373a63e3e04e24d5597b65bf29c59d8a099b5d66df5d9006ad3c` |
| Fit vocabulary | `7562f8a47c200c78f2797e7eb0b80dae6f945dd18a6cd2740e609274f3053b37` |
| Fit checksums | `39eaf35f1c265c90ba6b6dfc8b808a1e6ead33b4c2ef5337dca51f35c0823810` |
| Blind checksums | `89d866af697ed8c7fab4355cee201bc3d50b1c4d8191fe2b086049f9790233d0` |
