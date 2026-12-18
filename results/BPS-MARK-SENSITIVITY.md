# Do stray training marks affect digit recognition?

## Frozen input comparison · 17 December 2026

Compare two fresh small v1 adapters under the [fields11 recipe](OCR-FIELD-CONTRAST.md).
Keep the 1,549 verified BN rehearsal lines, 512 printed-field and blank
controls, 3,044 BPS composites, model parent, optimizer and sample order
fixed. Use the same deterministic Torch configuration in both arms,
seed 1217, batch eight and two epochs (1,278 updates). Compare the final
checkpoints. Only the BPS training image bytes vary.

The [training-only review](BPS-TRAINING-QUALITY.md) proposed 14 masks
with potentially detachable interference. A second reviewer confirmed
separable marks on 12. Two remained unchanged because the apparent
interference could belong to the digit. The review retained disconnected
parts of intended numerals and sometimes removed a larger crossed-out
form. Component area alone cannot identify the intended digit.

| Verified training effect | Count |
| --- | ---: |
| Original JPEGs reproduced byte for byte | 3,044 |
| Positions in all 14 proposed masks | 172 in 102 lines |
| Approved components | 13 in 12 masks |
| Affected glyph placements | 153 in 91 lines |
| JPEGs and decoded images changed | 91 |
| JPEGs unchanged byte for byte | 2,953 |
| Distinct treatment rasters | 3,044 |

## Reproduction

The [generator](../finetune/ocr_adapter/clean_training_marks.py) requires
the guarded training directory, local publisher raw root and two private
files. Run offline with Python 3.12.3, OpenCV 5.1.0 and NumPy 2.5.5.
Omit `--stage` for validation alone. The optional output must be a new
directory under an existing private parent outside Git.

```sh
python3 -B -m unittest discover -s finetune/ocr_adapter -p test_clean_training_marks.py
python3 -B finetune/ocr_adapter/clean_training_marks.py \
  "$BPS_TRAIN" "$BPS_RAW" "$PRIVATE/review.json" "$PRIVATE/control.jsonl" \
  --stage "$NEW_STAGE/train"
```

* Filter filenames to the 281 approved [training sheets](BPS-GLYPH-AUDIT.md)
  before opening any raw image. The pinned inventory contains 16,850
  files with 16,844 distinct sheet and class combinations. Six extra
  files repeat the exact bytes of an approved source.
* The private control ledger aligns the original seeded random stream
  to retained rows. It records how many 32-bit draws to skip over omitted
  records and whether the original renderer first loaded the sheet on
  that row. Reconstruct each accepted sheet rank, complete token sequence
  and pre-render state. Check the original JPEG, dimensions and quality.
  The ledger was derived from training controls, so this is a reproducibility
  check on known data.
* The review ledger identifies confirmed 8-connected components by hashes
  of their binary support on the full opacity mask. Zero only those pixels
  before resizing. Keep the full mask rectangle, glyph positions, scale,
  blank margins, noise, blur and compression settings. Verify the two
  random streams agree after rendering. Uncompressed changes must lighten
  pixels within the selected glyph rectangles plus at most one pixel for
  the 3 × 3 blur. JPEG compression can affect neighboring pixels.
* Verify both inventories in memory before writing the treatment. Retain
  row order, IDs, filenames, writer keys and complete targets. Only
  `image_sha256` changes for affected rows. Keep all observations, source
  identities, ledgers and individual images private.

| Training manifest | SHA-256 |
| --- | --- |
| Guarded control | `09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1` |
| Mark removal | `c93d1783ccad64d82fcc65d4a92e48edfec12d9e8cb85fbf5075f557e0ec6aae` |

Assess digit value and script changes, omissions and blank false readings
on the same development examples in both arms. Count capped responses.
The selected marks are a small, visually reviewed subset. This comparison
cannot estimate general label quality or the effect of repairing faint strokes.

Source [BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3) by
Md Monir Ahammod Bin Atique under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes include ink extraction, removal of selected marks, resizing and
compositing on synthetic backgrounds.

## Matched results · 17 December 2026

**Keep this change experimental.** On 246 numerals, the four changed
answers all went from correct to wrong. On longer BPS lines the net
change was five additional grapheme edits. BN handwriting and synthetic
print had fewer total edits. A low edit total can hide a new field error.

Both [training jobs](../finetune/ocr_adapter/train_marks.py) at `999c095`
used strict Torch, the same prefetch settings and one L40S. The runs took
379.14 and 376.56 seconds and each allocated up to 10,586.73 MiB.
The [paired scorer](../finetune/ocr_adapter/score_training_marks.py)
at `a0a3867` checked the final adapters on the same six development
sets. Gains and losses count exact readings after the original scoring
normalization. Digit counts compare the ordered decimal characters.

| Set | Exact, control → removal | Gained / lost | Grapheme edits | Exact digit sequences |
| --- | ---: | ---: | ---: | ---: |
| BN, 499 | 303 → 305 | 11 / 9 | 470 → 459 of 11,850 | 24 → 24 of 28 |
| BPS, 401 | 267 → 262 | 8 / 13 | 246 → 251 of 6,591 | 308 → 303 of 345 |
| Print, 128 | 94 → 93 | 0 / 1 | 61 → 49 of 2,596 | 108 → 110 of 128 |
| Handwritten fields, 246 | 235 → 231 | 0 / 4 | | 235 → 231 of 246 |
| Printed fields, 144 | 125 → 125 | 0 / 0 | 19 → 19 of 306 | 91 → 91 of 108 |

* BN had three value errors and one script-only error in each arm.
  BPS value errors rose from 37 to 42, with four to eight shortened
  digit sequences. Introduced digits rose from one to two on both
  the 471 BN and 56 BPS lines without reference digits. Print value
  errors fell from 20 to 18. Entirely missing digit sequences on print
  fell from ten to three. No other set had a script-only change.
* Across the 82 handwritten groups, normal exact readings fell from
  80 to 78 and faint from 77 to 75. Small stayed at 78. Both arms
  kept all 82 blanks empty. All-four success went from 76 to 74.
  The printed fields had 47 normal, 43 faint and 35 small exact of
  48 each, unchanged. Neither arm returned an empty positive answer.
* Both kept all 96 plain paper controls empty. On 48 printed-field
  backgrounds, false readings rose from four to five and those with
  digits from two to four. The removal arm reached the token cap on
  one blank. This was the only cap in either arm across all six sets.

| Arm | Adapter SHA-256 |
| --- | --- |
| Control | `416175302822be88f6951792f555e68a2d7c4e72628753a9e7229cd2a1500fd1` |
| Removal | `19c87fa64964b2612f249e5d79240643dc51f028247a4ddb1ca9a3593c6f415c` |

This tests one reviewed intervention and one training seed. It cannot
separate effects by component, establish writer generalization or justify
automatically removing disconnected parts of Bengali digits.
