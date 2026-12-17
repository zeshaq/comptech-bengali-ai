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
