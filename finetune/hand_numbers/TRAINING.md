# Handwritten Bengali number fields for training

This CPU renderer supplies two **matched training sets** for a new
CTC recognizer on prelocated numeric crops. No prior model, evaluation
data, language model, text correction or page detection is involved.
Every row is synthetic, including the blanks. Use the same training
order, seeds, architecture and update budget for comparisons.

## Provenance and boundaries

[BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3) by Md Monir
Ahammod Bin Atique is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We extracted isolated digit masks, rescaled them and composed artificial
fields with changes to placement, scale, paper, contrast and blur.
Keep this attribution and change notice with the derivatives.

The [guarded training manifest](../../results/BPS-GLYPH-AUDIT.md) pins
3,044 rows and supplies the only authorized training sheet list.
The [existing source checker](../ocr_adapter/hand_fields.py) selects
eligible raw numeral JPEGs across the publisher's pooled directories
before opening any glyph. Reserved evaluation sheets and all four
quarantined sheets stay excluded. The original source, label map, mask
procedure and aggregate ledgers are pinned. There is no relabeling,
manual cleaning, substitution or sampling from a second sheet to
supply a missing digit.

The 281 eligible sheets provide 2,797 numeral crops, of which 2,780
pass the original extraction checks. The 257 complete sheets have all
ten digits. Another 20 have nine, two have eight, and two have seven.
Only 268 supply zero. Every available mask occurs on its own and in
the same training pool for both arms. Repeated digits within an example
reuse that sheet's mask. A sheet is a proxy for authorship. Residual
artifacts, detached marks or label errors can recur, and composed
strings do not establish performance on naturally written numbers.

## Composition and model input

A deterministic shuffle mixes all sheets. Each contributes 32 blanks,
32 single digits, 32 two-digit fields and 40 of each length from three
through six. Within each multi-digit length we force eight leading
zeroes where available and eight adjacent repeats in separate slots.
Additional instances arise by chance. Every length on every sheet has
equal counts in each of eight paper conditions.

* **Plain** uses white minus the resized source opacity. All plain blanks
  are intentionally white. The input set can contain identical crops.
* **Varied** uses the same masks and integer centers, with scale changed
  around those centers. Each crop gets one of four ink contrast bands
  spanning 70–205 gray levels, shaded paper, fine grain, and either no
  blur or Gaussian blur with sigma 0.45, 0.7 or 1 pixel. Half the
  positives and half the blanks have a thin nearby horizontal rule.
  Resizing uses area interpolation and even dimensions. The renderer
  reserves the wider of the two glyph sizes before adding gaps of
  3–9 pixels. It requires at least 12 pixels per resized glyph at
  opacity 64 or greater, and at least 12 varied pixels at least 12
  gray levels darker than the matching paper within that glyph's box.
  This checks visibility without deciding whether a label is correct.

Only the private `train/` directory is intended for the model host.
Its `hashes.json` contains `version`, `n` and a `sha256` map keyed by
the four array basenames including extensions. Validate these pins and
load the C-order NumPy v1 arrays with `allow_pickle=False`.

| File | Type | Shape | Contents |
| --- | --- | --- | --- |
| `plain.npy` | uint8 | 71936 × 48 × 288 | Full-strength grayscale |
| `varied.npy` | uint8 | 71936 × 48 × 288 | Matched varied grayscale |
| `targets.npy` | int32 little-endian | 71936 × 6 | Bengali ০…৯ as IDs 1…10, zero-padded |
| `lengths.npy` | int32 little-endian | 71936 | Target length from 0 to 6 |

Dark ink has lower values. Reserve ID 0 for CTC blank and target
padding. Leading Bengali zero has ID 1. Keep repeated targets and
provide at least 11 output time steps for six identical digits.
There are no letter negatives, real paper backgrounds, adjacent
fields, crossed-out values or touching glyphs in this experiment.

## Workstation reproduction

Use Python 3.12.3, Pillow 10.2.0, NumPy 2.5.5 and OpenCV 5.1.0 on CPU.
Set `TRAIN` to the guarded training directory, `RAW` to the authorized
BPS2025 raw root, and `DEST` to a new path in owner-only storage
outside Git. Keep the raw inventory, masks ledger, per-row composition
record and summary alongside `train/` on the workstation only.

```sh
umask 077
python3 -B -m unittest discover -s finetune/hand_numbers -p 'test_render.py'
python3 -B finetune/hand_numbers/render.py "$TRAIN" "$RAW" "$DEST"
python3 -B finetune/hand_numbers/render.py "$TRAIN" "$RAW" "$DEST" --verify
```

Verification rebuilds every pair from the pinned source inventory
and checks all arrays, ledger entries and aggregate metadata. It writes
no staged files. Use the same source revision and pinned environment.

## Frozen training inventory

The staged arrays contain 71,936 pairs, 8,992 of them blank, with
229,296 digit placements. There are 14,898 multi-digit leading-zero
fields and 23,028 fields with adjacent repeats. Each accepted
mask occurs 48–150 times per arm. At least 34 pixels passed the varied
visibility check for every positioned digit.

A full source replay reproduced the staged bytes. A separate readback
checked the ledger against the sheet whitelist, class map, padding,
positions and hashes. The plain arm has 62,944
distinct images. In addition to the white blanks, one positive image
occurs twice with the same target. All 71,936 varied images are
distinct. Neither arm has conflicting targets for identical pixels.
The SHA-256 of `train/hashes.json` is
`dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a`.
