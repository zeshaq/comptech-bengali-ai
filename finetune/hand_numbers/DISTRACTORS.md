# Matched non-target fields for training

[This CPU generator](distractors.py) pairs every nonblank [varied training field](TRAINING.md) with one field containing no Bengali numeral. Its purpose is to study whether a known handwritten numeral crop needs human review. It supplies training examples only. There are no generic page crops, new blank targets, recognition results or acceptance thresholds here.

## Construction

The [BPS2025 training exclusions](../../results/BPS-GLYPH-AUDIT.md) apply before any source image is opened. The [pinned training manifest](../ocr_adapter/hand_fields.py) verifies 3,044 rows and a whitelist of 281 sheets. Directory listings cover all three publisher pools because each contains eligible sheets. The code checks membership by filename first and opens only approved training glyphs. No development, test or personal documents enter this stage.

* The [directory class map](../bps_integrity.py) supplies independent vowels and consonants in classes 00–46, through khanda ta. Classes 47–49 are excluded. Every selected letter filename has the same numeric suffix as its directory class. Among 13,212 eligible files, six extra copies repeat a sheet and class with identical bytes. The 13,206 distinct keys have unique JPEG hashes. Conflicting keys or collisions with training numerals stop construction.
* The [original extractor](../v2/build_bps_lines.py) retained 12,773 tight masks, at least 33 on every sheet. The ledger binds the 433 extraction failures too. Accepted letter masks are distinct by dimensions and opacity bytes and disjoint from accepted numeral masks. The positive replay keeps the original directory map for numeral classes 50–59 and the original source pins. Numeral filename suffixes vary.
* Printed alternatives use the four pinned Noto Sans and Serif Latin regular and bold faces. Each candidate is a tight 80 px font mask. The generator rejects missing and faint glyphs and checks the installed license digest. Every printed family has equal field counts across faces.

Assignments rotate through blocks of eight within each sheet and positive length. The ratio of handwritten letters to ASCII numerals to Latin letters to symbols is exactly 4 to 2 to 1 to 1 there. Every sheet supplies 112 handwritten fields from that same sheet. Per paper style the four counts are 3,934, 1,967, 983–984 and 983–984. Every field has the same number of symbols as its positive, from one to six.

| Family | Fields | Placements | Masks used / available | Uses per selected mask |
| --- | ---: | ---: | ---: | ---: |
| Handwritten Bengali letters | 31,472 | 114,648 | 11,880 / 12,773 | 1–65 |
| Printed ASCII digits | 15,736 | 57,324 | 40 / 40 | 358–3,110 |
| Printed Latin letters | 7,868 | 28,662 | 202 / 208 | 3–154 |
| Printed symbols | 7,868 | 28,662 | 48 / 48 | 589–607 |

A mask means one sheet and class, or one face and character. The selections include all 47 letter classes, all 10 ASCII digits, 52 Latin letters and 12 symbols. The generator favors comparable aspect ratios and less-used masks with seeded tie variation. It scales each mask proportionally and centers it with zero padding inside the source-sized slot. The original [renderer](render.py) receives the same mask dimensions, style and row index as for the positive. This preserves both sets of placement boxes, blur, contrast, grain, paper slope, rule and background. Visible glyph extents can differ within a slot.

The generator replayed all 62,944 positives against the existing varied array. Every replacement passed the original resize and visibility tests. At least 24 pixels per slot were 12 gray levels or more below the local paper. A separate readback checked all row bindings, symbol counts, masks, field hashes and background equality outside the 5 × 5 blur footprints. All 62,944 images were distinct. None matched any of the 71,936 varied training images.

**Possible shortcuts.** Every replacement uses distinct symbols within its field, whereas 32,976 positives repeat at least one digit. Proportional padding, source quality and family-specific shape frequencies can also provide cues. A sheet is a proxy for authorship. Extraction and collision checks cannot certify every source class. These synthetic strings cannot establish safe routing on connected handwriting, repeated non-numerals, mixed content, natural backgrounds or unfamiliar scripts.

## Private reconstruction

Use Python 3.12.3, NumPy 2.5.5, OpenCV 5.1.0, Pillow 10.2.0, FreeType 2.13.2 and RAQM 0.10.1. Run from this directory with `RAW` set to the BPS2025 raw training source root and an owner-only lab directory outside Git. Omit `--verify` for first creation in a fresh destination.

```bash
umask 077
python3 -B -m unittest test_distractors test_render
lab="$HOME/bengali-lab-1217"
python3 -B distractors.py "$lab/recheck10/train" "$RAW" \
  "$lab/hand46/train" "$lab/hand-distractors49" --verify
```

Only `hand-distractors49/train/` is model input. It contains `distractors.npy`, C-order uint8 with shape 62,944 × 48 × 288, and `hashes.json`. Bind row `j` to original row `np.flatnonzero(lengths)[j]` before any shuffle. The manifest version is `hand-distractors-v1`. It binds the original training manifest in `positives`, the SHA-256 of the ascending little-endian uint32 index bytes in `indices`, row count `n` and file digest map `sha256`. Keep all other files on the workstation, including the private per-field ledger.

| Artifact | SHA-256 |
| --- | --- |
| Generator | `9577a8e2b5dd491d72a78a2d29b4339e9ca7f465bee2f02a2192cc18a5f65130` |
| Original training manifest | `dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a` |
| Index bytes | `3e1e41c5b0096aa3fe33b07ee26e604511a2ce086ca3ecbfed4a1cecb89a9b75` |
| `train/distractors.npy` | `26e2fb3a0203a4a650098e5257a643d10b6746a29243f054184860a48c235510` |
| `train/hashes.json` | `81ea7de14c5d2039e2f4a7ef6d961ec81c3b4e34000962732a342038c8491fa0` |
| `sources.jsonl` | `d7cad7f4ff2196e54548ab34410cb5d9da123275f4c627ad209ffde710153c92` |
| `masks.jsonl` | `2bcaf63912bd9b4865cbdd8bdd8e647cdb059304fcaee8612c249febdbe4ab98` |
| `provenance.jsonl` | `c1b1993810dde4055b2eb0bd179b742f52c3ebab5d0e5e1b35026a884d83b59e` |
| `summary.json` | `42e57fab6f777704c43cb80257735955e2fe78538b6423b2393289f5d3fbf741` |

[BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3) by Md Monir Ahammod Bin Atique is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted and resized letter masks and composed them on synthetic training paper. Retain the attribution and modification notice with derivatives. Noto Sans and Noto Serif by Google are licensed under SIL Open Font License 1.1.

## Two frozen paired variants

Both variants use the same positive indices, lengths, paper schedule and source banks as above. They share the array shape and manifest keys. Only their respective `train/` folders are for training. The scripts check the prior source and file digests before creating fresh sibling stages.

### Matching repeated symbols

[Repeat matching](repeat_distractors.py) removes the difference in symbol repetition between positive and non-target fields. Each distinct target digit takes the original replacement chosen for its first occurrence. Later occurrences use the same mask, with their own original placement and size. Distinct digits get distinct masks in the same field. The visibility checks required **no fallback**, so every first occurrence and every singleton retained its assignment.

* The 29,968 fields without repeats were copied byte for byte. The 32,976 repeated fields changed at 44,059 later positions. A total of 23,028 fields have at least one adjacent repeat.
* The changes affected 16,520 handwritten fields, 8,271 ASCII, 4,088 Latin and 4,097 symbol fields. The resulting set used 11,874 handwritten masks, 40 ASCII masks, 202 Latin masks and 48 symbol masks.
* Only the edited slots and their blur footprints can differ. All 62,944 fields remained unique. The manifest version is `hand-distractors-repeat-v1`.

### One intruder among handwritten digits

[Single-slot intrusions](intruder_distractors.py) preserve the repeated-symbol arm on all 8,992 single-digit rows and 26,976 multiple-digit rows. The other 26,976 rows each start from their **positive** handwritten source masks. The generator replaces exactly one slot with that position's repeat-arm mask before the original resize, layout, blur and background operations. Every other source mask remains a handwritten digit. A printed ASCII digit is still a numeral, but its script lies outside the target alphabet. A script change can preserve value.

Each cell of length × family × paper style contributes half its multiple-digit fields, rounded up or down by at most half a row. The sampler balances those rounding choices jointly. It samples rows without replacement with a separate seed per cell, then draws a position uniformly within each selected row.

* Selected counts are 4,496 of length two and 5,620 each of lengths three through six. Every style supplies 3,372 intrusions.
* The 13,488 handwritten letter, 6,744 ASCII, 3,372 Latin and 3,372 symbol intrusions use 8,076, 40, 201 and 48 distinct replacement masks respectively. In zero-based slot order the counts are 7,700, 7,560, 5,297, 3,411, 2,107 and 901. Shorter fields have fewer eligible positions.
* The private ledger retains the paired mask keys in `glyphs`. A null `intruder` means all these masks were used. Otherwise only the key at that zero-based position was applied. Each changed field differs from the positive only within that slot and its blur footprint. The version is `hand-distractors-intruder-v1`.

The two new stages each contain 62,944 distinct images. Independent readback checked the exact equality patterns, unchanged rows, changed regions and balanced selection. Each variant retained a minimum of 24 visible pixels per symbol. Comparing the intrusion arm with repeat matching changes both the task and the fraction of wholly unrelated fields. It does not isolate a single perceptual mechanism.

```bash
stage="$lab/hand-distractors49"
python3 -B repeat_distractors.py "$lab/recheck10/train" "$RAW" \
  "$lab/hand46/train" "$stage" "$stage-repeat" --verify
python3 -B intruder_distractors.py "$lab/recheck10/train" "$RAW" \
  "$lab/hand46/train" "$stage-repeat" "$stage-intruder" --verify
```

| SHA-256 | Repeat matching | One intruder |
| --- | --- | --- |
| Generator | `fa4b82026d4c4c1c556f1f226f1bb3cd271052e31c8d936b5b56072bdf7a4dcf` | `e0cae5cf47c4abe01a081e7311951d405a6ced61450bba4abf070785a2200dc4` |
| `train/distractors.npy` | `097b1a678cf7c807044e6739a0d5ee244e67b66e2652e2d7aa67f76756671b4f` | `b8e7d406f248db370d67ad83f0052e5bd69a07b0f9fc8ffba44c83c8334cea53` |
| `train/hashes.json` | `98a162aa34e9084087022010b9cdf793e07fc51e703f09c396a7e164ed6dd473` | `1b84badb17eacbaaf9da01ce12e4c68c807010151fbbc8aad15bf3c614bfe5da` |
| `provenance.jsonl` | `a0676118e397eba407e39679a7be510dfc13df7dd9556e95f88ef7969b6a74ea` | `d8b9639545f2912401628dd780e293855613518ade06710b11da2ea753967f0a` |
| `summary.json` | `0b37c3dabc86022083b0bbcee7fe469948cd77a56fe9dc119667afd0c64cb1d2` | `348be5c2ec14c603bf60805cffefb0dcff75e3f11e493ae0d46dc335eb77f3fa` |
