# Handwritten numerals in short training fields

## Paired development protocol · 17 December 2026

Does changing the shape of the digits improve recognition of isolated
handwriting while preserving blank detection and printed text accuracy?
Compare each final v1 adapter against the same size of
[fields11](OCR-FIELD-CONTRAST.md), first small and then full. Keep the
two epochs, optimizer, batch order, seed, original v1 parent and all labels.
Use 5,105 examples and 1,278 updates for small, then 15,492 examples and
3,874 updates for full. Replace only the training paper partition. Verify
the new manifest pin and keep the usual writer, ID and image overlap checks.

Use the same batch-eight BF16 greedy `OCR:` development protocol, including
the 256-token cap. Count exact readings, digit-script and decimal-value
errors, omissions and caps on short fields. Report paired gains and losses,
including leading zeros. Check the existing print, BN and BPS sets along
with paper blanks and matched blank, normal, faint and small probes. Keep
this comparison developmental. The numeric vocabulary omits ২ and ৭,
and isolated glyph composites cannot establish accuracy on natural lines.

## Training quality review

The [source review](BPS-TRAINING-QUALITY.md) verified that all 271
selected sheet and class pairs were already present in the 3,044
training composites. This comparison changes their presentation and
frequency. Before training, a reviewer saw the declared classes and
flagged six pairs with extra ink and three ambiguous ones. Those nine
affect 12 placements on nine rows. The inspection found no definite
class error. Keep the frozen training stage intact and report these
limitations with any comparison.

## Training input

The [generator](../finetune/ocr_adapter/hand_fields.py) first reproduced
all 512 printed controls byte for byte. It retained 256 blank and 128
word or word-plus-digit PNGs and manifest lines unchanged. Only the image
hash and actual BPS writer key changed on 64 single-digit and 64
leading-zero rows. All 512 decoded images are distinct.

* Follow the [BPS audit](BPS-GLYPH-AUDIT.md) and require its 3,044-row
  training manifest. All three publisher folders mix sheet IDs. Filter
  filenames to the 281 approved sheets before opening a JPEG. Exclude IDs
  divisible by five, ending in 1, or equal to 23, 68, 109 or 147.
* Use classes 50–59 in order ১২৩৪৫৬৭৮৯০. Of 2,810 possible keys,
  13 were absent. The [existing extractor](../finetune/v2/build_bps_lines.py)
  returned no mask for 17 of the 2,797 distinct JPEGs. Pin both the file
  and mask inventories, including every rejection.
* In manifest order choose the first unused sheet with every required mask,
  sorting by ascending SHA-256 of `hand-fields20:<decimal sheet ID>`.
  Repeat a numeral from the same sheet within a field. The 128 sheets
  supplied 271 distinct glyphs in 319 positions.
* Match the visible printed top and height against the original paper.
  Scale each mask proportionally with Pillow BOX, leaving a gap of one
  eighth of the height rounded to the nearest pixel, at least one pixel.
  Keep the original centering rule, horizontal jitter, opacity, ink level
  18 and canvas. Width, stroke density and spacing can change.

Use Python 3.12.3, Pillow 10.2.0 with RAQM, NumPy 2.5.5 and OpenCV 5.1.0.
Pass the original training folders, the publisher's raw root and a fresh
private destination outside Git.

```sh
umask 077
python3 -B finetune/ocr_adapter/hand_fields.py \
  "$PAPER_TRAIN" "$PRINTED_TRAIN" "$BPS_TRAIN" "$BPS_RAW" "$NEW_STAGE"
python3 -B -m unittest discover -s finetune/ocr_adapter -p test_hand_fields.py
```

Use only `train/` for training. Its manifest SHA-256 is
`5b3775227fd5d33508ef8b850b6c35b9d168800e898fa0c5532396204f256b3a`.
Keep sibling source, mask and placement records and the summary private.

Numeral source [BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3)
by Md Monir Ahammod Bin Atique under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes include ink extraction, resizing and compositing on synthetic paper.

## Training and scoring

Stage the [entry point](../finetune/ocr_adapter/train_hand_fields.py) beside
`train.py` and `adapter.py` from `5237448` with that revision's
`scripts/bench_ocr.py`. Preserve repository paths. The entry point verifies
those three files, changes only the paper training hash in process and
restores it on exit. Mount `$NEW_STAGE/train` at `$DATA/paper/train` with
the other five fields11 partitions unchanged. Use a fresh output directory.
For the full arm, select the full BN training partition and add `--full`.

```sh
python3 -B "$SOURCE/finetune/ocr_adapter/train_hand_fields.py" \
  --lab "$LAB" --data "$DATA" --out "$OUT" --model v1 --fields --rehearsal
```

The original trainer writes `config.json`, `training.json` and
`adapter.safetensors`. The additional `hand_fields.json` binds the wrapper,
schedule, changed input and final report and adapter digests. Keep it next
to `training.json` for scoring. Independently hash the final adapter.

From the scoring checkout, use
[score_hand_fields.py](../finetune/ocr_adapter/score_hand_fields.py) with
the [five-set verification arguments](../finetune/ocr_adapter/STUDY.md)
and `--study hand-fields20 --model v1`. It checks the receipt and uses a
private instance of the pinned study verifier with the new manifest hash.
Historical fields11 verification still requires the printed manifest.
Run the synthetic CPU checks with
`python3 -B -m unittest discover -s finetune/ocr_adapter -p test_train_hand_fields.py`.
