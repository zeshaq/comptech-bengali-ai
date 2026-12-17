# Paired recognition on a supplied field

[read_fields.py](read_fields.py) accepts one already located field per PNG.
Both modes use the same ten [printed numeral checkpoints](../../results/PRINTED-NUMERALS.md),
the original [foreground](ink.py) and [word predictor](read_scratch.py).
This is an offline diagnostic. There is no page locator, text repair,
digit conversion, confidence threshold or training step.

Use the same ordered, anonymous five-key manifest in both modes. Each row
has `id` and `image_sha256` equal to the PNG SHA-256, `img` equal to that
digest plus `.png`, and integer `width` and `height`. Only the manifest
and its unique PNGs enter the input mount. The original image bounds are
4–2,048 pixels wide and 4–256 high. Accept single-frame opaque L and RGB
PNGs. Grayscale pixels are unchanged. RGB uses Pillow's `convert("L")`
once before observing the line. Invalid files or dimensions fail the run.
No rows are skipped or cropped to fit the bounds.

* `standard` predicts every original gap and keeps all emitted boxes.
  Grayscale predictions use the original order, batch size and JSONL
  encoding. The CPU parity test uses invented pixels and a synthetic
  model with the original CTC decoder.
* `field` replaces only the observed gap list with an empty list. This
  bypasses the boundary head and gives the same region as rejecting
  every candidate. The box encloses all observed ink, in original
  half-open PNG coordinates. Empty foreground stays empty in both
  modes. A detected region with an empty CTC string remains a region.

## Reproduction

Use a fresh isolated process per mode and tag, with the fixed L40S stack.
Supply each independently checked model digest from the ten-model lock.
Keep the model and sources read-only. Use a fresh private output path per
run. The source bundle contains `read_fields.py`, `read_scratch.py`,
`ink.py`, `scratch_net.py` and the test files for the CPU check.

```sh
cd /code
python -B -m unittest test_read_fields test_read_scratch
python -B read_fields.py --mode "$MODE" --tag "$TAG" --batch 32 \
  --model /model --model-sha256 "$CHECKPOINT" \
  --input /input --input-sha256 "$INPUT" --out /out/run
```

`predictions.jsonl` retains the five identity keys plus ordered `words`
with unaltered `text`, `box` and raw CTC `score`. The summary retains
the original timing and provenance fields and identifies this runner
by `script_sha256`. It adds `mode`, the four source hashes in `scripts`,
`seed`, `cudnn_benchmark`, `cudnn_tf32`, `matmul_tf32`, the RGB image
count `rgb` and three counters based on the emitted boxes.

The original word path scales ink to 28 pixels high. A nominal width
of `round(28 * box_width / box_height)` over 248 pixels compresses the
whole crop horizontally. `wide_regions` counts such regions and
`wide_fields` counts images with any such region. The 32 × 256 word
tensor has at most 64 CTC frames. `max_frame_regions` counts regions
using all 64, including widths 245–248 even without compression.
Repeated neighboring characters require a blank frame between them.
Words can lose detail or exhaust the frame budget. No additional width
filter or truncation flag is applied.

## Interpretation

Keep every input in the paired denominator, including faint or uniform
images where no foreground registers. Suppressing cuts can merge two
tokens or incorporate stray marks. Report the two-token and blank
controls separately. A raw CTC probability conditions on one observed
crop and does not validate its boundaries or the complete field.
Changes to region counts can change word-batch shapes and neighbors.
Check retained singleton text and scores independently of split cases.
