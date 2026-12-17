# Printed words for a Bengali recognizer trained from scratch

`printed-words-1` provides synthetic training and development images with
word-level supervision. Each image contains one line of up to seven words
or a blank control. The [word lists and templates](vocabulary.py) are
original. Names are synthetic combinations. The fragments resemble fields
in a register and need not form grammatical sentences.

## Reproduce the two splits

Use Python 3.12.3, Pillow 10.2.0, FreeType 2.13.2 and RAQM 0.10.1.
The [renderer](render.py) verifies the two bundled Noto Bengali faces
and local `NotoSans-Regular.ttf` and `NotoSerif-Regular.ttf` under
`/usr/share/fonts/truetype/noto`. It takes a fresh destination outside
Git. The parent directory must exist. No network or model is needed.

```sh
umask 077
python3 -B finetune/printed_words/render.py "$PRIVATE/smoke" --smoke
python3 -B -m unittest discover -s finetune/printed_words -p test_render.py
python3 -B finetune/printed_words/render.py "$PRIVATE/full"
```

The small sample exercises all line lengths. Use only the full generation
for the training experiment. `summary.json` records the version, alphabet,
script and font hashes, environment and split counts. The vocabulary uses
146 Unicode code points including ASCII space. Iterate the alphabet directly
and reserve any model-specific blank or padding symbol separately.

## Labels and geometry

* Read `train/manifest.jsonl` for supervision. Keep `dev/manifest.jsonl`
  local for scoring. Each split has an `inputs/` directory containing only
  grayscale PNGs and a blind `manifest.jsonl`. Use the blind directory
  alone for predictions.
* Both manifests contain `id`, `img`, `image_sha256`, `width` and `height`.
  The ID is the SHA-256 of the PNG bytes. Resolve `img` inside `inputs/`.
  The local manifest adds `blank`, `label` and ordered `words`. A blank
  has an empty label and no words. Each other label joins the NFC word
  strings with one ASCII space. Preserve digit scripts and leading zeros.
* Each word contains `text` and a half-open pixel `box` in the original
  image, ordered left, top, right, bottom. Use `image.crop(word["box"])`
  for an exact ink crop. Keep attached punctuation. The boxes are measured
  after compositing each shaped raster. The paper can be reconstructed
  with `render.background(image.size, split, index)[0]` using the zero-based
  manifest row index. Every changed pixel belongs to exactly one box.
* Each split includes sorted unique SHA-256 lists. `labels.sha256` hashes
  nonblank full labels as NFC UTF-8 without a newline. `images.sha256`
  lists all PNG digests. Keep these comparison files private.

## Sampling and limitations

The first SHA-256 byte of a case-folded NFC word before punctuation or
case variation assigns it to development when below 46. Composed dates,
amounts, percentages and numeric references use the same rule on the
formatted string. Refill the shuffled word decks independently by split
and reject repeated multiword lines. The renderer refuses any shared
nonblank complete label, token string, PNG or decoded raster between splits.
Individual digit values, substrings and templates can recur.

Noto Sans and Serif use a shared baseline across each line, with one
script per word. Nominal font sizes range from 22 to 48 pixels. Random
gaps and margins surround the text. Flat paper, shading, folds, dots,
rules and frames occur on both positive and blank images. Development
measures new wording under this same rendering process. It cannot
establish performance on scans, handwriting or documents with multiple
lines, or validate predicted locations and confidence for Reader.

## Frozen rendering · 17 December 2026

| Count | Train | Development |
| --- | ---: | ---: |
| Distinct images | 33,792 | 2,176 |
| Blank images | 1,024 | 128 |
| Single-word images | 20,480 | 1,280 |
| Distinct single-word labels | 7,739 | 722 |
| Distinct multiword lines | 12,288 | 768 |
| Lines per length from 2 to 7 | 2,048 | 128 |
| Lines with both Bengali and English letters | 2,664 | 162 |
| Lines using both scripts including numbers | 6,008 | 369 |
| Word boxes | 75,776 | 4,736 |
| Distinct word strings | 29,979 | 2,330 |
| Words containing conjuncts | 11,413 | 806 |
| Words with ASCII / Bengali digits | 12,784 / 17,499 | 802 / 1,086 |
| Pure digit words with a leading zero | 3,974 | 263 |
| Words containing punctuation or currency | 30,405 (40.12%) | 1,913 (40.39%) |

Both splits covered all 146 characters. Each nonspace character occurred in
at least 17 distinct training strings at word level. Among training words
containing letters, 9,626 of 45,493 had punctuation. In development the
count was 621 of 2,848. The longest label had 64 NFC code points in each
split. Training images reached 1,433 pixels wide and 95 high, development
images 1,328 wide and 92 high. These maxima are independent.

Every PNG reproduced byte for byte, including identical grayscale and
converted RGB pixels. Subtracting regenerated paper confirmed every box
and left no uncovered ink. Fontconfig covered all used code points on
each applicable face. The [grapheme scorer](../../eval/gcer.py) confirmed
the conjunct counts. The full rendering has the following SHA-256 pins.

| File | SHA-256 |
| --- | --- |
| `summary.json` | `3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a` |
| `train/manifest.jsonl` | `d4d88da2a2e772ebf8c4faafdfb23925a73d16da36c20ca63cbd138a1760b322` |
| `train/inputs/manifest.jsonl` | `0875e0fe8c700e56f60595b21aa1e3a785facd0f2f15250383fc0aca4931b090` |
| `dev/manifest.jsonl` | `9f847068d1ac85e4afc03cb011b51ed59bafb01904828fc9591181786dcada2c` |
| `dev/inputs/manifest.jsonl` | `b0acc543d2e4aeabcae85178b4ad13e64fcd1a1d8b165757b7e23fd6bf23a1a6` |
