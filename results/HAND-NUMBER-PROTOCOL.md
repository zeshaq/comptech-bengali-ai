# Held-out handwritten Bengali number fields

`hand-numbers-1` tests a digit-only reader on prelocated fields. It has
570 new form groups, 1,710 positive images and 570 matching blanks.
Each group contributes one string and four dependent views. Freeze the
model, preprocessing, decoding, abstention criteria and comparisons
before inference. Keep this panel out of training and selection.

## Source and separation

The source is Biswas et al., [BanglaLekha-Isolated v2](https://data.mendeley.com/datasets/hf6sf8zrkc/2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the ten
numeral classes, 51 through 60 in digit order, enter the inventory.
The [generator](../eval/hand_numbers_set.py) uses the shared filename
prefix as an opaque local key to group glyphs. It does not interpret
personal attributes or read the spreadsheet. No filename, individual
source hash or contributor identifier is exported. Keep the attribution
and modification notice from the private summary with any derivatives.

* The [original inventory](../eval/banglalekha.py) validates the source
  digest and groups by form. An independent scan counted 19,748 numeral
  PNGs on 1,988 forms, 1,888 complete. Both raw file and decoded image
  checks found 29 duplicate pairs. Requiring all ten classes and global
  pixel uniqueness left 1,875 forms.
* Exclude the original 800 and [subsequent 500](../eval/banglalekha_transfer.py)
  by their content order and aggregate digests. A deterministic sample
  without replacement uses 570 of the 575 remaining forms. All 5,700
  source files in the selected groups are disjoint from the 13,000
  earlier ones by bytes and by decoded pixels with dimensions.
* Earlier deterministic word generators serve only to exclude their
  650 four-digit strings. All 480 new multi-digit strings are distinct.
  Isolated digit labels necessarily recur. No earlier readings, scores
  or generated images informed construction.

## Coverage and views

| Digits | Groups | Leading zero, multi-digit | Any repeated digit | Adjacent repeat |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 90 | — | 0 | 0 |
| 2 | 90 | 9 | 10 | 10 |
| 3 | 90 | 9 | 40 | 10 |
| 4 | 100 | 10 | 50 | 30 |
| 5 | 100 | 10 | 50 | 30 |
| 6 | 100 | 10 | 50 | 50 |
| Total | 570 | 48 | 200 | 130 |

Every digit appears equally often at each position within each length.
The 2,040 placements use 1,800 distinct source masks. A repeated digit
reuses the same form's glyph with independent placement and size jitter.
The 40 three-digit runs are a subset of the adjacent repeats.

Each tight source mask is scaled proportionally and placed in sequence
on a softly shaded grayscale background. A group shares the same paper
and canvas across four views. Normal and faint have identical placement,
with darkness ranges of 160–220 and 32–60 grayscale levels respectively
at full mask intensity. Small scales the composed word to approximately
55% around its center at normal contrast. Blank is the original paper
without any marks. The original canvases span 197–604 pixels in width
and 56–96 in height.

For a reference geometry check, aspect-fit each image into 48 × 288
(height × width) with nearest-integer dimensions and Pillow Lanczos.
Measure the bounding box where the fitted view is at least four gray
levels darker than its own fitted blank. All 1,710 positives have visible
ink by this check. Dimensions below are minimum, median and maximum in
pixels before any padding. The check does not prescribe model preprocessing.

| Region | Width | Height |
| --- | ---: | ---: |
| Fitted canvas | 163 / 236 / 288 | 45 / 48 / 48 |
| Normal ink | 13 / 116 / 236 | 26 / 36 / 42 |
| Faint ink | 13 / 115.5 / 236 | 25 / 35 / 40 |
| Small ink | 8 / 63.5 / 131 | 14 / 20 / 26 |

## Private reconstruction

Use Python 3.12.3, Pillow 10.2.0 and zlib 1.3. Set `IMAGES` to the
collection's Images directory and `STAGE` to a fresh private directory
outside Git. The last command re-renders and checks an existing stage
without writing.

```sh
umask 077
python3 -B -m unittest discover -s eval -p test_hand_numbers_set.py
python3 -B eval/hand_numbers_set.py "$IMAGES" "$STAGE"
python3 -B eval/hand_numbers_set.py "$IMAGES" "$STAGE" --verify
```

Pass only `inputs/` to inference. Its digest-sorted manifest has exactly
`id`, `img`, `image_sha256`, `width` and `height`. Both hashes equal
the SHA-256 of the grayscale PNG. Its filename adds `.png`. The local
manifest adds only `group`, `view` and `label`. Views are `normal`,
`faint`, `small` and `blank`. The blank's label is the empty string.
The other labels preserve Bengali digits, order and leading zeros.

| Artifact | SHA-256 |
| --- | --- |
| Generator | `61f50fa80e7a9c9ab0906d147b474d148efd13d74470558e5c62c09c9beb52e1` |
| Summary | `7d2756d2d9ea53bee62c6ed8a372fde858af9bab26a4cc6387a83d392600b74e` |
| Blind manifest | `a83fd9ef1fed3808e81ac5dfc139d18fca4796eba3f27c057cfb0124f0cee422` |
| Private manifest | `7d7d204ce8bf6d6c25a0ea2a9a69dfdc73f1ce1845034b8512c3b9499d10e3ee` |

Four CPU tests, full byte replay and an independent check of all 2,280
inputs and their joins passed. No predictions were produced. Analyze
paired outcomes by form. Form separation cannot guarantee writer
separation or exclude near-duplicates. The labels inherit the public
class assignments. Composed isolated digits and smooth blanks cannot
establish performance on naturally connected handwriting, clutter,
field detection or real document layouts.
