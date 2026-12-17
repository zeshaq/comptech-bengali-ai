# Development fields for the typography study

## Prospective construction

Study 63 tests whether a reader can retain digit script, value and
letter case when the **same field** is printed in different typefaces
and widths. This is a fresh synthetic development panel with a known
one-word field. It cannot measure page segmentation or real-document
performance. No prior example, prediction, model or Reader input is
needed. The source plans, pixels and local references stay private.

Before rendering, assign 480 independent sources by crossing the
following factors once. Give every source a new digit sequence, ink
level, type size and letter edit plan. Balance across those assignments
and retain the measured counts.

* Use ASCII, Bengali, alternating or two contiguous digit scripts.
* Protect an interior focal digit, covering each decimal value equally.
  Vary the focal script within both mixed patterns.
* Assign regular and bold to Latin and Bengali independently.
* Use lengths 11, 12 and 13. Preserve the first two digits, including
  exactly one initial zero in a quarter of sources. Draw remaining
  digits uniformly subject to the eligibility checks and fixed focal
  digit. Repetition can occur naturally.

Within each source create a numeric version, two versions with two
Latin letters, and a four-letter version. The two-letter versions share
one remote edit. Move the other letter between the left or right
immediate neighbor of the focal digit and a remote position of the
same original script. Preserve the opposite neighbor. The four-letter
version edits the union plus one additional remote slot. Keep the
common letter and the moved letter at one of its two positions,
alternating which one is retained. Use distinct letters in that version
and vary case. A moved substitution also changes another position and
can change kerning. It does not isolate one causal character effect.

### Matched faces and widths

Use proportional RAQM shaping over maximal runs of one actual font.
Cross Noto Sans, Noto Serif, Lato and Liberation Serif on Latin letters
and ASCII digits with Noto Sans Bengali and Noto Serif Bengali on
Bengali digits. Use the local SIL Open Font License files and notices
pinned in `eval/alpha_fields.py`. Include the real run names and half-open
positions. Represent an absent script by a null face and render only
the active combinations. Pure Bengali numbers lack a Latin font
contrast. A shared field must count once even when compared with
several counterparts.

| Digit pattern | Sources | Active natural images per source, number + other views | Including both widths |
| --- | ---: | ---: | ---: |
| ASCII | 120 | 4 + 3 × 4 | 3,840 |
| Bengali | 120 | 2 + 3 × 8 | 6,240 |
| Alternating | 120 | 8 + 3 × 8 | 7,680 |
| Block | 120 | 8 + 3 × 8 | 7,680 |
| Total | 480 | | 25,440 |

Keep one paper, ink, baseline and canvas per group. Determine each
natural word's projected width at 28 px ink height, clamped to 16–248
as in `ink.Line.word`. Set one condensed target per source to 85% of
the narrowest effective width across all its natural views and active
faces, rounded to the nearest pixel. Condense the complete raster
horizontally with bilinear interpolation, preserving height. Record
the actual projected width, final width, target, frame count and crop
digest. Rounding and foreground detection can change the result. Require
at least a 5% reduction in final width for **every** paired image and
enough CTC frames for repeated symbols. The treatment changes both
pixel aspect and resampling. It does not isolate the reader's width cap.

### Integrity

Read only the opaque study 59 guard lists and additional inventories
from both study 59 splits and grid 62. The combined guard digest is
`0ed50dc8258acc8a389edcf7b121128e22a877a16eed94d56f36804ce77929fd`.
For every proposed label take the literal decimal subsequence as ASCII,
then strip leading zeros preserving a single zero. Both SHA-256 first
bytes must be in 128–239 inclusive for development or 0–111 for training.
Reject previous literal and zero-padded aliases through 24 digits,
families, labels, script variants and case variants. Require distinct
numeric keys across all 1,920 planned labels. Repeat them only within
the intended typography and width conditions. Export fresh sorted
opaque inventories for independent training checks.

Pin the plan before rendering. Reject any clipping, missing or invalid
shape, coincident PNG, repeated grayscale raster or repeated normalized
crop. Redraw a failed source as a whole within its original assignment,
keeping the focal value, scripts, letters and edit slots fixed. Count
reasons and retain the private requested and realized plans. No
prediction can influence these checks. Report coverage by active
typeface and original group. Preserve all variants and readers together
when resampling. Use the pinned development inputs only after review.

## Frozen development panel

The pre-render plan at `a77cea2` used 105,678 candidate draws to obtain
480 eligible four-label groups. For block layouts, a focal position is
eligible only when a same-script remote slot remains outside the prefix
and both immediate neighbors. Every planned group rendered successfully
on its first attempt. The rejection ledger is empty, including **zero
width exclusions**. Both requested and realized plan files have SHA-256
`eee92bcd9c7b1b9dd74cef408b8c6229abababa97ed3638207f640d4fb531feb`.

* Across the 5,760 original digit positions, each value occurs 553–641
  times. Each value is protected in 12 groups per script pattern.
  The four-letter plans use all 52 case-sensitive letters, each 36–38
  times. Each two-letter field contains both cases.
* There are 5,280 numeric images and 6,720 in each of the adjacent,
  remote and four-letter views. Each Latin face and weight is active
  in 3,120 images. Each Bengali face and weight is active in 5,400.
  Latin is absent from 480 images and Bengali from 3,840.
  Underlying groups are balanced, but pooling images gives greater
  weight to groups with more active fonts. In particular, the two-letter
  views each have 3,840 Bengali and 2,880 ASCII focal digits.
* Each of the 12,720 matched pairs had distinct normalized crops.
  Natural effective widths span 153–248 pixels. Of these 7,241 exceeded
  the 248-pixel cap before normalization and another 121 hit it exactly.
  Condensed widths span 128–226, with at least 34 frames. Relative
  effective width reduction ranges from 8.87% to 48.39%, median 18.14%.
  Only 5,948 condensed images hit the requested width exactly.
  Deviations range from −5 to +15 pixels. Use measured widths to
  describe this intervention. Condensing the raster and subsequently
  detecting ink can change the measured height.
* An additional pass decoded every PNG, checked the full grayscale
  bounding rectangle, reapplied `ink.Line` to its pixels and matched
  each normalized crop digest. The 25,440 PNG, raw grayscale and crop
  digests were each unique. The history comparison is limited to the
  types of digest that each earlier panel retained.

### Reproduction

Use the workstation Python 3.12.3 with Pillow 10.2.0, RAQM 0.10.1,
FreeType 2.13.2, HarfBuzz 8.3.0 and NumPy 2.5.5. The stage records all
font, notice and implementation digests. The development renderer at
`0b3dc45` passed eight synthetic tests and full byte-for-byte replay.

```sh
umask 077
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
LAB="$HOME/bengali-lab-1217"
python3 -B -m unittest eval.test_type63_fields
python3 -B eval/type63_fields.py "$LAB" "$LAB/type63-dev" \
  --verify 36175306e4e73f48d1ac49a5ca0805b18b1c4ce1237c89524ec4d1f3363570b0
```

To generate a separate copy use a fresh, private destination and omit
`--verify`. The summary pin above covers the complete stage. Its
`lists` map binds eight sorted SHA-256 inventories for independent
training exclusion, including 1,920 labels, 1,920 families, 2,400
literal and stripped decimal keys, 29,280 padded aliases and 16,782
spelling variants.

| Manifest | SHA-256 |
| --- | --- |
| Blind `inputs/manifest.jsonl` | `7bf8de58bac34057a355185e99036f9fd57670bbd6ad2650c68d5197c41bd1a1` |
| Local `manifest.jsonl` | `314ef159463e100556ea6ab3c27ff2faca25c4a349949e281141f8562563f08e` |

Keep only the blind `inputs/` directory in scope for inference. It
contains five-key records in PNG digest order and grayscale images.
The local manifest preserves zero-based focal and neighbor indices,
edited positions and actual font runs. Its `natural_width` is the
pre-cap width of that image at 28-pixel ink height, even on a condensed
row. `normalized_width` is the width after clamping. These quantities
and the references stay outside the inference inputs.
