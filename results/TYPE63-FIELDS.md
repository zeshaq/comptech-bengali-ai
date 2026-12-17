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
