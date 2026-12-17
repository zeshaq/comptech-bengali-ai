# Paired printed numerals

The frozen `printed-numerals-1` evaluation asks whether the reader preserves
a change of value and a change of digit script independently. Keep the
references, exclusion list and generated images outside Git. Only the
anonymous `inputs/` directory goes to inference. Reserve this split for
evaluation and keep it out of training, calibration and model selection.

## Design

Each of 512 invented groups has two values (`a`, `b`) differing at one
digit, crossed with four spellings. `ascii` and `bengali` use a single
digit script. `ascii_flip` and `bengali_flip` switch exactly one digit
to the opposite script at another position. Punctuation and Latin letters
stay fixed. Compare the two values within each spelling, and each uniform
spelling with its single flip within each value. There are 2,048 pairs for
each intervention. Rows share controls. Use groups as the independent
units for paired uncertainty and keep both endpoints, including any
missed or split words, in the denominator.

Each family contributes 64 groups. These are `plain`, `leading_zero`,
`repeated` (a preserved run of at least three digits), `grouped`,
`amount`, valid day/month/year `date`, 24-hour `time` with seconds and
a two-letter `reference`. Every family has four groups for each combination
of Noto Sans or Serif, Regular or Bold, and 20, 26, 34 or 42 pixels.
A group holds size, baseline, margins, spacing and canvas fixed. RAQM
shapes isolated, nonjoining glyphs. Both scripts use the same Bengali
font file within a group. The matching Latin file draws letters and
punctuation. All decimal slots have one common width per style.

The value key is SHA-256 over ASCII decimal digits alone, with leading
zeros retained. Both members must have first digest byte at least 192,
outside the new training partition. Reject a key in the supplied 25,701
prior full training and development word keys, in the disjoint pilot or
in any earlier group. The list contains sorted distinct lowercase hex
digests, one per line with a final LF. It covers nonempty digit sequences
per word. Substrings, joined lines and other data sources are outside this
exclusion check. New groups are invented independently of prior text and
results. Four spellings per value are intentional.

## Reproduce privately

From `finetune/printed_words`, set `PRIVATE` to an existing private
directory outside Git containing `prior42-values.sha256`. Use Python 3.12.3,
Pillow 10.2.0, RAQM 0.10.1, FreeType 2.13.2 and zlib 1.3 for the frozen
bytes. Two regular Bengali faces come from the [bundled Noto
files](../../eval/fonts/FONT-LICENCES.md). Six matching Noto files come
from the local Debian fonts directory. All eight are hash checked. No
fonts are downloaded or redistributed by this script.

```sh
umask 077
python3 -B -m unittest test_numeral_testset
python3 -B numeral_testset.py "$PRIVATE/pilot" "$PRIVATE/prior42-values.sha256" --smoke
python3 -B numeral_testset.py "$PRIVATE/numprobe42" "$PRIVATE/prior42-values.sha256"
python3 -B numeral_testset.py "$PRIVATE/numprobe42" "$PRIVATE/prior42-values.sha256" --verify
```

Generation requires a fresh directory. The last command re-renders and
compares every file without writing. Verify these SHA-256 pins independently.

| Artifact | SHA-256 |
| --- | --- |
| Prior word keys | `228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d` |
| `numeral_testset.py` | `34e1a7be9cb62011b83f9e6cb7d179cd2db81c94450a9df06e027febea90b4b0` |
| `summary.json` | `8686b23a8b51e06511b45da3a8c4e4bb4e67be19ae62ee2677ae5eacff3f7bb2` |
| `inputs/manifest.jsonl` | `06c9efc2a47257f5f1cae98fba0edf00bf95f6b67d4407ed33d4b978ccf69214` |
| `manifest.jsonl` | `f5d515f3f44620aaa77e6618621024abe5016d7bb0cb54df3d2114f80bd67aa3` |

The blind manifest contains only `id`, `img`, `image_sha256`, `width` and
`height`, ordered by PNG digest. The private manifest repeats these in
the same order, with `blank=false`, `label`, one `words` entry containing
`text` and a tight half-open pixel `box`, plus `family`, `group`, `variant`,
`value_member`, `script`, `value_index`, `script_index`, `face`, `weight`
and `size`. Indices count only digits, starting at zero. The variant joins
the value member and script with an underscore. Pair on group and variant.

## Verification and limits

Five unit tests and a separate 128-image pilot passed. A second render
reproduced the private stage byte for byte. An independent CPU check
found 4,096 distinct images and labels, 1,024 distinct value keys and
zero collisions with the supplied list. Every edit changed pixels only
inside its intended slot. The value and script changes occupied disjoint
columns. Of all lines, 2,560 contain punctuation, 1,148 begin their digit
sequence with zero and 880 contain a run of three or more identical values
after stripping punctuation and script. These properties overlap.

All boxes enclosed the observed ink and passed `ink.Line.targets`. Each
word has 5–13 characters in the training alphabet and at least 21 spare
CTC frames with the known single-word boundary. This fixture contains no
blank lines or true between-word gaps. It shares the reader's geometry
format and cannot replace the pinned training corpus. Clean, fixed-width
digit slots isolate edits but do not measure proportional kerning,
degraded scans, natural field frequencies, page layout, confidence
calibration or numeric safety in production. No model output was used in
these checks.
