# Fresh printed code fields for development

Does recognition training on a single Latin letter inside a number
help with multiple letters, other typography or ordinary Latin words?
This is a new synthetic development panel. It cannot establish reader
acceptance, confidence calibration or real document performance.
The generator takes no model, earlier image, reference or prediction.

## Matched observations

The unit is an invented source group. Keep its variants together in
paired analyses. All fields contain one word and are grayscale. Use
the whole field for recognition with cuts suppressed. Never join
regions, remove letters, map similar characters to digits or strip
leading zeros to award exact credit.

* For 1,248 codes render four versions. Start with an invented number,
  change one digit to an ASCII letter, change a second and then change
  two more. Retain the same edits in later variants. This gives 4,992
  fields. The first edited position is first, interior or last equally
  often. Half of the four-letter versions repeat the first letter in
  the fourth edited slot. Every other edited slot in a given field
  uses a different letter.
* Cross ASCII only, Bengali only, alternating scripts and two script
  blocks with the three first-edit positions and eight type settings.
  Each cell has 13 groups. Balance all 52 ASCII letters equally by
  edited slot, including letters resembling digits. No list of previous
  recognition errors enters the design.
* Include 312 additional pairs of invented letter-only strings with
  one matched change. Each variant uses every focal letter six times.
  These 624 images measure the risk of introducing digits when none
  belong. They are invented strings and have no semantic ground truth.
* Render in natural script runs with RAQM shaping and kerning. Use a
  common baseline, left origin, paper and ink level within each group.
  Remeasure the actual grayscale ink after rendering. A change in a
  glyph or kerning can shift subsequent positions and the measured
  extent. This is intentional and differs from the fixed-cell training
  geometry.
* Cross Latin Noto Sans, Noto Serif, Lato and Liberation Serif with
  regular and bold. Pair sans styles with Noto Sans Bengali and serif
  styles with Noto Serif Bengali at the same weight. ASCII digits and
  letters use the Latin file together. Only Bengali digits use the
  Bengali file. The new typefaces vary Latin forms. They do not test
  new Bengali fonts. Locally installed fonts are covered by SIL Open
  Font License 1.1 per the pinned package notices for fonts-noto-core,
  fonts-lato and fonts-liberation. No font binaries are redistributed.

## Fixed design and exclusion checks before rendering

Each 13-group code cell uses lengths 9 and 10 twice each and lengths
11, 12 and 13 three times each. Keep the middle slot at zero-based
index `length // 2`. First and second edits are nonadjacent. Keep digits
from both scripts in every mixed variant. Three longer codes per middle
or final cell have one leading zero in every view. Keep the first slot
unchanged in these groups to avoid a stripped-key alias. Require a
repeated adjacent digit outside the edit slots on three other codes per
cell. Include naturally occurring repeats elsewhere. This design covers
specific features deliberately and does not represent their prevalence.
Latin pairs contain 6–10 letters. Cross sizes 23 and 39 px with dark
and lighter print at grayscale levels 24 and 120 on light paper.

Use only opaque historical inventories supplied by
[print_tracking_keys.guards](../eval/print_tracking_keys.py), the four
[training exclusion lists](../finetune/printed_words/ALPHA-TRAIN.md) and
four tracking development lists. Pin each by SHA-256. The tracking lists
are the only explicit crossover with the reserved development band.
Never read an old manifest, level of model success or source image.

For each code view retain only decimal characters and translate their
values to ASCII in reading order. Check both that sequence and the
same sequence after removing leading zeros. The first SHA-256 byte
of **each** must lie in 128–159. Also reject any matching prior
value, family, label variant, word or PNG digest in the pinned lists.
Prevent reuse within this panel, including stripped families.
The family key for codes hashes the stripped ASCII sequence prefixed
by `#`. Latin families use case-folded spelling. Blank surfaces and
punctuated strings are out of scope. Overlap checks are limited to the
available opaque inventories.

| Tracking development list | SHA-256 |
| --- | --- |
| Values | `75565754ec7dd733e535124b873fa63e6ae8641a67023297518260d3061a441b` |
| Families | `43a1f70b0aa348717f79e6043d3de234273a998a350d8abba74688eb25dd0680` |
| Labels | `753b5cb21ce9f07130a3a2f2adaf1863cfed66056e6468e7d3dc80b76b22a0ee` |
| PNGs | `0d1c3199e031558359c27b18602a89e5f1151c6406e5762a83a308b81acdedcc` |

## Fixed measurement

Use **exact whole fields** separately for zero, one, two and four
letters. The two- and four-letter versions measure performance beyond
single-letter training. Count a complete code group only when all four
readings are exact. Also count both multi-letter variants together
and both versions of the numeric-free control. Keep first, middle
and last edits, script, font family, weight, size and ink strata
descriptive. No threshold or prompt search.

Require one detected region covering the target ink at intersection
over union of at least 0.5 and literal text, including case, leading
zeros and digit script. Treat absent, empty and misplaced boxes as
failures. Refuse missing, split, extra, reordered or malformed records.
Record a separate whole-field match with decimal scripts normalized
while keeping all other characters intact. Check changed positions only
at the reference length. Report digit intrusions into letter strings,
letters read as digits and the reverse. These diagnostics cannot rescue
a failed exact field.

Use matched final fits and the same immutable group order. Pair
comparisons within groups and seeds. A gain and a loss on different
groups can cancel, so retain both counts. Do not pool views, seeds or
other development panels as additional independent groups.
