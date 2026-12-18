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

## Reproduction and scoring

Protocol commit `7a28ac5` predates all rendering. Run
[alpha_fields.py](../eval/alpha_fields.py) from `f6f4b73` with
Python 3.12.3, Pillow 10.2.0, RAQM 0.10.1, FreeType 2.13.2,
GI HarfBuzz 8.3.0 and NumPy 2.5.5. Use owner-only storage outside
Git. The first generation command requires an absent output directory.
The verification command checks an existing stage without writing.

```sh
umask 077
L="$HOME/bengali-lab-1217"
D="$L/alpha54-dev"
S=eval/alpha_fields.py
PIN=beafeaa7aa3f7ac62a4006684470310bb05f97bf7c8a224c03a8f6b8e94960f2
python3 -B -m unittest eval.test_alpha_fields
python3 -B "$S" "$D" --lab "$L"
python3 -B "$S" "$D" --lab "$L" --verify "$PIN"
python3 -B "$S" "$D" --lab "$L" --verify "$PIN" --predictions "$NEW" --baseline "$BASELINE"
```

Only `inputs/` belongs on an inference machine. Its JSONL manifest
contains `id`, `img`, `image_sha256`, `width` and `height`.
The private local ledger adds `blank`, `label`, `words`, `group`, `kind`,
`view`, `script`, `role`, `face`, `size`, `ink` and `slots`. Slots are
zero-based indices in edit order. The unedited number has none. Both
letter-only variants identify the single differing position.

Authenticate checkpoints and inference settings separately. The
scorer accepts ordered field predictions with the same five identity
keys and a `words` array containing at most one `text`, `box`, `score`
record. Boxes are half-open in original pixels. A finite score between
zero and one is required for a returned region. No score threshold,
confidence interpretation or automatic acceptance follows.

Use `verify(root, pin, lab)` with paths to load the private references.
For analysis, `vectors(refs, predictions_path)` exposes boolean vectors
per scope and event in sorted `groups(refs, kind)` order. Use `code`
for number, one, two, four and multi. Use `latin` for a and b.
The `code` and `latin` scopes require all their views. The `multi`
scope requires both two and four. The `value` event normalizes
only digit script across the entire string. The `position` event
requires the correct length and all designated slots correct.
An intrusion on a letter-only string counts any returned digit,
even on a misplaced region.

`paired_vectors(refs, predictions_path, baseline_path)` returns
signed changes from baseline, including negative changes for errors
that disappear. `changed` and `changed_wrong` are separate boolean
flags. They capture a changed region or text, ignoring scores, and
a change with neither reading exact respectively. For a complete
group, any changed view counts as a change. The aggregate interface
is `score(refs, predictions_path, baseline=baseline_path)`.
Keep per-group vectors, IDs and readings private.

## Frozen input verification

Two full generations at the final source revision had identical
summary bytes. An independent ledger pass checked all 5,616 ordered
blind identities and PNG hashes, all nested changes and all pinned
exclusion lists. Reloading also verified every measured rectangle,
decoded grayscale raster and normalized crop. All 5,616 labels,
families, PNGs, rasters and normalized crops were distinct. The
numeric inventory contains 4,992 literal and 768 additional
zero-stripped keys from the 192 leading-zero groups.

Each face contributed 702 fields and each size/ink combination 1,404.
There were 624 groups with the first letter repeated and 650 with
a repeated adjacent value outside the edited slots, including natural
repeats. In 894 groups at least two edited slots were adjacent in
the four-letter version. No predictions informed these checks.

| Artifact | SHA-256 |
| --- | --- |
| Summary | `beafeaa7aa3f7ac62a4006684470310bb05f97bf7c8a224c03a8f6b8e94960f2` |
| Blind manifest | `4617eb7ca4daad785e1b69da0895ee1136eff36a9d703e144647fd1335ae4ac0` |
| Local ledger | `7cc762fb5e343547abdbbe9df998a0654e39568a82019f8476fbc89cefe277be` |
| Numeric keys | `f0b7449ec34b7e3893e70c06dd6ea485c399c70595d42d1e12bfc43ffae7c9fb` |
| Families | `f5aa10a4000c94dd4b1182f625015fc1770b55a546f2dbda193c159b60b3463e` |
| Labels | `d6d088aff095f9e9d9d496036c2a177008351702c23a3a8ce199a9bdc17ea8ba` |
| PNGs | `5579aa565786c89c0aee5008193b2a38c6ce07fad259c47c7e242d9d56869706` |
