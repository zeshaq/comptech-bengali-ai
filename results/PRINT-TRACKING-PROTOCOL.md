# Can a printed line keep one wide code and separate two adjacent codes?

## Scope before rendering

At Bengali AI `60ff200`, [relative spacing](../finetune/printed_words/relative_spacing.py)
retains all parent cuts. The [line-context study](PRINTED-LINE-CONTEXT.md)
changed spaces between words and held within-word widths fixed. A split
code can look convincing even when every fragment agrees across readers.
Test whether a new boundary head can use the *surrounding* spacing to
decide on a cut before OCR. No code count, field box, spelling hint,
script or keyboard correction goes to the model.

This protocol freezes **development materials and geometry checks only**.
No prediction, fit, model choice, benchmark claim or service approval
follows from these checks. Use new invented register fragments and the
same licensed [Noto fonts](../finetune/printed_words/TRAINING.md) as
[the previous spacing study](../finetune/printed_words/SPACING.md).
The eight regular and bold Sans and Serif files for Bengali and English
must match `confidence_render.FONTS`. Use their SIL Open Font License
terms. No fonts, labels, images, inference outputs or personal data enter
Git. Keep every stage on private storage outside Git.

## Assignments

[The planning script](../eval/print_tracking_keys.py) fixes the source
groups, their typography, surroundings and numerical pairs. Run from
the project root with Python 3.12.3.

```sh
python3 -B eval/print_tracking_keys.py "$LAB" dev
```

| Purpose | First SHA-256 byte inclusive | Main sources | Ambiguity controls | Status |
| --- | ---: | ---: | ---: | --- |
| Independent training renderer | 0–95 | 2,048 | 0 | Separate implementation |
| Confidence fit | 96–127 | 256 | 32 | Reserved |
| Development | 128–159 | 256 | 32 | Generate now |
| Blind evaluation | 160–191 | 512 | 64 | Reserved |
| Earlier numeral test domain | 192–255 | 0 | 0 | Closed |

Before rendering, record the SHA-256 of the canonical UTF-8 JSONL source
plan, sorted object keys and one LF per row. For development it is
`381d83412edb83dcfc49a0bb1820dc6c4e4203aa6ebf094c1bfc91f9312d04cd`.
Reserve other assignments by partition. Generate no fit or blind sources
until separate prospective review and record each plan digest before
rendering that split. Keep all four views, reused lines, script variants
and model repetitions of a source together throughout analysis.

* For each number take both printed halves and their concatenation,
  using only the ASCII decimal values. Hash each sequence with all
  zeroes preserved, then also hash its version without leading zeroes
  (keep one zero for zero). Every digest must be in the assigned byte
  interval. All six keys are checked, with duplicates collapsed only
  inside the source. Emit `values.sha256` as sorted unique lowercase
  SHA-256 hex strings, each followed by LF. The training renderer must
  check the same rule. Require disjoint inventories before comparison.
* For nonnumeric words partition the hash of
  [the punctuation-stripped, case-folded family](../finetune/printed_words/confidence_words.py).
  Reuse headings inside the split. Draw distinct invented compounds
  from the public lexical components. Check spellings and their variants
  against the available word hashes. Shared components and typefaces
  constrain generalization.
* Read **only opaque, pinned hash lists** from older corpora. The
  inventory mapping in `print_tracking_keys.PINS` hashes to
  `f6dce511eb44b690318cd3f79e93593e9c66f0f82c0a2b5d1986976374724f19`
  as compact sorted JSON. Check prior42, numeral42 and retention48
  numeric values, retention48 words, original word and image exclusions,
  full-line labels, syllables27, printed evidence, confidence29, receipt30,
  boundary34 and spacing39 label and image lists as available. Add the
  boundary34 and spacing39 family lists. Never recreate previous plans or
  open previous labels, images or predictions. A prior line hash alone
  cannot rule out a shared component or a prior numeric substring.
  No claim of disjointness with unlisted Reader sets is possible.
* Development has 1,116 value hashes, 2,951 families and 1,344 complete
  positive labels including both hypotheses of each ambiguity control.
  Among 256 main sources, 128 begin with zero, 195 contain an adjacent
  repeated decimal value and 32 repeat an identical whole half.

## Pages and controlled changes

Cross four faces with 24, 28, 32 and 36 px, four numeral patterns
(Bengali, ASCII, alternating, interior switch), and four paper/ink
conditions (strong, faint, light noise, detached rule). Each cell occurs
once in development and fit and twice in the reserved blind set. Paper
and contrast comparisons are between sources. Keep the same mask for
every glyph, its baseline, ink intensity, paper and line extent across
the four variants of a source. Shape ordinary words as whole words with
RAQM. Place each numeric character using its own script's font from
the matched face. Verify the background-subtracted raster masks.

Each target line has a name, heading, numerical slot and a name in the
other script. The slot contains the same two sequences of five or six
digits either as one code or separated by a genuine space. Print both
intents at compact and expanded tracking. Set compact pitch gaps to
`c = round(.10 × size)` and expanded gaps to `t = round(.22 × size)`
in empty columns **after** trimming the ink. For two codes increase the
central gap by `t − c`, subtracting one column at each of that many
different internal gaps. Thus the numeric outer extent stays fixed
within a tracking level. The compact pair and expanded single have
the exact same central width. Center the number in a fixed slot so
the outside words never move. Do not turn an indistinguishable pair
of images into scored observations with conflicting answers.

Make four pages per source with four positive bands and one negative
band each. Reuse three independent ordinary bands with three Bengali
words, three Latin words and four mixed words. Reuse one true blank
or ruled band (128 of each). Retain page positions, reading order and
all local and page-space ink boxes as half-open pixel coordinates.
All pages are direct assemblies of their unscaled bands. This tests
known line crops and placement. It cannot estimate a page detector's
miss or rotation rate.

| Per development or fit split | Count |
| --- | ---: |
| Source groups / pages | 256 / 1,024 |
| Distinct target lines / ordinary lines / negatives | 1,024 / 768 / 256 |
| Distinct model inputs / reference words | 2,048 / 7,168 |
| Placed bands / reference words over pages | 5,120 / 14,848 |
| Separate ambiguity rasters | 32 |

Blind counts double. Keep one anonymous PNG per distinct line in
`inputs/` and the five keys required by `ink.manifest`. Keep labels,
ordered word boxes, page maps, source plans, paper and exclusions
outside that directory. The ambiguity panel lives separately. Give
one raster two possible intents and no unique truth. Do not give a
model credit for either choice, pool these cases with primary data,
or use an inferred length as evidence of intent.

## CPU geometry preflight

For both `Line.observe` and `RobustLine.observe`, use the original
grayscale bytes. Count words with retained ink, true between-word
midpoints inside observed candidate gaps, gaps spanning several
boundaries, and missed or added foreground including blank activation.
Report the central boundary separately for two-code lines. Measure
compression beyond 248 px at 28 px ink height, and count insufficient
CTC frames including a required blank between consecutive identical
code points. Do not filter any image on these outcomes.

Compute a geometry ceiling using *all* contiguous spans of the observed
column runs, which are the regions reachable by any choice of gap cuts.
A match needs ordered one-to-one word ownership and integer IoU ≥ 0.5
against the original word box. Maximize matched words including misses
in the denominator, allowing extra regions. Separately require a full
partition with every word matched in order and no extras. Repeat with
the additional CTC frame requirement. These are optimistic upper
bounds on the available geometry and frames. They do not predict
which cuts a learned head will choose or how well OCR will read them.

Future comparisons must freeze their scoring and runtime independently.
Use all placed reference words for joint exact text and location,
report unique-crop and placed results separately, and pair by whole
source. Count lost correct pairs, any region touching both codes,
single-code splits, changed digits or scripts, false text on negatives,
ordinary-word regressions, whole pages, order, extras and failed pages.
A fragment score cannot prove a complete field. Keep raw observations
separate from any separately calibrated word and line evidence.
