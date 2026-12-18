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

## Development render and preflight

Source assignments were committed at `a097513` before rendering.
The [renderer](../eval/print_tracking.py) consumed all 30 pinned digest
inventories. Two private renders produced identical images, references
and page maps. A complete replay with the final source verified the
stage byte for byte. A separate check compared all 5,120 restored bands
and lifted word boxes to their source crops, and checked all 256 groups
for unchanged flanks, matched central widths and both fixed spans.
No calibration or blind inputs were generated.

Use Python 3.12.3, NumPy 2.5.5, Pillow 10.2.0, RAQM 0.10.1,
FreeType 2.13.2 and GI HarfBuzz 8.3.0. Point `LAB` to the private
parent that contains the pinned inventories. Run the first render into
an unused path. The second command checks an existing stage read-only.

```sh
umask 077
python3 -B -m unittest discover -s eval -p print_tracking_test.py
D="$LAB/track52-dev"
PLAN=381d83412edb83dcfc49a0bb1820dc6c4e4203aa6ebf094c1bfc91f9312d04cd
PACK=7b8f90f59ddc62bbf21770ee732c0e00026582c756a6f3c69759485bdc05abee
python3 -B eval/print_tracking.py "$LAB" dev "$D" "$PLAN"
python3 -B eval/print_tracking.py "$LAB" dev "$D" "$PLAN" --verify
python3 -B eval/print_tracking_geometry.py "$D" "$PACK" > "$LAB/track52-geometry.json"
```

| Artifact | SHA-256 |
| --- | --- |
| Main `inputs/manifest.jsonl` | `921935ac11f6e7e00b016202241e7cafa1479b6d1c0b9c4635423b7441a0d439` |
| Local `manifest.jsonl` | `8fc6ddc93160882e4ea04dfca532a2879bd224b1b8a49cf5ed7eebc40c6d0768` |
| `pages.jsonl` | `dce7230af8fe60a62c9918e8d4d45b05e0783deadd7bf0b9bb638b1c3fbe747d` |
| `values.sha256` | `75565754ec7dd733e535124b873fa63e6ae8641a67023297518260d3061a441b` |
| Separate `ambiguity/inputs/manifest.jsonl` | `307d46d58bdf6347ccf80c84b34c41353bc7409fbac080335e4f8030519383d3` |
| Aggregate geometry report | `92ffc9546204d2474bc74b110a3e69f7c88e277398ea0e8a45cbf34349e3c717` |

The [CPU check](../eval/print_tracking_geometry.py) tested an upper bound
independently for each line. A dynamic program enumerates contiguous
run spans. One state permits skipped runs and words, the other requires
a complete ordered partition. All eight unit tests passed, including
comparison with exhaustive cuts and sequence alignment on small masks.
The 32 ambiguous inputs are outside every denominator below.

| Reachable geometry | Original foreground | Robust foreground |
| --- | ---: | ---: |
| True spaces with a candidate / 5,376 | 2,688 | 5,376 |
| Central two-code boundaries / 512 | 256 | 512 |
| Matched words on distinct crops / 7,168 | 3,584 | 7,168 |
| Full positive partitions / 1,792 | 896 | 1,792 |
| Blank bands with false foreground / 256 | 128 | 0 |
| Matched words after placement / 14,848 | 7,424 | 14,848 |
| Complete pages including the negative band / 1,024 | 256 | 1,024 |

No candidate gap spanned two true boundaries. The original foreground
missed all 448 faint positive bands. On the 448 bands with detached rules,
the rule prevented usable separation. Neither defect is repairable by
changing a cut decision on the observed gaps alone. Robust foreground
makes this a useful test of the boundary head on these invented pages.
A geometric upper bound gives no credit for actual text or confidence.

The frame requirement lowered neither ceiling. However, a crop at the
true ink rectangle would exceed the 248 px nominal content width on
202 of 256 compact singles, **all 256 tracked singles**, and none of the
1,024 separated code words. Count segmentation and subsequent recognition
errors separately. Horizontal compression could damage perfectly located
single codes even when the minimum required CTC frames are available.

## Frozen development measurement

For this development replay keep the above pack and three earlier mixed
readers (1217, 1218 and 1219) fixed. Evaluate these five boundary paths.

| Method | Foreground | Cuts |
| --- | --- | --- |
| original | Original | Parent |
| parent | Robust | Parent |
| relative | Robust | Existing two-head rule |
| compact | Robust | Contextual head with compact replay |
| expanded | Robust | Matched head with expanded tracking practice |

The **primary contrast** is expanded minus compact, in percentage
points of exact placed words. Compare expanded with each of original,
parent and relative descriptively. For each seed, score all **14,848**
reference placements, including undetected or empty readings. Each
target band occurs once, each ordinary or negative band four times.
Also count the 7,168 unique word occurrences and measure performance on
the 4,608 target and 2,560 ordinary words separately. Pool the three
seeds by summing numerators and denominators. One input processed by
three readers is still one geometry observation. Report the seed
breakdown and resample the 256 source groups 2,000 times with replacement
using NumPy PCG64 seed 5201. Preserve all four variants, ordinary bands,
seed repetitions and paired methods on each draw. Use 2.5 and 97.5
percentiles of the paired rate differences as descriptive intervals.

**Evidence checks.** Score the exact files bound to independently checked
inference receipts. Require one valid ordered prediction row per blind
key, including a word list for empty results. Reconstruct the correct
foreground and every selected region from the unscaled PNG and its
candidate gaps. Each method must produce identical boxes across all
three readers. A malformed file, incomplete run or impossible partition
invalidates the measurement. Retain every legitimate foreground miss,
rule activation, no-gap case and empty CTC word. Verify original page
offsets and word order. The runner owns model and runtime verification.
An output digest alone cannot establish which model produced it.

**Location and reading.** Use the [existing geometry-only assignment](../eval/printed_evidence.py)
at box IoU ≥ 0.5, maximizing matches then total IoU with deterministic
ties. Count NFC exact words including all punctuation, case, script and
zeroes. Also count literal matches before NFC. Require every matched word
correct in order with no extras for full positive lines. Complete pages
require all four positive lines and no region on the negative band.
Distinguish pages with every gold word recovered despite extras. Count
all unmatched emissions, missed words, empty strings and false blanks
or readings on negatives. A repeated negative band affects four pages.
Count wide crops at reference and emitted widths, digit-only decimal
value errors, exact script changes at preserved values, leading zero
losses, and ordinary Bengali and Latin word gains and regressions.
Report same-box transcription and raw CTC score changes. Raw scores
of at least 0.99 are descriptive only. Never accept or reject on scores.

**Adjacent codes.** Count positive-area intersections with each gold box
separately from contact with at least one true word-ink pixel. Use changed
pixels relative to the known paper, including faint ink, independent of
foreground. A touching edge alone has zero area. A split involves multiple
regions touching one code's ink. A join is one region touching both
adjacent codes' ink, even when an IoU match survives. Separately count
boxes crossing between a code and a neighboring word. Preserve both
reference indices for repeated values. Require one unique isolated
region per code and its own geometry match for structural success.
Code success additionally requires the complete exact spelling. Charge
new joins on previously separate pairs and losses of individual correct
words even when offset by gains elsewhere. Report one-code and two-code
outcomes, compact and expanded views, script patterns and page results.

Observe shape only on the 32 separate ambiguity rasters. Count whether
their layout fits one isolated word, two isolated words, or neither.
Do not credit an intent, alter text or combine scores. No model selection,
field linking, calibration, routing or service decision is part of this
development measurement.

### Scoring interface

The [development scorer](../eval/print_tracking_metrics.py) implements
the comparison frozen at `a9bf566`. Pass the verified stage directory,
summary digest and two mappings of method to integer seed to prediction
file. The optional digest argument follows the same nested structure.
An independent runner must check the inference receipts.

```python
from eval.print_tracking_metrics import score

report = score(root, pin, main_paths, ambiguity_paths,
               pins={"main": main_digests, "ambiguity": ambiguity_digests})
primary = report["paired"]["expanded-compact"]["estimates"]["placed"]
```

Each method has `seeds`, `pooled` and separate `ambiguity` counts.
Read geometry counts for **one seed**. Pooling counts the same geometry
three times. A matched box can still have different crop intensities
between original and robust foreground, and neighboring CTC batch
shapes can change when other regions change. No same-box score
difference alone establishes a recognition effect. Run the checks with
`python3 -B -m unittest discover -s eval -p 'print_tracking*test.py'`.
