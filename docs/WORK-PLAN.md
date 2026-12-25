# Bengali AI work plan

This file breaks the [roadmap](ROADMAP.md) into phases and into work
packages small enough for one short session. Read the
[handoff](SESSION-HANDOFF.md) for the current state and the
[working agreement](../AGENTS.md) for the rules. Then take **one**
package from this file, do exactly what it says and stop.

Updated on 26 December 2026. Update a package's status line when it is
done. Add packages for a later phase only when the phase before it has
a result.

## How to use this file

1. Find the first package whose status is `ready` and whose
   dependencies are `done`. A small model should not read this whole
   file. Read this section, the rules below and the one package, from
   its `####` heading to the next line of three dashes.
2. Check its tag. If the tag is above what you are, stop and say so.
3. Read only the files it names, in the ranges it names.
4. Do the work. Run the check. A package is done only when its check
   passes exactly as written.
5. Report: what you made, the check's output, anything you could not
   do. Do not start the next package. If you are not allowed to run
   commands, say that the check is not run. Whoever started you runs
   it.

| Tag | Who may do it |
| --- | --- |
| `S` | A small local model alone, such as Qwen through `qwen-delegate`. |
| `SR` | A small model drafts it. A larger model reads every line before it is used, because it defines or runs a measurement. |
| `L` | A larger model. It decides what is measured or what a result means. |
| `O` | The owner only. |

`$LAB` is the private lab folder and `$DATA` is the owner's dataset
folder. Both are named in the private handoff note on the workstation.
Neither path, nor any host name, goes into Git.

## Rules that apply to every package

* Work in a worktree on a `codex/<study>` branch. Leave the `main`
  checkout clean.
* A test split is never read, segmented or looked at before its
  protocol is committed and its inputs are locked. Development pages
  are for everything else.
* Each model reads each locked set once. No rerun, no refit.
* Data, weights, predictions, scores and logs stay under `$LAB`.
  Reports carry counts, never page text or file names from `$DATA`.
* Stages for the page generator need the workstation's system Python
  with Pillow 10.2.0. Code that needs numpy or OpenCV uses the Reader
  benchmark environment. Torch exists only in the lab image.
* Every number in a report comes from a score file and is checked by a
  script before the report is committed.
* Commit reviewed work locally by named paths. Scan for private paths
  and host names. Obtain explicit approval before pushing or publishing.

## Phases

| Phase | Goal | Finished when | State |
| --- | --- | --- | --- |
| 1. Trust the measurements | Every comparison has a protocol, a locked input, one read and an independent check. | It is routine. | Routine since Pages 104. |
| 2. Printed pages we generate | Know where the frozen reader fails on clean and degraded generated pages. | Each failure has a study and a decision. | Done: Pages 104 to 110, Blur 111, Sharp 113. Numbers fail silently under blur and on switched digit scripts. Blur training fixes the first at a small cost. |
| 3. Real scans | Know how the frozen reader and the blur fits read real scanned and photographed printed pages. | Real 114 and Prep 115 are reported. | **Done.** Real 114 and Prep 115 reported 19 December. |
| 4. Choose the printed reader | Decide whether a blur-trained reader replaces `syllable-27`. | A decision in the [log](DECISIONS.md) backed by phase 3 and a fix or acceptance of the letter-case errors. | **Done.** The owner decided on 20 December: the frozen `syllable-27` stays and no blur-trained reader replaces it. C116 and W117 — both reported, both failing to repair the blur recipe for real scans — are evidence behind the decision, logged with a reopen condition. |
| 5. Pilot preparation and test | Select a candidate and prepare the sealed set. | After the phase 6 supervised trial, run the [acceptance test](ACCEPTANCE.md) on at least 500 fresh pages and review the report. | Catalogue counts reconciled. Private Gazette audit complete. Other PDFs pending clearance. |
| 6. Gateway route | Qualify one eligible package before the sealed test. | The supervised trial passes with native word evidence, usage and rollback. | Blocked pending an eligible package and approval. |
| 7. Handwriting and tables | Parallel research. | Separate milestones in the roadmap. | Paused. |

## Phase 3 packages

### Real 114 · the blur fits on real scans

**Question.** On real scanned book pages with known text, do the six
blur fits read no worse than their six controls, and how far is every
fit from the text?

**Already done, private.** The split by book, the development crops
and one read of them by all thirteen models. See the handoff.

---

#### R114-01 · text scorer module · `SR` · status: done on 19 December 2026

**Goal.** A small module that turns a page's transcript and a page's
reading into counts. No model, no files, no network.

**Read.** `eval/v1lines112.py` lines 32 to 45 (the two functions this
one extends). Nothing else.

**Create.** `eval/real114_text.py` and `eval/test_real114_text.py`.

**Exact behaviour.**

`MARKS` is this string of characters:
`।॥,.;:!?()[]{}"'“”‘’-–—…`

`tokens(text)` returns a list of strings:

1. Put the text in Unicode NFC.
2. Split it on white space into pieces.
3. For each piece, take off the longest run of `MARKS` characters at
   its start and the longest run at its end. Give back, in order, the
   start run, the middle and the end run, leaving out any that is
   empty. A piece made only of `MARKS` characters is one token.

`kind(token)` returns `"mark"` when every character is in `MARKS`,
otherwise `"number"` when any character is a decimal digit
(`str.isdecimal`), otherwise `"word"`.

`matched(reference, reading)` takes two token lists. It aligns them
with `difflib.SequenceMatcher(None, reference, reading, autojunk=False)`
and returns a pair: a list of booleans, one per reference token, true
when that token lies in a matching block; and the list of reading
tokens that lie in no matching block, in order.

`page(reference_lines, reading_lines)` takes two lists of strings. It
makes `ref` by applying `tokens` to each reference line and joining
the lists, and `got` the same way from the reading lines. It calls
`matched(ref, got)` and returns a dict with exactly these keys:

| Key | Value |
| --- | --- |
| `words`, `numbers`, `marks` | How many `ref` tokens are of each kind. |
| `words_read`, `numbers_read`, `marks_read` | How many of those are true in the first list from `matched`. |
| `extra_words`, `extra_numbers`, `extra_marks` | How many unmatched reading tokens are of each kind. |
| `chars` | The length of all `ref` tokens joined with nothing between them. |
| `chars_matched` | The total size of the matching blocks of `SequenceMatcher(None, a, b, autojunk=False)`, where `a` is that joined string and `b` is the same for `got`. |
| `numbers_sound` | `True` when `numbers_read == numbers` and `extra_numbers == 0`. |

**Examples the tests must contain, with these exact results.**

| Call | Result |
| --- | --- |
| `tokens("পড়লো ।")` | `["পড়লো", "।"]` |
| `tokens("পড়লো।")` | `["পড়লো", "।"]` |
| `tokens("১২,৩৪৫.৬০।")` | `["১২,৩৪৫.৬০", "।"]` |
| `tokens("(ক)")` | `["(", "ক", ")"]` |
| `tokens("শ্যাষম্যাষ....")` | `["শ্যাষম্যাষ", "...."]` |
| `tokens("'টাকা', বলল")` | `["'", "টাকা", "',", "বলল"]` |
| `tokens("  A-1  ")` | `["A-1"]` |
| `tokens("--")` | `["--"]` |
| `tokens("")` | `[]` |
| `tokens("ক\u09c7\u09be")` | `["ক\u09cb"]` |
| `tokens("৫০.")` | `["৫০", "."]` |
| `tokens("Sender sender")` | `["Sender", "sender"]` |
| `tokens("০১/০২/২০২৫")` | `["০১/০২/২০২৫"]` |
| `[kind(t) for t in ("।", "....", "১২,৩০০", "A-1", "টাকা", "x", "৫০%")]` | `["mark", "mark", "number", "number", "word", "word", "number"]` |
| `matched(list("abcd"), list("axcde"))` | `([True, False, True, True], ["x", "e"])` |

`page(["মোট ১২,৩০০ টাকা।", "ধন্যবাদ"], ["মোট ১২.৩০০ টাকা ।", "ধন্যবাদ x"])`
must give words 3, words_read 3, extra_words 1, numbers 1,
numbers_read 0, extra_numbers 1, marks 1, marks_read 1, extra_marks 0,
chars 21, chars_matched 20 and numbers_sound `False`.

`page(["ক খ"], [])` must give words 2, words_read 0, chars 2,
chars_matched 0, numbers_sound `True` and every other count 0.

`page([], ["ক ১"])` must give extra_words 1, extra_numbers 1,
numbers_sound `False` and every other count 0.

`page(["ক খ গ"], ["গ ক খ"])` must give words 3, words_read 2,
extra_words 1, chars 3, chars_matched 2 and numbers_sound `True`.

**Style.** Standard library only. No case folding, no digit
translation, no other normalisation. A one-line docstring on each
function. `unittest`, one test method per function, importing the
module as `import real114_text as t`.

**Check.**

```sh
cd eval && python3 -B -m unittest test_real114_text
```

It must end with `OK`. Then a larger model reads both files against
this package and confirms every example above is in the tests.

**Do not.** Import any other project module. Read any data. Change any
other file.

**Outcome.** A local Qwen model wrote both files from this package
alone. Its four tests passed, a larger model read every line, and the
module agreed with a separate private implementation on 4,000 random
cases.

---

#### R114-02 · punctuation census on development transcripts · `S` · status: done on 19 December 2026

**Goal.** Know how often the transcripts and the readings disagree
only in spacing or marks, so the protocol can state it.

**Depends on.** R114-01.

**Read.** `$LAB/real114/index.json` rows whose `split` is `dev`, and
`$LAB/real114/dev/pages.jsonl`. Not the test rows.

**Do.** With `real114_text.tokens` and `kind`, count over the 137
development pages: tokens of each kind in the transcripts; how many
mark tokens are longer than one character; the 20 most frequent mark
tokens with counts; how many transcript lines begin or end with a mark
token.

**Output.** A table of those counts in the reply. No file in Git.

**Check.** The word, number and mark counts add up to the total token
count, and the reply says so with the numbers.

---

#### R114-03 · protocol · `L` · status: done on 19 December 2026

**Goal.** `results/REAL114-PROTOCOL.md`, committed before any test
page is segmented.

**Use as the template.** `results/SHARP113-PROTOCOL.md`, section by
section (lines 8 to 116).

**It must fix.** The question above. The split rule by book. The
segmenter, `scan-service/app/segment.py` at SHA-256
`5ee06b3d70979e39920384434f793078056d0799b6d761c4f5180dabe2e6e74b`,
and its `crops` function. A rule, computed without any model, for
setting a page aside: more transcript lines than 1.3 times the
segmented bands, or a page narrower than 1,000 pixels. Pages set aside
are counted and reported, not scored. The scorer of R114-01. The
thirteen models and the Sharp 113 model lock. The lines for reading
the result, each blur fit against its own control, summed over six
seeds, on words read, numbers read and characters matched. What the
development books already showed, stated as in-sample.

**Check.** An independent review (package R114-04) finds no gap
between protocol and harness.

---

#### R114-04 · independent review before the lock · `S` · status: done on 19 December 2026

**Goal.** A second reader checks the harness against the protocol.

**Do.** Use the brief template at the end of this file. Lettered
checks: the split rule; that no test page is read before the lock; the
set-aside rule; the segmenter pin; that every model is scored by the
same function on the same crops; each line of the verdict against the
protocol's wording; whether any choice can depend on a reading.

**Check.** Every letter has a verdict with a file and line. Any
verdict other than `OK` goes back to a larger model.

---

#### R114-05 · harness · `SR` · status: done on 19 December 2026

**Goal.** `eval/real114.py` with `eval/test_real114.py`.

**Read.** `eval/v1lines112.py` (all, 180 lines) as the model for a
text-only harness. `eval/sharp113.py` lines 345 to 400 (`lock` and
`load_fit`, to import, not to copy). `scan-service/app/segment.py`
lines 121 to 199.

**It must provide.** `index(root)`: one row per usable page with book,
split and transcript lines, where a `.docx` is read with the standard
library as a zip and its paragraphs and line breaks become lines.
`crops(rows, out)`: line crops as grey PNG files named by their
SHA-256, a blind manifest in the form the observer reads (`id`, `img`,
`image_sha256`, `width`, `height`) and a page ledger. `stage` and
`verify`: write a lock digest over the manifest and ledger, and
rebuild byte for byte. `score`: for each model, the R114-01 counts for
every scored page, summed by book and in total, each blur fit against
its control, and the verdict.

**Check.** Its tests pass. On the six development books it reproduces
the private development crops: 137 pages, 3,951 crops, manifest
SHA-256 beginning `26eb7a2e`.

---

#### R114-06 · segment and lock the test books · `S` · status: done on 19 December 2026

**Do.** Run the harness `stage` step on the test split into a new
folder under `$LAB/real114/`. Run `verify` with the lock it prints.
Copy the blind crops to the lab host with the pattern in
`$LAB/real114/read.sh`.

**Output.** The lock digest, the manifest digest, pages scored and
pages set aside, written into the private run notes.

**Check.** `verify` prints the same lock. The manifest digest on the
lab host equals the local one.

---

#### R114-07 · one read per model · `S` · status: done on 19 December 2026

**Do.** `$LAB/real114/read.sh test <tag>` once for each of
`syllable-27` and the twelve tags `control-1217` to `blur-1222`. The
script refuses to run twice for a tag. Check the card is idle before
and after.

**Output.** Thirteen summary digests.

**Check.** Thirteen run folders, each with a summary whose crop count
equals the manifest's line count.

---

#### R114-08 · score and tables · `S` · status: done on 19 December 2026

**Do.** Run the harness `score` step into `$LAB/scores/real114.json`.
Copy `$LAB/sharp113/tables.py` to `$LAB/real114/tables.py` and adapt
its rows to this study's tables. Run it with no argument to print the
tables.

**Check.** `score` exits without error and the verdict block is
present. The table script prints one row per model and per seed.

---

#### R114-09 · report, review, merge · `L` then `S` · status: done on 19 December 2026

**Do.** A larger model writes `results/REAL114.md` on the pattern of
`results/SHARP113.md` and runs the table script with the report path
as its argument until it prints `0 missing`. A small model then
reviews the report against a plain-text extract of the scores with
the brief template. The larger model applies the findings, adds rows
to the roadmap, the results index, the handoff and the decision log,
and merges.

**Check.** `0 missing`, a review with no `WRONG NUMBER`, and the pull
request merged.

### Prep 115 · Reader's page preparation on real scans

**Question.** On what share of real scanned pages does the pinned
Reader produce usable line bands, and how do its bands compare with
the transcript's lines?

| Package | Tag | What | Check |
| --- | --- | --- | --- |
| P115-01 | `L` | Protocol. No model reads anything. Counts per page: prepared without error, error kind, bands against transcript lines, bands taller than 256 pixels. The scan-service segmenter on the same pages as the comparison. | Committed before the test books are prepared. |
| P115-02 | `SR` | `eval/prep115.py` from the private probe `$LAB/real114/probe.py`, with tests. | Reproduces the probe's 24 development pages: 12 prepared, 11 `model_input_size`, 1 `too_many_lines`. |
| P115-03 | `S` | Run it on every page of both splits. It reads no text and no model output. | Every page has exactly one outcome. |
| P115-04 | `L` then `S` | Report, review, merge. Send the finding to the Reader project as a question, not a change. | As R114-09. |

P115-01 · status: done on 19 December 2026 —
`results/PREP115-PROTOCOL.md`, committed before any test book is
prepared.

P115-02 · status: done on 19 December 2026 — `eval/prep115.py` +
tests; the probe's 24 development pages reproduce with 0 field
mismatches.

P115-03 · status: done on 19 December 2026 — 1,159 pages, one
outcome each, 0 violations.

P115-04 · status: done on 19 December 2026 — `results/PREP115.md`,
66 rows checked with 0 missing, independent review all `OK`.

### Owner packages

| Package | What | Why |
| --- | --- | --- |
| O-01 | Print about 20 generated pages, then scan them and photograph them with a phone. A larger model prepares the PDF and keeps the exact text. | Real optics, known text, known typefaces. Separates capture from typeface. |
| O-02 | Correct a model-drafted transcript for about 40 pages of the owner's own printed captures. | The only way to score on those documents. |
| O-03 | Publish a revision of the Comptech Gemma model with the unaltered Apache 2.0 licence text. | The shortest path to an eligible vision package. |
| O-04 | Say whether letter case matters to Reader's callers. | Decides how much the blur fits' case errors weigh in phase 4. |

## Phase 4 packages

Real 114, Prep 115, C116 and W117 are reported. The owner decided D-01 — the
frozen `syllable-27` stays — and it is logged in the [decision log](DECISIONS.md)
with its evidence and a reopen condition. Phase 4 is complete.

### C116 · same-shape capitals in training

**Question.** Do more examples of same-shape capitals and small letters
in training remove the blur fits' case errors without losing the blur
gain? This is the second of [Sharp 113](../results/SHARP113.md)'s open
questions. On its sharp arms the blur fits had 3 to 19 case-only errors
each against the controls' none to seven; 59 of the 174 words they lost
were wrong only in letter case, and in 54 of those the capital and small
shapes of the letter match — a small `x` read as a capital 33 times in
one word, a capital `S` or `O` read as small 21 times.

#### C116-01 · protocol · `L` · status: done on 19 December 2026

**Goal.** `results/C116-PROTOCOL.md`, committed before any new fit.

**Read.** `results/SHARP113.md` and `results/SHARP113-PROTOCOL.md` (the
case errors, the three lines and the training recipe);
`finetune/printed_words/train_sharp113.py` and
`finetune/printed_words/vocabulary.py` (the trainer wrapper and the word
lists the training data is drawn from).

**It must fix.**

* The hypothesis: adding more same-shape capitals and small letters to
  the training lines removes the case-only errors on those letters.
* The training change: which letters count as same-shape (at least the
  ones the errors fell on — `x`, `S`, `O` — and the rest of the set whose
  capital and small shapes match), how many more examples, which
  generator type styles carry them, and whether the small letters are
  added with them or alone.
* The arms and seeds: the capital-augmented blur fits against the Sharp
  113 blur fits and controls, on as many seeds as the budget allows. The
  owner approved training runs; a full retrain is about six and a half
  minutes on the reserved L40S.
* The panel: new sharp pages carrying the same-shape capitals and small
  letters, plus blurred copies, locked and read once, in the Sharp 113
  pattern (`eval/sharp113.py` under Pillow 10.2.0, a network-disabled
  observer on one reserved L40S).
* The lines: the case-only errors on the same-shape letters fall to the
  controls' level; the blur gain is kept (pages with a numeric error under
  blur at least halved against control, as in Sharp 113); the sharp word
  and number lines of Sharp 113 are not lost.
* The stop condition, and what would count as the gain being lost.

**Check.** An independent review finds no gap between the protocol and
the harness and the lock before any new fit. The execution packages
(fits, panel, reads, score, report) follow the Sharp 113 and Real 114
pattern once the protocol is fixed.

**Do not.** Fit, stage or read anything before the protocol is committed
and reviewed.

**Result (19 December 2026).** Reported in
[results/C116.md](../results/C116.md). The augmentation did not remove the
case errors: the three augmented blur fits made 135 case-only errors on the
same-shape letters against their controls' 13, and lost 170 of 27,477 sharp
ordinary words (0.62%, against the 0.25% limit) and 11 sharp numbers; the
blur gain was kept (blurred pages with a numeric error fell from 65 to 6,
halved in every seed). Two of the three fixed lines were not met, so the
augmentation is not kept and the frozen `syllable-27` stays. This is evidence
for D-01, not the decision. The first fit crashed on the frozen
word-exclusion pin; the wrapper was corrected to repoint it at the augmented
word list, an independent reviewer recomputed the corrected hash, and all six
fits were re-run on one bundle — disclosed in the report.

---

### W117 · the wide blur rule on real scans

**Question.** Does the `wide` blur referral rule of
[Pages 110](../results/PAGES110.md), which on generated pages referred
every page with a numeric error and no sharp page, also refer the
real-scan pages that carry a numeric error, at an acceptable
false-referral cost?

#### W117-01 · protocol · `L` · status: done on 20 December 2026

**Goal.** `results/W117-PROTOCOL.md`, committed before the measure is run
on the real-scan pages.

**Read.** `results/PAGES110.md` and its protocol (the `wide` measure, its
threshold and the two lines); `results/REAL114.md` and
`results/REAL114-PROTOCOL.md` (the real-scan pages and where their
numeric errors were found).

**It must fix.**

* The measure and threshold: the Pages 110 `wide` rule, unchanged.
* The panel: the real-scan pages of Real 114, with the numeric-error
  findings already scored, split so the measure is fixed before the
  referral is read against them.
* The lines: the rule refers the real-scan pages carrying a numeric
  error, and the false-referral cost on pages without one is bounded the
  way Pages 110 bounded it.
* What a referral means on a real scan, where the blur is the scanner's
  and not a controlled Gaussian one, and how that differs from the
  generated-page calibration.
* The stop condition.

**Check.** An independent review finds no gap between the protocol and
the harness before the measure is run.

**Do not.** Run the measure on the real-scan pages before the protocol is
committed and reviewed.

**Result (20 December 2026).** Reported in
[results/W117.md](../results/W117.md). The wide rule did not transfer: on
Real 114's 693 scored pages it referred 42 of the 653 pages carrying a numeric
error — 6.4%, against the nine in ten fixed — and none of the 40 without one,
so the coverage line was not met. Real scans are sharp to the measure (median
steepness 996 against the 565 threshold), so most real-scan numeric errors are
not blur damage. The rule is precise — every referred page carries an error, in
four soft books — but its recall is 6.4%. No referral rule is proposed from it
and the frozen reader stays; this is evidence for D-01. The measure was
CPU-only (Real 114's stored crops and reading, no model runs), locked before
the comparison, and independently reviewed before it ran.

---

### D-01 · choose the printed reader

**Question.** Does a blur-trained reader replace `syllable-27` as the
printed reader, or does the frozen reader stay?

#### D-01 · decision · `L` and `O` · status: done on 20 December 2026

**Goal.** A decision in `docs/DECISIONS.md`, backed by phase 3 and a fix
or acceptance of the letter-case errors.

**Inputs.** [Real 114](../results/REAL114.md): the blur fits read real
scans worse than their controls (words −30,918, numbers −819, characters
−127,102 over six seeds), so the line was not met.
[Prep 115](../results/PREP115.md): the Reader's page preparation fails on
43.8% of real scans, and the scan-service segmenter stays.
[Sharp 113](../results/SHARP113.md): the blur recipe keeps its gain on
generated pages but introduces the case errors.
[O-04](#owner-packages): whether letter case matters to Reader's callers
decides how much the case errors weigh.

**It must fix.** The options — replace `syllable-27` with a blur-trained
reader, keep the frozen reader, or keep it and carry C116/W117 first; the
evidence for each; the owner's answer on letter case; and what would
change the decision.

**Check.** The owner decides; the decision is logged in
`docs/DECISIONS.md` with its evidence and a reopen condition.

**Do not.** Decide without the owner; D-01 is tagged `O` for that reason.

**Result (20 December 2026).** The owner decided: keep the frozen
`syllable-27`; no blur-trained reader replaces it. Logged in
[docs/DECISIONS.md](DECISIONS.md) with the evidence (Real 114, Prep 115, Sharp
113, C116, W117), the letter-case position (O-04 stays open and does not turn
the decision) and a reopen condition.

## Phase 5 preparation

See the [AI Lab plan](AI-LAB.md) for the implementation milestones
that support these packages.

#### DATA-01 · reconcile the source catalogue · `SR` · status: counts verified on 26 December 2026

Use [the inventory](DOCUMENT-FACTORY.md#what-we-already-have), existing
private manifests, the [handwriting guide](HANDWRITING-DATA.md) and
[Real 114 split](../results/REAL114-PROTOCOL.md). Build a reusable,
read-only metadata inventory with a private output directory. Reuse
verified hashes. Exclude protected sources from inspection and record
missing evidence explicitly. Keep source files in place.

**Check** against the dated snapshot of ten datasets and five PDF groups.
Reconcile 2,186 PDFs, 88,494 pages and 21 redundant copies in 18 groups,
or account for additions, removals and unresolved differences. Every
entry needs an opaque ID, source family, rights state, prior use and
disposition. Count the Gazette once. Prove with a duplicate fixture
that a held-out copy cannot enter the training pool. Stop with a compact
receipt and a reviewed list of sources eligible for inspection.

---

#### DATA-02 · classify PDF pages · `SR` · status: private Gazette subset complete, remaining sources pending clearance

Follow [the page checks](DOCUMENT-FACTORY.md#from-documents-to-verified-examples)
only on eligible material. Separate text presence from transcription
quality. Verify a sample by source and layout against the rendered page.

**Check** that all eligible page counts reconcile to mutually exclusive
classes, with duplicates, excluded sources and unreadable files reported
separately. Include one image-only example and one misleading text layer
as controls. Report verified references, unresolved pages and collection
gaps. Stop before downloads, training or benchmark inference.

---

#### D-02 · choose the next printed study · `O` · status: after DATA-02

Read [Real 119](../results/REAL119.md) and the [proposed sequence](ROADMAP.md#priorities-after-real-119).
Choose one of the following and record the choice and rationale in the
[decision log](DECISIONS.md) before drafting the study protocol.

* [Hybrid feasibility](DOCUMENT-FACTORY.md#hybrid-ocr-experiment) using
  archived development predictions if all four ledgers reconcile.
* [Virtual scanner](DOCUMENT-FACTORY.md#virtual-scanner-experiment)
  calibration with matched originals and authorized physical captures.
* Fresh never-online pages. Identify cleared sources and
  who can verify the references. O-01 can supply a controlled capture
  comparison. Keep variants of the same page together.
* Fine-tuning. Identify licensed training scans and disjoint evaluation sources.
* Precision comparison. Confirm engine support for the exact version and precision.

**Done when** the decision names one study, its baseline, available
inputs and prerequisites. If a prerequisite is missing, record the blocker.
Stop before running a model or opening held-out data.

## Brief template for a small model

This form worked in every review of 19 December. An open request to
write a large file from a description did not.

```text
# <Short title>

You are <an independent reviewer | writing one module>. <Read-only |
You may create the two files named below and no others.>

Read exactly these files and nothing else:
- <path> (all)
- <path> lines <a>-<b>

<For a review:> Answer every lettered check with a verdict
OK, PROTOCOL MISMATCH, LEAK, WRONG NUMBER or GAP, with file:line
evidence and a quoted line. No style advice. Under 900 words.

A. <one checkable question>
B. <one checkable question>

Re-read this brief if you lose track.
```

Rules that made it work:

* Put the brief in a file inside the worktree and tell the model to
  read that file. Name every file it may read.
* Give line ranges. Asked to read this whole plan and do one package,
  the model stalled for 19 minutes and wrote nothing. Asked to read
  only the package's 100 lines, it finished in a few minutes.
* A model that may edit files but not run commands cannot run its own
  check. Run the check yourself before accepting the work.
* One output per job. A review answers letters. A writing job creates
  named files against stated examples.
* For a report check, give the scores as a plain-text extract in short
  lines, under about 20 KB. A long single-line JSON is cut off.
* State verified facts in the brief. Do not make the model rediscover
  them.
* If a job has produced nothing after one retry, a larger model does
  it.

## What "done" means for a study

1. Protocol committed before any test input exists.
2. Harness and tests committed, independent review with no open
   finding.
3. Inputs staged, locked and verified from the lock.
4. One read per model.
5. Score file written, tables printed by script.
6. Report committed with every table row checked by script.
7. Independent report review with no wrong number.
8. Roadmap, results index, handoff and decision log updated.
9. Pull request merged.
