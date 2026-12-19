# Bengali AI work plan

This file breaks the [roadmap](ROADMAP.md) into phases and into work
packages small enough for one short session. Read the
[handoff](SESSION-HANDOFF.md) for the current state and the
[working agreement](../AGENTS.md) for the rules. Then take **one**
package from this file, do exactly what it says and stop.

Written on 19 December 2026. Update a package's status line when it is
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
* A finished, reviewed study is pushed, opened as a pull request and
  merged. Scan the diff for private paths and host names first.

## Phases

| Phase | Goal | Finished when | State |
| --- | --- | --- | --- |
| 1. Trust the measurements | Every comparison has a protocol, a locked input, one read and an independent check. | It is routine. | Routine since Pages 104. |
| 2. Printed pages we generate | Know where the frozen reader fails on clean and degraded generated pages. | Each failure has a study and a decision. | Done: Pages 104 to 110, Blur 111, Sharp 113. Numbers fail silently under blur and on switched digit scripts. Blur training fixes the first at a small cost. |
| 3. Real scans | Know how the frozen reader and the blur fits read real scanned and photographed printed pages. | Real 114 and Prep 115 are reported. | **Done.** Real 114 and Prep 115 reported 19 December. |
| 4. Choose the printed reader | Decide whether a blur-trained reader replaces `syllable-27`. | A decision in the [log](DECISIONS.md) backed by phase 3 and a fix or acceptance of the letter-case errors. | **Ready.** Phase 3 reported; detail C116-01, W117-01 and D-01 (D-01 needs the owner). |
| 5. Pilot test | Run the [acceptance test](ACCEPTANCE.md) on at least 500 new printed pages. | The pilot report exists. | Not started. Needs phase 4 and a page set. |
| 6. Gateway route | One model served through Gateway with word evidence, usage and rollback. | The supervised trial passes. | Blocked. No eligible package. See the handoff. |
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

## Phase 4 packages, not yet detailed

| Package | Tag | What |
| --- | --- | --- |
| C116-01 | `L` | Protocol: do more same-shape capitals and small letters in training remove the blur fits' case errors without losing the gain? |
| W117-01 | `L` | Protocol: the `wide` blur rule of Pages 110 on real scans. |
| D-01 | `L` and `O` | Decision: replace `syllable-27` or keep it. |

Detail these only after Real 114 is reported.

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
