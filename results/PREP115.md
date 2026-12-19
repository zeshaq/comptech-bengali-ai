# Prep 115 · the Reader's page preparation on real scans

**The pinned Reader prepares 56.2% of real scanned pages; only 13.9%
yield bands usable under the definition the protocol fixed.** 43.8%
fail — 410 `model_input_size` and 98 `too_many_lines` — and the
scan-service segmenter that [Real 114](REAL114.md) fell back to
matches the transcript's line structure on 50.3% of pages, against
the Reader's 16.6%. The fallback was necessary on 43.8% of pages,
and the segmenter that replaces it is itself further than 1 line off
on 576 pages.

The [protocol](PREP115-PROTOCOL.md) fixed the question, the scope,
the per-page record, the definition of usable bands and the
comparison before any run. The run executed `eval/prep115.py` once
per page on all 1,159 pages of both splits on 19 December 2026, on
the workstation under the pinned Reader. It reads no text and no
model output — the page image only. The finding is sent to the
Reader project as a question, not a change.

## Result against the question

### Outcomes by split

| Split | Pages | Prepared | Usable | model_input_size | too_many_lines | other errors | render errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 137 | 71 (51.82%) | 23 (16.79%) | 60 | 6 | 0 | 0 |
| test | 1022 | 580 (56.75%) | 138 (13.50%) | 350 | 92 | 0 | 0 |
| all | 1159 | 651 (56.17%) | 161 (13.89%) | 410 | 98 | 0 | 0 |

Usable means: prepared without error, band count within 1 of the
transcript's line count, and no band taller than 256 pixels.

### Bands taller than 256 pixels, and the collapsed bands

| Split | Pages with a band over 256 | Bands over 256 | prepared | error pages |
| --- | --- | --- | --- | --- |
| dev | 60 | 80 | 0 | 60 |
| test | 350 | 474 | 0 | 350 |
| all | 410 | 554 | 0 | 410 |

| Error kind | Pages | one tall band | several | none over cap |
| --- | --- | --- | --- | --- |
| model_input_size | 410 | 291 | 119 | 0 |
| too_many_lines | 98 | 0 | 0 | 98 |
| Tallest band on a model_input_size page | 1787 px |

Every `model_input_size` page carries at least one band over the
cap; 291 of them carry exactly one — a single collapsed band — and
the tallest recorded band is 1,787 pixels. No prepared page carries
any band over the cap: on these scans the stage is all-or-nothing.
The 98 `too_many_lines` pages produce no bands at all.

### Bands against the transcript's lines

| Split | Tool | Exact | Within 1 | Further |
| --- | --- | --- | --- | --- |
| dev | Reader | 10 | 19 | 108 |
| dev | segmenter | 52 | 32 | 53 |
| test | Reader | 70 | 93 | 859 |
| test | segmenter | 324 | 175 | 523 |
| all | Reader | 80 | 112 | 967 |
| all | segmenter | 376 | 207 | 576 |

The segmenter's band counts come from Real 114's locked ledgers —
the development `pages.jsonl` and the test `ledger.jsonl` — produced
by the pinned segmenter from the same page images; no new segmenter
run.

### Where the two tools disagree on the same pages

| Split | Pages | differ by 0 | 1 to 5 | over 5 |
| --- | --- | --- | --- | --- |
| dev | 137 | 10 | 41 | 86 |
| test | 1022 | 92 | 341 | 589 |
| all | 1159 | 102 | 382 | 675 |

### Prepared-page band heights

| Split | Pages | median band height across pages | pages with a band under 4 px |
| --- | --- | --- | --- |
| dev | 71 | 29 to 73 | 0 |
| test | 580 | 21 to 132 | 0 |
| Prepared pages where every band became a crop | 651 of 651 |

## By book

Books are anonymised; the label mapping is a private run note.

| Book | Split | Pages | Prepared | Usable | model_input_size | too_many_lines |
| --- | --- | --- | --- | --- | --- | --- |
| Book 01 | test | 16 | 16 | 6 | 0 | 0 |
| Book 02 | dev | 23 | 15 | 0 | 6 | 2 |
| Book 03 | test | 18 | 6 | 1 | 4 | 8 |
| Book 04 | test | 16 | 8 | 2 | 4 | 4 |
| Book 05 | test | 20 | 17 | 3 | 2 | 1 |
| Book 06 | test | 31 | 24 | 13 | 6 | 1 |
| Book 07 | dev | 16 | 10 | 6 | 5 | 1 |
| Book 08 | test | 14 | 10 | 1 | 4 | 0 |
| Book 09 | test | 21 | 9 | 0 | 9 | 3 |
| Book 10 | test | 16 | 14 | 7 | 2 | 0 |
| Book 11 | test | 68 | 45 | 5 | 10 | 13 |
| Book 12 | test | 45 | 44 | 26 | 1 | 0 |
| Book 13 | test | 28 | 12 | 5 | 16 | 0 |
| Book 14 | test | 27 | 15 | 10 | 12 | 0 |
| Book 15 | dev | 29 | 15 | 3 | 14 | 0 |
| Book 16 | test | 19 | 18 | 3 | 1 | 0 |
| Book 17 | test | 30 | 5 | 3 | 25 | 0 |
| Book 18 | test | 36 | 31 | 15 | 5 | 0 |
| Book 19 | test | 66 | 52 | 6 | 12 | 2 |
| Book 20 | test | 57 | 43 | 1 | 11 | 3 |
| Book 21 | test | 27 | 17 | 4 | 10 | 0 |
| Book 22 | test | 20 | 19 | 3 | 0 | 1 |
| Book 23 | dev | 27 | 3 | 0 | 24 | 0 |
| Book 24 | test | 16 | 5 | 0 | 11 | 0 |
| Book 25 | test | 27 | 16 | 3 | 5 | 6 |
| Book 26 | dev | 21 | 7 | 2 | 11 | 3 |
| Book 27 | test | 28 | 11 | 0 | 1 | 16 |
| Book 28 | test | 20 | 10 | 1 | 1 | 9 |
| Book 29 | test | 19 | 6 | 3 | 8 | 5 |
| Book 30 | test | 19 | 8 | 0 | 11 | 0 |
| Book 31 | test | 22 | 5 | 2 | 15 | 2 |
| Book 32 | test | 18 | 0 | 0 | 17 | 1 |
| Book 33 | test | 49 | 26 | 1 | 20 | 3 |
| Book 34 | test | 21 | 1 | 0 | 20 | 0 |
| Book 35 | test | 15 | 8 | 1 | 6 | 1 |
| Book 36 | test | 40 | 15 | 0 | 23 | 2 |
| Book 37 | test | 10 | 1 | 0 | 5 | 4 |
| Book 38 | test | 21 | 11 | 0 | 8 | 2 |
| Book 39 | test | 22 | 9 | 0 | 12 | 1 |
| Book 40 | test | 20 | 5 | 0 | 15 | 0 |
| Book 41 | test | 16 | 3 | 0 | 13 | 0 |
| Book 42 | dev | 21 | 21 | 12 | 0 | 0 |
| Book 43 | test | 27 | 27 | 13 | 0 | 0 |
| Book 44 | test | 20 | 8 | 0 | 8 | 4 |
| Book 45 | test | 17 | 0 | 0 | 17 | 0 |

Two books prepared every page with no errors at all (Book 42, Book
43); their usable shares are limited by the line-count match, not by
errors. Others fail almost every page (Book 32, Book 45: none
prepared).

## What this shows

* **The Reader's line finder fails on 43.8% of real scanned pages**
  — 508 of 1,159 — and the failures are structural, not marginal.
  Every `model_input_size` page carries a band over the 256-pixel
  cap, most of them a single collapsed band; the tallest is 1,787
  pixels. No prepared page carries any band over the cap.
* **The `too_many_lines` pages produce nothing** — 98 pages, no
  bands.
* **Only 13.9% of pages are usable under the fixed definition**
  (dev 16.79%, test 13.50%): prepared, within 1 line of the
  transcript, no band over cap.
* **The segmenter is much closer to the transcript but not clean**:
  within 1 line on 583 of 1,159 pages against the Reader's 192, yet
  576 pages are further than 1 line off for it too — the two-column
  books among them.
* **The two tools rarely agree**: band counts equal on only 102 of
  1,159 pages, and differing by more than 5 bands on 675.
* **When the Reader prepares a page, it is well-behaved**: every
  band becomes a crop on all 651 prepared pages, per-split median
  band heights run 21 to 132 pixels, and no prepared page has a
  band under 4 pixels.
* **This quantifies Real 114's fallback.** Real 114 used the
  scan-service segmenter because the Reader's line finder failed on
  the 24 development pages it probed; the counts show that fallback
  was necessary on 43.8% of pages — and that the segmenter replacing
  it is further than 1 line off on 576 pages of its own.

## What this does not show

* That the Reader is bad at reading documents — this measures only
  its line-finding stage, on these scans.
* The mechanism of `model_input_size` — which model input overflowed;
  the protocol records the kind, not the mechanism.
* Whether the failures are typeface-driven — the detection stage's
  training typefaces are not these books' typefaces, as with Real
  114.
* That the segmenter could replace the Reader's preparation
  everywhere — 576 pages are further than 1 line off for it too.
* Anything about reading quality — the run read no text and no model
  output.

## The question for the Reader project

The finding goes as a question, not a change:

* What input overflows under `model_input_size` on 410 of 1,159 of
  these pages, and why does the stage first collapse the page into
  one or a few bands taller than 256 pixels — 291 pages with a
  single such band, the tallest 1,787 pixels?
* Is the line finder's behaviour on these scan resolutions and
  typefaces expected, or a configuration or precondition issue, for
  example a render scale?
* Would a documented input-size precondition make the stage usable
  on scans like these, or are two-column and low-resolution pages
  outside its design?

## Reproduction and private files

Keep the run file, the ledgers and the records owner-only outside
Git. The harness must first reproduce the private development probe:
24 pages, 12 prepared, 11 `model_input_size`, 1 `too_many_lines`, 0
field mismatches — it does. The run is one pass per page; no rerun.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/prep115.py` | `5607a5a91c2fddc3104c942d7c7ce24ad7f715d1ca63ae5c9869953774e4a408` |
| Run file (1,159 records) | `77ef7f64c3a15f5a4faefe8a02e10b3d27f38fa2cb0af87d1fe79fb40072cc6a` |
| Probe reproduction | `c4a1f33e0775ce7882dbf9542531dd8175ea33e8dc52ce7406e21e2b47994fb5` |
| Development ledger (Real 114) | `ec7f28bd9737bfe1039583b8729d769a81ab91c31b004524e630b3f872e9d8e9` |
| Test ledger (Real 114) | `f98fcb325c3d9d5e8896180748931bdd2397413f77f6d414d75d955624440d00` |

Every figure in the tables above was printed by the private table
script from the run file and checked against this report by script.
After the run an independent review of this report checked it
against a plain-text extract of the run file: all seven lettered
checks were `OK`. It noted three observations below the verdict
line — a crop claim the extract did not yet carry, a loose "across
books" phrasing, and an ambiguous antecedent in the headline — which
were addressed before this commit.

## Open questions for a separate request

* The phase 4 decision — replace `syllable-27` or keep it — informed
  by [Real 114](REAL114.md) and this study.
* Whether the blur gain appears on the pages a blur measure calls
  soft, Real 114's open question.
* The owner's scan-and-photo package (O-01), to separate capture
  from typeface on known text.
* The Reader project's answer, if any, to the questions above.