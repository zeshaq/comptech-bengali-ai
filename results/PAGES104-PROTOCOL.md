# Pages 104 protocol · printed pages on unfamiliar layouts

Written on 19 December 2026 before any page was rendered or read.
This is a development baseline. It cannot qualify a model and is not
the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

With the frozen scratch printed reader and the pinned Reader line path,
how many reference words are read exactly and in position on page
layouts neither has been tuned on, from the lossless original and from
a JPEG copy of the same page?

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader | The same pinned Document Reader revision and modules as the [format study](READER-FORMATS.md). Full-width line bands only. No reference geometry reaches the model. |
| Model | The frozen `syllable-27` scratch reader used by the [receipt pages](READER-RECEIPT-PAGES.md). No training, fitting, threshold or prompt change. |
| Panel | 48 invented pages: four layout families × two typefaces × two weights × three content draws. Canvas 1024 × 1280. |
| Layouts | `memo`, `ledger`, `form` and `dense`. Each differs from the eight-row receipt grid and the six-row notice in row count, pitch, indentation and alignment. One text column with clear horizontal gaps. No rules, borders or tables. |
| Typefaces | The same pinned Noto Sans and Serif faces as the format study. Typeface is not a new factor. |
| Content | New word lists and a new seed. Only 11 of the 58 ordinary word forms occur in the reader's original [training word lists](../finetune/printed_words/vocabulary.py), so wording is a second new factor beside layout. Every reference word is labelled `lexicon`, `new` or `numeric` at the stage. Every page carries one identifier with a leading zero in each digit script, one amount in each digit script, one adjacent pair of codes, one date and one punctuated code. A numeric token holds digits of one script and the marks `, . / -` only. Label words in the form rows and the ledger total row end with a colon. No other punctuation, sign or unit appears. Letters inside codes belong to the [letter study](LETTER100.md). |
| Arms | `png`, the lossless original, and `jpeg`, one upright baseline copy of the same raster at quality 78, matching the [capture comparison](CAPTURES83.md). |
| Freeze | `stage` writes originals, prepared copies, blind line crops, the page ledger and a lock digest. `verify` rebuilds every byte. Inference receives only the blind crop manifest. |

## Counts, reported separately for each arm

All denominators include every reference word and page, including
pages the Reader path could not prepare.

1. **Words exact and in position.** One-to-one assignment at IoU ≥ 0.5
   independent of text, as in the earlier page studies.
2. **Complete pages.** Every line and word present, ordered and exact.
3. **Silent numeric errors.** Every numeric word is its own field in
   the [pilot ledger](../docs/PILOT-SCORING.md). Report silent pages
   and fields, and the cause counts for lost or gained zeroes, script
   changes, changed digit sequences and boundary changes.
4. **Referrals.** The offline harness produces no caller-visible
   notice, so every observed page is `auto` and the referral count is
   zero by construction. Pages the Reader path withholds, at
   preparation or content validation, are reported as withheld. They
   receive no credit and no coverage. They are never counted as referrals.

Also report the paired change from `png` to `jpeg` in word, line, page
and digit outcomes, each as gained and lost, every count by layout
family, and exact words separately for `lexicon`, `new` and `numeric`
reference words. A low score on `new` words cannot be attributed to layout.

## Amendment before staging · 19 December 2026

The wording overlap was measured while building the generator, before
any page was staged or read. The content row, the per-label count and
the matching limit were added then. The independent code review found
that the content row forbade the label colons the generator prints.
The row now states the token rule exactly. No page changed.

## Stop condition

One staged panel, one read of the blind crops on one reserved L40S, one
aggregate report and one independent review. No rerun, no second
quality setting and no layout change after the lock. Follow-up ideas go
to a separate request. The proposed 500-page release set stays sealed.

## Known limits

Invented pages with pinned fonts and clean rasters. The lexicon label
covers the original word lists only. The later supplement strings were
not compared. One JPEG setting. No rotation, noise or scanning.
Fitted line scores and content validation need the separate
calibration step. The raw reading is reported first.
