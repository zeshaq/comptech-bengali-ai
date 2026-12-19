# Real 114 protocol · do the blur fits read real scans no worse than their controls

Written on 19 December 2026 before any test page of this study was
segmented or read. The 39 test books were unread and unsegmented
when every choice below was fixed. This is a research measurement.
It cannot qualify a model and is not the proposed
[pilot test](../docs/ACCEPTANCE.md).

## Question

[Sharp 113](SHARP113.md) met all three of its lines, and the blur
recipe is worth a test on real scans. On real scanned book pages
with known text, do the six blur fits read no worse than their six
controls, and how far is every fit from the text?

A quick in-sample score on six development books hinted that the
blur fits read slightly fewer words and numbers than their controls
on these scans. The question is fixed in advance against that hint:
if the blur fits are worse here, the frozen reader stays.

## What was looked at before writing this

The six development books and everything measured on them: the
development crops, one read of them by all thirteen models, an
unreviewed quick score, a punctuation census and two probes of page
preparation on 24 development pages. No test page was read,
segmented or looked at.

The development books already showed, in-sample: on the 137
development pages the frozen reader read 50.9% of the 36,251 raw
whitespace tokens; the six controls read 49.3% to 51.5% and the six
blur fits 47.9% to 49.6%. Four single-column books read 70% to 83%,
the two-column book 32% and a book scanned at about 725 pixels
across 15%. Of 528 tokens with a digit the controls read 290 to 313
and the blur fits 259 to 280. These come from a quick score whose
scorer was written in minutes and never reviewed, and whose token
counts mixed marks with words; they are context for the question,
not a result of this protocol.

## Data and split, fixed before any reading

The data is the transcribed scan set listed in the
[README](../README.md#datasets-and-licences): scanned pages from
printed Bangla books under CC BY 4.0, each page with a
line-by-line transcript. Seven of the 1,166 transcripts are empty
files; 1,159 pages are usable, in 45 books.

The split is by book and was fixed before any page was read: a book
is development when the first byte of the SHA-256 of its folder name
is below 32, otherwise test. That gives six development books with
137 pages and 39 test books with 1,022 pages. The test books stay
unread and unsegmented until this protocol is committed and the
test inputs are staged, locked and verified.

The books' typefaces are not the reader's training typefaces, so
this test measures typeface transfer as well as blur. That is part
of the question: a fit must hold on text it did not train on.

## Segmenter and set-aside rule

The pinned Reader line finder fails on these scans: on 24
development pages it prepared 12 without error, 11 hit
`model_input_size` and one hit `too_many_lines`, and several of the
12 merged printed lines. This study therefore segments with the
scan-service segmenter: `scan-service/app/segment.py` at SHA-256
`5ee06b3d70979e39920384434f793078056d0799b6d761c4f5180dabe2e6e74b`
(`segment_lines` and `deskew_full`). Each line crop is the clamped
box cut from the deskewed page, kept when its width is 4 to 2,048
and its height 4 to 256 pixels, written as a grayscale PNG at
compression 6 and named by its SHA-256; identical crops are stored
once. On the same 24 pages the segmenter matched the transcript's
line count within one on 14; the misses were mostly one
two-column book, where one band spans both columns and the
transcript runs column by column.

A rule, computed without any model, sets a page aside before any
read: a page is set aside when its transcript has more lines than
1.3 times the number of segmented bands, or the page is narrower
than 1,000 pixels. Bands here are the kept bands: the segmenter's
lines whose crop passes the size rule above; a fragment the size
rule drops is counted as skipped and is not a band. Pages set aside
are counted and reported, not scored. The rule removes multi-column
pages and very low resolution pages without consulting any model or
reading.

## Models

Thirteen reads of the same blind crops: the frozen `syllable-27`
through its unchanged observer, and the twelve fits through the
same observer code pointed at a listed fit — `control` and `blur`
for seeds 1217, 1218 and 1219, the Blur 111 fits used as they are,
and seeds 1220, 1221 and 1222, the Sharp 113 fits. The twelve are
the fits listed by SHA-256 in the model lock
`$LAB/sharp113/models.lock`, SHA-256
`81e1228c2d0ada6a851321d8961a9c5e086c03b77a61fbb846d1f94837592bfe`,
fixed before Sharp 113 read its panel. No fit is chosen or refitted
by any result of this study.

## Scoring

Text only. Real scans have no ground-truth word boxes, so nothing
is scored by position. The scorer is `eval/real114_text.py`: each
page's transcript and reading are tokenised with its `tokens`, mark
runs become separate tokens, and `page` counts words, numbers and
marks read, unmatched reading tokens, characters matched and
`numbers_sound`. The census on the development transcripts found
5,865 mark tokens of 41,323 (14.2%), so a reading that drops or
attaches a danda moves mark counts, not word counts. Every number
in the report comes from a score file and is checked by a script
before the report is committed.

## Reading the result, fixed in advance

Pages set aside are excluded from every count below and are
reported with the rule that set them aside. The test crops are
staged, locked by a digest over the split, the manifest and the
page ledger, and verified from that lock before any read; each
model reads the locked set once.

Each blur fit is compared with the control fit of its own seed on
words read, numbers read and characters matched, and the three
comparisons are summed over the six seeds.

1. **The line.** Summed over the six seeds, the blur fits read no
   fewer words, no fewer numbers and no fewer matched characters
   than the controls. The question is "no worse", so the deficit is
   zero on all three metrics; no result-based margin exists and
   none is claimed. Per-seed counts are reported next to the sums
   so a tie or a near-tie is visible.
2. **Distance.** How far every model is from the text is reported
   as characters matched over characters for all thirteen models,
   with words, numbers and marks read per book and in total.

If the line holds, that is a reason for the phase 4 decision to
weigh replacing the frozen reader and nothing more. If it fails,
the frozen reader stays and the report says which metric fell and
by how much. No fit from this study is released or proposed to
Reader.

Whether any gain appears on the pages a blur measure calls soft is
not a line of this protocol; answering it needs a blur measure
applied to real scans, which is a later question of its own.

## Counts, reported for every model

1. Pages scored and pages set aside, with the count for each rule.
2. Words, numbers and marks; words read, numbers read and marks
   read; extra words, numbers and marks; characters and characters
   matched; `numbers_sound`; by book and in total.
3. For each blur fit against its control, per seed and summed: the
   three line metrics with their deficits.
4. The line with its counts for every seed and for the sum.

## Stop condition

One protocol, one locked test input, one read per model, one report
and one independent review. No re-read, no refit, no change of rule
or line after the test inputs are locked. The development crops
were read once already; their score is in-sample context and is
never recomputed as a result.

## Known limits

The books' typefaces are not the training typefaces, so a failure
here cannot say whether a fit is worse under blur or merely worse
on unfamiliar type. Text-only scoring cannot see a word read in the
wrong place. Set-aside pages — multi-column and narrow — are
outside the result. The transcripts are the dataset's own and their
spacing around punctuation was not verified against the printed
page. The development hint is one read by an unreviewed scorer on
six books the fits also trained around. The owner's own printed
captures carry personal details and no transcripts and are not part
of this study.