# W117 protocol · does the wide blur rule refer the real-scan pages that carry a numeric error?

Written on 20 December 2026 before the measure was run on any
real-scan page. This is a development measurement. It cannot qualify
a model or a review rule and is not the proposed
[pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 110](PAGES110.md) fixed a blur measure — page steepness — and
a `wide` referral rule on it: refer the whole page when its steepness
is below 565. On 48 generated pages the rule referred every page with
a numeric error and no page in the four sharp arms, and it also
referred 146 of 424 pages without a numeric error. Pages 110 warned
that its threshold "will not transfer to scans", because the measure's
units belong to that panel's page size, to crops as Reader prepares
them and to Gaussian blur of clean renderings. [Real 114](REAL114.md)
read 693 real scanned book pages and left this as an open question:
do the pages a blur measure calls soft carry the numeric errors?

Does the `wide` rule, unchanged, refer the real-scan pages that carry
a numeric error, at an acceptable false-referral cost?

## What was looked at before writing this

The Pages 110 report and protocol (the steepness measure, the 565
threshold, the two lines, and the warning that the threshold will not
transfer to scans); the Real 114 report and protocol (the 693 scored
pages, the scan-service segmenter, the set-aside rule, the text
scorer, and the open question about the pages a blur measure calls
soft); [Prep 115](PREP115.md) (the pinned Reader's page preparation
fails on 43.8% of real scans, so the scan-service segmenter stays).
Real 114's locked test stage — the stage its report lists under test
lock `a461ee0471cea64aeaec25d6a92169c4668505a6fec81dfd39a5ad37fe8f156f`
— holds the segmenter's line crops and the frozen reader's stored
readings, and its score file holds the per-book counts. No measure was
run for this protocol and no test page was read again.

## The measure and the threshold, unchanged from Pages 110

The rule sees only the line crops. It never sees the reference, the
reading, a score or which pages carry an error.

1. For one line crop, take the absolute difference between each pixel
   and its right-hand neighbour, and between each pixel and the one
   below it. Let `g` be the larger of the two 99.9th percentiles. Let
   `span` be the crop's median grey level minus its darkest pixel. The
   crop's steepness is the whole number `1000 × g ÷ span`, rounded
   down. A span of zero is scored as one.
2. A page's steepness is the median of its line crops.
3. `wide`: refer the whole page when its steepness is below 565.

The formula and the threshold are Pages 110's, unchanged. A page with
no kept crop is not referred.

The line crops are the scan-service segmenter's kept bands from Real
114's locked test stage — the crops the frozen reader actually saw on
these pages. Real 114 segmented with the segmenter because the pinned
Reader's page preparation fails on 43.8% of real scans (Prep 115), so
"crops as Reader prepares them", which the threshold was calibrated
on, do not exist for most of these pages. The segmenter's bands are
the faithful substitute, and this study tests whether the
generated-page threshold tracks real-scan numeric errors anyway.

## The panel

The panel is Real 114's 693 scored test pages. The 329 pages Real 114
set aside — 286 by line count, 40 by width, 3 by both — are outside
this panel, counted and reported, not scored, exactly as in Real 114.

A page carries a numeric error when the frozen `syllable-27` reader's
Real 114 reading of it is not sound under the Real 114 text scorer:
the reading does not reproduce every numeric token of the page's
transcript exactly, or it adds a numeric token of its own. These
labels come from Real 114's stored `syllable-27` observations and the
Real 114 scorer against the transcripts. No page is read again and no
model runs: the steepness measure is a pixel statistic on the stored
crops, and the labels are already scored.

The measure is fixed before the referral is read against the labels.
Every page's steepness, and every page's referral under the unchanged
565 threshold, are computed on the crops and locked — a measure lock
over the crop manifest, the page ledger and the per-page steepness and
referral — before the referral is compared against the numeric-error
labels. The threshold is not fitted to the labels; it is Pages 110's.
The lock and the stop condition below keep the measure from changing
after the comparison.

## What a referral means on a real scan

On a generated page a referral means "controlled Gaussian blur has
softened this page below the threshold, so the reader is likely to err
on it". On a real scan the blur is the scanner's — optics, deskew,
noise, compression — over an unfamiliar typeface, and the crops are
the segmenter's bands, not Reader's. The measure's units belong to
Pages 110's page size, its Reader-prepared crops and its Gaussian
blur of clean renderings; none of those holds here. A referral on a
real scan therefore means only "this page's steepness, measured on
segmenter crops, falls below the generated-page threshold". It need
not mean the page is damaged, and it need not mean the reader errs on
it. This study does not assume the threshold transfers; it measures
whether it does.

## The lines, fixed in advance

The `wide` rule is worth carrying to a further test only if, on this
panel, it does both of these.

1. **Coverage.** It refers at least nine in ten of the scored pages
   that carry a numeric error — Pages 110's coverage line, unchanged.
2. **False-referral cost.** It refers no more of the scored pages
   that carry no numeric error than Pages 110's own `wide` rule
   referred on its full panel: 146 of 424, about 34%. Pages 110
   bounded false referrals structurally, by requiring none on its four
   sharp arms; real scans have no sharp arm — every page carries
   scanner optics and an unfamiliar typeface — so the bound is the
   false-referral rate Pages 110's `wide` rule itself produced. A rule
   worth carrying meets coverage without exceeding that rate.

Meeting both is a reason for a further test and nothing more. The
report states, for the rule, whether it met each line, with the
counts. If coverage holds but the false-referral cost does not, the
report says the threshold does not transfer and no referral rule is
proposed from it.

## Counts, reported

1. Page steepness: lowest, median and highest, and the pages referred
   by the `wide` rule.
2. The rule's four page outcomes: referred with a numeric error,
   referred without one, not referred with one and not referred
   without one; and the complete pages among those referred without
   one.
3. The two lines with their counts.
4. The steepness of the pages with and without a numeric error, and
   the probability that a page with a numeric error has a lower
   steepness than a page without one — Pages 110's ranking check, on
   real scans.
5. The same counts per book, so one book cannot carry the result.

## Stop condition

One protocol, one measure lock, one report and one independent review.
No re-read — Real 114's readings are reused, not repeated — no refit,
and no change of rule, threshold, crops or lines after the measure
lock. Follow-up ideas go to a separate request. The proposed 500-page
release set stays sealed.

## Known limits

* Pages 110 warned that this threshold will not transfer to scans.
  This study tests that warning on real scans; it does not assume the
  warning holds or fails.
* The books' typefaces are not the reader's training typefaces, so a
  failure here cannot separate real-scan optics from typeface
  transfer. The owner's scan-and-photo package would separate them.
* The numeric-error labels are the frozen reader's alone. A referral
  rule aimed at another reader would need its own labels.
* Real scans carry few error-free pages — the frozen reader read 61%
  of their numeric tokens — so the coverage line is easy to meet and
  the false-referral line is measured on a small population. The two
  lines together are the test.
* The segmenter's bands are not Reader's crops, so the measure is in
  yet other units than Pages 110's. The study reports the steepness
  distribution rather than assuming a threshold.
* Text-only scoring cannot see a word read in the wrong place, and the
  transcripts' spacing around punctuation was not verified against the
  printed page.