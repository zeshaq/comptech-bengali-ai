# Pages 110 protocol · a blur measure that does not depend on stroke weight

Written on 19 December 2026 before any page of this panel was rendered
or read. This is a development measurement. It cannot qualify a model
or a review rule and is not the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 109](PAGES109.md) fixed a sharpness measure that referred
clearly blurred pages but split the pages at the blur knee by weight:
it referred all 24 bold pages at 0.9 pixel and none of the 24 regular
ones, and caught three of 15 pages with a numeric error. Does a
measure that gives bold and regular type the same value at the same
blur, fixed in advance, refer the pages with a numeric error near the
knee on new pages and new blur strengths, and what does it cost in
referred pages without one?

## What the earlier pages showed, in sample

The 1,056 page observations of Pages 107, 108 and 109 were reused as
development data after their readings were known. None of these
figures is evidence.

* The old measure divides the steepest step by the crop's median minus
  its first percentile. Under blur the first percentile of a
  regular-weight crop is much lighter than that of a bold one, about
  60 against about 20 at 1.0 pixel, so regular type scored as sharper.
* The damage is not ordered by stroke weight. At 1.0 pixel in Pages
  108 a numeric error appeared on 12 of 12 serif regular pages, 8 of
  12 serif bold, 7 of 12 sans bold and none of 12 sans regular. Sans
  and serif regular have almost the same stroke width. No measure of
  stroke width can order these, so this study does not try to predict
  damage page by page. It tests a blur estimate that ignores weight.
* Nine candidate measures were compared in all. The one kept gave
  ranges that do not overlap between any two blur strengths 0.1 pixel
  apart from 0.4 to 1.0, with bold and regular pages inside the same
  range.

## Rules, fixed before this panel

The rules see only the line crops that Reader prepares. They never see
the reference, the reading, a score or the arm.

1. For one line crop, take the absolute difference between each pixel
   and its right-hand neighbour, and between each pixel and the one
   below. Let `g` be the larger of the two 99.9th percentiles. Let
   `span` be the crop's median grey level minus its darkest pixel. The
   crop's steepness is the whole number `1000 × g ÷ span`, rounded
   down. A span of zero is scored as one.
2. A page's steepness is the median of its line crops.
3. `tight`: refer the whole page when its steepness is below 493.
4. `wide`: refer the whole page when its steepness is below 565.
5. `old`: the Pages 109 rule unchanged, sharpness below 503, as the
   comparison on the same pages.

In sample the page steepness ran from 591 to 620.5 at 0.7 pixel, from
516.5 to 540 at 0.8 and from 437 to 470 at 0.9. Each threshold is the
midpoint of the gap on either side of the 0.8-pixel pages. The Pages
107 and 109 `scan` arms, which have a 0.8-pixel blur under noise and
compression, ran from 468 to 533.5. In sample `tight` referred 222 of
238 pages with a numeric error and 163 of 818 without one. `wide`
referred 233 and 247. `old` referred 209 and 103. Five of the 238 were
one page with a split identifier that fails in every sharp arm.

A page with no crop is not referred by any rule. A page withheld at
content validation counts as a page with a numeric error in the
outcome and ranking counts.

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader, model | Unchanged from [Pages 104](PAGES104-PROTOCOL.md): the same pinned Reader revision and the frozen `syllable-27` scratch reader. |
| Pages | 48 new pages. The four Pages 104 layout families and typeface grid with new draws of words, numbers and positions from a new seed. Each numeric token has one digit script and no letters. |
| Blur arms | `blur065`, `blur075`, `blur085`, `blur095` and `blur105`, Gaussian blurs of radius 0.65, 0.75, 0.85, 0.95 and 1.05 pixels stored without loss. None of these radii was used to choose a rule. Two of them sit on a threshold by design. |
| Scan arms | `scan08` is the earlier `scan` recipe: ink 96 and paper 224, a 0.8-pixel blur, uniform noise of ±16 and JPEG at quality 60. `scan06` is the same with a 0.6-pixel blur, which no earlier study read. |
| Other arms | `png`, the original. `jpeg48` and `noise` as in the [Pages 107 protocol](PAGES107-PROTOCOL.md). New noise seeds throughout. |
| Freeze | The stage records each crop's two measures and each page's three referrals in the locked page ledger before any reading. One read of the blind crops from all ten arms. |

## Reading the result, fixed in advance

A rule is worth carrying to a further test only if, on this panel, it
does both of these.

1. It refers no page in `png`, `jpeg48`, `noise` or `blur065`.
2. It refers at least nine in ten of the pages with a numeric error in
   `blur085`, `blur095`, `blur105` and `scan08` taken together.

Meeting both is a reason for a further test and nothing more. The
report states for each rule whether it met each line, with the counts.

## Counts, reported separately for each arm

1. Page steepness and page sharpness: lowest, median and highest, and
   pages referred by each rule.
2. Under no rule and under each rule: pages with a silent numeric
   error and complete pages with no referral, from the
   [pilot ledger](../docs/PILOT-SCORING.md) with a page-wide notice.
3. For each rule the four page outcomes: referred with a numeric
   error, referred without one, not referred with one, not referred
   without one. Also the complete pages on each side.
4. For each of the four type styles: pages, pages with a numeric
   error, complete pages and pages referred by each rule.
5. Within each arm and over all 480 page observations, the
   probability that a page with a numeric error has a lower measure
   than a page without one, for both measures.
6. The Pages 104 counts for every arm under no rule: words exact and
   in position, complete pages and numeric words exact.

## Stop condition

One staged panel, one read on one reserved L40S, one aggregate report
and one independent review. No rerun and no change of rule, threshold
or level after the lock. Follow-up ideas go to a separate request. The
proposed 500-page release set stays sealed.

## Known limits

The measure estimates blur. It cannot tell a typeface that survives a
given blur from one that does not, so near the knee it will refer
pages that were read correctly. Its units belong to this panel's page
size, to crops as Reader prepares them and to Gaussian blur of clean
renderings. A threshold in these units will not transfer to scans.
Most arms sit near the knee by design, so the referral rate says
nothing about real review load. A referral here is a computed label.
No caller saw a notice. Easy single-script numbers. One read.
