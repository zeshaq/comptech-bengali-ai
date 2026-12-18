# Pages 109 protocol · referring blurred pages by a sharpness measure

Written on 19 December 2026 before any page of this panel was rendered
or read. This is a development measurement. It cannot qualify a model
or a review rule and is not the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 108](PAGES108.md) found a knee between 0.8 and 1.0 pixel of
blur, where numbers start to fail silently while Reader still finds
every line and validates every page. Can a sharpness measure on the
line crops, fixed in advance, refer the pages past that knee on new
pages and new blur strengths, without referring sharp pages that are
merely compressed, noisy or low in contrast?

## Rule, fixed before this panel

The rule sees only the line crops that Reader prepares. It never sees
the reference, the reading, a score or the arm.

1. For one line crop, take the absolute difference between each pixel
   and its right-hand neighbour. Let `g` be the 99.9th percentile of
   those differences. Let `span` be the median grey level of the crop
   minus its first percentile. The crop's sharpness is the whole
   number `1000 × g ÷ span`, rounded down.
2. A page's sharpness is the median of its line crops.
3. Refer the whole page when its sharpness is below 503.

The measure and the threshold were chosen on the Pages 107 and 108
crops after their readings were known. There the page sharpness ran
from 504 to 629 at 0.8 pixel and from 401 to 502 at 1.0 pixel, from
911 to 960 on the originals, and from 544 to 688 on the Pages 107
`scan` arm, which has a 0.8-pixel blur. A first measure without the
division by `span` put that arm with the 1.0-pixel pages and was
dropped. Two measures were tried in all. Those figures are in sample
and are not evidence.

Two edge cases, stated before staging after the independent code
review asked. A crop whose `span` is zero is scored with a span of one,
so a crop with no edge has sharpness zero and is referred. A page
withheld at content validation counts as a page with a numeric error
in the outcome and ranking counts, in line with the pilot ledger's rule
of no credit.

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader, model | Unchanged from [Pages 104](PAGES104-PROTOCOL.md): the same pinned Reader revision and the frozen `syllable-27` scratch reader. |
| Pages | 48 new pages. The four Pages 104 layout families and typeface grid with new draws of words, numbers and positions from a new seed. Each numeric token has one digit script and no letters, as in Pages 104. |
| Blur arms | `blur05`, `blur07`, `blur09`, `blur11` and `blur13`, Gaussian blurs of radius 0.5, 0.7, 0.9, 1.1 and 1.3 pixels stored without loss. None of these radii was used to choose the rule. |
| Other arms | `png`, the original. `jpeg48`, `noise` and `scan` exactly as in the [Pages 107 protocol](PAGES107-PROTOCOL.md), with a new noise seed. |
| Freeze | The stage records each crop's sharpness and each page's referral in the locked page ledger before any reading. One read of the blind crops from all nine arms. |

## Counts, reported separately for each arm

1. Page sharpness: lowest, median and highest, and pages referred.
2. Under no rule and under the rule: pages with a silent numeric
   error, complete pages with no referral, from the
   [pilot ledger](../docs/PILOT-SCORING.md) with a page-wide notice.
3. The four page outcomes: referred with a numeric error, referred
   without one, not referred with one, not referred without one. Also
   referred pages that were complete.
4. Over all 432 page observations, the probability that a page with a
   numeric error has lower sharpness than a page without one.
5. The Pages 104 counts for every arm under no rule: words exact and
   in position, complete pages and numeric words exact.

## Stop condition

One staged panel, one read on one reserved L40S, one aggregate report
and one independent review. No rerun and no change of rule, threshold
or level after the lock. Follow-up ideas go to a separate request. The
proposed 500-page release set stays sealed.

## Known limits

The measure is tuned to this panel's type sizes, page size and
typefaces, and to Gaussian blur of clean renderings. A threshold in
these units will not transfer to scans. Half the arms sit near the
knee by design, so the referral rate here says nothing about real
review load. A referral here is a computed label. No caller saw a
notice. Easy single-script numbers. One read.
