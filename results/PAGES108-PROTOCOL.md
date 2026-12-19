# Pages 108 protocol · how much blur the printed reader tolerates

Written on 19 December 2026 before any capture of this panel was
rendered or read. This is a development comparison. It cannot qualify
a model and is not the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

In [Pages 107](PAGES107.md) a Gaussian blur of 1.2 pixels was the one
capture fault that broke reading, and a blur of 0.8 inside the scan arm
did much less harm. On the same pages, at what blur do words and
numbers start to fail, and does it depend on type size and typeface?

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader, model | Unchanged from [Pages 104](PAGES104-PROTOCOL.md): the same pinned Reader revision and the frozen `syllable-27` scratch reader. |
| Pages | The 48 Pages 104 designs and rasters, unchanged. |
| Arms | `png`, the original, and six Gaussian blurs of it stored without loss: `blur04`, `blur06`, `blur08`, `blur10`, `blur12` and `blur16`, with radius 0.4, 0.6, 0.8, 1.0, 1.2 and 1.6 pixels. Nothing else is changed. |
| Levels | Chosen once, before any capture was rendered. Not adjusted after staging. |
| Type size | Each reference word is set at 26 to 40 pixels. Bands of 26 to 29, 30 to 33 and 34 to 40 are fixed here. |
| Freeze | As before. A new stage, a new lock and one read of the blind crops from all seven arms. |

## Counts, reported separately for each arm

All denominators include every reference word and page.

1. Lines found by Reader at the stage, before any reading.
2. Words exact and in position, complete pages, exact numeric words,
   words not located and extra words emitted.
3. Silent numeric errors by cause, referrals fixed at zero and
   withheld pages, from the [pilot ledger](../docs/PILOT-SCORING.md).
4. Exact words by type size band and by typeface and weight.
5. The paired change from `png` in word, page and digit outcomes.

The `png` arm repeats the Pages 104 original and `blur12` repeats the
Pages 107 `blur` arm. Their counts must match those reports.

## Stop condition

One staged panel, one read on one reserved L40S, one aggregate report
and one independent review. No rerun and no change of level after the
lock. Follow-up ideas go to a separate request. The proposed 500-page
release set stays sealed.

## Known limits

A Gaussian blur of a clean rendering stands in for defocus, motion and
low resolution together. It is none of them. Radius in pixels has
meaning only at this panel's type sizes and page size. The size bands
are confounded with layout, because the dense layout has the smallest
type. Easy single-script numbers. The pages have been read before in
other captures. No model, threshold or rule was changed in response.
The offline harness produces no caller-visible notice.
