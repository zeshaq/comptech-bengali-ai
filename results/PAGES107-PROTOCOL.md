# Pages 107 protocol · harder captures of the Pages 104 pages

Written on 19 December 2026 before any capture was rendered or read.
This is a development comparison. It cannot qualify a model and is not
the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 104](PAGES104.md) read 99.58% of words and every number exactly
from clean originals, and a JPEG copy at quality 78 cost one word. On
the same pages, how many words and numbers stay exact and in position
when the capture has weak contrast, pixel noise, blur or stronger
compression, each applied alone and then together?

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader, model | Unchanged from [Pages 104](PAGES104-PROTOCOL.md): the same pinned Reader revision with its own contrast stretch and line finding, and the frozen `syllable-27` scratch reader. |
| Pages | The 48 Pages 104 designs and rasters, unchanged. Each numeric token has one digit script and no letters. |
| `png` | The lossless original. The control arm. |
| `jpeg48` | An upright baseline JPEG of the original at quality 48. |
| `contrast` | A linear map of the original to ink 96 on paper 224, stored without loss. |
| `noise` | Nearly uniform noise of at most 24 grey levels either way on every pixel of the original, clipped to the valid range, stored without loss. Seeded by page. |
| `blur` | A Gaussian blur of radius 1.2 pixels on the original, stored without loss. |
| `scan` | The contrast map, then a blur of radius 0.8, then noise of at most 16 levels, then a JPEG at quality 60. |
| Levels | Chosen once, before any capture was rendered. Not adjusted after staging, whatever Reader's line finding makes of them. |
| Freeze | As before. A new stage, a new lock and one read of the blind crops from all six arms. |

## Counts, reported separately for each arm

All denominators include every reference word and page, including
pages the Reader path could not prepare or validate.

1. Lines found by Reader at the stage: lines covered, missed, split
   and merged, and pages it could not prepare. This is measured before
   any reading.
2. Words exact and in position, complete pages, and exact words
   separately for `lexicon`, `new` and `numeric` reference words.
3. Silent numeric errors by cause, referrals fixed at zero and withheld
   pages, from the [pilot ledger](../docs/PILOT-SCORING.md).
4. The paired change from `png` in word, line, page and digit outcomes,
   each as gained and lost, for every other arm and by layout.
5. How far each capture differs from the original in changed pixels
   and mean absolute difference.

The `png` arm repeats the Pages 104 original. Its counts must match
that report. A difference would show that the read is not repeatable.

## Stop condition

One staged panel, one read on one reserved L40S, one aggregate report
and one independent review. No rerun and no change of level after the
lock. Follow-up ideas go to a separate request. The proposed 500-page
release set stays sealed.

## Known limits

Synthetic degradations of clean renderings in pinned typefaces. They
are not scans or photographs. One level per degradation, so no result
here locates a threshold. Reader stretches contrast before line
finding, so the `contrast` arm mostly tests rounding. The pages have
been read before as originals and as a JPEG at quality 78. No model,
threshold or rule was changed in response. Numbers are the easy
single-script kind. The harder tokens of [Pages 105](PAGES105.md) are
not combined with these captures. The offline harness produces no
caller-visible notice, so referrals say nothing about review volume.
