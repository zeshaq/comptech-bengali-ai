# Pages 110 · a blur measure that does not depend on stroke weight

**Keep the current models and routes. Carry the `wide` rule to a
further test. It is not ready to adopt.** On 48 new pages a blur
measure fixed in advance, with a threshold set between the 0.7 and
0.8-pixel development pages, referred all 56 pages that had a numeric
error and no page in the four sharp arms. It also referred 146 of 424
pages without a numeric error, 98 of them complete. A tighter
threshold caught every numeric error under plain blur but one of five
under a noisy, compressed scan. The Pages 109 rule caught 31 of the 54
numeric-error pages near the knee.

The [protocol](PAGES110-PROTOCOL.md) fixed the measure, both
thresholds and the two lines for reading the result from the Pages 107
to 109 crops before this panel was rendered. Each page's referrals
were locked in the stage before the single read on 19 December 2026.
Nothing was rerun.

## Result against the two lines fixed in advance

| Rule | Line 1: pages referred in `png`, `jpeg48`, `noise` and `blur065` | Line 2: pages with a numeric error referred in `blur085`, `blur095`, `blur105` and `scan08` | Met both |
| --- | --- | --- | --- |
| `old`, Pages 109 sharpness below 503 | 0 of 192 | 31 of 54 | No |
| `tight`, steepness below 493 | 0 of 192 | 50 of 54 | Yes |
| `wide`, steepness below 565 | 0 of 192 | 54 of 54 | Yes |

Line 2 asked for at least nine in ten. `tight` passed it on the blur
arms alone. In `scan08` it referred one of five pages with a numeric
error, so it does not hold under noise and compression.

## Pages referred

Each rule's cell gives pages referred, then how many of those had a
numeric error.

| Arm | Page steepness, lowest, median, highest | Pages with a numeric error | `old` | `tight` | `wide` |
| --- | --- | --- | --- | --- | --- |
| `png`, the original | 1000, 1000, 1000 | 0 | 0, 0 | 0, 0 | 0, 0 |
| `blur065` | 640.5, 657.25, 663 | 0 | 0, 0 | 0, 0 | 0, 0 |
| `blur075` | 553.5, 576, 581 | 2 | 0, 0 | 0, 0 | 10, 2 |
| `blur085` | 473, 492.5, 502 | 6 | 15, 0 | 24, 6 | 48, 6 |
| `blur095` | 398.5, 424, 440 | 18 | 25, 6 | 48, 18 | 48, 18 |
| `blur105` | 341.5, 368.25, 381 | 25 | 48, 25 | 48, 25 | 48, 25 |
| `jpeg48` | 990, 1000, 1000 | 0 | 0, 0 | 0, 0 | 0, 0 |
| `noise` | 980, 1007, 1009 | 0 | 0, 0 | 0, 0 | 0, 0 |
| `scan06` | 582, 611.75, 659 | 0 | 0, 0 | 0, 0 | 0, 0 |
| `scan08` | 475, 497, 532 | 5 | 0, 0 | 19, 1 | 48, 5 |

Over all 480 page observations, 56 had a numeric error. A complete
page has none, so the complete pages below are among those referred
without one.

| Rule | Referred with a numeric error | Not referred with one | Referred without one | of those complete | Not referred without one |
| --- | --- | --- | --- | --- | --- |
| None | 0 | 56 | 0 | 0 | 424 |
| `old` | 31 | 25 | 57 | 42 | 367 |
| `tight` | 50 | 6 | 89 | 64 | 335 |
| `wide` | 56 | 0 | 146 | 98 | 278 |

## Silent numeric errors and complete pages

| Arm | Pages with a silent numeric error: none, `old`, `tight`, `wide` | Complete pages with no referral: none, `old`, `tight`, `wide` |
| --- | --- | --- |
| `png`, the original | 0, 0, 0, 0 | 41, 41, 41, 41 |
| `blur065` | 0, 0, 0, 0 | 34, 34, 34, 34 |
| `blur075` | 2, 2, 2, 0 | 33, 33, 33, 27 |
| `blur085` | 6, 6, 0, 0 | 31, 19, 18, 0 |
| `blur095` | 18, 12, 0, 0 | 21, 6, 0, 0 |
| `blur105` | 25, 0, 0, 0 | 15, 0, 0, 0 |
| `jpeg48` | 0, 0, 0, 0 | 38, 38, 38, 38 |
| `noise` | 0, 0, 0, 0 | 40, 40, 40, 40 |
| `scan06` | 0, 0, 0, 0 | 30, 30, 30, 30 |
| `scan08` | 5, 5, 4, 0 | 25, 25, 10, 0 |

Resampling pages gives 95% intervals for silent pages under no rule of
4.17–22.92% at 0.85 pixel, 22.92–52.08% at 0.95 pixel and 2.08–20.83%
in `scan08`. Under `tight` the `scan08` interval is 2.08–16.67%.

## Reading under no rule

The last two columns give, within an arm, the probability that a page
with a numeric error has a lower measure than a page without one.

| Arm | Words exact and in position | Complete pages | Numeric words exact | Page sharpness (Pages 109), lowest, median, highest | Steepness ranks an error page lower | Sharpness ranks an error page lower |
| --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 1,921 of 1,929 (99.59%) | 41 of 48 | 408 of 408 | 911, 942, 964 | – | – |
| `blur065` | 1,911 of 1,929 (99.07%) | 34 of 48 | 408 of 408 | 602, 659, 723.5 | – | – |
| `blur075` | 1,908 of 1,929 (98.91%) | 33 of 48 | 406 of 408 | 534, 593, 662.5 | 1.00 | 0.11 |
| `blur085` | 1,902 of 1,929 (98.60%) | 31 of 48 | 401 of 408 | 478, 531.5, 596.5 | 0.91 | 0.24 |
| `blur095` | 1,881 of 1,929 (97.51%) | 21 of 48 | 381 of 408 | 428, 479, 533.5 | 0.77 | 0.43 |
| `blur105` | 1,838 of 1,929 (95.28%) | 15 of 48 | 359 of 408 | 381, 436.25, 478 | 0.69 | 0.45 |
| `jpeg48` | 1,916 of 1,929 (99.33%) | 38 of 48 | 408 of 408 | 899.5, 937, 958 | – | – |
| `noise` | 1,920 of 1,929 (99.53%) | 40 of 48 | 408 of 408 | 926, 952, 970 | – | – |
| `scan06` | 1,901 of 1,929 (98.55%) | 30 of 48 | 408 of 408 | 665, 742.5, 814.5 | – | – |
| `scan08` | 1,880 of 1,929 (97.46%) | 25 of 48 | 401 of 408 | 547, 625.75, 688 | 0.44 | 0.17 |

Pooled over all 480 observations the probability is 0.92 for steepness
and 0.85 for sharpness. Reader found all 540 lines in every arm and
missed or added none. No page was withheld. Content validation
accepted all 480 page observations and changed no count.

## Type styles near the knee

Each cell gives pages with a numeric error, then pages referred by
`old`, `tight` and `wide`, out of 12 pages.

| Arm | Sans regular | Sans bold | Serif regular | Serif bold |
| --- | --- | --- | --- | --- |
| `blur075` | 0; 0, 0, 0 | 0; 0, 0, 0 | 2; 0, 0, 9 | 0; 0, 0, 1 |
| `blur085` | 0; 0, 4, 12 | 0; 12, 0, 12 | 6; 0, 12, 12 | 0; 3, 8, 12 |
| `blur095` | 0; 1, 12, 12 | 4; 12, 12, 12 | 12; 0, 12, 12 | 2; 12, 12, 12 |
| `blur105` | 1; 12, 12, 12 | 6; 12, 12, 12 | 12; 12, 12, 12 | 6; 12, 12, 12 |
| `scan08` | 1; 0, 1, 12 | 0; 0, 8, 12 | 4; 0, 3, 12 | 0; 0, 7, 12 |

In the other five arms no page had a numeric error and no rule
referred a page. Complete pages out of 12, under no rule:

| Arm | Sans regular | Sans bold | Serif regular | Serif bold |
| --- | --- | --- | --- | --- |
| `png`, the original | 8 | 10 | 12 | 11 |
| `blur065` | 7 | 10 | 7 | 10 |
| `blur075` | 7 | 9 | 7 | 10 |
| `blur085` | 7 | 9 | 5 | 10 |
| `blur095` | 7 | 6 | 0 | 8 |
| `blur105` | 6 | 5 | 0 | 4 |
| `jpeg48` | 8 | 10 | 9 | 11 |
| `noise` | 8 | 10 | 11 | 11 |
| `scan06` | 6 | 9 | 7 | 8 |
| `scan08` | 6 | 8 | 4 | 7 |

## What this shows

* **The damage follows the typeface, as the development pages
  suggested.** Serif regular failed first: two pages at 0.75 pixel, six
  at 0.85 and all 12 at 0.95. Sans regular had one page with a numeric
  error across the five blur arms. A measure of blur alone cannot tell
  these apart, so a rule that covers serif regular refers sans regular
  pages that read correctly.
* **The new measure no longer splits pages by weight.** The old rule
  referred all 12 sans bold pages at 0.85 pixel and no serif regular
  page until 1.05. At 0.85 pixel `tight` referred all 12 serif regular
  pages, eight serif bold, four sans regular and no sans bold. That
  order put all six error pages among the 24 it referred.
* **Noise and compression undo that order.** In `scan08` the bold
  pages scored lower and `tight` referred 15 of them and four of 24
  regular pages. All five pages with a numeric error were regular.
  Within that arm steepness ranked an error page lower with
  probability 0.44.
* **`wide` bought full coverage here with a blunt cut.** It referred
  every page at 0.85 pixel and beyond and every `scan08` page, 192
  pages in those four arms, to cover 54. It referred 10 pages at 0.75
  pixel, which included both with a numeric error, and none in
  `scan06`, where no number was wrong.
* **Numeric errors began at 0.75 pixel.** [Pages 108](PAGES108.md) saw
  its first at 0.8. All nine wrong numbers at 0.75 and 0.85 pixel
  kept their digits and changed a comma or full stop.

## What this does not show

* That `wide` is safe to adopt. One panel, one generator, four type
  styles, synthetic blur. Its threshold falls inside the 0.75-pixel
  arm, whose pages ran from 553.5 to 581, and its units belong to this
  page size and to crops as Reader prepares them.
* Review load. Most arms sit near the knee by design. On this
  panel `wide` referred 202 of 480 pages.
* That scans would be covered. A threshold in these units will not
  transfer to real scans, and `scan08` passed only because its blur
  alone puts every page under the `wide` threshold.
* Anything about harder numbers. Easy single-script numbers, one read.
  A referral here is a computed label. No caller saw a notice.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 5,400 blind crops in 6.73 seconds.
The commands are those of [Pages 104](PAGES104.md#reproduction-and-private-files)
with `eval/pages110.py` and `test_pages110.py`. Build and verify the
stage with the same Pillow release that staged it, 10.2.0. Another
release renders different bytes and the verify step rejects them.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages110.py` | `bcdb886cdedf99738e2744279d910c367ce5cc0075b3859db65795f1f6ac33a2` |
| Stage lock | `4feeac0cdfc4afe816f82c8baed891c9784837e73283c71fa4553c6cf63ed207` |
| Blind crop manifest | `9e5df8023e3476a114eb3fec46bceeaa590aadb1d82210db36744f7a46fd9460` |
| Observer summary | `37dca031377f691ffa70225125a403ea6f46b5b29d1e72473ccbe7b61bc11fa7` |
| Raw score | `09fdf2ffbb6db9089a1afd292faa25efedbce7fb7802286d5dc1c6ddec4a6782` |
| Score with content validation | `f96bf0af40d354bfaabbaa1eb07c5ef13f53303af9945396b7c8a06ed3d83573` |

An independent reviewer checked the harness against the protocol
before the lock and found no mismatch, leak or wrong number. It
pointed out that no test asserted the recognition counts. That test
was added before staging. Every figure in the tables was checked by
script against the score file. After the read an independent review
of this report found no wrong number, overclaim or inconsistency. The
table of complete pages by type style was added at its request, and
two sentences were narrowed to what the counts show.

## Open questions for a separate request

* Does `wide` hold on a panel with other typefaces, type sizes and
  scan recipes, and what share of ordinary pages would it refer?
* Can a per-line referral on the lines that carry numbers cut the
  146 pages referred without a numeric error?
* Does training the reader on mildly blurred lines move the knee, so
  that fewer pages need a referral at all?
